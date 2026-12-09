//! The arrival counters of a single query's tile routines over a key/value cache.

use alloc::vec::Vec;

use crate::{CubeDevice, ops::numeric::full_device_dtype, tensor::CubeTensor};
use burn_backend::{DType, Shape, cubecl::dtype_to_storage_type};
use burn_std::{id::StreamId, sync::Mutex};
use cubecl::{client::Client, prelude::InputScalar};

/// The `u32` counters a decode's cubes count themselves in at, kept per device, stream and
/// service.
///
/// Every launch leaves them at zero, so one buffer serves every call on its stream, and a captured
/// decode replays over the counters it recorded. A stream of its own keeps two decodes running at
/// once from counting into the same buffer. The service keeps a buffer off a client whose memory
/// it is not: a buffer allocated on one service read on another is not an error but garbage —
/// `handle.service` is the stamp a client checks before handing memory to its device.
struct ArrivalCounters {
    kept: Vec<(CubeDevice, StreamId, CubeTensor)>,
}

/// The most counter buffers kept at once, the least recently used evicted past it: a device,
/// stream or runtime a decode moved on from does not hold its counters forever.
const MAX_KEPT: usize = 8;

static ARRIVALS: Mutex<ArrivalCounters> = Mutex::new(ArrivalCounters { kept: Vec::new() });

/// At least `count` counters at zero on `device`, for `client`'s service on the current stream:
/// the ones kept, unless they are too few, in which case they are replaced by `count` new ones.
pub(crate) fn kept_arrivals(client: &Client, device: &CubeDevice, count: usize) -> CubeTensor {
    let mut arrivals = ARRIVALS.lock();
    let (service, stream) = (client.service_id(), StreamId::current());
    let kept = arrivals
        .kept
        .iter()
        .position(|(on_device, on_stream, counters)| {
            on_device == device && *on_stream == stream && counters.handle.service == service
        });
    if let Some(index) = kept {
        // Most recently used at the back: the hit moves out, resized or back at the end.
        let counters = arrivals.kept.remove(index).2;
        if counters.meta.shape()[0] >= count {
            debug_assert!(
                is_zeroed(client, &counters),
                "kept arrival counters were not returned at zero"
            );
            arrivals
                .kept
                .push((device.clone(), stream, counters.clone()));
            return counters;
        }
    }
    let counters = full_device_dtype(
        client.clone(),
        Shape::new([count]),
        device.clone(),
        InputScalar::new(0u32, dtype_to_storage_type(DType::U32)),
        DType::U32,
    );
    if arrivals.kept.len() == MAX_KEPT {
        arrivals.kept.remove(0);
    }
    arrivals
        .kept
        .push((device.clone(), stream, counters.clone()));
    counters
}

/// Whether `counters` still read as a launch leaves them: every counter at zero. This reads the
/// device, so it runs only under `debug_assert!`: the launch itself holds the contract.
fn is_zeroed(client: &Client, counters: &CubeTensor) -> bool {
    match client.read_one(counters.handle.clone()) {
        Ok(bytes) => bytes.iter().all(|byte| *byte == 0),
        // A read that fails is not a breach of the contract; the launch it guarded reports it.
        Err(_) => true,
    }
}

/// The `[batch]` `u32` lengths an uncached attention reports to the routines: a constant the
/// caller knows, kept per device, stream, service and value rather than filled at every call.
/// The buffer is read-only to the routines — a launch writes no lengths — so a kept one needs
/// no check before reuse.
struct KeptLengths {
    kept: Vec<(CubeDevice, StreamId, usize, u32, CubeTensor)>,
}

static LENGTHS: Mutex<KeptLengths> = Mutex::new(KeptLengths { kept: Vec::new() });

/// A `[batch]` `u32` buffer of `count` on `device`, for `client`'s service on the current
/// stream: the one kept for `(batch, count)`, or a fill launched once for it.
pub(crate) fn kept_lengths(
    client: &Client,
    device: &CubeDevice,
    batch: usize,
    count: u32,
) -> CubeTensor {
    let mut lengths = LENGTHS.lock();
    let (service, stream) = (client.service_id(), StreamId::current());
    let kept =
        lengths
            .kept
            .iter()
            .position(|(on_device, on_stream, on_batch, on_count, buffer)| {
                on_device == device
                    && *on_stream == stream
                    && buffer.handle.service == service
                    && *on_batch == batch
                    && *on_count == count
            });
    if let Some(index) = kept {
        let buffer = lengths.kept.remove(index).4;
        lengths
            .kept
            .push((device.clone(), stream, batch, count, buffer.clone()));
        return buffer;
    }
    let buffer = full_device_dtype(
        client.clone(),
        Shape::new([batch]),
        device.clone(),
        InputScalar::new(count, dtype_to_storage_type(DType::U32)),
        DType::U32,
    );
    if lengths.kept.len() == MAX_KEPT {
        lengths.kept.remove(0);
    }
    lengths
        .kept
        .push((device.clone(), stream, batch, count, buffer.clone()));
    buffer
}

#[cfg(all(
    test,
    any(
        feature = "wgpu",
        feature = "metal",
        feature = "cpu",
        feature = "cuda",
        feature = "hip"
    )
))]
mod tests {
    use super::*;

    use crate::ops::from_data;
    use burn_backend::TensorData;

    /// `values` as `u32` counters on `device`, laid out as `kept_arrivals` keeps them.
    fn counters(device: &CubeDevice, values: &[u32]) -> CubeTensor {
        from_data(
            TensorData::new(values.to_vec(), Shape::new([values.len()])),
            device,
        )
    }

    /// Whether `one` and `other` are one buffer: the managed memory each addresses.
    fn same_memory(one: &CubeTensor, other: &CubeTensor) -> bool {
        one.handle.memory.descriptor() == other.handle.memory.descriptor()
    }

    #[test]
    fn kept_arrivals_serves_its_own_stream() {
        let device = CubeDevice::default();
        let client = device.client();
        StreamId::allocate().executes(|| {
            let first = kept_arrivals(&client, &device, 4);
            let second = kept_arrivals(&client, &device, 4);
            assert!(
                same_memory(&first, &second),
                "the same service, device and stream shares the kept buffer"
            );
        });
    }

    #[test]
    fn kept_arrivals_grows_for_a_larger_count() {
        let device = CubeDevice::default();
        let client = device.client();
        StreamId::allocate().executes(|| {
            let small = kept_arrivals(&client, &device, 2);
            let large = kept_arrivals(&client, &device, 8);
            assert_eq!(large.meta.shape()[0], 8);
            assert!(
                !same_memory(&small, &large),
                "a count the kept buffer cannot hold replaces it"
            );
            // A smaller count then reuses the grown buffer.
            let next = kept_arrivals(&client, &device, 4);
            assert!(
                same_memory(&large, &next),
                "a smaller count reuses the grown buffer"
            );
        });
    }

    #[test]
    fn kept_arrivals_keeps_streams_apart() {
        let device = CubeDevice::default();
        let client = device.client();
        let (first, second) = (
            StreamId::allocate().executes(|| kept_arrivals(&client, &device, 4)),
            StreamId::allocate().executes(|| kept_arrivals(&client, &device, 4)),
        );
        assert!(
            !same_memory(&first, &second),
            "a stream of its own keeps a decode's counters from another's"
        );
    }

    #[test]
    fn kept_arrivals_keeps_services_apart() {
        let device = CubeDevice::default();
        let client = device.client();
        StreamId::allocate().executes(|| {
            // A buffer stamped by a service this client is not — what a buffer allocated on
            // another runtime would be handed in as.
            let mut foreign = counters(&device, &[0; 4]);
            foreign.handle.service.device.index_id += 1;
            ARRIVALS
                .lock()
                .kept
                .push((device.clone(), StreamId::current(), foreign.clone()));
            let got = kept_arrivals(&client, &device, 4);
            assert!(
                !same_memory(&foreign, &got),
                "a buffer of another service is not this client's to count into"
            );
        });
    }

    #[test]
    fn kept_arrivals_drops_the_oldest_past_the_bound() {
        let device = CubeDevice::default();
        let client = device.client();
        let streams: Vec<StreamId> = (0..=MAX_KEPT).map(|_| StreamId::allocate()).collect();
        let held: Vec<CubeTensor> = streams
            .iter()
            .map(|stream| stream.executes(|| kept_arrivals(&client, &device, 4)))
            .collect();
        // One stream past the bound: the least recently used, the first, was evicted, so
        // landing on its stream again allocates fresh counters rather than reusing them —
        // the check on a kept stream first, the probe itself evicting the next-oldest.
        let still_kept = streams[1].executes(|| kept_arrivals(&client, &device, 4));
        assert!(
            same_memory(&held[1], &still_kept),
            "a stream inside the bound keeps its counters"
        );
        let reloaded = streams[0].executes(|| kept_arrivals(&client, &device, 4));
        assert!(
            !same_memory(&held[0], &reloaded),
            "an evicted stream's counters are not handed back to it"
        );
    }

    #[test]
    fn kept_lengths_serves_its_shape_and_count() {
        let device = CubeDevice::default();
        let client = device.client();
        StreamId::allocate().executes(|| {
            let first = kept_lengths(&client, &device, 2, 16);
            let second = kept_lengths(&client, &device, 2, 16);
            assert!(
                same_memory(&first, &second),
                "the same batch, count, device and stream shares the kept lengths"
            );
            let bytes = client
                .read_one(first.handle.clone())
                .expect("the lengths buffer reads back");
            assert_eq!(
                &*bytes,
                &16u32.to_le_bytes().repeat(2),
                "the kept buffer holds `count` per row"
            );
        });
    }

    #[test]
    fn kept_lengths_keeps_counts_apart() {
        let device = CubeDevice::default();
        let client = device.client();
        StreamId::allocate().executes(|| {
            let short = kept_lengths(&client, &device, 2, 16);
            let long = kept_lengths(&client, &device, 2, 32);
            assert!(
                !same_memory(&short, &long),
                "a different count is a different buffer, not a refill"
            );
            let wide = kept_lengths(&client, &device, 4, 16);
            assert!(
                !same_memory(&short, &wide),
                "a different batch is a different buffer"
            );
        });
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "were not returned at zero")]
    fn kept_arrivals_notices_dirty_counters() {
        let device = CubeDevice::default();
        let client = device.client();
        StreamId::allocate().executes(|| {
            ARRIVALS.lock().kept.push((
                device.clone(),
                StreamId::current(),
                counters(&device, &[1; 4]),
            ));
            let _ = kept_arrivals(&client, &device, 4);
        });
    }
}
