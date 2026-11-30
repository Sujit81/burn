//! The AdamW update of one parameter, computed in a single pass over its buffers.
//!
//! The default [`adamw_step_decomposed`] runs about fifteen elementwise operations, each reading
//! and writing a full tensor. This reads the parameter, gradient and moments once and writes the
//! parameter and moments once, with the same operations in the same order, so the values match
//! the default bit for bit.

use alloc::vec;
use burn_backend::ops::{AdamWStep, AdamWStepOptions, adamw_step_decomposed};
use burn_backend::{DType, TensorMetadata};
use burn_std::Bytes;

use crate::{Flex, FlexTensor, Layout};

#[cfg(feature = "simd")]
use macerator::{
    Scalar, Simd, Vector, vload_partial, vload_unaligned, vstore_partial, vstore_unaligned,
};

/// Elements per parallel task: all the streams of a task stay in the L2 cache.
#[cfg(feature = "rayon")]
const CHUNK_SIZE: usize = 4096;

/// How the decoupled weight decay applies to the parameter.
#[derive(Clone, Copy)]
enum Decay {
    /// No decay.
    None,
    /// `param * factor`, with `factor = 1 - decay_rate`.
    Plain(f32),
    /// `param - param * rate` where the parameter and the first moment share a sign.
    Cautious(f32),
}

/// The hyper-parameters of a step, in the type of the tensors and with the derived terms
/// the default operations take as scalars.
#[derive(Clone, Copy)]
struct Scalars {
    beta_1: f32,
    one_minus_beta_1: f32,
    beta_2: f32,
    one_minus_beta_2: f32,
    bias_correction_1: f32,
    bias_correction_2: f32,
    epsilon: f32,
    lr: f32,
    decay: Decay,
}

impl From<&AdamWStepOptions> for Scalars {
    fn from(options: &AdamWStepOptions) -> Self {
        let decay = if options.decay_rate == 0.0 {
            Decay::None
        } else if options.cautious_weight_decay {
            Decay::Cautious(options.decay_rate as f32)
        } else {
            Decay::Plain((1.0 - options.decay_rate) as f32)
        };
        Self {
            beta_1: options.beta_1,
            one_minus_beta_1: 1.0 - options.beta_1,
            beta_2: options.beta_2,
            one_minus_beta_2: 1.0 - options.beta_2,
            bias_correction_1: options.bias_correction_1,
            bias_correction_2: options.bias_correction_2,
            epsilon: options.epsilon,
            lr: options.lr as f32,
            decay,
        }
    }
}

/// See [`ModuleOps::adamw_step`](burn_backend::ops::ModuleOps::adamw_step).
///
/// The moments are updated in place when nothing else holds them, and copied first when
/// something does. The updated parameter is a new buffer, as the parameter is usually still held
/// by the module that owns it.
pub(crate) fn adamw_step(
    param: FlexTensor,
    grad: FlexTensor,
    moment_1: FlexTensor,
    moment_2: FlexTensor,
    max_moment_2: Option<FlexTensor>,
    options: AdamWStepOptions,
) -> AdamWStep<Flex> {
    let all_f32 = [&param, &grad, &moment_1, &moment_2]
        .into_iter()
        .chain(max_moment_2.as_ref())
        .all(|tensor| tensor.dtype() == DType::F32);
    if !all_f32 {
        return adamw_step_decomposed::<Flex>(
            param,
            grad,
            moment_1,
            moment_2,
            max_moment_2,
            options,
        );
    }

    let shape = param.shape();
    for (name, other) in [
        ("grad", &grad),
        ("moment_1", &moment_1),
        ("moment_2", &moment_2),
    ]
    .into_iter()
    .chain(max_moment_2.as_ref().map(|t| ("max_moment_2", t)))
    {
        assert_eq!(
            other.shape(),
            shape,
            "adamw_step: {name} shape {} does not match the parameter shape {shape}",
            other.shape(),
        );
    }

    let param = param.into_contiguous();
    let grad = grad.into_contiguous();
    let mut moment_1 = moment_1.into_contiguous();
    let mut moment_2 = moment_2.into_contiguous();
    let mut max_moment_2 = max_moment_2.map(FlexTensor::into_contiguous);

    // Zero-filled large buffers come from the allocator without being written, so the kernel
    // is the first to touch the pages.
    let mut updated = vec![0.0f32; shape.num_elements()];
    adamw_pass(
        &mut updated,
        param.storage(),
        grad.storage(),
        moment_1.storage_mut(),
        moment_2.storage_mut(),
        max_moment_2.as_mut().map(|tensor| tensor.storage_mut()),
        Scalars::from(&options),
    );

    let param = FlexTensor::new(
        Bytes::from_elems(updated),
        Layout::contiguous(shape),
        DType::F32,
    );
    AdamWStep::new(param, moment_1, moment_2, max_moment_2)
}

/// Updates every element, in parallel chunks when the tensors are large.
fn adamw_pass(
    out: &mut [f32],
    param: &[f32],
    grad: &[f32],
    moment_1: &mut [f32],
    moment_2: &mut [f32],
    max_moment_2: Option<&mut [f32]>,
    scalars: Scalars,
) {
    #[cfg(feature = "rayon")]
    if out.len() >= super::PARALLEL_THRESHOLD {
        use rayon::prelude::*;

        let chunks = out
            .par_chunks_mut(CHUNK_SIZE)
            .zip(param.par_chunks(CHUNK_SIZE))
            .zip(grad.par_chunks(CHUNK_SIZE))
            .zip(moment_1.par_chunks_mut(CHUNK_SIZE))
            .zip(moment_2.par_chunks_mut(CHUNK_SIZE));
        match max_moment_2 {
            Some(max_moment_2) => chunks
                .zip(max_moment_2.par_chunks_mut(CHUNK_SIZE))
                .for_each(|(((((out, param), grad), m1), m2), max)| {
                    adamw_chunk(out, param, grad, m1, m2, max, true, scalars)
                }),
            None => chunks.for_each(|((((out, param), grad), m1), m2)| {
                adamw_chunk(out, param, grad, m1, m2, &mut [], false, scalars)
            }),
        }
        return;
    }

    let has_max = max_moment_2.is_some();
    adamw_chunk(
        out,
        param,
        grad,
        moment_1,
        moment_2,
        max_moment_2.unwrap_or(&mut []),
        has_max,
        scalars,
    );
}

/// The updated values of the lanes of a vector.
#[cfg(feature = "simd")]
struct Updated<S: Simd> {
    param: Vector<S, f32>,
    moment_1: Vector<S, f32>,
    moment_2: Vector<S, f32>,
    /// The second moment maximum, or the second moment where there is none.
    max_moment_2: Vector<S, f32>,
}

/// The update of the lanes of a vector, in the order of the default operations.
#[cfg(feature = "simd")]
#[inline(always)]
fn adamw_lanes<S: Simd>(
    param: Vector<S, f32>,
    grad: Vector<S, f32>,
    moment_1: Vector<S, f32>,
    moment_2: Vector<S, f32>,
    max_moment_2: Option<Vector<S, f32>>,
    s: &Scalars,
) -> Updated<S> {
    let moment_1 = moment_1 * s.beta_1.splat() + grad * s.one_minus_beta_1.splat();
    let moment_2 = moment_2 * s.beta_2.splat() + grad * grad * s.one_minus_beta_2.splat();
    // A NaN second moment replaces the maximum, as `max_pair` does.
    let max_moment_2 = max_moment_2.map(|max| {
        let replace = max.lt(moment_2) | !moment_2.le(moment_2);
        replace.select(moment_2, max)
    });
    let second = max_moment_2.unwrap_or(moment_2);

    let first_corrected = moment_1 / s.bias_correction_1.splat();
    let second_corrected = second / s.bias_correction_2.splat();
    let delta = first_corrected / (second_corrected.sqrt() + s.epsilon.splat());

    let decayed = match s.decay {
        Decay::None => param,
        Decay::Plain(factor) => param * factor.splat(),
        Decay::Cautious(rate) => {
            let zero = 0.0f32.splat::<S>();
            let opposed = param.ge(zero) ^ moment_1.ge(zero);
            param - opposed.select(zero, param * rate.splat())
        }
    };
    let param = decayed - delta * s.lr.splat();

    Updated {
        param,
        moment_1,
        moment_2,
        max_moment_2: max_moment_2.unwrap_or(second),
    }
}

/// Updates the elements of equally long slices. `max_moment_2` is read and written only when
/// `has_max` is set, and is empty otherwise.
#[cfg(feature = "simd")]
#[macerator::with_simd]
#[allow(clippy::too_many_arguments)]
fn adamw_chunk<S: Simd>(
    out: &mut [f32],
    param: &[f32],
    grad: &[f32],
    moment_1: &mut [f32],
    moment_2: &mut [f32],
    max_moment_2: &mut [f32],
    has_max: bool,
    scalars: Scalars,
) {
    let len = out.len();
    debug_assert!(
        [param.len(), grad.len(), moment_1.len(), moment_2.len()]
            .iter()
            .all(|&other| other == len)
    );
    debug_assert!(!has_max || max_moment_2.len() == len);

    let lanes = S::lanes32();
    let simd_len = len / lanes * lanes;
    let mut i = 0;
    while i < simd_len {
        // SAFETY: `i + lanes <= len`, and every slice has `len` elements.
        unsafe {
            let max = has_max.then(|| vload_unaligned::<S, f32>(max_moment_2.as_ptr().add(i)));
            let updated = adamw_lanes::<S>(
                vload_unaligned(param.as_ptr().add(i)),
                vload_unaligned(grad.as_ptr().add(i)),
                vload_unaligned(moment_1.as_ptr().add(i)),
                vload_unaligned(moment_2.as_ptr().add(i)),
                max,
                &scalars,
            );
            vstore_unaligned::<S, f32>(out.as_mut_ptr().add(i), updated.param);
            vstore_unaligned::<S, f32>(moment_1.as_mut_ptr().add(i), updated.moment_1);
            vstore_unaligned::<S, f32>(moment_2.as_mut_ptr().add(i), updated.moment_2);
            if has_max {
                vstore_unaligned::<S, f32>(max_moment_2.as_mut_ptr().add(i), updated.max_moment_2);
            }
        }
        i += lanes;
    }

    let tail = len - simd_len;
    if tail > 0 {
        // SAFETY: the `tail` elements from `simd_len` are in bounds of every slice.
        unsafe {
            let max =
                has_max.then(|| vload_partial::<S, f32>(max_moment_2.as_ptr().add(simd_len), tail));
            let updated = adamw_lanes::<S>(
                vload_partial(param.as_ptr().add(simd_len), tail),
                vload_partial(grad.as_ptr().add(simd_len), tail),
                vload_partial(moment_1.as_ptr().add(simd_len), tail),
                vload_partial(moment_2.as_ptr().add(simd_len), tail),
                max,
                &scalars,
            );
            vstore_partial::<S, f32>(out.as_mut_ptr().add(simd_len), updated.param, tail);
            vstore_partial::<S, f32>(moment_1.as_mut_ptr().add(simd_len), updated.moment_1, tail);
            vstore_partial::<S, f32>(moment_2.as_mut_ptr().add(simd_len), updated.moment_2, tail);
            if has_max {
                vstore_partial::<S, f32>(
                    max_moment_2.as_mut_ptr().add(simd_len),
                    updated.max_moment_2,
                    tail,
                );
            }
        }
    }
}

/// The scalar update, for builds without SIMD. Same operations as [`adamw_lanes`].
#[cfg(not(feature = "simd"))]
#[allow(clippy::too_many_arguments)]
fn adamw_chunk(
    out: &mut [f32],
    param: &[f32],
    grad: &[f32],
    moment_1: &mut [f32],
    moment_2: &mut [f32],
    max_moment_2: &mut [f32],
    has_max: bool,
    s: Scalars,
) {
    #[cfg(not(feature = "std"))]
    #[allow(unused_imports)]
    use num_traits::Float as _;

    for i in 0..out.len() {
        let (p, g) = (param[i], grad[i]);
        let m1 = moment_1[i] * s.beta_1 + g * s.one_minus_beta_1;
        let m2 = moment_2[i] * s.beta_2 + g * g * s.one_minus_beta_2;
        let mut second = m2;
        if has_max {
            let max = max_moment_2[i];
            second = if max < m2 || m2.is_nan() { m2 } else { max };
            max_moment_2[i] = second;
        }

        let delta =
            (m1 / s.bias_correction_1) / ((second / s.bias_correction_2).sqrt() + s.epsilon);
        let decayed = match s.decay {
            Decay::None => p,
            Decay::Plain(factor) => p * factor,
            Decay::Cautious(rate) => {
                let opposed = (p >= 0.0) != (m1 >= 0.0);
                p - if opposed { 0.0 } else { p * rate }
            }
        };
        out[i] = decayed - delta * s.lr;
        moment_1[i] = m1;
        moment_2[i] = m2;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;
    use burn_backend::TensorData;

    /// Past the size from which the step runs in parallel chunks, with a ragged tail.
    const LARGE: usize = 256 * 1024 + 13;
    #[cfg(feature = "rayon")]
    const _: () = assert!(LARGE >= crate::ops::PARALLEL_THRESHOLD);

    /// Values that tell a wrong operation order or sign test apart: both signs, a spread of
    /// magnitudes, exact zeros, and a NaN second moment.
    fn values(len: usize, seed: u32) -> Vec<f32> {
        let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
        (0..len)
            .map(|i| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let unit = (state >> 8) as f32 / (1u32 << 24) as f32 - 0.5;
                match i % 11 {
                    0 => 0.0,
                    1 => unit * 1e-6,
                    2 => unit * 1e3,
                    _ => unit,
                }
            })
            .collect()
    }

    fn tensor(values: Vec<f32>) -> FlexTensor {
        let len = values.len();
        FlexTensor::from_data(TensorData::new(values, [len]))
    }

    fn data(tensor: FlexTensor) -> Vec<f32> {
        tensor.into_data().try_to_vec::<f32>().unwrap()
    }

    fn options(cautious_weight_decay: bool, decay_rate: f64) -> AdamWStepOptions {
        AdamWStepOptions {
            lr: 0.003,
            decay_rate,
            beta_1: 0.9,
            beta_2: 0.999,
            epsilon: 1e-8,
            bias_correction_1: 1.0 - 0.9f32.powi(7),
            bias_correction_2: 1.0 - 0.999f32.powi(7),
            cautious_weight_decay,
        }
    }

    /// The single pass gives the values of the default operations bit for bit: for a length
    /// shorter than one vector, one with a ragged tail and one past the parallel threshold, with
    /// each decay and with and without the second moment maximum.
    #[test]
    fn single_pass_matches_the_default_operations() {
        for len in [0, 5, 67, 4099, LARGE] {
            for (cautious, decay_rate) in [(false, 0.0), (false, 0.003 * 0.5), (true, 0.003 * 0.5)]
            {
                for with_max in [false, true] {
                    let [param, grad, moment_1] = [1, 2, 3].map(|seed| values(len, seed));
                    // Second moments are non-negative, and one is NaN to reach the maximum's
                    // NaN rule.
                    let mut moment_2: Vec<f32> =
                        values(len, 4).into_iter().map(|v| v * v).collect();
                    if let Some(first) = moment_2.first_mut().filter(|_| len > 0) {
                        *first = f32::NAN;
                    }
                    let max = with_max.then(|| tensor(moment_2.iter().map(|v| v * 0.5).collect()));
                    let options = options(cautious, decay_rate);

                    let run = |step: fn(
                        FlexTensor,
                        FlexTensor,
                        FlexTensor,
                        FlexTensor,
                        Option<FlexTensor>,
                        AdamWStepOptions,
                    ) -> AdamWStep<Flex>| {
                        step(
                            tensor(param.clone()),
                            tensor(grad.clone()),
                            tensor(moment_1.clone()),
                            tensor(moment_2.clone()),
                            max.clone(),
                            options,
                        )
                    };
                    let fused = run(adamw_step);
                    let reference = run(adamw_step_decomposed::<Flex>);

                    let context = format!(
                        "len {len}, cautious {cautious}, decay {decay_rate}, max {with_max}"
                    );
                    let same = |name: &str, a: FlexTensor, b: FlexTensor| {
                        let (a, b) = (data(a), data(b));
                        assert!(
                            a.iter().zip(&b).all(
                                |(a, b)| a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan()
                            ),
                            "{name} differs from the default operations ({context})",
                        );
                    };
                    same("param", fused.param, reference.param);
                    same("moment_1", fused.moment_1, reference.moment_1);
                    same("moment_2", fused.moment_2, reference.moment_2);
                    assert_eq!(
                        fused.max_moment_2.is_some(),
                        reference.max_moment_2.is_some()
                    );
                    if let Some((a, b)) = fused.max_moment_2.zip(reference.max_moment_2) {
                        same("max_moment_2", a, b);
                    }
                }
            }
        }
    }

    /// The moments are updated where they are when nothing else holds them, and the parameter
    /// a step reads is left as it was.
    #[test]
    fn step_leaves_the_input_parameter_unchanged() {
        let param = tensor(values(64, 1));
        let before = data(param.clone());
        let step = adamw_step(
            param.clone(),
            tensor(values(64, 2)),
            tensor(values(64, 3)),
            tensor(vec![0.5; 64]),
            None,
            options(false, 0.0015),
        );
        assert_eq!(data(param), before);
        assert_ne!(data(step.param), before);
    }
}
