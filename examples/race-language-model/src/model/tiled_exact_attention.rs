//! Mask-aware causal Exact attention with bounded score tiles on Flex FP32 autodiff.

use std::ops::Range;

use burn::{
    backend::{
        BackendTypes, Flex,
        autodiff::{
            Autodiff,
            checkpoint::{base::Checkpointer, strategy::NoCheckpointing},
            grads::Gradients,
            ops::{Backward, Ops, OpsKind},
        },
        flex::FlexTensor,
        ops::FloatTensorOps,
    },
    tensor::{Bool, BoolStore, DType, Device, GradientCheckpointingStrategy, Tensor, TensorData},
};

const TILE_ROWS: usize = 64;
type NativeAutodiff = Autodiff<Flex, NoCheckpointing>;
type NativeTensor = <NativeAutodiff as BackendTypes>::FloatTensorPrimitive;

/// Same-length causal self-attention with optional true-valid keys `[B,T]`. The decoder
/// masks invalid query outputs separately; a query can read any valid key up to itself.
pub(super) fn try_context(
    [query, key, value]: [&Tensor<4>; 3],
    validity: Option<&Tensor<2, Bool>>,
    scale: f64,
) -> Option<Tensor<4>> {
    if ![query, key, value]
        .iter()
        .any(|tensor| tensor.is_autodiff())
    {
        return None;
    }
    if [query, key, value]
        .iter()
        .any(|tensor| tensor.rank() != 4 || tensor.dtype() != DType::F32)
    {
        return None;
    }
    let shape = query.dims();
    if key.dims() != shape || value.dims() != shape {
        return None;
    }
    let geometry = Geometry::checked(shape)?;
    let scale = scale as f32;
    if !scale.is_finite() || scale <= 0.0 {
        return None;
    }
    let query = autodiff_primitive(query)?;
    let key = autodiff_primitive(key)?;
    let value = autodiff_primitive(value)?;
    let validity = match validity {
        Some(mask) => Some(KeyValidity::checked(mask, geometry)?),
        None => None,
    };
    let qkv = [query.primitive(), key.primitive(), value.primitive()];
    let [q, k, v] = qkv.map(|input| contiguous(input.clone()));
    let inputs = [q?, k?, v?];
    // Keep portable exceptional behavior when the projected operands themselves are
    // nonfinite. Overflow of a score computed from finite operands stays in the tile.
    if inputs
        .iter()
        .any(|tensor| !fp32(tensor).iter().all(|value| value.is_finite()))
    {
        return None;
    }
    let tape = AttentionTape {
        inputs,
        validity,
        geometry,
        scale,
    };
    let context = forward(&tape);
    let result = match TiledBackward
        .prepare::<NoCheckpointing>([query.node(), key.node(), value.node()])
        .compute_bound()
        .stateful()
    {
        OpsKind::Tracked(prep) => prep.finish((tape, context.clone()), context),
        OpsKind::UnTracked(prep) => prep.finish(context),
    };
    Some(Tensor::from_primitive::<NativeAutodiff>(result))
}

fn autodiff_primitive(tensor: &Tensor<4>) -> Option<NativeTensor> {
    let device = tensor.device();
    if device != Device::flex()
        || (device.is_autodiff()
            && device.gradient_checkpointing_strategy()
                != Some(GradientCheckpointingStrategy::Disabled))
    {
        return None;
    }
    tensor
        .clone()
        .autodiff()
        .try_into_primitive::<NativeAutodiff>()
        .ok()
}

#[derive(Clone, Copy, Debug)]
struct Geometry {
    shape: [usize; 4],
    elements: usize,
}

impl Geometry {
    fn checked(shape: [usize; 4]) -> Option<Self> {
        let [batch, heads, time, _] = shape;
        if shape.contains(&0) {
            return None;
        }
        let elements = checked_f32_elements(shape)?;
        checked_f32_elements([batch, heads, time.min(TILE_ROWS), time])?;
        Some(Self { shape, elements })
    }

    fn tiles(self) -> impl Iterator<Item = Range<usize>> {
        let time = self.shape[2];
        (0..time)
            .step_by(TILE_ROWS)
            .map(move |start| start..(start + TILE_ROWS).min(time))
    }
}

fn checked_f32_elements<const D: usize>(shape: [usize; D]) -> Option<usize> {
    let bytes = shape
        .into_iter()
        .try_fold(size_of::<f32>(), usize::checked_mul)?;
    (bytes <= isize::MAX as usize).then_some(bytes / size_of::<f32>())
}

fn contiguous(tensor: FlexTensor) -> Option<FlexTensor> {
    let layout = tensor.layout();
    let dims = layout.shape().as_slice();
    let strides = layout.strides();
    let size = tensor.dtype().size();
    let bytes = tensor.bytes();
    if dims.len() != strides.len()
        || !bytes.len().is_multiple_of(size)
        || bytes.as_ptr().align_offset(size) != 0
    {
        return None;
    }
    let start = isize::try_from(layout.start_offset()).ok()?;
    let (mut low, mut high) = (start, start);
    for (&dim, &stride) in dims.iter().zip(strides) {
        let index = isize::try_from(dim.checked_sub(1)?).ok()?;
        let extent = index.checked_mul(stride)?;
        low = low.checked_add(extent.min(0))?;
        high = high.checked_add(extent.max(0))?;
    }
    if low < 0 || high as usize >= bytes.len() / size {
        return None;
    }
    if tensor.is_contiguous() {
        Some(tensor)
    } else {
        Some(tensor.to_contiguous())
    }
}

fn fp32(tensor: &FlexTensor) -> &[f32] {
    tensor
        .as_slice::<f32>()
        .expect("validated contiguous Flex tile or tensor")
}

#[derive(Clone, Debug)]
struct KeyValidity {
    keys: Vec<u8>,
    first: Vec<usize>,
}

impl KeyValidity {
    fn checked(mask: &Tensor<2, Bool>, geometry: Geometry) -> Option<Self> {
        let [batch, _, time, _] = geometry.shape;
        if mask.rank() != 2
            || mask.dims() != [batch, time]
            || mask.device() != Device::flex()
            || !matches!(mask.dtype(), DType::Bool(BoolStore::Native | BoolStore::U8))
        {
            return None;
        }
        let mask = contiguous(
            mask.clone()
                .without_autodiff()
                .try_into_primitive::<Flex>()
                .ok()?,
        )?;
        let (start, end) = mask.layout().contiguous_offsets()?;
        let keys = mask.storage::<u8>().get(start..end)?.to_vec();
        let first = keys
            .chunks_exact(time)
            .map(|row| row.iter().position(|&flag| flag != 0).unwrap_or(time))
            .collect();
        Some(Self { keys, first })
    }
}

#[derive(Clone, Debug)]
struct AttentionTape {
    inputs: [FlexTensor; 3],
    validity: Option<KeyValidity>,
    geometry: Geometry,
    scale: f32,
}

fn key_allowed(keys: Option<&[u8]>, key: usize) -> bool {
    keys.is_none_or(|keys| keys[key] != 0)
}

impl AttentionTape {
    fn keys(&self, stream: usize) -> (Option<&[u8]>, usize) {
        let [_, heads, time, _] = self.geometry.shape;
        self.validity.as_ref().map_or((None, 0), |validity| {
            let batch = stream / heads;
            (
                Some(&validity.keys[batch * time..(batch + 1) * time]),
                validity.first[batch],
            )
        })
    }

    fn probabilities(&self, tile: &Range<usize>) -> FlexTensor {
        let [query, key, _] = &self.inputs;
        let mut probabilities = Flex::float_matmul(
            query.narrow(2, tile.start, tile.len()),
            key.narrow(2, 0, tile.end).transpose(2, 3),
        );
        for (stream, scores) in probabilities
            .storage_mut::<f32>()
            .chunks_exact_mut(tile.len() * tile.end)
            .enumerate()
        {
            let (keys, first) = self.keys(stream);
            for (local, scores) in scores.chunks_exact_mut(tile.end).enumerate() {
                let position = tile.start + local;
                if position < first {
                    scores.fill(0.0);
                } else {
                    softmax_row(scores, position + 1, keys, self.scale);
                }
            }
        }
        probabilities
    }
}

fn softmax_row(scores: &mut [f32], visible_end: usize, keys: Option<&[u8]>, scale: f32) {
    let (visible, future) = scores.split_at_mut(visible_end);
    future.fill(0.0);
    let mut max = f32::MIN;
    for (index, score) in visible.iter_mut().enumerate() {
        if key_allowed(keys, index) {
            *score *= scale;
            if score.is_nan() || *score > max {
                max = *score;
            }
        }
    }
    let mut sum = 0.0;
    for (index, score) in visible.iter_mut().enumerate() {
        if key_allowed(keys, index) {
            *score = (*score - max).exp();
            sum += *score;
        }
    }
    // Match Flex's clamp_min, including NaN propagation and zero probabilities for all -inf.
    let sum = if sum.is_nan() {
        sum
    } else {
        sum.max(f32::MIN_POSITIVE)
    };
    for (index, score) in visible.iter_mut().enumerate() {
        *score = if key_allowed(keys, index) {
            *score / sum
        } else {
            0.0
        };
    }
}

fn forward(tape: &AttentionTape) -> FlexTensor {
    let geometry = tape.geometry;
    let mut context = vec![0.0; geometry.elements];
    for tile in geometry.tiles() {
        let probabilities = tape.probabilities(&tile);
        let value = tape.inputs[2].narrow(2, 0, tile.end);
        let result = Flex::float_matmul(probabilities, value);
        copy_query_tile(&mut context, fp32(&result), geometry, &tile);
    }
    FlexTensor::from_data(TensorData::new(context, geometry.shape))
}

fn copy_query_tile(output: &mut [f32], values: &[f32], geometry: Geometry, tile: &Range<usize>) {
    let [_, _, time, width] = geometry.shape;
    for (output, values) in output
        .chunks_exact_mut(time * width)
        .zip(values.chunks_exact(tile.len() * width))
    {
        output[tile.start * width..tile.end * width].copy_from_slice(values);
    }
}

fn add_prefix(output: &mut [f32], prefix: &[f32], geometry: Geometry, end: usize) {
    let [_, _, time, width] = geometry.shape;
    for (row, prefix) in output
        .chunks_exact_mut(time * width)
        .zip(prefix.chunks_exact(end * width))
    {
        for (sum, &value) in row.iter_mut().zip(prefix) {
            *sum += value;
        }
    }
}

#[derive(Debug)]
struct TiledBackward;

impl Backward<Flex, 3> for TiledBackward {
    type State = (AttentionTape, FlexTensor);

    fn backward(self, ops: Ops<Self::State, 3>, gradients: &mut Gradients, _: &mut Checkpointer) {
        let (tape, context) = ops.state;
        let upstream =
            contiguous(gradients.consume::<Flex>(&ops.node)).expect("Flex attention adjoints");
        let parents = ops.parents;
        let [mut dq, mut dk, mut dv] = parents
            .each_ref()
            .map(|node| node.as_ref().map(|_| vec![0.0; tape.geometry.elements]));
        let geometry = tape.geometry;
        let [query, key, value] = &tape.inputs;
        for tile in geometry.tiles() {
            let probabilities = tape.probabilities(&tile);
            let grad = query_adjoints(&tape, &upstream, &tile);
            if let Some(dv) = &mut dv {
                let partial = Flex::float_matmul(probabilities.transpose(2, 3), grad.clone());
                add_prefix(dv, fp32(&partial), geometry, tile.end);
            }
            if dq.is_none() && dk.is_none() {
                continue;
            }
            let values = value.narrow(2, 0, tile.end).transpose(2, 3);
            let mut d_scores = Flex::float_matmul(grad.clone(), values);
            score_adjoints(&tape, &context, &grad, &probabilities, &mut d_scores, &tile);
            if let Some(dq) = &mut dq {
                let partial = Flex::float_matmul(d_scores.clone(), key.narrow(2, 0, tile.end));
                copy_query_tile(dq, fp32(&partial), geometry, &tile);
            }
            if let Some(dk) = &mut dk {
                let partial = Flex::float_matmul(
                    d_scores.transpose(2, 3),
                    query.narrow(2, tile.start, tile.len()),
                );
                add_prefix(dk, fp32(&partial), geometry, tile.end);
            }
        }
        for (parent, gradient) in parents.into_iter().zip([dq, dk, dv]) {
            if let (Some(parent), Some(gradient)) = (parent, gradient) {
                gradients.register::<Flex>(
                    parent.id,
                    FlexTensor::from_data(TensorData::new(gradient, geometry.shape)),
                );
            }
        }
    }
}

fn query_adjoints(tape: &AttentionTape, upstream: &FlexTensor, tile: &Range<usize>) -> FlexTensor {
    let grad = upstream.narrow(2, tile.start, tile.len()).to_contiguous();
    let Some(validity) = &tape.validity else {
        return grad;
    };
    if validity.first.iter().all(|&first| first <= tile.start) {
        return grad;
    }
    let [batch, heads, _, width] = tape.geometry.shape;
    let mut grad = fp32(&grad).to_vec();
    for (stream, grad) in grad.chunks_exact_mut(tile.len() * width).enumerate() {
        let blocked = validity.first[stream / heads]
            .saturating_sub(tile.start)
            .min(tile.len());
        grad[..blocked * width].fill(0.0);
    }
    FlexTensor::from_data(TensorData::new(grad, [batch, heads, tile.len(), width]))
}

fn score_adjoints(
    tape: &AttentionTape,
    context: &FlexTensor,
    grad: &FlexTensor,
    probabilities: &FlexTensor,
    d_scores: &mut FlexTensor,
    tile: &Range<usize>,
) {
    let [_, _, time, width] = tape.geometry.shape;
    let score_stride = tile.len() * tile.end;
    for (stream, (((scores, p), context), grad)) in d_scores
        .storage_mut::<f32>()
        .chunks_exact_mut(score_stride)
        .zip(fp32(probabilities).chunks_exact(score_stride))
        .zip(fp32(context).chunks_exact(time * width))
        .zip(fp32(grad).chunks_exact(tile.len() * width))
        .enumerate()
    {
        let (keys, first) = tape.keys(stream);
        for (local, ((scores, p), grad)) in scores
            .chunks_exact_mut(tile.end)
            .zip(p.chunks_exact(tile.end))
            .zip(grad.chunks_exact(width))
            .enumerate()
        {
            let position = tile.start + local;
            if position < first {
                scores.fill(0.0);
                continue;
            }
            let context = &context[position * width..(position + 1) * width];
            let delta = grad.iter().zip(context).map(|(g, o)| g * o).sum::<f32>();
            let zero_partition = p.iter().all(|&p| p == 0.0);
            for (key, (score, &p)) in scores.iter_mut().zip(p).enumerate() {
                *score = if key > position || !key_allowed(keys, key) {
                    0.0
                } else if zero_partition {
                    // Visible scores were all -inf. Match the portable clamped division
                    // followed by exp backward, where a large dP can overflow before *0.
                    ((*score * f32::MIN_POSITIVE.recip()) * p) * tape.scale
                } else {
                    (p * (*score - delta)) * tape.scale
                };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use burn::backend::{FlexDevice, ops::BoolTensorOps};
    use burn::tensor::{module::attention, ops::AttentionModuleOptions};

    use super::*;

    const TIME: usize = 131;

    fn values<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
        tensor.into_data().try_to_vec::<f32>().unwrap()
    }

    fn assert_close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (actual - expected).abs() <= 3e-5 * (1.0 + expected.abs()),
                "index {index}: {actual} versus {expected}"
            );
        }
    }

    fn portable(input: &[Tensor<4>; 3], validity: &Tensor<2, Bool>) -> Tensor<4> {
        let [batch, _, time, _] = input[0].dims();
        let [query, key, value] = input.clone();
        attention(
            query,
            key,
            value,
            Some(validity.clone().bool_not().reshape([batch, 1, 1, time])),
            None,
            None,
            AttentionModuleOptions {
                is_causal: true,
                scale: Some(0.5),
                ..Default::default()
            },
        )
    }

    fn strided_inputs(device: &Device) -> [Tensor<4>; 3] {
        [0, 1, 2].map(|offset| {
            let data = (0..2 * (TIME + 1) * 2 * 4)
                .map(|i| ((i * (offset + 3) + 7 * offset) % 29) as f32 / 16.0 - 0.875)
                .collect::<Vec<_>>();
            Tensor::from_data(TensorData::new(data, [2, TIME + 1, 2, 4]), device)
                .narrow(1, 1, TIME)
                .swap_dims(1, 2)
                .require_grad()
        })
    }

    fn validity_row() -> [bool; TIME] {
        std::array::from_fn(|i| (3..TIME - 2).contains(&i) && i % 5 != 0)
    }

    #[test]
    fn matches_portable_forward_and_qkv_adjoints_across_tiles() {
        let device = Device::flex().autodiff();
        let native_input = strided_inputs(&device);
        let reference_input = strided_inputs(&device);
        for input in &native_input {
            let primitive = autodiff_primitive(input).unwrap();
            assert!(!primitive.primitive().is_contiguous());
            assert_ne!(primitive.primitive().layout().start_offset(), 0);
        }
        let valid = validity_row();
        let mut storage = [[false; TIME + 1]; 2];
        storage[0][1..].copy_from_slice(&valid);
        let dtype = DType::Bool(BoolStore::U8);
        let raw = Flex::bool_from_data(TensorData::from(storage).convert_dtype(dtype), &FlexDevice);
        let mask = Tensor::<2, Bool>::from_primitive::<Flex>(raw).narrow(1, 1, TIME);
        assert_eq!(mask.dtype(), dtype);
        let reference_mask = Tensor::from_data([valid, [false; TIME]], &device);
        let grad = (0..2 * 2 * TIME * 4)
            .map(|i| ((i * 3 % 23) as f32 - 11.0) / 16.0)
            .collect::<Vec<_>>();
        let grad = Tensor::from_data(TensorData::new(grad, [2, 2, TIME, 4]), &device);
        let native = try_context(native_input.each_ref(), Some(&mask), 0.5).unwrap();
        let reference = portable(&reference_input, &reference_mask);
        let output = values(native.clone());
        assert_close(&output, &values(reference.clone()));
        assert!(
            output[2 * TIME * 4..]
                .iter()
                .all(|&value| value.to_bits() == 0)
        );
        assert!(output[..3 * 4].iter().all(|&value| value.to_bits() == 0));

        let native_grads = (native * grad.clone()).sum().backward();
        let reference_grads = (reference * grad).sum().backward();
        for (index, (native, reference)) in
            native_input.into_iter().zip(reference_input).enumerate()
        {
            let actual = values(native.grad(&native_grads).unwrap());
            assert_close(&actual, &values(reference.grad(&reference_grads).unwrap()));
            assert!(actual[..2 * TIME * 4].iter().any(|&value| value != 0.0));
            assert!(actual[2 * TIME * 4..].iter().all(|&value| value == 0.0));
            let (heads, remainder) = actual[..2 * TIME * 4].as_chunks::<{ TIME * 4 }>();
            assert!(remainder.is_empty());
            for head in heads {
                let (rows, remainder) = head.as_chunks::<4>();
                assert!(remainder.is_empty());
                for (position, row) in rows.iter().enumerate() {
                    if position < 3 || (index > 0 && !valid[position]) {
                        assert!(row.iter().all(|&value| value == 0.0));
                    }
                }
            }
        }
    }

    #[test]
    fn key_after_first_tile_cannot_change_earlier_queries() {
        let device = Device::flex().autodiff();
        let mask = Tensor::from_data([validity_row(), [false; TIME]], &device);
        let [query, key, value] = strided_inputs(&device);
        let before = try_context([&query, &key, &value], Some(&mask), 0.5).unwrap();
        let at = 66;
        let changed = value.clone().slice_assign(
            [0..1, 0..2, at..at + 1, 0..4],
            Tensor::full([1, 2, 1, 4], 20.0, &device),
        );
        let after = try_context([&query, &key, &changed], Some(&mask), 0.5).unwrap();
        let before_values = values(before);
        let after_values = values(after);
        let (before, before_remainder) = before_values.as_chunks::<{ TIME * 4 }>();
        let (after, after_remainder) = after_values.as_chunks::<{ TIME * 4 }>();
        assert!(before_remainder.is_empty() && after_remainder.is_empty());
        assert_eq!((before.len(), after.len()), (4, 4));
        for (before, after) in before.iter().zip(after).take(2) {
            assert_eq!(&before[..at * 4], &after[..at * 4]);
            assert!((before[at * 4] - after[at * 4]).abs() > 0.1);
        }
        let geometry = Geometry::checked([2, 2, TIME, 4]).unwrap();
        assert_eq!(
            geometry.tiles().collect::<Vec<_>>(),
            [0..64, 64..128, 128..131]
        );
        assert_eq!(
            checked_f32_elements([8, 4, TILE_ROWS, 4096]),
            Some(8_388_608)
        );
        assert!(Geometry::checked([usize::MAX, 4, TIME, 4]).is_none());
    }

    #[test]
    fn finite_operands_with_infinite_scores_stay_in_the_tile() {
        let device = Device::flex().autodiff();
        let make = || {
            [[1.0, 1e38_f32], [0.0, -4.0], [2.0, 3.0]].map(|data| {
                Tensor::from_data(TensorData::new(data.to_vec(), [1, 1, 2, 1]), &device)
                    .require_grad()
            })
        };
        let input = make();
        let expected_input = make();
        let mask = Tensor::from_data([[true; 2]], &device);
        let native = try_context(input.each_ref(), Some(&mask), 0.5).unwrap();
        let expected = portable(&expected_input, &mask);
        assert_eq!(values(native.clone()), [2.0, 2.0]);
        assert_eq!(values(expected.clone()), [2.0, 2.0]);
        let actual_gradients = (native.sum() * 0.25).backward();
        let expected_gradients = (expected.sum() * 0.25).backward();
        for (actual, expected) in input.iter().zip(expected_input) {
            assert_close(
                &values(actual.grad(&actual_gradients).unwrap()),
                &values(expected.grad(&expected_gradients).unwrap()),
            );
        }

        for (key, expected) in [(-4.0, 0.0), (4.0, f32::NAN)] {
            let operands = [1e38_f32, key, 3.0]
                .map(|value| Tensor::full([1, 1, 1, 1], value, &device).require_grad());
            let mask = Tensor::from_data([[true]], &device);
            let native = values(try_context(operands.each_ref(), Some(&mask), 0.5).unwrap())[0];
            let portable = values(portable(&operands, &mask))[0];
            if expected.is_nan() {
                assert!(native.is_nan() && portable.is_nan());
            } else {
                assert_eq!([native, portable], [expected; 2]);
            }
        }
    }

    #[test]
    fn visible_zero_partition_preserves_portable_gradient_classification() {
        let device = Device::flex().autodiff();
        let make = || {
            [1e38_f32, -4.0, 8.0]
                .map(|value| Tensor::full([1, 1, 1, 1], value, &device).require_grad())
        };
        for visible in [true, false] {
            let input = make();
            let reference = make();
            let mask = Tensor::from_data([[visible]], &device);
            let native = try_context(input.each_ref(), Some(&mask), 0.5).unwrap();
            let portable = portable(&reference, &mask);
            assert_eq!(values(native.clone()), [0.0]);
            assert_eq!(values(portable.clone()), [0.0]);
            let native_gradients = native.sum().backward();
            let portable_gradients = portable.sum().backward();
            for (index, (native, portable)) in input.into_iter().zip(reference).enumerate() {
                let native = values(native.grad(&native_gradients).unwrap())[0];
                let portable = values(portable.grad(&portable_gradients).unwrap())[0];
                if visible && index < 2 {
                    assert!(native.is_nan() && portable.is_nan());
                } else {
                    assert_eq!([native, portable], [0.0; 2]);
                }
            }
        }
    }

    #[test]
    fn unsupported_execution_and_nonfinite_operand_keep_portable_route() {
        let plain = Device::flex();
        let checkpointed = plain.clone().autodiff().gradient_checkpointing();
        for device in [&plain, &checkpointed] {
            let input = [1.0, 2.0, 3.0].map(|fill| Tensor::full([1, 1, 2, 1], fill, device));
            assert!(try_context(input.each_ref(), None, 0.5).is_none());
        }
        let device = plain.autodiff();
        let input = [1.0, f32::INFINITY, 3.0].map(|fill| Tensor::full([1, 1, 2, 1], fill, &device));
        assert!(try_context(input.each_ref(), None, 0.5).is_none());
    }
}
