//! Bounded FP32 vocabulary loss on Flex. Tiles use plain GEMMs and leave no autodiff graph.

use std::ops::Range;

use burn::{
    backend::{
        Flex,
        autodiff::{
            Autodiff,
            checkpoint::{base::Checkpointer, strategy::NoCheckpointing},
            grads::Gradients,
            ops::{Backward, Ops, OpsKind},
        },
        flex::FlexTensor,
        ops::FloatTensorOps,
    },
    tensor::{BoolStore, DType, Device, GradientCheckpointingStrategy, Int, Tensor, TensorData},
};
use rayon::prelude::*;

use super::{NextTokenNll, TrainingError, check_nll_targets};
use crate::batch::TokenBatch;

pub(super) const TILE_ROWS: usize = 256;
const MIN_LOGITS_PER_TASK: usize = 8_192;
type NativeAutodiff = Autodiff<Flex, NoCheckpointing>;

pub(super) fn eligible_batch(inputs: &Tensor<2, Int>, device: &Device) -> bool {
    if inputs.rank() != 2 || !supported_device(device) || !device.is_autodiff() {
        return false;
    }
    let [batch, time] = inputs.dims();
    batch.checked_mul(time).is_some_and(|rows| rows > TILE_ROWS)
}

fn supported_device(device: &Device) -> bool {
    *device == Device::flex()
        && (!device.is_autodiff()
            || device.gradient_checkpointing_strategy()
                == Some(GradientCheckpointingStrategy::Disabled))
}

/// An unsupported layout/primitive can use the portable loss on the same hidden activations.
pub(super) fn try_nll(
    hidden: &Tensor<3>,
    weight: &Tensor<2>,
    batch: &TokenBatch,
) -> Result<Option<NextTokenNll>, TrainingError> {
    let count = batch.supervised_count;
    if count == 0 {
        return Err(TrainingError::NoSupervisedTargets);
    }
    if hidden.rank() != 3 || weight.rank() != 2 {
        return Ok(None);
    }
    let [rows, time, width] = hidden.dims();
    let [weight_width, vocab] = weight.dims();
    check_nll_targets(batch, &hidden.device(), [rows, time, vocab])?;
    if width == 0
        || weight_width != width
        || !eligible_batch(&batch.inputs, &hidden.device())
        || !supported_device(&weight.device())
        || batch.inputs.dims() != [rows, time]
        || batch.input_validity.rank() != 2
        || batch.input_validity.dims() != [rows, time]
        || batch.input_validity.device() != hidden.device()
    {
        return Ok(None);
    }
    let Some(sum) = native_sum(hidden, weight, batch, vocab) else {
        return Ok(None);
    };
    let mean = sum.clone().div_scalar(count as f32);
    Ok(Some(NextTokenNll {
        sum,
        mean,
        supervised_count: count,
    }))
}

fn native_sum(
    hidden: &Tensor<3>,
    weight: &Tensor<2>,
    batch: &TokenBatch,
    vocab: usize,
) -> Option<Tensor<1>> {
    let targets = batch
        .targets
        .clone()
        .without_autodiff()
        .try_into_primitive::<Flex>()
        .ok()?;
    let supervised = batch
        .target_validity
        .clone()
        .without_autodiff()
        .try_into_primitive::<Flex>()
        .ok()?;
    let valid_inputs = batch
        .input_validity
        .clone()
        .without_autodiff()
        .try_into_primitive::<Flex>()
        .ok()?;
    let (active, targets_without_input) = select_rows(&targets, &supervised, &valid_inputs, vocab)?;

    let shape = hidden.dims();
    let width = shape[2];
    let hidden = hidden
        .clone()
        .autodiff()
        .try_into_primitive::<NativeAutodiff>()
        .ok()?;
    let weight = weight
        .clone()
        .autodiff()
        .try_into_primitive::<NativeAutodiff>()
        .ok()?;
    let hidden_rows = fp32_window(hidden.primitive())?;
    let weight_values = fp32_window(weight.primitive())?;
    // Dense weight backward can propagate nonfinite payloads even on target-invalid rows.
    // Preserve its admission behavior by scoring exceptional inputs through that path.
    if hidden_rows
        .iter()
        .chain(weight_values)
        .any(|value| !value.is_finite())
    {
        return None;
    }

    // A supervised but input-invalid row uses the portable head's zero logits. The existing
    // admission step rejects this batch, including when its supervised count is also wrong.
    let mut sum = targets_without_input as f64 * f64::from((vocab as f32).ln());
    for tile in tiles(&active) {
        let packed = pack(hidden_rows, tile, width);
        let mut logits = Flex::float_matmul(packed, weight.primitive().clone());
        add_tile_losses(&mut sum, logits.storage_mut::<f32>(), tile, vocab);
    }
    let result = FlexTensor::from_data(TensorData::new(vec![sum as f32], [1]));
    let result = match VocabLossBackward
        .prepare::<NoCheckpointing>([hidden.node(), weight.node()])
        .compute_bound()
        .stateful()
    {
        OpsKind::Tracked(prep) => prep.finish(
            LossTape {
                hidden: hidden.into_primitive(),
                weight: weight.into_primitive(),
                shape,
                vocab,
                active,
            },
            result,
        ),
        OpsKind::UnTracked(prep) => prep.finish(result),
    };
    Some(Tensor::from_primitive::<NativeAutodiff>(result))
}

#[derive(Clone, Copy, Debug)]
struct ActiveRow {
    position: usize,
    target: usize,
}

fn select_rows(
    targets: &FlexTensor,
    supervised: &FlexTensor,
    valid_inputs: &FlexTensor,
    vocab: usize,
) -> Option<(Vec<ActiveRow>, usize)> {
    let supervised = bool_window(supervised)?;
    let valid_inputs = bool_window(valid_inputs)?;
    let range = dense_range(targets)?;
    if supervised.len() != valid_inputs.len() || supervised.len() != range.len() {
        return None;
    }
    let select = |target: &dyn Fn(usize) -> i64| {
        let mut active = Vec::new();
        let mut targets_without_input = 0;
        for (position, (&supervised, &valid)) in supervised.iter().zip(valid_inputs).enumerate() {
            if supervised == 0 {
                continue;
            }
            let target = usize::try_from(target(position))
                .ok()
                .filter(|&id| id < vocab)?;
            if valid == 0 {
                targets_without_input += 1;
            } else {
                active.push(ActiveRow { position, target });
            }
        }
        Some((active, targets_without_input))
    };
    match targets.dtype() {
        DType::I32 => {
            let ids = &targets.storage::<i32>()[range];
            select(&|position| i64::from(ids[position]))
        }
        DType::I64 => {
            let ids = &targets.storage::<i64>()[range];
            select(&|position| ids[position])
        }
        _ => None,
    }
}

fn dense_range(tensor: &FlexTensor) -> Option<Range<usize>> {
    let layout = tensor.layout();
    let dims = layout.shape().as_slice();
    let count = dims
        .iter()
        .try_fold(1usize, |len, &dim| len.checked_mul(dim))?;
    let start = layout.start_offset();
    let end = start.checked_add(count)?;
    let size = tensor.dtype().size();
    let bytes = tensor.bytes();
    if dims.len() != layout.strides().len()
        || !bytes.len().is_multiple_of(size)
        || bytes.as_ptr().align_offset(size) != 0
        || end > bytes.len() / size
        || !layout.is_contiguous()
    {
        return None;
    }
    Some(start..end)
}

fn fp32_window(tensor: &FlexTensor) -> Option<&[f32]> {
    if tensor.dtype() != DType::F32 {
        return None;
    }
    let range = dense_range(tensor)?;
    tensor.storage::<f32>().get(range)
}

fn bool_window(tensor: &FlexTensor) -> Option<&[u8]> {
    if !matches!(
        tensor.dtype(),
        DType::Bool(BoolStore::Native | BoolStore::U8)
    ) {
        return None;
    }
    let range = dense_range(tensor)?;
    tensor.storage::<u8>().get(range)
}

fn tiles(active: &[ActiveRow]) -> impl Iterator<Item = &[ActiveRow]> {
    active.chunk_by(|left, right| left.position / TILE_ROWS == right.position / TILE_ROWS)
}

fn pack(input: &[f32], tile: &[ActiveRow], width: usize) -> FlexTensor {
    let mut packed = Vec::with_capacity(tile.len() * width);
    for row in tile {
        let offset = row.position * width;
        packed.extend_from_slice(&input[offset..offset + width]);
    }
    FlexTensor::from_data(TensorData::new(packed, [tile.len(), width]))
}

/// Replace the row with exp(logit - max), retaining the stable target term and full partition.
fn exp_row(logits: &mut [f32], target: usize) -> (f32, f32) {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    // With a finite maximum, negative infinity contributes exactly zero probability.
    // NaN logits and infinite maxima propagate NaN through the ordinary IEEE operations.
    let shifted_target = logits[target] - max;
    let mut partition = 0.0;
    for logit in logits {
        *logit = (*logit - max).exp();
        partition += *logit;
    }
    (shifted_target, partition)
}

fn rows_per_task(rows: usize, vocab: usize) -> Option<usize> {
    let grain = MIN_LOGITS_PER_TASK.div_ceil(vocab);
    (rows >= 2 * grain && rayon::current_num_threads() > 1).then_some(grain)
}

fn add_tile_losses(sum: &mut f64, logits: &mut [f32], rows: &[ActiveRow], vocab: usize) {
    let row_loss = |logits: &mut [f32], row: &ActiveRow| {
        let (shifted, partition) = exp_row(logits, row.target);
        partition.ln() - shifted
    };
    if let Some(grain) = rows_per_task(rows.len(), vocab) {
        let mut scratch = [0.0; TILE_ROWS];
        let losses = &mut scratch[..rows.len()];
        logits
            .par_chunks_exact_mut(vocab)
            .zip(rows)
            .zip(losses.par_iter_mut())
            .with_min_len(grain)
            .for_each(|((logits, row), loss)| *loss = row_loss(logits, row));
        // Use the same global f64 addition order, including the initial zero-logit targets.
        for &loss in losses.iter() {
            *sum += f64::from(loss);
        }
    } else {
        for (logits, row) in logits.chunks_exact_mut(vocab).zip(rows) {
            *sum += f64::from(row_loss(logits, row));
        }
    }
}

fn differentiate_tile(logits: &mut [f32], rows: &[ActiveRow], vocab: usize, upstream: f32) {
    let derivative = |logits: &mut [f32], row: &ActiveRow| {
        let (_, partition) = exp_row(logits, row.target);
        for probability in logits.iter_mut() {
            *probability /= partition;
        }
        logits[row.target] -= 1.0;
        for gradient in logits {
            *gradient *= upstream;
        }
    };
    if let Some(grain) = rows_per_task(rows.len(), vocab) {
        logits
            .par_chunks_exact_mut(vocab)
            .zip(rows)
            .with_min_len(grain)
            .for_each(|(logits, row)| derivative(logits, row));
    } else {
        for (logits, row) in logits.chunks_exact_mut(vocab).zip(rows) {
            derivative(logits, row);
        }
    }
}

#[derive(Clone, Debug)]
struct LossTape {
    hidden: FlexTensor,
    weight: FlexTensor,
    shape: [usize; 3],
    vocab: usize,
    active: Vec<ActiveRow>,
}

#[derive(Debug)]
struct VocabLossBackward;

impl Backward<Flex, 2> for VocabLossBackward {
    type State = LossTape;

    fn backward(self, ops: Ops<Self::State, 2>, gradients: &mut Gradients, _: &mut Checkpointer) {
        let tape = ops.state;
        let [hidden_node, weight_node] = ops.parents;
        let width = tape.shape[2];
        let gradient = gradients.consume::<Flex>(&ops.node);
        let upstream = fp32_window(&gradient).expect("scalar Flex vocabulary loss gradient")[0];
        let hidden_rows = fp32_window(&tape.hidden).expect("admitted Flex decoder activations");
        let mut dx = hidden_node.as_ref().map(|_| vec![0.0; hidden_rows.len()]);
        let mut dw = weight_node
            .as_ref()
            .map(|_| FlexTensor::zeros(tape.weight.layout().shape().clone(), DType::F32));

        for tile in tiles(&tape.active) {
            let packed = pack(hidden_rows, tile, width);
            let mut d_logits = Flex::float_matmul(packed.clone(), tape.weight.clone());
            differentiate_tile(d_logits.storage_mut::<f32>(), tile, tape.vocab, upstream);
            if let Some(dx) = &mut dx {
                let tile_dx = Flex::float_matmul(d_logits.clone(), tape.weight.transpose(0, 1));
                for (values, row) in tile_dx.storage::<f32>().chunks_exact(width).zip(tile) {
                    let offset = row.position * width;
                    dx[offset..offset + width].copy_from_slice(values);
                }
            }
            if let Some(accumulated) = dw.take() {
                let tile_dw = Flex::float_matmul(packed.transpose(0, 1), d_logits);
                // Accumulate in ascending tile order, independent of which GEMM workers finish first.
                dw = Some(Flex::float_add(accumulated, tile_dw));
            }
        }
        if let (Some(parent), Some(dx)) = (hidden_node, dx) {
            gradients.register::<Flex>(
                parent.id,
                FlexTensor::from_data(TensorData::new(dx, tape.shape)),
            );
        }
        if let (Some(parent), Some(dw)) = (weight_node, dw) {
            gradients.register::<Flex>(parent.id, dw);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        batch::{InputMode, TokenBatcher},
        config::{AttentionConfig, PaperBeta, RunConfig},
        model::Decoder,
        training::{next_token_nll, step::group_gradients, train_group},
    };
    use burn::{
        module::{Module, ModuleVisitor, Param},
        optim::{AdamWConfig, GradientsParams},
        tensor::module::linear,
    };

    const TIME: usize = 130;

    fn batch(device: &Device, vocab: usize, second_length: usize) -> TokenBatch {
        let tokens = |length| {
            (0..length)
                .map(|i| (i % (vocab - 1) + 1) as u32)
                .collect::<Vec<_>>()
        };
        TokenBatcher {
            width: TIME,
            vocab_size: vocab,
            pad_id: 0,
            input_mode: InputMode::IncludeTerminal,
        }
        .collate(&[tokens(TIME + 1), tokens(second_length)], device)
        .unwrap()
    }

    fn values<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
        tensor.into_data().try_to_vec().unwrap()
    }

    fn close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (actual - expected).abs() <= 2e-5 * (1.0 + expected.abs()),
                "entry {index}: {actual} vs {expected}"
            );
        }
    }

    #[test]
    fn wide_head_loss_and_both_gradients_are_bitwise_equal_at_one_and_three_workers() {
        const VOCAB: usize = 4096;
        let run = |workers| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap()
                .install(|| {
                    assert_eq!(rayon::current_num_threads(), workers);
                    assert_eq!(rows_per_task(TILE_ROWS, VOCAB), (workers == 3).then_some(2));
                    let device = Device::flex().autodiff();
                    let batch = batch(&device, VOCAB, 129);
                    assert_eq!(batch.supervised_count, TILE_ROWS + 2);
                    let input = (0..2 * TIME * 3)
                        .map(|i| ((i * 7) % 23) as f32 / 16.0 - 0.625)
                        .collect::<Vec<_>>();
                    let matrix = (0..3 * VOCAB)
                        .map(|i| ((i * 5) % 29) as f32 / 16.0 - 0.875)
                        .collect::<Vec<_>>();
                    let hidden =
                        Tensor::<3>::from_data(TensorData::new(input, [2, TIME, 3]), &device)
                            .require_grad();
                    let weight =
                        Tensor::<2>::from_data(TensorData::new(matrix, [3, VOCAB]), &device)
                            .require_grad();
                    let nll = try_nll(&hidden, &weight, &batch).unwrap().unwrap();
                    let upstream = (nll.sum.clone() * -0.125).backward();
                    let dx = values(hidden.grad(&upstream).unwrap());
                    let dw = values(weight.grad(&upstream).unwrap());
                    assert!(dx.iter().any(|&x| x != 0.0) && dw.iter().any(|&x| x != 0.0));
                    assert_eq!(&dx[258 * 3..], &[0.0; 6]);
                    values(nll.sum)
                        .into_iter()
                        .chain(values(nll.mean))
                        .chain(dx)
                        .chain(dw)
                        .map(f32::to_bits)
                        .collect::<Vec<_>>()
                })
        };
        assert_eq!(run(1), run(3));
    }

    #[test]
    fn parallel_tile_keeps_ieee_row_classification() {
        const VOCAB: usize = 4096;
        let run = |workers| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap()
                .install(|| {
                    let logits = [0.0, f32::NEG_INFINITY, f32::INFINITY, f32::NAN];
                    let rows: Vec<_> = (0..8)
                        .map(|position| ActiveRow {
                            position,
                            target: 0,
                        })
                        .collect();
                    let mut data = vec![0.0; rows.len() * VOCAB];
                    let (entries, remainder) = data.as_chunks_mut::<VOCAB>();
                    assert!(remainder.is_empty());
                    for (i, row) in entries.iter_mut().enumerate() {
                        row[0] = logits[i % logits.len()];
                        row[1] = f32::NEG_INFINITY;
                    }
                    let mut sum = 2.0;
                    add_tile_losses(&mut sum, &mut data.clone(), &rows, VOCAB);
                    assert!(sum.is_nan());
                    differentiate_tile(&mut data, &rows, VOCAB, -0.125);
                    assert!(data[0].is_finite() && data[0] > 0.0);
                    assert_eq!(data[1].to_bits(), (-0.0f32).to_bits());
                    assert_eq!(data[VOCAB], 0.125);
                    assert!(data[2 * VOCAB..4 * VOCAB].iter().all(|x| x.is_nan()));
                    data.into_iter()
                        .map(|x| {
                            if x.is_nan() {
                                f32::NAN.to_bits()
                            } else {
                                x.to_bits()
                            }
                        })
                        .collect::<Vec<_>>()
                })
        };
        assert_eq!(run(1), run(3));
    }

    #[test]
    fn multi_tile_loss_and_scaled_gradients_match_dense_with_masked_payloads() {
        let device = Device::flex().autodiff();
        let mut batch = batch(&device, 7, 129);
        assert_eq!(batch.supervised_count, 258);
        let mut targets = batch
            .targets
            .clone()
            .into_data()
            .try_to_vec::<i32>()
            .unwrap();
        targets[258..].copy_from_slice(&[i32::MIN, i32::MAX]);
        batch.targets =
            Tensor::from_data(TensorData::new(targets, [2, TIME]), (&device, DType::I32));
        let mut activations: Vec<_> = (0..2 * TIME * 3)
            .map(|i| (i % 13) as f32 / 8.0 - 0.75)
            .collect();
        activations[258 * 3..].fill(0.0);
        let matrix = (0..3 * 7)
            .map(|i| (i % 9) as f32 / 8.0 - 0.5)
            .collect::<Vec<_>>();
        for (track_hidden, track_weight) in [(true, true), (true, false), (false, true)] {
            let reference_hidden =
                Tensor::from_data(TensorData::new(activations.clone(), [2, TIME, 3]), &device)
                    .set_require_grad(track_hidden);
            let reference_weight =
                Tensor::from_data(TensorData::new(matrix.clone(), [3, 7]), &device)
                    .set_require_grad(track_weight);
            let expected = next_token_nll(
                linear(reference_hidden.clone(), reference_weight.clone(), None),
                &batch,
            )
            .unwrap();
            let hidden =
                Tensor::from_data(TensorData::new(activations.clone(), [2, TIME, 3]), &device)
                    .set_require_grad(track_hidden);
            let weight = Tensor::from_data(TensorData::new(matrix.clone(), [3, 7]), &device)
                .set_require_grad(track_weight);
            let actual = try_nll(&hidden, &weight, &batch).unwrap().unwrap();
            close(&values(actual.sum.clone()), &values(expected.sum.clone()));
            close(&values(actual.mean), &values(expected.mean));

            let gradients = (actual.sum * -0.125).backward();
            let reference_gradients = (expected.sum * -0.125).backward();
            assert_eq!(hidden.grad(&gradients).is_some(), track_hidden);
            assert_eq!(weight.grad(&gradients).is_some(), track_weight);
            if track_hidden {
                let dx = values(hidden.grad(&gradients).unwrap());
                close(
                    &dx,
                    &values(reference_hidden.grad(&reference_gradients).unwrap()),
                );
                assert_eq!(&dx[258 * 3..], &[0.0; 6]);
            }
            if track_weight {
                close(
                    &values(weight.grad(&gradients).unwrap()),
                    &values(reference_weight.grad(&reference_gradients).unwrap()),
                );
            }
        }
    }

    #[test]
    fn native_loss_keeps_extreme_and_invalid_target_semantics() {
        let device = Device::flex().autodiff();
        let mut batch = batch(&device, 3, 129);
        let hidden = Tensor::ones([2, TIME, 1], &device).require_grad();
        let weight = Tensor::from_data([[1e20_f32, 1e20, -1e20]], &device).require_grad();
        let mut validity = [[false; TIME]; 2];
        validity[0][0] = true;
        batch.target_validity = Tensor::from_data(validity, &device);
        batch.targets = Tensor::from_data([[1i32; TIME]; 2], (&device, DType::I32));
        batch.supervised_count = 1;
        let nll = try_nll(&hidden, &weight, &batch).unwrap().unwrap();
        close(&[nll.sum.into_scalar::<f32>()], &[std::f32::consts::LN_2]);

        let mut x = vec![1.0; 2 * TIME];
        x[1] = f32::NAN;
        let poisoned = Tensor::from_data(TensorData::new(x, [2, TIME, 1]), &device).require_grad();
        assert!(try_nll(&poisoned, &weight, &batch).unwrap().is_none());
        let dense = next_token_nll(linear(poisoned, weight.clone(), None), &batch).unwrap();
        close(
            &[dense.sum.clone().into_scalar::<f32>()],
            &[std::f32::consts::LN_2],
        );
        let poisoned_weight_gradient = weight.grad(&dense.sum.backward()).unwrap();
        assert!(
            values(poisoned_weight_gradient)
                .iter()
                .any(|value| !value.is_finite())
        );

        batch.target_validity = Tensor::from_data([[false; TIME]; 2], &device);
        let nll = try_nll(&hidden, &weight, &batch).unwrap().unwrap();
        assert_eq!(nll.sum.clone().into_scalar::<f32>(), 0.0);
        let gradients = nll.sum.backward();
        assert!(
            values(hidden.grad(&gradients).unwrap())
                .iter()
                .all(|&value| value == 0.0)
        );
        assert!(
            values(weight.grad(&gradients).unwrap())
                .iter()
                .all(|&value| value == 0.0)
        );

        batch.supervised_count = 0;
        assert!(matches!(
            try_nll(&hidden, &weight, &batch),
            Err(TrainingError::NoSupervisedTargets)
        ));
        batch.supervised_count = 1;
        batch.target_validity = Tensor::from_data([[true; TIME]; 2], &device);
        batch.targets = Tensor::from_data([[i64::MIN; TIME]; 2], (&device, DType::I64));
        assert!(try_nll(&hidden, &weight, &batch).unwrap().is_none());
    }

    #[test]
    fn projected_overflow_keeps_ieee_loss_and_gradients_on_the_native_path() {
        let device = Device::flex().autodiff();
        let mut batch = batch(&device, 3, 129);
        let mut validity = [[false; TIME]; 2];
        validity[0][0] = true;
        batch.target_validity = Tensor::from_data(validity, &device);
        batch.targets = Tensor::from_data([[1i32; TIME]; 2], (&device, DType::I32));
        batch.supervised_count = 1;
        let mut inputs = vec![1.0_f32; 2 * TIME];
        inputs[0] = 1e38;
        let hidden =
            Tensor::from_data(TensorData::new(inputs, [2, TIME, 1]), &device).require_grad();
        let negative = Tensor::from_data([[0.0_f32, 0.0, -4.0]], &device).require_grad();

        let projected = linear(hidden.clone(), negative.clone(), None);
        assert_eq!(
            &values(projected.clone())[..3],
            &[0.0, 0.0, f32::NEG_INFINITY]
        );
        let dense = next_token_nll(projected, &batch).unwrap();
        let native = try_nll(&hidden, &negative, &batch).unwrap().unwrap();
        close(
            &[native.sum.clone().into_scalar::<f32>()],
            &[std::f32::consts::LN_2],
        );
        close(&values(native.sum.clone()), &values(dense.sum.clone()));
        let native_grad = (native.sum * -0.25).backward();
        let dense_grad = (dense.sum * -0.25).backward();
        close(
            &values(hidden.grad(&native_grad).unwrap()),
            &values(hidden.grad(&dense_grad).unwrap()),
        );
        let dweight = values(negative.grad(&native_grad).unwrap());
        assert_ne!(dweight[1], 0.0);
        assert_eq!(dweight[2], 0.0);
        close(&dweight, &values(negative.grad(&dense_grad).unwrap()));

        batch.targets = Tensor::from_data([[2i32; TIME]; 2], (&device, DType::I32));
        let native = try_nll(&hidden, &negative, &batch).unwrap().unwrap();
        let dense = next_token_nll(linear(hidden.clone(), negative, None), &batch).unwrap();
        assert_eq!(native.sum.into_scalar::<f32>(), f32::INFINITY);
        assert_eq!(dense.sum.into_scalar::<f32>(), f32::INFINITY);

        for weights in [[0.0_f32, 0.0, 4.0], [-4.0, -4.0, -4.0]] {
            let weight = Tensor::from_data([weights], &device);
            let native = try_nll(&hidden, &weight, &batch).unwrap().unwrap();
            let dense = next_token_nll(linear(hidden.clone(), weight, None), &batch).unwrap();
            assert!(native.sum.into_scalar::<f32>().is_nan());
            assert!(dense.sum.into_scalar::<f32>().is_nan());
        }
    }

    #[test]
    fn exact_and_learned_paper_ratio_accept_the_same_unequal_group_as_dense() {
        let device = Device::flex().autodiff();
        let head = |model: &Decoder, batch: &TokenBatch| {
            let (hidden, weight) = model
                .training_vocabulary(batch.inputs.clone(), &batch.input_validity)
                .unwrap();
            assert!(try_nll(&hidden, &weight, batch).unwrap().is_some());
        };
        for attention in [
            AttentionConfig::Exact {},
            AttentionConfig::RacePaperRatio {
                semantics_version: 1,
                tables: 2,
                planes_per_table: 2,
                beta: PaperBeta::Learned {},
            },
        ] {
            let mut config = RunConfig::default();
            config.model.max_positions = TIME;
            config.model.width = 8;
            config.model.head_dim = 4;
            config.model.rotary_dim = 4;
            config.model.heads = 2;
            config.model.kv_heads = 2;
            config.model.ffn_width = 13;
            config.attention = attention;
            if matches!(attention, AttentionConfig::Exact {}) {
                config.execution.reference_budget_bytes = None;
            }
            let mut model = Decoder::init(&config, &device, 42, 99).unwrap();
            let batches = [batch(&device, 64, 129), batch(&device, 64, 17)];
            head(&model, &batches[0]);
            head(&model, &batches[1]);
            let reference = batches.each_ref().map(|batch| {
                let logits = model
                    .forward(batch.inputs.clone(), Some(&batch.input_validity), 0)
                    .unwrap();
                next_token_nll(logits, batch).unwrap()
            });
            let total = reference
                .iter()
                .map(|nll| nll.supervised_count)
                .sum::<usize>();
            let [first, second] = reference.map(|nll| nll.sum);
            let sum = first + second;
            let expectation = sum.clone().into_scalar::<f32>();
            let expected = GradientsParams::from_grads((sum / total as f32).backward(), &model);
            let (actual, metrics) = group_gradients(&model, &batches).unwrap();
            assert_eq!(metrics.metrics.supervised_count, total);
            close(&[metrics.metrics.nll_sum], &[expectation]);
            struct Compare<'a> {
                actual: &'a GradientsParams,
                expected: &'a GradientsParams,
                count: usize,
            }
            impl ModuleVisitor for Compare<'_> {
                fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                    let actual = self.actual.get::<D>(param.id);
                    let expected = self.expected.get::<D>(param.id);
                    assert_eq!(actual.is_some(), expected.is_some());
                    if let (Some(actual), Some(expected)) = (actual, expected) {
                        close(&values(actual), &values(expected));
                        self.count += 1;
                    }
                }
            }
            let mut compare = Compare {
                actual: &actual,
                expected: &expected,
                count: 0,
            };
            model.visit(&mut compare);
            assert!(compare.count > 0);
            assert_eq!(compare.count, metrics.metrics.gradient_tensors);

            let mut bad = batch(&device, 64, 129);
            bad.input_validity = Tensor::from_data([[false; TIME]; 2], &device);
            let logits = |model: &Decoder| {
                values(
                    model
                        .forward(
                            batches[0].inputs.clone(),
                            Some(&batches[0].input_validity),
                            0,
                        )
                        .unwrap(),
                )
            };
            let before = logits(&model);
            let mut optimizer = AdamWConfig::new().init();
            assert!(matches!(
                train_group(
                    &mut model,
                    &mut optimizer,
                    &[batch(&device, 64, 129), bad],
                    0.001
                ),
                Err(TrainingError::TargetWithoutInput)
            ));
            assert_eq!(logits(&model), before);
            assert_eq!(optimizer.to_record().len(), 0);
            let updated = train_group(&mut model, &mut optimizer, &batches, 0.001).unwrap();
            assert_eq!(updated.metrics.supervised_count, total);
            assert_ne!(logits(&model), before);
        }
    }
}
