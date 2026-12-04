//! Bounded prefix replay and reverse suffix scan for the native Flex training context.

use burn::tensor::{Bool, DType, Tensor};
use rayon::prelude::*;

use super::native_flex::{
    float_window, insert_token, mask_window, unpack_float, unpack_mask, wrap_output,
};
use super::readout::REPO_BUCKET_EPSILON;
use super::{Assignments, RaceMode, ReferenceDimensions, ReferenceInputError, checked_product};

pub(super) const BACKWARD_CHUNK_TOKENS: usize = 16;

struct ReplayGeometry {
    tokens: usize,
    slots: usize,
    width: usize,
    summary: usize,
    checkpoints: usize,
    replay: usize,
}

impl ReplayGeometry {
    fn checked(dims: &ReferenceDimensions) -> Result<Self, ReferenceInputError> {
        let [_, _, tokens, width] = dims.qkv;
        let slots = dims.slots;
        let state_width = width
            .checked_add(1)
            .ok_or(ReferenceInputError::SizeOverflow)?;
        let summary = checked_product([slots, state_width])?;
        Ok(Self {
            tokens,
            slots,
            width,
            summary,
            checkpoints: checked_product([tokens.div_ceil(BACKWARD_CHUNK_TOKENS), summary])?,
            replay: checked_product([tokens.min(BACKWARD_CHUNK_TOKENS), summary])?,
        })
    }
}

/// Logical native forward and backward readout buffers. Assignment construction is separate.
/// Charge worst-case materializations and every batch/head stream's scratch even when Rayon
/// executes fewer streams simultaneously.
pub(super) fn training_readout_bytes(
    dims: &ReferenceDimensions,
    masked: bool,
) -> Result<usize, ReferenceInputError> {
    let [batch, heads, tokens, width] = dims.qkv;
    let replay = ReplayGeometry::checked(dims)?;
    let elements = [
        // Forward: Q/K copies, V copy and context, compact final A/U.
        // Backward: Q/K copies and gradients, V/upstream copies and V gradient.
        checked_product([6, batch, heads, tokens, replay.slots])?,
        checked_product([5, batch, heads, tokens, width])?,
        checked_product([batch, heads, replay.summary])?,
        // Exclusive chunk-start checkpoints, inclusive chunk-local replay, suffix, and one row.
        checked_product([batch, heads, replay.checkpoints])?,
        checked_product([batch, heads, replay.replay])?,
        checked_product([batch, heads, replay.summary])?,
        checked_product([batch, heads, width])?,
    ];
    let mask_bytes = checked_product([2 * usize::from(masked), batch, tokens])?;
    elements
        .into_iter()
        .try_fold(0usize, usize::checked_add)
        .and_then(|count| count.checked_mul(DType::F32.size()))
        .and_then(|bytes| bytes.checked_add(mask_bytes))
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or(ReferenceInputError::SizeOverflow)
}

/// Differentiate an admitted, uncarried Flex readout. Returned gradients are for the
/// query assignments, key assignments, and values, respectively.
pub(super) fn causal_backward(
    assignments: Assignments,
    value: Tensor<4>,
    validity: Option<&Tensor<2, Bool>>,
    mode: RaceMode,
    gradient: Tensor<4>,
    dims: &ReferenceDimensions,
) -> Result<[Tensor<4>; 3], ReferenceInputError> {
    let [batch, heads, tokens, width] = dims.qkv;
    let geometry = ReplayGeometry::checked(dims)?;
    let slots = geometry.slots;
    let assignment_stride = checked_product([tokens, slots])?;
    let value_stride = checked_product([tokens, width])?;
    let assignment_len = checked_product([batch, heads, assignment_stride])?;
    let value_len = checked_product([batch, heads, value_stride])?;

    let query = unpack_float(assignments.query, "query assignments")?;
    let key = unpack_float(assignments.key, "key assignments")?;
    let value = unpack_float(value, "value")?;
    let gradient = unpack_float(gradient, "context gradient")?;
    let validity = validity.map(unpack_mask).transpose()?;
    let query = float_window(&query, "query assignments")?;
    let key = float_window(&key, "key assignments")?;
    let value = float_window(&value, "value")?;
    let gradient = float_window(&gradient, "context gradient")?;
    let validity = validity.as_ref().map(mask_window).transpose()?;

    let mut query_gradient = vec![0.0; assignment_len];
    let mut key_gradient = vec![0.0; assignment_len];
    let mut value_gradient = vec![0.0; value_len];
    query_gradient
        .par_chunks_exact_mut(assignment_stride)
        .zip(key_gradient.par_chunks_exact_mut(assignment_stride))
        .zip(value_gradient.par_chunks_exact_mut(value_stride))
        .enumerate()
        .for_each(
            |(stream, ((query_gradient, key_gradient), value_gradient))| {
                let assignments = stream * assignment_stride..(stream + 1) * assignment_stride;
                let values = stream * value_stride..(stream + 1) * value_stride;
                let mask_start = (stream / heads) * tokens;
                backward_stream(
                    &geometry,
                    mode,
                    StreamInputs {
                        query: &query[assignments.clone()],
                        key: &key[assignments],
                        value: &value[values.clone()],
                        gradient: &gradient[values],
                        validity: validity.map(|mask| &mask[mask_start..mask_start + tokens]),
                    },
                    StreamGradients {
                        query: query_gradient,
                        key: key_gradient,
                        value: value_gradient,
                    },
                );
            },
        );

    let assignment_shape = [batch, heads, tokens, slots];
    Ok([
        wrap_output(query_gradient, assignment_shape),
        wrap_output(key_gradient, assignment_shape),
        wrap_output(value_gradient, dims.qkv),
    ])
}

struct StreamInputs<'a> {
    query: &'a [f32],
    key: &'a [f32],
    value: &'a [f32],
    gradient: &'a [f32],
    validity: Option<&'a [u8]>,
}

impl StreamInputs<'_> {
    fn valid(&self, token: usize) -> bool {
        self.validity.is_none_or(|mask| mask[token] != 0)
    }

    fn insert(&self, token: usize, state: &mut [f32], geometry: &ReplayGeometry) {
        if self.valid(token) {
            let (mass, weighted) = state.split_at_mut(geometry.slots);
            insert_token(
                mass,
                weighted,
                row(self.key, token, geometry.slots),
                row(self.value, token, geometry.width),
            );
        }
    }
}

struct StreamGradients<'a> {
    query: &'a mut [f32],
    key: &'a mut [f32],
    value: &'a mut [f32],
}

fn backward_stream(
    geometry: &ReplayGeometry,
    mode: RaceMode,
    inputs: StreamInputs<'_>,
    gradients: StreamGradients<'_>,
) {
    let ReplayGeometry {
        tokens,
        slots,
        width,
        summary,
        ..
    } = *geometry;
    let mut boundaries = vec![0.0; geometry.checkpoints];
    let mut replay = vec![0.0; geometry.replay];
    let mut suffix = vec![0.0; summary];
    let mut context_row = vec![0.0; width];

    // Checkpoints are exclusive states. Rerun the same ordered additions as forward so
    // replay never has to recover a prefix by subtracting from a larger sum.
    for (chunk, end) in (BACKWARD_CHUNK_TOKENS..tokens)
        .step_by(BACKWARD_CHUNK_TOKENS)
        .enumerate()
    {
        let (earlier, later) = boundaries.split_at_mut((chunk + 1) * summary);
        let state = &mut later[..summary];
        state.copy_from_slice(row(earlier, chunk, summary));
        for token in end - BACKWARD_CHUNK_TOKENS..end {
            inputs.insert(token, state, geometry);
        }
    }

    for (chunk, beginning) in (0..tokens).step_by(BACKWARD_CHUNK_TOKENS).enumerate().rev() {
        let length = (tokens - beginning).min(BACKWARD_CHUNK_TOKENS);
        for offset in 0..length {
            let (earlier, later) = replay.split_at_mut(offset * summary);
            let state = &mut later[..summary];
            let previous = if offset == 0 {
                row(&boundaries, chunk, summary)
            } else {
                row(earlier, offset - 1, summary)
            };
            state.copy_from_slice(previous);
            inputs.insert(beginning + offset, state, geometry);
        }

        for offset in (0..length).rev() {
            let token = beginning + offset;
            // An invalid row has neither a local readout derivative nor a K/V insertion.
            // The suffix still passes through it to earlier valid tokens.
            if !inputs.valid(token) {
                continue;
            }
            let query = row(inputs.query, token, slots);
            let upstream = row(inputs.gradient, token, width);
            let prefix = row(&replay, offset, summary);
            let query_gradient = row_mut(gradients.query, token, slots);
            match mode {
                RaceMode::PaperRatio => {
                    paper_adjoints(
                        query,
                        upstream,
                        prefix,
                        &mut suffix,
                        query_gradient,
                        &mut context_row,
                    );
                }
                RaceMode::RepoBucketMean => {
                    repo_adjoints(query, upstream, prefix, &mut suffix, query_gradient);
                }
            }
            // A valid key/value influences later queries even if its own query has zero overlap.
            distribute_suffix(
                &suffix,
                row(inputs.key, token, slots),
                row(inputs.value, token, width),
                row_mut(gradients.key, token, slots),
                row_mut(gradients.value, token, width),
            );
        }
    }
}

fn row(values: &[f32], token: usize, width: usize) -> &[f32] {
    &values[token * width..(token + 1) * width]
}

fn row_mut(values: &mut [f32], token: usize, width: usize) -> &mut [f32] {
    &mut values[token * width..(token + 1) * width]
}

fn paper_adjoints(
    query: &[f32],
    upstream: &[f32],
    prefix: &[f32],
    suffix: &mut [f32],
    query_gradient: &mut [f32],
    context: &mut [f32],
) {
    let width = context.len();
    let (mass, weighted) = prefix.split_at(query.len());
    let denominator = dot(query, mass);
    if denominator == 0.0 {
        return;
    }

    context.fill(0.0);
    for (&probability, weighted) in query.iter().zip(weighted.chunks_exact(width)) {
        for (context, &value) in context.iter_mut().zip(weighted) {
            *context += probability * value;
        }
    }
    for context in context.iter_mut() {
        *context /= denominator;
    }
    let adjoint_context = dot(upstream, context);
    let (mass_suffix, weighted_suffix) = suffix.split_at_mut(query.len());
    for (slot, &probability) in query.iter().enumerate() {
        // Differentiate the quotient in terms of its output and avoid squaring the mass.
        let centered = row(weighted, slot, width)
            .iter()
            .zip(context.iter())
            .zip(upstream)
            .map(|((&u, &y), &g)| g * (u - mass[slot] * y))
            .sum::<f32>();
        query_gradient[slot] = centered / denominator;
        let scale = probability / denominator;
        mass_suffix[slot] -= scale * adjoint_context;
        for (suffix, &g) in row_mut(weighted_suffix, slot, width)
            .iter_mut()
            .zip(upstream)
        {
            *suffix += scale * g;
        }
    }
}

fn repo_adjoints(
    query: &[f32],
    upstream: &[f32],
    prefix: &[f32],
    suffix: &mut [f32],
    query_gradient: &mut [f32],
) {
    let width = upstream.len();
    let (mass, weighted) = prefix.split_at(query.len());
    let (mass_suffix, weighted_suffix) = suffix.split_at_mut(query.len());
    for (slot, &probability) in query.iter().enumerate() {
        let denominator = mass[slot] + REPO_BUCKET_EPSILON;
        let mean_adjoint = row(weighted, slot, width)
            .iter()
            .zip(upstream)
            .map(|(&u, &g)| (u / denominator) * g)
            .sum::<f32>();
        query_gradient[slot] = mean_adjoint;
        let scale = probability / denominator;
        mass_suffix[slot] -= scale * mean_adjoint;
        for (suffix, &g) in row_mut(weighted_suffix, slot, width)
            .iter_mut()
            .zip(upstream)
        {
            *suffix += scale * g;
        }
    }
}

fn distribute_suffix(
    suffix: &[f32],
    key: &[f32],
    value: &[f32],
    key_gradient: &mut [f32],
    value_gradient: &mut [f32],
) {
    let width = value.len();
    let (mass_suffix, weighted_suffix) = suffix.split_at(key.len());
    for (slot, &probability) in key.iter().enumerate() {
        let weighted = row(weighted_suffix, slot, width);
        key_gradient[slot] = mass_suffix[slot] + dot(weighted, value);
        for (value_gradient, &suffix) in value_gradient.iter_mut().zip(weighted) {
            *value_gradient += probability * suffix;
        }
    }
}

fn dot(left: &[f32], right: &[f32]) -> f32 {
    left.iter().zip(right).map(|(&x, &y)| x * y).sum()
}

#[cfg(test)]
mod tests {
    use burn::tensor::Device;

    use super::*;

    #[test]
    fn zero_overlap_query_passes_future_suffix_across_a_poisoned_chunk_boundary() {
        const LAST: usize = BACKWARD_CHUNK_TOKENS;
        const TOKENS: usize = LAST + 1;
        let device = Device::flex();
        let options = (&device, DType::F32);
        let dims = ReferenceDimensions {
            qkv: [1, 1, TOKENS, 1],
            planes: [1, 1, 1],
            buckets_per_table: 2,
            slots: 2,
            estimated_bytes: 0,
        };
        let mut query = [[f32::NAN; 2]; TOKENS];
        let mut key = [[f32::NAN; 2]; TOKENS];
        let mut value = [[f32::NAN]; TOKENS];
        let mut upstream = [[f32::NAN]; TOKENS];
        let mut valid = [false; TOKENS];
        query[0] = [0.0, 1.0];
        query[LAST] = [1.0, 0.0];
        key[0] = [1.0, 0.0];
        key[LAST] = [1.0, 0.0];
        value[0] = [2.0];
        value[LAST] = [6.0];
        upstream[0] = [17.0];
        upstream[LAST] = [1.0];
        valid[0] = true;
        valid[LAST] = true;
        let assignments = Assignments {
            query: Tensor::from_data([[query]], options),
            key: Tensor::from_data([[key]], options),
        };
        let value = Tensor::from_data([[value]], options);
        let upstream = Tensor::from_data([[upstream]], options);
        let valid = Tensor::<2, Bool>::from_data([valid], &device);
        let [q, k, v] = causal_backward(
            assignments,
            value,
            Some(&valid),
            RaceMode::PaperRatio,
            upstream,
            &dims,
        )
        .unwrap()
        .map(Tensor::into_data);

        // The first readout has zero overlap. The last is the mean of 2 and 6,
        // and it is the only row that differentiates either insertion.
        let mut expected_key = [0.0; 2 * TOKENS];
        expected_key[0] = -1.0;
        expected_key[2 * LAST] = 1.0;
        let mut expected_value = [0.0; TOKENS];
        expected_value[0] = 0.5;
        expected_value[LAST] = 0.5;
        assert_eq!(q.as_slice::<f32>().unwrap(), [0.0; 2 * TOKENS]);
        assert_eq!(k.as_slice::<f32>().unwrap(), expected_key);
        assert_eq!(v.as_slice::<f32>().unwrap(), expected_value);
    }
}
