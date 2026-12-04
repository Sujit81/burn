//! Device-local FP32 chunk replay and suffix adjoints.

use burn_cubecl::tensor::CubeTensor;
use cubecl::{cube, prelude::*};

use super::super::{RaceMode, readout::REPO_BUCKET_EPSILON};
use super::{CHUNK_TOKENS, Geometry, ReadoutBuffers, empty_f32, stream_launch};

pub(super) fn run(
    inputs: &ReadoutBuffers,
    gradient: CubeTensor,
    geometry: &Geometry,
    mode: RaceMode,
) -> [CubeTensor; 3] {
    let like = &inputs.value;
    let streams = geometry.streams();
    let width = geometry.qkv[3];
    let summary = geometry.summary;
    let query_grad = empty_f32(like, geometry.assignment_shape());
    let key_grad = empty_f32(like, geometry.assignment_shape());
    let value_grad = empty_f32(like, geometry.qkv);
    let checkpoints = empty_f32(like, [streams, geometry.chunks, summary]);
    let replay = empty_f32(like, [streams, geometry.replay_rows, summary]);
    let suffix = empty_f32(like, [streams, summary]);
    let context_row = empty_f32(like, [streams, width]);

    let (cubes, units) = stream_launch(like, geometry);
    backward_kernel::launch(
        &like.client,
        cubes,
        units,
        inputs.query.clone().into_tensor_arg(),
        inputs.key.clone().into_tensor_arg(),
        inputs.value.clone().into_tensor_arg(),
        inputs.validity.clone().into_tensor_arg(),
        gradient.into_tensor_arg(),
        query_grad.clone().into_tensor_arg(),
        key_grad.clone().into_tensor_arg(),
        value_grad.clone().into_tensor_arg(),
        checkpoints.into_tensor_arg(),
        replay.into_tensor_arg(),
        suffix.into_tensor_arg(),
        context_row.into_tensor_arg(),
        REPO_BUCKET_EPSILON,
        mode == RaceMode::PaperRatio,
        CHUNK_TOKENS,
    );
    [query_grad, key_grad, value_grad]
}

#[allow(clippy::too_many_arguments)]
#[cube(launch)]
fn backward_kernel(
    query: &Tensor<f32>,
    key: &Tensor<f32>,
    value: &Tensor<f32>,
    validity: &Tensor<f32>,
    gradient: &Tensor<f32>,
    query_grad: &mut Tensor<f32>,
    key_grad: &mut Tensor<f32>,
    value_grad: &mut Tensor<f32>,
    checkpoints: &mut Tensor<f32>,
    replay: &mut Tensor<f32>,
    suffix: &mut Tensor<f32>,
    context_row: &mut Tensor<f32>,
    repo_epsilon: f32,
    #[comptime] paper_ratio: bool,
    #[comptime] chunk_tokens: usize,
) {
    // A single unit owns all writable buffers for its batch/head stream.
    let stream = ABSOLUTE_POS_X as usize;
    let heads = value.shape(1);
    if stream >= value.shape(0) * heads {
        terminate!();
    }
    let tokens = value.shape(2);
    let width = value.shape(3);
    let slots = key.shape(3);
    let chunks = checkpoints.shape(1);
    let summary = checkpoints.shape(2);
    let replay_rows = replay.shape(1);
    let token_base = stream * tokens;
    let mask_base = (stream / heads) * tokens;
    let checkpoint_base = stream * chunks * summary;
    let replay_base = stream * replay_rows * summary;
    let suffix_base = stream * summary;

    for idx in 0..summary {
        checkpoints[checkpoint_base + idx] = 0.0;
        suffix[suffix_base + idx] = 0.0;
    }

    // Store the exclusive A/U prefix at each chunk start. Use the same ordered
    // inserts as forward so no prefix is recovered by subtraction.
    for chunk in 1..chunks {
        let current = checkpoint_base + chunk * summary;
        for idx in 0..summary {
            checkpoints[current + idx] = checkpoints[current - summary + idx];
        }
        let begin = (chunk - 1) * chunk_tokens;
        for offset in 0..chunk_tokens {
            let token = begin + offset;
            if validity[mask_base + token] != 0.0 {
                insert_token(
                    key,
                    value,
                    checkpoints,
                    current,
                    token_base + token,
                    slots,
                    width,
                );
            }
        }
    }

    for reverse_chunk in 0..chunks {
        let chunk = chunks - 1 - reverse_chunk;
        let begin = chunk * chunk_tokens;
        let remaining = tokens - begin;
        let length = if remaining < replay_rows {
            remaining
        } else {
            replay_rows
        };

        // Reuse the same scratch rows for every chunk, replaying only this chunk's
        // inclusive prefixes from its saved boundary.
        for offset in 0..length {
            let token = begin + offset;
            let current = replay_base + offset * summary;
            for idx in 0..summary {
                replay[current + idx] = if offset == 0 {
                    checkpoints[checkpoint_base + chunk * summary + idx]
                } else {
                    replay[current - summary + idx]
                };
            }
            if validity[mask_base + token] != 0.0 {
                insert_token(
                    key,
                    value,
                    replay,
                    current,
                    token_base + token,
                    slots,
                    width,
                );
            }
        }

        for reverse_offset in 0..length {
            let offset = length - 1 - reverse_offset;
            let token = begin + offset;
            let indices = Row {
                assignment: (token_base + token) * slots,
                value: (token_base + token) * width,
                prefix: replay_base + offset * summary,
                suffix: suffix_base,
                context: stream * width,
                slots,
                width,
            };
            // The gradient buffers are uninitialized. An invalid row has zero
            // local gradients and leaves the suffix intact for earlier tokens.
            for slot in 0..slots {
                query_grad[indices.assignment + slot] = 0.0;
                key_grad[indices.assignment + slot] = 0.0;
            }
            for coordinate in 0..width {
                value_grad[indices.value + coordinate] = 0.0;
            }
            if validity[mask_base + token] != 0.0 {
                if comptime!(paper_ratio) {
                    paper_adjoints(
                        query,
                        gradient,
                        replay,
                        suffix,
                        context_row,
                        query_grad,
                        &indices,
                    );
                } else {
                    repo_adjoints(
                        query,
                        gradient,
                        replay,
                        suffix,
                        query_grad,
                        &indices,
                        repo_epsilon,
                    );
                }
                // Future queries can differentiate this insertion even if this query has zero overlap.
                distribute_suffix(key, value, suffix, key_grad, value_grad, &indices);
            }
        }
    }
}

#[cube]
fn insert_token(
    key: &Tensor<f32>,
    value: &Tensor<f32>,
    state: &mut Tensor<f32>,
    state_base: usize,
    token: usize,
    slots: usize,
    width: usize,
) {
    for slot in 0..slots {
        let probability = key[token * slots + slot];
        state[state_base + slot] += probability;
        let weighted = state_base + slots + slot * width;
        for coordinate in 0..width {
            state[weighted + coordinate] += probability * value[token * width + coordinate];
        }
    }
}

#[derive(CubeType)]
struct Row {
    assignment: usize,
    value: usize,
    prefix: usize,
    suffix: usize,
    context: usize,
    slots: usize,
    width: usize,
}

#[cube]
fn paper_adjoints(
    query: &Tensor<f32>,
    gradient: &Tensor<f32>,
    replay: &mut Tensor<f32>,
    suffix: &mut Tensor<f32>,
    context: &mut Tensor<f32>,
    query_grad: &mut Tensor<f32>,
    row: &Row,
) {
    let mut denominator = 0.0f32;
    for slot in 0..row.slots {
        denominator += query[row.assignment + slot] * replay[row.prefix + slot];
    }
    if denominator != 0.0 {
        let mut output_adjoint = 0.0f32;
        for coordinate in 0..row.width {
            let mut numerator = 0.0f32;
            for slot in 0..row.slots {
                let weighted = row.prefix + row.slots + slot * row.width;
                numerator += query[row.assignment + slot] * replay[weighted + coordinate];
            }
            let output = numerator / denominator;
            context[row.context + coordinate] = output;
            output_adjoint += gradient[row.value + coordinate] * output;
        }
        for slot in 0..row.slots {
            let mass = replay[row.prefix + slot];
            let scale = query[row.assignment + slot] / denominator;
            suffix[row.suffix + slot] -= scale * output_adjoint;
            let weighted = row.prefix + row.slots + slot * row.width;
            let weighted_grad = row.suffix + row.slots + slot * row.width;
            let mut centered = 0.0f32;
            for coordinate in 0..row.width {
                let upstream = gradient[row.value + coordinate];
                let output = context[row.context + coordinate];
                centered += upstream * (replay[weighted + coordinate] - mass * output);
                suffix[weighted_grad + coordinate] += scale * upstream;
            }
            query_grad[row.assignment + slot] = centered / denominator;
        }
    }
}

#[cube]
fn repo_adjoints(
    query: &Tensor<f32>,
    gradient: &Tensor<f32>,
    replay: &mut Tensor<f32>,
    suffix: &mut Tensor<f32>,
    query_grad: &mut Tensor<f32>,
    row: &Row,
    epsilon: f32,
) {
    for slot in 0..row.slots {
        let denominator = replay[row.prefix + slot] + epsilon;
        let scale = query[row.assignment + slot] / denominator;
        let weighted = row.prefix + row.slots + slot * row.width;
        let weighted_grad = row.suffix + row.slots + slot * row.width;
        let mut mean_adjoint = 0.0f32;
        for coordinate in 0..row.width {
            let upstream = gradient[row.value + coordinate];
            mean_adjoint += (replay[weighted + coordinate] / denominator) * upstream;
            suffix[weighted_grad + coordinate] += scale * upstream;
        }
        query_grad[row.assignment + slot] = mean_adjoint;
        suffix[row.suffix + slot] -= scale * mean_adjoint;
    }
}

#[cube]
fn distribute_suffix(
    key: &Tensor<f32>,
    value: &Tensor<f32>,
    suffix: &mut Tensor<f32>,
    key_grad: &mut Tensor<f32>,
    value_grad: &mut Tensor<f32>,
    row: &Row,
) {
    for slot in 0..row.slots {
        let probability = key[row.assignment + slot];
        let weighted_grad = row.suffix + row.slots + slot * row.width;
        let mut weighted_adjoint = 0.0f32;
        for coordinate in 0..row.width {
            let d_weighted = suffix[weighted_grad + coordinate];
            weighted_adjoint += d_weighted * value[row.value + coordinate];
            value_grad[row.value + coordinate] += probability * d_weighted;
        }
        key_grad[row.assignment + slot] = suffix[row.suffix + slot] + weighted_adjoint;
    }
}
