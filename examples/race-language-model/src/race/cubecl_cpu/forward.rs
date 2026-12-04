//! Ordered FP32 prefix readout for independent CubeCL CPU batch/head streams.

use burn_cubecl::tensor::CubeTensor;
use cubecl::prelude::*;

use super::super::{RaceMode, readout::REPO_BUCKET_EPSILON};
use super::{Geometry, ReadoutBuffers, empty_f32, stream_launch};

pub(super) fn run(inputs: &ReadoutBuffers, geometry: &Geometry, mode: RaceMode) -> CubeTensor {
    let streams = geometry.streams();
    let (cubes, units) = stream_launch(&inputs.value, geometry);
    let scratch = empty_f32(&inputs.value, [streams, geometry.summary]);
    let output = empty_f32(&inputs.value, geometry.qkv);
    causal_forward::launch(
        &output.client,
        cubes,
        units,
        inputs.query.clone().into_tensor_arg(),
        inputs.key.clone().into_tensor_arg(),
        inputs.value.clone().into_tensor_arg(),
        inputs.validity.clone().into_tensor_arg(),
        scratch.into_tensor_arg(),
        output.clone().into_tensor_arg(),
        REPO_BUCKET_EPSILON,
        mode == RaceMode::PaperRatio,
    );
    output
}

#[cube(launch)]
fn causal_forward(
    query: &Tensor<f32>,
    key: &Tensor<f32>,
    value: &Tensor<f32>,
    validity: &Tensor<f32>,
    state: &mut Tensor<f32>,
    context: &mut Tensor<f32>,
    epsilon: f32,
    #[comptime] paper_ratio: bool,
) {
    // Each CPU unit owns one disjoint context and scratch stream per cube.
    let stream = ABSOLUTE_POS_X as usize;
    let heads = value.shape(1);
    if stream >= value.shape(0) * heads {
        terminate!();
    }
    let tokens = value.shape(2);
    let width = value.shape(3);
    let slots = query.shape(3);
    let stream_start = stream * tokens;
    let mask_start = (stream / heads) * tokens;
    let summary_cells = state.shape(1);
    let mass_start = stream * summary_cells;
    let weighted_start = mass_start + slots;

    for cell in 0..summary_cells {
        state[mass_start + cell] = 0.0;
    }

    for token in 0..tokens {
        let value_start = (stream_start + token) * width;
        if validity[mask_start + token] == 0.0 {
            write_zero_row(context, value_start, width);
            continue;
        }

        let assignment_start = (stream_start + token) * slots;
        for slot in 0..slots {
            let probability = key[assignment_start + slot];
            let mass = mass_start + slot;
            state[mass] += probability;
            let weighted = weighted_start + slot * width;
            for channel in 0..width {
                let cell = weighted + channel;
                state[cell] += probability * value[value_start + channel];
            }
        }

        // Insert the current key and value before reading its query.
        let mut denominator = 1.0f32;
        if comptime!(paper_ratio) {
            denominator = 0.0;
            for slot in 0..slots {
                denominator += query[assignment_start + slot] * state[mass_start + slot];
            }
        }
        if denominator == 0.0 {
            write_zero_row(context, value_start, width);
            continue;
        }

        for channel in 0..width {
            let mut sum = 0.0f32;
            for slot in 0..slots {
                let weighted = state[weighted_start + slot * width + channel];
                let contribution = if comptime!(paper_ratio) {
                    weighted
                } else {
                    weighted / (state[mass_start + slot] + epsilon)
                };
                sum += query[assignment_start + slot] * contribution;
            }
            context[value_start + channel] = sum / denominator;
        }
    }
}

#[cube]
fn write_zero_row(context: &mut Tensor<f32>, start: usize, width: usize) {
    for channel in 0..width {
        context[start + channel] = 0.0;
    }
}
