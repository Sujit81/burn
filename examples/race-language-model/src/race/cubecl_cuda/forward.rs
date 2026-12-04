//! Ordered FP32 causal prefix readout for independent CUDA batch/head streams.

use burn_cubecl::tensor::CubeTensor;
use cubecl::prelude::*;

use super::super::{RaceMode, readout::REPO_BUCKET_EPSILON};
use super::{Geometry, ReadoutBuffers, empty_f32};

pub(super) fn run(
    inputs: ReadoutBuffers,
    geometry: &Geometry,
    mode: RaceMode,
    (cubes, units): (CubeCount, CubeDim),
) -> (CubeTensor, CubeTensor, CubeTensor) {
    let [batch, heads, _, width] = geometry.qkv;
    let slots = geometry.slots;
    let context = empty_f32(&inputs.value, geometry.qkv);
    let mass = empty_f32(&inputs.value, [batch, heads, slots]);
    let weighted = empty_f32(&inputs.value, [batch, heads, slots, width]);
    let (previous_mass, previous_weighted) = inputs.previous.map_or((None, None), |(a, u)| {
        (Some(a.into_tensor_arg()), Some(u.into_tensor_arg()))
    });
    causal_forward::launch(
        &context.client,
        cubes,
        units,
        inputs.query.into_tensor_arg(),
        inputs.key.into_tensor_arg(),
        inputs.value.into_tensor_arg(),
        inputs.validity.into_tensor_arg(),
        previous_mass.into(),
        previous_weighted.into(),
        context.clone().into_tensor_arg(),
        mass.clone().into_tensor_arg(),
        weighted.clone().into_tensor_arg(),
        REPO_BUCKET_EPSILON,
        mode == RaceMode::PaperRatio,
    );
    (context, mass, weighted)
}

#[allow(clippy::too_many_arguments)]
#[cube(launch)]
fn causal_forward(
    query: &Tensor<f32>,
    key: &Tensor<f32>,
    value: &Tensor<f32>,
    validity: &Tensor<f32>,
    previous_mass: ComptimeOption<&Tensor<f32>>,
    previous_weighted: ComptimeOption<&Tensor<f32>>,
    context: &mut Tensor<f32>,
    mass: &mut Tensor<f32>,
    weighted: &mut Tensor<f32>,
    epsilon: f32,
    #[comptime] paper_ratio: bool,
) {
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
    let mass_start = stream * slots;
    let weighted_start = stream * slots * width;

    // Each unit owns its output rows and reuses the final summaries as local accumulators.
    for slot in 0..slots {
        mass[mass_start + slot] = 0.0;
        for channel in 0..width {
            weighted[weighted_start + slot * width + channel] = 0.0;
        }
    }

    let mut inserted = false;
    for token in 0..tokens {
        let value_start = (stream_start + token) * width;
        if validity[mask_start + token] == 0.0 {
            zero_row(context, value_start, width);
            continue;
        }
        inserted = true;
        let assignment_start = (stream_start + token) * slots;
        for slot in 0..slots {
            let probability = key[assignment_start + slot];
            mass[mass_start + slot] += probability;
            let bucket_start = weighted_start + slot * width;
            for channel in 0..width {
                weighted[bucket_start + channel] += probability * value[value_start + channel];
            }
        }

        // The read is inclusive. Combine the carry after the current local prefix,
        // keeping the same FP32 grouping as composed and native Flex chunking.
        let mut denominator = 1.0f32;
        if comptime!(paper_ratio) {
            denominator = 0.0;
            for slot in 0..slots {
                let cell = mass_start + slot;
                denominator +=
                    query[assignment_start + slot] * with_carry(mass, previous_mass, cell);
            }
        }
        if denominator == 0.0 {
            zero_row(context, value_start, width);
            continue;
        }

        for channel in 0..width {
            let mut sum = 0.0f32;
            for slot in 0..slots {
                let cell = weighted_start + slot * width + channel;
                let total = with_carry(weighted, previous_weighted, cell);
                let contribution = if comptime!(paper_ratio) {
                    total
                } else {
                    total / (with_carry(mass, previous_mass, mass_start + slot) + epsilon)
                };
                sum += query[assignment_start + slot] * contribution;
            }
            context[value_start + channel] = sum / denominator;
        }
    }

    #[comptime]
    if let ComptimeOption::Some(previous) = previous_mass {
        finish_summary(mass, previous, mass_start, slots, inserted);
    }
    #[comptime]
    if let ComptimeOption::Some(previous) = previous_weighted {
        finish_summary(weighted, previous, weighted_start, slots * width, inserted);
    }
}

#[cube]
fn zero_row(context: &mut Tensor<f32>, start: usize, width: usize) {
    for channel in 0..width {
        context[start + channel] = 0.0;
    }
}

#[cube]
fn with_carry(local: &Tensor<f32>, previous: ComptimeOption<&Tensor<f32>>, index: usize) -> f32 {
    let prefix = local[index];
    #[comptime]
    let total = match previous {
        ComptimeOption::Some(previous) => prefix + previous[index],
        ComptimeOption::None => prefix,
    };
    total
}

#[cube]
fn finish_summary(
    output: &mut Tensor<f32>,
    previous: &Tensor<f32>,
    start: usize,
    cells: usize,
    inserted: bool,
) {
    if inserted {
        for cell in start..start + cells {
            output[cell] += previous[cell];
        }
    } else {
        // An all-invalid stream preserves old bits, including negative zeros.
        for cell in start..start + cells {
            output[cell] = previous[cell];
        }
    }
}
