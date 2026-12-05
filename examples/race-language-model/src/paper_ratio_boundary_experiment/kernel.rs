//! Per-stream scans over interleaved slot summaries `[mass, weighted values...]`.

use rayon::prelude::*;

use super::{BLOCK, Geometry, SLOTS};

pub(super) struct Inputs<'a> {
    pub qkv: [&'a [f32]; 3],
    pub validity: Option<&'a [u8]>,
}

impl Inputs<'_> {
    fn stream(&self, geometry: Geometry, stream: usize) -> Inputs<'_> {
        let [_, heads, tokens, width] = geometry.dims;
        let [query, key, value] = self.qkv;
        Inputs {
            qkv: [
                lane(query, stream, tokens * SLOTS),
                lane(key, stream, tokens * SLOTS),
                lane(value, stream, tokens * width),
            ],
            validity: self.validity.map(|mask| lane(mask, stream / heads, tokens)),
        }
    }

    fn visible(&self, token: usize) -> bool {
        self.validity.is_none_or(|mask| mask[token] != 0)
    }

    fn update(&self, state: &mut [f32], token: usize, width: usize) {
        let [_, key, value] = self.qkv;
        let value = lane(value, token, width);
        for (&probability, slot) in lane(key, token, SLOTS)
            .iter()
            .zip(state.chunks_exact_mut(width + 1))
        {
            let (mass, weighted) = slot.split_first_mut().expect("slot includes mass");
            *mass += probability;
            for (weighted, &value) in weighted.iter_mut().zip(value) {
                *weighted += probability * value;
            }
        }
    }
}

pub(super) struct Forward {
    pub context: Vec<f32>,
    pub summaries: Vec<f32>,
    pub boundaries: Option<Vec<f32>>,
}

pub(super) fn forward(
    geometry: Geometry,
    inputs: Inputs<'_>,
    carry: Option<&[f32]>,
    save: bool,
) -> Forward {
    let [_, _, tokens, width] = geometry.dims;
    let mut context = vec![0.0; geometry.values];
    let mut summaries = vec![0.0; geometry.states];
    let mut boundaries = save.then(|| vec![0.0; geometry.states * geometry.blocks]);
    let streams = context
        .par_chunks_exact_mut(tokens * width)
        .zip(summaries.par_chunks_exact_mut(geometry.summary))
        .enumerate();
    let run = |stream, context: &mut [f32], summary: &mut [f32], boundaries: Option<&mut [f32]>| {
        scan(
            geometry,
            inputs.stream(geometry, stream),
            context,
            summary,
            carry.map(|carry| lane(carry, stream, geometry.summary)),
            boundaries,
        );
    };
    if let Some(boundaries) = &mut boundaries {
        streams
            .zip(boundaries.par_chunks_exact_mut(geometry.summary * geometry.blocks))
            .for_each(|((stream, (context, summary)), boundaries)| {
                run(stream, context, summary, Some(boundaries))
            });
    } else {
        streams.for_each(|(stream, (context, summary))| run(stream, context, summary, None));
    }
    Forward {
        context,
        summaries,
        boundaries,
    }
}

fn scan(
    geometry: Geometry,
    input: Inputs<'_>,
    context: &mut [f32],
    state: &mut [f32],
    carry: Option<&[f32]>,
    mut boundaries: Option<&mut [f32]>,
) {
    let [_, _, tokens, width] = geometry.dims;
    let mut any_valid = false;
    for token in 0..tokens {
        if token.is_multiple_of(BLOCK)
            && let Some(boundaries) = boundaries.as_deref_mut()
        {
            lane_mut(boundaries, token / BLOCK, geometry.summary).copy_from_slice(state);
        }
        if input.visible(token) {
            any_valid = true;
            input.update(state, token, width);
            read(
                lane(input.qkv[0], token, SLOTS),
                lane_mut(context, token, width),
                state,
                carry,
                #[cfg(all(test, feature = "tinystories-trial"))]
                None,
            );
        }
    }
    if let Some(carry) = carry {
        if any_valid {
            for (fresh, &carry) in state.iter_mut().zip(carry) {
                *fresh += carry;
            }
        } else {
            state.copy_from_slice(carry);
        }
    }
}

fn read(
    query: &[f32],
    output: &mut [f32],
    local: &[f32],
    carry: Option<&[f32]>,
    #[cfg(all(test, feature = "tinystories-trial"))] numerator: Option<&mut [f32]>,
) -> f32 {
    let slot_width = output.len() + 1;
    let total = |i: usize| carry.map_or(local[i], |previous| local[i] + previous[i]);
    let mut mass = 0.0;
    for (slot, &q) in query.iter().enumerate() {
        let begin = slot * slot_width;
        mass += q * total(begin);
        for (i, element) in output.iter_mut().enumerate() {
            *element += q * total(begin + i + 1);
        }
    }
    #[cfg(all(test, feature = "tinystories-trial"))]
    if let Some(numerator) = numerator {
        numerator.copy_from_slice(output);
    }
    if mass == 0.0 {
        output.fill(0.0);
    } else {
        for element in output {
            *element /= mass;
        }
    }
    mass
}

#[cfg(all(test, feature = "tinystories-trial"))]
pub(super) struct ReadSample {
    pub state: Vec<f32>,
    pub denominator: f32,
    pub numerator: Vec<f32>,
    pub context: Vec<f32>,
}

#[cfg(all(test, feature = "tinystories-trial"))]
pub(super) fn replay_sample(
    geometry: Geometry,
    inputs: &Inputs<'_>,
    tape: &[f32],
    stream: usize,
    row: usize,
) -> ReadSample {
    let input = inputs.stream(geometry, stream);
    let block = row / BLOCK;
    let block_index = stream * geometry.blocks + block;
    let mut state = lane(tape, block_index, geometry.summary).to_vec();
    let width = geometry.dims[3];
    for token in block * BLOCK..=row {
        if input.visible(token) {
            input.update(&mut state, token, width);
        }
    }
    let mut context = vec![0.0; width];
    let mut numerator = vec![0.0; width];
    let denominator = if input.visible(row) {
        read(
            lane(input.qkv[0], row, SLOTS),
            &mut context,
            &state,
            None,
            Some(&mut numerator),
        )
    } else {
        0.0
    };
    ReadSample {
        state,
        denominator,
        numerator,
        context,
    }
}

pub(super) fn backward(
    geometry: Geometry,
    input: Inputs<'_>,
    upstream: &[f32],
    boundaries: &[f32],
) -> [Vec<f32>; 3] {
    let [_, _, tokens, width] = geometry.dims;
    let stride = tokens * SLOTS;
    let value_stride = tokens * width;
    let mut dq = vec![0.0; geometry.assigned];
    let mut dk = vec![0.0; geometry.assigned];
    let mut dv = vec![0.0; geometry.values];
    dq.par_chunks_exact_mut(stride)
        .zip(dk.par_chunks_exact_mut(stride))
        .zip(dv.par_chunks_exact_mut(value_stride))
        .enumerate()
        .for_each(|(stream, ((dq, dk), dv))| {
            replay_stream(
                geometry,
                input.stream(geometry, stream),
                lane(upstream, stream, value_stride),
                lane(boundaries, stream, geometry.summary * geometry.blocks),
                [dq, dk, dv],
            )
        });
    [dq, dk, dv]
}

fn replay_stream(
    geometry: Geometry,
    input: Inputs<'_>,
    upstream: &[f32],
    boundaries: &[f32],
    [dq, dk, dv]: [&mut [f32]; 3],
) {
    let [_, _, tokens, width] = geometry.dims;
    let mut replay = vec![0.0; tokens.min(BLOCK) * geometry.summary];
    let mut suffix = vec![0.0; geometry.summary];
    let mut context = vec![0.0; width];
    for block in (0..geometry.blocks).rev() {
        let first = block * BLOCK;
        let length = (tokens - first).min(BLOCK);
        lane_mut(&mut replay, 0, geometry.summary).copy_from_slice(lane(
            boundaries,
            block,
            geometry.summary,
        ));
        for offset in 0..length {
            if offset > 0 {
                let from = (offset - 1) * geometry.summary;
                replay.copy_within(from..from + geometry.summary, offset * geometry.summary);
            }
            if input.visible(first + offset) {
                input.update(
                    lane_mut(&mut replay, offset, geometry.summary),
                    first + offset,
                    width,
                );
            }
        }
        for offset in (0..length).rev() {
            let token = first + offset;
            if !input.visible(token) {
                continue;
            }
            let [query, key, value] = input.qkv;
            let query = lane(query, token, SLOTS);
            let key = lane(key, token, SLOTS);
            let value = lane(value, token, width);
            let grad = lane(upstream, token, width);
            let dq = lane_mut(dq, token, SLOTS);
            let dk = lane_mut(dk, token, SLOTS);
            let dv = lane_mut(dv, token, width);
            let prefix = lane(&replay, offset, geometry.summary);
            context.fill(0.0);
            let denominator = read(
                query,
                &mut context,
                prefix,
                None,
                #[cfg(all(test, feature = "tinystories-trial"))]
                None,
            );
            let grad_context = dot(grad, &context);
            for slot in 0..SLOTS {
                let saved = lane(prefix, slot, width + 1);
                let (mass_grad, weighted_grad) = lane_mut(&mut suffix, slot, width + 1)
                    .split_first_mut()
                    .unwrap();
                if denominator != 0.0 {
                    let centered = saved[1..]
                        .iter()
                        .zip(&context)
                        .zip(grad)
                        .map(|((&u, &y), &g)| g * (u - saved[0] * y))
                        .sum::<f32>();
                    dq[slot] = centered / denominator;
                    let ratio = query[slot] / denominator;
                    *mass_grad -= ratio * grad_context;
                    for (sum, &g) in weighted_grad.iter_mut().zip(grad) {
                        *sum += ratio * g;
                    }
                }
                // Even a zero-overlap query's K/V can affect later queries.
                dk[slot] = *mass_grad + dot(weighted_grad, value);
                for (out, &g) in dv.iter_mut().zip(weighted_grad.iter()) {
                    *out += key[slot] * g;
                }
            }
        }
    }
}

fn lane<T>(slice: &[T], at: usize, width: usize) -> &[T] {
    &slice[at * width..(at + 1) * width]
}

fn lane_mut<T>(slice: &mut [T], at: usize, width: usize) -> &mut [T] {
    &mut slice[at * width..(at + 1) * width]
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}
