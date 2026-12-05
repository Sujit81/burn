//! Test-only audit of the actual experimental training prefix tape.

use std::cell::RefCell;

use burn::serde::Serialize;

use super::{BLOCK, Geometry, SLOTS, kernel};

const SCALED_TOLERANCE: f64 = 6e-5;
const FP64_TOLERANCE: f64 = 1e-12;

thread_local! {
    static OBSERVATIONS: RefCell<Option<Vec<LayerAudit>>> = const { RefCell::new(None) };
}

pub(crate) fn record<T>(forward: impl FnOnce() -> T) -> (T, Vec<LayerAudit>) {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            OBSERVATIONS.with(|slot| slot.replace(None));
        }
    }

    OBSERVATIONS.with(|slot| assert!(slot.replace(Some(Vec::new())).is_none()));
    let _reset = Reset;
    let result = forward();
    let layers = OBSERVATIONS.with(|slot| slot.take().unwrap());
    (result, layers)
}

pub(super) fn observe(geometry: Geometry, inputs: kernel::Inputs<'_>, run: &kernel::Forward) {
    OBSERVATIONS.with_borrow_mut(|slot| {
        if let Some(layers) = slot {
            layers.push(audit(geometry, &inputs, run));
        }
    });
}

#[derive(Debug, Default, Serialize)]
#[serde(crate = "burn::serde")]
struct StateErrors {
    mass_scaled_error: f64,
    weighted_scaled_error: f64,
}

impl StateErrors {
    fn observe(&mut self, actual: &[f32], reference: &[f64], abs: &[f64], slot_width: usize) {
        assert_eq!(actual.len(), reference.len());
        for (i, (&a, &r)) in actual.iter().zip(reference).enumerate() {
            if i.is_multiple_of(slot_width) {
                update_error(&mut self.mass_scaled_error, f64::from(a), r, r.abs());
            } else {
                update_error(&mut self.weighted_scaled_error, f64::from(a), r, abs[i]);
            }
        }
    }
}

#[derive(Debug, Default, Serialize)]
#[serde(crate = "burn::serde")]
pub(crate) struct LayerAudit {
    shape: [usize; 4],
    slots: usize,
    block_width: usize,
    blocks_per_stream: usize,
    pub(crate) boundary_states: usize,
    pub(crate) final_states: usize,
    pub(crate) sampled_queries: usize,
    pub(crate) sampled_valid_queries: usize,
    pub(crate) sampled_masked_queries: usize,
    pub(crate) all_masked_queries_zero: usize,
    summary_tape: StateErrors,
    summary_final: StateErrors,
    context_scaled_error: f64,
    denominator_scaled_error: f64,
    numerator_scaled_error: f64,
    minimum_valid_denominator: f64,
    direct_vs_slot_denominator_scaled_error: f64,
    direct_vs_slot_numerator_scaled_error: f64,
    direct_vs_slot_context_scaled_error: f64,
    bitwise_sampled_context_replay: bool,
    exact_padded_tail_state: bool,
}

fn update_error(max: &mut f64, actual: f64, reference: f64, scale: f64) {
    assert!(actual.is_finite() && reference.is_finite() && scale.is_finite());
    *max = max.max((actual - reference).abs() / (1.0 + scale));
}

fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits())
}

fn is_positive_zero(values: &[f32]) -> bool {
    values.iter().all(|x| x.to_bits() == 0)
}

fn row<T>(values: &[T], index: usize, width: usize) -> &[T] {
    &values[index * width..(index + 1) * width]
}

struct Weighted {
    denominator: f64,
    numerator: Vec<f64>,
    abs: Vec<f64>,
}

impl Weighted {
    fn zero(width: usize) -> Self {
        Self {
            denominator: 0.0,
            numerator: vec![0.0; width],
            abs: vec![0.0; width],
        }
    }

    fn pairwise(q: &[f32], keys: &[f32], values: &[f32], mask: &[u8], width: usize) -> Self {
        let mut weighted = Self::zero(width);
        for (token, &valid) in mask.iter().enumerate() {
            if valid == 0 {
                continue;
            }
            let k = row(keys, token, SLOTS);
            let affinity = q
                .iter()
                .zip(k)
                .map(|(&q, &k)| f64::from(q) * f64::from(k))
                .sum::<f64>();
            weighted.denominator += affinity;
            for (i, &v) in row(values, token, width).iter().enumerate() {
                let contribution = affinity * f64::from(v);
                weighted.numerator[i] += contribution;
                weighted.abs[i] += contribution.abs();
            }
        }
        weighted
    }

    fn contracted(q: &[f32], state: &[f64], width: usize) -> Self {
        let mut weighted = Self::zero(width);
        for (&q, slot) in q.iter().zip(state.chunks_exact(width + 1)) {
            let q = f64::from(q);
            weighted.denominator += q * slot[0];
            for (i, &v) in slot[1..].iter().enumerate() {
                weighted.numerator[i] += q * v;
            }
        }
        weighted
    }
}

fn audit(geometry: Geometry, inputs: &kernel::Inputs<'_>, run: &kernel::Forward) -> LayerAudit {
    let [batch, heads, tokens, width] = geometry.dims;
    let tape = run
        .boundaries
        .as_ref()
        .expect("training must save prefix tape");
    let mask = inputs.validity.expect("audit requires explicit validity");
    assert_eq!(mask.len(), batch * tokens);
    assert_eq!(tape.len(), geometry.states * geometry.blocks);
    assert_eq!(run.summaries.len(), geometry.states);
    assert_eq!(run.context.len(), geometry.values);

    let mut report = LayerAudit {
        shape: geometry.dims,
        slots: SLOTS,
        block_width: BLOCK,
        blocks_per_stream: geometry.blocks,
        minimum_valid_denominator: f64::INFINITY,
        bitwise_sampled_context_replay: true,
        exact_padded_tail_state: true,
        ..Default::default()
    };
    for stream in 0..geometry.streams {
        let mask = row(mask, stream / heads, tokens);
        let stream_q = row(inputs.qkv[0], stream, tokens * SLOTS);
        let stream_k = row(inputs.qkv[1], stream, tokens * SLOTS);
        let stream_v = row(inputs.qkv[2], stream, tokens * width);
        let stream_output = row(&run.context, stream, tokens * width);
        let final_state = row(&run.summaries, stream, geometry.summary);
        let slot_width = width + 1;
        let last_valid = mask.iter().rposition(|&valid| valid != 0);
        let first_pad = last_valid.map_or(0, |position| position + 1);
        let samples = [
            Some(0),
            Some(BLOCK - 1),
            Some(BLOCK),
            Some(2 * BLOCK - 1),
            Some(2 * BLOCK),
            last_valid,
            Some(first_pad),
            Some(tokens - 1),
        ];
        let mut sum = vec![0.0f64; geometry.summary];
        let mut absolute = vec![0.0f64; geometry.summary];
        for (position, &valid) in mask.iter().enumerate() {
            if position.is_multiple_of(BLOCK) {
                let boundary = row(
                    tape,
                    stream * geometry.blocks + position / BLOCK,
                    geometry.summary,
                );
                report
                    .summary_tape
                    .observe(boundary, &sum, &absolute, slot_width);
                report.boundary_states += 1;
                if position >= first_pad {
                    report.exact_padded_tail_state &= same_bits(boundary, final_state);
                }
            }
            let output = row(stream_output, position, width);
            if valid != 0 {
                let key = row(stream_k, position, SLOTS);
                let value = row(stream_v, position, width);
                for (slot, &k) in key.iter().enumerate() {
                    let k = f64::from(k);
                    let base = slot * slot_width;
                    sum[base] += k;
                    for (i, &v) in value.iter().enumerate() {
                        let index = base + i + 1;
                        let contribution = k * f64::from(v);
                        sum[index] += contribution;
                        absolute[index] += contribution.abs();
                    }
                }
                assert!(output.iter().all(|x| x.is_finite()));
            } else {
                assert!(
                    is_positive_zero(output),
                    "mask failed at stream {stream} row {position}"
                );
                report.all_masked_queries_zero += 1;
            }
            if !samples.contains(&Some(position)) {
                continue;
            }
            let actual = kernel::replay_sample(geometry, inputs, tape, stream, position);
            report.sampled_queries += 1;
            report.bitwise_sampled_context_replay &= same_bits(&actual.context, output);
            if valid == 0 {
                report.sampled_masked_queries += 1;
                assert_eq!(actual.denominator.to_bits(), 0);
                assert!(is_positive_zero(&actual.numerator));
                if position >= first_pad {
                    report.exact_padded_tail_state &= same_bits(&actual.state, final_state);
                }
                continue;
            }
            report.sampled_valid_queries += 1;
            let q = row(stream_q, position, SLOTS);
            let direct = Weighted::pairwise(q, stream_k, stream_v, &mask[..=position], width);
            let slot = Weighted::contracted(q, &sum, width);
            let denominator = f64::from(actual.denominator);
            assert!(denominator > 0.0 && direct.denominator > 0.0 && slot.denominator > 0.0);
            report.minimum_valid_denominator = report.minimum_valid_denominator.min(denominator);
            update_error(
                &mut report.denominator_scaled_error,
                denominator,
                direct.denominator,
                direct.denominator,
            );
            update_error(
                &mut report.direct_vs_slot_denominator_scaled_error,
                slot.denominator,
                direct.denominator,
                direct.denominator,
            );
            for (index, &observed_context) in output.iter().enumerate() {
                let reference = direct.numerator[index];
                let reference_context = reference / direct.denominator;
                update_error(
                    &mut report.numerator_scaled_error,
                    f64::from(actual.numerator[index]),
                    reference,
                    direct.abs[index],
                );
                update_error(
                    &mut report.context_scaled_error,
                    f64::from(observed_context),
                    reference_context,
                    reference_context.abs(),
                );
                update_error(
                    &mut report.direct_vs_slot_numerator_scaled_error,
                    slot.numerator[index],
                    reference,
                    direct.abs[index],
                );
                update_error(
                    &mut report.direct_vs_slot_context_scaled_error,
                    slot.numerator[index] / slot.denominator,
                    reference_context,
                    reference_context.abs(),
                );
            }
        }
        if last_valid.is_none() {
            assert!(is_positive_zero(final_state));
        }
        report
            .summary_final
            .observe(final_state, &sum, &absolute, slot_width);
        report.final_states += 1;
    }

    assert!(
        report.bitwise_sampled_context_replay && report.exact_padded_tail_state,
        "{report:?}"
    );
    assert!(report.minimum_valid_denominator.is_finite(), "{report:?}");
    for error in [
        report.summary_tape.mass_scaled_error,
        report.summary_tape.weighted_scaled_error,
        report.summary_final.mass_scaled_error,
        report.summary_final.weighted_scaled_error,
        report.context_scaled_error,
        report.denominator_scaled_error,
        report.numerator_scaled_error,
    ] {
        assert!(error <= SCALED_TOLERANCE, "{report:?}");
    }
    for error in [
        report.direct_vs_slot_denominator_scaled_error,
        report.direct_vs_slot_numerator_scaled_error,
        report.direct_vs_slot_context_scaled_error,
    ] {
        assert!(error <= FP64_TOLERANCE, "{report:?}");
    }
    report
}

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
pub(crate) struct CancellationAudit {
    shape: [usize; 4],
    workers: [usize; 2],
    valid_lane_zero: [usize; 5],
    all_invalid_lane: usize,
    fp32_q17_denominator: f32,
    fp32_q17_numerator: Vec<f32>,
    fp32_q17_context: Vec<f32>,
    fp64_q17_denominator: f64,
    fp64_q17_context: [f64; 2],
    worker_pool_parity_bitwise: bool,
    ignored_payload_parity_bitwise: bool,
    future_change_prefix_parity_bitwise: bool,
    layer: LayerAudit,
}

pub(crate) fn signed_cancellation() -> CancellationAudit {
    let shape = [2, 1, 33, 2];
    let geometry = Geometry::checked(shape).unwrap();
    let valid = [0, 15, 17, 31, 32];
    let unit = 0.125;
    let [batch, _, tokens, width] = shape;
    let mut mask = vec![0u8; batch * tokens];
    let mut qk = vec![f32::NAN; geometry.assigned];
    let mut values = vec![f32::NAN; geometry.values];
    for (i, &token) in valid.iter().enumerate() {
        mask[token] = 1;
        qk[token * SLOTS..(token + 1) * SLOTS].fill(unit);
        values[token * width..(token + 1) * width].copy_from_slice(&[
            [1.0, 2f32.powi(-24), -1.0, 0.0, 0.0][i],
            [1.0, 0.0, 1.0, 0.0, 0.0][i],
        ]);
    }
    let poison = || kernel::Inputs {
        qkv: [&qk, &qk, &values],
        validity: Some(&mask),
    };
    let run = |workers| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| kernel::forward(geometry, poison(), None, true))
    };
    let one = run(1);
    let three = run(3);
    let same_forward = |a: &kernel::Forward, b: &kernel::Forward| {
        same_bits(&a.context, &b.context)
            && same_bits(&a.summaries, &b.summaries)
            && same_bits(
                a.boundaries.as_ref().unwrap(),
                b.boundaries.as_ref().unwrap(),
            )
    };
    let worker_pool_parity_bitwise = same_forward(&one, &three);
    assert!(worker_pool_parity_bitwise);
    let sanitize = |x: &f32| if x.is_nan() { 0.0 } else { *x };
    let qk_clean: Vec<_> = qk.iter().map(sanitize).collect();
    let values_clean: Vec<_> = values.iter().map(sanitize).collect();
    let clean = kernel::forward(
        geometry,
        kernel::Inputs {
            qkv: [&qk_clean, &qk_clean, &values_clean],
            validity: Some(&mask),
        },
        None,
        true,
    );
    let ignored_payload_parity_bitwise = same_forward(&one, &clean);
    assert!(ignored_payload_parity_bitwise);

    let mut altered = values.clone();
    altered[32 * width] = 16384.0;
    let future = kernel::forward(
        geometry,
        kernel::Inputs {
            qkv: [&qk, &qk, &altered],
            validity: Some(&mask),
        },
        None,
        true,
    );
    let future_change_prefix_parity_bitwise =
        same_bits(&one.context[..32 * width], &future.context[..32 * width])
            && same_bits(
                one.boundaries.as_ref().unwrap(),
                future.boundaries.as_ref().unwrap(),
            );
    assert!(future_change_prefix_parity_bitwise);
    assert_ne!(
        one.context[32 * width].to_bits(),
        future.context[32 * width].to_bits()
    );

    let sample =
        kernel::replay_sample(geometry, &poison(), one.boundaries.as_ref().unwrap(), 0, 17);
    let direct = Weighted::pairwise(row(&qk, 17, SLOTS), &qk, &values, &mask[..18], width);
    let expected = [2f64.powi(-24) / 3.0, 2.0 / 3.0];
    let observed: Vec<_> = direct
        .numerator
        .iter()
        .map(|value| value / direct.denominator)
        .collect();
    assert_eq!(observed, expected);
    assert_eq!(direct.denominator, 9.0 / 8.0);
    assert_eq!(sample.denominator, 9.0 / 8.0);
    assert_eq!(sample.numerator, [0.0, 3.0 / 4.0]);
    assert_eq!(sample.context[0].to_bits(), 0);
    assert_eq!(sample.context[1].to_bits(), (2.0f32 / 3.0).to_bits());
    assert!(same_bits(&sample.context, row(&one.context, 17, width)));
    let layer = audit(geometry, &poison(), &one);
    CancellationAudit {
        shape,
        workers: [1, 3],
        valid_lane_zero: valid,
        all_invalid_lane: 1,
        fp32_q17_denominator: sample.denominator,
        fp32_q17_numerator: sample.numerator,
        fp32_q17_context: sample.context,
        fp64_q17_denominator: direct.denominator,
        fp64_q17_context: expected,
        worker_pool_parity_bitwise,
        ignored_payload_parity_bitwise,
        future_change_prefix_parity_bitwise,
        layer,
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn signed_cancellation_ignores_holes_and_matches_worker_pools() {
        super::signed_cancellation();
    }
}
