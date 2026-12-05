//! Score frozen final-layer mass and content counterfactuals on identical targets.

use race_language_model::model::quality_probe::{LastLayerCapture, SketchBank, replay_last_layer};

use super::*;
use oracle::recency::{HeadEvidence, RECENT_WINDOW};

const LOGIT_TOLERANCE: f64 = 2e-4;
const NLL_TOLERANCE: f64 = 2e-4;
const TOTAL_QUERIES: usize = 72;
const PRIMARY_QUERIES: usize = 51;

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
pub(super) struct Score {
    pub(super) nll: f64,
    greedy_id: usize,
}

pub(super) fn score(logits: &[f32], target: u32) -> Result<Score, Box<dyn Error>> {
    let target = usize::try_from(target)?;
    if target >= logits.len() || logits.iter().any(|logit| !logit.is_finite()) {
        return Err("recency scoring requires finite vocabulary logits and a legal target".into());
    }
    let greedy_id = (1..logits.len()).fold(0, |best, next| {
        if logits[next] > logits[best] {
            next
        } else {
            best
        }
    });
    let max = f64::from(logits[greedy_id]);
    let total = logits
        .iter()
        .map(|&logit| (f64::from(logit) - max).exp())
        .sum::<f64>();
    let nll = total.ln() + (max - f64::from(logits[target]));
    if !nll.is_finite() {
        return Err("recency scoring produced nonfinite target NLL".into());
    }
    Ok(Score { nll, greedy_id })
}

fn stage_attribution(
    capture: &LastLayerCapture,
    bank: &SketchBank,
    queries: &[usize],
    head_evidence: &mut [Vec<HeadEvidence>],
) -> Result<[Vec<f32>; 4], Box<dyn Error>> {
    let [heads, _, width] = capture.shape;
    let mut replacement =
        std::array::from_fn(|_| Vec::with_capacity(heads * queries.len() * width));
    for head in 0..heads {
        let projection = oracle::Head::new(&capture.projected, capture.shape, head);
        let directions = projection.directions();
        let sketch = oracle::SketchRows::new(&directions, bank, width);
        for (&position, evidence) in queries.iter().zip(&mut *head_evidence) {
            let attribution =
                projection.recency_attribution(head, position, &directions, &sketch, bank)?;
            evidence.push(attribution.evidence);
            for (arm, rows) in replacement.iter_mut().zip(attribution.replacement) {
                arm.extend(rows.into_iter().map(|value| value as f32));
            }
        }
    }
    Ok(replacement)
}

fn replay_comparison(native: &[f32], recombined: &[f32]) -> (f64, f64) {
    native
        .iter()
        .zip(recombined)
        .fold((0.0f64, 0.0f64), |(max_abs, max_ratio), (&a, &b)| {
            let abs = (f64::from(a) - f64::from(b)).abs();
            (
                max_abs.max(abs),
                max_ratio.max(abs / (LOGIT_TOLERANCE * (1.0 + f64::from(a).abs()))),
            )
        })
}

pub(super) fn run(
    out: &mut impl Write,
    spec: &ProbeSpec,
    digest: &str,
    start: Instant,
) -> Result<(), Box<dyn Error>> {
    emit(
        out,
        json!({
            "event": "probe_start",
            "schema_version": 1,
            "run_id": spec.run_id,
            "resolved_spec_sha256": digest,
            "resolved_spec": spec,
            "scope": "frozen final-layer FP32 decoder replay with FP64 causal contexts",
            "kernel": "ordinary plain Flex composed source forward",
            "source_context_tolerance": "6e-5 * (1 + abs(FP64 reference))",
            "downstream_substitutions": true,
            "logits_nll_measured": true,
            "recency_protocol": {
                "executed_arms": RECENCY_ARMS,
                "recent_window": RECENT_WINDOW,
                "last_layer_only": true,
                "recombined_logit_tolerance": "2e-4 * (1 + abs(ordinary FP32 logit))",
                "recombined_nll_abs_tolerance": NLL_TOLERANCE,
                "target_loss": "teacher-forced FP64 stable vocabulary log-sum-exp over FP32 logits",
                "primary": "zero-based queries with at least one key older than the recent window",
                "budget": spec.budget,
            },
        }),
    )?;
    let sources = spec.load_sources()?;
    let tokens = load_inputs(spec, start)?;
    let verified_models: Vec<_> = sources.models.iter().map(BoundModel::receipt).collect();
    let (mut queries, mut primary, mut head_queries) = (0, 0, 0);
    for (index, (registered, binding)) in spec.captures.iter().zip(&sources.captures).enumerate() {
        ensure_time(start, spec)?;
        let source = &sources.models[binding.model_index];
        let model = &source.loaded.decoder;
        let banks = sketch_banks(model)?;
        let bank = banks
            .last()
            .ok_or("missing frozen last-layer sketch bank")?;
        let positions = &registered.input.query_rows;
        let batch = capture_batch(source, &registered.input, &tokens[index])?;
        let mut evidence: Vec<_> = positions.iter().map(|_| Vec::new()).collect();
        let mut shape = None;
        let mut layer = None;
        let logits = replay_last_layer(
            model,
            batch.inputs,
            &batch.input_validity,
            registered.input.position_start,
            positions,
            |capture| {
                ensure_time(start, spec)?;
                shape = Some(capture.shape);
                layer = Some(capture.layer);
                stage_attribution(capture, bank, positions, &mut evidence)
            },
        )
        .map_err(|error| format!("capture {index} final-layer replay: {error}"))?;
        ensure_time(start, spec)?;
        let [heads, width, head_dim] = shape.ok_or("missing projected capture shape")?;
        let layer = layer.ok_or("missing projected capture layer")?;
        let mut rows = Vec::with_capacity(positions.len());
        let mut max_context_bound_ratio = 0.0f64;
        let mut max_recombined_logit_abs = 0.0f64;
        let mut max_recombined_logit_bound_ratio = 0.0f64;
        let mut max_recombined_nll_abs = 0.0f64;
        let mut capture_primary = 0;
        for (ordinal, (&query, evidence)) in positions.iter().zip(evidence).enumerate() {
            let begin = ordinal * logits.vocab_size;
            let end = begin + logits.vocab_size;
            let native = &logits.native[begin..end];
            let [
                recombined,
                raw_softmax,
                recent_mass_only,
                recent_content_only,
            ] = logits.substituted.each_ref().map(|arm| &arm[begin..end]);
            let target = tokens[index][query + 1];
            let native_score = score(native, target)?;
            let recombined_score = score(recombined, target)?;
            let comparison = replay_comparison(native, recombined);
            let nll_abs = (native_score.nll - recombined_score.nll).abs();
            if comparison.1 > 1.0 || nll_abs > NLL_TOLERANCE {
                return Err(format!("capture {index} query {query} failed recombination replay: logits bound ratio {}, NLL absolute difference {nll_abs}", comparison.1).into());
            }
            let old_keys = (query + 1).saturating_sub(RECENT_WINDOW);
            let has_older = old_keys > 0;
            let empty_older_equivalence = (!has_older).then(|| {
                let equal =
                    |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
                equal(recombined, recent_mass_only) && equal(raw_softmax, recent_content_only)
            });
            if empty_older_equivalence == Some(false) {
                return Err(format!(
                    "capture {index} query {query} failed empty-older logit equivalence"
                )
                .into());
            }
            let context_ratio = evidence
                .iter()
                .map(HeadEvidence::max_bound_ratio)
                .fold(0.0, f64::max);
            max_context_bound_ratio = max_context_bound_ratio.max(context_ratio);
            max_recombined_logit_abs = max_recombined_logit_abs.max(comparison.0);
            max_recombined_logit_bound_ratio = max_recombined_logit_bound_ratio.max(comparison.1);
            max_recombined_nll_abs = max_recombined_nll_abs.max(nll_abs);
            capture_primary += usize::from(has_older);
            rows.push(json!({
                "query_row": query,
                "target_id": target,
                "primary": has_older,
                "old_keys": old_keys,
                "recent_keys": query + 1 - old_keys,
                "heads": evidence,
                "empty_older_equivalence": empty_older_equivalence,
                "recombined_logit_abs": comparison.0,
                "recombined_logit_bound_ratio": comparison.1,
                "recombined_nll_abs": nll_abs,
                "arms": {
                    "native": native_score,
                    "recombined": recombined_score,
                    "raw_softmax": score(raw_softmax, target)?,
                    "recent_mass_only": score(recent_mass_only, target)?,
                    "recent_content_only": score(recent_content_only, target)?,
                },
            }));
        }
        emit(
            out,
            json!({
                "event": "capture",
                "run_id": spec.run_id,
                "resolved_spec_sha256": digest,
                "capture_index": index,
                "binding": registered,
                "source_manifest_sha256": source.source.manifest_sha256,
                "plane_manifest_sha256": source.source.manifest_sha256,
                "actual_shape": [1, heads, width, head_dim],
                "input_validity": "all-valid",
                "target_validity": "all-valid",
                "verified_next_tokens": width,
                "layer": layer,
                "saved_beta": bank.beta,
                "prefix_planes_sha256": gaussian::fp32_sha256(&bank.planes),
                "native_noop_logits_bitwise": true,
                "max_context_bound_ratio": max_context_bound_ratio,
                "max_recombined_logit_abs": max_recombined_logit_abs,
                "max_recombined_logit_bound_ratio": max_recombined_logit_bound_ratio,
                "max_recombined_nll_abs": max_recombined_nll_abs,
                "scored_queries": rows.len(),
                "primary_queries": capture_primary,
                "scores_per_arm": rows.len(),
                "rows": rows,
            }),
        )?;
        queries += rows.len();
        primary += capture_primary;
        head_queries += heads * rows.len();
    }
    if queries != TOTAL_QUERIES || primary != PRIMARY_QUERIES {
        return Err(
            "recency attribution did not measure all 72 registered queries and 51 primary queries"
                .into(),
        );
    }
    emit(
        out,
        json!({
            "event": "probe_complete",
            "run_id": spec.run_id,
            "resolved_spec_sha256": digest,
            "verified_models": verified_models,
            "verified_inputs": tokens.len(),
            "source_calibrations": 0,
            "measured_captures": spec.captures.len(),
            "measured_layer_head_queries": head_queries,
            "scored_queries": queries,
            "primary_queries": primary,
            "scores_per_arm": queries,
        }),
    )
}
