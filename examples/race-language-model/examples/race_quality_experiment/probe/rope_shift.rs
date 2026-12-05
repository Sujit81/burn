//! Replay a common position shift on the last layer, using the ordinary decoder suffix.

use race_language_model::model::quality_probe::{LastLayerCapture, SketchBank, replay_last_layer};

use super::*;
use oracle::rope_shift::{HeadEvidence, NATIVE_BOUND, PairRotation, RAW_BOUND, ShiftedKeys};
use recency::score;

const NLL_BOUND: f64 = 2e-4;
const PRIMARY_START: usize = 64;
const TOTAL_QUERIES: usize = 72;
const PRIMARY_QUERIES: usize = 51;

fn stage_shift(
    capture: &LastLayerCapture,
    bank: &SketchBank,
    positions: &[usize],
    rotations: &[PairRotation; 2],
    head_evidence: &mut [Vec<HeadEvidence>],
) -> Result<[Vec<f32>; 4], Box<dyn Error>> {
    let [heads, _, width] = capture.shape;
    let mut replacement =
        std::array::from_fn(|_| Vec::with_capacity(heads * positions.len() * width));
    for head in 0..heads {
        let projection = oracle::Head::new(&capture.projected, capture.shape, head);
        let sketch = oracle::SketchRows::new(&projection.directions(), bank, width);
        let shifted = rotations
            .each_ref()
            .map(|rotation| ShiftedKeys::new(&projection, rotation, bank));
        for (&position, evidence) in positions.iter().zip(&mut *head_evidence) {
            let replay = projection
                .rope_shift(head, position, &sketch, &shifted, bank)
                .map_err(|error| format!("head {head} row {position}: {error}"))?;
            evidence.push(replay.evidence);
            for (arm, row) in replacement.iter_mut().zip(replay.replacement) {
                arm.extend(row);
            }
        }
    }
    Ok(replacement)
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
            "scope": "frozen final-layer FP32 decoder replay with a common FP64 rotation of Q and K",
            "kernel": "ordinary plain Flex composed source forward",
            "downstream_substitutions": true,
            "logits_nll_measured": true,
            "rope_shift_protocol": {
                "layer": "last",
                "executed_arms": ROPE_SHIFT_ARMS,
                "primary_shift": ROPE_PRIMARY_SHIFT,
                "auxiliary_shift": ROPE_AUXILIARY_SHIFT,
                "raw_dot_and_context_scaled_bound": RAW_BOUND,
                "native_context_scaled_bound": NATIVE_BOUND,
                "raw_downstream_nll_absolute_bound": NLL_BOUND,
                "primary_query_start": PRIMARY_START,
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
        let config = &source.loaded.manifest.model;
        let rotations = [
            PairRotation::new(config.rotary_dim, config.rotary_base, ROPE_AUXILIARY_SHIFT)?,
            PairRotation::new(config.rotary_dim, config.rotary_base, ROPE_PRIMARY_SHIFT)?,
        ];
        let banks = sketch_banks(model)?;
        let bank = banks
            .last()
            .ok_or("missing frozen last-layer sketch bank")?;
        let positions = &registered.input.query_rows;
        let batch = capture_batch(source, &registered.input, &tokens[index])?;
        let mut evidence: Vec<_> = positions.iter().map(|_| Vec::new()).collect();
        let mut geometry = None;
        let logits = replay_last_layer(
            model,
            batch.inputs,
            &batch.input_validity,
            registered.input.position_start,
            positions,
            |capture| {
                ensure_time(start, spec)?;
                geometry = Some((capture.shape, capture.layer));
                stage_shift(capture, bank, positions, &rotations, &mut evidence)
            },
        )
        .map_err(|error| format!("capture {index} RoPE-shift replay: {error}"))?;
        ensure_time(start, spec)?;
        let ([heads, width, head_dim], layer) =
            geometry.ok_or("missing projected capture geometry")?;
        let mut rows = Vec::with_capacity(positions.len());
        let mut capture_primary = 0;
        for (ordinal, (&query, evidence)) in positions.iter().zip(evidence).enumerate() {
            let begin = ordinal * logits.vocab_size;
            let end = begin + logits.vocab_size;
            let native = &logits.native[begin..end];
            let alternatives = logits.substituted.each_ref().map(|arm| &arm[begin..end]);
            let first_key_logits_bitwise = (query == 0).then(|| {
                alternatives.iter().all(|arm| {
                    arm.iter()
                        .zip(native)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                })
            });
            if first_key_logits_bitwise == Some(false) {
                return Err(format!("capture {index} changed single-key logits").into());
            }
            let target = tokens[index][query + 1];
            let native = score(native, target)?;
            let [
                raw_unshifted,
                raw_shift_1024,
                sketch_shift_1024,
                sketch_shift_256,
            ] = alternatives;
            let raw_unshifted = score(raw_unshifted, target)?;
            let raw_shift_1024 = score(raw_shift_1024, target)?;
            let raw_downstream_nll_abs = (raw_shift_1024.nll - raw_unshifted.nll).abs();
            if raw_downstream_nll_abs > NLL_BOUND {
                return Err(format!("capture {index} query {query} failed raw downstream NLL invariance: {raw_downstream_nll_abs}").into());
            }

            let primary = query >= PRIMARY_START;
            capture_primary += usize::from(primary);
            rows.push(json!({
                "query_row": query,
                "target_id": target,
                "primary": primary,
                "heads": evidence,
                "first_key_logits_bitwise": first_key_logits_bitwise,
                "raw_downstream_nll_abs": raw_downstream_nll_abs,
                "arms": {
                    "native": native,
                    "raw_unshifted": raw_unshifted,
                    "raw_shift_1024": raw_shift_1024,
                    "sketch_shift_1024": score(sketch_shift_1024, target)?,
                    "sketch_shift_256": score(sketch_shift_256, target)?,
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
                "rotary_dimension": config.rotary_dim,
                "rotary_base": config.rotary_base,
                "source_max_positions": config.max_positions,
                "saved_beta": bank.beta,
                "prefix_planes_sha256": gaussian::fp32_sha256(&bank.planes),
                "native_noop_logits_bitwise": true,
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
            "RoPE-shift probe did not measure all 72 registered queries and 51 primary queries"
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
