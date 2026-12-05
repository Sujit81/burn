//! Compare a shared fixed table-phase bank through the ordinary last-layer suffix.

use race_language_model::model::quality_probe::{LastLayerCapture, SketchBank, replay_last_layer};

use super::*;
use oracle::{
    rope_shift::{NATIVE_BOUND, RAW_BOUND},
    table_phase::{HeadEvidence, PhaseBank, TABLE_PHASES},
};
use recency::score;

const PRIMARY_START: usize = 64;
const PRIMARY_QUERIES: usize = 96;
const FIRST_KEY_CONTROLS: usize = 12;

fn stage_table_phase(
    capture: &LastLayerCapture,
    native: &SketchBank,
    phase_bank: &PhaseBank,
    positions: &[usize],
    head_evidence: &mut [Vec<HeadEvidence>],
) -> Result<[Vec<f32>; 4], Box<dyn Error>> {
    let [heads, _, width] = capture.shape;
    let mut replacement =
        std::array::from_fn(|_| Vec::with_capacity(heads * positions.len() * width));
    for head in 0..heads {
        let projection = oracle::Head::new(&capture.projected, capture.shape, head);
        let keys = projection.phase_keys(phase_bank, native);
        for (&position, evidence) in positions.iter().zip(&mut *head_evidence) {
            let replay = projection
                .table_phase(head, position, phase_bank, native, &keys)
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
            "scope": "frozen final-layer FP32 decoder replay with a table-wise FP64 rotary plane bank",
            "kernel": "ordinary plain Flex composed source forward",
            "downstream_substitutions": true,
            "logits_nll_measured": true,
            "table_phase_protocol": {
                "layer": "last",
                "executed_arms": TABLE_PHASE_ARMS,
                "tables": 3,
                "planes_per_table": 3,
                "slot_count": 24,
                "table_phases": TABLE_PHASES,
                "robustness_shift": ROPE_PRIMARY_SHIFT,
                "raw_dot_and_context_scaled_bound": RAW_BOUND,
                "co_rotation_affinity_and_context_scaled_bound": RAW_BOUND,
                "source_context_scaled_bound": NATIVE_BOUND,
                "primary_query_start": PRIMARY_START,
                "budget": spec.budget,
            },
        }),
    )?;
    let sources = spec.load_sources()?;
    let tokens = load_inputs(spec, start)?;
    let verified_models: Vec<_> = sources.models.iter().map(BoundModel::receipt).collect();
    let (mut queries, mut primary, mut first_keys, mut head_queries) = (0, 0, 0, 0);
    for (index, (registered, binding)) in spec.captures.iter().zip(&sources.captures).enumerate() {
        ensure_time(start, spec)?;
        let source = &sources.models[binding.model_index];
        let model = &source.loaded.decoder;
        let config = &source.loaded.manifest.model;
        let banks = sketch_banks(model)?;
        let native_bank = banks
            .last()
            .ok_or("missing frozen last-layer sketch bank")?;
        let phase_bank = PhaseBank::new(native_bank, config.rotary_dim, config.rotary_base)?;
        let phase_bytes: Vec<_> = phase_bank
            .candidate_planes
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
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
                stage_table_phase(capture, native_bank, &phase_bank, positions, &mut evidence)
            },
        )
        .map_err(|error| format!("capture {index} table-phase replay: {error}"))?;
        ensure_time(start, spec)?;
        let ([heads, width, head_dim], layer) =
            geometry.ok_or("missing table-phase capture geometry")?;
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
                return Err(
                    format!("capture {index} table phase changed single-key logits").into(),
                );
            }
            let primary = query >= PRIMARY_START;
            capture_primary += usize::from(primary);
            first_keys += usize::from(query == 0);
            let target = tokens[index][query + 1];
            let [
                candidate_zero,
                native_shift_1024,
                candidate_shift_1024,
                raw_zero,
            ] = alternatives;
            rows.push(json!({
                "query_row": query,
                "target_id": target,
                "primary": primary,
                "heads": evidence,
                "first_key_logits_bitwise": first_key_logits_bitwise,
                "arms": {
                    "native": score(native, target)?,
                    "candidate_zero": score(candidate_zero, target)?,
                    "native_shift_1024": score(native_shift_1024, target)?,
                    "candidate_shift_1024": score(candidate_shift_1024, target)?,
                    "raw_zero": score(raw_zero, target)?,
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
                "saved_beta": native_bank.beta,
                "prefix_planes_sha256": gaussian::fp32_sha256(&native_bank.planes),
                "candidate_planes_sha256": sha256(&phase_bytes),
                "plane_norm_scaled_error": phase_bank.plane_norm_scaled_error,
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
    if queries != PRIMARY_QUERIES + FIRST_KEY_CONTROLS
        || primary != PRIMARY_QUERIES
        || first_keys != FIRST_KEY_CONTROLS
    {
        return Err(
            "table-phase probe did not measure all 96 primary and 12 first-key queries".into(),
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
            "first_key_controls": first_keys,
            "scores_per_arm": queries,
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{Device, Tensor};
    use race_language_model::{config::RunConfig, model::Decoder};

    #[test]
    fn phase_bank_replays_affected_logits_with_an_exact_first_key_and_no_future_dependency() {
        let mut config = RunConfig {
            attention: AttentionConfig::RacePaperRatio {
                semantics_version: 1,
                tables: 3,
                planes_per_table: 3,
                beta: PaperBeta::Learned {},
            },
            ..RunConfig::default()
        };
        config.model.max_positions = 1030;
        config.execution.reference_budget_bytes = Some(1024 * 1024 * 1024);
        let device = Device::flex();
        let model = Decoder::init(&config, &device, 42, 99).unwrap();
        let validity = Tensor::from_data([[true, true, true, true, true]], &device);
        let banks = sketch_banks(&model).unwrap();
        let native = banks.last().unwrap();
        let phase_bank =
            PhaseBank::new(native, config.model.rotary_dim, config.model.rotary_base).unwrap();
        let positions = [0, 2, 3];
        let run = |suffix| {
            replay_last_layer(
                &model,
                Tensor::from_data([[1, 3, 4, 5, suffix]], &device),
                &validity,
                0,
                &positions,
                |capture| {
                    let mut evidence = [Vec::new(), Vec::new(), Vec::new()];
                    stage_table_phase(capture, native, &phase_bank, &positions, &mut evidence)
                },
            )
            .unwrap()
        };

        let original = run(7);
        let changed = run(63);
        assert_eq!(original.native, changed.native);
        assert_eq!(original.substituted, changed.substituted);
        let width = original.vocab_size;
        for arm in &original.substituted {
            assert!(
                arm[..width]
                    .iter()
                    .zip(&original.native[..width])
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
        assert_ne!(&original.substituted[0][width..], &original.native[width..]);
        assert_ne!(
            &original.substituted[0][width..],
            &original.substituted[2][width..]
        );
        let baseline = score(&original.native[width..2 * width], 5).unwrap();
        let candidate = score(&original.substituted[0][width..2 * width], 5).unwrap();
        assert!((baseline.nll - candidate.nll).abs() > 1e-5);
    }
}
