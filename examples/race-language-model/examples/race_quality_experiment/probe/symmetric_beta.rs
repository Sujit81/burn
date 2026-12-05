//! Fixed symmetric Q/K beta screen over the registered held-out captures.

use super::*;
use oracle::symmetric_beta::{MULTIPLIERS, SymmetricRow, SymmetricSketch};

const MEASURED_ROWS: usize = 576;
const SLOTS: usize = 24;

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
struct ComparedRow {
    layer: usize,
    head: usize,
    #[serde(flatten)]
    record: SymmetricRow,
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
            "scope": "frozen FP32 source projections, sampled FP64 causal operators",
            "kernel": "ordinary plain Flex composed source forward",
            "source_context_tolerance": "6e-5 * (1 + abs(FP64 reference))",
            "downstream_substitutions": false,
            "logits_nll_measured": false,
            "symmetric_beta_protocol": {
                "executed_arms": ["raw-dot-softmax", "finite-soft-p3-l3", "half-saved-beta", "double-saved-beta"],
                "beta_multipliers": MULTIPLIERS,
                "applies_to": ["query", "key"],
                "fitted_parameters": false,
                "entropy": "slot assignment entropy H/ln(8), averaged over tables and all visible positions for keys",
                "first_visible_context_tolerance": key_norm::TIE_TOLERANCE,
                "absolute_l2_tie_tolerance": key_norm::TIE_TOLERANCE,
            },
        }),
    )?;
    let sources = spec.load_sources()?;
    let tokens = load_inputs(spec, start)?;
    let verified_models = sources
        .models
        .iter()
        .map(BoundModel::receipt)
        .collect::<Vec<_>>();
    let mut query_rows = 0;
    for (index, (registered, binding)) in spec.captures.iter().zip(&sources.captures).enumerate() {
        ensure_time(start, spec)?;
        let source = &sources.models[binding.model_index];
        let capture = project(source, &registered.input, &tokens[index])?;
        let [heads, positions, width] = capture.shape;
        let banks = sketch_banks(&source.loaded.decoder)?;
        if banks.len() != capture.layers.len() {
            return Err(
                "symmetric beta projected layers and verified sketch bank count differ".into(),
            );
        }
        let mut rows = Vec::new();
        let mut beta_layers = Vec::new();
        for (layer, (projected, bank)) in capture.layers.iter().zip(&banks).enumerate() {
            ensure_time(start, spec)?;
            let [saved, half, double] =
                MULTIPLIERS.map(|multiplier| f64::from(bank.beta) * multiplier);
            beta_layers.push(json!({
                "layer": layer,
                "saved_beta": saved,
                "saved_beta_f32_bits": bank.beta.to_bits(),
                "prefix_planes_sha256": gaussian::fp32_sha256(&bank.planes),
                "half_beta": half,
                "double_beta": double,
            }));
            for head in 0..heads {
                let projection = oracle::Head::new(projected, capture.shape, head);
                let directions = projection.directions();
                let sketch = SymmetricSketch::new(&directions, bank, width);
                for &query in &registered.input.query_rows {
                    let record = projection
                        .symmetric_beta_row(query, &directions, &sketch)
                        .map_err(|error| {
                            format!(
                                "capture {index}, layer {layer}, head {head}, row {query}: {error}"
                            )
                        })?;
                    rows.push(ComparedRow {
                        layer,
                        head,
                        record,
                    });
                }
            }
        }
        ensure_time(start, spec)?;
        let summary_bytes = width
            .checked_add(1)
            .and_then(|row| row.checked_mul(SLOTS))
            .and_then(|elements| elements.checked_mul(heads))
            .and_then(|elements| elements.checked_mul(size_of::<f32>()))
            .ok_or("symmetric beta summary size overflow")?;
        let max_source_error = rows
            .iter()
            .map(|row| row.record.source_context_abs_error)
            .fold(0.0, f64::max);
        let max_source_bound_ratio = rows
            .iter()
            .map(|row| row.record.source_context_bound_ratio)
            .fold(0.0, f64::max);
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
                "input_role": registered.input.role,
                "actual_shape": [1, heads, positions, width],
                "layers": beta_layers.len(),
                "input_validity": "all-valid",
                "target_validity": "all-valid",
                "verified_next_tokens": positions,
                "measured_layer_head_queries": rows.len(),
                "max_source_context_abs_error": max_source_error,
                "max_source_context_bound_ratio": max_source_bound_ratio,
                "logical_summary_bytes_per_layer": summary_bytes,
                "beta_layers": beta_layers,
                "rows": rows,
            }),
        )?;
        query_rows += rows.len();
    }
    if query_rows != MEASURED_ROWS {
        return Err(
            "symmetric beta screen did not measure all 576 registered layer/head/query rows".into(),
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
            "measured_layer_head_queries": query_rows,
        }),
    )
}
