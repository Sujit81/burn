//! Registered positive Gaussian feature screen on the matched held-out captures.

use std::collections::btree_map::Entry;

use race_language_model::model::quality_probe::SketchBank;

use super::*;
use oracle::positive_f48::{FEATURE_COUNT, PositiveRow};

const LAYER_SEED_DOMAIN: &str = "RACEEXP11-positive-gaussian-f48-v1-layer\n";
const MEASURED_ROWS: usize = 576;
const SAVED_SKETCH_SLOTS: usize = 24;
type FeatureBanks = BTreeMap<(u64, usize, usize), gaussian::Bank>;

struct LayerFeatures {
    banks: Vec<(u64, Vec<f32>)>,
    receipt: Value,
}

fn load_layer_features(
    prefix: &SketchBank,
    layer: usize,
    width: usize,
    draws: &[FeatureDraw],
    cache: &mut FeatureBanks,
) -> Result<LayerFeatures, Box<dyn Error>> {
    let mut banks = Vec::with_capacity(draws.len());
    let mut receipts = Vec::with_capacity(draws.len());
    for draw in draws {
        let bank = match cache.entry((draw.seed, layer, width)) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => entry.insert(gaussian::sample(
                LAYER_SEED_DOMAIN,
                draw.seed,
                layer,
                width,
                [FEATURE_COUNT, width],
            )?),
        };
        banks.push((draw.seed, bank.planes.clone()));
        receipts.push(json!({
            "seed": draw.seed,
            "layer_seed": bank.layer_seed,
            "features": FEATURE_COUNT,
            "feature_bank_sha256": bank.sha256,
        }));
    }
    let receipt = json!({
        "layer": layer,
        "saved_beta": prefix.beta,
        "saved_beta_f32_bits": prefix.beta.to_bits(),
        "prefix_planes_sha256": gaussian::fp32_sha256(&prefix.planes),
        "draws": receipts,
    });
    Ok(LayerFeatures { banks, receipt })
}

fn summary_bytes(heads: usize, width: usize, slots: usize) -> Result<usize, Box<dyn Error>> {
    let row = width
        .checked_add(1)
        .ok_or("positive feature summary size overflow")?;
    [heads, slots, row]
        .into_iter()
        .try_fold(size_of::<f32>(), usize::checked_mul)
        .ok_or_else(|| "positive feature summary size overflow".into())
}

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
struct ComparedRow {
    layer: usize,
    head: usize,
    #[serde(flatten)]
    record: PositiveRow,
}

fn measure(
    source: &BoundModel,
    input: &Input,
    tokens: &[u32],
    draws: &[FeatureDraw],
    cache: &mut FeatureBanks,
    start: Instant,
    spec: &ProbeSpec,
) -> Result<(Value, usize), Box<dyn Error>> {
    let projected = project(source, input, tokens)?;
    let sketch_banks = sketch_banks(&source.loaded.decoder)?;
    if sketch_banks.len() != projected.layers.len() {
        return Err(
            "positive feature projected layers and verified sketch bank count differ".into(),
        );
    }
    let [heads, positions, head_dim] = projected.shape;
    let mut rows = Vec::new();
    let mut feature_layers = Vec::with_capacity(sketch_banks.len());
    for (layer, (projected_layer, saved)) in projected.layers.iter().zip(&sketch_banks).enumerate()
    {
        ensure_time(start, spec)?;
        let LayerFeatures { banks, receipt } =
            load_layer_features(saved, layer, head_dim, draws, cache)?;
        feature_layers.push(receipt);
        for head in 0..heads {
            let projection = oracle::Head::new(projected_layer, projected.shape, head);
            let directions = projection.directions();
            let saved_keys = oracle::SketchRows::new(&directions, saved, head_dim);
            let features = banks
                .iter()
                .map(|(seed, bank)| projection.feature_rows(*seed, bank))
                .collect::<Result<Vec<_>, _>>()?;
            for &query in &input.query_rows {
                let record = projection
                    .positive_f48_row(query, &directions, &saved_keys, saved, &features)
                    .map_err(|error| format!("layer {layer}, head {head}, row {query}: {error}"))?;
                rows.push(ComparedRow {
                    layer,
                    head,
                    record,
                });
            }
        }
    }
    let max_source_context_abs_error = rows
        .iter()
        .map(|row| row.record.source_context_abs_error)
        .fold(0.0, f64::max);
    let max_source_context_bound_ratio = rows
        .iter()
        .map(|row| row.record.source_context_bound_ratio)
        .fold(0.0, f64::max);
    let measured_rows = rows.len();
    Ok((
        json!({
            "input_role": input.role,
            "actual_shape": [1, heads, positions, head_dim],
            "layers": feature_layers.len(),
            "input_validity": "all-valid",
            "target_validity": "all-valid",
            "verified_next_tokens": positions,
            "measured_layer_head_queries": measured_rows,
            "max_source_context_abs_error": max_source_context_abs_error,
            "max_source_context_bound_ratio": max_source_context_bound_ratio,
            "logical_summary_bytes_per_layer": {
                "l3": summary_bytes(heads, head_dim, SAVED_SKETCH_SLOTS)?,
                "positive_f48": summary_bytes(heads, head_dim, FEATURE_COUNT)?,
            },
            "feature_layers": feature_layers,
            "rows": rows,
        }),
        measured_rows,
    ))
}

pub(super) fn run(
    out: &mut impl Write,
    spec: &ProbeSpec,
    digest: &str,
    start: Instant,
) -> Result<(), Box<dyn Error>> {
    let draws = spec
        .feature_draws
        .as_deref()
        .ok_or("positive feature draws were not registered")?;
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
            "positive_f48_protocol": {
                "executed_arms": ["raw-dot-softmax", "finite-soft-p3-l3", "positive-gaussian-f48-v1"],
                "features": FEATURE_COUNT,
                "fitted_scale": false,
                "log_feature": "dot(g,x) - 0.5 * dot(x,x), with x = raw Q or K / head_dim^(1/4)",
                "kernel_estimate": "logsumexp(log_query_feature + log_key_feature) - ln(features)",
                "causal_normalization": "one softmax over visible keys",
                "first_visible_context_tolerance": key_norm::TIE_TOLERANCE,
                "absolute_l2_tie_tolerance": key_norm::TIE_TOLERANCE,
                "layer_seed_encoding": {
                    "domain": LAYER_SEED_DOMAIN,
                    "inputs": "draw seed, zero-based layer, head dimension as three u64 little-endian words",
                    "result": "first eight SHA-256 bytes interpreted as u64 little-endian",
                },
                "feature_sampling": "locked StdRng and Burn standard normal sample cast to FP32 in feature-major order",
            },
        }),
    )?;
    let sources = spec.load_sources()?;
    let inputs = load_inputs(spec, start)?;
    let verified_models = sources
        .models
        .iter()
        .map(BoundModel::receipt)
        .collect::<Vec<_>>();
    let mut cache = FeatureBanks::new();
    let mut query_rows = 0;
    for (index, (registered, binding)) in spec.captures.iter().zip(&sources.captures).enumerate() {
        ensure_time(start, spec)?;
        let source = &sources.models[binding.model_index];
        let (mut receipt, measured_rows) = measure(
            source,
            &registered.input,
            &inputs[index],
            draws,
            &mut cache,
            start,
            spec,
        )
        .map_err(|error| format!("capture {index}: {error}"))?;
        ensure_time(start, spec)?;
        query_rows += measured_rows;
        receipt["event"] = "capture".into();
        receipt["run_id"] = json!(spec.run_id);
        receipt["resolved_spec_sha256"] = digest.into();
        receipt["capture_index"] = index.into();
        receipt["binding"] = json!(registered);
        receipt["source_manifest_sha256"] = json!(source.source.manifest_sha256);
        receipt["plane_manifest_sha256"] = json!(source.source.manifest_sha256);
        emit(out, receipt)?;
    }
    if query_rows != MEASURED_ROWS {
        return Err(
            "positive feature screen did not measure all 576 registered layer/head/query rows"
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
            "verified_inputs": inputs.len(),
            "source_calibrations": 0,
            "measured_captures": spec.captures.len(),
            "measured_layer_head_queries": query_rows,
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positive_f48_reuses_feature_bytes_across_sources_and_cannot_alias_the_nested_domain() {
        let seed = 3_599_597_425;
        let draw = FeatureDraw {
            seed,
            features: FEATURE_COUNT,
        };
        let mut cache = FeatureBanks::new();
        let first = |beta| SketchBank {
            planes: vec![0.0; 9 * 16],
            beta,
        };
        let a = load_layer_features(&first(0.75), 0, 16, std::slice::from_ref(&draw), &mut cache)
            .unwrap();
        let b = load_layer_features(&first(1.25), 0, 16, std::slice::from_ref(&draw), &mut cache)
            .unwrap();
        assert_eq!(a.banks, b.banks);
        assert_eq!(cache.len(), 1);
        assert_eq!(a.receipt["draws"], b.receipt["draws"]);
        assert_ne!(
            a.receipt["saved_beta_f32_bits"],
            b.receipt["saved_beta_f32_bits"]
        );
        assert_eq!(a.banks[0].1.len(), FEATURE_COUNT * 16);
        assert!(a.banks[0].1.iter().all(|x| x.is_finite()));
        let nested_domain = gaussian::sample(
            "RACEEXP03-nested-p3-l6-v1-layer\n",
            seed,
            0,
            16,
            [FEATURE_COUNT, 16],
        )
        .unwrap();
        assert_ne!(
            nested_domain.sha256,
            a.receipt["draws"][0]["feature_bank_sha256"]
                .as_str()
                .unwrap()
        );
        let next = load_layer_features(&first(0.75), 1, 16, &[draw], &mut cache).unwrap();
        assert_ne!(next.receipt["draws"], a.receipt["draws"]);
        assert_eq!(summary_bytes(4, 16, SAVED_SKETCH_SLOTS).unwrap(), 6_528);
        assert_eq!(summary_bytes(4, 16, FEATURE_COUNT).unwrap(), 13_056);
    }
}
