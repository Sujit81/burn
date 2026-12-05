//! Registered EXP05 query-temperature screen with a development-only entropy match.

use super::*;
use oracle::query_norm::{QueryNormRow, QuerySettings, QueryTemperature};

const BOUNDS: [f64; 2] = [0.5, 1.5];
const ENTROPY_TOLERANCE: f64 = 1e-10;
const VALID_DEVELOPMENT_QUERIES: usize = 4_472;
const MEASURED_ROWS: usize = 576;

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
struct LayerCalibration {
    layer: usize,
    valid_query_norms: usize,
    median_query_norm: f64,
    constant_multiplier: f64,
    treatment_mean_entropy: f64,
    constant_mean_entropy: f64,
    entropy_residual: f64,
    bisection_steps: usize,
}

fn fit_layer(
    layer: usize,
    queries: &[QueryTemperature],
) -> Result<LayerCalibration, Box<dyn Error>> {
    let mut norms: Vec<_> = queries.iter().map(|query| query.norm).collect();
    if norms.iter().any(|&norm| norm < 0.0 || !norm.is_finite()) {
        return Err("development query norms must be finite and nonnegative".into());
    }
    let median = key_norm::median(&mut norms)
        .filter(|&norm| norm > 0.0)
        .ok_or_else(|| format!("layer {layer} needs a positive development query-norm median"))?;
    let mean_entropy = |multiplier| {
        queries
            .iter()
            .map(|query| query.mean_entropy(multiplier))
            .sum::<f64>()
            / queries.len() as f64
    };
    let treatment_mean_entropy = queries
        .iter()
        .map(|query| query.mean_entropy(key_norm::weight(query.norm, median)))
        .sum::<f64>()
        / queries.len() as f64;
    let (constant_multiplier, bisection_steps) = fit_constant(mean_entropy, treatment_mean_entropy);
    let constant_mean_entropy = mean_entropy(constant_multiplier);
    let entropy_residual = (constant_mean_entropy - treatment_mean_entropy).abs();
    if !entropy_residual.is_finite() || entropy_residual > ENTROPY_TOLERANCE {
        return Err(format!(
            "layer {layer} constant query entropy residual {entropy_residual} exceeds tolerance"
        )
        .into());
    }
    Ok(LayerCalibration {
        layer,
        valid_query_norms: queries.len(),
        median_query_norm: median,
        constant_multiplier,
        treatment_mean_entropy,
        constant_mean_entropy,
        entropy_residual,
        bisection_steps,
    })
}

fn fit_constant(entropy: impl Fn(f64) -> f64, target: f64) -> (f64, usize) {
    let [mut low, mut high] = BOUNDS;
    let lower_entropy = entropy(high);
    let upper_entropy = entropy(low);
    if upper_entropy == lower_entropy {
        return (1.0, 0);
    }
    if target >= upper_entropy {
        return (low, 0);
    }
    if target <= lower_entropy {
        return (high, 0);
    }
    for step in 1..=oracle::FIT_STEPS {
        let mid = f64::midpoint(low, high);
        let current = entropy(mid);
        if current == target {
            return (mid, step);
        }
        if current > target {
            low = mid;
        } else {
            high = mid;
        }
    }
    (f64::midpoint(low, high), oracle::FIT_STEPS)
}

fn calibrate(
    out: &mut impl Write,
    spec: &ProbeSpec,
    digest: &str,
    sources: &VerifiedSources,
    inputs: &[Vec<u32>],
    start: Instant,
) -> Result<BTreeMap<usize, Vec<LayerCalibration>>, Box<dyn Error>> {
    let mut fits = BTreeMap::new();
    for (index, registered) in spec.captures.iter().enumerate() {
        if registered.input.role != InputRole::Development {
            continue;
        }
        ensure_time(start, spec)?;
        let source_index = sources.captures[index].model_index;
        let source = &sources.models[source_index];
        let projected = project(source, &registered.input, &inputs[index])?;
        let banks = sketch_banks(&source.loaded.decoder)?;
        if banks.len() != projected.layers.len() {
            return Err("query-norm projected layers and verified bank count differ".into());
        }
        let mut layers = Vec::new();
        for (layer, (projected_layer, bank)) in projected.layers.iter().zip(&banks).enumerate() {
            ensure_time(start, spec)?;
            let mut queries = Vec::with_capacity(VALID_DEVELOPMENT_QUERIES);
            for head in 0..projected.shape[0] {
                let head = oracle::Head::new(projected_layer, projected.shape, head);
                queries.extend(head.query_temperatures(bank));
            }
            if queries.len() != VALID_DEVELOPMENT_QUERIES {
                return Err(format!("query-norm calibration layer {layer} did not capture all {VALID_DEVELOPMENT_QUERIES} registered queries").into());
            }
            layers.push(fit_layer(layer, &queries)?);
        }
        emit(
            out,
            json!({
                "event": "calibration",
                "run_id": spec.run_id,
                "resolved_spec_sha256": digest,
                "source_manifest_sha256": source.source.manifest_sha256,
                "development_capture_indices": [index],
                "query_norm_calibration": layers,
            }),
        )?;
        if fits.insert(source_index, layers).is_some() {
            return Err("query-norm source has more than one development capture".into());
        }
    }
    Ok(fits)
}

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
struct ComparedRow {
    layer: usize,
    head: usize,
    #[serde(flatten)]
    record: QueryNormRow,
}

fn measure(
    source: &BoundModel,
    input: &Input,
    tokens: &[u32],
    fit: &[LayerCalibration],
) -> Result<([usize; 3], Vec<ComparedRow>), Box<dyn Error>> {
    let projected = project(source, input, tokens)?;
    let banks = sketch_banks(&source.loaded.decoder)?;
    if banks.len() != projected.layers.len() || fit.len() != banks.len() {
        return Err(
            "query-norm projected layers, fitted layers and verified bank count differ".into(),
        );
    }
    let mut rows = Vec::new();
    for (layer, ((projected_layer, bank), fit)) in
        projected.layers.iter().zip(&banks).zip(fit).enumerate()
    {
        for head in 0..projected.shape[0] {
            let projection = oracle::Head::new(projected_layer, projected.shape, head);
            let directions = projection.directions();
            let keys = oracle::SketchRows::new(&directions, bank, projected.shape[2]);
            for &query in &input.query_rows {
                let record = projection
                    .query_norm_row(
                        query,
                        &directions,
                        &keys,
                        bank,
                        QuerySettings {
                            median: fit.median_query_norm,
                            constant_multiplier: fit.constant_multiplier,
                        },
                    )
                    .map_err(|error| format!("layer {layer}, head {head}, row {query}: {error}"))?;
                rows.push(ComparedRow {
                    layer,
                    head,
                    record,
                });
            }
        }
    }
    Ok((projected.shape, rows))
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
            "query_norm_protocol": {
                "executed_arms": ["raw-dot-softmax", "finite-soft-p3-l3", "entropy-matched-query-temperature", "query-norm-sharpness-v1"],
                "query_multiplier": "0.5 + r^2 / (r^2 + r0^2)",
                "r0": "per-source, per-layer median of all valid development query norms",
                "keys_shared_across_soft_arms": true,
                "constant_multiplier_bounds": BOUNDS,
                "max_bisection_steps": oracle::FIT_STEPS,
                "entropy_residual_tolerance": ENTROPY_TOLERANCE,
                "absolute_l2_tie_tolerance": key_norm::TIE_TOLERANCE,
                "first_visible_context_tolerance": key_norm::TIE_TOLERANCE,
            },
        }),
    )?;
    let sources = spec.load_sources()?;
    let inputs = load_inputs(spec, start)?;
    let fitted = calibrate(out, spec, digest, &sources, &inputs, start)?;
    let verified_models = sources
        .models
        .iter()
        .map(BoundModel::receipt)
        .collect::<Vec<_>>();
    let mut measured = 0;
    let mut query_rows = 0;
    for (index, (registered, binding)) in spec.captures.iter().zip(&sources.captures).enumerate() {
        if registered.input.role == InputRole::Development {
            continue;
        }
        ensure_time(start, spec)?;
        let source = &sources.models[binding.model_index];
        let fit = fitted
            .get(&binding.model_index)
            .ok_or("query-norm source lacks development calibration")?;
        let ([heads, positions, head_dim], rows) =
            measure(source, &registered.input, &inputs[index], fit)
                .map_err(|error| format!("capture {index}: {error}"))?;
        ensure_time(start, spec)?;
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
                "actual_shape": [1, heads, positions, head_dim],
                "layers": fit.len(),
                "input_validity": "all-valid",
                "target_validity": "all-valid",
                "verified_next_tokens": positions,
                "measured_layer_head_queries": rows.len(),
                "max_source_context_abs_error": max_source_error,
                "max_source_context_bound_ratio": max_source_bound_ratio,
                "rows": rows,
            }),
        )?;
        measured += 1;
        query_rows += rows.len();
    }
    if query_rows != MEASURED_ROWS {
        return Err(
            "query-norm screen did not measure all 576 registered layer/head/query rows".into(),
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
            "source_calibrations": fitted.len(),
            "measured_captures": measured,
            "measured_layer_head_queries": query_rows,
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use race_language_model::model::quality_probe::{ProjectedLayer, SketchBank};

    #[test]
    fn query_norm_constant_fit_is_monotone_bounded_and_matches_development_entropy() {
        let optimum = 1.123_45;
        let objective = |gain: f64| (-gain).exp();
        let (found, steps) = fit_constant(objective, objective(optimum));
        assert!((found - optimum).abs() < 5e-15);
        assert!((1..=48).contains(&steps));
        assert_eq!(fit_constant(objective, objective(0.5)), (0.5, 0));
        assert_eq!(fit_constant(objective, objective(1.5)), (1.5, 0));
        assert_eq!(fit_constant(|_| 1.0, 1.0), (1.0, 0));

        let layer = ProjectedLayer {
            query: vec![0.0, 2.0, 3.0, 0.0, 0.0, -2.0, -7.0, 0.0],
            key: vec![0.0; 8],
            value: vec![0.0; 8],
            source_context: vec![0.0; 8],
        };
        let head = oracle::Head::new(&layer, [1, 4, 2], 0);
        let mut bank = SketchBank {
            planes: [[0.7, -0.3]; 9].concat(),
            beta: 0.9,
        };
        let queries: Vec<_> = head.query_temperatures(&bank).collect();
        let fit = fit_layer(0, &queries).unwrap();
        assert_eq!(fit.median_query_norm, 2.5);
        assert_eq!(fit.valid_query_norms, 4);
        assert!(fit.entropy_residual < 1e-13);
        assert!((fit.constant_multiplier - 1.0).abs() > 1e-3);
        bank.planes.fill(0.0);
        let queries: Vec<_> = head.query_temperatures(&bank).collect();
        let flat = fit_layer(0, &queries).unwrap();
        assert_eq!(flat.constant_multiplier, 1.0);
        assert_eq!(flat.bisection_steps, 0);
        assert_eq!(flat.entropy_residual, 0.0);
        assert!(fit_layer(0, &[]).is_err());
    }
}
