//! Execute the registered frozen probe without updating weights or writing files.

use std::{
    collections::BTreeMap,
    io::{self, Write},
    time::{Duration, Instant},
};

use race_language_model::{
    batch::{InputMode, TokenBatch, TokenBatcher},
    data::{DatasetSplit, load_prepared_split},
    model::quality_probe::{ProjectionCapture, capture, sketch_banks},
};
use serde_json::{Value, json};

use super::*;

mod gaussian;
mod key_norm;
mod nested_l6;
mod oracle;
mod positive_f48;
mod query_norm;
mod recency;
mod rope_shift;
mod symmetric_beta;
mod table_phase;

pub(crate) fn available(spec: &ProbeSpec) -> bool {
    matches!(spec.treatment, Treatment::NestedL6) || spec.plane_draws.is_empty()
}

fn emit(out: &mut impl Write, event: Value) -> Result<(), Box<dyn Error>> {
    serde_json::to_writer(&mut *out, &event)?;
    writeln!(out)?;
    out.flush()?;
    Ok(())
}

fn ensure_time(start: Instant, spec: &ProbeSpec) -> Result<(), Box<dyn Error>> {
    if start.elapsed() >= Duration::from_secs(spec.budget.wall_seconds) {
        return Err("frozen probe reached its wall deadline".into());
    }
    Ok(())
}

fn declared_workers(spec: &ProbeSpec) -> Result<(), Box<dyn Error>> {
    for (name, count) in [
        ("RAYON_NUM_THREADS", spec.budget.rayon_workers),
        ("OMP_NUM_THREADS", spec.budget.omp_workers),
    ] {
        let current = std::env::var(name)
            .ok()
            .and_then(|value| value.parse::<usize>().ok());
        if current != Some(count) {
            return Err(format!("{name} must be set to the registered count {count}").into());
        }
    }
    Ok(())
}

fn load_inputs(spec: &ProbeSpec, start: Instant) -> Result<Vec<Vec<u32>>, Box<dyn Error>> {
    let mut windows: Vec<_> = spec.captures.iter().map(|_| None).collect();
    for (i, capture) in spec.captures.iter().enumerate() {
        if windows[i].is_some() {
            continue;
        }
        ensure_time(start, spec)?;
        let input = &capture.input;
        let partition = match input.split {
            Split::Train => DatasetSplit::Train,
            Split::Validation => DatasetSplit::Validation,
        };
        // The existing reader verifies the manifest, tokenizer, source sidecars and full shard.
        // Retain only registered rows. The prepared split drops before opening another shard.
        let data = load_prepared_split(&input.manifest, partition)?;
        for (j, entry) in spec.captures.iter().enumerate().skip(i) {
            let requested = &entry.input;
            if requested.manifest != input.manifest || requested.split != input.split {
                continue;
            }
            if data.manifest_sha256 != requested.manifest_sha256
                || data.tokenizer_sha256 != requested.tokenizer_sha256
            {
                return Err(format!("capture {j} dataset or tokenizer digest mismatch").into());
            }
            let row = data
                .windows
                .iter()
                .find(|row| {
                    row.document_id == requested.document_id && row.start == requested.start
                })
                .ok_or_else(|| {
                    format!("capture {j} registered window missing from verified split")
                })?;
            let tokens = row
                .tokens
                .get(..=requested.width)
                .ok_or_else(|| format!("capture {j} lacks its declared width and next token"))?;
            let bytes: Vec<_> = tokens
                .iter()
                .flat_map(|token| token.to_le_bytes())
                .collect();
            if sha256(&bytes) != requested.token_ids_sha256 {
                return Err(format!("capture {j} little-endian token IDs digest mismatch").into());
            }
            windows[j] = Some(tokens.to_vec());
        }
    }
    windows
        .into_iter()
        .map(|row| row.ok_or_else(|| "unloaded registered input".into()))
        .collect()
}

fn project(
    source: &BoundModel,
    input: &Input,
    tokens: &[u32],
) -> Result<ProjectionCapture, Box<dyn Error>> {
    let batch = capture_batch(source, input, tokens)?;
    capture(
        &source.loaded.decoder,
        batch.inputs,
        &batch.input_validity,
        input.position_start,
    )
}

fn capture_batch(
    source: &BoundModel,
    input: &Input,
    tokens: &[u32],
) -> Result<TokenBatch, Box<dyn Error>> {
    let batch = TokenBatcher {
        width: input.width,
        vocab_size: source.loaded.manifest.tokenizer.vocab_size,
        pad_id: source.loaded.manifest.tokenizer.special_ids.pad,
        input_mode: InputMode::Paired,
    }
    .collate(&[tokens], &source.loaded.decoder.device())?;
    if batch.input_count != input.width
        || batch.supervised_count != input.width
        || batch.inputs.dims() != [1, input.width]
    {
        return Err("quality capture must have entirely valid inputs and targets".into());
    }
    Ok(batch)
}

#[derive(Default)]
struct Development {
    indices: Vec<usize>,
    rows: Vec<oracle::FitRow>,
    key_norms: Vec<Vec<f64>>,
}

struct FittedSource {
    cosine: oracle::Calibration,
    key_norms: Vec<key_norm::LayerCalibration>,
}

fn calibrations(
    out: &mut impl Write,
    spec: &ProbeSpec,
    digest: &str,
    sources: &VerifiedSources,
    inputs: &[Vec<u32>],
    start: Instant,
) -> Result<BTreeMap<String, FittedSource>, Box<dyn Error>> {
    let mut by_source = BTreeMap::<_, Development>::new();
    for (index, registered) in spec.captures.iter().enumerate() {
        if registered.input.role != InputRole::Development {
            continue;
        }
        ensure_time(start, spec)?;
        let source = &sources.models[sources.captures[index].model_index];
        let projected = project(source, &registered.input, &inputs[index])?;
        let dev = by_source.entry(&source.source.manifest_sha256).or_default();
        dev.indices.push(index);
        if !spec.treatment.is_off() {
            dev.key_norms.resize_with(projected.layers.len(), Vec::new);
        }
        for (index, layer) in projected.layers.iter().enumerate() {
            for head in 0..projected.shape[0] {
                let head = oracle::Head::new(layer, projected.shape, head);
                let directions = head.directions();
                if let Some(norms) = dev.key_norms.get_mut(index) {
                    norms.extend_from_slice(directions.key_norms());
                }
                for &query in &registered.input.query_rows {
                    dev.rows.push(head.fit_row(query, &directions));
                }
            }
        }
    }
    let mut fitted = BTreeMap::new();
    for (source_digest, dev) in by_source {
        ensure_time(start, spec)?;
        let fit = FittedSource {
            cosine: oracle::calibrate(&dev.rows),
            key_norms: dev
                .key_norms
                .into_iter()
                .enumerate()
                .map(|(layer, norms)| key_norm::fit_layer(layer, norms))
                .collect::<Result<_, _>>()?,
        };
        let mut receipt = json!({
                "event": "calibration",
                "run_id": spec.run_id,
                "resolved_spec_sha256": digest,
                "source_manifest_sha256": source_digest,
                "development_capture_indices": dev.indices,
                "objective": "mean KL(raw scaled dot softmax || gain-scaled cosine softmax)",
                "gain_bounds": [oracle::GAIN_MIN, oracle::GAIN_MAX],
                "max_bisection_steps": oracle::FIT_STEPS,
                "fit": fit.cosine,
        });
        if !fit.key_norms.is_empty() {
            receipt["key_norm_calibration"] = json!(fit.key_norms);
        }
        emit(out, receipt)?;
        fitted.insert(source_digest.clone(), fit);
    }
    Ok(fitted)
}

struct ComparedRow {
    layer: usize,
    head: usize,
    record: oracle::Row,
}

impl ComparedRow {
    fn json(&self) -> Value {
        json!({ "layer": self.layer, "head": self.head, "query": self.record })
    }
}

#[derive(Default)]
struct Summary {
    compared: usize,
    max_abs: f64,
    sum_l2: f64,
    max_variation: f64,
}

impl Summary {
    fn add(&mut self, difference: &oracle::Difference) {
        self.compared += 1;
        self.max_abs = self.max_abs.max(difference.context.max_abs);
        self.sum_l2 += difference.context.l2;
        self.max_variation = self.max_variation.max(difference.total_variation);
    }

    fn json(&self, rows: usize) -> Value {
        json!({
            "comparable_rows": self.compared,
            "unavailable_rows": rows - self.compared,
            "context_max_abs": (self.compared != 0).then_some(self.max_abs),
            "mean_context_l2": (self.compared != 0).then(|| self.sum_l2 / self.compared as f64),
            "max_total_variation": (self.compared != 0).then_some(self.max_variation),
        })
    }
}

fn summaries(rows: &[ComparedRow]) -> (Vec<Value>, Vec<Value>) {
    let arms = CORE_ARMS
        .iter()
        .enumerate()
        .map(|(i, arm)| {
            let mut difference = Summary::default();
            let mut zero_mass = 0;
            let mut zero_direction = 0;
            let mut max_support = 0;
            let mut effective_sum = 0.0;
            for row in rows {
                let entry = &row.record.arms[i];
                debug_assert_eq!(&entry.arm, arm);
                if let Some(delta) = &entry.vs_raw {
                    difference.add(delta);
                }
                zero_mass += usize::from(entry.unavailable_reason == Some("zero-mass"));
                zero_direction += usize::from(entry.unavailable_reason == Some("zero-direction"));
                max_support = max_support.max(entry.positive_keys);
                effective_sum += entry.effective_keys.unwrap_or_default();
            }
            json!({
                "arm": arm,
                "vs_raw": difference.json(rows.len()),
                "zero_mass_rows": zero_mass,
                "zero_direction_rows": zero_direction,
                "max_positive_keys": max_support,
                "mean_effective_keys": (difference.compared != 0)
                    .then(|| effective_sum / difference.compared as f64),
            })
        })
        .collect();
    let adjacent = rows[0]
        .record
        .adjacent
        .iter()
        .enumerate()
        .map(|(i, edge)| {
            let mut difference = Summary::default();
            for row in rows {
                if let Some(delta) = &row.record.adjacent[i].difference {
                    difference.add(delta);
                }
            }
            json!({ "from": edge.from, "to": edge.to, "common_rows": difference.json(rows.len()) })
        })
        .collect();
    (arms, adjacent)
}

fn measure(
    registered: &Capture,
    binding: &BoundCapture,
    sources: &VerifiedSources,
    tokens: &[u32],
    fit: &FittedSource,
) -> Result<(ProjectionCapture, Vec<ComparedRow>), Box<dyn Error>> {
    let source = &sources.models[binding.model_index];
    let donor = &sources.models[binding.bank_index];
    let projected = project(source, &registered.input, tokens)?;
    let banks = sketch_banks(&donor.loaded.decoder)?;
    if banks.len() != projected.layers.len() {
        return Err("projected layers and verified bank count differ".into());
    }
    let mut rows = Vec::new();
    for (layer, (projected_layer, bank)) in projected.layers.iter().zip(&banks).enumerate() {
        let median_key_norm = fit
            .key_norms
            .get(layer)
            .map(|calibration| calibration.median_l2);
        for head in 0..projected.shape[0] {
            let projection = oracle::Head::new(projected_layer, projected.shape, head);
            let directions = projection.directions();
            let sketch = oracle::SketchRows::new(&directions, bank, projected.shape[2]);
            for &query in &registered.input.query_rows {
                let record = projection.measure(
                    query,
                    &directions,
                    &sketch,
                    bank,
                    oracle::Settings {
                        gain: fit.cosine.gain,
                        source_exact: source.source.profile.exact(),
                        median_key_norm,
                    },
                );
                if !record
                    .source_max_bound_ratio
                    .is_some_and(|ratio| ratio <= 1.0)
                {
                    return Err(format!("source FP32 context mismatch versus its FP64 reference at layer {layer}, head {head}, row {query}, bound ratio {:?}", record.source_max_bound_ratio).into());
                }
                if record.key_norm_weight.as_ref().is_some_and(|pair| {
                    !pair.constant_control_same_support
                        || pair.constant_control_max_abs > key_norm::TIE_TOLERANCE
                        || pair.constant_control_total_variation > key_norm::TIE_TOLERANCE
                }) {
                    return Err(format!("constant key weight did not preserve normalization at layer {layer}, head {head}, row {query}").into());
                }
                rows.push(ComparedRow {
                    layer,
                    head,
                    record,
                });
            }
        }
    }
    Ok((projected, rows))
}

pub(crate) fn run(spec: &ProbeSpec, digest: &str) -> Result<(), Box<dyn Error>> {
    let start = Instant::now();
    if !available(spec) {
        return Err("registered extra plane draws are not implemented for this probe".into());
    }
    declared_workers(spec)?;
    let mut out = io::stdout().lock();
    if matches!(spec.treatment, Treatment::QueryNormSharpness) {
        return query_norm::run(&mut out, spec, digest, start);
    }
    if matches!(spec.treatment, Treatment::NestedL6) {
        return nested_l6::run(&mut out, spec, digest, start);
    }
    if matches!(spec.treatment, Treatment::PositiveF48) {
        return positive_f48::run(&mut out, spec, digest, start);
    }
    if matches!(spec.treatment, Treatment::SymmetricBeta) {
        return symmetric_beta::run(&mut out, spec, digest, start);
    }
    if matches!(spec.treatment, Treatment::LastLayerRecency) {
        return recency::run(&mut out, spec, digest, start);
    }
    if matches!(spec.treatment, Treatment::FinalLayerRopeShift) {
        return rope_shift::run(&mut out, spec, digest, start);
    }
    if matches!(spec.treatment, Treatment::TablePhaseBank) {
        return table_phase::run(&mut out, spec, digest, start);
    }
    let mut start_receipt = json!({
            "event": "probe_start",
            "schema_version": 1,
            "run_id": spec.run_id,
            "resolved_spec_sha256": digest,
            "resolved_spec": spec,
            "scope": "frozen FP32 source projections, sampled FP64 causal operators",
            "kernel": "ordinary plain Flex exact/composed source forward",
            "source_context_tolerance": "6e-5 * (1 + abs(FP64 reference))",
            "zero_vector_policy": "zero unit direction for cosine and soft; angular unavailable if a visible vector is zero; hard ties nonnegative",
            "hard_zero_mass_policy": "no normalized context, counted separately",
            "downstream_substitutions": false,
            "logits_nll_measured": false,
    });
    if !spec.treatment.is_off() {
        start_receipt["key_norm_protocol"] = json!({
            "weight": "0.5 + r^2 / (r^2 + r0^2)",
            "r0": "per-source, per-layer median of all valid development key norms",
            "constant_control_weight": key_norm::CONSTANT_WEIGHT,
            "absolute_l2_tie_tolerance": key_norm::TIE_TOLERANCE,
        });
    }
    emit(&mut out, start_receipt)?;
    let sources = spec.load_sources()?;
    let inputs = load_inputs(spec, start)?;
    let fitted = calibrations(&mut out, spec, digest, &sources, &inputs, start)?;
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
        let source = &sources.models[binding.model_index].source;
        let donor = &sources.models[binding.bank_index].source;
        let fit = &fitted[&source.manifest_sha256];
        let (projected, rows) = measure(registered, binding, &sources, &inputs[index], fit)
            .map_err(|error| format!("capture {index}: {error}"))?;
        ensure_time(start, spec)?;
        let (arms, adjacent) = summaries(&rows);
        let max_source_error = rows
            .iter()
            .filter_map(|row| row.record.source_context_error.as_ref())
            .map(|error| error.max_abs)
            .fold(0.0, f64::max);
        let max_source_bound_ratio = rows
            .iter()
            .filter_map(|row| row.record.source_max_bound_ratio)
            .fold(0.0, f64::max);
        let [heads, positions, head_dim] = projected.shape;
        let mut receipt = json!({
                "event": "capture",
                "run_id": spec.run_id,
                "resolved_spec_sha256": digest,
                "capture_index": index,
                "binding": registered,
                "source_manifest_sha256": source.manifest_sha256,
                "plane_manifest_sha256": donor.manifest_sha256,
                "actual_shape": [1, heads, positions, head_dim],
                "layers": projected.layers.len(),
                "input_validity": "all-valid",
                "target_validity": "all-valid",
                "verified_next_tokens": positions,
                "measured_layer_head_queries": rows.len(),
                "cosine_gain": fit.cosine.gain,
                "max_source_context_abs_error": max_source_error,
                "max_source_context_bound_ratio": max_source_bound_ratio,
                "arm_summary": arms,
                "adjacent_summary": adjacent,
                "rows": rows.iter().map(ComparedRow::json).collect::<Vec<_>>(),
        });
        if !spec.treatment.is_off() {
            receipt["key_norm_summary"] = json!(key_norm::summarize(
                rows.iter()
                    .filter_map(|row| row.record.key_norm_weight.as_ref())
            ));
        }
        emit(&mut out, receipt)?;
        measured += 1;
        query_rows += rows.len();
    }
    emit(
        &mut out,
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
