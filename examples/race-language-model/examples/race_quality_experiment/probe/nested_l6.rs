//! Registered fixed-beta six-table screen. The saved bank is never replaced.

use std::collections::btree_map::Entry;

use burn::tensor::{Distribution, TensorData};
use race_language_model::model::quality_probe::SketchBank;
use rand::{SeedableRng, rngs::StdRng};

use super::*;
use oracle::nested_l6::{BITS_PER_TABLE, NestedRow, NestedSketch, PREFIX_TABLES, TOTAL_TABLES};

const LAYER_SEED_DOMAIN: &str = "RACEEXP03-nested-p3-l6-v1-layer\n";
const MEASURED_ROWS: usize = 640;

#[derive(Debug)]
struct TailBank {
    layer_seed: u64,
    planes: Vec<f32>,
    sha256: String,
}

type TailBanks = BTreeMap<(u64, usize, usize), TailBank>;

fn plane_sha256(planes: &[f32]) -> String {
    sha256(
        &planes
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>(),
    )
}

fn tail_bank(seed: u64, layer: usize, width: usize) -> Result<TailBank, Box<dyn Error>> {
    let mut hash = Sha256::new();
    hash.update(LAYER_SEED_DOMAIN.as_bytes());
    for value in [seed, u64::try_from(layer)?, u64::try_from(width)?] {
        hash.update(value.to_le_bytes());
    }
    let layer_seed = u64::from_le_bytes(hash.finalize()[..8].try_into()?);
    let mut rng = StdRng::seed_from_u64(layer_seed);
    let planes = TensorData::random::<f32, _, _>(
        [TOTAL_TABLES - PREFIX_TABLES, BITS_PER_TABLE, width],
        Distribution::Normal(0.0, 1.0),
        &mut rng,
    )
    .try_to_vec()?;
    let sha256 = plane_sha256(&planes);
    Ok(TailBank {
        layer_seed,
        planes,
        sha256,
    })
}

struct LayerSketch {
    prefix: SketchBank,
    tails: Vec<(u64, SketchBank)>,
    receipt: Value,
}

fn load_layer_sketch(
    prefix: SketchBank,
    layer: usize,
    width: usize,
    draws: &[PlaneDraw],
    cache: &mut TailBanks,
) -> Result<LayerSketch, Box<dyn Error>> {
    let mut tails = Vec::with_capacity(draws.len());
    let mut receipts = Vec::with_capacity(draws.len());
    for draw in draws {
        let bank = match cache.entry((draw.seed, layer, width)) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => entry.insert(tail_bank(draw.seed, layer, width)?),
        };
        tails.push((
            draw.seed,
            SketchBank {
                planes: bank.planes.clone(),
                beta: prefix.beta,
            },
        ));
        receipts.push(json!({
            "seed": draw.seed,
            "layer_seed": bank.layer_seed,
            "appended_planes_sha256": bank.sha256,
        }));
    }
    let receipt = json!({
        "layer": layer,
        "saved_beta": prefix.beta,
        "saved_beta_f32_bits": prefix.beta.to_bits(),
        "prefix_planes_sha256": plane_sha256(&prefix.planes),
        "draws": receipts,
    });
    Ok(LayerSketch {
        prefix,
        tails,
        receipt,
    })
}

fn summary_bytes(heads: usize, width: usize, tables: usize) -> Result<usize, Box<dyn Error>> {
    let row = width
        .checked_add(1)
        .ok_or("nested sketch summary size overflow")?;
    [heads, tables, 1 << BITS_PER_TABLE, row]
        .into_iter()
        .try_fold(size_of::<f32>(), usize::checked_mul)
        .ok_or_else(|| "nested sketch summary size overflow".into())
}

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
struct ComparedRow {
    layer: usize,
    head: usize,
    #[serde(flatten)]
    record: NestedRow,
}

fn measure(
    source: &BoundModel,
    input: &Input,
    tokens: &[u32],
    draws: &[PlaneDraw],
    cache: &mut TailBanks,
    start: Instant,
    spec: &ProbeSpec,
) -> Result<(Value, usize), Box<dyn Error>> {
    let projected = project(source, input, tokens)?;
    let banks = sketch_banks(&source.loaded.decoder)?;
    if banks.len() != projected.layers.len() {
        return Err("nested sketch projected layers and verified bank count differ".into());
    }
    let [heads, positions, head_dim] = projected.shape;
    let mut rows = Vec::new();
    let mut plane_layers = Vec::with_capacity(banks.len());
    for (layer, (projected_layer, bank)) in projected.layers.iter().zip(banks).enumerate() {
        ensure_time(start, spec)?;
        let LayerSketch {
            prefix,
            tails,
            receipt,
        } = load_layer_sketch(bank, layer, head_dim, draws, cache)?;
        plane_layers.push(receipt);
        for head in 0..heads {
            let projection = oracle::Head::new(projected_layer, projected.shape, head);
            let directions = projection.directions();
            let sketch = NestedSketch::new(&directions, head_dim, &prefix, &tails);
            for &query in &input.query_rows {
                let record = projection
                    .nested_l6_row(query, &directions, &sketch)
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
            "layers": plane_layers.len(),
            "input_validity": "all-valid",
            "target_validity": "all-valid",
            "verified_next_tokens": positions,
            "measured_layer_head_queries": measured_rows,
            "max_source_context_abs_error": max_source_context_abs_error,
            "max_source_context_bound_ratio": max_source_context_bound_ratio,
            "logical_summary_bytes_per_layer": {
                "l3": summary_bytes(heads, head_dim, PREFIX_TABLES)?,
                "l6": summary_bytes(heads, head_dim, TOTAL_TABLES)?,
            },
            "plane_layers": plane_layers,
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
            "nested_l6_protocol": {
                "executed_arms": ["raw-dot-softmax", "finite-soft-p3-l3", "nested-p3-l6-v1"],
                "prefix_tables": PREFIX_TABLES,
                "total_tables": TOTAL_TABLES,
                "bits_per_table": BITS_PER_TABLE,
                "saved_beta_fixed": true,
                "duplicate_tail_tolerance": key_norm::TIE_TOLERANCE,
                "first_visible_context_tolerance": key_norm::TIE_TOLERANCE,
                "absolute_l2_tie_tolerance": key_norm::TIE_TOLERANCE,
                "layer_seed_encoding": {
                    "domain": LAYER_SEED_DOMAIN,
                    "inputs": "draw seed, zero-based layer, head dimension as three u64 little-endian words",
                    "result": "first eight SHA-256 bytes interpreted as u64 little-endian",
                },
                "plane_sampling": "locked StdRng and Burn standard normal sample cast to FP32 in table-major order",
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
    let mut cache = TailBanks::new();
    let mut query_rows = 0;
    for (index, (registered, binding)) in spec.captures.iter().zip(&sources.captures).enumerate() {
        ensure_time(start, spec)?;
        let source = &sources.models[binding.model_index];
        let (mut receipt, measured_rows) = measure(
            source,
            &registered.input,
            &inputs[index],
            &spec.plane_draws,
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
            "nested sketch did not measure all 640 registered layer/head/query rows".into(),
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
    fn nested_l6_draws_bind_layer_and_width_and_reuse_planes_at_saved_beta() {
        let seed = 3_454_220_985;
        let first = tail_bank(seed, 0, 16).unwrap();
        let same = tail_bank(seed, 0, 16).unwrap();
        assert_eq!(first.layer_seed, same.layer_seed);
        assert_eq!(first.sha256, same.sha256);
        assert_eq!(first.planes.len(), 3 * 3 * 16);
        assert!(first.planes.iter().all(|x| x.is_finite()));
        for (other_seed, layer, width) in [(seed, 1, 16), (seed, 0, 8), (seed + 1, 0, 16)] {
            let other = tail_bank(other_seed, layer, width).unwrap();
            assert_ne!(other.layer_seed, first.layer_seed);
            assert_ne!(other.sha256, first.sha256);
        }

        let mut cache = TailBanks::new();
        for beta in [0.75, 1.25] {
            let prefix = SketchBank {
                planes: vec![0.0; 3 * 3 * 16],
                beta,
            };
            let layer =
                load_layer_sketch(prefix, 0, 16, &[PlaneDraw { seed, tables: 6 }], &mut cache)
                    .unwrap();
            assert_eq!(layer.prefix.beta, beta);
            assert_eq!(layer.tails[0].1.beta.to_bits(), beta.to_bits());
            assert_eq!(layer.tails[0].1.planes, first.planes);
        }
        assert_eq!(cache.len(), 1);
        assert_eq!(summary_bytes(4, 16, 3).unwrap(), 6_528);
        assert_eq!(summary_bytes(4, 16, 6).unwrap(), 13_056);
    }
}
