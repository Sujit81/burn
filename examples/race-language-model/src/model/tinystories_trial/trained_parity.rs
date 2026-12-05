//! Local, artifact-bound forward and backward check with no parameter updates.

use std::{
    fs::{self, File},
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
};

use burn::{
    module::ModuleVisitor,
    tensor::{Gradients, TensorData},
};
use serde_json::Value;
use sha2::{Digest, Sha256};

use super::*;
use crate::{
    artifact::{LoadedModel, load_model_bundle},
    batch::{InputMode, TokenBatch, TokenBatcher},
    data::{PreparedWindow, sha256},
    training::next_token_nll,
};

const FULL: usize = 8096;
const PREFIX: usize = 1118;
const MID: usize = 4096;
const HEADS: usize = 4;
const HEAD_DIM: usize = 16;
const VOCAB: usize = 4096;
const STEP: usize = 410;
const GROUP: [usize; 8] = [7626, 2748, 2697, 492, 23542, 6883, 21457, 20745];
const CHECKPOINT_SHA: &str = "50e443457951a13c3742a84ecad76dd53a07d3d5cee875106da92b803ea6563b";
const DATA_SHA: &str = "37e4cdc45192995f42570fc919ed72469996fd5a2ef57d8050efa4fa6b63cf77";
const TRACE_SHA: &str = "3365511d2f1b3152511a67d976017880ea25092d60f124b8cd43bfcf661c65e9";
const BOUNDARY_SHA: &str = "a6ffc0fa3b0eedcd95b0939ad1321177bfaaf136a0b73cf104de68051af8b7e4";
const ROW_SHA: &str = "039483be181fc4b676fedd97e96c0733651b0325f6958b58d970a8f629eda866";
const PREFIX_SHA: &str = "bac131573ab07ddd2dd7b8d78c7a55666c3b972420e3239af0acf2878c918028";
const MID_SHA: &str = "c1305dad6bb56888a09b17b1cbd20a5c887248f5056682db3a85964fb344501c";
const TOKENIZER_SHA: &str = "773799eedfe3bca48ad97c763dac99bf801a59c7d6d50868e81728697ef00d46";
const SHARD_SHA: &str = "0637c83c4b741917d93fd6a9756c5a39bcc63073e354b41bca53d59a4ac9f395";
const SHARD_BYTES: u64 = 939_184_397;

fn json(bytes: &[u8]) -> Value {
    serde_json::from_slice(bytes).unwrap()
}

fn artifact_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/race-performance/race8096.rQ9hna")
}

fn read_fixture() -> (LoadedModel, Vec<u32>) {
    let root = artifact_root();
    let trial = root.join("timed/trial");
    let snapshot = trial.join(format!("snapshots/step-{STEP:010}"));
    let boundary = fs::read(snapshot.join("boundary.json")).unwrap();
    assert_eq!(sha256(&boundary), BOUNDARY_SHA);
    let boundary = json(&boundary);
    assert_eq!(boundary["step"], STEP);
    assert_eq!(boundary["route"], "experimental-paper-ratio");
    assert_eq!(boundary["trace_sha256"], TRACE_SHA);
    assert_eq!(boundary["model_manifest_sha256"], CHECKPOINT_SHA);

    let trace = fs::read(trial.join("steps.jsonl")).unwrap();
    let end = boundary["trace_bytes"]
        .as_u64()
        .unwrap()
        .try_into()
        .unwrap();
    let committed = &trace[..end];
    assert_eq!(sha256(committed), TRACE_SHA);
    let rows = committed.strip_suffix(b"\n").unwrap();
    let group = json(rows.rsplit(|&byte| byte == b'\n').next().unwrap());
    assert_eq!(group["step"], STEP);
    assert_eq!(group["supervised_count"], FULL * GROUP.len());
    assert_eq!(group["padded_positions"], 0);
    let ids: Vec<_> = GROUP
        .iter()
        .map(|suffix| format!("0-train-packed8096-{suffix:08}"))
        .collect();
    let selected = group["selected_windows"].as_array().unwrap();
    assert_eq!(selected.len(), ids.len());
    for (window, id) in selected.iter().zip(&ids) {
        assert_eq!(window["document_id"], id.as_str());
        assert_eq!(window["start"], 0);
    }

    let data = root.join("packed");
    let manifest = fs::read(data.join("manifest.json")).unwrap();
    assert_eq!(sha256(&manifest), DATA_SHA);
    let manifest = json(&manifest);
    assert_eq!(manifest["window"]["max_targets"], FULL);
    assert_eq!(manifest["tokenizer"]["artifact"]["sha256"], TOKENIZER_SHA);
    let train = &manifest["splits"][0];
    assert_eq!(train["name"], "train");
    assert_eq!(train["artifact"]["file"], "train.jsonl");
    assert_eq!(train["artifact"]["sha256"], SHARD_SHA);
    assert_eq!(train["artifact"]["bytes"], SHARD_BYTES);
    assert!(ids.iter().all(|id| {
        train["document_ids"]
            .as_array()
            .unwrap()
            .iter()
            .any(|listed| listed == id.as_str())
    }));

    // The pinned manifest binds the complete shard. Hash every byte, parse only the selected
    // document, and let TokenBatcher verify the selected IDs before forward.
    let marker = format!(r#"{{"document_id":"{}","start":0,"tokens":["#, ids[0]);
    let mut data = BufReader::new(File::open(data.join("train.jsonl")).unwrap());
    let mut digest = Sha256::new();
    let mut seen_bytes = 0u64;
    let mut line = Vec::new();
    let mut selected = None;
    loop {
        line.clear();
        let count = data.read_until(b'\n', &mut line).unwrap();
        if count == 0 {
            break;
        }
        seen_bytes += count as u64;
        digest.update(&line);
        if line.starts_with(marker.as_bytes()) {
            let row: PreparedWindow = serde_json::from_slice(&line).unwrap();
            assert!(selected.replace(row).is_none());
        }
    }
    assert_eq!(seen_bytes, SHARD_BYTES);
    assert_eq!(format!("{:x}", digest.finalize()), SHARD_SHA);
    let row = selected.expect("committed row absent from verified shard");
    assert_eq!(row.document_id, ids[0]);
    assert_eq!(row.start, 0);
    assert_eq!(row.tokens.len(), FULL + 1);
    let ids_sha = |ids: &[u32]| {
        sha256(
            &ids.iter()
                .flat_map(|id| id.to_le_bytes())
                .collect::<Vec<_>>(),
        )
    };
    assert_eq!(ids_sha(&row.tokens), ROW_SHA);
    assert_eq!(ids_sha(&row.tokens[..=PREFIX]), PREFIX_SHA);
    assert_eq!(ids_sha(&row.tokens[..=MID]), MID_SHA);

    let bundle = load_model_bundle(&snapshot.join("model")).unwrap();
    assert_eq!(bundle.manifest_sha256, CHECKPOINT_SHA);
    assert_eq!(sha256(&bundle.tokenizer_bytes), TOKENIZER_SHA);
    let model = bundle.decoder.model_config();
    assert_eq!(model.max_positions, FULL);
    assert_eq!(model.heads, HEADS);
    assert_eq!(model.head_dim, HEAD_DIM);
    assert_eq!(model.vocab_size, VOCAB);
    assert_eq!(model.layers, 2);
    TrialRoute::ExperimentalPaperRatio
        .check_config(bundle.decoder.run_config())
        .unwrap();
    let special = bundle.manifest.tokenizer.special_ids;
    assert_eq!(row.tokens.first(), Some(&special.bos));
    assert_eq!(row.tokens.last(), Some(&special.eos));
    assert!(!row.tokens.contains(&special.pad));
    println!("fixture manifest={CHECKPOINT_SHA} tokenizer={TOKENIZER_SHA} data={DATA_SHA}");
    println!(
        "step={STEP} trace={TRACE_SHA} shard={SHARD_SHA} committed_group={ids:?} selected={}",
        row.document_id
    );
    println!("token_u32_le_full={ROW_SHA} token_u32_le_prefix={PREFIX_SHA}");
    println!("token_u32_le_4096={MID_SHA}");
    (bundle, row.tokens)
}

#[derive(Clone, Copy, Debug)]
enum Route {
    Composed,
    Experimental,
    Native,
}

fn batch(bundle: &LoadedModel, tokens: &[u32], device: &Device) -> TokenBatch {
    let targets = tokens.len() - 1;
    let batch = TokenBatcher {
        width: targets,
        vocab_size: VOCAB,
        pad_id: bundle.manifest.tokenizer.special_ids.pad,
        input_mode: InputMode::Paired,
    }
    .collate(&[tokens], device)
    .unwrap();
    assert_eq!(batch.supervised_count, targets);
    assert_eq!(batch.input_count, targets);
    batch
}

// Use the exact standalone trial entry for each strict route. Its outputs are the already
// normalized hidden state and the untied, bias-free head. Use the identical dense objective
// for every comparison arm, including the ordinary composed entry.
fn route_logits(model: &Decoder, batch: &TokenBatch, route: Route) -> Tensor<3> {
    let inputs = batch.inputs.clone();
    let valid = &batch.input_validity;
    let route = match route {
        Route::Composed => return model.forward(inputs, Some(valid), 0).unwrap(),
        Route::Experimental => TrialRoute::ExperimentalPaperRatio,
        Route::Native => TrialRoute::BurnNativePaperRatio,
    };
    let (hidden, weights, layers) = model.trial_vocabulary(route, inputs, valid).unwrap();
    assert_eq!(layers, 2);
    assert_eq!(weights.dims(), [HEADS * HEAD_DIM, VOCAB]);
    hidden.matmul(weights.unsqueeze())
}

fn values<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    let values = tensor.into_data().try_to_vec::<f32>().unwrap();
    assert!(values.iter().all(|x| x.is_finite()));
    values
}

const VALUE_ATOL: f64 = 6e-5;
const VALUE_RTOL: f64 = 6e-5;
const GRAD_ATOL: f64 = 2e-6;
const GRAD_RTOL: f64 = 2e-3;
const GRAD_RL2: f64 = 2e-3;

fn compare(label: &str, actual: &[f32], expected: &[f32], gradient: bool) {
    assert_eq!(actual.len(), expected.len(), "{label}");
    let (atol, rtol) = if gradient {
        (GRAD_ATOL, GRAD_RTOL)
    } else {
        (VALUE_ATOL, VALUE_RTOL)
    };
    let mut max_abs = 0.0f64;
    let mut worst = (0.0f64, 0usize);
    let mut norm_delta = 0.0;
    let mut norm_ref = 0.0;
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        let (a, e) = (f64::from(a), f64::from(e));
        assert!(a.is_finite() && e.is_finite(), "{label} index {i}");
        let delta = (a - e).abs();
        max_abs = max_abs.max(delta);
        let ratio = delta / (atol + rtol * e.abs());
        if ratio > worst.0 {
            worst = (ratio, i);
        }
        norm_delta += delta * delta;
        norm_ref += e * e;
    }
    let norm = norm_ref.sqrt();
    let rl2 = if norm == 0.0 {
        0.0
    } else {
        norm_delta.sqrt() / norm
    };
    println!(
        "{label} count={} max_abs={max_abs:.8e} relative_l2={rl2:.8e} reference_l2={norm:.8e} worst_bound_ratio={:.8e} worst_index={}",
        actual.len(),
        worst.0,
        worst.1
    );
    assert!(worst.0 <= 1.0, "{label}: elementwise error exceeded bound");
    if gradient && norm > (expected.len() as f64).sqrt() * 1e-8 {
        assert!(
            rl2 <= GRAD_RL2,
            "{label}: gradient relative L2 exceeded bound"
        );
    }
}

struct ModelGradients {
    all: Vec<NamedGradient>,
    theta: [f32; 2],
}

struct NamedGradient {
    path: String,
    shape: Vec<usize>,
    gradient: Option<Vec<f32>>,
}

fn model_gradients(model: &Decoder, grad: &Gradients) -> ModelGradients {
    struct Gather<'a> {
        grad: &'a Gradients,
        path: Vec<String>,
        named: Vec<NamedGradient>,
    }

    impl ModuleVisitor for Gather<'_> {
        fn enter_module(&mut self, name: &str, _container: &str) {
            self.path.push(name.to_owned());
        }

        fn exit_module(&mut self, _name: &str, _container: &str) {
            self.path.pop();
        }

        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            let tensor = param.val();
            let gradient = tensor.grad(self.grad).map(values);
            assert_eq!(gradient.is_some(), param.is_require_grad());
            self.named.push(NamedGradient {
                path: self.path.join("."),
                shape: tensor.dims().to_vec(),
                gradient,
            });
        }
    }
    let mut gather = Gather {
        grad,
        path: Vec::new(),
        named: Vec::new(),
    };
    model.visit(&mut gather);
    gather.named.sort_by(|a, b| a.path.cmp(&b.path));
    assert_eq!(gather.named.len(), 23);
    assert!(
        gather
            .named
            .windows(2)
            .all(|pair| pair[0].path != pair[1].path)
    );
    assert_eq!(
        gather
            .named
            .iter()
            .filter(|item| item.gradient.is_some())
            .count(),
        21
    );
    let theta = std::array::from_fn(|i| {
        let parameters = model.layers[i].attention.race_parameters().unwrap();
        assert!(parameters.planes.val().grad(grad).is_none());
        let value = values(parameters.theta.unwrap().val().grad(grad).unwrap())[0];
        assert_ne!(value, 0.0, "missing learned theta signal in layer {i}");
        value
    });
    ModelGradients {
        all: gather.named,
        theta,
    }
}

fn row_nll(logits: &[f32], tokens: &[u32]) -> Vec<f32> {
    let (rows, rest) = logits.as_chunks::<VOCAB>();
    assert!(rest.is_empty());
    assert_eq!(rows.len() + 1, tokens.len());
    rows.iter()
        .zip(&tokens[1..])
        .map(|(row, &target)| {
            let max = f64::from(row.iter().copied().fold(f32::NEG_INFINITY, f32::max));
            let partition: f64 = row.iter().map(|&v| (f64::from(v) - max).exp()).sum();
            (partition.ln() + (max - f64::from(row[target as usize]))) as f32
        })
        .collect()
}

struct LayerTrace {
    context: Vec<f32>,
    projections: [Vec<f32>; 3],
}

// The training entry intentionally exposes no context hook. Exercise its existing decoder
// traversal a second time. Differentiate each real projected attention call with detached
// Q/K/V leaves and a common nonuniform context probe. These are local operator adjoints.
fn trace_layers(
    model: &Decoder,
    batch: &TokenBatch,
    route: Route,
    qkv_dims: [usize; 4],
) -> (Vec<LayerTrace>, Vec<f32>) {
    let valid = &batch.input_validity;
    let visibility = Visibility::new(Some(valid), false);
    let count = qkv_dims.into_iter().product::<usize>();
    let probe = Tensor::<4>::from_data(
        TensorData::new(
            (0..count)
                .map(|i| ((i % 29) as f32 - 14.0) / 14.0)
                .collect::<Vec<_>>(),
            qkv_dims,
        ),
        &model.device(),
    );
    let mut trace = Vec::new();
    let hidden = model
        .encode_layers(
            batch.inputs.clone(),
            RotaryPositions::Uniform(0),
            &visibility,
            |index, attention, ProjectedQkv { query, key, value }| {
                let qkv = [query, key, value].map(|p| p.detach().require_grad());
                let parameters = attention.race_parameters().unwrap();
                let planes = parameters.planes.val();
                let theta = parameters.theta.unwrap().val();
                let readout = ReferenceReadout::LearnedPaperRatio(&theta);
                let context = match route {
                    Route::Composed => causal_forward(
                        qkv.clone(),
                        &planes,
                        Some(valid),
                        readout,
                        parameters.budget,
                        None,
                    )
                    .map(|output| output.context)
                    .map_err(|error| layer_error(index, error))?,
                    Route::Experimental => experimental(
                        qkv.clone(),
                        &planes,
                        &theta,
                        valid,
                        qkv_dims,
                        parameters.budget,
                    )
                    .map_err(|error| layer_error(index, error))?,
                    Route::Native => native_flex_training_context(
                        qkv.clone(),
                        &planes,
                        Some(valid),
                        readout,
                        parameters.budget,
                    )
                    .map_err(|error| layer_error(index, error))?,
                };
                let detached = context.clone().detach();
                let grad = (context * probe.clone()).mean().backward();
                let projections =
                    qkv.map(|p| values(p.grad(&grad).expect("missing projected adjoint")));
                assert!(projections.iter().all(|p| p.iter().any(|&v| v != 0.0)));
                trace.push(LayerTrace {
                    context: values(detached.clone()),
                    projections,
                });
                Ok(detached)
            },
        )
        .unwrap();
    let logits = values(visibility.zero_rows(model.project_logits(hidden)));
    (trace, logits)
}

struct Observation {
    logits: Vec<f32>,
    losses: Vec<f32>,
    nll: f32,
    gradients: ModelGradients,
    layers: Vec<LayerTrace>,
}

fn observe(bundle: &LoadedModel, tokens: &[u32], route: Route) -> Observation {
    let width = tokens.len() - 1;
    let (scores, nll, gradients) = {
        let model = bundle.decoder.clone().train();
        let batch = batch(bundle, tokens, &model.device());
        let logits = route_logits(&model, &batch, route);
        assert_eq!(logits.dims(), [1, width, VOCAB]);
        let scores = values(logits.clone().detach());
        let nll = next_token_nll(logits, &batch).unwrap();
        assert_eq!(nll.supervised_count, width);
        let mean = nll.mean.clone().into_scalar::<f32>();
        let gradients = model_gradients(&model, &nll.mean.backward());
        (scores, mean, gradients)
    };
    let losses = row_nll(&scores, tokens);
    let row_mean = losses.iter().map(|&x| f64::from(x)).sum::<f64>() / width as f64;
    compare(
        "rowwise/fp32-objective mean",
        &[row_mean as f32],
        &[nll],
        false,
    );
    let model = bundle.decoder.clone().train().no_grad();
    let inputs = batch(bundle, tokens, &model.device());
    let (layers, captured_logits) =
        trace_layers(&model, &inputs, route, [1, HEADS, width, HEAD_DIM]);
    compare(
        &format!("{route:?} T={width} trace/entry logits"),
        &captured_logits,
        &scores,
        false,
    );
    assert_eq!(layers.len(), 2);
    println!(
        "{route:?} T={width} NLL={nll:.9} theta={:?} gradients=21",
        gradients.theta
    );
    let positions = if width == MID {
        [0, 15, 16, 1117, 4079, 4080, 4095]
    } else {
        [0, 15, 16, 1117, 8079, 8080, 8095]
    };
    for position in positions.into_iter().filter(|&position| position < width) {
        let target = tokens[position + 1] as usize;
        println!(
            "{route:?} T={width} position={position} row_nll={:.7} target_logit={:.7} contexts_head0_dim0=[{:.7},{:.7}]",
            losses[position],
            scores[position * VOCAB + target],
            layers[0].context[position * HEAD_DIM],
            layers[1].context[position * HEAD_DIM],
        );
    }
    Observation {
        logits: scores,
        losses,
        nll,
        gradients,
        layers,
    }
}

fn compare_arms(reference: &Observation, actual: &Observation, route: Route, width: usize) {
    let name = format!("{route:?}/Composed T={width}");
    compare(
        &format!("{name} logits"),
        &actual.logits,
        &reference.logits,
        false,
    );
    compare(
        &format!("{name} row NLL"),
        &actual.losses,
        &reference.losses,
        false,
    );
    compare(
        &format!("{name} mean NLL"),
        &[actual.nll],
        &[reference.nll],
        false,
    );
    compare(
        &format!("{name} theta"),
        &actual.gradients.theta,
        &reference.gradients.theta,
        true,
    );
    for (a, e) in actual.gradients.all.iter().zip(&reference.gradients.all) {
        assert_eq!((&a.path, &a.shape), (&e.path, &e.shape));
        match (&a.gradient, &e.gradient) {
            (Some(actual), Some(expected)) => compare(
                &format!("{name} model_grad[{}]", a.path),
                actual,
                expected,
                true,
            ),
            (None, None) => {}
            _ => panic!("{name} unmatched gradient"),
        }
    }
    for (index, (a, e)) in actual.layers.iter().zip(&reference.layers).enumerate() {
        compare(
            &format!("{name} layer[{index}] context"),
            &a.context,
            &e.context,
            false,
        );
        for ((a, e), projection) in a
            .projections
            .iter()
            .zip(&e.projections)
            .zip(["Q", "K", "V"])
        {
            compare(
                &format!("{name} layer[{index}] projected_{projection}_adjoint"),
                a,
                e,
                true,
            );
        }
    }
}

fn prefix_causality(
    bundle: &LoadedModel,
    tokens: &[u32],
    route: Route,
    short: &Observation,
    long: &Observation,
) {
    let output_items = PREFIX * VOCAB;
    compare(
        &format!("{route:?} original short/full prefix logits"),
        &short.logits,
        &long.logits[..output_items],
        false,
    );
    for (index, (short, long)) in short.layers.iter().zip(&long.layers).enumerate() {
        let (short, short_rest) = short.context.as_chunks::<{ PREFIX * HEAD_DIM }>();
        let (long, long_rest) = long.context.as_chunks::<{ FULL * HEAD_DIM }>();
        assert!(short_rest.is_empty() && long_rest.is_empty());
        assert_eq!((short.len(), long.len()), (HEADS, HEADS));
        for (head, (short, long)) in short.iter().zip(long).enumerate() {
            compare(
                &format!("{route:?} original short/full prefix context layer={index} head={head}"),
                short,
                &long[..PREFIX * HEAD_DIM],
                false,
            );
        }
    }

    // Reverse real nonterminal IDs beyond the shared input prefix, spanning multiple 16-row
    // block edges. The next-token label at the boundary may change, so compare only logits.
    let mut suffix_changed = tokens.to_vec();
    suffix_changed[PREFIX..FULL].reverse();
    assert_eq!(&suffix_changed[..PREFIX], &tokens[..PREFIX]);
    let changed = (PREFIX..FULL)
        .find(|&i| suffix_changed[i] != tokens[i])
        .unwrap();
    assert!(changed < PREFIX.next_multiple_of(16));
    // The strict experimental entry requires tracked Q/K/V. Read this forward's logits
    // without backward and discard its temporary graph when the check ends.
    let model = bundle.decoder.clone().train();
    let altered = batch(bundle, &suffix_changed, &model.device());
    let logits = values(route_logits(&model, &altered, route));
    compare(
        &format!("{route:?} suffix perturbation common prefix logits"),
        &logits[..output_items],
        &long.logits[..output_items],
        false,
    );
    let end = (changed + 1) * VOCAB;
    assert_ne!(
        &logits[changed * VOCAB..end],
        &long.logits[changed * VOCAB..end]
    );
    println!(
        "{route:?} suffix mutation first changed input position={changed}; common prefix length={PREFIX}"
    );
}

#[test]
#[ignore = "requires the pinned local I31 packed training shard and step-410 model export"]
fn trained_checkpoint_readout_parity() {
    let (bundle, tokens) = read_fixture();
    {
        let tokens = &tokens[..=MID];
        let reference = observe(&bundle, tokens, Route::Composed);
        for route in [Route::Experimental, Route::Native] {
            let actual = observe(&bundle, tokens, route);
            compare_arms(&reference, &actual, route, MID);
        }
    }

    let reference_short = observe(&bundle, &tokens[..=PREFIX], Route::Composed);
    let reference_long = observe(&bundle, &tokens, Route::Composed);
    prefix_causality(
        &bundle,
        &tokens,
        Route::Composed,
        &reference_short,
        &reference_long,
    );
    for route in [Route::Experimental, Route::Native] {
        let short = observe(&bundle, &tokens[..=PREFIX], route);
        compare_arms(&reference_short, &short, route, PREFIX);
        let long = observe(&bundle, &tokens, route);
        compare_arms(&reference_long, &long, route, FULL);
        prefix_causality(&bundle, &tokens, route, &short, &long);
    }
}
