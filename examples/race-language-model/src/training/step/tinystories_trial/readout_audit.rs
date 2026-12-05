//! One no-update replay of the sealed EXP02 experimental training batch.

use std::{io::BufRead, path::Path};

use serde_json::{Value, json};

use super::*;
use crate::{
    artifact::LoadedModel,
    batch::{InputMode, TokenBatcher},
    data::PreparedWindow,
    paper_ratio_boundary_experiment::readout_audit as audit,
};

const ROOT: &str = "../../target/race-quality-experiments/RACEEXP02-paired-baselines-seeds3-1/seed-a/experimental-paper-ratio";
const DATA: &str = "../../target/race-performance/tinystories-data";
const MODEL_SHA: &str = "5e8805fdaa1ad600d9c77b63b9f0c92e94a9548152188daf232ee7ae8684ebac";
const CHECKPOINT_BOUNDARY_SHA: &str =
    "c604f8ccd04d492f5d2f9c2f7e03b7dec58eed117bd0eabed7edb06a4b57915c";
const ARCHIVE_BOUNDARY_SHA: &str =
    "379076703a8749c548d22756e95d30defa1c2471eae97e0e9c039712b01d7aa6";
const CHECKPOINT_TRACE_SHA: &str =
    "23aab56314b74ae33d94b340c5cd81e634b58acfc49a2832c0bf14f0c0dcf24a";
const ARCHIVE_TRACE_SHA: &str = "54487562bff2f5e72a834085a7fac30519360c6aa06980e90aa512d8e2cf0d0f";
const ROW_SHA: &str = "5d1a1a2a8170bc3bcc725d5c1f31e5f9eff01443df52b24b67f2f508c7e3ffed";
const DATA_SHA: &str = "ec743747b590a8a493ca7000409d7a085459b0b44f131f570abb2356fd419417";
const SHARD_SHA: &str = "785a0eaee57dec4723b62c1f706ab9d7993db7c2ec30f7d6a77063d2fae74aec";
const TOKENIZER_SHA: &str = "773799eedfe3bca48ad97c763dac99bf801a59c7d6d50868e81728697ef00d46";
const CHECKPOINT_STEP: usize = 256;
const UPDATE_STEP: usize = 257;
const ARCHIVE_STEP: usize = 1024;
const CHECKPOINT_BYTES: usize = 219_937;
const ARCHIVE_BYTES: usize = 878_336;
const SHARD_BYTES: u64 = 992_176_859;
const SHAPE: [usize; 4] = [8, 4, 412, 16];
const SUPERVISED: usize = 3_111;
const PADDED: usize = 185;
const NLL_TOL: f64 = 2e-4;

const WINDOWS: [(&str, usize, &str); 8] = [
    (
        "0-train-00-00321863",
        372,
        "732438b0456fb2fcc9b9c223ecc9deb2cfb030c0d28c2b307af1db67b4cad2b6",
    ),
    (
        "0-train-01-00018826",
        375,
        "e5a9d9f3b8955807f07e8e3398e9426b3d4528c60208dffd6c9f084b825a5d0a",
    ),
    (
        "0-train-00-00405471",
        376,
        "59894065f3f98d8d97c9b86427d302f27a739656f35f99203f676f1bd8b3304d",
    ),
    (
        "0-train-01-00364769",
        378,
        "ce77e2bd4f97e2691fe7e417db30c577daaa11f74d312306a8070952677cb427",
    ),
    (
        "0-train-01-00083953",
        390,
        "3fa14bfd7b6918cc97c71281764ef8e10481db4ab2c2271767ae22997ca89819",
    ),
    (
        "0-train-01-00172961",
        404,
        "5ac33c2cf863fbc4b6d11515d53b3460478ac2bd5cceb382b7049cf73fff51bb",
    ),
    (
        "0-train-00-00336340",
        404,
        "d56dc3d11a9aa3eeffdf662cf2f068874d0214eaaba46028ecf2506c70ed1791",
    ),
    (
        "0-train-01-00021193",
        412,
        "8b078f62dc2ecb750a95718155ed4c9a8c7e9f656ecf0d329796493aff9a1899",
    ),
];

fn checked_boundary(
    root: &Path,
    step: usize,
    sha: &str,
    trace_bytes: usize,
    trace_sha: &str,
) -> Boundary {
    let path = root.join(format!("{SNAPSHOTS}/step-{step:010}/{BOUNDARY}"));
    let raw = fs::read(path).unwrap();
    assert_eq!(sha256(&raw), sha);
    let boundary: Boundary = serde_json::from_slice(&raw).unwrap();
    assert_eq!(boundary.schema_version, SCHEMA);
    assert_eq!(boundary.route, TrialRoute::ExperimentalPaperRatio);
    assert_eq!(boundary.initial_step, 0);
    assert_eq!(boundary.step, step);
    assert_eq!(boundary.trace_bytes, trace_bytes as u64);
    assert_eq!(boundary.trace_sha256, trace_sha);
    boundary
}

fn checkpoint_and_row(root: &Path) -> (LoadedModel, Value) {
    let saved = checked_boundary(
        root,
        CHECKPOINT_STEP,
        CHECKPOINT_BOUNDARY_SHA,
        CHECKPOINT_BYTES,
        CHECKPOINT_TRACE_SHA,
    );
    assert_eq!(saved.model_manifest_sha256, MODEL_SHA);
    checked_boundary(
        root,
        ARCHIVE_STEP,
        ARCHIVE_BOUNDARY_SHA,
        ARCHIVE_BYTES,
        ARCHIVE_TRACE_SHA,
    );
    let mut trace = Vec::with_capacity(ARCHIVE_BYTES);
    fs::File::open(root.join(TRACE))
        .unwrap()
        .take(ARCHIVE_BYTES as u64)
        .read_to_end(&mut trace)
        .unwrap();
    assert_eq!(trace.len(), ARCHIVE_BYTES);
    assert_eq!(sha256(&trace), ARCHIVE_TRACE_SHA);
    assert_eq!(sha256(&trace[..CHECKPOINT_BYTES]), CHECKPOINT_TRACE_SHA);
    assert_eq!(trace[CHECKPOINT_BYTES - 1], b'\n');
    let raw = trace[CHECKPOINT_BYTES..]
        .split(|&x| x == b'\n')
        .next()
        .unwrap();
    assert_eq!(sha256(raw), ROW_SHA);
    let row: Value = serde_json::from_slice(raw).unwrap();
    assert_eq!(row["step"], UPDATE_STEP);
    assert_eq!(row["input_count"], SUPERVISED);
    assert_eq!(row["supervised_count"], SUPERVISED);
    assert_eq!(row["padded_positions"], PADDED);
    assert_eq!(row["scheduled_positions"], SHAPE[0] * SHAPE[2]);
    assert_eq!(row["admissions"]["chunked_vocab_updates"], 1);
    assert_eq!(row["nll_sum"], 13331.339);
    assert_eq!(row["mean_nll"], 4.2852263);
    let ordered = row["selected_windows"].as_array().unwrap();
    assert_eq!(ordered.len(), WINDOWS.len());
    for (actual, (id, _, _)) in ordered.iter().zip(WINDOWS) {
        assert_eq!(actual["document_id"], id);
        assert_eq!(actual["start"], 0);
    }

    let snapshot = root.join(format!("{SNAPSHOTS}/step-{CHECKPOINT_STEP:010}/{MODEL}"));
    let model = load_model_bundle(&snapshot).unwrap();
    assert_eq!(model.manifest_sha256, MODEL_SHA);
    assert_eq!(sha256(&model.tokenizer_bytes), TOKENIZER_SHA);
    let config = model.decoder.model_config();
    assert_eq!([config.heads, config.head_dim], [SHAPE[1], SHAPE[3]]);
    assert_eq!(
        [config.layers, config.vocab_size, config.max_positions],
        [2, 4096, 4096]
    );
    TrialRoute::ExperimentalPaperRatio
        .check_config(model.decoder.run_config())
        .unwrap();
    (model, row)
}

fn train_windows(root: &Path) -> [PreparedWindow; 8] {
    let manifest_bytes = fs::read(root.join(MANIFEST_FILE)).unwrap();
    assert_eq!(sha256(&manifest_bytes), DATA_SHA);
    let manifest: Value = serde_json::from_slice(&manifest_bytes).unwrap();
    assert_eq!(manifest["tokenizer"]["artifact"]["sha256"], TOKENIZER_SHA);
    let train = &manifest["splits"][0];
    assert_eq!(train["name"], "train");
    assert_eq!(train["artifact"]["file"], "train.jsonl");
    assert_eq!(train["artifact"]["sha256"], SHARD_SHA);
    assert_eq!(train["artifact"]["bytes"], SHARD_BYTES);
    let document_ids = train["document_ids"].as_array().unwrap();
    assert!(
        WINDOWS
            .iter()
            .all(|(id, _, _)| document_ids.iter().any(|listed| listed == *id))
    );

    let file = fs::File::open(root.join("train.jsonl")).unwrap();
    assert_eq!(file.metadata().unwrap().len(), SHARD_BYTES);
    let mut read = BufReader::new(file);
    let mut line = Vec::new();
    let mut digest = Sha256::new();
    let mut bytes = 0;
    let mut selected: [Option<PreparedWindow>; 8] = std::array::from_fn(|_| None);
    let markers =
        WINDOWS.map(|(id, _, _)| format!("{{\"document_id\":\"{id}\",\"start\":0,\"tokens\":["));
    loop {
        line.clear();
        let count = read.read_until(b'\n', &mut line).unwrap();
        if count == 0 {
            break;
        }
        bytes += count as u64;
        digest.update(&line);
        if let Some(lane) = markers.iter().position(|m| line.starts_with(m.as_bytes())) {
            let selected_row: PreparedWindow = serde_json::from_slice(&line).unwrap();
            assert!(selected[lane].replace(selected_row).is_none());
        }
    }
    assert_eq!(bytes, SHARD_BYTES);
    assert_eq!(format!("{:x}", digest.finalize()), SHARD_SHA);
    let rows =
        selected.map(|row| row.expect("registered trace window missing from verified shard"));
    for (row, (id, width, sha)) in rows.iter().zip(WINDOWS) {
        assert_eq!(row.document_id, id);
        assert_eq!(row.start, 0);
        assert_eq!(row.tokens.len(), width + 1);
        let token_bytes: Vec<_> = row.tokens.iter().flat_map(|id| id.to_le_bytes()).collect();
        assert_eq!(sha256(&token_bytes), sha, "registered lane {id}");
    }
    rows
}

fn assert_mask(mask: Tensor<2, Bool>) {
    let mask = mask.into_data().try_to_vec::<bool>().unwrap();
    let tokens = SHAPE[2];
    assert_eq!(mask.len(), SHAPE[0] * tokens);
    for (row, (_, width, _)) in mask.chunks_exact(tokens).zip(WINDOWS) {
        assert!(row[..width].iter().all(|&x| x));
        assert!(row[width..].iter().all(|&x| !x));
    }
}

fn loss_values(nll: NextTokenNll) -> [f32; 2] {
    assert_eq!(nll.supervised_count, SUPERVISED);
    [
        nll.sum.try_into_scalar::<f32>().unwrap(),
        nll.mean.try_into_scalar::<f32>().unwrap(),
    ]
}

#[test]
#[ignore = "requires the verified EXP02 seed-A checkpoint, archive trace, and complete local train shard"]
fn archived_masked_batch_readout_and_loss() {
    let package = Path::new(env!("CARGO_MANIFEST_DIR"));
    let (bundle, row) = checkpoint_and_row(&package.join(ROOT));
    let windows = train_windows(&package.join(DATA));
    let model = bundle.decoder.train();
    let pad = bundle.manifest.tokenizer.special_ids.pad;
    let batch = TokenBatcher {
        width: SHAPE[2],
        vocab_size: model.model_config().vocab_size,
        pad_id: pad,
        input_mode: InputMode::Paired,
    }
    .collate(
        &windows.each_ref().map(|row| row.tokens.as_slice()),
        &model.device(),
    )
    .unwrap();
    assert_eq!(batch.input_count, SUPERVISED);
    assert_eq!(batch.supervised_count, SUPERVISED);
    assert_mask(batch.input_validity.clone());
    assert_mask(batch.target_validity.clone());
    let vocabulary = || {
        model
            .trial_vocabulary(
                TrialRoute::ExperimentalPaperRatio,
                batch.inputs.clone(),
                &batch.input_validity,
            )
            .unwrap()
    };
    let ((hidden, weight, layers), observed) = audit::record(vocabulary);
    assert_eq!(layers, 2);
    assert_eq!(observed.len(), layers);
    for report in &observed {
        assert_eq!(report.boundary_states, 832);
        assert_eq!(report.final_states, 32);
        assert_eq!(report.sampled_queries, 248);
        assert_eq!(report.sampled_valid_queries, 192);
        assert_eq!(report.sampled_masked_queries, 56);
        assert_eq!(report.all_masked_queries_zero, PADDED * SHAPE[1]);
    }

    assert!(SHAPE[0] * SHAPE[2] > chunked_vocab_loss::TILE_ROWS);
    let chunked = |hidden, weight| {
        loss_values(
            chunked_vocab_loss::try_nll(hidden, weight, &batch)
                .unwrap()
                .expect("actual chunked head must admit the batch"),
        )
    };
    let [chunked_sum, chunked_mean] = chunked(&hidden, &weight);
    let (ordinary_hidden, ordinary_weight, ordinary_layers) = vocabulary();
    assert_eq!(ordinary_layers, layers);
    let ordinary = chunked(&ordinary_hidden, &ordinary_weight);
    assert_eq!(
        ordinary.map(f32::to_bits),
        [chunked_sum, chunked_mean].map(f32::to_bits)
    );
    assert_eq!(
        hidden.clone().into_data().as_bytes(),
        ordinary_hidden.into_data().as_bytes(),
        "observer must preserve ordinary hidden values bitwise"
    );

    let blocked = batch
        .input_validity
        .clone()
        .bool_not()
        .unsqueeze_dim::<3>(2);
    let dense_logits = burn::tensor::module::linear(hidden, weight, None).mask_fill(blocked, 0.0);
    let [dense_sum, dense_mean] = loss_values(next_token_nll(dense_logits, &batch).unwrap());
    let archive_mean = row["mean_nll"].as_f64().unwrap();
    let chunked_dense_delta = (f64::from(chunked_mean) - f64::from(dense_mean)).abs();
    let chunked_archive_delta = (f64::from(chunked_mean) - archive_mean).abs();
    let dense_archive_delta = (f64::from(dense_mean) - archive_mean).abs();
    assert!(
        chunked_dense_delta
            .max(chunked_archive_delta)
            .max(dense_archive_delta)
            <= NLL_TOL
    );
    let synthetic = audit::signed_cancellation();
    let evidence = json!({
        "fixture": {
            "checkpoint_step": CHECKPOINT_STEP,
            "replay_step": UPDATE_STEP,
            "archive_step": ARCHIVE_STEP,
            "checkpoint_manifest_sha256": MODEL_SHA,
            "checkpoint_boundary_sha256": CHECKPOINT_BOUNDARY_SHA,
            "checkpoint_trace_prefix_bytes": CHECKPOINT_BYTES,
            "checkpoint_trace_prefix_sha256": CHECKPOINT_TRACE_SHA,
            "archive_boundary_sha256": ARCHIVE_BOUNDARY_SHA,
            "archive_trace_prefix_bytes": ARCHIVE_BYTES,
            "archive_trace_prefix_sha256": ARCHIVE_TRACE_SHA,
            "trace_row_sha256_without_newline": ROW_SHA,
            "data_manifest_sha256": DATA_SHA,
            "train_shard_sha256": SHARD_SHA,
            "train_shard_bytes": SHARD_BYTES,
            "tokenizer_sha256": TOKENIZER_SHA,
            "shape": SHAPE,
            "supervised": SUPERVISED,
            "padded": PADDED,
            "windows": WINDOWS.map(|(id, width, token_sha256)| json!({"id":id, "width":width, "token_sha256":token_sha256})),
        },
        "layers": observed,
        "denominator_and_numerator_method": "actual FP32 read from the saved block tape and the shared kernel, with bitwise context replay",
        "loss": {
            "chunked_nll_sum": chunked_sum,
            "chunked_mean_nll": chunked_mean,
            "dense_nll_sum": dense_sum,
            "dense_mean_nll": dense_mean,
            "archive_nll_sum": row["nll_sum"],
            "archive_mean_nll": archive_mean,
            "chunked_dense_mean_abs_delta": chunked_dense_delta,
            "chunked_archive_mean_abs_delta": chunked_archive_delta,
            "dense_archive_mean_abs_delta": dense_archive_delta,
            "ordinary_observed_chunked_bitwise": true,
            "ordinary_observed_hidden_bitwise": true,
            "mean_nll_tolerance": NLL_TOL,
        },
        "synthetic": synthetic,
        "steps_updated": 0,
    });
    println!("RACEI54_EVIDENCE {evidence}");
}
