use std::{
    fs,
    sync::atomic::{AtomicUsize, Ordering},
};

use burn::tensor::Device;
use race_language_model::{artifact::save_model_bundle, config::RunConfig, model::Decoder};
use serde_json::{Value, json};

use super::*;

const TOKENIZER: &[u8] = include_bytes!("../../fixtures/tokenizer.json");

fn example() -> Value {
    let mut spec = json!({
        "schema_version": 1,
        "experiment_id": "RACEEXP01",
        "stage": "probe",
        "run_id": "RACEEXP01-frozen-operators-seed29-1",
        "attention": {"profile": "experimental-p3-l3-v1", "implementation": "boundary-scan"},
        "recipe": {"profile": "frozen-input-v1"},
        "seed_tuple": {"data": 29, "weights": 42, "planes": 99},
        "budget": {"batch_size": 1, "rayon_workers": 3, "omp_workers": 3,
                   "wall_seconds": 600, "max_rss_bytes": MAX_RSS_BYTES},
        "captures": [{
            "source": {
                "profile": "experimental-p3-l3-v1",
                "model_dir": "nonexistent/model",
                "manifest_sha256": "a".repeat(64),
            },
            "input": {
                "manifest": "nonexistent/data/manifest.json",
                "manifest_sha256": "b".repeat(64),
                "tokenizer_sha256": sha256(TOKENIZER),
                "split": "train",
                "role": "development",
                "document_id": "0-train-fixture",
                "start": 0,
                "position_start": 0,
                "width": 16,
                "token_ids_sha256": "d".repeat(64),
                "query_rows": [0, 15],
            },
        }],
        "arms": [
            "raw-dot-softmax", "calibrated-cosine-softmax", "exact-powered-angular-p3",
            "finite-hard-p3-l3", "finite-soft-p3-l3"
        ],
        "plane_draws": [{"seed": 114, "tables": 6}]
    });
    let mut measured = spec["captures"][0].clone();
    measured["input"]["document_id"] = "0-train-measured".into();
    measured["input"]["token_ids_sha256"] = "e".repeat(64).into();
    measured["input"]["role"] = "training-fixture".into();
    spec["captures"].as_array_mut().unwrap().push(measured);
    spec
}

fn checked(value: Value) -> Result<ProbeSpec, Box<dyn Error>> {
    let spec: ProbeSpec = serde_json::from_value(value)?;
    spec.validate()?;
    Ok(spec)
}

fn rejected(value: Value, expected: &str) {
    let error = checked(value).unwrap_err().to_string();
    assert!(
        error.contains(expected),
        "{error} did not contain {expected}"
    );
}

#[test]
fn spec_roundtrip_and_digest_are_stable_without_opening_artifacts() {
    let spec = checked(example()).unwrap();
    let digest = spec.digest().unwrap();
    let bytes = serde_json::to_vec_pretty(&spec).unwrap();
    let reparsed: ProbeSpec = serde_json::from_slice(&bytes).unwrap();
    reparsed.validate().unwrap();
    assert_eq!(digest, reparsed.digest().unwrap());
    assert!(spec.verify_models().is_err());

    let mut spec = example();
    spec["seed_tuple"]["planes"] = 119.into();
    assert_ne!(digest, checked(spec).unwrap().digest().unwrap());
}

#[test]
fn key_norm_treatment_requires_exp05_and_exact_registered_exp01_captures() {
    let original: Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../docs/race/experiments/RACEEXP01-frozen-operators/probe-spec.json"
    )))
    .unwrap();
    let base = checked(original.clone()).unwrap();
    let original_sha = "2791106911c54d96310229f4cbb8def30787d7085b513d68d41b2b7246789883";
    assert_eq!(base.digest().unwrap(), original_sha);
    let mut switch_off = original.clone();
    switch_off["treatment"] = "off".into();
    assert_eq!(checked(switch_off).unwrap().digest().unwrap(), original_sha);

    let mut weighted = original;
    weighted["treatment"] = "key-norm-weight-v1".into();
    rejected(weighted.clone(), "treatment must be off");
    weighted["experiment_id"] = "RACEEXP05".into();
    rejected(weighted.clone(), "run_id must match RACEEXP05");
    weighted["run_id"] = "RACEEXP05-key-norm-seed29-1".into();
    assert_ne!(
        checked(weighted.clone()).unwrap().digest().unwrap(),
        original_sha
    );

    let mut missing = weighted.clone();
    missing.as_object_mut().unwrap().remove("treatment");
    rejected(missing, "key-norm-weight-v1 for RACEEXP05");
    weighted["captures"][0]["input"]["query_rows"][0] = 1.into();
    rejected(weighted, "requires the registered EXP01 captures");
}

#[test]
fn rejects_unknown_schema_fields_selectors_and_mismatched_arms() {
    let mut spec = example();
    spec["schema_version"] = 2.into();
    rejected(spec, "schema_version");
    let mut spec = example();
    spec["experiment_id"] = "RACEEXP02".into();
    rejected(spec, "unknown variant");
    let mut spec = example();
    spec["stage"] = "train".into();
    rejected(spec, "unknown variant");
    let mut spec = example();
    spec["attention"]["implementation"] = "native-flex".into();
    rejected(spec, "implementation is incompatible");
    let mut spec = example();
    spec["attention"]["profile"] = "unavailable-profile-v1".into();
    rejected(spec, "unknown variant");
    let mut spec = example();
    spec["recipe"]["profile"] = "packing-v1".into();
    rejected(spec, "unknown variant");
    let mut spec = example();
    spec["captures"][0]["input"]["unexpected"] = true.into();
    rejected(spec, "unknown field");
    let mut spec = example();
    spec["arms"][4] = spec["arms"][0].clone();
    rejected(spec, "five core operators");
}

#[test]
fn rejects_budget_violations_and_ambiguous_capture_identity() {
    for (field, value) in [
        ("batch_size", 2),
        ("rayon_workers", 8),
        ("omp_workers", 0),
        ("wall_seconds", 601),
        ("wall_seconds", 0),
        ("max_rss_bytes", MAX_RSS_BYTES + 1),
    ] {
        let mut spec = example();
        spec["budget"][field] = value.into();
        rejected(spec, "RACEEXP01");
    }
    let mut spec = example();
    spec["captures"][0]["input"]["query_rows"] = json!([0, 16]);
    rejected(spec, "within width");
    let mut spec = example();
    spec["captures"][0]["input"]["query_rows"] = json!([0, 0]);
    rejected(spec, "strictly increasing");
    let mut spec = example();
    spec["captures"][0]["input"]["width"] = 8097.into();
    rejected(spec, "8,096");
    let mut spec = example();
    spec["captures"][0]["source"]["manifest_sha256"] = "A".repeat(64).into();
    rejected(spec, "lowercase");
    let mut spec = example();
    spec["run_id"] = "RACEEXP01-../outside-seed29-1".into();
    rejected(spec, "run_id");
    let mut spec = example();
    spec["plane_draws"][0]["tables"] = 13.into();
    rejected(spec, "sampling control");
    let mut spec = example();
    let repeated = spec["captures"][0].clone();
    spec["captures"].as_array_mut().unwrap().push(repeated);
    rejected(spec, "duplicate capture");
    let mut spec = example();
    let mut leaked = spec["captures"][0].clone();
    leaked["input"]["role"] = "validation".into();
    leaked["input"]["split"] = "validation".into();
    leaked["input"]["width"] = 32.into();
    spec["captures"].as_array_mut().unwrap().push(leaked);
    rejected(spec, "conflicting development or validation roles");
    let mut spec = example();
    let mut copied = spec["captures"][0].clone();
    copied["input"]["role"] = "training-fixture".into();
    copied["input"]["document_id"] = "0-train-duplicate-tokens".into();
    copied["input"]["width"] = 32.into();
    spec["captures"].as_array_mut().unwrap().push(copied);
    rejected(spec, "identical token IDs");
    let mut spec = example();
    spec["captures"][0]["input"]["role"] = "training-fixture".into();
    rejected(spec, "requires a development capture");
}

#[test]
fn selected_profile_needs_a_measurement() {
    let mut spec = example();
    spec["captures"][1]["input"]["role"] = "development".into();
    rejected(spec, "measurement from the selected attention profile");

    let mut spec = example();
    spec["captures"][1]["source"]["profile"] = "supplied-paper-ratio-v1".into();
    spec["captures"][1]["source"]["manifest_sha256"] = "f".repeat(64).into();
    rejected(spec, "measurement from the selected attention profile");
}

struct Scratch(PathBuf);

impl Scratch {
    fn create() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        loop {
            let index = NEXT.fetch_add(1, Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("race-i39-{}-{index}", std::process::id()));
            match fs::create_dir(&path) {
                Ok(()) => return Self(path),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(error) => panic!("cannot create fixture directory: {error}"),
            }
        }
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn export(path: &Path, profile: Profile) -> ModelSource {
    let attention = match profile {
        Profile::Exact => AttentionConfig::Exact {},
        Profile::Experimental | Profile::Supplied => AttentionConfig::RacePaperRatio {
            semantics_version: 1,
            tables: 3,
            planes_per_table: 3,
            beta: PaperBeta::Learned {},
        },
    };
    let mut config = RunConfig {
        attention,
        ..RunConfig::default()
    };
    if profile.exact() {
        config.execution.reference_budget_bytes = None;
    }
    let decoder = Decoder::init(&config, &Device::flex(), 42, 99).unwrap();
    save_model_bundle(path, &decoder, TOKENIZER).unwrap();
    ModelSource {
        profile,
        model_dir: path.to_owned(),
        manifest_sha256: sha256(&fs::read(path.join("manifest.json")).unwrap()),
    }
}

fn set_source(spec: &mut Value, source: &ModelSource, donor: Option<&ModelSource>) {
    for capture in spec["captures"].as_array_mut().unwrap() {
        capture["source"] = json!(source);
        capture["plane_source"] = json!(donor);
    }
}

#[test]
fn preflight_verifies_legacy_exact_and_paper_donor_without_dataset_access() {
    let scratch = Scratch::create();
    let exact = export(&scratch.0.join("exact"), Profile::Exact);
    let donor = export(&scratch.0.join("paper"), Profile::Experimental);
    let mut spec = example();
    spec["attention"] = json!({"profile":"burn-exact-v1","implementation":"tiled-exact"});
    set_source(&mut spec, &exact, None);
    rejected(spec.clone(), "requires a learned PaperRatio plane_source");
    set_source(&mut spec, &exact, Some(&donor));
    let parsed = checked(spec.clone()).unwrap();
    let verified = parsed.verify_models().unwrap();
    assert_eq!(verified.len(), 2);
    assert_eq!(verified[0].source, exact);
    assert_eq!(verified[1].source, donor);
    assert_eq!(verified[1].tokenizer_sha256, sha256(TOKENIZER));

    let mut mismatch = spec.clone();
    mismatch["captures"][0]["input"]["position_start"] = verified[0].max_positions.into();
    assert!(
        checked(mismatch)
            .unwrap()
            .verify_models()
            .err()
            .unwrap()
            .to_string()
            .contains("position limit")
    );
    let mut mismatch = spec.clone();
    mismatch["captures"][0]["input"]["tokenizer_sha256"] = "e".repeat(64).into();
    assert!(
        checked(mismatch)
            .unwrap()
            .verify_models()
            .err()
            .unwrap()
            .to_string()
            .contains("tokenizer differs")
    );
    let mut mismatch = spec.clone();
    set_source(
        &mut mismatch,
        &ModelSource {
            manifest_sha256: "0".repeat(64),
            ..exact.clone()
        },
        Some(&donor),
    );
    assert!(
        checked(mismatch)
            .unwrap()
            .verify_models()
            .err()
            .unwrap()
            .to_string()
            .contains("digest mismatch")
    );
    let mut mismatch = spec;
    mismatch["captures"][0]["plane_source"]["model_dir"] = json!(exact.model_dir);
    mismatch["captures"][0]["plane_source"]["manifest_sha256"] = exact.manifest_sha256.into();
    rejected(mismatch, "conflicting source profiles");

    fs::write(donor.model_dir.join("model.bpk"), b"altered").unwrap();
    assert!(parsed.verify_models().is_err());
}

#[test]
fn preflight_rejects_bundle_attention_and_record_budget_before_admission() {
    let scratch = Scratch::create();
    let verified = export(&scratch.0.join("paper"), Profile::Supplied);
    let mut spec = example();
    spec["attention"] = json!({"profile":"supplied-paper-ratio-v1","implementation":"native-flex"});
    set_source(&mut spec, &verified, None);
    assert_eq!(
        checked(spec.clone())
            .unwrap()
            .verify_models()
            .unwrap()
            .len(),
        1
    );

    let mut small = spec.clone();
    small["budget"]["max_rss_bytes"] = 1.into();
    assert!(
        checked(small)
            .unwrap()
            .verify_models()
            .err()
            .unwrap()
            .to_string()
            .contains("record size")
    );
    spec["attention"] = json!({"profile":"burn-exact-v1","implementation":"tiled-exact"});
    let other = export(&scratch.0.join("other"), Profile::Experimental);
    set_source(
        &mut spec,
        &ModelSource {
            profile: Profile::Exact,
            ..verified
        },
        Some(&other),
    );
    assert!(
        checked(spec)
            .unwrap()
            .verify_models()
            .err()
            .unwrap()
            .to_string()
            .contains("attention does not match")
    );
}

#[test]
fn query_norm_requires_the_explicit_switch_and_exact_registered_captures() {
    let original: Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../docs/race/experiments/RACEEXP05-norm-information/query-norm-spec.json"
    )))
    .unwrap();
    let checked_spec = checked(original.clone()).unwrap();
    assert_eq!(checked_spec.captures.len(), 12);
    assert!(probe::available(&checked_spec));
    assert_eq!(
        sha256(&serde_json::to_vec(&checked_spec.captures).unwrap()),
        QUERY_NORM_CAPTURE_SHA256
    );

    let mut changed = original.clone();
    changed["captures"][0]["input"]["query_rows"][0] = 1.into();
    rejected(
        changed,
        "query-norm sharpness requires the registered captures and no extra plane draws",
    );
    let mut draw = original.clone();
    draw["plane_draws"] = serde_json::json!([{"seed": 42, "tables": 4}]);
    rejected(
        draw,
        "query-norm sharpness requires the registered captures and no extra plane draws",
    );

    let mut no_treatment = original.clone();
    no_treatment.as_object_mut().unwrap().remove("treatment");
    rejected(no_treatment, "treatment must be off");
    let mut key_treatment = original;
    key_treatment["treatment"] = "key-norm-weight-v1".into();
    rejected(key_treatment, "requires the registered EXP01 captures");

    let key_norm: Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../docs/race/experiments/RACEEXP05-norm-information/probe-spec.json"
    )))
    .unwrap();
    assert_eq!(
        checked(key_norm).unwrap().digest().unwrap(),
        "ee2e82859a093b5629cbb2eb2629148603a7fb35905bf2b7d320ec32fa9fc79c"
    );
}

#[test]
fn nested_l6_admits_only_registered_capacity_profile_without_development_calibration() {
    let registered: Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../docs/race/experiments/RACEEXP03-sketch-capacity/nested-l6-spec.json"
    )))
    .unwrap();
    let spec = checked(registered.clone()).unwrap();
    assert!(probe::available(&spec));
    assert_eq!(spec.captures.len(), 10);
    assert_eq!(spec.plane_draws.len(), 8);
    for (index, draw) in spec.plane_draws.iter().enumerate() {
        let digest = Sha256::digest(format!("RACEEXP03-nested-p3-l6-v1-draw-{}", index + 1));
        let expected = u32::from_le_bytes(digest[..4].try_into().unwrap());
        assert_eq!(draw.seed, u64::from(expected));
        assert_eq!(draw.tables, 6);
    }

    let mut changed = registered.clone();
    changed["captures"][0]["input"]["query_rows"][0] = 1.into();
    rejected(
        changed,
        "nested sketch requires the registered captures and eight six-table draws",
    );
    let mut changed = registered.clone();
    changed["plane_draws"][0]["tables"] = 7.into();
    rejected(
        changed,
        "nested sketch requires the registered captures and eight six-table draws",
    );
    let mut no_treatment = registered.clone();
    no_treatment.as_object_mut().unwrap().remove("treatment");
    rejected(
        no_treatment,
        "RACEEXP03 requires the nested-p3-l6-v1 treatment",
    );

    let mut previous_route = registered;
    previous_route["experiment_id"] = "RACEEXP01".into();
    previous_route["run_id"] = "RACEEXP01-nested-l6-seeds3-1".into();
    rejected(
        previous_route.clone(),
        "treatment must be off for RACEEXP01",
    );
    previous_route["treatment"] = "off".into();
    rejected(
        previous_route,
        "each measured source model requires a development capture",
    );
}

#[test]
fn positive_f48_requires_the_exact_captures_and_isolated_feature_draws() {
    let registered: Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../docs/race/experiments/RACEEXP11-softmax-features/positive-f48-spec.json"
    )))
    .unwrap();
    let spec = checked(registered.clone()).unwrap();
    assert!(probe::available(&spec));
    assert_eq!(spec.captures.len(), 9);
    assert!(
        spec.captures
            .iter()
            .all(|capture| capture.input.role == InputRole::Validation)
    );
    let draws = spec.feature_draws.as_ref().unwrap();
    assert_eq!(draws.len(), 8);
    for (i, draw) in draws.iter().enumerate() {
        let digest = Sha256::digest(format!("RACEEXP11-positive-gaussian-f48-v1-draw-{}", i + 1));
        assert_eq!(
            draw.seed,
            u64::from(u32::from_le_bytes(digest[..4].try_into().unwrap()))
        );
        assert_eq!(draw.features, 48);
    }

    let expected = "requires the registered captures, eight 48-feature draws and no plane draws";
    let mut changed = registered.clone();
    changed["captures"][0]["input"]["query_rows"][0] = 1.into();
    rejected(changed, expected);
    let mut changed = registered.clone();
    changed["feature_draws"][0]["features"] = 24.into();
    rejected(changed, expected);
    let mut changed = registered.clone();
    changed["plane_draws"] = serde_json::json!([{"seed": 1, "tables": 6}]);
    rejected(changed, expected);

    let mut legacy = example();
    legacy["feature_draws"] = serde_json::json!([]);
    rejected(
        legacy.clone(),
        "feature_draws requires RACEEXP11 positive-gaussian-f48-v1",
    );
    legacy["feature_draws"] = Value::Null;
    rejected(legacy, "invalid type: null");
    let mut selector = registered;
    selector["treatment"] = "query-norm-sharpness-v1".into();
    rejected(
        selector,
        "feature_draws requires RACEEXP11 positive-gaussian-f48-v1",
    );
}

#[test]
fn symmetric_beta_requires_the_exact_held_out_captures_and_disallows_draws() {
    let registered: Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../docs/race/experiments/RACEEXP04-temperature/symmetric-beta-spec.json"
    )))
    .unwrap();
    let spec = checked(registered.clone()).unwrap();
    assert!(probe::available(&spec));
    assert_eq!(spec.captures.len(), 9);
    assert_eq!(
        sha256(&serde_json::to_vec(&spec.captures).unwrap()),
        HELD_OUT_CAPTURE_SHA256
    );
    assert!(
        spec.captures
            .iter()
            .all(|capture| capture.input.role == InputRole::Validation)
    );

    let mut changed = registered.clone();
    changed["captures"][0]["input"]["query_rows"][0] = 1.into();
    rejected(
        changed,
        "RACEEXP04 requires the registered held-out captures and no plane draws",
    );
    let mut changed = registered.clone();
    changed["plane_draws"] = serde_json::json!([{"seed": 1, "tables": 6}]);
    rejected(
        changed,
        "RACEEXP04 requires the registered held-out captures and no plane draws",
    );
    let mut changed = registered.clone();
    changed["feature_draws"] = serde_json::json!([]);
    rejected(
        changed,
        "feature_draws requires RACEEXP11 positive-gaussian-f48-v1",
    );
    let mut changed = registered.clone();
    changed.as_object_mut().unwrap().remove("treatment");
    rejected(
        changed,
        "RACEEXP04 requires the symmetric-beta-v1 treatment",
    );
    let mut old_route = registered;
    old_route["experiment_id"] = "RACEEXP01".into();
    old_route["run_id"] = "RACEEXP01-symmetric-beta-seeds3-1".into();
    rejected(old_route, "treatment must be off for RACEEXP01");
}

#[test]
fn recency_probe_requires_the_frozen_inputs_and_all_five_scored_arms() {
    let registered: Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../docs/race/experiments/RACEEXP10-recency-hybrid/recency-attribution-spec.json"
    )))
    .unwrap();
    let spec = checked(registered.clone()).unwrap();
    assert_eq!(spec.captures.len(), 9);
    assert_eq!(spec.arms, RECENCY_ARMS);
    assert_eq!(
        spec.captures
            .iter()
            .flat_map(|capture| &capture.input.query_rows)
            .filter(|&&row| row >= 64)
            .count(),
        51
    );
    let mut invalid = registered.clone();
    invalid["arms"][1] = "native".into();
    rejected(
        invalid,
        "requires the registered held-out captures and five attribution arms",
    );
    let mut invalid = registered.clone();
    invalid["captures"][1]["input"]["query_rows"][0] = 1.into();
    rejected(
        invalid,
        "requires the registered held-out captures and five attribution arms",
    );
    let mut invalid = registered;
    invalid["treatment"] = "off".into();
    rejected(
        invalid,
        "RACEEXP10 requires the last-layer-recency-v1 treatment",
    );
}

#[test]
fn rope_shift_admits_only_the_registered_bindings_and_arm_order() {
    let registered: Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../docs/race/experiments/RACEEXP06-plane-geometry/rope-shift-spec.json"
    )))
    .unwrap();
    let spec = checked(registered.clone()).unwrap();
    assert_eq!(spec.captures.len(), 9);
    assert_eq!(spec.arms, ROPE_SHIFT_ARMS);
    let mut changed = registered.clone();
    changed["arms"].as_array_mut().unwrap().swap(1, 2);
    rejected(
        changed,
        "requires the registered held-out captures and five RoPE-shift arms",
    );
    let mut changed = registered.clone();
    changed["captures"][1]["input"]["position_start"] = 1.into();
    rejected(
        changed,
        "requires the registered held-out captures and five RoPE-shift arms",
    );
    let mut changed = registered.clone();
    changed["plane_draws"] = json!([{"seed": 1, "tables": 6}]);
    rejected(
        changed,
        "requires the registered held-out captures and five RoPE-shift arms",
    );
    let mut changed = registered.clone();
    changed["feature_draws"] = json!([]);
    rejected(changed, "feature_draws requires RACEEXP11");
    let mut changed = registered;
    changed["treatment"] = "off".into();
    rejected(changed, "requires the final-layer-rope-shift-v1 treatment");
}

#[test]
fn rope_shift_admission_checks_the_shifted_exclusive_end_and_full_rotary_dimension() {
    let mut model = RunConfig::default().model;
    model.max_positions = 4096;
    validate_rope_shift(&model, 17, 3055).unwrap();
    assert!(
        validate_rope_shift(&model, 17, 3056)
            .unwrap_err()
            .to_string()
            .contains("position limit")
    );
    assert!(validate_rope_shift(&model, usize::MAX, 1).is_err());
    model.rotary_dim /= 2;
    assert!(
        validate_rope_shift(&model, 0, 16)
            .unwrap_err()
            .to_string()
            .contains("full-head")
    );
}

#[test]
fn table_phase_accepts_only_the_registered_fresh_captures_and_five_arms() {
    let registered: Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../docs/race/experiments/RACEEXP06-plane-geometry/table-phase-spec.json"
    )))
    .unwrap();
    let spec = checked(registered.clone()).unwrap();
    assert_eq!(spec.captures.len(), 12);
    assert_eq!(spec.arms, TABLE_PHASE_ARMS);
    let error = "requires the registered fresh validation captures and five phase-bank arms";
    let mut changed = registered.clone();
    changed["arms"].as_array_mut().unwrap().swap(1, 2);
    rejected(changed, error);
    let mut changed = registered.clone();
    changed["captures"][1]["plane_source"] = changed["captures"][1]["source"].clone();
    rejected(changed, error);
    let mut changed = registered.clone();
    changed["captures"][1]["input"]["query_rows"][1] = 64.into();
    rejected(changed, error);
    let mut changed = registered.clone();
    changed["plane_draws"] = json!([{"seed": 1, "tables": 6}]);
    rejected(changed, error);
    let mut changed = registered.clone();
    changed["feature_draws"] = json!([]);
    rejected(changed, "feature_draws requires RACEEXP11");
    let mut changed = registered;
    changed["treatment"] = "final-layer-rope-shift-v1".into();
    rejected(
        changed,
        "requires the registered held-out captures and five RoPE-shift arms",
    );
}
