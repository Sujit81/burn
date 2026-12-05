//! Explicit EXP05 key-norm calibration, model-only artifacts, and scoring.

use std::{
    error::Error,
    fs,
    io::Write,
    path::{Path, PathBuf},
};

use burn::{
    serde::{Deserialize, Serialize},
    tensor::Tensor,
};
use burn_pack::AtomicFile;

use crate::{
    artifact::{
        MANIFEST_FILE, ModelManifest, encode_key_norm_model, load_key_norm_members,
        load_model_bundle, read_member,
    },
    batch::{InputMode, TokenBatcher},
    checkpoint::load_training_checkpoint,
    config::RunConfig,
    data::{DatasetSplit, Publication, load_prepared_split, sha256},
    evaluation::evaluate_key_norm,
    model::Decoder,
    paper_ratio_boundary_experiment::SLOTS,
    race::ReferenceInputError,
    training::{PreparedStepOptions, TrialRoute},
};

const PROFILE: &str = "key-norm-gate-v1";
const VERSION: u32 = 1;
const SOURCE_STEP: usize = 1024;
const DEVELOPMENT_WIDTH: usize = 1118;
const DEVELOPMENT_DOCUMENT: &str = "0-train-packed8096-00002748";
const DEVELOPMENT_MANIFEST: &str =
    "37e4cdc45192995f42570fc919ed72469996fd5a2ef57d8050efa4fa6b63cf77";
const DEVELOPMENT_TOKENS: &str = "c195797665b8a4fb64e6d17aaf573c9f2217b0fbda8110b0636b70b4d61336df";
const TOKENIZER: &str = "773799eedfe3bca48ad97c763dac99bf801a59c7d6d50868e81728697ef00d46";

/// Training data order, shared weight initialization, and frozen plane seeds.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(crate = "burn::serde", deny_unknown_fields)]
pub struct Seeds {
    pub data: u64,
    pub weights: u64,
    pub planes: u64,
}

impl From<PreparedStepOptions> for Seeds {
    fn from(options: PreparedStepOptions) -> Self {
        Self {
            data: options.data_seed,
            weights: options.weight_seed,
            planes: options.plane_seed,
        }
    }
}

/// Verified sources and effective FP32 per-layer calibration scales.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(crate = "burn::serde", deny_unknown_fields)]
pub struct Calibration {
    schema_version: u32,
    attention_profile: String,
    seeds: Seeds,
    source_model_manifest_sha256: String,
    source_training_manifest_sha256: String,
    source_step: usize,
    source_config: RunConfig,
    tokenizer_sha256: String,
    development_manifest_sha256: String,
    development_document_id: String,
    development_width: usize,
    development_token_ids_sha256: String,
    layer_medians_f64: Vec<f64>,
    pub(crate) layer_scales: Vec<f32>,
    valid_key_norms_per_layer: Vec<usize>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(crate = "burn::serde", deny_unknown_fields)]
pub(crate) struct Identity {
    attention_profile: String,
    calibration_sha256: String,
}

fn is_digest(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

impl Calibration {
    fn validate(&self) -> Result<(), Box<dyn Error>> {
        if self.schema_version != VERSION
            || self.attention_profile != PROFILE
            || self.source_step != SOURCE_STEP
            || !is_digest(&self.source_model_manifest_sha256)
            || !is_digest(&self.source_training_manifest_sha256)
            || self.tokenizer_sha256 != TOKENIZER
            || self.development_manifest_sha256 != DEVELOPMENT_MANIFEST
            || self.development_document_id != DEVELOPMENT_DOCUMENT
            || self.development_width != DEVELOPMENT_WIDTH
            || self.development_token_ids_sha256 != DEVELOPMENT_TOKENS
        {
            return Err("key-norm calibration identity or registered source is invalid".into());
        }
        self.source_config.validate()?;
        TrialRoute::ExperimentalKeyNormGateV1.check_config(&self.source_config)?;
        let model = &self.source_config.model;
        let expected_count = model
            .heads
            .checked_mul(DEVELOPMENT_WIDTH)
            .ok_or("key-norm calibration sample count overflow")?;
        if model.max_positions < DEVELOPMENT_WIDTH
            || self.layer_scales.len() != model.layers
            || self.layer_medians_f64.len() != model.layers
            || self.valid_key_norms_per_layer.len() != model.layers
            || self
                .valid_key_norms_per_layer
                .iter()
                .any(|&count| count != expected_count)
            || self
                .layer_scales
                .iter()
                .zip(&self.layer_medians_f64)
                .any(|(&scale, &median)| {
                    !scale.is_finite()
                        || scale <= 0.0
                        || !median.is_finite()
                        || (median as f32).to_bits() != scale.to_bits()
                })
        {
            return Err("key-norm calibration layer scales or sample counts are invalid".into());
        }
        Ok(())
    }

    pub(crate) fn read(path: &Path) -> Result<Self, Box<dyn Error>> {
        let record: Self = serde_json::from_slice(&fs::read(path)?)?;
        record.validate()?;
        Ok(record)
    }

    pub(crate) fn identity(&self) -> Result<Identity, Box<dyn Error>> {
        Ok(Identity {
            attention_profile: PROFILE.into(),
            calibration_sha256: sha256(&serde_json::to_vec(self)?),
        })
    }

    pub(crate) fn check_trial(
        &self,
        config: &RunConfig,
        seeds: Seeds,
    ) -> Result<(), Box<dyn Error>> {
        if self.source_config != *config || self.seeds != seeds {
            return Err("key-norm calibration does not match the trial config and seeds".into());
        }
        Ok(())
    }

    pub(crate) fn check_training_data(
        &self,
        manifest: &str,
        tokenizer: &str,
    ) -> Result<(), Box<dyn Error>> {
        if manifest != self.source_training_manifest_sha256 || tokenizer != self.tokenizer_sha256 {
            return Err(
                "key-norm calibration does not match the trial training data and tokenizer".into(),
            );
        }
        Ok(())
    }
}

// Untracked scale cancels algebraically and prevents squaring large raw FP32 coordinates.
// The caller selects literal zero at masked positions before this operation.
pub(crate) fn weight(key: Tensor<4>, reference: f32) -> Tensor<4> {
    let scale = key.clone().detach().abs().max_dim(3).clamp_min(reference);
    let reference = (scale.clone().ones_like() * reference / scale.clone()).square();
    let key_norm = (key / scale).square().sum_dim(3);
    key_norm.clone() / (key_norm + reference) + 0.5
}

// Conservative extra logical FP32 buffers beyond assignment and boundary replay. Include the
// masked input, materialized absolute values, normalization and its adjoints (seven key-shaped
// buffers), per-row scale/fraction and adjoints (twelve), and weighting plus its adjoint (two).
// This is an admission estimate, not a claim about process RSS.
pub(crate) fn scratch_bytes(
    [batch, heads, time, width]: [usize; 4],
) -> Result<usize, ReferenceInputError> {
    width
        .checked_mul(7)
        .and_then(|n| n.checked_add(12 + 2 * SLOTS))
        .and_then(|n| n.checked_mul(time))
        .and_then(|n| n.checked_mul(heads))
        .and_then(|n| n.checked_mul(batch))
        .and_then(|n| n.checked_mul(size_of::<f32>()))
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or(ReferenceInputError::SizeOverflow)
}

#[derive(Deserialize)]
#[serde(crate = "burn::serde")]
struct SourceBoundary {
    schema_version: u32,
    route: TrialRoute,
    step: usize,
    model_manifest_sha256: String,
    restart_manifest_sha256: Option<String>,
}

#[derive(Deserialize)]
#[serde(crate = "burn::serde")]
struct RestartModel {
    model: ModelManifest,
}

/// Bind to a completed unweighted EXP02 snapshot, capture the registered TRAIN-only row,
/// and publish fitted layer medians plus their exact FP32 representations.
pub fn calibrate(
    source_model: &Path,
    expected_source_manifest: &str,
    data: &Path,
    seeds: Seeds,
    output: &Path,
) -> Result<Calibration, Box<dyn Error>> {
    let bundle = load_model_bundle(source_model)?;
    let snapshot = source_model
        .parent()
        .filter(|_| source_model.file_name() == Some("model".as_ref()))
        .ok_or("key-norm calibration requires an EXP02 trial snapshot model directory")?;
    let boundary: SourceBoundary =
        serde_json::from_slice(&read_member(snapshot, "boundary.json")?)?;
    if bundle.manifest_sha256 != expected_source_manifest
        || boundary.schema_version != VERSION
        || boundary.route != TrialRoute::ExperimentalPaperRatio
        || boundary.step != SOURCE_STEP
        || boundary.model_manifest_sha256 != bundle.manifest_sha256
    {
        return Err("key-norm calibration requires the pinned unweighted step-1024 model".into());
    }
    let restart_path = snapshot.join("restart");
    let restart_bytes = read_member(&restart_path, MANIFEST_FILE)?;
    let restart_model: RestartModel = serde_json::from_slice(&restart_bytes)?;
    if boundary.restart_manifest_sha256.as_deref() != Some(sha256(&restart_bytes).as_str())
        || restart_model.model != bundle.manifest
    {
        return Err("key-norm calibration restart does not bind the same source model".into());
    }
    let (restored, cursor) = load_training_checkpoint(&restart_path, true)?;
    let progress = restored.progress.clone();
    if cursor.is_none()
        || progress.optimizer_steps != SOURCE_STEP
        || Seeds::from(progress.options.step) != seeds
        || progress.options.step.batch_size != 8
        || progress.options.accumulation_steps != 1
        || progress.options.step.learning_rate != 0.003
        || progress.options.warmup_updates != 100
        || restored.model.run_config() != bundle.decoder.run_config()
        || restored.tokenizer_bytes != bundle.tokenizer_bytes
    {
        return Err(
            "key-norm calibration source checkpoint does not match the trial seeds and policy"
                .into(),
        );
    }
    drop(restored);
    let config = bundle.decoder.run_config();
    TrialRoute::ExperimentalKeyNormGateV1.check_config(config)?;
    if config.model.max_positions < DEVELOPMENT_WIDTH
        || bundle.manifest.tokenizer.artifact.sha256 != TOKENIZER
    {
        return Err(
            "key-norm calibration source is incompatible with the registered development input"
                .into(),
        );
    }

    let development = load_prepared_split(data, DatasetSplit::Train)?;
    if development.manifest_sha256 != DEVELOPMENT_MANIFEST
        || development.tokenizer_sha256 != TOKENIZER
    {
        return Err("key-norm calibration requires the registered packed TRAIN manifest".into());
    }
    let row = development
        .windows
        .iter()
        .find(|row| row.document_id == DEVELOPMENT_DOCUMENT && row.start == 0)
        .and_then(|row| row.tokens.get(..=DEVELOPMENT_WIDTH))
        .ok_or("key-norm development row or prefix is missing")?;
    let token_digest = sha256(
        &row.iter()
            .flat_map(|id| id.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    if token_digest != DEVELOPMENT_TOKENS {
        return Err("key-norm development token digest differs from registration".into());
    }
    let batcher = TokenBatcher {
        width: DEVELOPMENT_WIDTH,
        vocab_size: development.vocab_size,
        pad_id: development.special_ids.pad,
        input_mode: InputMode::Paired,
    };
    let batch = batcher.collate(&[row], &bundle.decoder.device())?;
    drop(development);
    if batch.input_count != DEVELOPMENT_WIDTH || batch.supervised_count != DEVELOPMENT_WIDTH {
        return Err("key-norm development row must be fully valid".into());
    }
    let captured = bundle
        .decoder
        .key_norm_development_keys(batch.inputs, &batch.input_validity)?;
    let mut medians = Vec::new();
    let mut counts = Vec::new();
    for key in captured {
        let key = key.try_into_data()?.try_to_vec::<f32>()?;
        if key.iter().any(|value| !value.is_finite()) {
            return Err("key-norm calibration source contains nonfinite projected keys".into());
        }
        let mut norms: Vec<_> = key
            .chunks_exact(config.model.head_dim)
            .map(|key| {
                key.iter()
                    .map(|&value| f64::from(value).powi(2))
                    .sum::<f64>()
                    .sqrt()
            })
            .collect();
        norms.sort_unstable_by(f64::total_cmp);
        let count = norms.len();
        if count == 0 {
            return Err("key-norm calibration has no valid keys".into());
        }
        let median = f64::midpoint(norms[(count - 1) / 2], norms[count / 2]);
        medians.push(median);
        counts.push(count);
    }
    let calibration = Calibration {
        schema_version: VERSION,
        attention_profile: PROFILE.into(),
        seeds,
        source_model_manifest_sha256: bundle.manifest_sha256,
        source_training_manifest_sha256: progress.manifest_sha256,
        source_step: SOURCE_STEP,
        source_config: config.clone(),
        tokenizer_sha256: TOKENIZER.into(),
        development_manifest_sha256: DEVELOPMENT_MANIFEST.into(),
        development_document_id: DEVELOPMENT_DOCUMENT.into(),
        development_width: DEVELOPMENT_WIDTH,
        development_token_ids_sha256: token_digest,
        layer_scales: medians.iter().map(|&scale| scale as f32).collect(),
        layer_medians_f64: medians,
        valid_key_norms_per_layer: counts,
    };
    calibration.validate()?;

    let (output, mut file) = AtomicFile::create(output)?;
    serde_json::to_writer_pretty(&mut file, &calibration)?;
    file.write_all(b"\n")?;
    drop(file);
    output.commit_new()?;
    Ok(calibration)
}

#[derive(Deserialize, Serialize)]
#[serde(crate = "burn::serde", deny_unknown_fields)]
struct CandidateManifest {
    schema_version: u32,
    attention_profile: String,
    calibration_sha256: String,
    calibration: Calibration,
    model: ModelManifest,
}

pub(crate) fn save_candidate_model(
    directory: &Path,
    model: &Decoder,
    tokenizer: &[u8],
    calibration: &Calibration,
) -> Result<PathBuf, Box<dyn Error>> {
    if model.run_config() != &calibration.source_config
        || sha256(tokenizer) != calibration.tokenizer_sha256
    {
        return Err(
            "key-norm model configuration or tokenizer differs from the calibration".into(),
        );
    }
    let identity = calibration.identity()?;
    let encoded = encode_key_norm_model(model, tokenizer, &identity.calibration_sha256)?;
    let bytes = serde_json::to_vec_pretty(&CandidateManifest {
        schema_version: VERSION,
        attention_profile: PROFILE.into(),
        calibration_sha256: identity.calibration_sha256,
        calibration: calibration.clone(),
        model: encoded.manifest.clone(),
    })?;
    let mut publication = Publication::create(directory, "key-norm gate model bundle")?;
    encoded.write(&mut publication, tokenizer)?;
    publication.finish(&bytes)
}

fn load_candidate_model(
    directory: &Path,
) -> Result<(Decoder, CandidateManifest, String), Box<dyn Error>> {
    let bytes = read_member(directory, MANIFEST_FILE)?;
    let manifest: CandidateManifest = serde_json::from_slice(&bytes)
        .map_err(|error| format!("expected a key-norm-gate-v1 model manifest: {error}"))?;
    manifest.calibration.validate()?;
    let identity = manifest.calibration.identity()?;
    if manifest.schema_version != VERSION
        || manifest.attention_profile != PROFILE
        || manifest.calibration_sha256 != identity.calibration_sha256
    {
        return Err("key-norm candidate profile or calibration digest mismatch".into());
    }
    let (decoder, tokenizer) =
        load_key_norm_members(directory, &manifest.model, &identity.calibration_sha256)?;
    if decoder.run_config() != &manifest.calibration.source_config
        || sha256(&tokenizer) != manifest.calibration.tokenizer_sha256
    {
        return Err(
            "key-norm candidate configuration or tokenizer differs from the calibration".into(),
        );
    }
    Ok((decoder, manifest, sha256(&bytes)))
}

/// Score exactly one held-out partition using the explicit gated variant of this model.
pub fn evaluate(
    directory: &Path,
    data: &Path,
    split: DatasetSplit,
    batch_size: usize,
    length_aware: bool,
) -> Result<serde_json::Value, Box<dyn Error>> {
    let split_name = match split {
        DatasetSplit::Train => return Err("key-norm scorer requires validation or test".into()),
        DatasetSplit::Validation => "validation",
        DatasetSplit::Test => "test",
    };
    let (model, manifest, model_manifest_sha256) = load_candidate_model(directory)?;
    let split = load_prepared_split(data, split)?;
    let tokenizer = &manifest.model.tokenizer;
    if split.tokenizer_sha256 != tokenizer.artifact.sha256
        || split.vocab_size != tokenizer.vocab_size
        || split.special_ids != tokenizer.special_ids
    {
        return Err("held-out dataset tokenizer differs from the key-norm model tokenizer".into());
    }
    let batcher = TokenBatcher {
        width: split.max_targets,
        vocab_size: tokenizer.vocab_size,
        pad_id: tokenizer.special_ids.pad,
        input_mode: InputMode::Paired,
    };
    let metrics = evaluate_key_norm(
        &model,
        &split,
        &batcher,
        batch_size,
        length_aware,
        &manifest.calibration.layer_scales,
    )?;
    let mut report = serde_json::json!({
        "model_manifest_sha256": model_manifest_sha256,
        "dataset_manifest_sha256": split.manifest_sha256,
        "tokenizer_sha256": tokenizer.artifact.sha256,
        "config": model.run_config(),
        "key_norm_gate": manifest.calibration.identity()?,
    });
    report[split_name] = serde_json::to_value(metrics)?;
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::paper_ratio_boundary_experiment::{Projected, evaluation_context, training_context};
    use burn::tensor::{Bool, Device};

    fn read<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
        tensor.to_data().try_to_vec::<f32>().unwrap()
    }

    fn close(actual: f32, expected: f32) {
        assert!(
            (actual - expected).abs() <= 2.0e-6,
            "{actual} != {expected}"
        );
    }

    #[test]
    fn key_norm_gate_changes_both_summaries_and_preserves_the_norm_gradient() {
        let context = |device: &Device, keys: Tensor<4>| {
            let query = Tensor::ones([1, 1, 2, SLOTS], device);
            let key = query.clone() * weight(keys, 1.0);
            let value = Tensor::from_data([[[[0.0], [1.0]]]], device);
            let projected = Projected {
                query: &query,
                key: &key,
                value: &value,
                validity: None,
            };
            if device.is_autodiff() {
                training_context(projected, usize::MAX).unwrap()
            } else {
                evaluation_context(projected, usize::MAX).unwrap()
            }
        };
        let keys = [[[[1.0_f32, 0.0], [2.0, 0.0]]]];
        let flex = Device::flex();
        let plain = context(&flex, Tensor::from_data(keys, &flex));
        let ad = flex.clone().autodiff();
        let tracked = Tensor::from_data(keys, &ad).require_grad();
        let actual = context(&ad, tracked.clone());

        let expected_tail = 1.3 / 2.3;
        assert_eq!(read(plain), read(actual.clone()));
        close(read(actual.clone())[0], 0.0);
        close(read(actual.clone())[1], expected_tail);
        let gradient = read(tracked.grad(&actual.sum().backward()).unwrap());
        close(gradient[0], -1.3 * 0.5 / (2.3 * 2.3));
        close(gradient[2], (4.0 / 25.0) / (2.3 * 2.3));
        assert_eq!(gradient[1], 0.0);
        assert_eq!(gradient[3], 0.0);

        // Both keys have radius 2 and hence the same positive multiplier. It cancels
        // between numerator and denominator, exactly as in the unweighted fixture.
        let same = context(
            &flex,
            Tensor::from_data([[[[2.0, 0.0], [0.0, 2.0]]]], &flex),
        );
        close(read(same)[1], 0.5);
    }

    #[test]
    fn key_norm_gate_masks_nonfinite_keys_and_keeps_extreme_finite_norms_bounded() {
        let device = Device::flex();
        let key = Tensor::from_data(
            [[[[0.0_f32, 0.0], [f32::MAX, f32::MAX], [f32::NAN, f32::NAN]]]],
            &device,
        );
        let blocked =
            Tensor::<2, Bool>::from_data([[false, false, true]], &device).reshape([1, 1, 3, 1]);
        let weights = read(weight(key.mask_fill(blocked, 0.0), 1.0));
        assert_eq!(weights, [0.5, 1.5, 0.5]);
        let key = Tensor::from_data([[[[0.0_f32], [f32::from_bits(1)]]]], &device);
        assert_eq!(read(weight(key, f32::from_bits(1))), [0.5, 1.0]);
        assert!(matches!(
            scratch_bytes([usize::MAX, 2, 1, 1]),
            Err(ReferenceInputError::SizeOverflow)
        ));
    }
}
