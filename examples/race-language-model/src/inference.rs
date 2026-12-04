//! Checked final-position logits from a model-only Flex bundle.

use burn::{
    serde::Serialize,
    tensor::{DType, Device, Int, Tensor, TensorData},
};
use std::{error::Error, fs, path::Path};

use crate::{
    artifact::load_model_bundle,
    config::{AttentionConfig, PaperBeta},
    model::Decoder,
};
#[cfg(feature = "autodiff")]
use crate::{artifact::save_model_bundle, checkpoint::load_checkpoint, data::sha256};

/// Attention profile selected by the saved configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum, Serialize)]
#[serde(crate = "burn::serde", rename_all = "kebab-case")]
pub enum InferenceMode {
    Exact,
    PaperRatioFixed,
    PaperRatioLearned,
    RepoBucketMean,
}

impl From<AttentionConfig> for InferenceMode {
    fn from(attention: AttentionConfig) -> Self {
        match attention {
            AttentionConfig::Exact {} => Self::Exact,
            AttentionConfig::RacePaperRatio {
                beta: PaperBeta::Fixed {},
                ..
            } => Self::PaperRatioFixed,
            AttentionConfig::RacePaperRatio {
                beta: PaperBeta::Learned {},
                ..
            } => Self::PaperRatioLearned,
            AttentionConfig::RaceRepoBucketMean { .. } => Self::RepoBucketMean,
        }
    }
}

/// How a pretokenized RACE prompt handles the verified tokenizer's BOS ID.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BosPolicy {
    /// Use the supplied IDs in order. At least one token is required.
    AsProvided,
    /// Insert BOS before a prompt with no leading BOS. Empty input becomes BOS-only.
    PrependIfMissing,
}

/// Finite FP32 next-token logits in vocabulary index order.
#[derive(Debug, Serialize)]
#[serde(crate = "burn::serde")]
pub struct PromptLogits {
    pub mode: InferenceMode,
    pub attention: AttentionConfig,
    pub start_position: usize,
    pub token_count: usize,
    pub logits: Vec<f32>,
}

/// Final-position logits and identities from a verified model export.
#[derive(Debug, Serialize)]
#[serde(crate = "burn::serde")]
pub struct ModelLogits {
    #[serde(flatten)]
    pub scores: PromptLogits,
    pub manifest_sha256: String,
    pub tokenizer_sha256: String,
}

/// Score one pretokenized prompt on plain Flex from an empty attention history.
///
/// All IDs and absolute positions are checked on the host before creating a prompt tensor.
/// The full causal forward uses the requested offset. Only the last row is read back.
pub fn prompt_logits(
    model: &Decoder,
    tokens: &[u32],
    start_position: usize,
) -> Result<PromptLogits, Box<dyn Error>> {
    let config = model.run_config();
    let token_count = tokens.len();
    if token_count == 0 {
        return Err("prompt must contain at least one token ID".into());
    }
    if start_position
        .checked_add(token_count)
        .is_none_or(|end| end > config.model.max_positions)
    {
        return Err(format!(
            "prompt positions start at {start_position} with length {token_count}, exceeding model limit {}",
            config.model.max_positions
        ).into());
    }
    for (position, &id) in tokens.iter().enumerate() {
        if id as usize >= config.model.vocab_size {
            return Err(format!(
                "prompt token ID {id} at index {position} is outside model vocabulary 0..{}",
                config.model.vocab_size
            )
            .into());
        }
    }
    let device = model.device();
    if device != Device::flex() || device.is_autodiff() {
        return Err("prompt inference requires a plain Flex decoder".into());
    }

    let ids: Vec<i64> = tokens.iter().copied().map(i64::from).collect();
    let inputs = Tensor::<2, Int>::from_data(
        TensorData::new(ids, [1, token_count]),
        (&device, DType::I64),
    );
    let logits = model
        .forward(inputs, None, start_position)?
        .slice([0..1, token_count - 1..token_count])
        .reshape([config.model.vocab_size]);
    if logits.dtype() != DType::F32 {
        return Err("model logits must be FP32".into());
    }
    let logits = logits.try_into_data()?.try_to_vec::<f32>()?;
    if logits.iter().any(|logit| !logit.is_finite()) {
        return Err("model produced non-finite final-position logits".into());
    }
    Ok(PromptLogits {
        mode: config.attention.into(),
        attention: config.attention,
        start_position,
        token_count,
        logits,
    })
}

/// Verify a model export, check optional caller expectations, and score a prompt.
pub fn score_model_bundle(
    directory: &Path,
    tokens: &[u32],
    start_position: usize,
    expected_mode: Option<InferenceMode>,
    expected_tokenizer: Option<&Path>,
) -> Result<ModelLogits, Box<dyn Error>> {
    let bundle = load_model_bundle(directory)?;
    let mode = InferenceMode::from(bundle.manifest.attention);
    if let Some(expected) = expected_mode
        && expected != mode
    {
        return Err(format!(
            "attention mode mismatch: expected {expected:?}, bundle uses {mode:?}"
        )
        .into());
    }
    if let Some(path) = expected_tokenizer {
        let expected = fs::read(path).map_err(|error| {
            format!(
                "cannot read expected tokenizer '{}': {error}",
                path.display()
            )
        })?;
        if expected != bundle.tokenizer_bytes {
            return Err("expected tokenizer bytes differ from the model bundle tokenizer".into());
        }
    }
    Ok(ModelLogits {
        scores: prompt_logits(&bundle.decoder, tokens, start_position)?,
        manifest_sha256: bundle.manifest_sha256,
        tokenizer_sha256: bundle.manifest.tokenizer.artifact.sha256,
    })
}

/// Identity and optional source logits for a completed checkpoint export.
#[cfg(feature = "autodiff")]
#[derive(Debug, Serialize)]
#[serde(crate = "burn::serde")]
pub struct ExportReport {
    pub mode: InferenceMode,
    pub attention: AttentionConfig,
    pub manifest_sha256: String,
    pub tokenizer_sha256: String,
    pub source_completed_epochs: usize,
    pub source_optimizer_steps: usize,
    pub source_probe: Option<PromptLogits>,
}

/// Validate the completed checkpoint and publish its weights as a model-only bundle.
///
/// A requested source probe is evaluated on the checkpoint's plain decoder before publication.
#[cfg(feature = "autodiff")]
pub fn export_checkpoint(
    checkpoint: &Path,
    output: &Path,
    probe: Option<(&[u32], usize)>,
) -> Result<ExportReport, Box<dyn Error>> {
    use burn::module::Module;

    let source = load_checkpoint(checkpoint)?;
    let model = source.model.valid();
    let source_probe = probe
        .map(|(tokens, start)| prompt_logits(&model, tokens, start))
        .transpose()?;
    let manifest = save_model_bundle(output, &model, &source.tokenizer_bytes)?;
    let manifest_bytes = fs::read(&manifest).map_err(|error| {
        format!(
            "cannot read export manifest '{}': {error}",
            manifest.display()
        )
    })?;
    let attention = model.run_config().attention;
    Ok(ExportReport {
        mode: attention.into(),
        attention,
        manifest_sha256: sha256(&manifest_bytes),
        tokenizer_sha256: source.progress.tokenizer_sha256,
        source_completed_epochs: source.progress.completed_epochs,
        source_optimizer_steps: source.progress.optimizer_steps,
        source_probe,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{ModelConfig, RunConfig};
    use burn::module::{Module, ModuleMapper, Param};

    fn model_config() -> RunConfig {
        RunConfig {
            model: ModelConfig {
                width: 4,
                heads: 2,
                kv_heads: 2,
                head_dim: 2,
                layers: 2,
                ffn_width: 7,
                vocab_size: 64,
                max_positions: 8,
                rotary_dim: 2,
                rotary_base: 10_000.0,
            },
            attention: AttentionConfig::RacePaperRatio {
                semantics_version: 1,
                tables: 2,
                planes_per_table: 2,
                beta: PaperBeta::Learned {},
            },
            ..RunConfig::default()
        }
    }

    #[test]
    fn prompt_rejects_empty_ids_and_invalid_absolute_positions() {
        let model = Decoder::init(&model_config(), &Device::flex(), 23, 56).unwrap();
        for (tokens, start, reason) in [
            (&[][..], 0, "at least one token"),
            (&[1, 64], 0, "outside model vocabulary"),
            (&[u32::MAX], 0, "outside model vocabulary"),
            (&[1, 2, 3], 6, "exceeding model limit"),
            (&[1], usize::MAX, "exceeding model limit"),
        ] {
            let error = prompt_logits(&model, tokens, start).unwrap_err();
            assert!(error.to_string().contains(reason), "{error}");
        }
        let output = prompt_logits(&model, &[1, 4, 63], 5).unwrap();
        assert_eq!((output.start_position, output.token_count), (5, 3));
        assert_eq!(output.mode, InferenceMode::PaperRatioLearned);
        let full = model
            .forward(Tensor::from_data([[1, 4, 63]], &model.device()), None, 5)
            .unwrap()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(output.logits, full[128..]);
    }

    #[test]
    fn prompt_rejects_non_finite_vocab_logits() {
        struct NonFiniteHead;

        impl ModuleMapper for NonFiniteHead {
            fn map_float<const D: usize>(
                &mut self,
                parameter: Param<Tensor<D>>,
            ) -> Param<Tensor<D>> {
                if parameter.lazy_shape().as_slice() == [4, 64] {
                    return parameter
                        .map(|weight| Tensor::full(weight.shape(), f32::NAN, &weight.device()));
                }
                parameter
            }
        }

        let model = Decoder::init(&model_config(), &Device::flex(), 23, 56)
            .unwrap()
            .map(&mut NonFiniteHead);
        let error = prompt_logits(&model, &[1, 4], 2).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("non-finite final-position logits")
        );
    }

    #[cfg(feature = "autodiff")]
    #[test]
    fn checkpoint_source_and_model_export_report_identical_prompt_logits() {
        use crate::{
            checkpoint::EpochOptions,
            data::{PrepareOptions, prepare_data},
            training::{PreparedStepOptions, train_prepared_epochs},
        };
        use std::{
            path::PathBuf,
            sync::atomic::{AtomicUsize, Ordering},
        };

        struct Scratch(PathBuf);

        impl Drop for Scratch {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }

        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let scratch = loop {
            let index = NEXT.fetch_add(1, Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("race-d03-{}-{index}", std::process::id()));
            match fs::create_dir(&path) {
                Ok(()) => break Scratch(path),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => panic!("cannot create fixture directory: {error}"),
            }
        };
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures");
        let tokenizer = fixtures.join("tokenizer.json");
        let dataset = prepare_data(
            &fixtures.join("documents.jsonl"),
            &tokenizer,
            &scratch.0.join("prepared"),
            &PrepareOptions {
                seed: 17,
                window: 4,
                source_revision: None,
                source_license: None,
            },
        )
        .unwrap();
        let checkpoint = scratch.0.join("checkpoint");
        let report = train_prepared_epochs(
            &model_config(),
            &dataset,
            1,
            &checkpoint,
            EpochOptions {
                step: PreparedStepOptions {
                    batch_size: 8,
                    learning_rate: 0.001,
                    data_seed: 29,
                    weight_seed: 42,
                    plane_seed: 99,
                },
                accumulation_steps: 4,
                warmup_updates: 0,
            },
        )
        .unwrap();
        let output = scratch.0.join("export");
        assert!(export_checkpoint(&checkpoint, &output, Some((&[1, 64], 2))).is_err());
        assert!(!output.exists());
        let report_export = export_checkpoint(&checkpoint, &output, Some((&[1, 4, 3], 2))).unwrap();
        let loaded = score_model_bundle(
            &output,
            &[1, 4, 3],
            2,
            Some(InferenceMode::PaperRatioLearned),
            Some(&tokenizer),
        )
        .unwrap();
        assert_eq!(
            report_export.source_optimizer_steps,
            report.progress.optimizer_steps
        );
        assert_eq!(report_export.source_completed_epochs, 1);
        assert_eq!(report_export.manifest_sha256, loaded.manifest_sha256);
        assert_eq!(report_export.tokenizer_sha256, loaded.tokenizer_sha256);
        let source = report_export.source_probe.unwrap();
        assert_eq!(
            source
                .logits
                .iter()
                .map(|logit| logit.to_bits())
                .collect::<Vec<_>>(),
            loaded
                .scores
                .logits
                .iter()
                .map(|logit| logit.to_bits())
                .collect::<Vec<_>>(),
        );
        assert_eq!((source.start_position, source.token_count), (2, 3));

        let error =
            score_model_bundle(&output, &[1], 0, Some(InferenceMode::PaperRatioFixed), None)
                .unwrap_err();
        assert!(error.to_string().contains("attention mode mismatch"));
        let different = scratch.0.join("different-tokenizer.json");
        let mut bytes = fs::read(&tokenizer).unwrap();
        bytes.push(b'\n');
        fs::write(&different, bytes).unwrap();
        let error = score_model_bundle(&output, &[1], 0, None, Some(&different)).unwrap_err();
        assert!(error.to_string().contains("tokenizer bytes differ"));
    }
}
