//! Model-only artifacts and held-out scoring for the explicit double-beta trial.

use std::{
    error::Error,
    path::{Path, PathBuf},
};

use burn::{
    serde::{Deserialize, Serialize},
    tensor::{Tensor, activation::softplus},
};

use crate::{
    artifact::{
        MANIFEST_FILE, ModelManifest, encode_double_beta_model, load_double_beta_members,
        read_member,
    },
    batch::{InputMode, TokenBatcher},
    data::{DatasetSplit, Publication, load_prepared_split, sha256},
    evaluation::evaluate_double_beta,
    model::Decoder,
};

const VERSION: u32 = 1;
const PROFILE_NAME: &str = "double-beta-v1";
pub(crate) const MULTIPLIER: f32 = 2.0;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(crate = "burn::serde")]
enum Profile {
    #[serde(rename = "double-beta-v1")]
    DoubleBetaV1,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(crate = "burn::serde", deny_unknown_fields)]
pub(crate) struct Identity {
    attention_profile: Profile,
    beta_multiplier: f32,
}

pub(crate) const IDENTITY: Identity = Identity {
    attention_profile: Profile::DoubleBetaV1,
    beta_multiplier: MULTIPLIER,
};

#[derive(Debug, Serialize, Deserialize)]
#[serde(crate = "burn::serde", deny_unknown_fields)]
pub(crate) struct LayerBeta {
    pub(crate) layer: usize,
    pub(crate) theta: f32,
    pub(crate) effective_beta: f32,
}

pub(crate) fn effective_beta(theta: Tensor<1>) -> Tensor<1> {
    softplus(theta, 1.0) * MULTIPLIER
}

#[derive(Serialize, Deserialize)]
#[serde(crate = "burn::serde", deny_unknown_fields)]
struct CandidateManifest {
    schema_version: u32,
    attention_profile: String,
    beta_multiplier: f64,
    beta_layers: Vec<LayerBeta>,
    model: ModelManifest,
}

pub(crate) fn save_candidate_model(
    directory: &Path,
    model: &Decoder,
    tokenizer: &[u8],
) -> Result<PathBuf, Box<dyn Error>> {
    let beta_layers = model.double_beta_layers()?;
    let encoded = encode_double_beta_model(model, tokenizer)?;
    let manifest = serde_json::to_vec_pretty(&CandidateManifest {
        schema_version: VERSION,
        attention_profile: PROFILE_NAME.into(),
        beta_multiplier: f64::from(MULTIPLIER),
        beta_layers,
        model: encoded.manifest.clone(),
    })?;
    let mut publication = Publication::create(directory, "double-beta model bundle")?;
    encoded.write(&mut publication, tokenizer)?;
    publication.finish(&manifest)
}

fn load_candidate_model(
    directory: &Path,
) -> Result<(Decoder, CandidateManifest, String), Box<dyn Error>> {
    let bytes = read_member(directory, MANIFEST_FILE)?;
    let manifest: CandidateManifest = serde_json::from_slice(&bytes)
        .map_err(|error| format!("expected a double-beta-v1 model manifest: {error}"))?;
    if manifest.schema_version != VERSION
        || manifest.attention_profile != PROFILE_NAME
        || manifest.beta_multiplier != f64::from(MULTIPLIER)
    {
        return Err("double-beta candidate profile or multiplier mismatch".into());
    }
    let (decoder, _) = load_double_beta_members(directory, &manifest.model)?;
    let actual = decoder.double_beta_layers()?;
    if manifest.beta_layers.len() != actual.len()
        || manifest
            .beta_layers
            .iter()
            .zip(actual)
            .any(|(declared, actual)| {
                declared.layer != actual.layer
                    || declared.theta.to_bits() != actual.theta.to_bits()
                    || declared.effective_beta.to_bits() != actual.effective_beta.to_bits()
            })
    {
        return Err(
            "double-beta candidate layer metadata differs from the stored parameters".into(),
        );
    }
    Ok((decoder, manifest, sha256(&bytes)))
}

/// Score exactly one held-out partition using the double-beta variant of a verified model.
pub fn evaluate(
    directory: &Path,
    data: &Path,
    split: DatasetSplit,
    batch_size: usize,
    length_aware: bool,
) -> Result<serde_json::Value, Box<dyn Error>> {
    let split_name = match split {
        DatasetSplit::Train => return Err("double-beta scorer requires validation or test".into()),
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
        return Err(
            "held-out dataset tokenizer differs from the double-beta model tokenizer".into(),
        );
    }
    let batcher = TokenBatcher {
        width: split.max_targets,
        vocab_size: tokenizer.vocab_size,
        pad_id: tokenizer.special_ids.pad,
        input_mode: InputMode::Paired,
    };
    let metrics = evaluate_double_beta(&model, &split, &batcher, batch_size, length_aware)?;
    let mut report = serde_json::json!({
        "model_manifest_sha256": model_manifest_sha256,
        "dataset_manifest_sha256": split.manifest_sha256,
        "tokenizer_sha256": tokenizer.artifact.sha256,
        "config": model.run_config(),
        "double_beta": IDENTITY,
        "beta_layers": manifest.beta_layers,
    });
    report[split_name] = serde_json::to_value(metrics)?;
    Ok(report)
}

#[cfg(test)]
mod tests {
    use std::{
        fs,
        time::{SystemTime, UNIX_EPOCH},
    };

    use burn::tensor::Device;

    use super::*;
    use crate::{
        artifact::{load_model_bundle, save_model_bundle},
        config::{AttentionConfig, PaperBeta, RunConfig},
    };

    const TOKENIZER: &[u8] = include_bytes!("../fixtures/tokenizer.json");

    struct Scratch(PathBuf);

    impl Scratch {
        fn create() -> Self {
            let suffix = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let path = std::env::temp_dir()
                .join(format!("race-double-beta-{}-{suffix}", std::process::id()));
            fs::create_dir(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn double_beta_artifact_requires_its_own_role_and_matches_stored_theta() {
        let config = RunConfig {
            attention: AttentionConfig::RacePaperRatio {
                semantics_version: 1,
                tables: 3,
                planes_per_table: 3,
                beta: PaperBeta::Learned {},
            },
            ..RunConfig::default()
        };
        let model = Decoder::init(&config, &Device::flex().autodiff(), 43, 101).unwrap();
        let work = Scratch::create();
        let normal = work.0.join("unweighted");
        let doubled = work.0.join("double");
        save_model_bundle(&normal, &model, TOKENIZER).unwrap();
        let manifest_path = save_candidate_model(&doubled, &model, TOKENIZER).unwrap();
        let (loaded, manifest, digest) =
            load_candidate_model(&doubled).expect("verified double-beta");
        assert_eq!(loaded.run_config(), &config);
        assert!(!loaded.device().is_autodiff());
        assert_eq!(digest, sha256(&fs::read(&manifest_path).unwrap()));
        assert_eq!(manifest.beta_layers.len(), config.model.layers);
        for layer in &manifest.beta_layers {
            assert_eq!(layer.effective_beta.to_bits(), 2.0_f32.to_bits());
        }

        let candidate_error = |path: &Path| load_candidate_model(path).err().unwrap().to_string();
        assert!(candidate_error(&normal).contains("expected a double-beta-v1 model manifest"));
        assert!(load_model_bundle(&doubled).is_err());
        #[cfg(feature = "key-norm-gate-v1")]
        {
            let error = crate::key_norm_gate::evaluate(
                &doubled,
                Path::new("unused"),
                DatasetSplit::Validation,
                1,
                false,
            )
            .unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("expected a key-norm-gate-v1 model manifest")
            );
        }

        let mut changed: serde_json::Value =
            serde_json::from_slice(&fs::read(&manifest_path).unwrap()).unwrap();
        changed["beta_multiplier"] = 1.0.into();
        fs::write(&manifest_path, serde_json::to_vec(&changed).unwrap()).unwrap();
        assert!(candidate_error(&doubled).contains("candidate profile or multiplier mismatch"));
        changed["beta_multiplier"] = 2.000_000_01.into();
        fs::write(&manifest_path, serde_json::to_vec(&changed).unwrap()).unwrap();
        assert!(candidate_error(&doubled).contains("candidate profile or multiplier mismatch"));
        changed["beta_multiplier"] = 2.0.into();
        changed["beta_layers"][0]["theta"] = 0.77.into();
        fs::write(&manifest_path, serde_json::to_vec(&changed).unwrap()).unwrap();
        assert!(
            candidate_error(&doubled).contains("layer metadata differs from the stored parameters")
        );

        // The normal manifest schema is valid, but stripping the wrapper cannot select
        // the normal evaluator over this separately tagged pack.
        fs::write(&manifest_path, serde_json::to_vec(&manifest.model).unwrap()).unwrap();
        let ordinary = load_model_bundle(&doubled).unwrap_err().to_string();
        assert!(ordinary.contains("burnpack role or metadata"));
        #[cfg(feature = "key-norm-gate-v1")]
        assert!(
            crate::artifact::load_key_norm_members(&doubled, &manifest.model, &"0".repeat(64))
                .unwrap_err()
                .to_string()
                .contains("burnpack role or metadata")
        );
    }
}
