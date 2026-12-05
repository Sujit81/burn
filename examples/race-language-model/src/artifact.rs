//! Immutable model-only export bundles for the Flex decoder.

use burn::{
    config::config_to_json,
    module::Module,
    serde::{Deserialize, Deserializer, Serialize},
    store::ModuleRecord,
    tensor::{Bytes, DType, Device},
};
use burn_pack::{Reader, Writer};
use std::{
    collections::HashSet,
    error::Error,
    fs,
    path::{Path, PathBuf},
};

use crate::{
    config::{AttentionConfig, ModelConfig, PaperBeta, RunConfig},
    data::{Publication, SpecialIds, TOKENIZER_KIND, TOKENIZER_SCHEMA_VERSION, Tokenizer, sha256},
    model::Decoder,
};

const SCHEMA_VERSION: u32 = 1;
const INITIALIZATION_SCHEMA_VERSION: u32 = 2;
pub(crate) const MANIFEST_FILE: &str = "manifest.json";
const CONFIG_FILE: &str = "config.json";
const TOKENIZER_FILE: &str = "tokenizer.json";
const MODEL_FILE: &str = "model.bpk";

const PACK_ROLE: &str = "race.role";
const PACK_CONFIG: &str = "race.config_sha256";
const PACK_TOKENIZER: &str = "race.tokenizer_sha256";
const MODEL_ROLE: &str = "model_export_v1";
const INITIALIZED_MODEL_ROLE: &str = "model_export_v2";
const PACK_INITIALIZATION: &str = "race.initialization_sha256";

#[derive(Clone, Copy)]
enum ModelBinding<'a> {
    Native(Option<&'a str>),
    #[cfg(feature = "key-norm-gate-v1")]
    KeyNorm(&'a str),
    #[cfg(feature = "double-beta-v1")]
    DoubleBeta,
}

impl<'a> ModelBinding<'a> {
    fn metadata(self) -> (&'static str, Option<(&'static str, &'a str)>) {
        match self {
            Self::Native(None) => (MODEL_ROLE, None),
            Self::Native(Some(digest)) => {
                (INITIALIZED_MODEL_ROLE, Some((PACK_INITIALIZATION, digest)))
            }
            #[cfg(feature = "key-norm-gate-v1")]
            Self::KeyNorm(digest) => (
                "key_norm_gate_model_v1",
                Some(("race.key_norm_calibration_sha256", digest)),
            ),
            #[cfg(feature = "double-beta-v1")]
            Self::DoubleBeta => (
                "double_beta_model_v1",
                Some(("race.double_beta_multiplier", "2.0")),
            ),
        }
    }
}

// All recorded parameters, including frozen planes, must replace this initialization.
const PLACEHOLDER_WEIGHT_SEED: u64 = 0;
const PLACEHOLDER_PLANE_SEED: u64 = 1;

/// Artifact role for a model-only export.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(crate = "burn::serde", rename_all = "snake_case")]
pub enum BundleKind {
    ModelExport,
}

/// Position indexing semantics for the stored decoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(crate = "burn::serde", rename_all = "snake_case")]
pub enum PositionPolicy {
    AbsoluteZeroBased,
}

/// Canonical member path and identity of its exact bytes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(crate = "burn::serde", deny_unknown_fields)]
pub struct BundleFile {
    pub file: String,
    pub bytes: usize,
    pub sha256: String,
}

impl BundleFile {
    pub(crate) fn new(file: &str, bytes: &[u8]) -> Self {
        Self {
            file: file.to_owned(),
            bytes: bytes.len(),
            sha256: sha256(bytes),
        }
    }

    pub(crate) fn read(
        &self,
        directory: &Path,
        expected_file: &str,
    ) -> Result<Vec<u8>, Box<dyn Error>> {
        if self.file != expected_file {
            return Err(format!(
                "model bundle expects canonical filename {expected_file:?}, got {:?}",
                self.file
            )
            .into());
        }
        let bytes = read_member(directory, expected_file)?;
        if bytes.len() != self.bytes || sha256(&bytes) != self.sha256 {
            return Err(
                format!("model bundle member {expected_file:?} size or checksum mismatch").into(),
            );
        }
        Ok(bytes)
    }
}

/// Tokenizer version, vocabulary and reserved IDs bound to the stored bytes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(crate = "burn::serde", deny_unknown_fields)]
pub struct BundleTokenizer {
    pub artifact: BundleFile,
    pub schema_version: u32,
    pub kind: String,
    pub vocab_size: usize,
    pub special_ids: SpecialIds,
}

impl BundleTokenizer {
    fn parse(bytes: &[u8], config: &RunConfig) -> Result<Self, Box<dyn Error>> {
        let tokenizer = Tokenizer::parse(bytes)?;
        if tokenizer.vocab_size() != config.model.vocab_size {
            return Err(format!(
                "bundle tokenizer vocabulary {} differs from decoder vocabulary {}",
                tokenizer.vocab_size(),
                config.model.vocab_size
            )
            .into());
        }
        Ok(Self {
            artifact: BundleFile::new(TOKENIZER_FILE, bytes),
            schema_version: TOKENIZER_SCHEMA_VERSION,
            kind: TOKENIZER_KIND.to_owned(),
            vocab_size: tokenizer.vocab_size(),
            special_ids: tokenizer.special_ids(),
        })
    }
}

/// Versioned manifest binding model state, configuration and tokenizer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(crate = "burn::serde", deny_unknown_fields)]
pub struct ModelManifest {
    pub schema_version: u32,
    pub kind: BundleKind,
    pub position_policy: PositionPolicy,
    pub model: ModelConfig,
    pub attention: AttentionConfig,
    pub config: BundleFile,
    pub tokenizer: BundleTokenizer,
    pub model_record: BundleFile,
    #[serde(
        default,
        deserialize_with = "deserialize_initialization",
        skip_serializing_if = "Option::is_none"
    )]
    pub initialization: Option<ModelInitialization>,
}

/// Provenance for a model initialized from a verified native Exact export.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(
    crate = "burn::serde",
    deny_unknown_fields,
    tag = "kind",
    rename_all = "snake_case"
)]
pub enum ModelInitialization {
    FromExact {
        source_manifest_sha256: String,
        source_model_sha256: String,
        plane_seed: u64,
    },
}

fn deserialize_initialization<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<ModelInitialization>, D::Error> {
    ModelInitialization::deserialize(deserializer).map(Some)
}

fn initialization_digest(
    version: u32,
    attention: AttentionConfig,
    initialization: Option<&ModelInitialization>,
) -> Result<Option<String>, Box<dyn Error>> {
    match (version, initialization) {
        (SCHEMA_VERSION, None) => Ok(None),
        (INITIALIZATION_SCHEMA_VERSION, Some(initialization)) => {
            let ModelInitialization::FromExact { source_manifest_sha256, source_model_sha256, .. } = initialization;
            let is_sha256 = |text: &str| text.len() == 64 && text.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'));
            if matches!(attention, AttentionConfig::Exact {})
                || !is_sha256(source_manifest_sha256) || !is_sha256(source_model_sha256)
            {
                return Err("invalid Exact initialization provenance for the model bundle".into());
            }
            Ok(Some(sha256(&serde_json::to_vec(initialization)?)))
        }
        _ => Err(format!("unsupported model bundle schema_version {version} or inconsistent initialization provenance").into()),
    }
}

/// A verified bundle loaded on plain Flex with its exact tokenizer bytes.
#[derive(Debug)]
pub struct LoadedModel {
    pub decoder: Decoder,
    pub manifest: ModelManifest,
    pub tokenizer_bytes: Vec<u8>,
    pub manifest_sha256: String,
}

/// Export the decoder's current FP32 model record to a new directory.
///
/// Uses the decoder's active configuration and checks the exact tokenizer bytes against it.
/// The completed manifest is published last. Existing output is preserved. This fixture-scale
/// implementation builds and validates the complete model pack in memory.
pub fn save_model_bundle(
    output: &Path,
    model: &Decoder,
    tokenizer_bytes: &[u8],
) -> Result<PathBuf, Box<dyn Error>> {
    publish_model(
        output,
        encode_model(model, tokenizer_bytes)?,
        tokenizer_bytes,
    )
}

pub(crate) fn save_initialized_model_bundle(
    output: &Path,
    model: &Decoder,
    tokenizer_bytes: &[u8],
    initialization: ModelInitialization,
) -> Result<PathBuf, Box<dyn Error>> {
    let encoded = encode_model_with_initialization(model, tokenizer_bytes, Some(initialization))?;
    publish_model(output, encoded, tokenizer_bytes)
}

fn publish_model(
    output: &Path,
    encoded: EncodedModel,
    tokenizer_bytes: &[u8],
) -> Result<PathBuf, Box<dyn Error>> {
    let mut manifest_bytes = serde_json::to_vec_pretty(&encoded.manifest)?;
    manifest_bytes.push(b'\n');

    let mut publication = Publication::create(output, "model bundle")?;
    encoded.write(&mut publication, tokenizer_bytes)?;
    publication.finish(&manifest_bytes)
}

pub(crate) struct EncodedModel {
    pub manifest: ModelManifest,
    config_bytes: String,
    record: Bytes,
}

impl EncodedModel {
    pub(crate) fn write(
        &self,
        publication: &mut Publication<'_>,
        tokenizer_bytes: &[u8],
    ) -> Result<(), Box<dyn Error>> {
        publication.write(CONFIG_FILE, self.config_bytes.as_bytes())?;
        publication.write(TOKENIZER_FILE, tokenizer_bytes)?;
        publication.write(MODEL_FILE, &self.record)
    }
}

pub(crate) fn encode_model(
    model: &Decoder,
    tokenizer_bytes: &[u8],
) -> Result<EncodedModel, Box<dyn Error>> {
    encode_model_with_initialization(model, tokenizer_bytes, None)
}

fn encode_model_with_initialization(
    model: &Decoder,
    tokenizer_bytes: &[u8],
    initialization: Option<ModelInitialization>,
) -> Result<EncodedModel, Box<dyn Error>> {
    let config = export_config(model)?;
    let schema_version = if initialization.is_some() {
        INITIALIZATION_SCHEMA_VERSION
    } else {
        SCHEMA_VERSION
    };
    let provenance =
        initialization_digest(schema_version, config.attention, initialization.as_ref())?;
    encode_bound_model(
        model,
        tokenizer_bytes,
        config,
        schema_version,
        initialization,
        ModelBinding::Native(provenance.as_deref()),
    )
}

#[cfg(feature = "key-norm-gate-v1")]
pub(crate) fn encode_key_norm_model(
    model: &Decoder,
    tokenizer_bytes: &[u8],
    calibration_digest: &str,
) -> Result<EncodedModel, Box<dyn Error>> {
    encode_bound_model(
        model,
        tokenizer_bytes,
        export_config(model)?,
        SCHEMA_VERSION,
        None,
        ModelBinding::KeyNorm(calibration_digest),
    )
}

#[cfg(feature = "double-beta-v1")]
pub(crate) fn encode_double_beta_model(
    model: &Decoder,
    tokenizer_bytes: &[u8],
) -> Result<EncodedModel, Box<dyn Error>> {
    encode_bound_model(
        model,
        tokenizer_bytes,
        export_config(model)?,
        SCHEMA_VERSION,
        None,
        ModelBinding::DoubleBeta,
    )
}

fn export_config(model: &Decoder) -> Result<&RunConfig, Box<dyn Error>> {
    if model.device() != Device::flex() {
        return Err("model export requires a Flex decoder".into());
    }
    let config = model.run_config();
    config.validate()?;
    Ok(config)
}

fn encode_bound_model(
    model: &Decoder,
    tokenizer_bytes: &[u8],
    config: &RunConfig,
    schema_version: u32,
    initialization: Option<ModelInitialization>,
    binding: ModelBinding<'_>,
) -> Result<EncodedModel, Box<dyn Error>> {
    let tokenizer = BundleTokenizer::parse(tokenizer_bytes, config)?;
    let config_bytes = config_to_json(config);
    let config_file = BundleFile::new(CONFIG_FILE, config_bytes.as_bytes());
    let record = model.clone().into_record().into_bytes()?;
    let tensors = Reader::from_bytes(record)?.into_tensors()?;
    let record = pack_model(
        tensors,
        &config_file.sha256,
        &tokenizer.artifact.sha256,
        binding,
    )?
    .shared();
    // Validate against a fresh decoder before the manifest can become visible.
    decode_record(
        config,
        record.clone(),
        &config_file.sha256,
        &tokenizer.artifact.sha256,
        binding,
    )?;

    let manifest = ModelManifest {
        schema_version,
        kind: BundleKind::ModelExport,
        position_policy: PositionPolicy::AbsoluteZeroBased,
        model: config.model.clone(),
        attention: config.attention,
        config: config_file,
        tokenizer,
        model_record: BundleFile::new(MODEL_FILE, &record),
        initialization,
    };
    Ok(EncodedModel {
        manifest,
        config_bytes,
        record,
    })
}

/// Verify an export and reconstruct the exact recorded decoder on plain Flex.
///
/// All members are parsed or loaded from the same memory bytes whose size and digest were
/// checked. The cross-file digests establish local integrity and consistency.
pub fn load_model_bundle(directory: &Path) -> Result<LoadedModel, Box<dyn Error>> {
    let manifest_bytes = read_member(directory, MANIFEST_FILE)?;
    let manifest: ModelManifest = serde_json::from_slice(&manifest_bytes)?;
    let (decoder, tokenizer_bytes) = load_model_members(directory, &manifest)?;
    Ok(LoadedModel {
        decoder,
        manifest,
        tokenizer_bytes,
        manifest_sha256: sha256(&manifest_bytes),
    })
}

pub(crate) fn load_model_members(
    directory: &Path,
    manifest: &ModelManifest,
) -> Result<(Decoder, Vec<u8>), Box<dyn Error>> {
    let provenance = initialization_digest(
        manifest.schema_version,
        manifest.attention,
        manifest.initialization.as_ref(),
    )?;
    load_bound_model_members(
        directory,
        manifest,
        ModelBinding::Native(provenance.as_deref()),
    )
}

#[cfg(feature = "key-norm-gate-v1")]
pub(crate) fn load_key_norm_members(
    directory: &Path,
    manifest: &ModelManifest,
    calibration_digest: &str,
) -> Result<(Decoder, Vec<u8>), Box<dyn Error>> {
    if manifest.schema_version != SCHEMA_VERSION || manifest.initialization.is_some() {
        return Err("invalid underlying key-norm model member manifest".into());
    }
    load_bound_model_members(
        directory,
        manifest,
        ModelBinding::KeyNorm(calibration_digest),
    )
}

#[cfg(feature = "double-beta-v1")]
pub(crate) fn load_double_beta_members(
    directory: &Path,
    manifest: &ModelManifest,
) -> Result<(Decoder, Vec<u8>), Box<dyn Error>> {
    if manifest.schema_version != SCHEMA_VERSION || manifest.initialization.is_some() {
        return Err("invalid underlying double-beta model member manifest".into());
    }
    load_bound_model_members(directory, manifest, ModelBinding::DoubleBeta)
}

fn load_bound_model_members(
    directory: &Path,
    manifest: &ModelManifest,
    binding: ModelBinding<'_>,
) -> Result<(Decoder, Vec<u8>), Box<dyn Error>> {
    let config_bytes = manifest.config.read(directory, CONFIG_FILE)?;
    let config: RunConfig = serde_json::from_slice(&config_bytes)?;
    config.validate()?;
    if manifest.model != config.model || manifest.attention != config.attention {
        return Err(
            "model bundle manifest topology or attention differs from the stored configuration"
                .into(),
        );
    }
    let tokenizer_bytes = manifest
        .tokenizer
        .artifact
        .read(directory, TOKENIZER_FILE)?;
    if manifest.tokenizer != BundleTokenizer::parse(&tokenizer_bytes, &config)? {
        return Err("model bundle tokenizer metadata differs from the stored tokenizer".into());
    }
    let bytes = Bytes::from_bytes_vec(manifest.model_record.read(directory, MODEL_FILE)?).shared();
    let decoder = decode_record(
        &config,
        bytes,
        &manifest.config.sha256,
        &manifest.tokenizer.artifact.sha256,
        binding,
    )?;
    Ok((decoder, tokenizer_bytes))
}

pub(crate) fn read_member(directory: &Path, file: &str) -> Result<Vec<u8>, Box<dyn Error>> {
    let path = directory.join(file);
    fs::read(&path).map_err(|error| format!("cannot read '{}': {error}", path.display()).into())
}

fn pack_model(
    tensors: Vec<burn_pack::Tensor>,
    config_sha256: &str,
    tokenizer_sha256: &str,
    binding: ModelBinding<'_>,
) -> Result<Bytes, burn_pack::Error> {
    let (role, extra) = binding.metadata();
    let writer = Writer::new(tensors)
        .with_metadata(PACK_CONFIG, config_sha256)
        .with_metadata(PACK_TOKENIZER, tokenizer_sha256)
        .with_metadata(PACK_ROLE, role);
    match extra {
        Some((key, digest)) => writer.with_metadata(key, digest),
        None => writer,
    }
    .into_bytes()
}

fn decode_record(
    config: &RunConfig,
    bytes: Bytes,
    config_sha256: &str,
    tokenizer_sha256: &str,
    binding: ModelBinding<'_>,
) -> Result<Decoder, Box<dyn Error>> {
    let reader = Reader::from_bytes(bytes.clone())?;
    let metadata = reader.metadata();
    let (role, extra) = binding.metadata();
    if metadata.len() != 3 + usize::from(extra.is_some())
        || metadata.get(PACK_ROLE).map(String::as_str) != Some(role)
        || !reader.scalars().is_empty()
    {
        return Err("burnpack role or metadata does not describe the model export version".into());
    }
    if let Some((key, digest)) = extra
        && metadata.get(key).map(String::as_str) != Some(digest)
    {
        return Err(match binding {
            ModelBinding::Native(_) => {
                "burnpack initialization provenance digest differs from the bundle"
            }
            #[cfg(feature = "key-norm-gate-v1")]
            ModelBinding::KeyNorm(_) => {
                "burnpack key-norm calibration digest differs from the bundle"
            }
            #[cfg(feature = "double-beta-v1")]
            ModelBinding::DoubleBeta => "burnpack double-beta multiplier differs from the bundle",
        }
        .into());
    }
    if metadata.get(PACK_CONFIG).map(String::as_str) != Some(config_sha256)
        || metadata.get(PACK_TOKENIZER).map(String::as_str) != Some(tokenizer_sha256)
    {
        return Err("burnpack configuration or tokenizer digest differs from the bundle".into());
    }

    let mut parameter_ids = HashSet::new();
    for tensor in reader.into_tensors()? {
        if tensor.dtype != DType::F32 {
            return Err(format!(
                "model tensor {:?} must be FP32, got {:?}",
                tensor.name, tensor.dtype
            )
            .into());
        }
        if !tensor.param_id.is_some_and(|id| parameter_ids.insert(id)) {
            return Err(format!(
                "model tensor {:?} has a missing or duplicate parameter ID",
                tensor.name
            )
            .into());
        }
    }
    // Embedding, final norm, vocabulary head, and eight common parameters per block.
    let attention_parameters = match config.attention {
        AttentionConfig::Exact {} => 0,
        AttentionConfig::RacePaperRatio {
            beta: PaperBeta::Learned {},
            ..
        } => 2,
        _ => 1,
    };
    let expected = config
        .model
        .layers
        .checked_mul(8 + attention_parameters)
        .and_then(|count| count.checked_add(3));
    if expected != Some(parameter_ids.len()) {
        return Err(format!(
            "model record tensor count {} differs from the configured count {expected:?}",
            parameter_ids.len()
        )
        .into());
    }

    let record = ModuleRecord::from_bytes(bytes)?;
    let decoder = Decoder::init(
        config,
        &Device::flex(),
        PLACEHOLDER_WEIGHT_SEED,
        PLACEHOLDER_PLANE_SEED,
    )?;
    // The ModuleRecord defaults require every named tensor with its expected shape.
    Ok(decoder.try_load_record(record)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::{
        module::{ModuleMapper, Param},
        tensor::{Shape, Tensor},
    };
    use std::sync::atomic::{AtomicUsize, Ordering};

    const TOKENIZER: &[u8] = include_bytes!("../fixtures/tokenizer.json");
    const ATTENTION: [AttentionConfig; 4] = [
        AttentionConfig::Exact {},
        AttentionConfig::RacePaperRatio {
            semantics_version: 1,
            tables: 2,
            planes_per_table: 2,
            beta: PaperBeta::Fixed {},
        },
        AttentionConfig::RacePaperRatio {
            semantics_version: 1,
            tables: 2,
            planes_per_table: 2,
            beta: PaperBeta::Learned {},
        },
        AttentionConfig::RaceRepoBucketMean {
            semantics_version: 1,
            tables: 2,
            planes_per_table: 2,
        },
    ];

    struct Scratch(PathBuf);

    impl Scratch {
        fn create() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            loop {
                let index = NEXT.fetch_add(1, Ordering::Relaxed);
                let path =
                    std::env::temp_dir().join(format!("race-d01-{}-{index}", std::process::id()));
                match fs::create_dir(&path) {
                    Ok(()) => return Self(path),
                    Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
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

    fn decoder(attention: AttentionConfig) -> Decoder {
        let mut config = RunConfig {
            attention,
            ..RunConfig::default()
        };
        config.model.width = 4;
        config.model.heads = 2;
        config.model.kv_heads = 2;
        config.model.head_dim = 2;
        config.model.rotary_dim = 2;
        config.model.ffn_width = 7;
        config.model.max_positions = 8;
        if matches!(attention, AttentionConfig::Exact {}) {
            config.execution.reference_budget_bytes = None;
        }
        Decoder::init(&config, &Device::flex(), 46, 91).unwrap()
    }

    fn tensors(model: &Decoder) -> Vec<burn_pack::Tensor> {
        Reader::from_bytes(model.clone().into_record().into_bytes().unwrap())
            .unwrap()
            .into_tensors()
            .unwrap()
    }

    fn manifest(directory: &Path) -> ModelManifest {
        serde_json::from_slice(&fs::read(directory.join(MANIFEST_FILE)).unwrap()).unwrap()
    }

    fn write_manifest(directory: &Path, manifest: &ModelManifest) {
        fs::write(
            directory.join(MANIFEST_FILE),
            serde_json::to_vec(manifest).unwrap(),
        )
        .unwrap();
    }

    fn replace_pack(directory: &Path, edit: impl FnOnce(&mut Vec<burn_pack::Tensor>)) {
        let mut manifest = manifest(directory);
        let bytes = fs::read(directory.join(MODEL_FILE)).unwrap();
        let mut tensors = Reader::from_bytes(Bytes::from_bytes_vec(bytes))
            .unwrap()
            .into_tensors()
            .unwrap();
        edit(&mut tensors);
        let pack = pack_model(
            tensors,
            &manifest.config.sha256,
            &manifest.tokenizer.artifact.sha256,
            ModelBinding::Native(None),
        )
        .unwrap();
        manifest.model_record = BundleFile::new(MODEL_FILE, &pack);
        fs::write(directory.join(MODEL_FILE), &*pack).unwrap();
        write_manifest(directory, &manifest);
    }

    fn expect_error(directory: &Path, message: &str) {
        let error = load_model_bundle(directory).unwrap_err().to_string();
        assert!(
            error.contains(message),
            "expected {message:?}, got {error:?}"
        );
    }

    struct SetTheta;

    impl ModuleMapper for SetTheta {
        fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
            if D == 1 && param.lazy_shape().num_elements() == 1 {
                return param.map(|theta| {
                    Tensor::full(theta.shape(), 0.8125, (&theta.device(), DType::F32))
                });
            }
            param
        }
    }

    #[test]
    fn model_bundle_round_trips_all_profiles_and_exact_parameter_bits() {
        let root = Scratch::create();
        let device = Device::flex();
        for (index, attention) in ATTENTION.into_iter().enumerate() {
            let model = decoder(attention).map(&mut SetTheta);
            #[cfg(feature = "autodiff")]
            let model = model.train();
            assert_eq!(model.device().is_autodiff(), cfg!(feature = "autodiff"));
            let directory = root.0.join(index.to_string());
            assert_eq!(
                save_model_bundle(&directory, &model, TOKENIZER).unwrap(),
                directory.join(MANIFEST_FILE)
            );
            let loaded = load_model_bundle(&directory).unwrap();
            assert!(!loaded.decoder.device().is_autodiff());
            assert_eq!(loaded.decoder.run_config(), model.run_config());
            assert_eq!(loaded.manifest.attention, attention);
            assert_eq!(loaded.manifest.model, model.run_config().model);
            assert_eq!(
                loaded.manifest.position_policy,
                PositionPolicy::AbsoluteZeroBased
            );
            assert_eq!(
                loaded.manifest.tokenizer.special_ids,
                SpecialIds {
                    pad: 0,
                    bos: 1,
                    eos: 2
                }
            );
            assert_eq!(loaded.tokenizer_bytes, TOKENIZER);
            assert_eq!(
                loaded.manifest_sha256,
                sha256(&fs::read(directory.join(MANIFEST_FILE)).unwrap())
            );

            let placeholder = Decoder::init(
                model.run_config(),
                &device,
                PLACEHOLDER_WEIGHT_SEED,
                PLACEHOLDER_PLANE_SEED,
            )
            .unwrap();
            let original = tensors(&model);
            let placeholders = tensors(&placeholder);
            let restored = tensors(&loaded.decoder);
            assert_eq!(original.len(), restored.len());
            let mut planes = 0;
            let mut theta = 0;
            for ((before, after), placeholder) in original.iter().zip(&restored).zip(&placeholders)
            {
                assert_eq!(before.name, after.name);
                assert_eq!(before.dtype, after.dtype);
                assert_eq!(before.shape, after.shape);
                assert_eq!(before.param_id, after.param_id);
                assert_eq!(
                    &*before.to_bytes().unwrap(),
                    &*after.to_bytes().unwrap(),
                    "{}",
                    before.name
                );
                if before.name.ends_with(".planes") {
                    planes += 1;
                    assert_eq!(before.shape.as_slice(), [2, 2, 2]);
                    assert_ne!(
                        &*before.to_bytes().unwrap(),
                        &*placeholder.to_bytes().unwrap()
                    );
                }
                if before.name.ends_with(".theta") {
                    theta += 1;
                    assert_eq!(&*before.to_bytes().unwrap(), &0.8125f32.to_le_bytes());
                    assert_ne!(
                        &*before.to_bytes().unwrap(),
                        &*placeholder.to_bytes().unwrap()
                    );
                }
            }
            assert_eq!(planes, if index == 0 { 0 } else { 2 });
            assert_eq!(theta, if index == 2 { 2 } else { 0 });

            let tokens = Tensor::from_data([[1, 5, 4, 0], [1, 6, 0, 0]], &device);
            let valid = Tensor::from_data(
                [[true, true, true, false], [true, true, false, false]],
                &device,
            );
            let original = model
                .valid()
                .forward(tokens.clone(), Some(&valid), 2)
                .unwrap()
                .into_data();
            let restored = loaded
                .decoder
                .forward(tokens, Some(&valid), 2)
                .unwrap()
                .into_data();
            assert_eq!(
                original.as_slice::<f32>().unwrap(),
                restored.as_slice::<f32>().unwrap()
            );
        }
    }

    #[test]
    fn bundle_publication_preserves_existing_output_and_rejects_invalid_source() {
        struct BadEmbedding;
        impl ModuleMapper for BadEmbedding {
            fn map_float<const D: usize>(
                &mut self,
                parameter: Param<Tensor<D>>,
            ) -> Param<Tensor<D>> {
                let mut shape = parameter.lazy_shape().dims::<D>();
                if shape.as_slice() == [64, 4] {
                    shape[0] -= 1;
                    return parameter.map(|weight| Tensor::zeros(shape, &weight.device()));
                }
                parameter
            }
        }

        let root = Scratch::create();
        let directory = root.0.join("valid");
        let model = decoder(ATTENTION[0]);
        save_model_bundle(&directory, &model, TOKENIZER).unwrap();
        let files = [MANIFEST_FILE, CONFIG_FILE, TOKENIZER_FILE, MODEL_FILE];
        let before = files.map(|name| fs::read(directory.join(name)).unwrap());
        assert!(save_model_bundle(&directory, &model, TOKENIZER).is_err());
        assert_eq!(
            files.map(|name| fs::read(directory.join(name)).unwrap()),
            before
        );

        let invalid = root.0.join("invalid");
        assert!(save_model_bundle(&invalid, &model, b"{}").is_err());
        let invalid_model = model.map(&mut BadEmbedding);
        let error = save_model_bundle(&invalid, &invalid_model, TOKENIZER).unwrap_err();
        assert!(error.to_string().contains("shape mismatch"), "{error}");
        assert!(!invalid.exists());

        let incomplete = root.0.join("incomplete");
        fs::create_dir(&incomplete).unwrap();
        fs::write(incomplete.join(MODEL_FILE), b"dangling").unwrap();
        expect_error(&incomplete, MANIFEST_FILE);
    }

    #[test]
    fn bundle_rejects_bad_manifest_and_inconsistent_linked_bytes() {
        let root = Scratch::create();
        let directory = root.0.join("bundle");
        save_model_bundle(&directory, &decoder(ATTENTION[0]), TOKENIZER).unwrap();
        let original = manifest(&directory);
        let config_bytes = fs::read(directory.join(CONFIG_FILE)).unwrap();

        for (field, value, expected) in [
            ("schema_version", serde_json::json!(2), "schema_version"),
            (
                "kind",
                serde_json::json!("training_checkpoint"),
                "unknown variant",
            ),
            (
                "position_policy",
                serde_json::json!("relative"),
                "unknown variant",
            ),
            ("unknown", serde_json::json!(null), "unknown field"),
        ] {
            let mut changed = serde_json::to_value(&original).unwrap();
            changed[field] = value;
            fs::write(
                directory.join(MANIFEST_FILE),
                serde_json::to_vec(&changed).unwrap(),
            )
            .unwrap();
            expect_error(&directory, expected);
        }
        let mut changed = original.clone();
        changed.config.file = "../config.json".into();
        write_manifest(&directory, &changed);
        expect_error(&directory, "canonical filename");

        let mut changed = original.clone();
        changed.tokenizer.special_ids.eos = 17;
        write_manifest(&directory, &changed);
        expect_error(&directory, "tokenizer metadata");

        let mut changed = original.clone();
        changed.attention = ATTENTION[1];
        write_manifest(&directory, &changed);
        expect_error(&directory, "attention differs");

        let mut invalid: RunConfig = serde_json::from_slice(&config_bytes).unwrap();
        invalid.model.width += 1;
        let edited = config_to_json(&invalid);
        fs::write(directory.join(CONFIG_FILE), &edited).unwrap();
        let mut changed = original.clone();
        changed.config = BundleFile::new(CONFIG_FILE, edited.as_bytes());
        changed.model = invalid.model;
        write_manifest(&directory, &changed);
        expect_error(&directory, "must equal heads");

        let mut changed = original.clone();
        let mut config: RunConfig = serde_json::from_slice(&config_bytes).unwrap();
        config.model.rotary_base *= 2.0;
        let edited = config_to_json(&config);
        fs::write(directory.join(CONFIG_FILE), &edited).unwrap();
        changed.config = BundleFile::new(CONFIG_FILE, edited.as_bytes());
        changed.model = config.model;
        write_manifest(&directory, &changed);
        expect_error(&directory, "configuration or tokenizer digest");
        fs::write(directory.join(CONFIG_FILE), &config_bytes).unwrap();

        let mut tokenizer: serde_json::Value = serde_json::from_slice(TOKENIZER).unwrap();
        tokenizer["vocabulary"].as_array_mut().unwrap().swap(3, 4);
        let alternate = serde_json::to_vec(&tokenizer).unwrap();
        fs::write(directory.join(TOKENIZER_FILE), &alternate).unwrap();
        write_manifest(&directory, &original);
        expect_error(&directory, "checksum mismatch");
        let mut changed = original.clone();
        changed.tokenizer.artifact = BundleFile::new(TOKENIZER_FILE, &alternate);
        write_manifest(&directory, &changed);
        expect_error(&directory, "configuration or tokenizer digest");
    }

    #[test]
    fn bundle_rejects_incompatible_native_tensor_tables_with_updated_digests() {
        let root = Scratch::create();
        let model = decoder(ATTENTION[2]);
        type PackEdit = fn(&mut Vec<burn_pack::Tensor>);
        let cases: [(&str, PackEdit, &str); 6] = [
            (
                "dtype",
                |tensors| {
                    let tensor = &mut tensors[0];
                    *tensor = burn_pack::Tensor::new(
                        tensor.name.clone(),
                        DType::F64,
                        tensor.shape.clone(),
                        tensor.param_id,
                        Bytes::from_elems(vec![0f64; tensor.shape.num_elements()]),
                    );
                },
                "must be FP32",
            ),
            (
                "shape",
                |tensors| {
                    let tensor = &mut tensors[0];
                    tensor.shape = Shape::new([tensor.shape.num_elements()]);
                },
                "shape mismatch",
            ),
            (
                "planes",
                |tensors| {
                    tensors.retain(|tensor| !tensor.name.ends_with(".planes"));
                },
                "tensor count",
            ),
            (
                "theta",
                |tensors| {
                    tensors.retain(|tensor| !tensor.name.ends_with(".theta"));
                },
                "tensor count",
            ),
            (
                "path",
                |tensors| tensors[0].name.push_str(".extra"),
                "Missing tensors",
            ),
            (
                "identity",
                |tensors| tensors[1].param_id = tensors[0].param_id,
                "duplicate parameter ID",
            ),
        ];
        for (name, edit, expected) in cases {
            let directory = root.0.join(name);
            save_model_bundle(&directory, &model, TOKENIZER).unwrap();
            replace_pack(&directory, edit);
            expect_error(&directory, expected);
        }

        let directory = root.0.join("corrupt");
        save_model_bundle(&directory, &model, TOKENIZER).unwrap();
        let mut bytes = fs::read(directory.join(MODEL_FILE)).unwrap();
        *bytes.last_mut().unwrap() ^= 1;
        fs::write(directory.join(MODEL_FILE), bytes).unwrap();
        expect_error(&directory, "checksum mismatch");
    }

    #[test]
    fn pack_role_and_configured_tensor_count_are_checked_before_decoder_construction() {
        let model = decoder(ATTENTION[0]);
        let bad_role = Writer::new(tensors(&model))
            .with_metadata(PACK_ROLE, "optimizer")
            .with_metadata(PACK_CONFIG, "config")
            .with_metadata(PACK_TOKENIZER, "tokenizer")
            .into_bytes()
            .unwrap()
            .shared();
        let error = decode_record(
            model.run_config(),
            bad_role,
            "config",
            "tokenizer",
            ModelBinding::Native(None),
        )
        .unwrap_err();
        assert!(error.to_string().contains("burnpack role"));

        let mut config = model.run_config().clone();
        config.model.layers = 1 << 20;
        config.validate().unwrap();
        let tiny_pack = pack_model(
            tensors(&model),
            "config",
            "tokenizer",
            ModelBinding::Native(None),
        )
        .unwrap()
        .shared();
        let error = decode_record(
            &config,
            tiny_pack,
            "config",
            "tokenizer",
            ModelBinding::Native(None),
        )
        .unwrap_err();
        assert!(error.to_string().contains("model record tensor count"));
    }

    #[cfg(feature = "key-norm-gate-v1")]
    #[test]
    fn key_norm_pack_requires_its_own_role_and_exact_calibration_digest() {
        let model = decoder(ATTENTION[2]);
        let root = Scratch::create();
        let directory = root.0.join("model");
        let digest = "a".repeat(64);
        let encoded = encode_key_norm_model(&model, TOKENIZER, &digest).unwrap();
        let mut output = Publication::create(&directory, "key-norm test model").unwrap();
        encoded.write(&mut output, TOKENIZER).unwrap();
        // Deliberately publish only the inner manifest, as if the outer variant were stripped.
        output
            .finish(&serde_json::to_vec(&encoded.manifest).unwrap())
            .unwrap();
        expect_error(&directory, "burnpack role or metadata");
        let (loaded, tokenizer) =
            load_key_norm_members(&directory, &encoded.manifest, &digest).unwrap();
        assert_eq!(loaded.run_config(), model.run_config());
        assert_eq!(tokenizer, TOKENIZER);
        let error =
            load_key_norm_members(&directory, &encoded.manifest, &"b".repeat(64)).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("burnpack key-norm calibration digest")
        );
    }
}
