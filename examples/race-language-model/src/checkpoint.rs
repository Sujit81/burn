//! Completed-epoch checkpoints and update restart bundles for the Flex decoder.

use burn::{
    module::{Module, ModuleVisitor, Param},
    optim::{AdamWConfig, ModuleOptimizer, OptimizerRecord},
    serde::{Deserialize, Serialize},
    tensor::{Bytes, DType, Shape, Tensor},
};
use burn_pack::{Reader, Scalar, Writer};
use std::{
    collections::HashMap,
    error::Error,
    num::NonZeroUsize,
    path::{Path, PathBuf},
};

use crate::{
    artifact::{
        BundleFile, MANIFEST_FILE, ModelManifest, encode_model, load_model_members, read_member,
    },
    data::Publication,
    model::Decoder,
    training::PreparedStepOptions,
};

pub(crate) const VERSION: u32 = 1;
const PROGRESS: &str = "progress.json";
const OPTIMIZER: &str = "optim.bpk";
const PARAM_ROLE: &str = "race.role";
const PARAM_MODEL: &str = "race.model_sha256";
const PARAM_PROGRESS: &str = "race.progress_sha256";
const ADAMW_ROLE: &str = "adamw_epoch_checkpoint_v1";
const RESTART_ADAMW_ROLE: &str = "adamw_update_restart_v1";

/// Epoch training settings preserved across resume.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(crate = "burn::serde", deny_unknown_fields)]
pub struct EpochOptions {
    pub step: PreparedStepOptions,
    pub accumulation_steps: usize,
    pub warmup_updates: usize,
}

/// Committed training counters and the full restart policy.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(crate = "burn::serde", deny_unknown_fields)]
pub struct EpochProgress {
    pub schema_version: u32,
    pub manifest_sha256: String,
    pub tokenizer_sha256: String,
    pub window_width: usize,
    pub completed_epochs: usize,
    pub optimizer_steps: usize,
    pub trained_windows: usize,
    pub trained_input_count: usize,
    pub trained_supervised_count: usize,
    pub trained_microbatches: usize,
    pub schedule_step: usize,
    pub optimizer_config: serde_json::Value,
    pub options: EpochOptions,
}

impl EpochProgress {
    pub(crate) fn verify_boundary(&self) -> Result<(), Box<dyn Error>> {
        if self.completed_epochs == 0 {
            return Err("invalid completed epoch or AdamW schedule index".into());
        }
        self.verify_optimizer()
    }

    fn verify_optimizer(&self) -> Result<(), Box<dyn Error>> {
        if self.schema_version != VERSION {
            return Err("unsupported checkpoint progress schema version".into());
        }
        if self.optimizer_steps == 0
            || self.schedule_step != self.optimizer_steps
            || self.optimizer_steps > i32::MAX as usize
        {
            return Err("invalid completed epoch or AdamW schedule index".into());
        }
        if self.optimizer_config != default_optimizer_config()? {
            return Err("checkpoint requires the version-one default AdamW settings".into());
        }
        Ok(())
    }
}

pub(crate) fn default_optimizer_config() -> Result<serde_json::Value, serde_json::Error> {
    // Round-trip through JSON so f32 fields use the same representation as the disk record.
    serde_json::from_slice(&serde_json::to_vec(&AdamWConfig::new())?)
}

#[derive(Clone, Copy, Deserialize, PartialEq, Serialize)]
#[serde(crate = "burn::serde", rename_all = "snake_case")]
enum CheckpointKind {
    EpochCheckpoint,
    UpdateRestart,
}

impl CheckpointKind {
    fn optimizer_role(self) -> &'static str {
        match self {
            Self::EpochCheckpoint => ADAMW_ROLE,
            Self::UpdateRestart => RESTART_ADAMW_ROLE,
        }
    }
}

/// Consumed window count in the active epoch and the order of the last committed group.
#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(crate = "burn::serde", deny_unknown_fields)]
pub(crate) struct RestartCursor {
    pub windows_in_epoch: usize,
    pub epoch_order_sha256: [u8; 32],
    pub length_aware: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub length_bucket_size: Option<NonZeroUsize>,
}

#[derive(Deserialize, Serialize)]
#[serde(crate = "burn::serde", deny_unknown_fields)]
struct RestartProgress<P> {
    progress: P,
    cursor: RestartCursor,
}

#[derive(Deserialize, Serialize)]
#[serde(crate = "burn::serde", deny_unknown_fields)]
struct CheckpointManifest {
    schema_version: u32,
    kind: CheckpointKind,
    model: ModelManifest,
    optimizer: BundleFile,
    progress: BundleFile,
}

pub(crate) struct RestoredCheckpoint {
    pub model: Decoder,
    pub optimizer: ModuleOptimizer,
    pub tokenizer_bytes: Vec<u8>,
    pub progress: EpochProgress,
}

// Save is crate-private because the verified epoch runner supplies the completed boundary.
pub(crate) fn save_checkpoint(
    directory: &Path,
    model: &Decoder,
    optimizer: &ModuleOptimizer,
    tokenizer: &[u8],
    state: &EpochProgress,
) -> Result<PathBuf, Box<dyn Error>> {
    state.verify_boundary()?;
    save_bundle(
        directory,
        model,
        optimizer,
        tokenizer,
        state,
        (
            CheckpointKind::EpochCheckpoint,
            serde_json::to_vec_pretty(state)?,
        ),
    )
}

pub(crate) fn save_restart(
    directory: &Path,
    model: &Decoder,
    optimizer: &ModuleOptimizer,
    tokenizer: &[u8],
    state: &EpochProgress,
    cursor: RestartCursor,
) -> Result<PathBuf, Box<dyn Error>> {
    state.verify_optimizer()?;
    let progress = serde_json::to_vec_pretty(&RestartProgress {
        progress: state,
        cursor,
    })?;
    let manifest = save_bundle(
        directory,
        model,
        optimizer,
        tokenizer,
        state,
        (CheckpointKind::UpdateRestart, progress),
    )?;
    if let Some(parent) = directory.parent() {
        sync_directory(parent)?;
    }
    Ok(manifest)
}

pub(crate) fn prepare_restart_directory(directory: &Path) -> Result<(), Box<dyn Error>> {
    let missing: Vec<_> = directory
        .ancestors()
        .take_while(|path| !path.as_os_str().is_empty() && !path.is_dir())
        .collect();
    std::fs::create_dir_all(directory)?;
    for directory in missing {
        if let Some(parent) = directory.parent() {
            sync_directory(parent)?;
        }
    }
    Ok(())
}

fn sync_directory(directory: &Path) -> Result<(), Box<dyn Error>> {
    #[cfg(unix)]
    {
        let directory = if directory.as_os_str().is_empty() {
            Path::new(".")
        } else {
            directory
        };
        std::fs::File::open(directory)
            .and_then(|file| file.sync_all())
            .map_err(|error| {
                format!(
                    "cannot sync restart directory '{}': {error}",
                    directory.display()
                )
            })?;
    }
    #[cfg(not(unix))]
    let _ = directory;
    Ok(())
}

fn save_bundle(
    directory: &Path,
    model: &Decoder,
    optimizer: &ModuleOptimizer,
    tokenizer: &[u8],
    state: &EpochProgress,
    (kind, progress): (CheckpointKind, Vec<u8>),
) -> Result<PathBuf, Box<dyn Error>> {
    let encoded = encode_model(model, tokenizer)?;
    if encoded.manifest.tokenizer.artifact.sha256 != state.tokenizer_sha256 {
        return Err("checkpoint progress tokenizer differs from the stored tokenizer".into());
    }
    let progress_file = BundleFile::new(PROGRESS, &progress);
    let role = OptimizerBinding {
        role: kind.optimizer_role(),
        model_sha256: &encoded.manifest.model_record.sha256,
        progress_sha256: &progress_file.sha256,
    };
    let native = Reader::from_bytes(optimizer.into_bytes()?)?;
    let scalars = native.scalars().clone();
    let metadata = native.metadata().clone();
    let mut writer = Writer::new(native.into_tensors()?);
    for (key, scalar) in scalars {
        writer = writer.with_scalar(&key, scalar);
    }
    for (key, value) in metadata {
        writer = writer.with_metadata(&key, &value);
    }
    // Build from the native tensor views while retaining all native scalar and path metadata.
    let optimizer = role.annotate(writer).into_bytes()?.shared();
    role.verify(
        Reader::from_bytes(optimizer.clone())?,
        model,
        state.optimizer_steps,
    )?;
    let manifest = CheckpointManifest {
        schema_version: VERSION,
        kind,
        model: encoded.manifest.clone(),
        optimizer: BundleFile::new(OPTIMIZER, &optimizer),
        progress: progress_file,
    };
    let mut manifest_bytes = serde_json::to_vec_pretty(&manifest)?;
    manifest_bytes.push(b'\n');

    let name = match kind {
        CheckpointKind::EpochCheckpoint => "epoch checkpoint",
        CheckpointKind::UpdateRestart => "update restart",
    };
    let mut publication = Publication::create(directory, name)?;
    encoded.write(&mut publication, tokenizer)?;
    publication.write(PROGRESS, &progress)?;
    publication.write(OPTIMIZER, &optimizer)?;
    publication.finish(&manifest_bytes)
}

pub(crate) fn load_checkpoint(directory: &Path) -> Result<RestoredCheckpoint, Box<dyn Error>> {
    let (state, _) = load_training_checkpoint(directory, false)?;
    Ok(state)
}

pub(crate) fn load_training_checkpoint(
    directory: &Path,
    allow_restart: bool,
) -> Result<(RestoredCheckpoint, Option<RestartCursor>), Box<dyn Error>> {
    let manifest: CheckpointManifest =
        serde_json::from_slice(&read_member(directory, MANIFEST_FILE)?)?;
    if manifest.schema_version != VERSION {
        return Err("unsupported epoch checkpoint manifest schema version".into());
    }
    let bytes = manifest.progress.read(directory, PROGRESS)?;
    let (progress, cursor) = match manifest.kind {
        CheckpointKind::EpochCheckpoint => {
            let progress: EpochProgress = serde_json::from_slice(&bytes)?;
            progress.verify_boundary()?;
            (progress, None)
        }
        CheckpointKind::UpdateRestart if allow_restart => {
            let restart: RestartProgress<EpochProgress> = serde_json::from_slice(&bytes)?;
            restart.progress.verify_optimizer()?;
            (restart.progress, Some(restart.cursor))
        }
        CheckpointKind::UpdateRestart => {
            return Err("an update restart is not a completed-epoch checkpoint".into());
        }
    };
    let (model, tokenizer_bytes) = load_model_members(directory, &manifest.model)?;
    if manifest.model.tokenizer.artifact.sha256 != progress.tokenizer_sha256 {
        return Err("checkpoint progress tokenizer differs from the stored tokenizer".into());
    }
    let optimizer_device = model.device();
    let model = model.train();
    let bytes = Bytes::from_bytes_vec(manifest.optimizer.read(directory, OPTIMIZER)?).shared();
    let role = OptimizerBinding {
        role: manifest.kind.optimizer_role(),
        model_sha256: &manifest.model.model_record.sha256,
        progress_sha256: &manifest.progress.sha256,
    };
    let moment_count = role.verify(
        Reader::from_bytes(bytes.clone())?,
        &model,
        progress.optimizer_steps,
    )?;
    let record = OptimizerRecord::from_bytes(bytes)?;
    let optimizer = AdamWConfig::new()
        .init()
        .load_record_on_device(record, &optimizer_device);
    if optimizer.to_record().len() != moment_count {
        return Err("native AdamW load omitted validated optimizer state".into());
    }
    let state = RestoredCheckpoint {
        model,
        optimizer,
        tokenizer_bytes,
        progress,
    };
    Ok((state, cursor))
}

struct OptimizerBinding<'a> {
    role: &'static str,
    model_sha256: &'a str,
    progress_sha256: &'a str,
}

impl OptimizerBinding<'_> {
    fn annotate(&self, writer: Writer) -> Writer {
        writer
            .with_metadata(PARAM_ROLE, self.role)
            .with_metadata(PARAM_MODEL, self.model_sha256)
            .with_metadata(PARAM_PROGRESS, self.progress_sha256)
    }

    fn verify(
        &self,
        reader: Reader,
        model: &Decoder,
        updates: usize,
    ) -> Result<usize, Box<dyn Error>> {
        let metadata = reader.metadata();
        if metadata.get(PARAM_ROLE).map(String::as_str) != Some(self.role)
            || metadata.get(PARAM_MODEL).map(String::as_str) != Some(self.model_sha256)
            || metadata.get(PARAM_PROGRESS).map(String::as_str) != Some(self.progress_sha256)
        {
            return Err("AdamW pack role, model digest or progress digest mismatch".into());
        }

        let mut expected = OptimizedParameters::default();
        model.visit(&mut expected);
        if expected.parameters.is_empty() {
            return Err("epoch checkpoint has no trainable parameters".into());
        }
        let count = expected.parameters.len();
        let moment_count = count
            .checked_mul(2)
            .ok_or("optimizer tensor count overflow")?;
        if metadata.len().checked_sub(3) != Some(count) || reader.scalars().len() != moment_count {
            return Err("incomplete or foreign AdamW metadata".into());
        }
        for (id, (path, shape)) in &expected.parameters {
            let rank = reader.scalars().get(&format!("{id}.__rank"));
            let time = reader.scalars().get(&format!("{id}.momentum.time"));
            if metadata.get(&id.to_string()) != Some(path)
                || rank != Some(&Scalar::from(shape.num_dims()))
                || time != Some(&Scalar::from(updates))
            {
                return Err(format!("AdamW rank, time or parameter path mismatch for {id}").into());
            }
        }

        let tensors = reader.into_tensors()?;
        if tensors.len() != moment_count {
            return Err("incomplete or foreign AdamW moments".into());
        }
        for tensor in tensors {
            let id = tensor.param_id.ok_or("AdamW moment missing parameter ID")?;
            let Some((_, expected_shape)) = expected.parameters.get(&id) else {
                return Err(format!("AdamW moment refers to foreign parameter {id}").into());
            };
            let prefix = format!("{id}.momentum.");
            let second = match tensor.name.strip_prefix(&prefix) {
                Some("moment_1") => false,
                Some("moment_2") => true,
                _ => return Err(format!("unexpected AdamW moment name {}", tensor.name).into()),
            };
            if tensor.dtype != DType::F32 || &tensor.shape != expected_shape {
                return Err(
                    format!("AdamW moment {} has incorrect dtype or shape", tensor.name).into(),
                );
            }
            let data = tensor.to_bytes()?;
            if data.as_chunks::<4>().0.iter().any(|bytes| {
                let value = f32::from_le_bytes(*bytes);
                !value.is_finite() || (second && value < 0.0)
            }) {
                return Err(format!("AdamW moment {} has invalid values", tensor.name).into());
            }
        }
        Ok(moment_count)
    }
}

#[derive(Default)]
struct OptimizedParameters {
    path: Vec<String>,
    parameters: HashMap<u64, (String, Shape)>,
}

impl ModuleVisitor for OptimizedParameters {
    fn enter_module(&mut self, name: &str, _container: &str) {
        self.path.push(name.to_owned());
    }

    fn exit_module(&mut self, _name: &str, _container: &str) {
        self.path.pop();
    }

    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        if param.is_require_grad() {
            self.parameters
                .insert(param.id.val(), (self.path.join("."), param.lazy_shape()));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        batch::{InputMode, TokenBatcher},
        config::RunConfig,
        training::train_step,
    };
    use burn::tensor::Device;

    #[test]
    fn optimizer_preflight_rejects_incomplete_foreign_and_incoherent_state() {
        let device = Device::flex().autodiff();
        let mut model = Decoder::init(&RunConfig::default(), &device, 42, 99).unwrap();
        let mut optimizer = AdamWConfig::new().init();
        let batch = TokenBatcher {
            width: 4,
            vocab_size: 64,
            pad_id: 0,
            input_mode: InputMode::Paired,
        }
        .collate(&[[1, 4, 5, 2]], &device)
        .unwrap();
        train_step(&mut model, &mut optimizer, &batch, 0.001).unwrap();

        let bytes = optimizer.into_bytes().unwrap().shared();
        let role = OptimizerBinding {
            role: ADAMW_ROLE,
            model_sha256: "model",
            progress_sha256: "progress",
        };
        for (case, expected) in [
            ("role", Some("role, model digest or progress digest")),
            ("time", Some("rank, time or parameter path")),
            ("path", Some("rank, time or parameter path")),
            ("missing", Some("incomplete or foreign AdamW moments")),
            ("id", Some("missing parameter ID")),
            ("rank", Some("incorrect dtype or shape")),
            ("negative", Some("invalid values")),
            ("ok", None),
        ] {
            let native = Reader::from_bytes(bytes.clone()).unwrap();
            let mut scalars = native.scalars().clone();
            let mut paths = native.metadata().clone();
            let mut tensors = native.into_tensors().unwrap();
            match case {
                "time" => {
                    let (_, time) = scalars
                        .iter_mut()
                        .find(|(key, _)| key.ends_with(".momentum.time"))
                        .unwrap();
                    *time = Scalar::from(3usize);
                }
                "path" => {
                    *paths.values_mut().next().unwrap() = "foreign.path".into();
                }
                "missing" => {
                    tensors.pop();
                }
                "id" => tensors[0].param_id = None,
                "rank" => {
                    let tensor = tensors
                        .iter_mut()
                        .find(|tensor| tensor.shape.num_dims() > 1)
                        .unwrap();
                    tensor.shape = Shape::new([tensor.shape.num_elements()]);
                }
                "negative" => {
                    let second = tensors
                        .iter_mut()
                        .find(|tensor| tensor.name.ends_with(".moment_2"))
                        .unwrap();
                    *second = burn_pack::Tensor::new(
                        second.name.clone(),
                        second.dtype,
                        second.shape.clone(),
                        second.param_id,
                        Bytes::from_elems(vec![-1f32; second.shape.num_elements()]),
                    );
                }
                _ => {}
            }
            let mut pack = Writer::new(tensors);
            for (key, value) in scalars {
                pack = pack.with_scalar(&key, value);
            }
            for (key, path) in paths {
                pack = pack.with_metadata(&key, &path);
            }
            pack = role.annotate(pack);
            if case == "role" {
                pack = pack.with_metadata(PARAM_ROLE, "model_export");
            }
            let result = role.verify(
                Reader::from_bytes(pack.into_bytes().unwrap()).unwrap(),
                &model,
                1,
            );
            if let Some(expected) = expected {
                let error = result.unwrap_err().to_string();
                assert!(error.contains(expected), "{case}: {error}");
            } else {
                assert_eq!(result.unwrap(), optimizer.to_record().len());
            }
        }
    }
}
