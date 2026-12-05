//! Bind frozen recipients, their original trial receipts, and official validation spans.

use std::error::Error;

use burn::serde::{Deserialize, Serialize};
use race_language_model::{
    artifact::{LoadedModel, load_model_bundle},
    config::RunConfig,
    data::{DatasetSplit, load_prepared_split},
    model::quality_probe::FrozenTransfer,
};
use serde_json::Value;

use super::spec::*;

#[derive(Deserialize)]
#[serde(crate = "burn::serde")]
struct TrialReceipt {
    schema_version: u32,
    route: String,
    config: RunConfig,
    options: TrainingOptions,
    optimizer: String,
    initial_step: usize,
    initial_shared_weights_sha256: String,
    manifest_sha256: String,
    tokenizer_sha256: String,
    initial_export: InitialExport,
    progress: Progress,
}

#[derive(Deserialize)]
#[serde(crate = "burn::serde")]
struct TrainingOptions {
    step: TrainingStep,
    accumulation_steps: usize,
    warmup_updates: usize,
}

#[derive(Deserialize)]
#[serde(crate = "burn::serde")]
struct TrainingStep {
    batch_size: usize,
    learning_rate: f64,
    data_seed: u64,
    weight_seed: u64,
    plane_seed: u64,
}

#[derive(Deserialize)]
#[serde(crate = "burn::serde")]
struct InitialExport {
    step: usize,
    model_directory: String,
    model_manifest_sha256: String,
}

#[derive(Deserialize)]
#[serde(crate = "burn::serde")]
struct Progress {
    optimizer_steps: usize,
}

#[derive(Deserialize)]
#[serde(crate = "burn::serde")]
struct Boundary {
    schema_version: u32,
    route: String,
    initial_step: usize,
    step: usize,
    model_manifest_sha256: String,
}

pub(super) struct TrialPair {
    exact: TrialReceipt,
    paper: TrialReceipt,
}

impl TrialReceipt {
    fn load(
        artifact: &Artifact,
        route: &str,
        seeds: [u64; 3],
        data: &Dataset,
    ) -> Result<Self, Box<dyn Error>> {
        let bytes = verified_seal(artifact)?;
        let trial: Self = serde_json::from_slice(&bytes)?;
        let step = &trial.options.step;
        if trial.schema_version != 1
            || trial.route != route
            || trial.initial_step != 0
            || trial.optimizer != "adamw"
            || trial.progress.optimizer_steps != 1024
            || trial.manifest_sha256 != data.manifest_sha256
            || trial.tokenizer_sha256 != data.tokenizer_sha256
            || trial.initial_export.step != 0
            || trial.initial_export.model_directory != "initial-model"
            || trial.initial_export.model_manifest_sha256 != artifact.manifest_sha256
            || !is_sha256(&trial.initial_shared_weights_sha256)
            || [step.data_seed, step.weight_seed, step.plane_seed] != seeds
            || step.batch_size != 8
            || step.learning_rate != 0.003
            || trial.options.accumulation_steps != 1
            || trial.options.warmup_updates != 100
        {
            return Err(format!(
                "{route} archive seal has the wrong seed, initial model, trial schedule or dataset"
            )
            .into());
        }
        Ok(trial)
    }
}

pub(super) fn verify_trials(spec: &Spec) -> Result<Vec<TrialPair>, Box<dyn Error>> {
    spec.pairs
        .iter()
        .filter(|pair| pair.step == 0)
        .zip(SEEDS)
        .map(|(pair, (_, seeds))| {
            let exact = TrialReceipt::load(&pair.exact, EXACT_ROUTE, seeds, &spec.dataset)?;
            let paper = TrialReceipt::load(&pair.paper, PAPER_ROUTE, seeds, &spec.dataset)?;
            if exact.initial_shared_weights_sha256 != paper.initial_shared_weights_sha256 {
                return Err(
                    "initial recipient archive seals disagree on shared initial weights".into(),
                );
            }
            Ok(TrialPair { exact, paper })
        })
        .collect()
}

fn verified_seal(artifact: &Artifact) -> Result<Vec<u8>, Box<dyn Error>> {
    let bytes = read_bounded(&artifact.archive_seal, 1024 * 1024)?;
    if sha256(&bytes) != artifact.archive_seal_sha256 {
        return Err(format!(
            "frozen transfer archive seal digest mismatch: {}",
            artifact.archive_seal.display()
        )
        .into());
    }
    Ok(bytes)
}

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
struct ModelReceipt<'a> {
    manifest_sha256: &'a str,
    archive_seal_sha256: &'a str,
    model_record_sha256: &'a str,
}

pub(super) struct Models {
    pub exact: LoadedModel,
    pub paper: LoadedModel,
}

impl Models {
    pub(super) fn load(
        pair: &Pair,
        trial: &TrialPair,
        dataset: &Dataset,
    ) -> Result<Self, Box<dyn Error>> {
        let exact = load_model(&pair.exact, &trial.exact, pair.step)?;
        let paper = load_model(&pair.paper, &trial.paper, pair.step)?;
        if exact.tokenizer_bytes != paper.tokenizer_bytes
            || exact.manifest.tokenizer.artifact.sha256 != dataset.tokenizer_sha256
            || exact.manifest.position_policy != paper.manifest.position_policy
            || exact.manifest.initialization.is_some()
            || paper.manifest.initialization.is_some()
        {
            return Err("frozen transfer requires identical verified tokenizers and ordinary archive models".into());
        }
        FrozenTransfer::new(&exact.decoder, &paper.decoder)?;
        let geometry = &exact.manifest.model;
        if geometry.vocab_size != 4096 || geometry.max_positions != 4096 {
            return Err(
                "frozen transfer archive vocabulary or context limit differs from registration"
                    .into(),
            );
        }
        Ok(Self { exact, paper })
    }

    pub(super) fn receipt(&self, pair: &Pair) -> Value {
        let receipt = |model: &LoadedModel, artifact: &Artifact| {
            serde_json::to_value(ModelReceipt {
                manifest_sha256: &model.manifest_sha256,
                archive_seal_sha256: &artifact.archive_seal_sha256,
                model_record_sha256: &model.manifest.model_record.sha256,
            })
            .expect("model receipt is serializable")
        };
        serde_json::json!({
            "seed": pair.seed,
            "step": pair.step,
            "exact": receipt(&self.exact, &pair.exact),
            "paper": receipt(&self.paper, &pair.paper),
        })
    }
}

fn load_model(
    artifact: &Artifact,
    trial: &TrialReceipt,
    step: usize,
) -> Result<LoadedModel, Box<dyn Error>> {
    if step > 0 {
        let seal: Boundary = serde_json::from_slice(&verified_seal(artifact)?)?;
        if seal.schema_version != 1
            || seal.initial_step != 0
            || seal.step != step
            || seal.route != trial.route
            || seal.model_manifest_sha256 != artifact.manifest_sha256
        {
            return Err(
                "frozen transfer boundary belongs to a different update, model or route".into(),
            );
        }
    }
    let model = load_model_bundle(&artifact.model_dir)?;
    if model.manifest_sha256 != artifact.manifest_sha256
        || model.decoder.run_config() != &trial.config
    {
        return Err(
            "frozen transfer model manifest digest or configuration differs from its archive"
                .into(),
        );
    }
    Ok(model)
}

fn verify_validation_binding(manifest: &Value, registered_sha: &str) -> Result<(), Box<dyn Error>> {
    let shards = manifest["splits"]
        .as_array()
        .ok_or("missing registered dataset split list")?;
    let mut validation = shards.iter().filter(|entry| entry["name"] == "validation");
    let shard = validation
        .next()
        .ok_or("missing registered validation split")?;
    if validation.next().is_some()
        || shard["artifact"]["file"] != "validation.jsonl"
        || shard["artifact"]["sha256"] != registered_sha
    {
        return Err("validation shard file or SHA-256 differs from the frozen registration".into());
    }
    Ok(())
}

pub(super) fn verify_stories(dataset: &Dataset) -> Result<Vec<Vec<u32>>, Box<dyn Error>> {
    let bytes = read_bounded(&dataset.manifest, 64 * 1024 * 1024)?;
    if sha256(&bytes) != dataset.manifest_sha256 {
        return Err("frozen transfer dataset manifest SHA-256 differs from registration".into());
    }
    verify_validation_binding(
        &serde_json::from_slice(&bytes)?,
        &dataset.validation_shard_sha256,
    )?;
    drop(bytes);
    let loaded = load_prepared_split(&dataset.manifest, DatasetSplit::Validation)?;
    if loaded.manifest_sha256 != dataset.manifest_sha256
        || loaded.tokenizer_sha256 != dataset.tokenizer_sha256
        || loaded.vocab_size != 4096
        || loaded.max_targets != 4096
    {
        return Err(
            "loaded validation corpus, tokenizer or dimensions differ from the frozen registration"
                .into(),
        );
    }
    dataset
        .stories
        .iter()
        .map(|story| {
            let mut candidates = loaded
                .windows
                .iter()
                .filter(|window| window.document_id == story.document_id);
            let window = candidates
                .next()
                .ok_or_else(|| format!("missing frozen validation story {}", story.document_id))?;
            let tokens = &window.tokens;
            let token_bytes: Vec<_> = tokens.iter().flat_map(|id| id.to_le_bytes()).collect();
            if candidates.next().is_some()
                || window.start != story.start
                || tokens.len() != story.width + 1
                || tokens.first() != Some(&loaded.special_ids.bos)
                || tokens.last() != Some(&loaded.special_ids.eos)
                || tokens.contains(&loaded.special_ids.pad)
                || sha256(&token_bytes) != story.token_ids_sha256
            {
                return Err(format!(
                    "validation story {} differs from the registered complete token span",
                    story.document_id
                )
                .into());
            }
            Ok(tokens.clone())
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn validation_requires_the_pinned_validation_shard_not_an_adjacent_split() {
        let hash = "b".repeat(64);
        let mut manifest = json!({"splits": [
            {"name": "train", "artifact": {"file": "train.jsonl", "sha256": "a".repeat(64)}},
            {"name": "validation", "artifact": {"file": "validation.jsonl", "sha256": hash}},
        ]});
        verify_validation_binding(&manifest, &hash).unwrap();
        assert!(verify_validation_binding(&manifest, &"a".repeat(64)).is_err());
        manifest["splits"][1]["artifact"]["file"] = "train.jsonl".into();
        assert!(verify_validation_binding(&manifest, &hash).is_err());
    }
}
