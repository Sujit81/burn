//! Admission for the frozen reciprocal transfer registration.

use std::{
    collections::HashSet,
    error::Error,
    fs::File,
    io::Read,
    path::{Path, PathBuf},
};

use burn::serde::{Deserialize, Serialize};
use race_language_model::model::quality_probe::TransferSchedule;
use sha2::{Digest, Sha256};

pub(super) const SPEC_FILE_SHA: &str =
    "7d02af3cc876e6bf6912015bf072a94b6b0849b305bfb95e428ae073c4c90935";
pub(super) const ARCHIVE: &str =
    "target/race-quality-experiments/RACEEXP02-paired-baselines-seeds3-1";
pub(super) const SEEDS: [(&str, [u64; 3]); 3] = [
    ("seed-a", [29, 42, 99]),
    ("seed-b", [31, 43, 101]),
    ("seed-c", [37, 47, 103]),
];
const STEPS: [usize; 4] = [0, 100, 256, 1024];
const BANDS: [(usize, usize); 4] = [(96, 127), (128, 255), (256, 511), (512, 1118)];
pub(super) const TARGETS_PER_CELL: usize = 4754;
pub(super) const EXACT_ROUTE: &str = "burn-exact";
pub(super) const PAPER_ROUTE: &str = "experimental-paper-ratio";

#[derive(Debug, Deserialize, Serialize)]
#[serde(crate = "burn::serde", deny_unknown_fields)]
pub(super) struct Spec {
    schema_version: usize,
    experiment_id: String,
    pub run_id: String,
    treatment: String,
    pub budget: Budget,
    pub dataset: Dataset,
    pub pairs: Vec<Pair>,
    pub schedules: [TransferSchedule; 4],
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(crate = "burn::serde", deny_unknown_fields)]
pub(super) struct Budget {
    batch_size: usize,
    pub rayon_workers: usize,
    pub omp_workers: usize,
    pub wall_seconds: u64,
    pub max_rss_bytes: u64,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(crate = "burn::serde", deny_unknown_fields)]
pub(super) struct Dataset {
    pub manifest: PathBuf,
    pub manifest_sha256: String,
    pub validation_shard_sha256: String,
    pub tokenizer_sha256: String,
    pub stories: Vec<Story>,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(crate = "burn::serde", deny_unknown_fields)]
pub(super) struct Story {
    pub document_id: String,
    pub band: usize,
    pub start: usize,
    pub width: usize,
    pub token_ids_sha256: String,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(crate = "burn::serde", deny_unknown_fields)]
pub(super) struct Pair {
    pub seed: String,
    pub step: usize,
    pub exact: Artifact,
    pub paper: Artifact,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(crate = "burn::serde", deny_unknown_fields)]
pub(super) struct Artifact {
    pub model_dir: PathBuf,
    pub manifest_sha256: String,
    pub archive_seal: PathBuf,
    pub archive_seal_sha256: String,
}

pub(super) fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

pub(super) fn is_sha256(text: &str) -> bool {
    text.len() == 64 && text.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

pub(super) fn read_bounded(path: &Path, max: u64) -> Result<Vec<u8>, Box<dyn Error>> {
    let mut bytes = Vec::new();
    File::open(path)?.take(max + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > max {
        return Err(format!("{} exceeds its bounded read limit", path.display()).into());
    }
    Ok(bytes)
}

impl Spec {
    pub(super) fn load(path: &Path) -> Result<Self, Box<dyn Error>> {
        Self::parse(&read_bounded(path, 256 * 1024)?)
    }

    fn parse(bytes: &[u8]) -> Result<Self, Box<dyn Error>> {
        if sha256(bytes) != SPEC_FILE_SHA {
            return Err("frozen transfer spec file SHA-256 differs from registration".into());
        }
        let spec: Self = serde_json::from_slice(bytes)?;
        spec.validate()?;
        Ok(spec)
    }

    pub(super) fn resolved_sha(&self) -> Result<String, Box<dyn Error>> {
        Ok(sha256(&serde_json::to_vec(self)?))
    }

    fn validate(&self) -> Result<(), Box<dyn Error>> {
        if self.schema_version != 1
            || self.experiment_id != "RACEEXP12"
            || self.treatment != "frozen-reciprocal-readout-v1"
            || self.run_id != "RACEEXP12-frozen-reciprocal-seeds3-1"
            || self.schedules != TransferSchedule::ALL
        {
            return Err("frozen transfer requires version one and the registered experiment, treatment and schedule order".into());
        }
        if self.budget.batch_size != 1
            || self.budget.rayon_workers != 3
            || self.budget.omp_workers != 3
            || self.budget.wall_seconds != 600
            || self.budget.max_rss_bytes != 8 * 1024 * 1024 * 1024
        {
            return Err("frozen transfer budget differs from the registered CPU limits".into());
        }
        self.dataset.validate()?;
        if self.pairs.len() != SEEDS.len() * STEPS.len() {
            return Err(
                "frozen transfer requires all twelve registered seed and step pairs".into(),
            );
        }
        let order = SEEDS
            .into_iter()
            .flat_map(|(seed, _)| STEPS.map(|step| (seed, step)));
        let mut manifests = HashSet::new();
        for (pair, (seed, step)) in self.pairs.iter().zip(order) {
            if pair.seed != seed || pair.step != step {
                return Err(
                    "frozen transfer pairs differ from the registered seed and step order".into(),
                );
            }
            for (route, artifact) in [(EXACT_ROUTE, &pair.exact), (PAPER_ROUTE, &pair.paper)] {
                artifact.validate(seed, step, route)?;
                if !manifests.insert(&artifact.manifest_sha256) {
                    return Err(
                        "frozen transfer models must have distinct manifest identities".into(),
                    );
                }
            }
        }
        Ok(())
    }
}

impl Dataset {
    fn validate(&self) -> Result<(), Box<dyn Error>> {
        if self.manifest != Path::new("target/race-performance/tinystories-data/manifest.json")
            || [
                &self.manifest_sha256,
                &self.validation_shard_sha256,
                &self.tokenizer_sha256,
            ]
            .into_iter()
            .any(|sha| !is_sha256(sha))
            || self.stories.len() != 16
        {
            return Err("frozen transfer dataset must name the registered validation manifest and sixteen stories".into());
        }
        let mut unique = HashSet::new();
        for (index, story) in self.stories.iter().enumerate() {
            let band = index / 4;
            let (low, high) = BANDS[band];
            if story.band != band
                || story.start != 0
                || !(low..=high).contains(&story.width)
                || !story.document_id.starts_with("1-validation-")
                || !is_sha256(&story.token_ids_sha256)
                || !unique.insert(&story.document_id)
            {
                return Err(
                    "frozen transfer story violates the registered validation span or band order"
                        .into(),
                );
            }
        }
        if self.stories.iter().map(|story| story.width).sum::<usize>() != TARGETS_PER_CELL {
            return Err(
                "frozen transfer stories require exactly 4754 paired targets per cell".into(),
            );
        }
        Ok(())
    }
}

impl Artifact {
    fn validate(&self, seed: &str, step: usize, route: &str) -> Result<(), Box<dyn Error>> {
        let route_dir = Path::new(ARCHIVE).join(seed).join(route);
        let (model, seal) = if step == 0 {
            (
                route_dir.join("initial-model"),
                route_dir.join("result.json"),
            )
        } else {
            let checkpoint = route_dir.join(format!("snapshots/step-{step:010}"));
            (checkpoint.join("model"), checkpoint.join("boundary.json"))
        };
        if self.model_dir != model
            || self.archive_seal != seal
            || !is_sha256(&self.manifest_sha256)
            || !is_sha256(&self.archive_seal_sha256)
        {
            return Err("frozen transfer model or archive seal does not belong to its paired seed, step and route".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const REGISTERED: &[u8] = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../docs/race/experiments/RACEEXP12-transfer-distillation/frozen-transfer-spec.json"
    ));

    #[test]
    fn admission_seals_the_file_and_rejects_pair_order_and_model_role_tampering() {
        let mut spec = Spec::parse(REGISTERED).unwrap();
        let digest = spec.resolved_sha().unwrap();
        assert_ne!(digest, SPEC_FILE_SHA);
        assert_eq!(spec.pairs.len(), 12);
        let mut altered = REGISTERED.to_vec();
        altered.push(b' ');
        assert!(
            Spec::parse(&altered)
                .unwrap_err()
                .to_string()
                .contains("SHA-256")
        );
        spec.pairs.swap(1, 2);
        assert!(spec.validate().unwrap_err().to_string().contains("order"));
        spec.pairs.swap(1, 2);
        spec.pairs[1].paper.model_dir = spec.pairs[1].exact.model_dir.clone();
        assert!(
            spec.validate()
                .unwrap_err()
                .to_string()
                .contains("paired seed, step and route")
        );
    }
}
