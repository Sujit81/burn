//! Version-one admission for RACEEXP01 frozen inputs. Execution is a later stage.

use std::{
    collections::{HashMap, HashSet},
    error::Error,
    fs::File,
    io::Read,
    path::{Path, PathBuf},
};

use burn::serde::{Deserialize, Serialize};
use race_language_model::{
    artifact::{LoadedModel, ModelManifest, load_model_bundle},
    config::{AttentionConfig, ModelConfig, PaperBeta},
};
use sha2::{Digest, Sha256};

pub(super) mod probe;

const MAX_JSON_BYTES: u64 = 256 * 1024;
const MAX_CAPTURES: usize = 12;
const MAX_ROWS: usize = 32;
const MAX_WIDTH: usize = 8096;
const MAX_DRAW_TABLES: usize = 12;
const MAX_DRAWS: usize = 8;
const MAX_WALL_SECONDS: u64 = 600;
const MAX_RSS_BYTES: u64 = 8 * 1024 * 1024 * 1024;
const REGISTERED_CAPTURE_SHA256: &str =
    "45af5616faa56723d14881f9d87bc267ad01256ad8605559dfd1416716d53c39";
const QUERY_NORM_CAPTURE_SHA256: &str =
    "ca3c04e46b211c7ba1d5a433becd84f52ac5c333a0a08730b219a2e8bc75d03f";
const NESTED_L6_CAPTURE_SHA256: &str =
    "2314bd095d191203096be4672321402f7d3e02ce95f8a664279ff133a68c5668";
const NESTED_L6_DRAW_SHA256: &str =
    "849566110a20e746ddd98c239b7b2efb137afed9746c3830dab3edcc72ab6ca5";
const HELD_OUT_CAPTURE_SHA256: &str =
    "d85d4210ab5c2d3c880f2b3d9fc403038bd67fc563cc725eeae8e7f239a62c85";
const TABLE_PHASE_CAPTURE_SHA256: &str =
    "9855b3980ce795bad87b95e6f90ef5474fbcf18c8cff8d23a41e6344b6034aa2";
const POSITIVE_F48_DRAW_SHA256: &str =
    "1e826aca6d0fd17b2d1221eb02f4296c30f6717c3ef2d8434ec66766adb8b6f6";
const ROPE_PRIMARY_SHIFT: usize = 1024;
const ROPE_AUXILIARY_SHIFT: usize = 256;

#[derive(Debug, Serialize, Deserialize)]
#[serde(crate = "burn::serde", deny_unknown_fields)]
pub(super) struct ProbeSpec {
    schema_version: u32,
    experiment_id: ExperimentId,
    stage: Stage,
    run_id: String,
    attention: AttentionSelection,
    recipe: Recipe,
    seed_tuple: SeedTuple,
    budget: Budget,
    captures: Vec<Capture>,
    arms: Vec<Arm>,
    plane_draws: Vec<PlaneDraw>,
    #[serde(default, skip_serializing_if = "Treatment::is_off")]
    treatment: Treatment,
    #[serde(
        default,
        deserialize_with = "feature_draws",
        skip_serializing_if = "Option::is_none"
    )]
    feature_draws: Option<Vec<FeatureDraw>>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(crate = "burn::serde")]
enum ExperimentId {
    #[serde(rename = "RACEEXP01")]
    FrozenOperators,
    #[serde(rename = "RACEEXP03")]
    SketchCapacity,
    #[serde(rename = "RACEEXP04")]
    Temperature,
    #[serde(rename = "RACEEXP05")]
    NormInformation,
    #[serde(rename = "RACEEXP06")]
    PlaneGeometry,
    #[serde(rename = "RACEEXP10")]
    Recency,
    #[serde(rename = "RACEEXP11")]
    SoftmaxFeatures,
}

impl ExperimentId {
    fn name(&self) -> &'static str {
        match self {
            Self::FrozenOperators => "RACEEXP01",
            Self::SketchCapacity => "RACEEXP03",
            Self::Temperature => "RACEEXP04",
            Self::NormInformation => "RACEEXP05",
            Self::PlaneGeometry => "RACEEXP06",
            Self::Recency => "RACEEXP10",
            Self::SoftmaxFeatures => "RACEEXP11",
        }
    }
}

#[derive(Default, Debug, Serialize, Deserialize)]
#[serde(crate = "burn::serde", rename_all = "kebab-case")]
enum Treatment {
    #[default]
    Off,
    #[serde(rename = "key-norm-weight-v1")]
    KeyNormWeight,
    #[serde(rename = "query-norm-sharpness-v1")]
    QueryNormSharpness,
    #[serde(rename = "nested-p3-l6-v1")]
    NestedL6,
    #[serde(rename = "symmetric-beta-v1")]
    SymmetricBeta,
    #[serde(rename = "last-layer-recency-v1")]
    LastLayerRecency,
    #[serde(rename = "final-layer-rope-shift-v1")]
    FinalLayerRopeShift,
    #[serde(rename = "table-phase-bank-v1")]
    TablePhaseBank,
    #[serde(rename = "positive-gaussian-f48-v1")]
    PositiveF48,
}

impl Treatment {
    fn is_off(&self) -> bool {
        matches!(self, Self::Off)
    }
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(crate = "burn::serde", rename_all = "kebab-case")]
enum Stage {
    Probe,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(crate = "burn::serde", rename_all = "kebab-case")]
enum Profile {
    #[serde(rename = "experimental-p3-l3-v1")]
    Experimental,
    #[serde(rename = "burn-exact-v1")]
    Exact,
    #[serde(rename = "supplied-paper-ratio-v1")]
    Supplied,
}

impl Profile {
    fn exact(self) -> bool {
        self == Self::Exact
    }

    fn matches_attention(self, attention: AttentionConfig) -> bool {
        match self {
            Self::Exact => matches!(attention, AttentionConfig::Exact {}),
            Self::Experimental | Self::Supplied => matches!(
                attention,
                AttentionConfig::RacePaperRatio {
                    semantics_version: 1,
                    tables: 3,
                    planes_per_table: 3,
                    beta: PaperBeta::Learned {},
                }
            ),
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(crate = "burn::serde", rename_all = "kebab-case")]
enum Implementation {
    #[serde(rename = "boundary-scan")]
    Boundary,
    TiledExact,
    NativeFlex,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(crate = "burn::serde", deny_unknown_fields)]
struct AttentionSelection {
    profile: Profile,
    implementation: Implementation,
}

impl AttentionSelection {
    fn is_compatible(&self) -> bool {
        matches!(
            (self.profile, &self.implementation),
            (Profile::Experimental, Implementation::Boundary)
                | (Profile::Exact, Implementation::TiledExact)
                | (Profile::Supplied, Implementation::NativeFlex)
        )
    }
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(crate = "burn::serde", rename_all = "kebab-case")]
enum RecipeProfile {
    FrozenInputV1,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(crate = "burn::serde", deny_unknown_fields)]
struct Recipe {
    profile: RecipeProfile,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(crate = "burn::serde", deny_unknown_fields)]
struct SeedTuple {
    data: u64,
    weights: u64,
    planes: u64,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(crate = "burn::serde", deny_unknown_fields)]
struct Budget {
    batch_size: usize,
    rayon_workers: usize,
    omp_workers: usize,
    wall_seconds: u64,
    max_rss_bytes: u64,
}

impl Budget {
    fn validate(&self) -> Result<(), Box<dyn Error>> {
        if self.batch_size != 1 || self.rayon_workers != 3 || self.omp_workers != 3 {
            return Err("RACEEXP01 requires batch one and three Rayon and OMP workers".into());
        }
        if !(1..=MAX_WALL_SECONDS).contains(&self.wall_seconds)
            || !(1..=MAX_RSS_BYTES).contains(&self.max_rss_bytes)
        {
            return Err("RACEEXP01 limits are 1–600 wall seconds and 1 byte–8 GiB RSS".into());
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(crate = "burn::serde", deny_unknown_fields)]
struct ModelSource {
    profile: Profile,
    model_dir: PathBuf,
    manifest_sha256: String,
}

impl ModelSource {
    fn validate(&self) -> Result<(), Box<dyn Error>> {
        if self.model_dir.as_os_str().is_empty() || !is_sha256(&self.manifest_sha256) {
            return Err("model source requires a path and lowercase manifest SHA-256".into());
        }
        Ok(())
    }

    fn verify(&self, max_rss_bytes: u64) -> Result<LoadedModel, Box<dyn Error>> {
        let bytes = read_small_json(&self.model_dir.join("manifest.json"))?;
        if sha256(&bytes) != self.manifest_sha256 {
            return Err(format!(
                "model manifest digest mismatch at {}",
                self.model_dir.display()
            )
            .into());
        }
        let manifest: ModelManifest = serde_json::from_slice(&bytes)?;
        if !self.profile.matches_attention(manifest.attention) {
            return Err(format!(
                "model attention does not match source profile {:?}",
                self.profile
            )
            .into());
        }
        if manifest.model.max_positions > MAX_WIDTH
            || manifest.model_record.bytes as u64 > max_rss_bytes
        {
            return Err("source model position limit or record size exceeds probe budget".into());
        }
        let loaded = load_model_bundle(&self.model_dir)?;
        if loaded.manifest_sha256 != self.manifest_sha256 {
            return Err("model manifest changed during verification".into());
        }
        Ok(loaded)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(crate = "burn::serde", rename_all = "kebab-case")]
enum Split {
    Train,
    Validation,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(crate = "burn::serde", rename_all = "kebab-case")]
enum InputRole {
    TrainingFixture,
    Development,
    Validation,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(crate = "burn::serde", deny_unknown_fields)]
struct Input {
    manifest: PathBuf,
    manifest_sha256: String,
    tokenizer_sha256: String,
    split: Split,
    role: InputRole,
    document_id: String,
    start: usize,
    position_start: usize,
    width: usize,
    token_ids_sha256: String,
    query_rows: Vec<usize>,
}

impl Input {
    fn validate(&self) -> Result<(), Box<dyn Error>> {
        if self.manifest.file_name().and_then(|name| name.to_str()) != Some("manifest.json")
            || !is_sha256(&self.manifest_sha256)
            || !is_sha256(&self.tokenizer_sha256)
            || !is_sha256(&self.token_ids_sha256)
            || self.document_id.trim().is_empty()
        {
            return Err("input requires manifest.json, lowercase digests and a document ID".into());
        }
        if !matches!(
            (self.split, self.role),
            (
                Split::Train,
                InputRole::TrainingFixture | InputRole::Development
            ) | (
                Split::Validation,
                InputRole::Development | InputRole::Validation
            )
        ) {
            return Err("input role does not match the prepared split".into());
        }
        if !(1..=MAX_WIDTH).contains(&self.width)
            || self.start.checked_add(self.width + 1).is_none()
            || self.position_start.checked_add(self.width).is_none()
        {
            return Err("input span is invalid or exceeds 8,096 positions".into());
        }
        if !(1..=MAX_ROWS).contains(&self.query_rows.len())
            || self.query_rows.windows(2).any(|pair| pair[0] >= pair[1])
            || self.query_rows.last().is_some_and(|&row| row >= self.width)
        {
            return Err(
                "input needs 1–32 strictly increasing zero-based query rows within width".into(),
            );
        }
        Ok(())
    }
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(crate = "burn::serde", deny_unknown_fields)]
struct Capture {
    source: ModelSource,
    plane_source: Option<ModelSource>,
    input: Input,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(crate = "burn::serde", rename_all = "kebab-case")]
enum Arm {
    RawDotSoftmax,
    CalibratedCosineSoftmax,
    #[serde(rename = "exact-powered-angular-p3")]
    PoweredAngular,
    #[serde(rename = "finite-hard-p3-l3")]
    FiniteHard,
    #[serde(rename = "finite-soft-p3-l3")]
    FiniteSoft,
    Native,
    Recombined,
    #[serde(rename = "raw_softmax")]
    RawSoftmax,
    #[serde(rename = "recent_mass_only")]
    RecentMassOnly,
    #[serde(rename = "recent_content_only")]
    RecentContentOnly,
    #[serde(rename = "raw_unshifted")]
    RawUnshifted,
    #[serde(rename = "raw_shift_1024")]
    RawShift1024,
    #[serde(rename = "sketch_shift_1024")]
    SketchShift1024,
    #[serde(rename = "sketch_shift_256")]
    SketchShift256,
    #[serde(rename = "candidate_zero")]
    CandidateZero,
    #[serde(rename = "native_shift_1024")]
    NativeShift1024,
    #[serde(rename = "candidate_shift_1024")]
    CandidateShift1024,
    #[serde(rename = "raw_zero")]
    RawZero,
}

const CORE_ARMS: [Arm; 5] = [
    Arm::RawDotSoftmax,
    Arm::CalibratedCosineSoftmax,
    Arm::PoweredAngular,
    Arm::FiniteHard,
    Arm::FiniteSoft,
];

const RECENCY_ARMS: [Arm; 5] = [
    Arm::Native,
    Arm::Recombined,
    Arm::RawSoftmax,
    Arm::RecentMassOnly,
    Arm::RecentContentOnly,
];

const ROPE_SHIFT_ARMS: [Arm; 5] = [
    Arm::Native,
    Arm::RawUnshifted,
    Arm::RawShift1024,
    Arm::SketchShift1024,
    Arm::SketchShift256,
];

const TABLE_PHASE_ARMS: [Arm; 5] = [
    Arm::Native,
    Arm::CandidateZero,
    Arm::NativeShift1024,
    Arm::CandidateShift1024,
    Arm::RawZero,
];

#[derive(Debug, Serialize, Deserialize)]
#[serde(crate = "burn::serde", deny_unknown_fields)]
struct PlaneDraw {
    seed: u64,
    tables: usize,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(crate = "burn::serde", deny_unknown_fields)]
struct FeatureDraw {
    seed: u64,
    features: usize,
}

fn feature_draws<'de, D: burn::serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<Vec<FeatureDraw>>, D::Error> {
    Vec::deserialize(deserializer).map(Some)
}

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
pub(super) struct VerifiedModel {
    source: ModelSource,
    config_sha256: String,
    model_record_sha256: String,
    tokenizer_sha256: String,
    max_positions: usize,
}

struct BoundModel {
    source: ModelSource,
    loaded: LoadedModel,
}

impl BoundModel {
    fn receipt(&self) -> VerifiedModel {
        let manifest = &self.loaded.manifest;
        VerifiedModel {
            source: self.source.clone(),
            config_sha256: manifest.config.sha256.clone(),
            model_record_sha256: manifest.model_record.sha256.clone(),
            tokenizer_sha256: manifest.tokenizer.artifact.sha256.clone(),
            max_positions: manifest.model.max_positions,
        }
    }
}

struct BoundCapture {
    model_index: usize,
    bank_index: usize,
}

struct VerifiedSources {
    models: Vec<BoundModel>,
    captures: Vec<BoundCapture>,
}

impl ProbeSpec {
    pub(super) fn load(path: &Path) -> Result<Self, Box<dyn Error>> {
        let bytes = read_small_json(path)?;
        let spec: Self = serde_json::from_slice(&bytes)?;
        spec.validate()?;
        Ok(spec)
    }

    pub(super) fn digest(&self) -> Result<String, Box<dyn Error>> {
        Ok(sha256(&serde_json::to_vec(self)?))
    }

    fn validate(&self) -> Result<(), Box<dyn Error>> {
        if self.schema_version != 1 {
            return Err("unsupported campaign schema_version; expected 1".into());
        }
        if !valid_run_id(&self.run_id, self.experiment_id.name()) {
            return Err(format!(
                "run_id must match {}-<arm>-<seed-tag>-<positive-attempt>",
                self.experiment_id.name()
            )
            .into());
        }
        if !matches!(
            (&self.experiment_id, &self.treatment),
            (ExperimentId::SoftmaxFeatures, Treatment::PositiveF48)
        ) && self.feature_draws.is_some()
        {
            return Err("feature_draws requires RACEEXP11 positive-gaussian-f48-v1".into());
        }
        match (&self.experiment_id, &self.treatment) {
            (ExperimentId::FrozenOperators, Treatment::Off) => {}
            (ExperimentId::NormInformation, Treatment::KeyNormWeight) => {
                if sha256(&serde_json::to_vec(&self.captures)?) != REGISTERED_CAPTURE_SHA256
                    || !self.plane_draws.is_empty()
                {
                    return Err(
                        "RACEEXP05 requires the registered EXP01 captures and no extra plane draws"
                            .into(),
                    );
                }
            }
            (ExperimentId::NormInformation, Treatment::QueryNormSharpness) => {
                if sha256(&serde_json::to_vec(&self.captures)?) != QUERY_NORM_CAPTURE_SHA256
                    || !self.plane_draws.is_empty()
                {
                    return Err("RACEEXP05 query-norm sharpness requires the registered captures and no extra plane draws".into());
                }
            }
            (ExperimentId::SketchCapacity, Treatment::NestedL6) => {
                if sha256(&serde_json::to_vec(&self.captures)?) != NESTED_L6_CAPTURE_SHA256
                    || sha256(&serde_json::to_vec(&self.plane_draws)?) != NESTED_L6_DRAW_SHA256
                {
                    return Err("RACEEXP03 nested sketch requires the registered captures and eight six-table draws".into());
                }
            }
            (ExperimentId::SketchCapacity, _) => {
                return Err("RACEEXP03 requires the nested-p3-l6-v1 treatment".into());
            }
            (ExperimentId::Temperature, Treatment::SymmetricBeta) => {
                if sha256(&serde_json::to_vec(&self.captures)?) != HELD_OUT_CAPTURE_SHA256
                    || !self.plane_draws.is_empty()
                {
                    return Err(
                        "RACEEXP04 requires the registered held-out captures and no plane draws"
                            .into(),
                    );
                }
            }
            (ExperimentId::Temperature, _) => {
                return Err("RACEEXP04 requires the symmetric-beta-v1 treatment".into());
            }
            (ExperimentId::PlaneGeometry, Treatment::FinalLayerRopeShift) => {
                if sha256(&serde_json::to_vec(&self.captures)?) != HELD_OUT_CAPTURE_SHA256
                    || !self.plane_draws.is_empty()
                    || self.arms != ROPE_SHIFT_ARMS
                    || self.attention.profile != Profile::Experimental
                {
                    return Err("RACEEXP06 requires the registered held-out captures and five RoPE-shift arms without draws".into());
                }
            }
            (ExperimentId::PlaneGeometry, Treatment::TablePhaseBank) => {
                if sha256(&serde_json::to_vec(&self.captures)?) != TABLE_PHASE_CAPTURE_SHA256
                    || !self.plane_draws.is_empty()
                    || self.arms != TABLE_PHASE_ARMS
                    || self.attention.profile != Profile::Experimental
                {
                    return Err("RACEEXP06 table phase requires the registered fresh validation captures and five phase-bank arms without draws".into());
                }
            }
            (ExperimentId::PlaneGeometry, _) => {
                return Err("RACEEXP06 requires the final-layer-rope-shift-v1 treatment or the table-phase-bank-v1 treatment".into());
            }
            (ExperimentId::Recency, Treatment::LastLayerRecency) => {
                if sha256(&serde_json::to_vec(&self.captures)?) != HELD_OUT_CAPTURE_SHA256
                    || !self.plane_draws.is_empty()
                    || self.arms != RECENCY_ARMS
                {
                    return Err("RACEEXP10 requires the registered held-out captures and five attribution arms without draws".into());
                }
            }
            (ExperimentId::Recency, _) => {
                return Err("RACEEXP10 requires the last-layer-recency-v1 treatment".into());
            }
            (ExperimentId::SoftmaxFeatures, Treatment::PositiveF48) => {
                if sha256(&serde_json::to_vec(&self.captures)?) != HELD_OUT_CAPTURE_SHA256
                    || sha256(&serde_json::to_vec(&self.feature_draws)?) != POSITIVE_F48_DRAW_SHA256
                    || !self.plane_draws.is_empty()
                {
                    return Err("RACEEXP11 requires the registered captures, eight 48-feature draws and no plane draws".into());
                }
            }
            (ExperimentId::SoftmaxFeatures, _) => {
                return Err("RACEEXP11 requires the positive-gaussian-f48-v1 treatment".into());
            }
            _ => {
                return Err(
                    "treatment must be off for RACEEXP01 and key-norm-weight-v1 for RACEEXP05 or query-norm-sharpness-v1 for RACEEXP05"
                        .into(),
                );
            }
        }
        if !self.attention.is_compatible() {
            return Err(
                "attention implementation is incompatible with its selected profile".into(),
            );
        }
        self.budget.validate()?;
        if !matches!(
            self.treatment,
            Treatment::LastLayerRecency
                | Treatment::FinalLayerRopeShift
                | Treatment::TablePhaseBank
        ) && (self.arms.len() != CORE_ARMS.len()
            || CORE_ARMS.iter().any(|arm| !self.arms.contains(arm)))
        {
            return Err("RACEEXP01 requires each of its five core operators exactly once".into());
        }
        if self.plane_draws.len() > MAX_DRAWS
            || self.plane_draws.iter().enumerate().any(|(index, draw)| {
                !(4..=MAX_DRAW_TABLES).contains(&draw.tables)
                    || self.plane_draws[..index]
                        .iter()
                        .any(|other| other.seed == draw.seed)
            })
        {
            return Err(
                "sampling control allows at most eight distinct plane draws of 4–12 tables".into(),
            );
        }
        if !(1..=MAX_CAPTURES).contains(&self.captures.len())
            || !self.captures.iter().any(|capture| {
                capture.source.profile == self.attention.profile
                    && capture.input.role != InputRole::Development
            })
        {
            return Err(
                "need 1–12 captures including a measurement from the selected attention profile"
                    .into(),
            );
        }
        self.validate_captures()
    }

    fn validate_captures(&self) -> Result<(), Box<dyn Error>> {
        let mut width_count = HashMap::new();
        let mut roles = HashMap::new();
        let mut token_roles = HashMap::new();
        let mut profiles = HashMap::new();
        let mut windows = HashSet::new();
        let mut development_sources = HashSet::new();
        for capture in &self.captures {
            capture.source.validate()?;
            capture.input.validate()?;
            match (capture.source.profile, &capture.plane_source) {
                (Profile::Exact, Some(donor)) if !donor.profile.exact() => donor.validate()?,
                (Profile::Experimental | Profile::Supplied, None) => {}
                _ => return Err("an Exact capture requires a learned PaperRatio plane_source; PaperRatio captures use their own planes".into()),
            }
            for source in std::iter::once(&capture.source).chain(capture.plane_source.as_ref()) {
                if profiles
                    .insert(&source.manifest_sha256, source.profile)
                    .is_some_and(|previous| previous != source.profile)
                {
                    return Err("the same model manifest has conflicting source profiles".into());
                }
            }
            let input = &capture.input;
            if !windows.insert((
                &capture.source.manifest_sha256,
                &input.manifest_sha256,
                &input.document_id,
                input.start,
                input.position_start,
                input.width,
            )) {
                return Err("duplicate capture of the same source and input span".into());
            }
            let count = width_count
                .entry((&capture.source.manifest_sha256, input.width))
                .or_insert(0);
            *count += 1;
            if *count > 2 {
                return Err(
                    "at most two sequences per width and source model are supported".into(),
                );
            }
            if roles
                .insert((&input.manifest_sha256, &input.document_id), input.role)
                .is_some_and(|previous| previous != input.role)
            {
                return Err(
                    "a document cannot have conflicting development or validation roles".into(),
                );
            }
            if token_roles
                .insert(&input.token_ids_sha256, input.role)
                .is_some_and(|previous| previous != input.role)
            {
                return Err("identical token IDs cannot have conflicting capture roles".into());
            }
            if input.role == InputRole::Development {
                development_sources.insert(&capture.source.manifest_sha256);
            }
        }
        if !matches!(
            self.treatment,
            Treatment::NestedL6
                | Treatment::PositiveF48
                | Treatment::SymmetricBeta
                | Treatment::LastLayerRecency
                | Treatment::FinalLayerRopeShift
                | Treatment::TablePhaseBank
        ) && self.captures.iter().any(|capture| {
            capture.input.role != InputRole::Development
                && !development_sources.contains(&capture.source.manifest_sha256)
        }) {
            return Err(
                "each measured source model requires a development capture for cosine calibration"
                    .into(),
            );
        }
        Ok(())
    }

    pub(super) fn verify_models(&self) -> Result<Vec<VerifiedModel>, Box<dyn Error>> {
        Ok(self
            .load_sources()?
            .models
            .iter()
            .map(BoundModel::receipt)
            .collect())
    }

    fn load_sources(&self) -> Result<VerifiedSources, Box<dyn Error>> {
        let mut verified = Vec::<BoundModel>::new();
        let mut checked_index = |source: &ModelSource| -> Result<usize, Box<dyn Error>> {
            if let Some(index) = verified.iter().position(|entry| &entry.source == source) {
                return Ok(index);
            }
            let loaded = source.verify(self.budget.max_rss_bytes)?;
            let index = verified.len();
            verified.push(BoundModel {
                source: source.clone(),
                loaded,
            });
            Ok(index)
        };
        let bindings = self
            .captures
            .iter()
            .map(|capture| {
                Ok((
                    checked_index(&capture.source)?,
                    capture
                        .plane_source
                        .as_ref()
                        .map(&mut checked_index)
                        .transpose()?,
                ))
            })
            .collect::<Result<Vec<_>, Box<dyn Error>>>()?;

        let mut captures = Vec::with_capacity(bindings.len());
        for ((capture_index, donor_index), capture) in bindings.into_iter().zip(&self.captures) {
            let manifest = &verified[capture_index].loaded.manifest;
            let input = &capture.input;
            if input.position_start + input.width > manifest.model.max_positions {
                return Err(
                    "capture span exceeds the verified source model's position limit".into(),
                );
            }
            if matches!(
                self.treatment,
                Treatment::FinalLayerRopeShift | Treatment::TablePhaseBank
            ) {
                validate_rope_shift(&manifest.model, input.position_start, input.width)?;
            }
            if manifest.tokenizer.artifact.sha256 != input.tokenizer_sha256 {
                return Err(
                    "source model tokenizer differs from the declared capture tokenizer".into(),
                );
            }
            if let Some(index) = donor_index {
                let donor = &verified[index].loaded.manifest;
                if donor.tokenizer.artifact.sha256 != input.tokenizer_sha256
                    || donor.model.layers != manifest.model.layers
                    || donor.model.heads != manifest.model.heads
                    || donor.model.head_dim != manifest.model.head_dim
                {
                    return Err("plane_source tokenizer or projection geometry differs from the capture model".into());
                }
            }
            captures.push(BoundCapture {
                model_index: capture_index,
                bank_index: donor_index.unwrap_or(capture_index),
            });
        }

        Ok(VerifiedSources {
            models: verified,
            captures,
        })
    }
}

fn validate_rope_shift(
    model: &ModelConfig,
    position_start: usize,
    width: usize,
) -> Result<(), Box<dyn Error>> {
    if model.rotary_dim != model.head_dim {
        return Err("RoPE-shift probe requires full-head rotary encoding".into());
    }
    if position_start
        .checked_add(width)
        .and_then(|end| end.checked_add(ROPE_PRIMARY_SHIFT))
        .is_none_or(|end| end > model.max_positions)
    {
        return Err(
            "RoPE-shifted capture exceeds the verified source model's position limit".into(),
        );
    }
    Ok(())
}

fn valid_run_id(id: &str, experiment: &str) -> bool {
    if id.len() > 128 {
        return false;
    }
    let Some(rest) = id
        .strip_prefix(experiment)
        .and_then(|tail| tail.strip_prefix('-'))
    else {
        return false;
    };
    let Some((arm_and_seed, attempt)) = rest.rsplit_once('-') else {
        return false;
    };
    let Some((arm, seed)) = arm_and_seed.rsplit_once('-') else {
        return false;
    };
    arm.split('-')
        .chain([seed])
        .all(|part| !part.is_empty() && part.bytes().all(|byte| byte.is_ascii_alphanumeric()))
        && !attempt.starts_with('0')
        && attempt.bytes().all(|byte| byte.is_ascii_digit())
        && attempt.parse::<u32>().is_ok_and(|attempt| attempt > 0)
}

fn is_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn read_small_json(path: &Path) -> Result<Vec<u8>, Box<dyn Error>> {
    let mut bytes = Vec::new();
    let file =
        File::open(path).map_err(|error| format!("cannot open {}: {error}", path.display()))?;
    file.take(MAX_JSON_BYTES + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_JSON_BYTES {
        return Err(format!("JSON at {} exceeds 256 KiB", path.display()).into());
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests;
