//! Per-request summary state for verified plain-Flex RACE models.

use std::{collections::TryReserveError, error::Error, fmt, ops::Range, path::Path, sync::Arc};

use burn::tensor::{DType, Device, FloatDType, Tensor};

use crate::{
    artifact::load_model_bundle,
    config::{AttentionConfig, RunConfig},
    model::Decoder,
};

/// Exact file identities from the verified model export.
#[derive(Debug, PartialEq, Eq)]
pub struct CacheModelIdentity {
    pub manifest_sha256: String,
    pub config_sha256: String,
    pub tokenizer_sha256: String,
}

/// Geometry for batch-one FP32 summaries with table-major slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SummaryLayout {
    pub layers: usize,
    pub heads: usize,
    pub slots: usize,
    pub head_dim: usize,
    /// Logical payload bytes for all layers, excluding metadata and scratch.
    pub logical_bytes: usize,
}

impl SummaryLayout {
    fn checked(
        layers: usize,
        heads: usize,
        tables: usize,
        bits: usize,
        head_dim: usize,
    ) -> Option<Self> {
        if [layers, heads, tables, bits, head_dim].contains(&0) {
            return None;
        }
        let buckets = 1usize.checked_shl(u32::try_from(bits).ok()?)?;
        let slots = tables.checked_mul(buckets)?;
        let logical_bytes = layers
            .checked_mul(heads)?
            .checked_mul(slots)?
            .checked_mul(head_dim.checked_add(1)?)?
            .checked_mul(DType::F32.size())?;
        (logical_bytes <= isize::MAX as usize).then_some(Self {
            layers,
            heads,
            slots,
            head_dim,
            logical_bytes,
        })
    }
}

/// A checked cache allocation or session transition failed.
#[derive(Debug)]
pub enum CacheError {
    UnsupportedAttention,
    UnsupportedDevice,
    SummarySize,
    LayerAllocation(TryReserveError),
    WrongModel,
    WrongSession,
    StaleGeneration,
    StalePosition,
    GenerationOverflow,
    PositionOverflow,
    PositionLimit { end: usize, limit: usize },
}

impl fmt::Display for CacheError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedAttention => {
                formatter.write_str("summary cache requires RACE attention")
            }
            Self::UnsupportedDevice => {
                formatter.write_str("summary cache requires plain FP32 Flex")
            }
            Self::SummarySize => formatter.write_str("invalid or overflowing RACE summary size"),
            Self::LayerAllocation(error) => {
                write!(formatter, "cannot reserve RACE cache layers: {error}")
            }
            Self::WrongModel => {
                formatter.write_str("cache session belongs to another loaded model")
            }
            Self::WrongSession => {
                formatter.write_str("append stamp belongs to another cache session")
            }
            Self::StaleGeneration => {
                formatter.write_str("append stamp has a stale cache generation")
            }
            Self::StalePosition => formatter.write_str("append stamp has a stale cache position"),
            Self::GenerationOverflow => formatter.write_str("cache session generation overflow"),
            Self::PositionOverflow => formatter.write_str("cache append position overflow"),
            Self::PositionLimit { end, limit } => {
                write!(
                    formatter,
                    "cache append end position {end} exceeds model limit {limit}"
                )
            }
        }
    }
}

impl Error for CacheError {}

#[derive(Debug)]
struct CacheModel {
    decoder: Decoder,
    identity: CacheModelIdentity,
    layout: SummaryLayout,
}

/// An immutable, verified RACE decoder shared by its inference sessions.
///
/// Clones share one live model instance. Opening the same export again creates a new owner.
#[derive(Clone, Debug)]
pub struct VerifiedRaceModel(Arc<CacheModel>);

impl VerifiedRaceModel {
    /// Load and verify a native model bundle on plain Flex and check its cache geometry.
    pub fn load(directory: &Path) -> Result<Self, Box<dyn Error>> {
        let bundle = load_model_bundle(directory)?;
        let config = bundle.decoder.run_config();
        let device = bundle.decoder.device();
        if device != Device::flex()
            || device.is_autodiff()
            || device.settings().float_dtype != FloatDType::F32
        {
            return Err(CacheError::UnsupportedDevice.into());
        }
        let (tables, bits) = match config.attention {
            AttentionConfig::RacePaperRatio {
                tables,
                planes_per_table,
                ..
            }
            | AttentionConfig::RaceRepoBucketMean {
                tables,
                planes_per_table,
                ..
            } => (tables, planes_per_table),
            AttentionConfig::Exact {} => return Err(CacheError::UnsupportedAttention.into()),
        };
        let layout = SummaryLayout::checked(
            config.model.layers,
            config.model.heads,
            tables,
            bits,
            config.model.head_dim,
        )
        .ok_or(CacheError::SummarySize)?;
        Ok(Self(Arc::new(CacheModel {
            decoder: bundle.decoder,
            identity: CacheModelIdentity {
                manifest_sha256: bundle.manifest_sha256,
                config_sha256: bundle.manifest.config.sha256,
                tokenizer_sha256: bundle.manifest.tokenizer.artifact.sha256,
            },
            layout,
        })))
    }

    /// Verified manifest, configuration and tokenizer digests.
    pub fn identity(&self) -> &CacheModelIdentity {
        &self.0.identity
    }

    /// Active configuration, including the attention profile and absolute position limit.
    pub fn run_config(&self) -> &RunConfig {
        self.0.decoder.run_config()
    }

    /// Device shared by the decoder and its cache summaries.
    pub fn device(&self) -> Device {
        self.0.decoder.device()
    }

    /// Fixed geometry and payload size for a new cache session.
    pub fn layout(&self) -> SummaryLayout {
        self.0.layout
    }

    /// Start an independent zero-state cache at absolute position zero.
    pub fn open_session(&self, id: SessionId) -> Result<CacheSession, CacheError> {
        Ok(CacheSession {
            model: self.clone(),
            id,
            session: Arc::new(()),
            generation: 0,
            position: 0,
            layers: self.zero_layers()?,
        })
    }

    /// Validate the absolute span of a proposed append without changing the session.
    ///
    /// The range is half-open. A zero-length proposal still checks owner and stamp.
    pub fn validate_append(
        &self,
        session: &CacheSession,
        stamp: &AppendStamp,
        tokens: usize,
    ) -> Result<Range<usize>, CacheError> {
        if !Arc::ptr_eq(&self.0, &session.model.0) {
            return Err(CacheError::WrongModel);
        }
        if stamp.id != session.id || !Arc::ptr_eq(&session.session, &stamp.session) {
            return Err(CacheError::WrongSession);
        }
        if stamp.generation != session.generation {
            return Err(CacheError::StaleGeneration);
        }
        if stamp.position != session.position {
            return Err(CacheError::StalePosition);
        }
        let end = session
            .position
            .checked_add(tokens)
            .ok_or(CacheError::PositionOverflow)?;
        let limit = self.run_config().model.max_positions;
        if end > limit {
            return Err(CacheError::PositionLimit { end, limit });
        }
        Ok(session.position..end)
    }

    fn zero_layers(&self) -> Result<Vec<LayerSummary>, CacheError> {
        let layout = self.layout();
        let device = self.device();
        let mut layers = Vec::new();
        layers
            .try_reserve_exact(layout.layers)
            .map_err(CacheError::LayerAllocation)?;
        for _ in 0..layout.layers {
            layers.push(LayerSummary {
                mass: Tensor::zeros([1, layout.heads, layout.slots], (&device, DType::F32)),
                weighted_values: Tensor::zeros(
                    [1, layout.heads, layout.slots, layout.head_dim],
                    (&device, DType::F32),
                ),
            });
        }
        Ok(layers)
    }
}

/// Caller-supplied logical session ID for one inference request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SessionId(pub u64);

/// Opaque snapshot of a session's identity, generation and committed position.
#[derive(Clone, Debug)]
pub struct AppendStamp {
    id: SessionId,
    session: Arc<()>,
    generation: u64,
    position: usize,
}

/// Compact prefix state of one decoder layer.
#[derive(Debug)]
pub struct LayerSummary {
    mass: Tensor<3>,
    weighted_values: Tensor<4>,
}

impl LayerSummary {
    /// Inclusive key-assignment mass `[1,H,L*2^P]`.
    pub fn mass(&self) -> &Tensor<3> {
        &self.mass
    }

    /// Inclusive assignment-weighted values `[1,H,L*2^P,D]`.
    pub fn weighted_values(&self) -> &Tensor<4> {
        &self.weighted_values
    }
}

/// One request's state and authoritative count of committed input tokens.
#[derive(Debug)]
pub struct CacheSession {
    model: VerifiedRaceModel,
    id: SessionId,
    session: Arc<()>,
    generation: u64,
    position: usize,
    layers: Vec<LayerSummary>,
}

impl CacheSession {
    /// Logical ID supplied when this request was opened.
    pub fn id(&self) -> SessionId {
        self.id
    }

    /// Number of committed input tokens and next absolute position.
    pub fn position(&self) -> usize {
        self.position
    }

    /// Capture the current position and generation for a future append.
    pub fn stamp(&self) -> AppendStamp {
        AppendStamp {
            id: self.id,
            session: self.session.clone(),
            generation: self.generation,
            position: self.position,
        }
    }

    /// Read-only states in decoder layer order.
    pub fn summaries(&self) -> &[LayerSummary] {
        &self.layers
    }

    /// Replace every layer with zero state and invalidate old append stamps.
    pub fn reset(&mut self) -> Result<(), CacheError> {
        let generation = self
            .generation
            .checked_add(1)
            .ok_or(CacheError::GenerationOverflow)?;
        let layers = self.model.zero_layers()?;
        self.layers = layers;
        self.position = 0;
        self.generation = generation;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::{
        fs,
        path::PathBuf,
        sync::atomic::{AtomicUsize, Ordering},
    };

    use super::*;
    use crate::{artifact::save_model_bundle, config::PaperBeta, data::sha256};

    const TOKENIZER: &[u8] = include_bytes!("../fixtures/tokenizer.json");
    const FIXED: AttentionConfig = AttentionConfig::RacePaperRatio {
        semantics_version: 1,
        tables: 2,
        planes_per_table: 2,
        beta: PaperBeta::Fixed {},
    };
    const LEARNED: AttentionConfig = AttentionConfig::RacePaperRatio {
        semantics_version: 1,
        tables: 2,
        planes_per_table: 2,
        beta: PaperBeta::Learned {},
    };
    const REPO: AttentionConfig = AttentionConfig::RaceRepoBucketMean {
        semantics_version: 1,
        tables: 2,
        planes_per_table: 2,
    };

    struct Scratch(PathBuf);

    impl Scratch {
        fn create() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            loop {
                let index = NEXT.fetch_add(1, Ordering::Relaxed);
                let path =
                    std::env::temp_dir().join(format!("race-e01-{}-{index}", std::process::id()));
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

    fn export(path: &Path, attention: AttentionConfig, max_positions: usize) {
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
        config.model.max_positions = max_positions;
        if matches!(attention, AttentionConfig::Exact {}) {
            config.execution.reference_budget_bytes = None;
        }
        let device = Device::flex();
        #[cfg(feature = "autodiff")]
        let device = device.autodiff();
        let source = Decoder::init(&config, &device, 46, 91).unwrap();
        save_model_bundle(path, &source, TOKENIZER).unwrap();
    }

    fn assert_summary_value<const RANK: usize>(tensor: &Tensor<RANK>, expected: f32) {
        assert_eq!(tensor.device(), Device::flex());
        assert!(!tensor.device().is_autodiff());
        assert_eq!(tensor.dtype(), DType::F32);
        assert!(
            tensor
                .to_data()
                .as_slice::<f32>()
                .unwrap()
                .iter()
                .all(|v| v.to_bits() == expected.to_bits())
        );
    }

    #[test]
    fn verified_profiles_have_fixed_plain_flex_summaries() {
        let scratch = Scratch::create();
        let mut fixed = None;
        for (index, (attention, limit)) in [(FIXED, 8), (LEARNED, 8), (REPO, 8), (FIXED, 13)]
            .into_iter()
            .enumerate()
        {
            let path = scratch.0.join(index.to_string());
            export(&path, attention, limit);
            let model = VerifiedRaceModel::load(&path).unwrap();
            assert_eq!(model.run_config().attention, attention);
            assert_eq!(model.run_config().model.max_positions, limit);
            assert_eq!(model.device(), Device::flex());
            assert!(!model.device().is_autodiff());
            assert_eq!(
                model.identity().manifest_sha256,
                sha256(&fs::read(path.join("manifest.json")).unwrap())
            );
            assert_eq!(
                model.identity().config_sha256,
                sha256(&fs::read(path.join("config.json")).unwrap())
            );
            assert_eq!(model.identity().tokenizer_sha256, sha256(TOKENIZER));

            let layout = model.layout();
            assert_eq!(layout.logical_bytes, 384);
            let session = model.open_session(SessionId(1)).unwrap();
            assert_eq!(session.position(), 0);
            assert_eq!(session.summaries().len(), 2);
            for layer in session.summaries() {
                assert_eq!(layer.mass().dims(), [1, 2, 8]);
                assert_eq!(layer.weighted_values().dims(), [1, 2, 8, 2]);
                assert_summary_value(layer.mass(), 0.0);
                assert_summary_value(layer.weighted_values(), 0.0);
            }
            assert_eq!(
                model
                    .validate_append(&session, &session.stamp(), limit)
                    .unwrap(),
                0..limit
            );
            assert_eq!(session.position(), 0);
            if index == 0 {
                fixed = Some(model);
            } else if index == 3 {
                let fixed = fixed.as_ref().unwrap();
                assert_eq!(model.layout(), fixed.layout());
                assert_ne!(
                    model.identity().config_sha256,
                    fixed.identity().config_sha256
                );
            }
        }
    }

    #[test]
    fn append_proposal_checks_live_owner_session_and_position() {
        let scratch = Scratch::create();
        let path = scratch.0.join("model");
        export(&path, FIXED, 8);
        let model = VerifiedRaceModel::load(&path).unwrap();
        let reloaded = VerifiedRaceModel::load(&path).unwrap();
        assert_eq!(model.identity(), reloaded.identity());
        let id = SessionId(7);
        let mut session = model.open_session(id).unwrap();
        let sibling = model.open_session(id).unwrap();
        assert_eq!(session.id(), sibling.id());
        let initial = session.stamp();
        assert_eq!(
            model
                .clone()
                .validate_append(&session, &initial, 2)
                .unwrap(),
            0..2
        );
        assert!(matches!(
            reloaded.validate_append(&session, &initial, 0),
            Err(CacheError::WrongModel)
        ));
        assert!(matches!(
            model.validate_append(&sibling, &initial, 0),
            Err(CacheError::WrongSession)
        ));

        // Set the private cursor to exercise admission at a committed prefix before E02 adds prefill.
        session.position = 3;
        assert!(matches!(
            model.validate_append(&session, &initial, 0),
            Err(CacheError::StalePosition)
        ));
        let current = session.stamp();
        assert_eq!(model.validate_append(&session, &current, 0).unwrap(), 3..3);
        assert_eq!(model.validate_append(&session, &current, 5).unwrap(), 3..8);
        assert!(matches!(
            model.validate_append(&session, &current, 6),
            Err(CacheError::PositionLimit { end: 9, limit: 8 })
        ));
        assert!(matches!(
            model.validate_append(&session, &current, usize::MAX),
            Err(CacheError::PositionOverflow)
        ));
        assert_eq!(session.position(), 3);
    }

    #[test]
    fn reset_zeros_nonzero_layers_and_invalidates_old_generation() {
        let scratch = Scratch::create();
        let path = scratch.0.join("model");
        export(&path, FIXED, 8);
        let model = VerifiedRaceModel::load(&path).unwrap();
        let layout = model.layout();
        let mut session = model.open_session(SessionId(41)).unwrap();
        let sibling = model.open_session(SessionId(42)).unwrap();
        let initial = session.stamp();
        for layer in &mut session.layers {
            layer.mass = Tensor::ones_like(&layer.mass);
            layer.weighted_values = Tensor::ones_like(&layer.weighted_values);
        }
        session.position = 4;

        session.generation = u64::MAX;
        assert!(matches!(
            session.reset(),
            Err(CacheError::GenerationOverflow)
        ));
        assert_eq!(session.position(), 4);
        for (layer, other) in session.summaries().iter().zip(sibling.summaries()) {
            assert_summary_value(layer.mass(), 1.0);
            assert_summary_value(layer.weighted_values(), 1.0);
            assert_summary_value(other.mass(), 0.0);
            assert_summary_value(other.weighted_values(), 0.0);
        }

        session.generation = 0;
        session.reset().unwrap();
        assert_eq!(session.position(), 0);
        assert_eq!(session.id(), SessionId(41));
        assert_eq!(session.summaries().len(), layout.layers);
        assert_eq!(session.model.layout().logical_bytes, layout.logical_bytes);
        for layer in session.summaries() {
            assert_summary_value(layer.mass(), 0.0);
            assert_summary_value(layer.weighted_values(), 0.0);
        }
        assert!(matches!(
            model.validate_append(&session, &initial, 1),
            Err(CacheError::StaleGeneration)
        ));
        assert_eq!(
            model
                .validate_append(&session, &session.stamp(), 1)
                .unwrap(),
            0..1
        );
    }

    #[test]
    fn rejects_exact_and_overflowing_summary_geometry() {
        let scratch = Scratch::create();
        let path = scratch.0.join("exact");
        export(&path, AttentionConfig::Exact {}, 8);
        let error = VerifiedRaceModel::load(&path).unwrap_err();
        assert!(matches!(
            error.downcast_ref::<CacheError>(),
            Some(CacheError::UnsupportedAttention)
        ));

        assert!(SummaryLayout::checked(2, 2, 2, usize::BITS as usize, 2).is_none());
        assert!(SummaryLayout::checked(2, 2, usize::MAX, 2, 2).is_none());
        assert!(SummaryLayout::checked(2, 2, 2, 2, usize::MAX).is_none());
        assert!(SummaryLayout::checked(usize::MAX, 2, 2, 2, 2).is_none());
        assert!(SummaryLayout::checked(1, 1, 1, 1, isize::MAX as usize / 8).is_none());
    }
}
