//! Per-request summary state for verified RACE models.

use std::{collections::TryReserveError, error::Error, fmt, ops::Range, path::Path, sync::Arc};

#[cfg(feature = "native-cubecl-cuda")]
use burn::module::Module;
use burn::tensor::{Bool, DType, Device, FloatDType, Int, Tensor, TensorData, TensorReadError};
#[cfg(feature = "native-cubecl-cuda")]
use burn_cubecl::CubeDevice;
#[cfg(feature = "native-cubecl-cuda")]
use cubecl::device::DeviceUnavailable;

#[cfg(feature = "native-cubecl-cuda")]
use crate::model::check_cuda_model_device;
use crate::{
    artifact::{LoadedModel, load_model_bundle},
    config::{AttentionConfig, RunConfig},
    data::SpecialIds,
    inference::BosPolicy,
    model::{CacheReadout, Decoder, ModelError},
};

#[cfg(all(test, feature = "native-cubecl-cuda"))]
mod cuda_tests;

/// Place a decoder whose artifact, attention profile and cache geometry have been verified.
#[cfg(feature = "native-cubecl-cuda")]
pub(crate) fn place_cuda_decoder(
    decoder: Decoder,
    index: usize,
) -> Result<Decoder, Box<dyn Error>> {
    // Check metadata, including the representable index, before CubeCL discovery.
    let requested = Device::cuda(index);
    check_cuda_model_device(&requested, decoder.model_config())?;
    let device = Device::new(
        CubeDevice::cuda(index)
            .map_err(|reason| CacheError::CudaDeviceUnavailable { index, reason })?,
    );
    let decoder = decoder.to_device(&device);
    if decoder.device() != device {
        return Err(ModelError::DeviceMismatch("model").into());
    }
    Ok(decoder)
}

/// Exact file identities from the verified model export.
#[derive(Debug, PartialEq, Eq)]
pub struct CacheModelIdentity {
    pub manifest_sha256: String,
    pub config_sha256: String,
    pub tokenizer_sha256: String,
}

/// Readout preference for a verified RACE cache on plain FP32 Flex.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheReadoutPreference {
    /// Use the composed readout.
    Composed,
    /// Require the native Flex readout and its compile-time feature.
    NativeFlex,
    /// Choose native Flex when compiled in and composed otherwise.
    Auto,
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
    NativeFlexUnavailable,
    #[cfg(feature = "native-cubecl-cuda")]
    CudaDeviceUnavailable {
        index: usize,
        reason: DeviceUnavailable,
    },
    #[cfg(feature = "native-cubecl-cuda")]
    UnsupportedCudaBatch {
        active: usize,
    },
    SummarySize,
    LayerAllocation(TryReserveError),
    WrongModel,
    WrongSession,
    StaleGeneration,
    StalePosition,
    GenerationOverflow,
    PositionOverflow,
    PositionLimit {
        end: usize,
        limit: usize,
    },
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
            Self::NativeFlexUnavailable => {
                formatter.write_str("native Flex cache readout requires the native-flex feature")
            }
            #[cfg(feature = "native-cubecl-cuda")]
            Self::CudaDeviceUnavailable { index, reason } => {
                write!(formatter, "CUDA device {index} is unavailable ({reason})")
            }
            #[cfg(feature = "native-cubecl-cuda")]
            Self::UnsupportedCudaBatch { active } => write!(
                formatter,
                "CUDA summary cache supports one active request, got {active}"
            ),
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

/// Failure to admit a prompt or chunk, or commit its resulting prefix state.
#[derive(Debug)]
pub enum PrefillError {
    Cache(CacheError),
    NonemptySession {
        position: usize,
    },
    EmptyPrompt,
    PaddingToken {
        index: usize,
    },
    TokenOutsideVocabulary {
        id: u32,
        index: usize,
        vocab_size: usize,
    },
    Model(Box<ModelError>),
    InvalidLogits,
    InvalidSummaryCount {
        expected: usize,
        actual: usize,
    },
    InvalidLayerSummary {
        layer: usize,
    },
    FiniteCheck(TensorReadError),
    NonfiniteOutput,
}

impl fmt::Display for PrefillError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cache(error) => error.fmt(formatter),
            Self::NonemptySession { position } => {
                write!(
                    formatter,
                    "one-shot prefill requires position 0, got {position}"
                )
            }
            Self::EmptyPrompt => {
                formatter.write_str("cache input must contain at least one token ID")
            }
            Self::PaddingToken { index } => {
                write!(formatter, "cache input contains PAD at index {index}")
            }
            Self::TokenOutsideVocabulary {
                id,
                index,
                vocab_size,
            } => write!(
                formatter,
                "cache input token ID {id} at index {index} is outside model vocabulary 0..{vocab_size}"
            ),
            Self::Model(error) => error.fmt(formatter),
            Self::InvalidLogits => {
                formatter.write_str("chunk logits must be FP32 [B,V] on the cache device")
            }
            Self::InvalidSummaryCount { expected, actual } => {
                write!(
                    formatter,
                    "cache update returned {actual} layer states, expected {expected}"
                )
            }
            Self::InvalidLayerSummary { layer } => {
                write!(
                    formatter,
                    "cache update returned incompatible summaries for layer {layer}"
                )
            }
            Self::FiniteCheck(error) => {
                write!(formatter, "cannot read cache update finite check ({error})")
            }
            Self::NonfiniteOutput => {
                formatter.write_str("cache update produced nonfinite logits or summaries")
            }
        }
    }
}

impl Error for PrefillError {}

#[derive(Debug)]
struct CacheModel {
    decoder: Decoder,
    readout: CacheReadout,
    identity: CacheModelIdentity,
    special_ids: SpecialIds,
    tokenizer_bytes: Vec<u8>,
    layout: SummaryLayout,
}

/// An immutable, verified RACE decoder shared by its inference sessions.
///
/// Clones share one live model instance. Opening the same export again creates a new owner.
#[derive(Clone, Debug)]
pub struct VerifiedRaceModel(Arc<CacheModel>);

impl VerifiedRaceModel {
    /// Load and verify a RACE model bundle on plain Flex using the composed readout.
    pub fn load(directory: &Path) -> Result<Self, Box<dyn Error>> {
        Self::load_with_readout(directory, CacheReadout::Composed)
    }

    /// Load a verified bundle on plain Flex using the native FP32 cache readout.
    ///
    /// The selected readout applies to every session on this live model handle.
    #[cfg(feature = "native-flex")]
    pub fn load_native_flex(directory: &Path) -> Result<Self, Box<dyn Error>> {
        Self::load_with_readout(directory, CacheReadout::NativeFlex)
    }

    /// Load a verified bundle for single-request CUDA prefill, append and decode.
    ///
    /// The bundle is verified on Flex before transferring its decoder to the selected
    /// CUDA device. The original bundle digests and run configuration are retained.
    /// A carried one-token step must fit the CUDA workspace and summary limits to load.
    /// CUDA execution and numerical parity are pending device verification.
    #[cfg(feature = "native-cubecl-cuda")]
    pub fn load_cuda(directory: &Path, index: usize) -> Result<Self, Box<dyn Error>> {
        let (mut bundle, layout) = Self::verified_bundle(directory)?;
        bundle
            .decoder
            .check_race_batch_size([1, 1], CacheReadout::Cuda)?;
        bundle.decoder = place_cuda_decoder(bundle.decoder, index)?;
        Ok(Self::from_bundle(bundle, layout, CacheReadout::Cuda))
    }

    /// Load and verify a bundle with the requested readout for all sessions on this handle.
    ///
    /// `Auto` resolves from the build's features before the bundle is opened. The chosen
    /// readout preserves the bundle's attention mode and handles all subsequent requests.
    pub fn load_with_preference(
        directory: &Path,
        preference: CacheReadoutPreference,
    ) -> Result<Self, Box<dyn Error>> {
        #[cfg(feature = "native-flex")]
        let readout = match preference {
            CacheReadoutPreference::Composed => CacheReadout::Composed,
            CacheReadoutPreference::NativeFlex | CacheReadoutPreference::Auto => {
                CacheReadout::NativeFlex
            }
        };
        #[cfg(not(feature = "native-flex"))]
        let readout = match preference {
            CacheReadoutPreference::Composed | CacheReadoutPreference::Auto => {
                CacheReadout::Composed
            }
            CacheReadoutPreference::NativeFlex => {
                return Err(CacheError::NativeFlexUnavailable.into());
            }
        };
        Self::load_with_readout(directory, readout)
    }

    fn load_with_readout(directory: &Path, readout: CacheReadout) -> Result<Self, Box<dyn Error>> {
        let (bundle, layout) = Self::verified_bundle(directory)?;
        Ok(Self::from_bundle(bundle, layout, readout))
    }

    fn verified_bundle(directory: &Path) -> Result<(LoadedModel, SummaryLayout), Box<dyn Error>> {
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
        Ok((bundle, layout))
    }

    fn from_bundle(bundle: LoadedModel, layout: SummaryLayout, readout: CacheReadout) -> Self {
        Self(Arc::new(CacheModel {
            decoder: bundle.decoder,
            readout,
            identity: CacheModelIdentity {
                manifest_sha256: bundle.manifest_sha256,
                config_sha256: bundle.manifest.config.sha256,
                tokenizer_sha256: bundle.manifest.tokenizer.artifact.sha256,
            },
            special_ids: bundle.manifest.tokenizer.special_ids,
            tokenizer_bytes: bundle.tokenizer_bytes,
            layout,
        }))
    }

    /// Verified manifest, configuration and tokenizer digests.
    pub fn identity(&self) -> &CacheModelIdentity {
        &self.0.identity
    }

    pub(crate) fn same_instance(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    pub(crate) fn tokenizer_bytes(&self) -> &[u8] {
        &self.0.tokenizer_bytes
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

    /// Prefill a fresh batch-one session and return FP32 next-token logits `[1,V]`.
    ///
    /// This accepts one unpadded host prompt. The BOS policy uses the verified tokenizer.
    /// The final token count must fit the configured context. A rejected prompt or output
    /// leaves all committed summaries and the position intact.
    pub fn prefill(
        &self,
        session: &mut CacheSession,
        stamp: &AppendStamp,
        tokens: &[u32],
        bos_policy: BosPolicy,
    ) -> Result<Tensor<2>, PrefillError> {
        let bos = self.0.special_ids.bos;
        let prepend = bos_policy == BosPolicy::PrependIfMissing && tokens.first() != Some(&bos);
        let length = tokens
            .len()
            .checked_add(usize::from(prepend))
            .ok_or(PrefillError::Cache(CacheError::PositionOverflow))?;
        let span = self
            .validate_append(session, stamp, length)
            .map_err(PrefillError::Cache)?;
        if span.start != 0 {
            return Err(PrefillError::NonemptySession {
                position: span.start,
            });
        }
        self.run_chunk(session, tokens, span, prepend.then_some(bos))
    }

    /// Append a nonempty, unpadded chunk at the session's committed absolute position.
    ///
    /// Tokens are consumed as supplied. The last row's next-token logits and the new
    /// committed position include this chunk. Each layer starts from its own stored
    /// summaries. Rejected chunks leave the position and all summaries intact.
    pub fn append(
        &self,
        session: &mut CacheSession,
        stamp: &AppendStamp,
        tokens: &[u32],
    ) -> Result<Tensor<2>, PrefillError> {
        let span = self
            .validate_append(session, stamp, tokens.len())
            .map_err(PrefillError::Cache)?;
        self.run_chunk(session, tokens, span, None)
    }

    /// Consume one supplied token at the session's current absolute position.
    ///
    /// The token's key and value enter the prefix before its query reads the cache.
    /// Returned FP32 logits `[1,V]` predict the following token. Callers choose tokens
    /// from the previous logits and decide when to stop, including how to handle EOS.
    pub fn decode_one(
        &self,
        session: &mut CacheSession,
        stamp: &AppendStamp,
        token: u32,
    ) -> Result<Tensor<2>, PrefillError> {
        self.append(session, stamp, &[token])
    }

    /// Append independent, unpadded chunks using one right-padded decoder batch.
    ///
    /// Output slots follow the input order and contain `[1,V]` next-token logits for active
    /// rows. Empty rows still check their stamps and yield `None`. A failure leaves every
    /// session intact. Decoding starts at each session's committed absolute position.
    /// A CUDA handle accepts at most one active row.
    pub fn append_batch(
        &self,
        chunks: &mut [BatchChunk<'_>],
    ) -> Result<Vec<Option<Tensor<2>>>, PrefillError> {
        let mut active = Vec::new();
        for (lane, chunk) in chunks.iter().enumerate() {
            let span = self
                .validate_append(chunk.session, chunk.stamp, chunk.tokens.len())
                .map_err(PrefillError::Cache)?;
            self.check_tokens(chunk.tokens)?;
            if !span.is_empty() {
                active.push((lane, span));
            }
        }
        let mut outputs = vec![None; chunks.len()];
        if let [(lane, span)] = active.as_slice() {
            let chunk = &mut chunks[*lane];
            outputs[*lane] =
                Some(self.run_chunk(chunk.session, chunk.tokens, span.clone(), None)?);
            return Ok(outputs);
        }
        let Some(width) = active.iter().map(|(_, span)| span.len()).max() else {
            return Ok(outputs);
        };
        let batch = active.len();
        let shape = [batch, width];
        let cells = self.check_packed_batch(shape)?;
        let layout = self.layout();

        let mut ids = vec![i64::from(self.0.special_ids.pad); cells];
        let mut validity = vec![false; cells];
        for (row, (lane, span)) in active.iter().enumerate() {
            let valid = row * width..row * width + span.len();
            for (dest, &id) in ids[valid.clone()].iter_mut().zip(chunks[*lane].tokens) {
                *dest = i64::from(id);
            }
            validity[valid].fill(true);
        }
        let device = self.device();
        let input = Tensor::<2, Int>::from_data(TensorData::new(ids, shape), (&device, DType::I64));
        let validity = Tensor::<2, Bool>::from_data(TensorData::new(validity, shape), &device);
        let spans: Vec<_> = active.iter().map(|(_, span)| span.clone()).collect();
        let previous: Vec<_> = (0..layout.layers)
            .map(|layer| {
                let summaries = active
                    .iter()
                    .map(|(lane, _)| &chunks[*lane].session.summaries()[layer]);
                LayerSummary {
                    mass: Tensor::cat(
                        summaries
                            .clone()
                            .map(|summary| summary.mass().clone())
                            .collect(),
                        0,
                    ),
                    weighted_values: Tensor::cat(
                        summaries
                            .map(|summary| summary.weighted_values().clone())
                            .collect(),
                        0,
                    ),
                }
            })
            .collect();

        let mut staged = Vec::with_capacity(layout.layers);
        let logits = self
            .0
            .decoder
            .infer_race_batch(
                input,
                &validity,
                &spans,
                &previous,
                self.0.readout,
                |mass, weighted_values| {
                    staged.push(LayerSummary {
                        mass,
                        weighted_values,
                    });
                },
            )
            .map_err(|error| PrefillError::Model(Box::new(error)))?;
        self.check_chunk_outputs(&logits, &staged, batch, &device)?;

        // Flex select materializes one row, so no committed tensor holds the packed backing.
        let updates: Vec<_> = active
            .into_iter()
            .enumerate()
            .map(|(row, (lane, span))| {
                let index = Tensor::<1, Int>::from_data([row as i64], (&device, DType::I64));
                let layers = staged
                    .iter()
                    .map(|summary| LayerSummary {
                        mass: summary.mass().clone().select(0, index.clone()),
                        weighted_values: summary.weighted_values().clone().select(0, index.clone()),
                    })
                    .collect();
                (lane, span.end, layers, logits.clone().select(0, index))
            })
            .collect();
        for (lane, position, layers, logits) in updates {
            chunks[lane].session.layers = layers;
            chunks[lane].session.position = position;
            outputs[lane] = Some(logits);
        }
        Ok(outputs)
    }

    pub(crate) fn check_packed_batch(&self, shape: [usize; 2]) -> Result<usize, PrefillError> {
        let [batch, width] = shape;
        #[cfg(feature = "native-cubecl-cuda")]
        if matches!(self.0.readout, CacheReadout::Cuda) && batch > 1 {
            return Err(PrefillError::Cache(CacheError::UnsupportedCudaBatch {
                active: batch,
            }));
        }
        self.0
            .decoder
            .check_race_batch_size(shape, self.0.readout)
            .map_err(|error| PrefillError::Model(Box::new(error)))?;
        let cells = batch
            .checked_mul(width)
            .filter(|&cells| cells <= isize::MAX as usize / DType::I64.size())
            .ok_or_else(|| {
                PrefillError::Model(Box::new(ModelError::BufferOverflow("batch token IDs")))
            })?;
        self.layout()
            .logical_bytes
            .checked_mul(batch)
            .filter(|&bytes| bytes <= isize::MAX as usize)
            .ok_or(PrefillError::Cache(CacheError::SummarySize))?;
        Ok(cells)
    }

    pub(crate) fn check_tokens(&self, tokens: &[u32]) -> Result<(), PrefillError> {
        let vocab_size = self.run_config().model.vocab_size;
        let pad = self.0.special_ids.pad;
        for (index, &id) in tokens.iter().enumerate() {
            if id as usize >= vocab_size {
                return Err(PrefillError::TokenOutsideVocabulary {
                    id,
                    index,
                    vocab_size,
                });
            }
            if id == pad {
                return Err(PrefillError::PaddingToken { index });
            }
        }
        Ok(())
    }

    fn run_chunk(
        &self,
        session: &mut CacheSession,
        tokens: &[u32],
        span: Range<usize>,
        prepend: Option<u32>,
    ) -> Result<Tensor<2>, PrefillError> {
        if span.is_empty() {
            return Err(PrefillError::EmptyPrompt);
        }
        self.check_tokens(tokens)?;

        let ids: Vec<i64> = prepend
            .into_iter()
            .chain(tokens.iter().copied())
            .map(i64::from)
            .collect();
        let device = self.device();
        let input = Tensor::<2, Int>::from_data(
            TensorData::new(ids, [1, span.len()]),
            (&device, DType::I64),
        );
        let previous = (span.start != 0).then_some(session.summaries());
        let mut staged = Vec::with_capacity(self.layout().layers);
        let logits = self
            .0
            .decoder
            .infer_chunk(
                input,
                span.start,
                previous,
                self.0.readout,
                |mass, weighted_values| {
                    staged.push(LayerSummary {
                        mass,
                        weighted_values,
                    });
                },
            )
            .map_err(|error| PrefillError::Model(Box::new(error)))?;
        self.check_chunk_outputs(&logits, &staged, 1, &device)?;
        session.layers = staged;
        session.position = span.end;
        Ok(logits)
    }

    fn check_chunk_outputs(
        &self,
        logits: &Tensor<2>,
        staged: &[LayerSummary],
        batch: usize,
        device: &Device,
    ) -> Result<(), PrefillError> {
        let layout = self.layout();
        if !valid_output(logits, [batch, self.run_config().model.vocab_size], device) {
            return Err(PrefillError::InvalidLogits);
        }
        if staged.len() != layout.layers {
            return Err(PrefillError::InvalidSummaryCount {
                expected: layout.layers,
                actual: staged.len(),
            });
        }
        for (layer, summary) in staged.iter().enumerate() {
            if !valid_output(summary.mass(), [batch, layout.heads, layout.slots], device)
                || !valid_output(
                    summary.weighted_values(),
                    [batch, layout.heads, layout.slots, layout.head_dim],
                    device,
                )
            {
                return Err(PrefillError::InvalidLayerSummary { layer });
            }
        }

        // Read one device-reduced flag after checking every output's metadata.
        let finite = staged
            .iter()
            .fold(logits.clone().is_finite().all(), |finite, summary| {
                finite
                    .bool_and(summary.mass().clone().is_finite().all())
                    .bool_and(summary.weighted_values().clone().is_finite().all())
            });
        if !finite
            .try_into_scalar::<bool>()
            .map_err(PrefillError::FiniteCheck)?
        {
            return Err(PrefillError::NonfiniteOutput);
        }
        Ok(())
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

/// A session and its proposed input in a mixed-position batch.
pub struct BatchChunk<'a> {
    pub session: &'a mut CacheSession,
    pub stamp: &'a AppendStamp,
    pub tokens: &'a [u32],
}

fn valid_output<const RANK: usize>(
    tensor: &Tensor<RANK>,
    shape: [usize; RANK],
    device: &Device,
) -> bool {
    let actual_device = tensor.device();
    tensor.rank() == RANK
        && tensor.dims() == shape
        && tensor.dtype() == DType::F32
        && actual_device == *device
        && !actual_device.is_autodiff()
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
    pub(crate) fn model(&self) -> &VerifiedRaceModel {
        &self.model
    }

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

    use burn::module::{Module, ModuleMapper, Param};

    use super::*;
    use crate::{artifact::save_model_bundle, config::PaperBeta, data::sha256};

    pub(super) const TOKENIZER: &[u8] = include_bytes!("../fixtures/tokenizer.json");
    pub(super) const FIXED: AttentionConfig = AttentionConfig::RacePaperRatio {
        semantics_version: 1,
        tables: 2,
        planes_per_table: 2,
        beta: PaperBeta::Fixed {},
    };
    pub(super) const LEARNED: AttentionConfig = AttentionConfig::RacePaperRatio {
        semantics_version: 1,
        tables: 2,
        planes_per_table: 2,
        beta: PaperBeta::Learned {},
    };
    pub(super) const REPO: AttentionConfig = AttentionConfig::RaceRepoBucketMean {
        semantics_version: 1,
        tables: 2,
        planes_per_table: 2,
    };

    pub(super) struct Scratch(pub(super) PathBuf);

    impl Scratch {
        pub(super) fn create() -> Self {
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
        let source = fixture_decoder(attention, max_positions);
        save_model_bundle(path, &source, TOKENIZER).unwrap();
    }

    pub(super) fn fixture_decoder(attention: AttentionConfig, max_positions: usize) -> Decoder {
        let config = fixture_config(attention, max_positions);
        let device = Device::flex();
        #[cfg(feature = "autodiff")]
        let device = device.autodiff();
        Decoder::init(&config, &device, 46, 91).unwrap()
    }

    pub(super) fn fixture_config(attention: AttentionConfig, max_positions: usize) -> RunConfig {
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
        config
    }

    fn export_tight_cache_fixture(path: &Path) {
        let mut config = fixture_config(FIXED, 8);
        config.execution.reference_budget_bytes = Some(11_592);
        let source = Decoder::init(&config, &Device::flex(), 46, 91).unwrap();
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
        for preference in [
            CacheReadoutPreference::Composed,
            CacheReadoutPreference::Auto,
        ] {
            let error = VerifiedRaceModel::load_with_preference(&path, preference).unwrap_err();
            assert!(matches!(
                error.downcast_ref::<CacheError>(),
                Some(CacheError::UnsupportedAttention)
            ));
        }

        assert!(SummaryLayout::checked(2, 2, 2, usize::BITS as usize, 2).is_none());
        assert!(SummaryLayout::checked(2, 2, usize::MAX, 2, 2).is_none());
        assert!(SummaryLayout::checked(2, 2, 2, 2, usize::MAX).is_none());
        assert!(SummaryLayout::checked(usize::MAX, 2, 2, 2, 2).is_none());
        assert!(SummaryLayout::checked(1, 1, 1, 1, isize::MAX as usize / 8).is_none());
    }

    pub(super) fn fp32<const RANK: usize>(tensor: &Tensor<RANK>) -> Vec<f32> {
        tensor.to_data().try_to_vec::<f32>().unwrap()
    }

    fn assert_close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (actual - expected).abs() <= 2e-5,
                "element {index}: {actual} versus {expected}"
            );
        }
    }

    fn states(session: &CacheSession) -> Vec<(Vec<f32>, Vec<f32>)> {
        session
            .summaries()
            .iter()
            .map(|state| (fp32(state.mass()), fp32(state.weighted_values())))
            .collect()
    }

    #[test]
    fn prefill_matches_full_logits_and_every_masked_prefix_summary() {
        let scratch = Scratch::create();
        let prompt = [1, 14, 29, 8, 41];
        for (index, attention) in [FIXED, LEARNED, REPO].into_iter().enumerate() {
            let path = scratch.0.join(index.to_string());
            export(&path, attention, 8);
            let model = VerifiedRaceModel::load(&path).unwrap();
            let device = model.device();
            let mut session = model.open_session(SessionId(5)).unwrap();
            let stamp = session.stamp();
            let next = model
                .prefill(&mut session, &stamp, &prompt, BosPolicy::AsProvided)
                .unwrap();
            assert_eq!(next.dims(), [1, 64]);
            assert_eq!(next.dtype(), DType::F32);
            assert_eq!(session.position(), prompt.len());
            assert_eq!(model.layout().logical_bytes, 384);

            let full_input = Tensor::from_data([prompt.map(i64::from)], (&device, DType::I64));
            let full = model
                .0
                .decoder
                .forward(full_input, None, 0)
                .unwrap()
                .slice([0..1, 4..5]);
            let padded = Tensor::from_data([[1i64, 14, 29, 8, 41, 0, 0]], (&device, DType::I64));
            let validity =
                Tensor::from_data([[true, true, true, true, true, false, false]], &device);
            let padded_logits = model
                .0
                .decoder
                .forward(padded.clone(), Some(&validity), 0)
                .unwrap()
                .slice([0..1, 4..5]);
            let actual_logits = fp32(&next);
            assert_close(&actual_logits, &fp32(&full));
            assert_close(&actual_logits, &fp32(&padded_logits));

            let mut expected = Vec::new();
            model
                .0
                .decoder
                .masked_prefix_summaries(padded, &validity, |mass, weighted| {
                    expected.push((fp32(&mass), fp32(&weighted)));
                })
                .unwrap();
            let actual = states(&session);
            assert_eq!(actual.len(), expected.len());
            assert_eq!(actual.len(), 2);
            assert_ne!(
                expected[0].0, expected[1].0,
                "layer masses must distinguish ordering"
            );
            assert_ne!(
                expected[0].1, expected[1].1,
                "layer values must distinguish ordering"
            );
            for ((mass, weighted), (expected_mass, expected_weighted)) in
                actual.iter().zip(&expected)
            {
                assert_close(mass, expected_mass);
                assert_close(weighted, expected_weighted);
                for table in mass.as_chunks::<4>().0 {
                    assert_close(&[table.iter().sum()], &[5.0]);
                }
            }

            session.reset().unwrap();
            let stamp = session.stamp();
            let replay = model
                .prefill(&mut session, &stamp, &prompt, BosPolicy::AsProvided)
                .unwrap();
            assert_eq!(actual_logits, fp32(&replay));
            assert_eq!(actual, states(&session));
            assert_eq!(session.position(), prompt.len());
        }
    }

    #[test]
    fn prefill_uses_verified_bos_and_pad_ids_and_bounds_committed_length() {
        let scratch = Scratch::create();
        let path = scratch.0.join("custom-tokens");
        let mut tokenizer: serde_json::Value = serde_json::from_slice(TOKENIZER).unwrap();
        tokenizer["special_ids"] = serde_json::json!({"pad": 9, "bos": 11, "eos": 12});
        save_model_bundle(
            &path,
            &fixture_decoder(FIXED, 4),
            &serde_json::to_vec(&tokenizer).unwrap(),
        )
        .unwrap();
        let model = VerifiedRaceModel::load(&path).unwrap();
        let mut session = model.open_session(SessionId(1)).unwrap();
        let stamp = session.stamp();
        let initial = states(&session);

        assert!(matches!(
            model.prefill(&mut session, &stamp, &[], BosPolicy::AsProvided),
            Err(PrefillError::EmptyPrompt)
        ));
        assert!(matches!(
            model.prefill(&mut session, &stamp, &[0, 9], BosPolicy::AsProvided),
            Err(PrefillError::PaddingToken { index: 1 })
        ));
        assert!(matches!(
            model.prefill(&mut session, &stamp, &[64], BosPolicy::AsProvided),
            Err(PrefillError::TokenOutsideVocabulary {
                id: 64,
                index: 0,
                vocab_size: 64
            })
        ));
        assert!(matches!(
            model.prefill(
                &mut session,
                &stamp,
                &[0, 1, 2, 3],
                BosPolicy::PrependIfMissing
            ),
            Err(PrefillError::Cache(CacheError::PositionLimit {
                end: 5,
                limit: 4
            }))
        ));
        assert_eq!(session.position(), 0);
        assert_eq!(states(&session), initial);

        let bos_only = model
            .prefill(&mut session, &stamp, &[], BosPolicy::PrependIfMissing)
            .unwrap();
        assert_eq!(session.position(), 1);
        session.reset().unwrap();
        let stamp = session.stamp();
        let explicit_bos = model
            .prefill(&mut session, &stamp, &[11], BosPolicy::AsProvided)
            .unwrap();
        assert_eq!(fp32(&bos_only), fp32(&explicit_bos));
        session.reset().unwrap();

        let stamp = session.stamp();
        let existing = model
            .prefill(
                &mut session,
                &stamp,
                &[11, 0, 1, 12],
                BosPolicy::PrependIfMissing,
            )
            .unwrap();
        assert_eq!(session.position(), 4);
        let expected = states(&session);
        session.reset().unwrap();
        let stamp = session.stamp();
        let inserted = model
            .prefill(
                &mut session,
                &stamp,
                &[0, 1, 12],
                BosPolicy::PrependIfMissing,
            )
            .unwrap();
        assert_eq!(fp32(&inserted), fp32(&existing));
        assert_eq!(states(&session), expected);
        assert_eq!(session.position(), 4);
    }

    #[test]
    fn prefill_does_not_change_state_on_wrong_or_overlapping_session() {
        let scratch = Scratch::create();
        let path = scratch.0.join("model");
        export(&path, FIXED, 8);
        let model = VerifiedRaceModel::load(&path).unwrap();
        let other = VerifiedRaceModel::load(&path).unwrap();
        let mut session = model.open_session(SessionId(7)).unwrap();
        let sibling = model.open_session(SessionId(7)).unwrap();
        let stamp = session.stamp();
        let initial = states(&session);

        assert!(matches!(
            other.prefill(&mut session, &stamp, &[3], BosPolicy::AsProvided),
            Err(PrefillError::Cache(CacheError::WrongModel))
        ));
        assert!(matches!(
            model.prefill(&mut session, &sibling.stamp(), &[3], BosPolicy::AsProvided),
            Err(PrefillError::Cache(CacheError::WrongSession))
        ));
        assert_eq!(session.position(), 0);
        assert_eq!(states(&session), initial);

        model
            .prefill(&mut session, &stamp, &[3, 4], BosPolicy::AsProvided)
            .unwrap();
        let committed = states(&session);
        assert_ne!(committed, initial);
        let current = session.stamp();
        assert!(matches!(
            model.prefill(&mut session, &stamp, &[4], BosPolicy::AsProvided),
            Err(PrefillError::Cache(CacheError::StalePosition))
        ));
        assert!(matches!(
            model.prefill(&mut session, &current, &[4], BosPolicy::AsProvided),
            Err(PrefillError::NonemptySession { position: 2 })
        ));
        assert_eq!(session.position(), 2);
        assert_eq!(states(&session), committed);

        session.reset().unwrap();
        assert!(matches!(
            model.prefill(&mut session, &stamp, &[3], BosPolicy::AsProvided),
            Err(PrefillError::Cache(CacheError::StaleGeneration))
        ));
        assert_eq!(session.position(), 0);
        assert_eq!(states(&session), initial);
    }

    #[test]
    fn prefill_rejects_nonfinite_outputs_before_commit() {
        struct PoisonVocabulary;
        impl ModuleMapper for PoisonVocabulary {
            fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
                if param.lazy_shape().as_slice() == [4, 64] {
                    return param.map(|weight| {
                        Tensor::full(weight.shape(), f32::NAN, (&weight.device(), DType::F32))
                    });
                }
                param
            }
        }

        let scratch = Scratch::create();
        let path = scratch.0.join("nonfinite");
        let source = fixture_decoder(FIXED, 8).map(&mut PoisonVocabulary);
        save_model_bundle(&path, &source, TOKENIZER).unwrap();
        let model = VerifiedRaceModel::load(&path).unwrap();
        let mut session = model.open_session(SessionId(1)).unwrap();
        let stamp = session.stamp();
        let initial = states(&session);
        assert!(matches!(
            model.prefill(&mut session, &stamp, &[3, 4], BosPolicy::AsProvided),
            Err(PrefillError::NonfiniteOutput)
        ));
        assert_eq!(session.position(), 0);
        assert_eq!(states(&session), initial);

        let device = model.device();
        let finite_logits = Tensor::zeros([1, 64], (&device, DType::F32));
        let mut bad_states = model.zero_layers().unwrap();
        bad_states[1].weighted_values =
            Tensor::full([1, 2, 8, 2], f32::INFINITY, (&device, DType::F32));
        assert!(matches!(
            model.check_chunk_outputs(&finite_logits, &bad_states, 1, &device),
            Err(PrefillError::NonfiniteOutput)
        ));
    }

    fn max_abs_difference(actual: &[f32], expected: &[f32]) -> f32 {
        assert_eq!(actual.len(), expected.len());
        actual
            .iter()
            .zip(expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max)
    }

    pub(super) struct SetTheta;

    impl ModuleMapper for SetTheta {
        fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
            if param.lazy_shape().as_slice() == [1] {
                return param.map(|weight| {
                    Tensor::full(weight.shape(), 1.25, (&weight.device(), DType::F32))
                });
            }
            param
        }
    }

    #[test]
    fn chunked_append_matches_every_one_shot_boundary_at_absolute_positions() {
        let scratch = Scratch::create();
        let prompt = [14u32, 29, 8, 41, 5, 16];
        for (index, attention) in [FIXED, LEARNED, REPO].into_iter().enumerate() {
            let path = scratch.0.join(index.to_string());
            let source = fixture_decoder(attention, 8).map(&mut SetTheta);
            save_model_bundle(&path, &source, TOKENIZER).unwrap();
            let model = VerifiedRaceModel::load(&path).unwrap();
            let mut chunked = model.open_session(SessionId(1)).unwrap();
            let mut maxima = [0.0f32; 3];
            for boundary in [2, 5, 6] {
                let start = chunked.position();
                let tokens = &prompt[start..boundary];
                let mut wrong_offset = Vec::new();
                if start == 2 {
                    let ids: Vec<i64> = tokens.iter().copied().map(i64::from).collect();
                    let device = model.device();
                    let input = Tensor::from_data(
                        TensorData::new(ids, [1, tokens.len()]),
                        (&device, DType::I64),
                    );
                    // Keep the correct committed states but deliberately rotate the chunk from zero.
                    model
                        .0
                        .decoder
                        .infer_chunk(
                            input,
                            0,
                            Some(chunked.summaries()),
                            model.0.readout,
                            |_, weighted| wrong_offset.push(fp32(&weighted)),
                        )
                        .unwrap();
                }

                let stamp = chunked.stamp();
                let actual = model.append(&mut chunked, &stamp, tokens).unwrap();
                assert_eq!(actual.dims(), [1, 64]);
                assert_eq!(chunked.position(), boundary);
                assert_eq!(model.layout().logical_bytes, 384);
                let mut one_shot = model.open_session(SessionId(2)).unwrap();
                let stamp = one_shot.stamp();
                let expected = model
                    .prefill(
                        &mut one_shot,
                        &stamp,
                        &prompt[..boundary],
                        BosPolicy::AsProvided,
                    )
                    .unwrap();
                maxima[0] = maxima[0].max(max_abs_difference(&fp32(&actual), &fp32(&expected)));
                let actual = states(&chunked);
                let expected = states(&one_shot);
                assert_eq!(actual.len(), expected.len());
                assert_eq!(actual.len(), 2);
                for ((mass, weighted), (expected_mass, expected_weighted)) in
                    actual.iter().zip(&expected)
                {
                    maxima[1] = maxima[1].max(max_abs_difference(mass, expected_mass));
                    maxima[2] = maxima[2].max(max_abs_difference(weighted, expected_weighted));
                }
                if start == 2 {
                    let delta = max_abs_difference(&wrong_offset[1], &expected[1].1);
                    assert!(
                        delta > 1e-3,
                        "layer 2 must distinguish a reset RoPE offset ({delta})"
                    );
                }
            }
            // Chunk scans group FP32 additions differently from a single full-prefix scan.
            eprintln!("{attention:?} append max absolute errors (logits, A, U) {maxima:?}");
            assert!(maxima.iter().all(|&error| error <= 2e-5));
        }
    }

    #[test]
    fn rejected_nonzero_appends_preserve_state_and_can_retry_within_budget() {
        use crate::race::{
            RaceMode, ReferenceInputError, checked_append_dimensions, checked_reference_dimensions,
        };

        let scratch = Scratch::create();
        let path = scratch.0.join("budget");
        let normal = checked_reference_dimensions(
            [1, 2, 10, 2],
            [2, 2, 2],
            Some(RaceMode::PaperRatio),
            false,
            usize::MAX,
        )
        .unwrap();
        assert_eq!(normal.estimated_bytes, 14_424);
        let carried = checked_append_dimensions(
            [1, 2, 9, 2],
            [2, 2, 2],
            RaceMode::PaperRatio,
            false,
            usize::MAX,
        )
        .unwrap();
        assert_eq!(carried.estimated_bytes, 14_736);
        let mut config = fixture_config(FIXED, 10);
        config.execution.reference_budget_bytes = Some(normal.estimated_bytes);
        let source = Decoder::init(&config, &Device::flex(), 46, 91).unwrap();
        save_model_bundle(&path, &source, TOKENIZER).unwrap();
        let model = VerifiedRaceModel::load(&path).unwrap();
        let mut session = model.open_session(SessionId(1)).unwrap();
        let initial = session.stamp();
        model
            .prefill(&mut session, &initial, &[1], BosPolicy::AsProvided)
            .unwrap();
        let stamp = session.stamp();
        let committed = states(&session);
        assert!(matches!(
            model.append(&mut session, &initial, &[3]),
            Err(PrefillError::Cache(CacheError::StalePosition))
        ));
        assert!(matches!(
            model.append(&mut session, &stamp, &[]),
            Err(PrefillError::EmptyPrompt)
        ));
        assert!(matches!(
            model.append(&mut session, &stamp, &[3, 0]),
            Err(PrefillError::PaddingToken { index: 1 })
        ));
        assert!(matches!(
            model.append(&mut session, &stamp, &[3, 64]),
            Err(PrefillError::TokenOutsideVocabulary {
                id: 64,
                index: 1,
                ..
            })
        ));
        assert!(matches!(
            model.append(&mut session, &stamp, &[3; 10]),
            Err(PrefillError::Cache(CacheError::PositionLimit {
                end: 11,
                limit: 10
            }))
        ));
        let Err(PrefillError::Model(error)) = model.append(&mut session, &stamp, &[3; 9]) else {
            panic!("expected the carried-summary logical budget to reject the nine-token chunk");
        };
        assert!(matches!(
            *error,
            ModelError::Reference(ReferenceInputError::BudgetExceeded {
                estimated_bytes: 14_736,
                budget_bytes: 14_424
            })
        ));
        assert_eq!(session.position(), 1);
        assert_eq!(states(&session), committed);
        model.append(&mut session, &stamp, &[3; 8]).unwrap();
        let stamp = session.stamp();
        model.append(&mut session, &stamp, &[3]).unwrap();
        assert_eq!(session.position(), 10);
    }

    pub(super) fn fp32_bits<const RANK: usize>(tensor: &Tensor<RANK>) -> Vec<u32> {
        fp32(tensor).into_iter().map(f32::to_bits).collect()
    }

    pub(super) fn prefilled(model: &VerifiedRaceModel, id: u64, tokens: &[u32]) -> CacheSession {
        let mut session = model.open_session(SessionId(id)).unwrap();
        let stamp = session.stamp();
        model
            .prefill(&mut session, &stamp, tokens, BosPolicy::AsProvided)
            .unwrap();
        session
    }

    fn assert_compact<const RANK: usize>(tensor: &Tensor<RANK>, elements: usize) {
        let native = tensor
            .clone()
            .try_into_primitive::<burn::backend::Flex>()
            .unwrap();
        assert!(native.layout().is_contiguous());
        assert_eq!(native.storage::<f32>().len(), elements);
    }

    fn assert_prefix_parity(
        actual: &CacheSession,
        actual_logits: &Tensor<2>,
        expected: &CacheSession,
        expected_logits: &Tensor<2>,
    ) -> [f32; 3] {
        assert_eq!(actual.position(), expected.position());
        assert_eq!(actual_logits.dims(), expected_logits.dims());
        let actual_logits = fp32(actual_logits);
        let expected_logits = fp32(expected_logits);
        assert_close(&actual_logits, &expected_logits);
        let mut maxima = [
            max_abs_difference(&actual_logits, &expected_logits),
            0.0,
            0.0,
        ];
        let actual = states(actual);
        let expected = states(expected);
        assert_eq!(actual.len(), expected.len());
        for ((mass, weighted), (expected_mass, expected_weighted)) in actual.iter().zip(&expected) {
            assert_close(mass, expected_mass);
            assert_close(weighted, expected_weighted);
            maxima[1] = maxima[1].max(max_abs_difference(mass, expected_mass));
            maxima[2] = maxima[2].max(max_abs_difference(weighted, expected_weighted));
        }
        maxima
    }

    #[cfg(feature = "native-flex")]
    #[test]
    fn native_prefill_and_uneven_chunks_match_composed_at_every_boundary() {
        let scratch = Scratch::create();
        let tokens = [1, 14, 29, 8, 41, 5, 16];
        for (index, attention) in [FIXED, LEARNED, REPO].into_iter().enumerate() {
            let path = scratch.0.join(index.to_string());
            let source = fixture_decoder(attention, 8).map(&mut SetTheta);
            save_model_bundle(&path, &source, TOKENIZER).unwrap();
            let native = VerifiedRaceModel::load_native_flex(&path).unwrap();
            let composed = VerifiedRaceModel::load(&path).unwrap();
            assert_eq!(native.identity(), composed.identity());
            assert_eq!(native.run_config(), composed.run_config());
            assert_eq!(native.layout(), composed.layout());
            assert!(!native.same_instance(&composed));
            let mut native_session = native.open_session(SessionId(1)).unwrap();
            let stamp = native_session.stamp();
            assert!(matches!(
                composed.validate_append(&native_session, &stamp, 1),
                Err(CacheError::WrongModel)
            ));

            let mut maxima = [0.0f32; 3];
            for end in [2, 5, tokens.len()] {
                let start = native_session.position();
                let stamp = native_session.stamp();
                let native_logits = if start == 0 {
                    native.prefill(
                        &mut native_session,
                        &stamp,
                        &tokens[1..end],
                        BosPolicy::PrependIfMissing,
                    )
                } else {
                    native.append(&mut native_session, &stamp, &tokens[start..end])
                }
                .unwrap();
                assert_eq!(native_session.position(), end);
                let mut expected = composed.open_session(SessionId(2)).unwrap();
                let stamp = expected.stamp();
                let expected_logits = composed
                    .prefill(&mut expected, &stamp, &tokens[..end], BosPolicy::AsProvided)
                    .unwrap();
                for (max, error) in maxima.iter_mut().zip(assert_prefix_parity(
                    &native_session,
                    &native_logits,
                    &expected,
                    &expected_logits,
                )) {
                    *max = max.max(error);
                }
                if end == tokens.len() {
                    let mut one_shot = native.open_session(SessionId(3)).unwrap();
                    let stamp = one_shot.stamp();
                    let logits = native
                        .prefill(&mut one_shot, &stamp, &tokens, BosPolicy::PrependIfMissing)
                        .unwrap();
                    for (max, error) in maxima.iter_mut().zip(assert_prefix_parity(
                        &one_shot,
                        &logits,
                        &expected,
                        &expected_logits,
                    )) {
                        *max = max.max(error);
                    }
                }
            }
            eprintln!("{attention:?} native prefill max error [logits, A, U] {maxima:?}");
        }
    }

    #[test]
    fn mixed_offset_batch_matches_standalone_and_preserves_parked_lane() {
        check_mixed_offset_batch(VerifiedRaceModel::load);
    }

    #[cfg(feature = "native-flex")]
    #[test]
    fn native_mixed_offset_batch_matches_composed_and_preserves_parked_lane() {
        check_mixed_offset_batch(VerifiedRaceModel::load_native_flex);
    }

    fn check_mixed_offset_batch(load: impl Fn(&Path) -> Result<VerifiedRaceModel, Box<dyn Error>>) {
        let scratch = Scratch::create();
        let near_prefix = [1, 4, 5, 6, 7, 8, 9];
        let middle_prefix = [1, 14];
        let near_tokens = [10];
        let fresh_tokens = [11, 12, 13];
        let middle_tokens = [29, 41];
        for (index, attention) in [FIXED, LEARNED, REPO].into_iter().enumerate() {
            let path = scratch.0.join(index.to_string());
            let source = fixture_decoder(attention, 8)
                .map(&mut SetTheta)
                .map(&mut PoisonToken(0));
            save_model_bundle(&path, &source, TOKENIZER).unwrap();
            let model = load(&path).unwrap();
            let composed = VerifiedRaceModel::load(&path).unwrap();
            let mut near = prefilled(&model, 1, &near_prefix);
            let mut parked = prefilled(&model, 2, &[2; 8]);
            let mut fresh = model.open_session(SessionId(3)).unwrap();
            let mut middle = prefilled(&model, 4, &middle_prefix);
            let parked_bits = fixture_cache_bits(&parked);
            let (near_stamp, parked_stamp, fresh_stamp, middle_stamp) =
                (near.stamp(), parked.stamp(), fresh.stamp(), middle.stamp());
            let output = model
                .append_batch(&mut [
                    BatchChunk {
                        session: &mut near,
                        stamp: &near_stamp,
                        tokens: &near_tokens,
                    },
                    BatchChunk {
                        session: &mut parked,
                        stamp: &parked_stamp,
                        tokens: &[],
                    },
                    BatchChunk {
                        session: &mut fresh,
                        stamp: &fresh_stamp,
                        tokens: &fresh_tokens,
                    },
                    BatchChunk {
                        session: &mut middle,
                        stamp: &middle_stamp,
                        tokens: &middle_tokens,
                    },
                ])
                .unwrap();
            assert_eq!(output.len(), 4);
            assert!(output[1].is_none());
            assert_eq!(parked.position(), 8);
            assert_eq!(fixture_cache_bits(&parked), parked_bits);
            assert!(
                model
                    .append_batch(&mut [BatchChunk {
                        session: &mut parked,
                        stamp: &parked_stamp,
                        tokens: &[]
                    }])
                    .unwrap()[0]
                    .is_none()
            );
            assert_eq!(fixture_cache_bits(&parked), parked_bits);

            let mut maximum = 0.0f32;
            for (lane, session, prefix, tokens) in [
                (0, &near, &near_prefix[..], &near_tokens[..]),
                (2, &fresh, &[][..], &fresh_tokens[..]),
                (3, &middle, &middle_prefix[..], &middle_tokens[..]),
            ] {
                let mut expected = composed.open_session(SessionId(99)).unwrap();
                let stamp = expected.stamp();
                let reference = composed
                    .prefill(
                        &mut expected,
                        &stamp,
                        &[prefix, tokens].concat(),
                        BosPolicy::AsProvided,
                    )
                    .unwrap();
                let logits = output[lane].as_ref().unwrap();
                assert_eq!(logits.dims(), [1, 64]);
                assert_compact(logits, 64);
                let actual = fp32(logits);
                let reference = fp32(&reference);
                assert_close(&actual, &reference);
                maximum = maximum.max(max_abs_difference(&actual, &reference));
                assert_eq!(session.position(), expected.position());
                fixture_cache_bits(session);
                for (layer, expected) in session.summaries().iter().zip(expected.summaries()) {
                    assert_compact(layer.mass(), 16);
                    assert_compact(layer.weighted_values(), 32);
                    for (actual, reference) in [
                        (fp32(layer.mass()), fp32(expected.mass())),
                        (
                            fp32(layer.weighted_values()),
                            fp32(expected.weighted_values()),
                        ),
                    ] {
                        assert_close(&actual, &reference);
                        maximum = maximum.max(max_abs_difference(&actual, &reference));
                    }
                }
            }
            eprintln!("{attention:?} mixed-offset batch maximum absolute error {maximum:e}");
        }
    }

    #[test]
    fn batch_failures_preserve_all_committed_lanes_and_allow_retry() {
        check_batch_rollback(VerifiedRaceModel::load);
    }

    #[cfg(feature = "native-flex")]
    #[test]
    fn native_batch_failures_preserve_all_committed_lanes_and_allow_retry() {
        check_batch_rollback(VerifiedRaceModel::load_native_flex);
    }

    fn check_batch_rollback(load: impl Fn(&Path) -> Result<VerifiedRaceModel, Box<dyn Error>>) {
        let scratch = Scratch::create();
        let path = scratch.0.join("poison");
        let source = fixture_decoder(FIXED, 8).map(&mut PoisonToken(63));
        save_model_bundle(&path, &source, TOKENIZER).unwrap();
        let model = load(&path).unwrap();
        let mut first = prefilled(&model, 1, &[1, 3]);
        let mut second = model.open_session(SessionId(2)).unwrap();
        let stale = second.stamp();
        model
            .prefill(&mut second, &stale, &[1, 11, 12], BosPolicy::AsProvided)
            .unwrap();
        let first_stamp = first.stamp();
        let second_stamp = second.stamp();
        let first_bits = fixture_cache_bits(&first);
        let second_bits = fixture_cache_bits(&second);
        for (stamp, tokens, reason) in [
            (&stale, &[][..], "stale cache position"),
            (&stale, &[13][..], "stale cache position"),
            (&second_stamp, &[0][..], "contains PAD"),
            (
                &second_stamp,
                &[13, 63][..],
                "nonfinite logits or summaries",
            ),
        ] {
            let error = model
                .append_batch(&mut [
                    BatchChunk {
                        session: &mut first,
                        stamp: &first_stamp,
                        tokens: &[4],
                    },
                    BatchChunk {
                        session: &mut second,
                        stamp,
                        tokens,
                    },
                ])
                .unwrap_err();
            assert!(error.to_string().contains(reason), "{error}");
            assert_eq!((first.position(), second.position()), (2, 3));
            assert_eq!(fixture_cache_bits(&first), first_bits);
            assert_eq!(fixture_cache_bits(&second), second_bits);
        }
        let retry = model
            .append_batch(&mut [
                BatchChunk {
                    session: &mut first,
                    stamp: &first_stamp,
                    tokens: &[4],
                },
                BatchChunk {
                    session: &mut second,
                    stamp: &second_stamp,
                    tokens: &[13, 14],
                },
            ])
            .unwrap();
        assert!(retry.iter().all(Option::is_some));
        assert_eq!((first.position(), second.position()), (3, 5));
        assert_ne!(fixture_cache_bits(&first), first_bits);
        assert_ne!(fixture_cache_bits(&second), second_bits);
    }

    #[test]
    fn readout_preference_selects_the_verified_models_packed_admission() {
        use CacheReadoutPreference::{Auto, Composed, NativeFlex};

        let scratch = Scratch::create();
        let path = scratch.0.join("readout-policy");
        export_tight_cache_fixture(&path);
        let default = VerifiedRaceModel::load(&path).unwrap();
        let composed = VerifiedRaceModel::load_with_preference(&path, Composed).unwrap();
        let auto = VerifiedRaceModel::load_with_preference(&path, Auto).unwrap();
        assert_eq!(default.identity(), auto.identity());
        assert_eq!(composed.identity(), auto.identity());
        assert_eq!(composed.run_config(), auto.run_config());
        assert_eq!(composed.layout(), auto.layout());
        assert!(!default.same_instance(&auto));

        // For this bundle the composed carried batch is over budget at [2, 5],
        // while the native readout's checked buffers fit.
        assert!(default.check_packed_batch([2, 5]).is_err());
        assert!(composed.check_packed_batch([2, 5]).is_err());
        #[cfg(feature = "native-flex")]
        {
            let native = VerifiedRaceModel::load_with_preference(&path, NativeFlex).unwrap();
            assert_eq!(native.identity(), auto.identity());
            assert_eq!(native.run_config(), auto.run_config());
            assert_eq!(native.check_packed_batch([2, 5]).unwrap(), 10);
            assert_eq!(auto.check_packed_batch([2, 5]).unwrap(), 10);
            assert!(auto.check_packed_batch([2, 6]).is_err());
        }
        #[cfg(not(feature = "native-flex"))]
        {
            assert!(auto.check_packed_batch([2, 5]).is_err());
            let missing = scratch.0.join("missing");
            for directory in [&path, &missing] {
                let error =
                    VerifiedRaceModel::load_with_preference(directory, NativeFlex).unwrap_err();
                assert!(matches!(
                    error.downcast_ref::<CacheError>(),
                    Some(CacheError::NativeFlexUnavailable)
                ));
                assert_eq!(
                    error.to_string(),
                    "native Flex cache readout requires the native-flex feature"
                );
            }
        }
    }

    #[test]
    fn packed_batch_budget_uses_rectangular_width_and_omits_empty_lanes() {
        use crate::race::ReferenceInputError;

        let scratch = Scratch::create();
        let path = scratch.0.join("tight-budget");
        export_tight_cache_fixture(&path);
        let model = VerifiedRaceModel::load(&path).unwrap();
        let mut first = prefilled(&model, 1, &[1]);
        let mut second = prefilled(&model, 2, &[1, 11]);
        let mut parked = prefilled(&model, 3, &[2; 8]);
        let stamps = [first.stamp(), second.stamp(), parked.stamp()];
        let first_bits = fixture_cache_bits(&first);
        let second_bits = fixture_cache_bits(&second);
        let parked_bits = fixture_cache_bits(&parked);
        let wide = model.append_batch(&mut [
            BatchChunk {
                session: &mut first,
                stamp: &stamps[0],
                tokens: &[4; 5],
            },
            BatchChunk {
                session: &mut second,
                stamp: &stamps[1],
                tokens: &[13],
            },
            BatchChunk {
                session: &mut parked,
                stamp: &stamps[2],
                tokens: &[],
            },
        ]);
        let Err(PrefillError::Model(error)) = wide else {
            panic!("expected packed batch budget rejection")
        };
        assert!(matches!(
            *error,
            ModelError::Reference(ReferenceInputError::BudgetExceeded {
                estimated_bytes: 16_536,
                budget_bytes: 11_592
            })
        ));
        assert_eq!(
            (first.position(), second.position(), parked.position()),
            (1, 2, 8)
        );
        assert_eq!(fixture_cache_bits(&first), first_bits);
        assert_eq!(fixture_cache_bits(&second), second_bits);
        assert_eq!(fixture_cache_bits(&parked), parked_bits);

        let fitted = model
            .append_batch(&mut [
                BatchChunk {
                    session: &mut first,
                    stamp: &stamps[0],
                    tokens: &[4; 3],
                },
                BatchChunk {
                    session: &mut second,
                    stamp: &stamps[1],
                    tokens: &[13],
                },
                BatchChunk {
                    session: &mut parked,
                    stamp: &stamps[2],
                    tokens: &[],
                },
            ])
            .unwrap();
        assert!(fitted[0].is_some() && fitted[1].is_some() && fitted[2].is_none());
        assert_eq!(
            (first.position(), second.position(), parked.position()),
            (4, 3, 8)
        );
        assert_eq!(fixture_cache_bits(&parked), parked_bits);

        let mut fresh = model.open_session(SessionId(4)).unwrap();
        let fresh_stamp = fresh.stamp();
        let single = model
            .append_batch(&mut [
                BatchChunk {
                    session: &mut fresh,
                    stamp: &fresh_stamp,
                    tokens: &[3; 8],
                },
                BatchChunk {
                    session: &mut parked,
                    stamp: &stamps[2],
                    tokens: &[],
                },
            ])
            .unwrap();
        assert!(single[0].is_some() && single[1].is_none());
        assert_eq!(fresh.position(), 8);
        assert_eq!(fixture_cache_bits(&parked), parked_bits);
    }

    #[cfg(feature = "native-flex")]
    #[test]
    fn native_packed_budget_gates_atomic_retry_and_scheduler_grouping() {
        use crate::{race::ReferenceInputError, scheduler::RequestScheduler};

        let scratch = Scratch::create();
        let path = scratch.0.join("native-budget");
        export_tight_cache_fixture(&path);
        let native = VerifiedRaceModel::load_native_flex(&path).unwrap();
        let composed = VerifiedRaceModel::load(&path).unwrap();

        let Err(PrefillError::Model(error)) = composed.check_packed_batch([2, 5]) else {
            panic!("expected composed packed width to exceed the bundle budget");
        };
        assert!(matches!(
            *error,
            ModelError::Reference(ReferenceInputError::BudgetExceeded {
                estimated_bytes: 16_536,
                budget_bytes: 11_592
            })
        ));
        assert_eq!(native.check_packed_batch([2, 5]).unwrap(), 10);

        let mut first = prefilled(&native, 1, &[1]);
        let mut second = prefilled(&native, 2, &[1, 11]);
        let stamps = [first.stamp(), second.stamp()];
        let first_bits = fixture_cache_bits(&first);
        let second_bits = fixture_cache_bits(&second);
        let mut chunks = [
            BatchChunk {
                session: &mut first,
                stamp: &stamps[0],
                tokens: &[4; 6],
            },
            BatchChunk {
                session: &mut second,
                stamp: &stamps[1],
                tokens: &[13],
            },
        ];
        let Err(PrefillError::Model(error)) = native.append_batch(&mut chunks) else {
            panic!("expected native packed width six to exceed the bundle budget");
        };
        assert!(matches!(
            *error,
            ModelError::Reference(ReferenceInputError::BudgetExceeded {
                estimated_bytes: 11_788,
                budget_bytes: 11_592
            })
        ));
        assert_eq!((first.position(), second.position()), (1, 2));
        assert_eq!(fixture_cache_bits(&first), first_bits);
        assert_eq!(fixture_cache_bits(&second), second_bits);

        let fitted = native
            .append_batch(&mut [
                BatchChunk {
                    session: &mut first,
                    stamp: &stamps[0],
                    tokens: &[4; 5],
                },
                BatchChunk {
                    session: &mut second,
                    stamp: &stamps[1],
                    tokens: &[13],
                },
            ])
            .unwrap();
        for ((actual, logits), tokens) in [&first, &second]
            .into_iter()
            .zip(&fitted)
            .zip([&[1, 4, 4, 4, 4, 4][..], &[1, 11, 13][..]])
        {
            let mut expected = composed.open_session(SessionId(3)).unwrap();
            let stamp = expected.stamp();
            let expected_logits = composed
                .prefill(&mut expected, &stamp, tokens, BosPolicy::AsProvided)
                .unwrap();
            assert_prefix_parity(
                actual,
                logits.as_ref().unwrap(),
                &expected,
                &expected_logits,
            );
        }

        for (model, expected_jobs) in [(native, &[2][..]), (composed, &[1, 1][..])] {
            let mut scheduler = RequestScheduler::new(model, 2, 6).unwrap();
            let first = scheduler.admit(SessionId(1)).unwrap();
            let second = scheduler.admit(SessionId(2)).unwrap();
            scheduler.queue(&first, &[1]).unwrap();
            scheduler.queue(&second, &[1, 11]).unwrap();
            let job = scheduler.start().unwrap().unwrap();
            assert_eq!(job.request_count(), 2);
            assert!(scheduler.finish(&mut job.run()).unwrap().error.is_none());

            scheduler.queue(&first, &[4; 5]).unwrap();
            scheduler.queue(&second, &[13]).unwrap();
            for &expected in expected_jobs {
                let job = scheduler.start().unwrap().unwrap();
                assert_eq!(job.request_count(), expected);
                assert!(scheduler.finish(&mut job.run()).unwrap().error.is_none());
            }
            assert!(scheduler.start().unwrap().is_none());
            assert_eq!(scheduler.position(&first).unwrap(), 6);
            assert_eq!(scheduler.position(&second).unwrap(), 3);
        }
    }

    fn fixture_cache_bits(session: &CacheSession) -> Vec<(Vec<u32>, Vec<u32>)> {
        let device = Device::flex();
        let summaries = session.summaries();
        assert_eq!(summaries.len(), 2);
        let bits: Vec<_> = summaries
            .iter()
            .map(|layer| {
                assert!(valid_output(layer.mass(), [1, 2, 8], &device));
                assert!(valid_output(layer.weighted_values(), [1, 2, 8, 2], &device));
                assert_compact(layer.mass(), 16);
                assert_compact(layer.weighted_values(), 32);
                (fp32_bits(layer.mass()), fp32_bits(layer.weighted_values()))
            })
            .collect();
        let elements = bits
            .iter()
            .map(|(mass, values)| mass.len() + values.len())
            .sum::<usize>();
        assert_eq!(elements * DType::F32.size(), 384);
        bits
    }

    pub(super) struct PoisonToken(pub(super) usize);

    impl ModuleMapper for PoisonToken {
        fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
            if param.lazy_shape().as_slice() == [64, 4] {
                return param.map(|weight| {
                    let poison = Tensor::full([1, 4], f32::NAN, (&weight.device(), DType::F32));
                    weight.slice_assign([self.0..self.0 + 1, 0..4], poison)
                });
            }
            param
        }
    }

    #[test]
    fn verified_cache_preserves_failure_retry_reset_and_sibling_lifecycle() {
        let scratch = Scratch::create();
        let prompt = [1, 3, 8, 11, 23];
        let other_prompt = [1, 15, 19, 7, 12];
        for (limit, prefix_len) in [(8, 2), (13, 5)] {
            let path = scratch.0.join(limit.to_string());
            let source = fixture_decoder(LEARNED, limit)
                .map(&mut SetTheta)
                .map(&mut PoisonToken(63));
            save_model_bundle(&path, &source, TOKENIZER).unwrap();
            let model = VerifiedRaceModel::load(&path).unwrap();
            assert_eq!(model.run_config().model.max_positions, limit);
            assert_eq!(model.layout().logical_bytes, 384);
            let mut session = model.open_session(SessionId(1)).unwrap();
            let mut sibling = model.open_session(session.id()).unwrap();
            assert_eq!(session.id(), sibling.id());
            let empty = session.stamp();
            let initial = fixture_cache_bits(&session);
            assert!(
                initial
                    .iter()
                    .all(|(mass, values)| mass.iter().chain(values).all(|&bits| bits == 0))
            );

            let prefix = &prompt[..prefix_len];
            model
                .prefill(&mut session, &empty, prefix, BosPolicy::AsProvided)
                .unwrap();
            let stamp = session.stamp();
            let committed = fixture_cache_bits(&session);
            let sibling_empty = sibling.stamp();
            model
                .prefill(
                    &mut sibling,
                    &sibling_empty,
                    &other_prompt[..prefix_len],
                    BosPolicy::AsProvided,
                )
                .unwrap();
            let sibling_stamp = sibling.stamp();
            let sibling_committed = fixture_cache_bits(&sibling);
            assert_eq!(session.position(), prefix_len);
            assert_eq!(sibling.position(), prefix_len);
            assert_ne!(committed, sibling_committed);
            assert!(matches!(
                model.decode_one(&mut session, &sibling_stamp, 4),
                Err(PrefillError::Cache(CacheError::WrongSession))
            ));

            // Both IDs fit the vocabulary and span. Token 63 poisons the computed outputs.
            assert_eq!(
                model.validate_append(&session, &stamp, 2).unwrap(),
                prefix_len..prefix_len + 2
            );
            assert!(matches!(
                model.append(&mut session, &stamp, &[4, 63]),
                Err(PrefillError::NonfiniteOutput)
            ));
            assert_eq!(session.position(), prefix_len);
            assert_eq!(fixture_cache_bits(&session), committed);
            assert_eq!(sibling.position(), prefix_len);
            assert_eq!(fixture_cache_bits(&sibling), sibling_committed);

            let suffix = [4, 5];
            let retry = model.append(&mut session, &stamp, &suffix).unwrap();
            let retry_bits = fixture_cache_bits(&session);
            assert_eq!(session.position(), prefix_len + suffix.len());
            assert_ne!(retry_bits, committed);
            let mut one_shot = model.open_session(SessionId(2)).unwrap();
            let one_shot_stamp = one_shot.stamp();
            let expected = model
                .prefill(
                    &mut one_shot,
                    &one_shot_stamp,
                    &[prefix, &suffix].concat(),
                    BosPolicy::AsProvided,
                )
                .unwrap();
            assert_close(&fp32(&retry), &fp32(&expected));
            let actual_layers = states(&session);
            let expected_layers = states(&one_shot);
            assert_eq!(actual_layers.len(), expected_layers.len());
            for ((mass, values), (expected_mass, expected_values)) in
                actual_layers.iter().zip(&expected_layers)
            {
                assert_close(mass, expected_mass);
                assert_close(values, expected_values);
            }

            session.reset().unwrap();
            assert_eq!(session.position(), 0);
            assert_eq!(fixture_cache_bits(&session), initial);
            assert!(matches!(
                model.prefill(&mut session, &empty, prefix, BosPolicy::AsProvided),
                Err(PrefillError::Cache(CacheError::StaleGeneration))
            ));
            assert_eq!(session.position(), 0);
            assert_eq!(fixture_cache_bits(&session), initial);
            assert_eq!(sibling.position(), prefix_len);
            assert_eq!(fixture_cache_bits(&sibling), sibling_committed);

            let fresh = session.stamp();
            model
                .prefill(&mut session, &fresh, prefix, BosPolicy::AsProvided)
                .unwrap();
            assert_eq!(session.position(), sibling.position());
            assert!(matches!(
                model.decode_one(&mut session, &sibling_stamp, 4),
                Err(PrefillError::Cache(CacheError::WrongSession))
            ));
            assert_eq!(session.position(), prefix_len);
            assert_eq!(fixture_cache_bits(&session), committed);
            let fresh = session.stamp();
            let replay = model.append(&mut session, &fresh, &suffix).unwrap();
            assert_eq!(session.position(), prefix_len + suffix.len());
            assert_eq!(fixture_cache_bits(&session), retry_bits);
            assert_eq!(fp32_bits(&replay), fp32_bits(&retry));

            model.decode_one(&mut sibling, &sibling_stamp, 6).unwrap();
            assert_eq!(sibling.position(), prefix_len + 1);
            assert_ne!(fixture_cache_bits(&sibling), sibling_committed);
            assert_eq!(session.position(), prefix_len + suffix.len());
            assert_eq!(fixture_cache_bits(&session), retry_bits);

            let tail = vec![6; limit - session.position()];
            let fresh = session.stamp();
            model.append(&mut session, &fresh, &tail).unwrap();
            assert_eq!(session.position(), limit);
            let at_capacity = fixture_cache_bits(&session);
            assert_ne!(at_capacity, retry_bits);
            let fresh = session.stamp();
            assert!(matches!(
                model.decode_one(&mut session, &fresh, 6),
                Err(PrefillError::Cache(CacheError::PositionLimit { end, limit: maximum }))
                    if end == limit + 1 && maximum == limit
            ));
            assert_eq!(session.position(), limit);
            assert_eq!(fixture_cache_bits(&session), at_capacity);
        }
    }

    #[test]
    fn decode_one_matches_full_forward_and_each_layer_prefix_through_capacity() {
        check_decode_through_capacity(VerifiedRaceModel::load, 5);
    }

    #[cfg(feature = "native-flex")]
    #[test]
    fn native_decode_one_matches_full_forward_and_each_layer_prefix_through_capacity() {
        check_decode_through_capacity(VerifiedRaceModel::load_native_flex, 1);
    }

    #[cfg(feature = "native-flex")]
    #[test]
    fn native_width_one_batch_preserves_mixed_positions_on_failure_and_retry() {
        let scratch = Scratch::create();
        let path = scratch.0.join("native-width-one");
        let source = fixture_decoder(LEARNED, 8)
            .map(&mut SetTheta)
            .map(&mut PoisonToken(63));
        save_model_bundle(&path, &source, TOKENIZER).unwrap();
        let native = VerifiedRaceModel::load_native_flex(&path).unwrap();
        let composed = VerifiedRaceModel::load(&path).unwrap();
        let prefixes: [&[u32]; 2] = [&[1, 14], &[1, 5, 8, 19, 24, 3, 11]];
        let mut short = prefilled(&native, 1, prefixes[0]);
        let mut near_limit = prefilled(&native, 2, prefixes[1]);
        let short_stamp = short.stamp();
        let near_limit_stamp = near_limit.stamp();
        let before = [fixture_cache_bits(&short), fixture_cache_bits(&near_limit)];
        let mut chunks = [
            BatchChunk {
                session: &mut short,
                stamp: &short_stamp,
                tokens: &[4],
            },
            BatchChunk {
                session: &mut near_limit,
                stamp: &near_limit_stamp,
                tokens: &[63],
            },
        ];
        assert!(matches!(
            native.append_batch(&mut chunks),
            Err(PrefillError::NonfiniteOutput)
        ));
        for (lane, chunk) in chunks.iter().enumerate() {
            assert_eq!(chunk.session.position(), prefixes[lane].len());
            assert_eq!(fixture_cache_bits(chunk.session), before[lane]);
        }

        chunks[1].tokens = &[12];
        let logits = native.append_batch(&mut chunks).unwrap();
        assert_eq!(logits.len(), 2);
        let mut maxima = [0.0f32; 3];
        for (lane, (chunk, actual)) in chunks.into_iter().zip(logits).enumerate() {
            let mut expected = composed.open_session(SessionId(3)).unwrap();
            let stamp = expected.stamp();
            let expected_logits = composed
                .prefill(
                    &mut expected,
                    &stamp,
                    &[prefixes[lane], chunk.tokens].concat(),
                    BosPolicy::AsProvided,
                )
                .unwrap();
            let actual = actual.unwrap();
            assert_compact(&actual, 64);
            assert_eq!(chunk.session.position(), prefixes[lane].len() + 1);
            fixture_cache_bits(chunk.session);
            for (max, error) in maxima.iter_mut().zip(assert_prefix_parity(
                chunk.session,
                &actual,
                &expected,
                &expected_logits,
            )) {
                *max = max.max(error);
            }
        }
        eprintln!("native width-one packed decode max absolute errors (logits, A, U) {maxima:?}");
    }

    fn check_decode_through_capacity(
        load: impl Fn(&Path) -> Result<VerifiedRaceModel, Box<dyn Error>>,
        prompt_len: usize,
    ) {
        let scratch = Scratch::create();
        let sequence = [1u32, 14, 29, 8, 41, 5, 2, 16];
        let capacity = sequence.len();
        for (index, attention) in [FIXED, LEARNED, REPO].into_iter().enumerate() {
            let path = scratch.0.join(index.to_string());
            let source = fixture_decoder(attention, capacity)
                .map(&mut SetTheta)
                .map(&mut PoisonToken(63));
            save_model_bundle(&path, &source, TOKENIZER).unwrap();
            let model = load(&path).unwrap();
            let composed = VerifiedRaceModel::load(&path).unwrap();
            let device = model.device();
            let full = Tensor::from_data([sequence.map(i64::from)], (&device, DType::I64));
            let ordinary = fp32(&composed.0.decoder.forward(full, None, 0).unwrap());
            let (rows, trailing) = ordinary.as_chunks::<64>();
            assert_eq!(model.run_config().model.vocab_size, 64);
            assert_eq!(rows.len(), capacity);
            assert!(trailing.is_empty());

            let mut session = model.open_session(SessionId(1)).unwrap();
            fixture_cache_bits(&session);
            let from_empty = session.stamp();
            let next_from_prompt = model
                .prefill(
                    &mut session,
                    &from_empty,
                    &sequence[..prompt_len],
                    BosPolicy::AsProvided,
                )
                .unwrap();
            assert_eq!(session.position(), prompt_len);
            assert_eq!(model.layout().logical_bytes, 384);
            assert_close(&fp32(&next_from_prompt), &rows[prompt_len - 1]);
            let mut maxima = [0.0f32; 3];
            for (position, &token) in sequence.iter().enumerate().skip(prompt_len) {
                let stamp = session.stamp();
                assert_eq!(session.position(), position);
                assert_eq!(
                    model.validate_append(&session, &stamp, 1).unwrap(),
                    position..position + 1
                );
                let mut wrong_offset = Vec::new();
                if position == prompt_len {
                    let before = fixture_cache_bits(&session);
                    assert!(matches!(
                        model.decode_one(&mut session, &from_empty, token),
                        Err(PrefillError::Cache(CacheError::StalePosition))
                    ));
                    assert!(matches!(
                        model.decode_one(&mut session, &stamp, 0),
                        Err(PrefillError::PaddingToken { index: 0 })
                    ));
                    assert!(matches!(
                        model.decode_one(&mut session, &stamp, 64),
                        Err(PrefillError::TokenOutsideVocabulary {
                            id: 64,
                            index: 0,
                            vocab_size: 64
                        })
                    ));
                    assert!(matches!(
                        model.decode_one(&mut session, &stamp, 63),
                        Err(PrefillError::NonfiniteOutput)
                    ));
                    assert_eq!(session.position(), prompt_len);
                    assert_eq!(fixture_cache_bits(&session), before);

                    // Rotate the same first token one position too early while retaining the prompt.
                    let input = Tensor::from_data([[i64::from(token)]], (&device, DType::I64));
                    model
                        .0
                        .decoder
                        .infer_chunk(
                            input,
                            position - 1,
                            Some(session.summaries()),
                            model.0.readout,
                            |_, values| {
                                wrong_offset.push(fp32(&values));
                            },
                        )
                        .unwrap();
                }

                let logits = model.decode_one(&mut session, &stamp, token).unwrap();
                let committed = position + 1;
                assert_eq!(logits.dims(), [1, 64]);
                assert_eq!(logits.dtype(), DType::F32);
                assert_eq!(logits.device(), device);
                assert_eq!(session.position(), committed);
                let actual = fp32(&logits);
                assert_close(&actual, &rows[position]);
                maxima[0] = maxima[0].max(max_abs_difference(&actual, &rows[position]));

                let mut one_shot = composed.open_session(SessionId(2)).unwrap();
                let stamp = one_shot.stamp();
                let expected_logits = composed
                    .prefill(
                        &mut one_shot,
                        &stamp,
                        &sequence[..committed],
                        BosPolicy::AsProvided,
                    )
                    .unwrap();
                for (max, error) in maxima.iter_mut().zip(assert_prefix_parity(
                    &session,
                    &logits,
                    &one_shot,
                    &expected_logits,
                )) {
                    *max = max.max(error);
                }
                for (mass, _) in fixture_cache_bits(&session) {
                    let (tables, trailing) = mass.as_chunks::<4>();
                    assert_eq!(tables.len(), 4);
                    assert!(trailing.is_empty());
                    for table in tables {
                        let sum = table.iter().copied().map(f32::from_bits).sum();
                        assert_close(&[sum], &[committed as f32]);
                    }
                }
                if position == prompt_len {
                    let expected = fp32(one_shot.summaries()[1].weighted_values());
                    let separation = max_abs_difference(&wrong_offset[1], &expected);
                    assert!(
                        separation > 1e-3,
                        "layer 2 must distinguish positions {} and {position} ({separation})",
                        position - 1,
                    );
                    assert!(max_abs_difference(&rows[position - 1], &rows[position]) > 1e-3);
                }
            }
            assert_eq!(session.position(), capacity);
            let full_stamp = session.stamp();
            let before = fixture_cache_bits(&session);
            assert!(matches!(
                model.decode_one(&mut session, &full_stamp, 3),
                Err(PrefillError::Cache(CacheError::PositionLimit {
                    end: 9,
                    limit: 8
                }))
            ));
            assert_eq!(session.position(), capacity);
            assert_eq!(fixture_cache_bits(&session), before);
            eprintln!(
                "{:?} {attention:?} decode max absolute errors (logits, A, U) {maxima:?}",
                model.0.readout,
            );
        }
    }
}
