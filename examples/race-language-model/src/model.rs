//! FP32 decoder with interchangeable exact and RACE attention.

use burn::{
    module::{Module, Param, ParamId},
    nn::{Embedding, Linear, RmsNorm, RmsNormConfig, RotaryEncoding, RotaryEncodingConfig},
    tensor::{
        Bool, DType, Device, Distribution, FloatDType, Int, IntDType, Tensor, TensorData,
        activation::gelu,
        module::{attention, embedding},
        ops::AttentionModuleOptions,
    },
};
use rand::{RngExt, SeedableRng, rngs::StdRng};
use std::{fmt, ops::Range};

#[cfg(feature = "native-rmsnorm")]
mod native_rmsnorm;
#[cfg(feature = "race-quality-experiments")]
pub mod quality_probe;
#[cfg(feature = "tiled-exact-attention")]
mod tiled_exact_attention;
#[cfg(feature = "tinystories-trial")]
pub(crate) mod tinystories_trial;

#[cfg(all(feature = "native-flex", feature = "autodiff"))]
use crate::race::{
    check_native_training_device, check_native_training_validity,
    checked_native_training_dimensions, native_flex_training_context,
};
#[cfg(feature = "native-cubecl-cuda")]
use crate::race::{checked_cuda_forward_dimensions, cubecl_cuda_forward_with_prefix};
#[cfg(feature = "native-flex")]
use crate::race::{checked_native_dimensions, native_flex_forward_with_prefix};
use crate::{
    cache::LayerSummary,
    config::{AttentionConfig, ConfigValidationError, ModelConfig, PaperBeta, RunConfig},
    race::{
        CausalOutput, PrefixInput, RaceMode, ReferenceInputError, ReferenceReadout, causal_forward,
        checked_append_dimensions, checked_reference_dimensions,
    },
};

const RMS_EPSILON: f64 = 1e-5;
const PAPER_THETA_INITIAL: f32 = 0.541_324_85;
const STANDARD_NORMAL: Distribution = Distribution::Normal(0.0, 1.0);

/// RACE readout selected by a verified cache handle.
#[derive(Clone, Copy, Debug)]
pub(crate) enum CacheReadout {
    Composed,
    #[cfg(feature = "native-flex")]
    NativeFlex,
    #[cfg(feature = "native-cubecl-cuda")]
    Cuda,
}

/// Device admitted by a verified Exact cache handle.
#[derive(Clone, Copy, Debug)]
pub(crate) enum ExactCacheDevice {
    Flex,
    #[cfg(feature = "native-cubecl-cuda")]
    Cuda,
}

/// Rows that need the final normalization and vocabulary projection.
#[derive(Clone, Copy)]
pub(crate) enum ExactCacheLogits {
    AllRows,
    LastRow,
}

/// Failure to initialize the decoder or admit a full-sequence forward.
#[derive(Debug)]
pub enum ModelError {
    Config(ConfigValidationError),
    DeviceMismatch(&'static str),
    DeviceDefaults {
        float: FloatDType,
        int: IntDType,
    },
    IndexRange,
    Rank {
        name: &'static str,
        actual: usize,
    },
    EmptyInput,
    TokenDType(DType),
    MaskDType(DType),
    MaskShape {
        expected: [usize; 2],
        actual: [usize; 2],
    },
    Positions {
        start: usize,
        tokens: usize,
        limit: usize,
    },
    BufferOverflow(&'static str),
    Reference(ReferenceInputError),
    #[cfg(all(feature = "native-flex", feature = "autodiff"))]
    NativeTrainingRequiresRace,
    #[cfg(all(feature = "native-flex", feature = "autodiff"))]
    NativeTrainingRequiresAutodiff,
    #[cfg(feature = "tinystories-trial")]
    TrialAttention(String),
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(error) => error.fmt(f),
            Self::DeviceMismatch(name) => write!(f, "{name} must use the decoder's device"),
            Self::DeviceDefaults { float, int } => write!(
                f,
                "decoder requires default FP32 and I32 or I64, got {float:?} and {int:?}"
            ),
            Self::IndexRange => write!(
                f,
                "configured RoPE indices exceed the default integer range"
            ),
            Self::Rank { name, actual } => write!(f, "{name} must have rank 2, got {actual}"),
            Self::EmptyInput => write!(
                f,
                "decoder full forward requires nonempty batch and sequence axes"
            ),
            Self::TokenDType(dtype) => {
                write!(f, "decoder token indices must be I32 or I64, got {dtype:?}")
            }
            Self::MaskDType(dtype) => {
                write!(f, "decoder input validity must be Boolean, got {dtype:?}")
            }
            Self::MaskShape { expected, actual } => write!(
                f,
                "decoder input validity shape {actual:?} differs from token shape {expected:?}"
            ),
            Self::Positions {
                start,
                tokens,
                limit,
            } => write!(
                f,
                "decoder cannot use {tokens} positions starting at {start} with limit {limit}"
            ),
            Self::BufferOverflow(name) => {
                write!(f, "decoder {name} buffer size overflows FP32 storage")
            }
            Self::Reference(error) => error.fmt(f),
            #[cfg(all(feature = "native-flex", feature = "autodiff"))]
            Self::NativeTrainingRequiresRace => {
                f.write_str("native training requires RACE attention")
            }
            #[cfg(all(feature = "native-flex", feature = "autodiff"))]
            Self::NativeTrainingRequiresAutodiff => {
                f.write_str("native training requires a Flex autodiff decoder")
            }
            #[cfg(feature = "tinystories-trial")]
            Self::TrialAttention(error) => f.write_str(error),
        }
    }
}

impl std::error::Error for ModelError {}

/// Shared decoder trunk with an untied vocabulary projection.
#[derive(Module, Debug)]
pub struct Decoder {
    embedding: Embedding,
    rope: DecoderRope,
    layers: Vec<DecoderLayer>,
    final_norm: RmsNorm,
    vocabulary: Linear,
    #[module(skip)]
    config: RunConfig,
}

impl Decoder {
    /// Resolved architecture and attention profile used by this decoder.
    pub fn run_config(&self) -> &RunConfig {
        &self.config
    }

    pub(crate) fn model_config(&self) -> &ModelConfig {
        &self.config.model
    }

    /// Device hosting the decoder and its rotary frequencies.
    pub fn device(&self) -> Device {
        #[cfg(not(feature = "direct-rope"))]
        {
            self.rope.freq_complex.device()
        }
        #[cfg(feature = "direct-rope")]
        {
            self.rope.cosine.device()
        }
    }

    /// Evaluate shared projections on a calibration input without running the attention context.
    pub(crate) fn transfer_projections(
        &self,
        layer: usize,
        input: Tensor<3>,
        start: usize,
    ) -> Result<[TensorData; 4], burn::tensor::TensorReadError> {
        let layer = &self.layers[layer];
        let qkv = layer.project_qkv(
            apply_rms_norm(&layer.attention_norm, input.clone()),
            &self.rope,
            self.config.model.heads,
            RotaryPositions::Uniform(start),
        );
        Ok([
            qkv.query.try_into_data()?,
            qkv.key.try_into_data()?,
            qkv.value.try_into_data()?,
            layer.output.forward(input).try_into_data()?,
        ])
    }

    /// Build the configured Flex decoder with separate seeds for trainable weights and planes.
    ///
    /// The common weights are independent of the attention profile and of when each lazy
    /// parameter is first used. Each RACE layer draws its own frozen Gaussian planes.
    pub fn init(
        config: &RunConfig,
        device: &Device,
        weight_seed: u64,
        plane_seed: u64,
    ) -> Result<Self, ModelError> {
        config.validate().map_err(ModelError::Config)?;
        check_model_device(device, &config.model)?;
        let model = &config.model;
        check_buffer(
            "rotary frequencies",
            [model.max_positions, model.rotary_dim, 2],
        )?;
        let mut weights = StdRng::seed_from_u64(weight_seed);
        let mut planes = StdRng::seed_from_u64(plane_seed);
        let embedding = Embedding {
            weight: seeded_parameter(
                [model.vocab_size, model.width],
                STANDARD_NORMAL,
                weights.random(),
                true,
                device,
            ),
        };
        let rope = RotaryEncodingConfig::new(model.max_positions, model.rotary_dim)
            .with_theta(model.rotary_base)
            .init(device);
        #[cfg(feature = "direct-rope")]
        let rope = DecoderRope::from_burn(rope);
        let layers = (0..model.layers)
            .map(|_| DecoderLayer::init(config, device, &mut weights, &mut planes))
            .collect();
        Ok(Self {
            embedding,
            rope,
            layers,
            final_norm: rms_norm(model.width, device),
            vocabulary: seeded_linear(model.width, model.vocab_size, &mut weights, device),
            config: config.clone(),
        })
    }

    /// Run a full, causal forward on token indices `[B,T]` and return FP32 logits `[B,T,V]`.
    ///
    /// All token IDs, including padded IDs, must be in `0..vocab_size`. Use a checked
    /// [`TokenBatcher`](crate::batch::TokenBatcher) configured with this decoder's vocabulary
    /// size. Token values stay on the device. An optional true-valid mask `[B,T]` gates both
    /// query and key positions. Invalid logits are exactly zero.
    /// `start_position` is an absolute RoPE offset and each input stream starts with an empty
    /// attention history. All columns occupy positions, including masked columns.
    ///
    /// # Panics
    ///
    /// May panic during embedding lookup if raw token IDs fall outside the decoder vocabulary.
    pub fn forward(
        &self,
        tokens: Tensor<2, Int>,
        validity: Option<&Tensor<2, Bool>>,
        start_position: usize,
    ) -> Result<Tensor<3>, ModelError> {
        let (hidden, visibility) = self.encode_hidden(
            tokens,
            validity,
            start_position,
            None,
            CacheReadout::Composed,
            |_, _| {},
        )?;
        Ok(visibility.zero_rows(self.project_logits(hidden)))
    }

    /// Return normalized decoder activations and the untied head for the bounded training loss.
    #[cfg(feature = "chunked-vocab-loss")]
    pub(crate) fn training_vocabulary(
        &self,
        tokens: Tensor<2, Int>,
        validity: &Tensor<2, Bool>,
    ) -> Result<(Tensor<3>, Tensor<2>), ModelError> {
        let (hidden, _) = self.encode_hidden(
            tokens,
            Some(validity),
            0,
            None,
            CacheReadout::Composed,
            |_, _| {},
        )?;
        Ok((
            apply_rms_norm(&self.final_norm, hidden),
            self.vocabulary.weight.val(),
        ))
    }

    /// Run a full RACE decoder forward using the native Flex training context.
    ///
    /// Token IDs, visibility, absolute positions, and logits follow [`Self::forward`]. The
    /// decoder must use FP32 Flex autodiff with Burn gradient checkpointing disabled. The
    /// configured budget applies to the native training workspace for each layer.
    ///
    /// # Panics
    ///
    /// May panic during embedding lookup if raw token IDs fall outside the decoder vocabulary.
    #[cfg(all(feature = "native-flex", feature = "autodiff"))]
    pub fn forward_native_training(
        &self,
        tokens: Tensor<2, Int>,
        validity: Option<&Tensor<2, Bool>>,
        start_position: usize,
    ) -> Result<Tensor<3>, ModelError> {
        let qkv = self.check_forward(&tokens, validity, start_position)?;
        let device = self.device();
        if !device.is_autodiff() {
            return Err(ModelError::NativeTrainingRequiresAutodiff);
        }
        check_native_training_device("decoder", device).map_err(ModelError::Reference)?;
        check_native_training_device("token indices", tokens.device())
            .map_err(ModelError::Reference)?;
        if let Some(mask) = validity {
            check_native_training_validity(mask).map_err(ModelError::Reference)?;
        }
        let race = self.layers[0]
            .attention
            .race_parameters()
            .ok_or(ModelError::NativeTrainingRequiresRace)?;
        checked_native_training_dimensions(
            qkv,
            race.planes.lazy_shape().dims(),
            race.theta.is_some(),
            validity.is_some(),
            race.budget,
        )
        .map_err(ModelError::Reference)?;

        let visibility = Visibility::new(validity, false);
        let hidden = self.encode_layers(
            tokens,
            RotaryPositions::Uniform(start_position),
            &visibility,
            |_, attention, ProjectedQkv { query, key, value }| {
                attention
                    .race_parameters()
                    .ok_or(ModelError::NativeTrainingRequiresRace)?
                    .with_readout(|planes, readout, budget| {
                        native_flex_training_context(
                            [query, key, value],
                            planes,
                            visibility.valid,
                            readout,
                            budget,
                        )
                    })
            },
        )?;
        Ok(visibility.zero_rows(self.project_logits(hidden)))
    }

    /// Run an unpadded batch-one RACE chunk, retaining only the final summaries.
    /// The sealed cache caller supplies checked token IDs and geometry.
    pub(crate) fn infer_chunk(
        &self,
        tokens: Tensor<2, Int>,
        start: usize,
        previous: Option<&[LayerSummary]>,
        readout: CacheReadout,
        capture: impl FnMut(Tensor<3>, Tensor<4>),
    ) -> Result<Tensor<2>, ModelError> {
        let (hidden, _) = self.encode_hidden(tokens, None, start, previous, readout, capture)?;
        let [_, length, _] = hidden.dims();
        let last = hidden.slice([0..1, length - 1..length]);
        Ok(self.project_logits(last).squeeze_dim(1))
    }

    /// Check the packed geometry and the selected readout's budget before packing.
    pub(crate) fn check_race_batch_size(
        &self,
        shape: [usize; 2],
        readout: CacheReadout,
    ) -> Result<(), ModelError> {
        self.layers[0].attention.check_size(
            self.check_activation_buffers(shape)?,
            readout,
            true,
            true,
        )
    }

    /// Run one traversal over admitted right-padded active rows and their packed summaries.
    pub(crate) fn infer_race_batch(
        &self,
        tokens: Tensor<2, Int>,
        validity: &Tensor<2, Bool>,
        spans: &[Range<usize>],
        previous: &[LayerSummary],
        readout: CacheReadout,
        capture: impl FnMut(Tensor<3>, Tensor<4>),
    ) -> Result<Tensor<2>, ModelError> {
        let visibility = Visibility::new(Some(validity), false);
        let hidden = self.encode_with_summaries(
            tokens,
            RotaryPositions::PerRow(spans),
            &visibility,
            Some(previous),
            readout,
            capture,
        )?;
        let [batch, _, width] = hidden.dims();
        let last: Vec<i64> = spans.iter().map(|span| (span.len() - 1) as i64).collect();
        let indices = Tensor::<3, Int>::from_data(
            TensorData::new(last, [batch, 1, 1]),
            (&hidden.device(), DType::I64),
        );
        let last_hidden = hidden.gather(1, indices.expand([batch, 1, width]));
        Ok(self.project_logits(last_hidden).squeeze_dim(1))
    }

    /// Return the selected logits of a verified Exact cache chunk after the caller supplies attention.
    /// The cache session supplies admitted batch-one tokens and owns its staged K/V writes.
    pub(crate) fn infer_exact_chunk(
        &self,
        tokens: Tensor<2, Int>,
        start: usize,
        execution: ExactCacheDevice,
        projection: ExactCacheLogits,
        mut context: impl FnMut(usize, [Tensor<4>; 3], f64) -> Tensor<4>,
    ) -> Result<Tensor<3>, ModelError> {
        let model = &self.config.model;
        let qkv = match execution {
            ExactCacheDevice::Flex => self.check_forward(&tokens, None, start)?,
            #[cfg(feature = "native-cubecl-cuda")]
            ExactCacheDevice::Cuda => {
                let device = self.device();
                check_cuda_model_device(&device, model)?;
                self.check_forward_inputs(&tokens, None, start, &device)?
            }
        };
        self.layers[0]
            .attention
            .check_size(qkv, CacheReadout::Composed, false, false)?;
        let [batch, _, length, _] = qkv;
        check_buffer(
            "cached exact attention scores",
            [batch, model.heads, length, model.max_positions],
        )?;
        let visibility = Visibility::new(None, true);
        let scale = exact_attention_scale(model.head_dim);
        let hidden = self.encode_layers(
            tokens,
            RotaryPositions::Uniform(start),
            &visibility,
            |index, _, projected| {
                let ProjectedQkv { query, key, value } = projected;
                Ok(context(index, [query, key, value], scale))
            },
        )?;
        let projected = match projection {
            ExactCacheLogits::AllRows => hidden,
            ExactCacheLogits::LastRow => hidden.slice([0..batch, length - 1..length]),
        };
        Ok(self.project_logits(projected))
    }

    #[cfg(test)]
    pub(crate) fn masked_prefix_summaries(
        &self,
        tokens: Tensor<2, Int>,
        validity: &Tensor<2, Bool>,
        capture: impl FnMut(Tensor<3>, Tensor<4>),
    ) -> Result<(), ModelError> {
        self.encode_hidden(
            tokens,
            Some(validity),
            0,
            None,
            CacheReadout::Composed,
            capture,
        )?;
        Ok(())
    }

    fn project_logits(&self, hidden: Tensor<3>) -> Tensor<3> {
        self.vocabulary
            .forward(apply_rms_norm(&self.final_norm, hidden))
    }

    fn encode_hidden<'a>(
        &self,
        tokens: Tensor<2, Int>,
        validity: Option<&'a Tensor<2, Bool>>,
        start_position: usize,
        previous: Option<&[LayerSummary]>,
        readout: CacheReadout,
        capture: impl FnMut(Tensor<3>, Tensor<4>),
    ) -> Result<(Tensor<3>, Visibility<'a>), ModelError> {
        let strategy = &self.layers[0].attention;
        let qkv = match readout {
            #[cfg(feature = "native-cubecl-cuda")]
            CacheReadout::Cuda => {
                let device = self.device();
                check_cuda_model_device(&device, self.model_config())?;
                self.check_forward_inputs(&tokens, validity, start_position, &device)?
            }
            _ => self.check_forward(&tokens, validity, start_position)?,
        };
        strategy.check_size(qkv, readout, validity.is_some(), previous.is_some())?;
        let visibility =
            Visibility::new(validity, matches!(strategy, LayerAttention::Exact { .. }));
        let hidden = self.encode_with_summaries(
            tokens,
            RotaryPositions::Uniform(start_position),
            &visibility,
            previous,
            readout,
            capture,
        )?;
        Ok((hidden, visibility))
    }

    fn encode_with_summaries(
        &self,
        tokens: Tensor<2, Int>,
        positions: RotaryPositions<'_>,
        visibility: &Visibility<'_>,
        previous: Option<&[LayerSummary]>,
        readout: CacheReadout,
        mut capture: impl FnMut(Tensor<3>, Tensor<4>),
    ) -> Result<Tensor<3>, ModelError> {
        self.encode_layers(
            tokens,
            positions,
            visibility,
            |index, attention, projected| {
                let committed = previous.map(|summaries| PrefixInput {
                    mass: summaries[index].mass(),
                    weighted_values: summaries[index].weighted_values(),
                });
                attention.context(projected, visibility, committed, readout, &mut capture)
            },
        )
    }

    fn encode_layers(
        &self,
        tokens: Tensor<2, Int>,
        positions: RotaryPositions<'_>,
        visibility: &Visibility<'_>,
        mut context: impl FnMut(usize, &LayerAttention, ProjectedQkv) -> Result<Tensor<4>, ModelError>,
    ) -> Result<Tensor<3>, ModelError> {
        // The embedding module's profiling bounds may read back token IDs. Keep this path
        // device-only even when a compute observer is configured.
        let mut hidden = visibility.zero_rows(embedding(self.embedding.weight.val(), tokens));
        for (index, layer) in self.layers.iter().enumerate() {
            let projected = layer.project_qkv(
                apply_rms_norm(&layer.attention_norm, hidden.clone()),
                &self.rope,
                self.config.model.heads,
                positions,
            );
            let context = context(index, &layer.attention, projected)?;
            hidden = layer.apply_context(hidden, context, visibility);
        }
        Ok(hidden)
    }

    fn check_forward(
        &self,
        tokens: &Tensor<2, Int>,
        validity: Option<&Tensor<2, Bool>>,
        start: usize,
    ) -> Result<[usize; 4], ModelError> {
        let device = self.device();
        check_model_device(&device, self.model_config())?;
        self.check_forward_inputs(tokens, validity, start, &device)
    }

    fn check_forward_inputs(
        &self,
        tokens: &Tensor<2, Int>,
        validity: Option<&Tensor<2, Bool>>,
        start: usize,
        device: &Device,
    ) -> Result<[usize; 4], ModelError> {
        let model = self.model_config();
        if tokens.rank() != 2 {
            return Err(ModelError::Rank {
                name: "token indices",
                actual: tokens.rank(),
            });
        }
        if tokens.device() != *device {
            return Err(ModelError::DeviceMismatch("token indices"));
        }
        if !matches!(tokens.dtype(), DType::I32 | DType::I64) {
            return Err(ModelError::TokenDType(tokens.dtype()));
        }
        let [batch, length] = tokens.dims();
        if batch == 0 || length == 0 {
            return Err(ModelError::EmptyInput);
        }
        if let Some(mask) = validity {
            if mask.rank() != 2 {
                return Err(ModelError::Rank {
                    name: "input validity",
                    actual: mask.rank(),
                });
            }
            if mask.device() != *device {
                return Err(ModelError::DeviceMismatch("input validity"));
            }
            if !mask.dtype().is_bool() {
                return Err(ModelError::MaskDType(mask.dtype()));
            }
            if mask.dims() != [batch, length] {
                return Err(ModelError::MaskShape {
                    expected: [batch, length],
                    actual: mask.dims(),
                });
            }
        }
        if start
            .checked_add(length)
            .is_none_or(|end| end > model.max_positions)
        {
            return Err(ModelError::Positions {
                start,
                tokens: length,
                limit: model.max_positions,
            });
        }
        self.check_activation_buffers([batch, length])
    }

    fn check_activation_buffers(
        &self,
        [batch, length]: [usize; 2],
    ) -> Result<[usize; 4], ModelError> {
        let model = &self.config.model;
        check_buffer("rotary activations", [batch, length, model.width, 2])?;
        check_buffer("FFN activations", [batch, length, model.ffn_width])?;
        check_buffer("vocabulary logits", [batch, length, model.vocab_size])?;
        Ok([batch, model.heads, length, model.head_dim])
    }
}

fn check_model_device(device: &Device, model: &ModelConfig) -> Result<(), ModelError> {
    if device != &Device::flex() {
        return Err(ModelError::DeviceMismatch("model"));
    }
    check_decoder_defaults(device, model)
}

#[cfg(feature = "native-cubecl-cuda")]
pub(crate) fn check_cuda_model_device(
    device: &Device,
    model: &ModelConfig,
) -> Result<(), ModelError> {
    use burn::backend::DispatchDevice;
    use burn_cubecl::{CubeDevice, FUSED};

    if FUSED
        || !matches!(
            device.as_dispatch(),
            DispatchDevice::Cube(CubeDevice::Cuda(cuda)) if u16::try_from(cuda.index).is_ok()
        )
    {
        return Err(ModelError::Reference(
            ReferenceInputError::UnsupportedCudaDevice {
                tensor: "model",
                actual: Box::new(device.clone()),
            },
        ));
    }
    check_decoder_defaults(device, model)
}

fn check_decoder_defaults(device: &Device, model: &ModelConfig) -> Result<(), ModelError> {
    let settings = device.settings();
    if settings.float_dtype != FloatDType::F32
        || !matches!(settings.int_dtype, IntDType::I32 | IntDType::I64)
    {
        return Err(ModelError::DeviceDefaults {
            float: settings.float_dtype,
            int: settings.int_dtype,
        });
    }
    let limit = if settings.int_dtype == IntDType::I32 {
        i32::MAX as u64
    } else {
        i64::MAX as u64
    };
    if model.max_positions as u64 > limit || model.rotary_dim as u64 > limit {
        return Err(ModelError::IndexRange);
    }
    Ok(())
}

fn check_buffer<const D: usize>(name: &'static str, dims: [usize; D]) -> Result<(), ModelError> {
    dims.into_iter()
        .try_fold(size_of::<f32>(), usize::checked_mul)
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .map(|_| ())
        .ok_or(ModelError::BufferOverflow(name))
}

fn exact_attention_scale(head_dim: usize) -> f64 {
    (head_dim as f64).sqrt().recip()
}

fn rms_norm(width: usize, device: &Device) -> RmsNorm {
    RmsNormConfig::new(width)
        .with_epsilon(RMS_EPSILON)
        .init(device)
}

fn apply_rms_norm(norm: &RmsNorm, input: Tensor<3>) -> Tensor<3> {
    #[cfg(feature = "native-rmsnorm")]
    if let Some(normalized) = native_rmsnorm::try_forward(&input, &norm.gamma.val(), norm.epsilon) {
        return normalized;
    }
    norm.forward(input)
}

fn seeded_linear(input: usize, output: usize, seeds: &mut StdRng, device: &Device) -> Linear {
    let bound = (input as f64).sqrt().recip();
    Linear {
        weight: seeded_parameter(
            [input, output],
            Distribution::Uniform(-bound, bound),
            seeds.random(),
            true,
            device,
        ),
        bias: None,
    }
}

fn seeded_parameter<const D: usize>(
    shape: [usize; D],
    distribution: Distribution,
    seed: u64,
    trainable: bool,
    device: &Device,
) -> Param<Tensor<D>> {
    Param::uninitialized(
        ParamId::new(),
        move |device, require_grad| {
            let mut rng = StdRng::seed_from_u64(seed);
            let data = TensorData::random::<f32, _, _>(shape, distribution, &mut rng);
            device.memory_persistent_allocations(data, |data| {
                Tensor::from_data(data, (device, DType::F32)).set_require_grad(require_grad)
            })
        },
        device.clone(),
        trainable,
        shape.into(),
    )
}

struct Visibility<'a> {
    valid: Option<&'a Tensor<2, Bool>>,
    invalid_rows: Option<Tensor<3, Bool>>,
    blocked_keys: Option<Tensor<4, Bool>>,
}

impl<'a> Visibility<'a> {
    fn new(valid: Option<&'a Tensor<2, Bool>>, exact: bool) -> Self {
        let invalid = valid.map(|mask| mask.clone().bool_not());
        let blocked_keys = if exact {
            invalid.as_ref().map(|mask| {
                let [batch, length] = mask.dims();
                mask.clone().reshape([batch, 1, 1, length])
            })
        } else {
            None
        };
        Self {
            valid,
            invalid_rows: invalid.map(|mask| mask.unsqueeze_dim(2)),
            blocked_keys,
        }
    }

    fn zero_rows(&self, features: Tensor<3>) -> Tensor<3> {
        match &self.invalid_rows {
            Some(mask) => features.mask_fill(mask.clone(), 0.0),
            None => features,
        }
    }
}

struct ProjectedQkv {
    query: Tensor<4>,
    key: Tensor<4>,
    value: Tensor<4>,
}

#[cfg(not(feature = "direct-rope"))]
type DecoderRope = RotaryEncoding;
#[cfg(not(feature = "direct-rope"))]
type RotaryProjection = Tensor<4>;
#[cfg(feature = "direct-rope")]
type RotaryProjection = Tensor<5>;

/// Pairwise rotation using the same FP32 coefficients as Burn's rotary encoding.
#[cfg(feature = "direct-rope")]
#[derive(Module, Debug)]
struct DecoderRope {
    cosine: Tensor<3>,
    signed_sine: Tensor<3>,
}

#[cfg(feature = "direct-rope")]
impl DecoderRope {
    fn from_burn(rope: RotaryEncoding) -> Self {
        let frequencies = rope.freq_complex;
        let [positions, width, _] = frequencies.dims();
        let pairs = [positions, width / 2, 2];
        let cosine = frequencies
            .clone()
            .narrow(2, 0, 1)
            .squeeze_dim::<2>(2)
            .reshape(pairs);
        let sine: Tensor<3> = frequencies
            .narrow(2, 1, 1)
            .squeeze_dim::<2>(2)
            .reshape(pairs);
        let negative = sine.clone().narrow(2, 0, 1).neg();
        let signed_sine = Tensor::cat(vec![negative, sine.narrow(2, 1, 1)], 2);
        Self {
            cosine,
            signed_sine,
        }
    }

    fn apply(&self, pairs: RotaryProjection, start: usize) -> Tensor<4> {
        let [batch, heads, length, pairs_per_head, _] = pairs.dims();
        let cosine = self
            .cosine
            .clone()
            .narrow(0, start, length)
            .unsqueeze::<5>();
        let signed_sine = self
            .signed_sine
            .clone()
            .narrow(0, start, length)
            .unsqueeze::<5>();
        // Keep the flipped pair axis distinct until the output is ready to reshape.
        let rotated = pairs.clone() * cosine + pairs.flip([4]) * signed_sine;
        rotated.reshape([batch, heads, length, 2 * pairs_per_head])
    }
}

#[derive(Clone, Copy)]
enum RotaryPositions<'a> {
    Uniform(usize),
    PerRow(&'a [Range<usize>]),
}

impl RotaryPositions<'_> {
    fn rotate(self, rope: &DecoderRope, projected: RotaryProjection) -> Tensor<4> {
        match self {
            Self::Uniform(start) => rope.apply(projected, start),
            Self::PerRow(spans) => {
                let [_, heads, width, ..] = projected.dims();
                let rows = spans
                    .iter()
                    .enumerate()
                    .map(|(row, span)| {
                        let length = span.len();
                        let valid = projected.clone().slice([row..row + 1, 0..heads, 0..length]);
                        // Padding beyond a short lane's absolute context needs no rotary indices.
                        rope.apply(valid, span.start)
                            .pad([(0, width - length), (0, 0)], 0.0)
                    })
                    .collect();
                Tensor::cat(rows, 0)
            }
        }
    }
}

#[derive(Module, Debug)]
struct DecoderLayer {
    attention_norm: RmsNorm,
    query: Linear,
    key: Linear,
    value: Linear,
    output: Linear,
    ffn_norm: RmsNorm,
    ffn_in: Linear,
    ffn_out: Linear,
    attention: LayerAttention,
}

impl DecoderLayer {
    fn init(
        config: &RunConfig,
        device: &Device,
        weights: &mut StdRng,
        planes: &mut StdRng,
    ) -> Self {
        let width = config.model.width;
        let ffn_width = config.model.ffn_width;
        Self {
            attention_norm: rms_norm(width, device),
            query: seeded_linear(width, width, weights, device),
            key: seeded_linear(width, width, weights, device),
            value: seeded_linear(width, width, weights, device),
            output: seeded_linear(width, width, weights, device),
            ffn_norm: rms_norm(width, device),
            ffn_in: seeded_linear(width, ffn_width, weights, device),
            ffn_out: seeded_linear(ffn_width, width, weights, device),
            attention: LayerAttention::init(config, device, planes),
        }
    }

    fn project_qkv(
        &self,
        input: Tensor<3>,
        rope: &DecoderRope,
        heads: usize,
        positions: RotaryPositions<'_>,
    ) -> ProjectedQkv {
        let [batch, length, width] = input.dims();
        let split_heads = |features: Tensor<3>| {
            features
                .reshape([batch, length, heads, width / heads])
                .swap_dims(1, 2)
        };
        #[cfg(not(feature = "direct-rope"))]
        let split_rotary_heads = split_heads;
        #[cfg(feature = "direct-rope")]
        let split_rotary_heads = |features: Tensor<3>| {
            // Split pairs before transposing heads so Flex can reshape the contiguous projection.
            features
                .reshape([batch, length, heads, width / heads / 2, 2])
                .swap_dims(1, 2)
        };
        let query = split_rotary_heads(self.query.forward(input.clone()));
        let key = split_rotary_heads(self.key.forward(input.clone()));
        let value = split_heads(self.value.forward(input));
        ProjectedQkv {
            query: positions.rotate(rope, query),
            key: positions.rotate(rope, key),
            value,
        }
    }

    fn apply_context(
        &self,
        hidden: Tensor<3>,
        context: Tensor<4>,
        visibility: &Visibility<'_>,
    ) -> Tensor<3> {
        let [batch, length, width] = hidden.dims();
        let merged = context.swap_dims(1, 2).reshape([batch, length, width]);
        let hidden = hidden + self.output.forward(visibility.zero_rows(merged));
        let expanded = self
            .ffn_in
            .forward(apply_rms_norm(&self.ffn_norm, hidden.clone()));
        hidden + self.ffn_out.forward(gelu(expanded))
    }
}

#[derive(Module, Debug)]
enum LayerAttention {
    Exact {
        scale: f64,
    },
    PaperRatio {
        planes: Param<Tensor<3>>,
        theta: Option<Param<Tensor<1>>>,
        budget: usize,
    },
    RepoBucketMean {
        planes: Param<Tensor<3>>,
        budget: usize,
    },
}

struct RaceParameters<'a> {
    planes: &'a Param<Tensor<3>>,
    theta: Option<&'a Param<Tensor<1>>>,
    mode: RaceMode,
    budget: usize,
}

impl RaceParameters<'_> {
    fn with_readout<T>(
        self,
        run: impl FnOnce(&Tensor<3>, ReferenceReadout<'_>, usize) -> Result<T, ReferenceInputError>,
    ) -> Result<T, ModelError> {
        let planes = self.planes.val();
        let theta = self.theta.map(Param::val);
        let readout = theta.as_ref().map_or(
            ReferenceReadout::Fixed(self.mode),
            ReferenceReadout::LearnedPaperRatio,
        );
        run(&planes, readout, self.budget).map_err(ModelError::Reference)
    }
}

impl LayerAttention {
    fn init(config: &RunConfig, device: &Device, rng: &mut StdRng) -> Self {
        let plane_tensor = |tables, bits, rng: &mut StdRng| {
            let shape = [tables, bits, config.model.head_dim];
            seeded_parameter(shape, STANDARD_NORMAL, rng.random(), false, device)
        };
        let budget = config.execution.reference_budget_bytes.unwrap_or_default();
        match config.attention {
            AttentionConfig::Exact {} => Self::Exact {
                scale: exact_attention_scale(config.model.head_dim),
            },
            AttentionConfig::RacePaperRatio {
                tables,
                planes_per_table,
                beta,
                ..
            } => {
                let theta = match beta {
                    PaperBeta::Fixed {} => None,
                    PaperBeta::Learned {} => Some(Param::from_tensor(Tensor::from_data(
                        [PAPER_THETA_INITIAL],
                        (device, DType::F32),
                    ))),
                };
                Self::PaperRatio {
                    planes: plane_tensor(tables, planes_per_table, rng),
                    theta,
                    budget,
                }
            }
            AttentionConfig::RaceRepoBucketMean {
                tables,
                planes_per_table,
                ..
            } => Self::RepoBucketMean {
                planes: plane_tensor(tables, planes_per_table, rng),
                budget,
            },
        }
    }

    fn race_parameters(&self) -> Option<RaceParameters<'_>> {
        match self {
            Self::Exact { .. } => None,
            Self::PaperRatio {
                planes,
                theta,
                budget,
            } => Some(RaceParameters {
                planes,
                theta: theta.as_ref(),
                mode: RaceMode::PaperRatio,
                budget: *budget,
            }),
            Self::RepoBucketMean { planes, budget } => Some(RaceParameters {
                planes,
                theta: None,
                mode: RaceMode::RepoBucketMean,
                budget: *budget,
            }),
        }
    }

    fn check_size(
        &self,
        qkv: [usize; 4],
        readout: CacheReadout,
        masked: bool,
        carries_prefix: bool,
    ) -> Result<(), ModelError> {
        let Some(RaceParameters {
            planes,
            theta,
            mode,
            budget,
        }) = self.race_parameters()
        else {
            let [batch, heads, length, _] = qkv;
            return check_buffer("exact attention scores", [batch, heads, length, length]);
        };
        let shape = planes.lazy_shape().dims();
        let learned = theta.is_some();
        let dimensions = match (readout, masked, carries_prefix) {
            (CacheReadout::Composed, _, true) => {
                checked_append_dimensions(qkv, shape, mode, learned, budget)
            }
            (CacheReadout::Composed, _, false) => {
                checked_reference_dimensions(qkv, shape, Some(mode), learned, budget)
            }
            #[cfg(feature = "native-flex")]
            (CacheReadout::NativeFlex, masked, carries_prefix) => {
                checked_native_dimensions(qkv, shape, learned, masked, carries_prefix, budget)
            }
            #[cfg(feature = "native-cubecl-cuda")]
            (CacheReadout::Cuda, _, carries_prefix) => {
                checked_cuda_forward_dimensions(qkv, shape, learned, carries_prefix, budget)
            }
        };
        dimensions.map(|_| ()).map_err(ModelError::Reference)
    }

    fn context(
        &self,
        qkv: ProjectedQkv,
        visibility: &Visibility<'_>,
        previous: Option<PrefixInput<'_>>,
        cache_readout: CacheReadout,
        capture: &mut impl FnMut(Tensor<3>, Tensor<4>),
    ) -> Result<Tensor<4>, ModelError> {
        let ProjectedQkv { query, key, value } = qkv;
        if let Self::Exact { scale } = self {
            #[cfg(feature = "tiled-exact-attention")]
            if let Some(context) =
                tiled_exact_attention::try_context([&query, &key, &value], visibility.valid, *scale)
            {
                return Ok(context);
            }
            let options = AttentionModuleOptions {
                scale: Some(*scale),
                is_causal: true,
                ..Default::default()
            };
            return Ok(attention(
                query,
                key,
                value,
                visibility.blocked_keys.clone(),
                None,
                None,
                options,
            ));
        }
        let read_race = match cache_readout {
            CacheReadout::Composed => causal_forward,
            #[cfg(feature = "native-flex")]
            CacheReadout::NativeFlex => native_flex_forward_with_prefix,
            #[cfg(feature = "native-cubecl-cuda")]
            CacheReadout::Cuda => cubecl_cuda_forward_with_prefix,
        };
        let CausalOutput {
            context,
            final_mass,
            final_weighted_values,
        } = self
            .race_parameters()
            .expect("RACE layer has attention parameters")
            .with_readout(|planes, readout, budget| {
                read_race(
                    [query, key, value],
                    planes,
                    visibility.valid,
                    readout,
                    budget,
                    previous,
                )
            })?;
        capture(final_mass, final_weighted_values);
        Ok(context)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::batch::{InputMode, TokenBatcher};

    const PROFILES: [AttentionConfig; 4] = [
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

    fn config(attention: AttentionConfig) -> RunConfig {
        let mut config = RunConfig {
            model: ModelConfig {
                width: 4,
                heads: 2,
                kv_heads: 2,
                head_dim: 2,
                rotary_dim: 2,
                layers: 2,
                ffn_width: 7,
                vocab_size: 64,
                max_positions: 8,
                rotary_base: 10_000.0,
            },
            attention,
            ..RunConfig::default()
        };
        if matches!(attention, AttentionConfig::Exact {}) {
            config.execution.reference_budget_bytes = None;
        }
        config
    }

    fn fp32<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
        assert_eq!(tensor.dtype(), DType::F32);
        tensor.into_data().try_to_vec::<f32>().unwrap()
    }

    fn assert_close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (actual - expected).abs() <= 2e-5,
                "index {index}: {actual} versus {expected}"
            );
        }
    }

    #[cfg(feature = "native-flex")]
    #[test]
    fn native_cache_readout_matches_one_shot_context_and_final_summaries() {
        let device = Device::flex();
        let hidden = Tensor::from_data(
            [
                [
                    [1.0f32, 2.0, -3.0, 4.0],
                    [5.0, 6.0, 7.0, -8.0],
                    [1.0, -1.0, 2.0, 3.0],
                    [-2.0, 3.0, 1.0, -2.0],
                ],
                [
                    [0.0, 1.0, 2.0, -3.0],
                    [1.0, -2.0, -3.0, 4.0],
                    [-2.0, 3.0, -4.0, 1.0],
                    [1.0, 2.0, 3.0, 4.0],
                ],
            ],
            &device,
        );
        let validity = Tensor::from_data([[true; 4], [true, true, true, false]], &device);

        for profile in &PROFILES[1..] {
            let model = Decoder::init(&config(*profile), &device, 123, 456).unwrap();
            let layer = &model.layers[0];
            let read_chunk = |span: Range<usize>, readout, previous| {
                let mask = validity.clone().slice([0..2, span.clone()]);
                let visibility = Visibility::new(Some(&mask), false);
                let input = hidden.clone().slice([0..2, span.clone(), 0..4]);
                let qkv = layer.project_qkv(
                    layer.attention_norm.forward(input),
                    &model.rope,
                    2,
                    RotaryPositions::Uniform(span.start + 1),
                );
                let mut summary = None;
                let context = layer
                    .attention
                    .context(qkv, &visibility, previous, readout, &mut |mass, values| {
                        assert!(summary.replace((mass, values)).is_none());
                    })
                    .unwrap();
                let (final_mass, final_weighted_values) = summary.unwrap();
                CausalOutput {
                    context,
                    final_mass,
                    final_weighted_values,
                }
            };

            let expected = read_chunk(0..4, CacheReadout::Composed, None);
            let native = read_chunk(0..4, CacheReadout::NativeFlex, None);
            assert_close(&fp32(native.context), &fp32(expected.context.clone()));
            assert_close(&fp32(native.final_mass), &fp32(expected.final_mass.clone()));
            assert_close(
                &fp32(native.final_weighted_values),
                &fp32(expected.final_weighted_values.clone()),
            );

            let first = read_chunk(0..1, CacheReadout::NativeFlex, None);
            let last = read_chunk(
                1..4,
                CacheReadout::NativeFlex,
                Some(PrefixInput {
                    mass: &first.final_mass,
                    weighted_values: &first.final_weighted_values,
                }),
            );
            assert_close(
                &fp32(first.context),
                &fp32(expected.context.clone().slice([0..2, 0..2, 0..1, 0..2])),
            );
            assert_close(
                &fp32(last.context),
                &fp32(expected.context.slice([0..2, 0..2, 1..4, 0..2])),
            );
            assert_close(&fp32(last.final_mass), &fp32(expected.final_mass));
            assert_close(
                &fp32(last.final_weighted_values),
                &fp32(expected.final_weighted_values),
            );
        }
    }

    #[test]
    fn projection_splits_heads_and_rotates_only_query_and_key_at_the_absolute_offset() {
        let device = Device::flex();
        let mut model = Decoder::init(&config(PROFILES[0]), &device, 123, 456).unwrap();
        let projection = |scale| Linear {
            weight: Param::from_tensor(Tensor::<2>::eye(4, &device) * scale),
            bias: None,
        };
        let layer = &mut model.layers[0];
        layer.query = projection(1.0);
        layer.key = projection(2.0);
        layer.value = projection(-1.0);
        let values = [
            [1.0, 2.0, 3.0, 4.0],
            [5.0, 6.0, 7.0, 8.0],
            [9.0, 10.0, 11.0, 12.0],
        ];
        let projected = layer.project_qkv(
            Tensor::from_data([values], &device),
            &model.rope,
            2,
            RotaryPositions::Uniform(2),
        );
        assert_eq!(projected.query.dims(), [1, 2, 3, 2]);
        assert_eq!(projected.key.dims(), [1, 2, 3, 2]);
        assert_eq!(projected.value.dims(), [1, 2, 3, 2]);
        let mut query_expected = Vec::new();
        let mut value_expected = Vec::new();
        for head in 0..2 {
            for (position, row) in values.iter().enumerate() {
                let (sin, cos) = (position as f32 + 2.0).sin_cos();
                let x = row[head * 2];
                let y = row[head * 2 + 1];
                query_expected.extend([x * cos - y * sin, y * cos + x * sin]);
                value_expected.extend([-x, -y]);
            }
        }
        assert_close(&fp32(projected.query), &query_expected);
        assert_close(
            &fp32(projected.key),
            &query_expected.iter().map(|x| x * 2.0).collect::<Vec<_>>(),
        );
        assert_eq!(fp32(projected.value), value_expected);
    }

    #[cfg(feature = "direct-rope")]
    fn rotary_fixture(dim: usize, device: &Device) -> Tensor<5> {
        let values: Vec<_> = (0..2 * 5 * 2 * dim)
            .map(|index| ((17 * index + 3) % 37) as f32 / 16.0 - 1.0)
            .collect();
        // Match real transposed heads and include a nonzero offset in the underlying storage.
        Tensor::from_data(TensorData::new(values, [2, 5, 2, dim / 2, 2]), device)
            .slice([0..2, 1..4])
            .swap_dims(1, 2)
    }

    #[cfg(feature = "direct-rope")]
    fn scalar_rotary(values: &[f32], dim: usize, start: usize, direction: f64) -> Vec<f32> {
        values
            .chunks_exact(dim)
            .enumerate()
            .flat_map(|(row, coordinates)| {
                let position = start + row % 3;
                let (pairs, remainder) = coordinates.as_chunks::<2>();
                assert!(remainder.is_empty());
                pairs.iter().enumerate().flat_map(move |(pair, values)| {
                    let frequency = 10_000.0_f64.powf(-2.0 * pair as f64 / dim as f64);
                    let (sin, cos) = (direction * position as f64 * frequency).sin_cos();
                    let a = f64::from(values[0]);
                    let b = f64::from(values[1]);
                    [(a * cos - b * sin) as f32, (b * cos + a * sin) as f32]
                })
            })
            .collect()
    }

    #[cfg(feature = "direct-rope")]
    #[test]
    fn direct_rotary_matches_burn_and_pair_formula_at_absolute_offsets() {
        let device = Device::flex();
        for dim in [4, 16] {
            let config = RotaryEncodingConfig::new(4096, dim);
            let burn = config.init(&device);
            let direct = DecoderRope::from_burn(burn.clone());
            let projected = rotary_fixture(dim, &device);
            let original = fp32(projected.clone());
            let head_shape = [2, 2, 3, dim];
            for start in [0, 7, 4093] {
                let actual = direct.apply(projected.clone(), start);
                assert_eq!(actual.dims(), head_shape);
                assert_eq!(actual.device(), device);
                let actual = fp32(actual);
                let expected = burn.apply(projected.clone().reshape(head_shape), start);
                assert_close(&actual, &fp32(expected));
                if start < 10 {
                    // The scalar oracle uses f64 angles. Check the full boundary against Burn's
                    // original FP32 coefficients so angle rounding is held constant there.
                    assert_close(&actual, &scalar_rotary(&original, dim, start, 1.0));
                }
            }
            assert_eq!(fp32(projected), original);
        }
    }

    #[cfg(all(feature = "direct-rope", feature = "autodiff"))]
    #[test]
    fn direct_rotary_adjoint_matches_burn_and_inverse_rotation_with_masking() {
        let device = Device::flex().autodiff();
        let valid = Tensor::<2, Bool>::from_data([[true, false, true], [false; 3]], &device);
        let invalid = valid.bool_not().reshape([2, 1, 3, 1]);
        for dim in [4, 16] {
            let config = RotaryEncodingConfig::new(16, dim);
            let burn = config.init(&device);
            let direct = DecoderRope::from_burn(burn.clone());
            let head_shape = [2, 2, 3, dim];
            let upstream = rotary_fixture(dim, &device)
                .reshape(head_shape)
                .mask_fill(invalid.clone(), 0.0);
            let expected = scalar_rotary(&fp32(upstream.clone()), dim, 7, -1.0);
            let input = rotary_fixture(dim, &device).require_grad();
            let gradients = (direct.apply(input.clone(), 7) * upstream.clone())
                .sum()
                .backward();
            let actual = fp32(input.grad(&gradients).unwrap());
            let reference = rotary_fixture(dim, &device).require_grad();
            let gradients = (burn.apply(reference.clone().reshape(head_shape), 7) * upstream)
                .sum()
                .backward();
            assert_close(&actual, &fp32(reference.grad(&gradients).unwrap()));
            assert_close(&actual, &expected);
            assert!(actual.iter().any(|&value| value != 0.0));
            assert!(actual[6 * dim..].iter().all(|&value| value == 0.0));
        }
    }

    #[test]
    fn full_modes_are_causal_with_right_padding_leading_holes_and_empty_rows() {
        let device = Device::flex();
        let ids = [[1, 3, 4, 5], [10, 6, 7, 11], [12, 13, 14, 15]];
        let changed = [[1, 3, 62, 60], [59, 6, 7, 58], [57, 56, 55, 54]];
        let valid = Tensor::from_data(
            [
                [true, true, true, false],
                [false, true, true, false],
                [false; 4],
            ],
            &device,
        );
        for profile in PROFILES {
            let model = Decoder::init(&config(profile), &device, 123, 456).unwrap();
            let padded = model
                .forward(Tensor::from_data(ids, &device), Some(&valid), 2)
                .unwrap();
            assert_eq!(padded.dims(), [3, 4, 64]);
            let padded = fp32(padded);
            let changed = fp32(
                model
                    .forward(Tensor::from_data(changed, &device), Some(&valid), 2)
                    .unwrap(),
            );
            let trimmed = fp32(
                model
                    .forward(Tensor::from_data([[1, 3, 4]], &device), None, 2)
                    .unwrap(),
            );
            let trimmed_leading = fp32(
                model
                    .forward(Tensor::from_data([[6, 7]], &device), None, 3)
                    .unwrap(),
            );
            assert_close(&padded[..192], &trimmed);
            assert_close(&padded[320..448], &trimmed_leading);
            assert_close(&padded[..128], &changed[..128]);
            assert_close(&padded[320..448], &changed[320..448]);
            assert!(
                padded[128..192]
                    .iter()
                    .zip(&changed[128..192])
                    .any(|(&a, &b)| (a - b).abs() > 1e-3)
            );
            for invalid in [&padded[192..320], &padded[448..], &changed[448..]] {
                assert!(invalid.iter().all(|&value| value == 0.0), "{profile:?}");
            }
        }
    }

    #[test]
    fn collated_fixture_produces_distinct_exact_and_race_logits() {
        let device = Device::flex();
        let batch = TokenBatcher {
            width: 5,
            vocab_size: 64,
            pad_id: 0,
            input_mode: InputMode::Paired,
        }
        .collate(&[&[1, 3, 4, 2][..], &[1, 5, 2]], &device)
        .unwrap();
        let logits = PROFILES.map(|profile| {
            let model = Decoder::init(&config(profile), &device, 123, 456).unwrap();
            let logits = model
                .forward(batch.inputs.clone(), Some(&batch.input_validity), 0)
                .unwrap();
            assert_eq!(logits.dims(), [2, 5, 64]);
            let logits = fp32(logits);
            assert!(
                logits[192..320]
                    .iter()
                    .chain(&logits[448..])
                    .all(|&x| x == 0.0)
            );
            logits
        });
        assert_close(&logits[1], &logits[2]);
        assert!(
            logits[0][64..192]
                .iter()
                .zip(&logits[1][64..192])
                .any(|(&a, &b)| (a - b).abs() > 1e-3)
        );
        assert!(
            logits[1][..192]
                .iter()
                .zip(&logits[3][..192])
                .any(|(&a, &b)| (a - b).abs() > 1e-3)
        );
    }

    #[test]
    fn common_initialization_matches_across_modes_and_planes_are_layer_local() {
        let device = Device::flex();
        let exact = Decoder::init(&config(PROFILES[0]), &device, 123, 0).unwrap();
        let paper = Decoder::init(&config(PROFILES[1]), &device, 123, 456).unwrap();
        let learned = Decoder::init(&config(PROFILES[2]), &device, 123, 456).unwrap();
        let repo = Decoder::init(&config(PROFILES[3]), &device, 123, 456).unwrap();
        let reseeded = Decoder::init(&config(PROFILES[1]), &device, 123, 457).unwrap();

        for model in [&paper, &learned, &repo, &reseeded] {
            // Access the last weight first in this model and traverse the exact trunk in order.
            let vocabulary = fp32(model.vocabulary.weight.val());
            assert_eq!(
                fp32(exact.embedding.weight.val()),
                fp32(model.embedding.weight.val())
            );
            for (exact_layer, layer) in exact.layers.iter().zip(&model.layers) {
                for (a, b) in [
                    (&exact_layer.query, &layer.query),
                    (&exact_layer.key, &layer.key),
                    (&exact_layer.value, &layer.value),
                    (&exact_layer.output, &layer.output),
                    (&exact_layer.ffn_in, &layer.ffn_in),
                    (&exact_layer.ffn_out, &layer.ffn_out),
                ] {
                    assert!(a.bias.is_none() && b.bias.is_none());
                    assert_eq!(fp32(a.weight.val()), fp32(b.weight.val()));
                }
                assert_eq!(
                    fp32(exact_layer.attention_norm.gamma.val()),
                    fp32(layer.attention_norm.gamma.val())
                );
                assert_eq!(
                    fp32(exact_layer.ffn_norm.gamma.val()),
                    fp32(layer.ffn_norm.gamma.val())
                );
            }
            assert_eq!(
                fp32(exact.final_norm.gamma.val()),
                fp32(model.final_norm.gamma.val())
            );
            assert_eq!(fp32(exact.vocabulary.weight.val()), vocabulary);
        }
        assert_ne!(
            fp32(exact.embedding.weight.val().transpose()),
            fp32(exact.vocabulary.weight.val())
        );
        assert_eq!(
            paper.num_params(),
            exact.num_params() + paper.layers.len() * 8
        );
        assert_eq!(paper.num_params(), repo.num_params());
        assert_eq!(
            learned.num_params(),
            paper.num_params() + learned.layers.len()
        );
        fn planes(model: &Decoder, layer: usize) -> Vec<f32> {
            match &model.layers[layer].attention {
                LayerAttention::PaperRatio { planes, .. }
                | LayerAttention::RepoBucketMean { planes, .. } => {
                    assert_eq!(planes.lazy_shape().dims::<3>(), [2, 2, 2]);
                    assert!(!planes.val().is_require_grad());
                    fp32(planes.val())
                }
                LayerAttention::Exact { .. } => panic!("expected RACE planes"),
            }
        }
        assert_eq!(planes(&paper, 0), planes(&learned, 0));
        assert_eq!(planes(&paper, 0), planes(&repo, 0));
        assert_ne!(planes(&paper, 0), planes(&paper, 1));
        assert_ne!(planes(&paper, 0), planes(&reseeded, 0));
    }

    #[test]
    fn position_boundaries_metadata_and_batch_budget_are_checked() {
        let device = Device::flex();
        let model = Decoder::init(&config(PROFILES[0]), &device, 123, 456).unwrap();
        let tokens = Tensor::from_data([[1, 3, 4]], &device);
        let at_zero = fp32(model.forward(tokens.clone(), None, 0).unwrap());
        let at_limit = fp32(model.forward(tokens.clone(), None, 5).unwrap());
        assert_close(&at_zero, &at_limit);
        for start in [6, usize::MAX] {
            assert!(matches!(
                model.forward(tokens.clone(), None, start),
                Err(ModelError::Positions { .. })
            ));
        }
        let malformed = Tensor::<2, Int>::from_dispatch(
            Tensor::<1, Int>::from_data([1], &device).into_dispatch(),
        );
        assert!(matches!(
            model.forward(malformed, None, 0),
            Err(ModelError::Rank { .. })
        ));
        let validity = Tensor::from_data([[true, false]], &device);
        assert!(matches!(
            model.forward(tokens, Some(&validity), 0),
            Err(ModelError::MaskShape { .. })
        ));
        let unsigned = Tensor::from_data([[1u32]], (&device, DType::U32));
        assert!(matches!(
            model.forward(unsigned, None, 0),
            Err(ModelError::TokenDType(DType::U32))
        ));
        assert!(matches!(
            check_buffer("exact attention scores", [usize::MAX, 2, 2, 2]),
            Err(ModelError::BufferOverflow(_))
        ));

        let mut config = config(PROFILES[1]);
        let estimate = checked_reference_dimensions(
            [1, 2, 8, 2],
            [2, 2, 2],
            Some(RaceMode::PaperRatio),
            false,
            usize::MAX,
        )
        .unwrap()
        .estimated_bytes;
        config.execution.reference_budget_bytes = Some(estimate);
        let model = Decoder::init(&config, &device, 123, 456).unwrap();
        assert_eq!(
            model
                .forward(Tensor::from_data([[1; 8]], &device), None, 0)
                .unwrap()
                .dims(),
            [1, 8, 64]
        );
        assert!(matches!(
            model.forward(Tensor::from_data([[1; 8]; 2], &device), None, 0),
            Err(ModelError::Reference(ReferenceInputError::BudgetExceeded { budget_bytes, .. })) if budget_bytes == estimate
        ));
    }

    #[cfg(feature = "autodiff")]
    #[test]
    fn frozen_planes_are_visitable_and_preserved_through_valid_and_train() {
        use burn::module::ModuleVisitor;

        #[derive(Default, PartialEq, Debug)]
        struct Planes(Vec<(ParamId, Vec<f32>)>);

        impl ModuleVisitor for Planes {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                if D == 3 {
                    let tensor = param.val();
                    assert!(!tensor.is_require_grad());
                    self.0.push((param.id, fp32(tensor)));
                }
            }
        }

        let device = Device::flex().autodiff();
        let model = Decoder::init(&config(PROFILES[2]), &device, 123, 456).unwrap();
        let mut before = Planes::default();
        model.visit(&mut before);
        assert_eq!(before.0.len(), model.layers.len());
        let training_model = model.clone().valid().train();
        let mut after = Planes::default();
        training_model.visit(&mut after);
        assert_eq!(before, after);
        let LayerAttention::PaperRatio {
            theta: Some(theta), ..
        } = &training_model.layers[0].attention
        else {
            panic!("expected learned PaperRatio");
        };
        assert!(theta.val().is_require_grad());
    }

    #[cfg(feature = "autodiff")]
    #[test]
    fn masked_decoder_backward_is_finite_and_learned_theta_is_trainable() {
        let device = Device::flex().autodiff();
        for profile in PROFILES {
            let model = Decoder::init(&config(profile), &device, 123, 456).unwrap();
            let tokens = Tensor::from_data([[0, 3, 4, 5], [0; 4]], &device);
            let validity = Tensor::from_data([[false, true, true, true], [false; 4]], &device);
            let logits = model.forward(tokens, Some(&validity), 1).unwrap();
            let gradients = logits.square().sum().backward();
            for weight in [
                &model.embedding.weight,
                &model.layers[0].query.weight,
                &model.layers[0].key.weight,
                &model.layers[0].value.weight,
                &model.layers[0].output.weight,
                &model.layers[0].ffn_in.weight,
                &model.vocabulary.weight,
            ] {
                let grad = fp32(weight.val().grad(&gradients).unwrap());
                assert!(grad.iter().all(|x| x.is_finite()), "{profile:?}");
                assert!(grad.iter().any(|&x| x != 0.0), "{profile:?}");
            }
            if let LayerAttention::PaperRatio {
                planes,
                theta: Some(theta),
                ..
            } = &model.layers[0].attention
            {
                assert!(planes.val().grad(&gradients).is_none());
                assert!(!planes.val().is_require_grad());
                let grad = fp32(theta.val().grad(&gradients).unwrap());
                assert!(grad[0].is_finite() && grad[0] != 0.0);
            }
        }
    }

    #[cfg(feature = "tiled-exact-attention")]
    #[test]
    fn offset_decoder_matches_portable_exact_and_learned_race_logits() {
        const TIME: usize = 131;
        const START: usize = 7;
        let plain = Device::flex();
        let device = plain.clone().autodiff();
        let ids: [i32; TIME] = std::array::from_fn(|i| (3 + i % 57) as i32);
        let valid: [bool; TIME] = std::array::from_fn(|i| i >= 3 && i % 5 != 0 && i < TIME - 1);
        for profile in [PROFILES[0], PROFILES[2]] {
            let mut config = config(profile);
            config.model.width = 8;
            config.model.head_dim = 4;
            config.model.rotary_dim = 4;
            config.model.ffn_width = 13;
            config.model.max_positions = TIME + START;
            let model = Decoder::init(&config, &device, 123, 456).unwrap();
            let forward = |model: &Decoder, device: &Device| {
                let mask = Tensor::from_data([valid, [false; TIME]], device);
                model
                    .forward(Tensor::from_data([ids; 2], device), Some(&mask), START)
                    .unwrap()
            };
            let native = forward(&model, &device);
            let expected = forward(&model.clone().valid(), &plain);
            assert_eq!(native.dims(), [2, TIME, 64]);
            let actual = fp32(native);
            assert_close(&actual, &fp32(expected));
            let (rows, remainder) = actual.as_chunks::<64>();
            assert!(remainder.is_empty());
            for (row, &valid) in rows.iter().zip(valid.iter().chain(&[false; TIME])) {
                if !valid {
                    assert!(row.iter().all(|&value| value.to_bits() == 0));
                }
            }
        }
    }

    #[cfg(all(feature = "native-flex", feature = "autodiff"))]
    #[test]
    fn native_training_matches_masked_decoder_logits_and_gradients_with_native_budget() {
        const LENGTH: usize = 64;
        const START: usize = 3;
        let device = Device::flex().autodiff();
        let mut config = config(PROFILES[2]);
        config.model.width = 16;
        config.model.head_dim = 8;
        config.model.rotary_dim = 8;
        config.model.ffn_width = 23;
        config.model.max_positions = LENGTH + START;
        let reference = Decoder::init(&config, &device, 123, 456).unwrap();

        let composed_bytes = checked_reference_dimensions(
            [2, 2, LENGTH, 8],
            [2, 2, 8],
            Some(RaceMode::PaperRatio),
            true,
            usize::MAX,
        )
        .unwrap()
        .estimated_bytes;
        let budget = composed_bytes - 1;
        config.execution.reference_budget_bytes = Some(budget);
        let native = Decoder::init(&config, &device, 123, 456).unwrap();

        let ids: [i32; LENGTH] = std::array::from_fn(|index| (index % 31 + 1) as i32);
        let valid = std::array::from_fn(|index| index % 5 != 0);
        let tokens = Tensor::from_data([ids, [63; LENGTH]], &device);
        let validity = Tensor::from_data([valid, [false; LENGTH]], &device);
        assert!(matches!(
            native.forward(tokens.clone(), Some(&validity), START),
            Err(ModelError::Reference(ReferenceInputError::BudgetExceeded { budget_bytes, .. }))
                if budget_bytes == budget
        ));

        let expected = reference
            .forward(tokens.clone(), Some(&validity), START)
            .unwrap();
        let actual = native
            .forward_native_training(tokens, Some(&validity), START)
            .unwrap();
        assert_eq!(actual.dims(), [2, LENGTH, config.model.vocab_size]);
        let native_logits = fp32(actual.clone());
        assert_close(&native_logits, &fp32(expected.clone()));
        for (valid, row) in valid
            .into_iter()
            .chain([false; LENGTH])
            .zip(native_logits.chunks_exact(config.model.vocab_size))
        {
            if !valid {
                assert!(row.iter().all(|&value| value == 0.0));
            }
        }

        let reference_grads = expected.square().mean().backward();
        let native_grads = actual.square().mean().backward();
        for (expected, actual) in reference.layers.iter().zip(&native.layers) {
            for (expected, actual) in [
                (&expected.query, &actual.query),
                (&expected.key, &actual.key),
                (&expected.value, &actual.value),
            ] {
                let expected = fp32(expected.weight.val().grad(&reference_grads).unwrap());
                let actual = fp32(actual.weight.val().grad(&native_grads).unwrap());
                assert!(actual.iter().any(|&value| value.abs() > 1e-5));
                assert_close(&actual, &expected);
            }
            let expected = expected.attention.race_parameters().unwrap();
            let actual = actual.attention.race_parameters().unwrap();
            let expected_theta = fp32(
                expected
                    .theta
                    .unwrap()
                    .val()
                    .grad(&reference_grads)
                    .unwrap(),
            );
            let actual_theta = fp32(actual.theta.unwrap().val().grad(&native_grads).unwrap());
            assert!(actual_theta[0].abs() > 1e-5);
            assert_close(&actual_theta, &expected_theta);
            assert!(actual.planes.val().grad(&native_grads).is_none());
        }
    }

    #[cfg(all(feature = "native-flex", feature = "autodiff"))]
    #[test]
    fn native_training_rejects_unsupported_decoder_and_input_contexts() {
        use burn::{
            backend::{
                Flex, FlexDevice,
                flex::{FlexTensor, Layout},
                ops::BoolTensorOps,
            },
            tensor::{BoolStore, Bytes, Shape},
        };

        let plain = Device::flex();
        let device = plain.clone().autodiff();
        let balanced = device.clone().gradient_checkpointing();
        let tokens = Tensor::from_data([[1, 3]], &device);
        let exact = Decoder::init(&config(PROFILES[0]), &device, 123, 456).unwrap();
        assert!(matches!(
            exact.forward_native_training(tokens.clone(), None, 0),
            Err(ModelError::NativeTrainingRequiresRace)
        ));
        let valid = Decoder::init(&config(PROFILES[2]), &plain, 123, 456).unwrap();
        assert!(matches!(
            valid.forward_native_training(Tensor::from_data([[1, 3]], &plain), None, 0),
            Err(ModelError::NativeTrainingRequiresAutodiff)
        ));

        let model = Decoder::init(&config(PROFILES[2]), &device, 123, 456).unwrap();
        assert!(matches!(
            model.forward_native_training(Tensor::from_data([[1, 3]], &balanced), None, 0),
            Err(ModelError::Reference(
                ReferenceInputError::UnsupportedNativeTrainingDevice {
                    tensor: "token indices",
                    ..
                }
            ))
        ));
        let mask = Tensor::from_data([[true, false]], &balanced);
        assert!(matches!(
            model.forward_native_training(tokens.clone(), Some(&mask), 0),
            Err(ModelError::Reference(
                ReferenceInputError::UnsupportedNativeTrainingDevice {
                    tensor: "validity",
                    ..
                }
            ))
        ));

        let u32_dtype = DType::Bool(BoolStore::U32);
        let u32_mask = TensorData::from([[true, false]]).convert_dtype(u32_dtype);
        let u32_mask =
            Tensor::<2, Bool>::from_primitive::<Flex>(Flex::bool_from_data(u32_mask, &FlexDevice));
        assert!(matches!(
            model.forward_native_training(tokens.clone(), Some(&u32_mask), 0),
            Err(ModelError::Reference(ReferenceInputError::DTypeMismatch {
                tensor: "validity",
                actual: DType::Bool(BoolStore::U32),
                ..
            }))
        ));
        let short_mask = Tensor::<2, Bool>::from_primitive::<Flex>(FlexTensor::new(
            Bytes::from_elems(vec![1u8]),
            Layout::contiguous(Shape::new([1, 2])),
            DType::Bool(BoolStore::U8),
        ));
        assert!(matches!(
            model.forward_native_training(tokens, Some(&short_mask), 0),
            Err(ModelError::Reference(
                ReferenceInputError::InvalidNativeStorage { tensor: "validity" }
            ))
        ));
    }
}
