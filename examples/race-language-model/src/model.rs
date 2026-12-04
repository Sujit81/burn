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
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(error) => error.fmt(f),
            Self::DeviceMismatch(name) => write!(f, "{name} must use the decoder's Flex device"),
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
        }
    }
}

impl std::error::Error for ModelError {}

/// Shared decoder trunk with an untied vocabulary projection.
#[derive(Module, Debug)]
pub struct Decoder {
    embedding: Embedding,
    rope: RotaryEncoding,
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
        self.rope.freq_complex.device()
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
            layer.attention_norm.forward(input.clone()),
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
        let (hidden, visibility) =
            self.encode_hidden(tokens, validity, start_position, None, |_, _| {})?;
        Ok(visibility.zero_rows(self.project_logits(hidden)))
    }

    /// Run an unpadded batch-one RACE chunk, retaining only the final summaries.
    /// The sealed cache caller supplies checked token IDs and geometry.
    pub(crate) fn infer_chunk(
        &self,
        tokens: Tensor<2, Int>,
        start: usize,
        previous: Option<&[LayerSummary]>,
        capture: impl FnMut(Tensor<3>, Tensor<4>),
    ) -> Result<Tensor<2>, ModelError> {
        let (hidden, _) = self.encode_hidden(tokens, None, start, previous, capture)?;
        let [_, length, _] = hidden.dims();
        let last = hidden.slice([0..1, length - 1..length]);
        Ok(self.project_logits(last).squeeze_dim(1))
    }

    /// Check the packed geometry and the carried-prefix reference budget before packing.
    pub(crate) fn check_race_batch_size(&self, shape: [usize; 2]) -> Result<(), ModelError> {
        self.check_forward_buffers(shape, &self.layers[0].attention, true)
    }

    /// Run one traversal over admitted right-padded active rows and their packed summaries.
    pub(crate) fn infer_race_batch(
        &self,
        tokens: Tensor<2, Int>,
        validity: &Tensor<2, Bool>,
        spans: &[Range<usize>],
        previous: &[LayerSummary],
        capture: impl FnMut(Tensor<3>, Tensor<4>),
    ) -> Result<Tensor<2>, ModelError> {
        let visibility = Visibility::new(Some(validity), false);
        let hidden = self.encode_with_summaries(
            tokens,
            RotaryPositions::PerRow(spans),
            &visibility,
            Some(previous),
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

    /// Return all rows of a verified Exact cache chunk after the caller supplies attention.
    /// The cache session supplies admitted batch-one tokens and owns its staged K/V writes.
    pub(crate) fn infer_exact_chunk(
        &self,
        tokens: Tensor<2, Int>,
        start: usize,
        mut context: impl FnMut(usize, [Tensor<4>; 3], f64) -> Tensor<4>,
    ) -> Result<Tensor<3>, ModelError> {
        let model = &self.config.model;
        self.check_forward(&tokens, None, start, &self.layers[0].attention, false)?;
        let [batch, length] = tokens.dims();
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
        Ok(self.project_logits(hidden))
    }

    #[cfg(test)]
    pub(crate) fn masked_prefix_summaries(
        &self,
        tokens: Tensor<2, Int>,
        validity: &Tensor<2, Bool>,
        capture: impl FnMut(Tensor<3>, Tensor<4>),
    ) -> Result<(), ModelError> {
        self.encode_hidden(tokens, Some(validity), 0, None, capture)?;
        Ok(())
    }

    fn project_logits(&self, hidden: Tensor<3>) -> Tensor<3> {
        self.vocabulary.forward(self.final_norm.forward(hidden))
    }

    fn encode_hidden<'a>(
        &self,
        tokens: Tensor<2, Int>,
        validity: Option<&'a Tensor<2, Bool>>,
        start_position: usize,
        previous: Option<&[LayerSummary]>,
        capture: impl FnMut(Tensor<3>, Tensor<4>),
    ) -> Result<(Tensor<3>, Visibility<'a>), ModelError> {
        let strategy = &self.layers[0].attention;
        self.check_forward(
            &tokens,
            validity,
            start_position,
            strategy,
            previous.is_some(),
        )?;
        let visibility =
            Visibility::new(validity, matches!(strategy, LayerAttention::Exact { .. }));
        let hidden = self.encode_with_summaries(
            tokens,
            RotaryPositions::Uniform(start_position),
            &visibility,
            previous,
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
                attention.context(projected, visibility, committed, &mut capture)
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
                layer.attention_norm.forward(hidden.clone()),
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
        attention: &LayerAttention,
        carries_prefix: bool,
    ) -> Result<(), ModelError> {
        let model = &self.config.model;
        let device = self.device();
        check_model_device(&device, model)?;
        if tokens.rank() != 2 {
            return Err(ModelError::Rank {
                name: "token indices",
                actual: tokens.rank(),
            });
        }
        if tokens.device() != device {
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
            if mask.device() != device {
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
        self.check_forward_buffers([batch, length], attention, carries_prefix)
    }

    fn check_forward_buffers(
        &self,
        [batch, length]: [usize; 2],
        attention: &LayerAttention,
        carries_prefix: bool,
    ) -> Result<(), ModelError> {
        let model = &self.config.model;
        check_buffer("rotary activations", [batch, length, model.width, 2])?;
        check_buffer("FFN activations", [batch, length, model.ffn_width])?;
        check_buffer("vocabulary logits", [batch, length, model.vocab_size])?;
        attention.check_size([batch, model.heads, length, model.head_dim], carries_prefix)
    }
}

fn check_model_device(device: &Device, model: &ModelConfig) -> Result<(), ModelError> {
    if device != &Device::flex() {
        return Err(ModelError::DeviceMismatch("model"));
    }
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

#[derive(Clone, Copy)]
enum RotaryPositions<'a> {
    Uniform(usize),
    PerRow(&'a [Range<usize>]),
}

impl RotaryPositions<'_> {
    fn rotate(self, rope: &RotaryEncoding, projected: Tensor<4>) -> Tensor<4> {
        match self {
            Self::Uniform(start) => rope.apply(projected, start),
            Self::PerRow(spans) => {
                let [_, heads, width, dim] = projected.dims();
                let rows = spans
                    .iter()
                    .enumerate()
                    .map(|(row, span)| {
                        let length = span.len();
                        let valid =
                            projected
                                .clone()
                                .slice([row..row + 1, 0..heads, 0..length, 0..dim]);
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
        rope: &RotaryEncoding,
        heads: usize,
        positions: RotaryPositions<'_>,
    ) -> ProjectedQkv {
        let [batch, length, width] = input.dims();
        let split_heads = |features: Tensor<3>| {
            features
                .reshape([batch, length, heads, width / heads])
                .swap_dims(1, 2)
        };
        let query = split_heads(self.query.forward(input.clone()));
        let key = split_heads(self.key.forward(input.clone()));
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
        let expanded = self.ffn_in.forward(self.ffn_norm.forward(hidden.clone()));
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

    fn check_size(&self, qkv: [usize; 4], carries_prefix: bool) -> Result<(), ModelError> {
        let (planes, mode, learned, budget) = match self {
            Self::Exact { .. } => {
                let [batch, heads, length, _] = qkv;
                return check_buffer("exact attention scores", [batch, heads, length, length]);
            }
            Self::PaperRatio {
                planes,
                theta,
                budget,
            } => (planes, RaceMode::PaperRatio, theta.is_some(), *budget),
            Self::RepoBucketMean { planes, budget } => {
                (planes, RaceMode::RepoBucketMean, false, *budget)
            }
        };
        let shape = planes.lazy_shape().dims();
        let dimensions = if carries_prefix {
            checked_append_dimensions(qkv, shape, mode, learned, budget)
        } else {
            checked_reference_dimensions(qkv, shape, Some(mode), learned, budget)
        };
        dimensions.map(|_| ()).map_err(ModelError::Reference)
    }

    fn context(
        &self,
        qkv: ProjectedQkv,
        visibility: &Visibility<'_>,
        previous: Option<PrefixInput<'_>>,
        capture: &mut impl FnMut(Tensor<3>, Tensor<4>),
    ) -> Result<Tensor<4>, ModelError> {
        let ProjectedQkv { query, key, value } = qkv;
        let (planes, theta, mode, budget) = match self {
            Self::Exact { scale } => {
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
            Self::PaperRatio {
                planes,
                theta,
                budget,
            } => (
                planes.val(),
                theta.as_ref().map(Param::val),
                RaceMode::PaperRatio,
                *budget,
            ),
            Self::RepoBucketMean { planes, budget } => {
                (planes.val(), None, RaceMode::RepoBucketMean, *budget)
            }
        };
        let readout = theta.as_ref().map_or(
            ReferenceReadout::Fixed(mode),
            ReferenceReadout::LearnedPaperRatio,
        );
        let result = causal_forward(
            [query, key, value],
            &planes,
            visibility.valid,
            readout,
            budget,
            previous,
        );
        let CausalOutput {
            context,
            final_mass,
            final_weighted_values,
        } = result.map_err(ModelError::Reference)?;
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
}
