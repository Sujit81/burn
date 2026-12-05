//! Fixed-capacity cached Exact attention for verified model exports.

use std::{collections::TryReserveError, error::Error, fmt, ops::Range, path::Path};

use burn::tensor::{
    DType, Device, FloatDType, Int, Tensor, TensorData, TensorReadError,
    module::{AttentionCache, attention},
    ops::{AttentionModuleOptions, CausalAlignment},
};

#[cfg(feature = "native-cubecl-cuda")]
use crate::cache::place_cuda_decoder;
use crate::{
    artifact::load_model_bundle,
    cache::CacheModelIdentity,
    config::{AttentionConfig, ModelConfig, RunConfig},
    model::{Decoder, ExactCacheDevice, ExactCacheLogits, ModelError},
};

/// Failure to load, allocate, or append to the fixed-capacity Exact cache.
#[derive(Debug)]
pub enum ExactCacheError {
    UnsupportedAttention,
    UnsupportedDevice,
    SizeOverflow,
    LayerAllocation(TryReserveError),
    EmptyChunk,
    PositionLimit {
        start: usize,
        tokens: usize,
        limit: usize,
    },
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
    InvalidLayerCount {
        expected: usize,
        actual: usize,
    },
    InvalidLayerState {
        layer: usize,
    },
    FiniteCheck(TensorReadError),
    NonfiniteOutput,
}

impl fmt::Display for ExactCacheError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedAttention => {
                formatter.write_str("Exact cache requires an Exact export")
            }
            Self::UnsupportedDevice => formatter.write_str("Exact cache requires plain FP32 Flex"),
            Self::SizeOverflow => formatter.write_str("Exact cache size or index overflows"),
            Self::LayerAllocation(error) => {
                write!(formatter, "cannot reserve Exact cache layers ({error})")
            }
            Self::EmptyChunk => formatter.write_str("Exact cache requires at least one token ID"),
            Self::PositionLimit {
                start,
                tokens,
                limit,
            } => write!(
                formatter,
                "Exact cache cannot append {tokens} tokens at position {start} with capacity {limit}"
            ),
            Self::PaddingToken { index } => {
                write!(formatter, "Exact cache input contains PAD at index {index}")
            }
            Self::TokenOutsideVocabulary {
                id,
                index,
                vocab_size,
            } => write!(
                formatter,
                "Exact cache input token ID {id} at index {index} is outside vocabulary 0..{vocab_size}"
            ),
            Self::Model(error) => error.fmt(formatter),
            Self::InvalidLogits => {
                formatter.write_str("Exact cache logits must be FP32 [1,T,V] on the cache device")
            }
            Self::InvalidLayerCount { expected, actual } => write!(
                formatter,
                "Exact cache update returned {actual} layer states, expected {expected}"
            ),
            Self::InvalidLayerState { layer } => write!(
                formatter,
                "Exact cache update returned incompatible state for layer {layer}"
            ),
            Self::FiniteCheck(error) => {
                write!(formatter, "cannot read Exact cache finite check ({error})")
            }
            Self::NonfiniteOutput => {
                formatter.write_str("Exact cache update produced nonfinite logits or K/V")
            }
        }
    }
}

impl Error for ExactCacheError {}

#[derive(Debug)]
struct CacheLayout {
    shape: [usize; 4],
    logical_bytes: usize,
}

impl CacheLayout {
    fn checked(model: &ModelConfig) -> Result<Self, ExactCacheError> {
        let shape = [1, model.kv_heads, model.max_positions, model.head_dim];
        let logical_bytes = shape
            .into_iter()
            .chain([2, model.layers])
            .try_fold(DType::F32.size(), usize::checked_mul)
            .filter(|&bytes| bytes <= isize::MAX as usize)
            .ok_or(ExactCacheError::SizeOverflow)?;
        Ok(Self {
            shape,
            logical_bytes,
        })
    }
}

/// A native Exact export verified on plain FP32 Flex and placed on its selected device.
#[derive(Debug)]
pub struct VerifiedExactModel {
    decoder: Decoder,
    execution: ExactCacheDevice,
    identity: CacheModelIdentity,
    pad: u32,
    layout: CacheLayout,
}

impl VerifiedExactModel {
    /// Verify the model and tokenizer and check the fixed per-layer K/V capacity.
    pub fn load(directory: &Path) -> Result<Self, Box<dyn Error>> {
        let bundle = load_model_bundle(directory)?;
        if !matches!(
            bundle.decoder.run_config().attention,
            AttentionConfig::Exact {}
        ) {
            return Err(ExactCacheError::UnsupportedAttention.into());
        }
        let device = bundle.decoder.device();
        if device != Device::flex()
            || device.is_autodiff()
            || device.settings().float_dtype != FloatDType::F32
        {
            return Err(ExactCacheError::UnsupportedDevice.into());
        }
        let layout = CacheLayout::checked(bundle.decoder.model_config())?;
        Ok(Self {
            decoder: bundle.decoder,
            execution: ExactCacheDevice::Flex,
            identity: CacheModelIdentity {
                manifest_sha256: bundle.manifest_sha256,
                config_sha256: bundle.manifest.config.sha256,
                tokenizer_sha256: bundle.manifest.tokenizer.artifact.sha256,
            },
            pad: bundle.manifest.tokenizer.special_ids.pad,
            layout,
        })
    }

    /// Verify an Exact export on Flex, then load it for cached execution on CUDA.
    ///
    /// The verified model configuration, tokenizer and file identities are retained.
    /// CUDA compilation, device execution and parity are pending validation.
    #[cfg(feature = "native-cubecl-cuda")]
    pub fn load_cuda(directory: &Path, index: usize) -> Result<Self, Box<dyn Error>> {
        let mut model = Self::load(directory)?;
        model.decoder = place_cuda_decoder(model.decoder, index)?;
        model.execution = ExactCacheDevice::Cuda;
        Ok(model)
    }

    /// Verified manifest, configuration and tokenizer digests.
    pub fn identity(&self) -> &CacheModelIdentity {
        &self.identity
    }

    /// Active configuration, including the cache capacity `model.max_positions`.
    pub fn run_config(&self) -> &RunConfig {
        self.decoder.run_config()
    }

    /// Device shared by the decoder and its K/V buffers.
    pub fn device(&self) -> Device {
        self.decoder.device()
    }

    /// Persistent FP32 K/V payload for one request, excluding staging and workspace.
    pub fn logical_cache_bytes(&self) -> usize {
        self.layout.logical_bytes
    }

    /// Allocate independent zeroed K/V buffers for one unpadded, batch-one request.
    pub fn open_session(&self) -> Result<ExactCacheSession<'_>, ExactCacheError> {
        let count = self.decoder.model_config().layers;
        let device = self.device();
        let mut layers = Vec::new();
        layers
            .try_reserve_exact(count)
            .map_err(ExactCacheError::LayerAllocation)?;
        for _ in 0..count {
            layers.push(LayerKv {
                key: Tensor::zeros(self.layout.shape, (&device, DType::F32)),
                value: Tensor::zeros(self.layout.shape, (&device, DType::F32)),
            });
        }
        Ok(ExactCacheSession {
            model: self,
            layers,
            position: 0,
        })
    }
}

#[derive(Debug)]
struct LayerKv {
    key: Tensor<4>,
    value: Tensor<4>,
}

/// Exclusive session borrowing the same verified model for all of its appends.
#[derive(Debug)]
pub struct ExactCacheSession<'a> {
    model: &'a VerifiedExactModel,
    layers: Vec<LayerKv>,
    position: usize,
}

impl ExactCacheSession<'_> {
    /// Number of committed tokens and the next absolute position.
    pub fn position(&self) -> usize {
        self.position
    }

    /// Append supplied token IDs and return FP32 logits `[1,T,V]` for every new row.
    ///
    /// Each row predicts the following token and sees its own update and earlier tokens.
    /// A rejected append keeps the previous cursor and K/V. All rows use the vocabulary head.
    pub fn append(&mut self, tokens: &[u32]) -> Result<Tensor<3>, ExactCacheError> {
        self.append_rows(tokens, ExactCacheLogits::AllRows)
    }

    /// Append supplied token IDs and return FP32 next-token logits `[1,V]` from the last row.
    ///
    /// All new tokens update K/V. Only the last hidden row passes through the final norm and
    /// vocabulary head. A rejected append keeps the previous cursor and K/V.
    pub fn append_last(&mut self, tokens: &[u32]) -> Result<Tensor<2>, ExactCacheError> {
        Ok(self
            .append_rows(tokens, ExactCacheLogits::LastRow)?
            .squeeze_dim(1))
    }

    fn append_rows(
        &mut self,
        tokens: &[u32],
        projection: ExactCacheLogits,
    ) -> Result<Tensor<3>, ExactCacheError> {
        if tokens.is_empty() {
            return Err(ExactCacheError::EmptyChunk);
        }
        let start = self.position;
        let [_, heads, limit, width] = self.model.layout.shape;
        let end = start
            .checked_add(tokens.len())
            .filter(|&end| end <= limit)
            .ok_or(ExactCacheError::PositionLimit {
                start,
                tokens: tokens.len(),
                limit,
            })?;
        let vocab_size = self.model.decoder.model_config().vocab_size;
        for (index, &id) in tokens.iter().enumerate() {
            if id as usize >= vocab_size {
                return Err(ExactCacheError::TokenOutsideVocabulary {
                    id,
                    index,
                    vocab_size,
                });
            }
            if id == self.model.pad {
                return Err(ExactCacheError::PaddingToken { index });
            }
        }

        let length = i64::try_from(end).map_err(|_| ExactCacheError::SizeOverflow)?;
        let device = self.model.device();
        let cache =
            AttentionCache::new(Tensor::<1, Int>::from_data([length], (&device, DType::I64)));
        let ids: Vec<i64> = tokens.iter().copied().map(i64::from).collect();
        let input = Tensor::<2, Int>::from_data(
            TensorData::new(ids, [1, tokens.len()]),
            (&device, DType::I64),
        );
        let mut staged = Vec::new();
        staged
            .try_reserve_exact(self.layers.len())
            .map_err(ExactCacheError::LayerAllocation)?;
        let destination = [0..1, 0..heads, start..end, 0..width];
        let logits = self
            .model
            .decoder
            .infer_exact_chunk(
                input,
                start,
                self.model.execution,
                projection,
                |index, [query, key, value], scale| {
                    let old = &self.layers[index];
                    // Keep committed buffers live through validation. On CubeCL the pool,
                    // committed tensor and staged clone force copy-on-write. Flex also
                    // copies shared backing storage, so a write can copy the full capacity.
                    let updated = LayerKv {
                        key: old.key.clone().slice_assign(destination.clone(), key),
                        value: old.value.clone().slice_assign(destination.clone(), value),
                    };
                    let context = cached_context(query, &updated, &cache, scale);
                    staged.push(updated);
                    context
                },
            )
            .map_err(|error| ExactCacheError::Model(Box::new(error)))?;
        let logits_rows = match projection {
            ExactCacheLogits::AllRows => tokens.len(),
            ExactCacheLogits::LastRow => 1,
        };
        self.check_staged(&logits, logits_rows, &staged, start..end, &device)?;
        self.layers = staged;
        self.position = end;
        Ok(logits)
    }

    fn check_staged(
        &self,
        logits: &Tensor<3>,
        logits_rows: usize,
        staged: &[LayerKv],
        written: Range<usize>,
        device: &Device,
    ) -> Result<(), ExactCacheError> {
        let vocab_size = self.model.decoder.model_config().vocab_size;
        if !valid_output(logits, device, [1, logits_rows, vocab_size]) {
            return Err(ExactCacheError::InvalidLogits);
        }
        let expected = self.layers.len();
        if staged.len() != expected {
            return Err(ExactCacheError::InvalidLayerCount {
                expected,
                actual: staged.len(),
            });
        }
        let shape = self.model.layout.shape;
        for (layer, state) in staged.iter().enumerate() {
            if !valid_output(&state.key, device, shape)
                || !valid_output(&state.value, device, shape)
            {
                return Err(ExactCacheError::InvalidLayerState { layer });
            }
        }

        // The earlier prefix passed admission when written. Scan only the new slices.
        let [_, heads, _, width] = shape;
        let written = [0..1, 0..heads, written, 0..width];
        let finite = staged
            .iter()
            .fold(logits.clone().is_finite().all(), |finite, state| {
                finite
                    .bool_and(state.key.clone().slice(written.clone()).is_finite().all())
                    .bool_and(state.value.clone().slice(written.clone()).is_finite().all())
            });
        if !finite
            .try_into_scalar::<bool>()
            .map_err(ExactCacheError::FiniteCheck)?
        {
            return Err(ExactCacheError::NonfiniteOutput);
        }
        Ok(())
    }
}

fn valid_output<const RANK: usize>(
    tensor: &Tensor<RANK>,
    device: &Device,
    shape: [usize; RANK],
) -> bool {
    let actual_device = tensor.device();
    tensor.rank() == RANK
        && tensor.dims() == shape
        && tensor.dtype() == DType::F32
        && actual_device == *device
        && !actual_device.is_autodiff()
}

fn cached_context(
    query: Tensor<4>,
    staged: &LayerKv,
    cache: &AttentionCache,
    scale: f64,
) -> Tensor<4> {
    // The composed fallback scores over capacity and masks keys beyond the device-side length.
    attention(
        query,
        staged.key.clone(),
        staged.value.clone(),
        None,
        None,
        Some(cache.clone()),
        AttentionModuleOptions {
            scale: Some(scale),
            is_causal: true,
            causal_alignment: CausalAlignment::BottomRight,
            ..Default::default()
        },
    )
}

#[cfg(all(test, feature = "native-cubecl-cuda"))]
mod cuda_tests;

#[cfg(test)]
mod tests {
    use std::{
        fs,
        path::PathBuf,
        sync::atomic::{AtomicUsize, Ordering},
    };

    use burn::{
        backend::Flex,
        module::{Module, ModuleMapper, Param},
    };

    use super::*;
    use crate::{artifact::save_model_bundle, config::PaperBeta};

    pub(super) const TOKENIZER: &[u8] = include_bytes!("../fixtures/tokenizer.json");
    pub(super) const TOKENS: [u32; 8] = [1, 14, 29, 8, 41, 5, 2, 16];

    pub(super) struct Scratch(pub(super) PathBuf);

    impl Scratch {
        pub(super) fn create() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            loop {
                let index = NEXT.fetch_add(1, Ordering::Relaxed);
                let path =
                    std::env::temp_dir().join(format!("race-f01-{}-{index}", std::process::id()));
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

    pub(super) fn fixture(attention: AttentionConfig) -> Decoder {
        let mut config = RunConfig {
            attention,
            ..RunConfig::default()
        };
        config.model.width = 4;
        config.model.heads = 2;
        config.model.kv_heads = 2;
        config.model.head_dim = 2;
        config.model.rotary_dim = 2;
        config.model.layers = 2;
        config.model.ffn_width = 7;
        config.model.max_positions = 8;
        if matches!(attention, AttentionConfig::Exact {}) {
            config.execution.reference_budget_bytes = None;
        }
        Decoder::init(&config, &Device::flex(), 46, 91).unwrap()
    }

    pub(super) fn fp32<const RANK: usize>(tensor: Tensor<RANK>) -> Vec<f32> {
        assert_eq!(tensor.dtype(), DType::F32);
        tensor.into_data().try_to_vec::<f32>().unwrap()
    }

    pub(super) fn input(tokens: &[u32], device: &Device) -> Tensor<2, Int> {
        let ids: Vec<i64> = tokens.iter().copied().map(i64::from).collect();
        Tensor::from_data(
            TensorData::new(ids, [1, tokens.len()]),
            (device, DType::I64),
        )
    }

    fn assert_close(actual: &[f32], expected: &[f32]) -> f32 {
        assert_eq!(actual.len(), expected.len());
        let mut maximum = 0.0f32;
        for (index, (&a, &b)) in actual.iter().zip(expected).enumerate() {
            let difference = (a - b).abs();
            assert!(difference <= 2e-5, "element {index}: {a} vs {b}");
            maximum = maximum.max(difference);
        }
        maximum
    }

    fn payload(session: &ExactCacheSession<'_>) -> Vec<Vec<f32>> {
        assert_eq!(session.layers.len(), 2);
        let tensors: Vec<_> = session
            .layers
            .iter()
            .flat_map(|layer| [&layer.key, &layer.value])
            .map(|tensor| {
                assert_eq!(tensor.dims(), [1, 2, 8, 2]);
                let storage = tensor.clone().try_into_primitive::<Flex>().unwrap();
                assert!(storage.layout().is_contiguous());
                assert_eq!(storage.storage::<f32>().len(), 32);
                fp32(tensor.clone())
            })
            .collect();
        assert_eq!(
            tensors.iter().map(Vec::len).sum::<usize>() * DType::F32.size(),
            512
        );
        tensors
    }

    fn payload_bits(session: &ExactCacheSession<'_>) -> Vec<Vec<u32>> {
        payload(session)
            .into_iter()
            .map(|row| row.into_iter().map(f32::to_bits).collect())
            .collect()
    }

    #[test]
    fn exact_cached_bottom_right_uses_post_write_length_and_ignores_capacity_tail() {
        let device = Device::flex();
        let states = LayerKv {
            key: Tensor::zeros([1, 1, 6, 1], &device),
            value: Tensor::from_data(
                [[[[2.0f32], [4.0], [8.0], [16.0], [1024.0], [2048.0]]]],
                &device,
            ),
        };
        let query = Tensor::zeros([1, 1, 2, 1], &device);
        let lengths = AttentionCache::new(Tensor::from_data([4i64], (&device, DType::I64)));
        // Zero scores give a uniform average. With two prior keys, the first new
        // query sees three values and the second sees four, including its own value.
        let attended = cached_context(query, &states, &lengths, 1.0);
        assert_close(&fp32(attended), &[14.0 / 3.0, 30.0 / 4.0]);
    }

    #[test]
    fn exact_cached_uneven_chunks_and_single_tokens_match_ordinary_forward() {
        let scratch = Scratch::create();
        let export = scratch.0.join("exact");
        save_model_bundle(&export, &fixture(AttentionConfig::Exact {}), TOKENIZER).unwrap();
        let model = VerifiedExactModel::load(&export).unwrap();
        assert_eq!(model.run_config().model.max_positions, 8);
        assert_eq!(model.logical_cache_bytes(), 512);
        let device = model.decoder.device();
        let full_input = input(&TOKENS, &device);
        let ordinary = fp32(model.decoder.forward(full_input.clone(), None, 0).unwrap());

        // Trace full-sequence projections while each layer uses ordinary causal attention.
        let mut full_kv = Vec::new();
        let trace = model
            .decoder
            .infer_exact_chunk(
                full_input,
                0,
                ExactCacheDevice::Flex,
                ExactCacheLogits::AllRows,
                |_, [query, key, value], scale| {
                    full_kv.extend([fp32(key.clone()), fp32(value.clone())]);
                    attention(
                        query,
                        key,
                        value,
                        None,
                        None,
                        None,
                        AttentionModuleOptions {
                            scale: Some(scale),
                            is_causal: true,
                            ..Default::default()
                        },
                    )
                },
            )
            .unwrap();
        assert_close(&fp32(trace), &ordinary);

        let mut chunked = model.open_session().unwrap();
        let mut previous = payload(&chunked);
        assert!(previous.iter().flatten().all(|value| value.to_bits() == 0));
        let mut max_chunk_error = 0.0f32;
        let mut max_kv_error = 0.0f32;
        for end in [2, 5, 6, 8] {
            let start = chunked.position();
            let chunk = chunked.append(&TOKENS[start..end]).unwrap();
            assert_eq!(chunk.dims(), [1, end - start, 64]);
            assert_eq!(chunked.position(), end);
            let logits = fp32(chunk);
            max_chunk_error =
                max_chunk_error.max(assert_close(&logits, &ordinary[start * 64..end * 64]));
            if start == 2 {
                let mut branch = model.open_session().unwrap();
                branch.append(&TOKENS[..start]).unwrap();
                let changed = fp32(branch.append(&[TOKENS[2], TOKENS[3], 11]).unwrap());
                assert_close(&logits[..128], &changed[..128]);
                assert!(
                    logits[128..]
                        .iter()
                        .zip(&changed[128..])
                        .any(|(a, b)| (a - b).abs() > 1e-3)
                );
            }

            let current = payload(&chunked);
            assert_eq!(current.len(), full_kv.len());
            for ((actual, earlier), expected) in current.iter().zip(&previous).zip(&full_kv) {
                for ((actual_head, earlier_head), expected_head) in actual
                    .as_chunks::<16>()
                    .0
                    .iter()
                    .zip(earlier.as_chunks::<16>().0)
                    .zip(expected.as_chunks::<16>().0)
                {
                    assert!(
                        actual_head[..2 * start]
                            .iter()
                            .zip(&earlier_head[..2 * start])
                            .all(|(a, b)| a.to_bits() == b.to_bits())
                    );
                    max_kv_error = max_kv_error.max(assert_close(
                        &actual_head[..2 * end],
                        &expected_head[..2 * end],
                    ));
                    assert!(
                        actual_head[2 * end..]
                            .iter()
                            .all(|value| value.to_bits() == 0)
                    );
                }
            }
            previous = current;
        }

        let mut single = model.open_session().unwrap();
        let mut max_single_error = 0.0f32;
        for (position, token) in TOKENS.into_iter().enumerate() {
            let logits = single.append(&[token]).unwrap();
            assert_eq!(logits.dims(), [1, 1, 64]);
            assert_eq!(single.position(), position + 1);
            max_single_error = max_single_error.max(assert_close(
                &fp32(logits),
                &ordinary[position * 64..(position + 1) * 64],
            ));
        }
        let committed = payload_bits(&chunked);
        assert!(matches!(
            chunked.append(&[4]),
            Err(ExactCacheError::PositionLimit {
                start: 8,
                tokens: 1,
                limit: 8
            })
        ));
        assert_eq!(chunked.position(), 8);
        assert_eq!(payload_bits(&chunked), committed);
        eprintln!(
            "Exact cache maximum absolute errors, chunk logits {max_chunk_error:e}, K/V {max_kv_error:e}, single logits {max_single_error:e}"
        );
    }

    #[test]
    fn exact_last_row_projection_matches_all_rows_and_preserves_continuation() {
        let scratch = Scratch::create();
        let path = scratch.0.join("exact");
        save_model_bundle(&path, &fixture(AttentionConfig::Exact {}), TOKENIZER).unwrap();
        let model = VerifiedExactModel::load(&path).unwrap();
        assert_eq!(model.device(), Device::flex());
        let mut all = model.open_session().unwrap();
        let mut last = model.open_session().unwrap();
        let vocab = model.run_config().model.vocab_size;
        for end in [2, 5, 6] {
            let tokens = &TOKENS[last.position()..end];
            let all_rows = fp32(all.append(tokens).unwrap());
            let next = last.append_last(tokens).unwrap();
            assert_eq!(next.dims(), [1, vocab]);
            assert_close(&fp32(next), &all_rows[(tokens.len() - 1) * vocab..]);
            assert_eq!(last.position(), end);
            assert_eq!(payload_bits(&last), payload_bits(&all));
        }
        let remaining = &TOKENS[last.position()..];
        assert_close(
            &fp32(last.append(remaining).unwrap()),
            &fp32(all.append(remaining).unwrap()),
        );
        assert_eq!(last.position(), TOKENS.len());
        assert_eq!(payload_bits(&last), payload_bits(&all));
    }

    #[test]
    fn exact_last_row_admission_checks_all_written_keys_and_values() {
        let scratch = Scratch::create();
        let path = scratch.0.join("exact");
        save_model_bundle(&path, &fixture(AttentionConfig::Exact {}), TOKENIZER).unwrap();
        let model = VerifiedExactModel::load(&path).unwrap();
        let mut session = model.open_session().unwrap();
        session.append_last(&TOKENS[..2]).unwrap();
        let device = model.device();
        let mut staged = model.open_session().unwrap().layers;
        staged[1].value = Tensor::zeros([1, 2, 8, 2], (&device, DType::F32)).slice_assign(
            [0..1, 0..2, 2..3, 0..2],
            Tensor::full([1, 2, 1, 2], f32::NAN, (&device, DType::F32)),
        );
        let finite_last_logits = Tensor::zeros([1, 1, 64], (&device, DType::F32));
        assert!(matches!(
            session.check_staged(&finite_last_logits, 1, &staged, 2..5, &device),
            Err(ExactCacheError::NonfiniteOutput)
        ));
    }

    pub(super) struct PoisonToken;

    impl ModuleMapper for PoisonToken {
        fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
            if param.lazy_shape().as_slice() == [64, 4] {
                return param.map(|embedding| {
                    let poison = Tensor::full([1, 4], f32::NAN, (&embedding.device(), DType::F32));
                    embedding.slice_assign([63..64, 0..4], poison)
                });
            }
            param
        }
    }

    #[test]
    fn exact_cache_rejects_nonexact_export_and_keeps_committed_prefix_on_failure() {
        let scratch = Scratch::create();
        let race = scratch.0.join("race");
        let paper = fixture(AttentionConfig::RacePaperRatio {
            semantics_version: 1,
            tables: 2,
            planes_per_table: 2,
            beta: PaperBeta::Fixed {},
        });
        save_model_bundle(&race, &paper, TOKENIZER).unwrap();
        let error = VerifiedExactModel::load(&race).unwrap_err();
        assert!(matches!(
            error.downcast_ref::<ExactCacheError>(),
            Some(ExactCacheError::UnsupportedAttention)
        ));

        let mut impossible = paper.model_config().clone();
        impossible.layers = usize::MAX;
        assert!(matches!(
            CacheLayout::checked(&impossible),
            Err(ExactCacheError::SizeOverflow)
        ));

        let exact = scratch.0.join("exact");
        let poisoned = fixture(AttentionConfig::Exact {}).map(&mut PoisonToken);
        let mut tokenizer: serde_json::Value = serde_json::from_slice(TOKENIZER).unwrap();
        tokenizer["special_ids"]["pad"] = 9.into();
        tokenizer["vocabulary"].as_array_mut().unwrap().swap(0, 9);
        save_model_bundle(&exact, &poisoned, &serde_json::to_vec(&tokenizer).unwrap()).unwrap();
        let model = VerifiedExactModel::load(&exact).unwrap();
        let mut session = model.open_session().unwrap();
        session.append(&[1, 0]).unwrap();
        let committed = payload_bits(&session);
        assert!(matches!(
            session.append(&[]),
            Err(ExactCacheError::EmptyChunk)
        ));
        assert!(matches!(
            session.append(&[4, 9]),
            Err(ExactCacheError::PaddingToken { index: 1 })
        ));
        assert!(matches!(
            session.append(&[4, 64]),
            Err(ExactCacheError::TokenOutsideVocabulary {
                id: 64,
                index: 1,
                vocab_size: 64
            })
        ));
        assert!(matches!(
            session.append(&[4, 63]),
            Err(ExactCacheError::NonfiniteOutput)
        ));
        assert_eq!(session.position(), 2);
        assert_eq!(payload_bits(&session), committed);
        let retry = session.append(&[4, 5]).unwrap();
        let valid = input(&[1, 0, 4, 5], &model.decoder.device());
        let ordinary = model.decoder.forward(valid, None, 0).unwrap();
        assert_close(&fp32(retry), &fp32(ordinary)[128..]);
    }
}
