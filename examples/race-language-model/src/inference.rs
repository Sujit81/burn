//! Checked logits and generation from verified model bundles.

use burn::{
    serde::Serialize,
    tensor::{DType, Device, Int, Tensor, TensorData},
};
use rand::{RngExt, SeedableRng, rngs::StdRng};
use std::{borrow::Cow, cmp::Ordering, error::Error, fs, mem, path::Path};

use crate::{
    artifact::load_model_bundle,
    cache::{CacheError, CacheReadoutPreference, PrefillError, SessionId, VerifiedRaceModel},
    config::{AttentionConfig, PaperBeta},
    data::{SpecialIds, Tokenizer},
    model::Decoder,
};
#[cfg(feature = "autodiff")]
use crate::{artifact::save_model_bundle, checkpoint::load_checkpoint, data::sha256};

/// Attention profile selected by the saved configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum, Serialize)]
#[serde(crate = "burn::serde", rename_all = "kebab-case")]
pub enum InferenceMode {
    Exact,
    PaperRatioFixed,
    PaperRatioLearned,
    RepoBucketMean,
}

impl From<AttentionConfig> for InferenceMode {
    fn from(attention: AttentionConfig) -> Self {
        match attention {
            AttentionConfig::Exact {} => Self::Exact,
            AttentionConfig::RacePaperRatio {
                beta: PaperBeta::Fixed {},
                ..
            } => Self::PaperRatioFixed,
            AttentionConfig::RacePaperRatio {
                beta: PaperBeta::Learned {},
                ..
            } => Self::PaperRatioLearned,
            AttentionConfig::RaceRepoBucketMean { .. } => Self::RepoBucketMean,
        }
    }
}

/// How a pretokenized RACE prompt handles the verified tokenizer's BOS ID.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BosPolicy {
    /// Use the supplied IDs in order. At least one token is required.
    AsProvided,
    /// Insert BOS before a prompt with no leading BOS. Empty input becomes BOS-only.
    PrependIfMissing,
}

/// Pretokenized IDs or raw completion text for the bundle's whitespace tokenizer.
pub enum GenerationPrompt<'a> {
    Tokens { ids: &'a [u32], bos: BosPolicy },
    Text(&'a str),
}

/// Select the next token by score or a seeded filtered distribution.
#[derive(Clone, Copy, Debug)]
pub enum SamplingPolicy {
    Greedy,
    Temperature {
        temperature: f64,
        top_k: Option<usize>,
        top_p: Option<f64>,
        seed: u64,
    },
}

/// The first terminal condition in EOS, stop-sequence, token-limit and context-limit order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(crate = "burn::serde", rename_all = "snake_case")]
pub enum StopReason {
    Eos,
    StopSequence,
    TokenLimit,
    ContextLimit,
}

/// One-shot completion and actual number of tokens consumed by the discarded session.
#[derive(Debug, Serialize)]
#[serde(crate = "burn::serde")]
pub struct GenerationReport {
    pub mode: InferenceMode,
    pub manifest_sha256: String,
    pub tokenizer_sha256: String,
    /// All sampled IDs, including EOS or the token that completed a stop sequence.
    pub generated_ids: Vec<u32>,
    /// Generated text up to the first stop sequence, excluding the sequence itself.
    pub text: String,
    pub prompt_token_count: usize,
    pub stop_reason: StopReason,
    pub committed_position: usize,
    pub logical_cache_bytes: usize,
}

/// Generate one completion using the bundle's own tokenizer and sealed RACE cache.
///
/// Sampling excludes the verified PAD and BOS IDs. The last emitted token, including EOS,
/// is returned with the completion. Only tokens needed to produce later logits are consumed.
pub fn generate_model_bundle(
    directory: &Path,
    prompt: GenerationPrompt<'_>,
    max_new_tokens: usize,
    policy: SamplingPolicy,
) -> Result<GenerationReport, Box<dyn Error>> {
    generate_model_bundle_with_readout(
        directory,
        prompt,
        max_new_tokens,
        policy,
        CacheReadoutPreference::Composed,
    )
}

/// Generate one completion with the selected cache readout and the bundle's attention mode.
pub fn generate_model_bundle_with_readout(
    directory: &Path,
    prompt: GenerationPrompt<'_>,
    max_new_tokens: usize,
    policy: SamplingPolicy,
    readout: CacheReadoutPreference,
) -> Result<GenerationReport, Box<dyn Error>> {
    generate_with_loader(prompt, max_new_tokens, policy, || {
        VerifiedRaceModel::load_with_preference(directory, readout)
    })
}

/// Generate one completion on an explicitly selected CUDA device.
///
/// This uses the bundle's original attention mode and tokenizer. CUDA support requires
/// the `native-cubecl-cuda` feature and remains pending device verification.
pub fn generate_model_bundle_cuda(
    directory: &Path,
    device_index: usize,
    prompt: GenerationPrompt<'_>,
    max_new_tokens: usize,
    policy: SamplingPolicy,
) -> Result<GenerationReport, Box<dyn Error>> {
    generate_with_loader(prompt, max_new_tokens, policy, || {
        #[cfg(feature = "native-cubecl-cuda")]
        {
            VerifiedRaceModel::load_cuda(directory, device_index)
        }
        #[cfg(not(feature = "native-cubecl-cuda"))]
        {
            let _ = (directory, device_index);
            Err("CUDA generation requires the native-cubecl-cuda feature".into())
        }
    })
}

fn generate_with_loader(
    prompt: GenerationPrompt<'_>,
    max_new_tokens: usize,
    policy: SamplingPolicy,
    load: impl FnOnce() -> Result<VerifiedRaceModel, Box<dyn Error>>,
) -> Result<GenerationReport, Box<dyn Error>> {
    let sampler = generation_sampler(max_new_tokens, policy)?;
    let model = load()?;
    let (mut cursor, tokens) =
        GenerationCursor::with_sampler(&model, prompt, max_new_tokens, sampler, Vec::new())?;
    let mut session = model.open_session(SessionId(0))?;
    let stamp = session.stamp();
    let mut logits = model.prefill(&mut session, &stamp, &tokens, BosPolicy::AsProvided)?;
    loop {
        match cursor.advance(logits, session.position())? {
            GenerationStep::Continue {
                token,
                delta: _delta,
            } => {
                let stamp = session.stamp();
                logits = model.decode_one(&mut session, &stamp, token)?;
            }
            GenerationStep::Done {
                report,
                delta: _delta,
            } => return Ok(report),
        }
    }
}

fn generation_sampler(
    max_new_tokens: usize,
    policy: SamplingPolicy,
) -> Result<Option<StochasticSampler>, Box<dyn Error>> {
    if max_new_tokens == 0 {
        return Err("max-new-tokens must be positive".into());
    }
    StochasticSampler::from_policy(policy)
}

pub(crate) enum GenerationStep {
    Continue {
        token: u32,
        delta: String,
    },
    Done {
        delta: String,
        report: GenerationReport,
    },
}

/// Request-local sampling and text state shared by one-shot and scheduled generation.
pub(crate) struct GenerationCursor {
    model: VerifiedRaceModel,
    tokenizer: Tokenizer,
    sampler: Option<StochasticSampler>,
    max_new_tokens: usize,
    prompt_token_count: usize,
    generated_ids: Vec<u32>,
    text: String,
    stop_text: StopText,
    finished: bool,
}

impl GenerationCursor {
    /// Validate a request and return the encoded prompt ready for submission.
    #[cfg(any(feature = "service", test))]
    pub(crate) fn new(
        model: &VerifiedRaceModel,
        prompt: GenerationPrompt<'_>,
        max_new_tokens: usize,
        policy: SamplingPolicy,
        stops: Vec<String>,
    ) -> Result<(Self, Vec<u32>), Box<dyn Error>> {
        let sampler = generation_sampler(max_new_tokens, policy)?;
        Self::with_sampler(model, prompt, max_new_tokens, sampler, stops)
    }

    fn with_sampler(
        model: &VerifiedRaceModel,
        prompt: GenerationPrompt<'_>,
        max_new_tokens: usize,
        sampler: Option<StochasticSampler>,
        stops: Vec<String>,
    ) -> Result<(Self, Vec<u32>), Box<dyn Error>> {
        let stop_text = StopText::new(stops)?;
        let tokenizer = Tokenizer::parse(model.tokenizer_bytes())?;
        let (tokens, bos_policy) = match prompt {
            GenerationPrompt::Tokens { ids, bos } => (Cow::Borrowed(ids), bos),
            GenerationPrompt::Text(text) => (
                Cow::Owned(tokenizer.encode_prompt(text)?),
                BosPolicy::AsProvided,
            ),
        };
        let bos = tokenizer.special_ids().bos;
        let prepend = bos_policy == BosPolicy::PrependIfMissing && tokens.first() != Some(&bos);
        let prompt_token_count = tokens
            .len()
            .checked_add(usize::from(prepend))
            .ok_or(PrefillError::Cache(CacheError::PositionOverflow))?;
        let limit = model.run_config().model.max_positions;
        if prompt_token_count > limit {
            return Err(PrefillError::Cache(CacheError::PositionLimit {
                end: prompt_token_count,
                limit,
            })
            .into());
        }
        if prompt_token_count == 0 {
            return Err(PrefillError::EmptyPrompt.into());
        }
        model.check_tokens(&tokens)?;
        let mut tokens = tokens.into_owned();
        if prepend {
            tokens.insert(0, bos);
        }

        let cursor = Self {
            model: model.clone(),
            tokenizer,
            sampler,
            max_new_tokens,
            prompt_token_count,
            generated_ids: Vec::new(),
            text: String::new(),
            stop_text,
            finished: false,
        };
        Ok((cursor, tokens))
    }

    /// Sample from final-prompt or post-decode logits. A terminal token is never sent to decode.
    pub(crate) fn advance(
        &mut self,
        logits: Tensor<2>,
        committed_position: usize,
    ) -> Result<GenerationStep, Box<dyn Error>> {
        if self.finished {
            return Err("generation has already finished".into());
        }
        if committed_position != self.prompt_token_count + self.generated_ids.len() {
            return Err("generation logits do not match the committed token position".into());
        }
        let limit = self.model.run_config().model.max_positions;
        if committed_position == limit {
            return Ok(self.finish(String::new(), StopReason::ContextLimit, committed_position));
        }

        let special_ids = self.tokenizer.special_ids();
        let scores = logits.try_into_data()?.try_to_vec::<f32>()?;
        let token = select_token(&scores, special_ids, self.sampler.as_mut())?;
        let (delta, reason) = if token == special_ids.eos {
            (String::new(), Some(StopReason::Eos))
        } else {
            let word = self.tokenizer.completion_word(token)?;
            let (delta, matched) = self.stop_text.push(word, !self.generated_ids.is_empty());
            let reason = if matched {
                Some(StopReason::StopSequence)
            } else if self.generated_ids.len() + 1 == self.max_new_tokens {
                Some(StopReason::TokenLimit)
            } else if committed_position + 1 == limit {
                Some(StopReason::ContextLimit)
            } else {
                None
            };
            (delta, reason)
        };
        self.generated_ids.push(token);
        match reason {
            Some(reason) => Ok(self.finish(delta, reason, committed_position)),
            None => {
                self.text.push_str(&delta);
                Ok(GenerationStep::Continue { token, delta })
            }
        }
    }

    fn finish(
        &mut self,
        mut delta: String,
        stop_reason: StopReason,
        committed_position: usize,
    ) -> GenerationStep {
        // A complete match has already discarded its suffix. Other endings release it.
        delta.push_str(&mem::take(&mut self.stop_text.pending));
        self.text.push_str(&delta);
        self.finished = true;
        GenerationStep::Done {
            delta,
            report: GenerationReport {
                mode: self.model.run_config().attention.into(),
                manifest_sha256: self.model.identity().manifest_sha256.clone(),
                tokenizer_sha256: self.model.identity().tokenizer_sha256.clone(),
                generated_ids: mem::take(&mut self.generated_ids),
                text: mem::take(&mut self.text),
                prompt_token_count: self.prompt_token_count,
                stop_reason,
                committed_position,
                logical_cache_bytes: self.model.layout().logical_bytes,
            },
        }
    }
}

struct StopText {
    stops: Vec<String>,
    max_stop_bytes: usize,
    pending: String,
}

impl StopText {
    fn new(stops: Vec<String>) -> Result<Self, Box<dyn Error>> {
        if stops.iter().any(String::is_empty) {
            return Err("stop sequences must be nonempty".into());
        }
        let max_stop_bytes = stops.iter().map(String::len).max().unwrap_or(0);
        Ok(Self {
            stops,
            max_stop_bytes,
            pending: String::new(),
        })
    }

    fn push(&mut self, word: &str, separator: bool) -> (String, bool) {
        if separator {
            self.pending.push(' ');
        }
        self.pending.push_str(word);

        // Stop on the first decoding step with a complete match, at the earliest matching byte.
        if let Some(start) = self
            .stops
            .iter()
            .filter_map(|stop| self.pending.find(stop))
            .min()
        {
            self.pending.truncate(start);
            return (mem::take(&mut self.pending), true);
        }

        // A future match can only start in the longest suffix that is a proper stop prefix.
        // Use character boundaries both when retaining the suffix and when emitting it later.
        let keep_from = self
            .pending
            .char_indices()
            .rev()
            .map(|(start, _)| start)
            .take_while(|&start| self.pending.len() - start < self.max_stop_bytes)
            .filter(|&start| {
                self.stops
                    .iter()
                    .any(|stop| stop.starts_with(&self.pending[start..]))
            })
            .last()
            .unwrap_or(self.pending.len());
        let suffix = self.pending.split_off(keep_from);
        (mem::replace(&mut self.pending, suffix), false)
    }
}

struct StochasticSampler {
    temperature: f64,
    top_k: Option<usize>,
    top_p: Option<f64>,
    rng: StdRng,
}

impl StochasticSampler {
    fn from_policy(policy: SamplingPolicy) -> Result<Option<Self>, Box<dyn Error>> {
        let SamplingPolicy::Temperature {
            temperature,
            top_k,
            top_p,
            seed,
        } = policy
        else {
            return Ok(None);
        };
        if !temperature.is_finite() || temperature <= 0.0 {
            return Err("temperature must be finite and positive".into());
        }
        if top_k == Some(0) {
            return Err("top-k must be positive".into());
        }
        if top_p.is_some_and(|p| !(p > 0.0 && p <= 1.0)) {
            return Err("top-p must be finite and in (0, 1]".into());
        }
        Ok(Some(Self {
            temperature,
            top_k,
            top_p,
            rng: StdRng::seed_from_u64(seed),
        }))
    }

    fn choose(&mut self, mut candidates: Vec<(u32, f64)>) -> u32 {
        candidates.sort_unstable_by(score_order);
        if let Some(k) = self.top_k {
            candidates.truncate(k);
        }
        let maximum = candidates[0].1;
        for (_, weight) in &mut candidates {
            *weight = ((*weight - maximum) / self.temperature).exp();
        }
        if let Some(p) = self.top_p {
            let threshold = p * candidates.iter().map(|(_, weight)| weight).sum::<f64>();
            let mut cumulative = 0.0;
            let crossing = candidates.iter().position(|(_, weight)| {
                cumulative += weight;
                cumulative >= threshold
            });
            if let Some(index) = crossing {
                candidates.truncate(index + 1);
            }
        }

        let total = candidates.iter().map(|(_, weight)| weight).sum::<f64>();
        let target = self.rng.random::<f64>() * total;
        let mut cumulative = 0.0;
        let mut last_positive = candidates[0].0;
        for (id, weight) in candidates {
            cumulative += weight;
            if cumulative > target {
                return id;
            }
            if weight > 0.0 {
                last_positive = id;
            }
        }
        // A draw can round up to the total at the last representable boundary.
        last_positive
    }
}

fn score_order(left: &(u32, f64), right: &(u32, f64)) -> Ordering {
    // Scores are finite. Numeric equality includes both signed zeros.
    right
        .1
        .partial_cmp(&left.1)
        .unwrap()
        .then_with(|| left.0.cmp(&right.0))
}

fn select_token(
    logits: &[f32],
    special_ids: SpecialIds,
    sampler: Option<&mut StochasticSampler>,
) -> Result<u32, Box<dyn Error>> {
    if logits.iter().any(|score| !score.is_finite()) {
        return Err("model produced non-finite generation logits".into());
    }
    let candidates = logits
        .iter()
        .copied()
        .enumerate()
        .map(|(id, score)| (id as u32, f64::from(score)))
        .filter(|&(id, _)| id != special_ids.pad && id != special_ids.bos);
    match sampler {
        None => candidates.min_by(score_order).map(|(id, _)| id),
        Some(sampler) => {
            let candidates: Vec<_> = candidates.collect();
            (!candidates.is_empty()).then(|| sampler.choose(candidates))
        }
    }
    .ok_or_else(|| "generation requires at least one eligible token".into())
}

/// Finite FP32 next-token logits in vocabulary index order.
#[derive(Debug, Serialize)]
#[serde(crate = "burn::serde")]
pub struct PromptLogits {
    pub mode: InferenceMode,
    pub attention: AttentionConfig,
    pub start_position: usize,
    pub token_count: usize,
    pub logits: Vec<f32>,
}

/// Final-position logits and identities from a verified model export.
#[derive(Debug, Serialize)]
#[serde(crate = "burn::serde")]
pub struct ModelLogits {
    #[serde(flatten)]
    pub scores: PromptLogits,
    pub manifest_sha256: String,
    pub tokenizer_sha256: String,
}

/// Score one pretokenized prompt on plain Flex from an empty attention history.
///
/// All IDs and absolute positions are checked on the host before creating a prompt tensor.
/// The full causal forward uses the requested offset. Only the last row is read back.
pub fn prompt_logits(
    model: &Decoder,
    tokens: &[u32],
    start_position: usize,
) -> Result<PromptLogits, Box<dyn Error>> {
    let config = model.run_config();
    let token_count = tokens.len();
    if token_count == 0 {
        return Err("prompt must contain at least one token ID".into());
    }
    if start_position
        .checked_add(token_count)
        .is_none_or(|end| end > config.model.max_positions)
    {
        return Err(format!(
            "prompt positions start at {start_position} with length {token_count}, exceeding model limit {}",
            config.model.max_positions
        ).into());
    }
    for (position, &id) in tokens.iter().enumerate() {
        if id as usize >= config.model.vocab_size {
            return Err(format!(
                "prompt token ID {id} at index {position} is outside model vocabulary 0..{}",
                config.model.vocab_size
            )
            .into());
        }
    }
    let device = model.device();
    if device != Device::flex() || device.is_autodiff() {
        return Err("prompt inference requires a plain Flex decoder".into());
    }

    let ids: Vec<i64> = tokens.iter().copied().map(i64::from).collect();
    let inputs = Tensor::<2, Int>::from_data(
        TensorData::new(ids, [1, token_count]),
        (&device, DType::I64),
    );
    let logits = model
        .forward(inputs, None, start_position)?
        .slice([0..1, token_count - 1..token_count])
        .reshape([config.model.vocab_size]);
    if logits.dtype() != DType::F32 {
        return Err("model logits must be FP32".into());
    }
    let logits = logits.try_into_data()?.try_to_vec::<f32>()?;
    if logits.iter().any(|logit| !logit.is_finite()) {
        return Err("model produced non-finite final-position logits".into());
    }
    Ok(PromptLogits {
        mode: config.attention.into(),
        attention: config.attention,
        start_position,
        token_count,
        logits,
    })
}

/// Verify a model export, check optional caller expectations, and score a prompt.
pub fn score_model_bundle(
    directory: &Path,
    tokens: &[u32],
    start_position: usize,
    expected_mode: Option<InferenceMode>,
    expected_tokenizer: Option<&Path>,
) -> Result<ModelLogits, Box<dyn Error>> {
    let bundle = load_model_bundle(directory)?;
    let mode = InferenceMode::from(bundle.manifest.attention);
    if let Some(expected) = expected_mode
        && expected != mode
    {
        return Err(format!(
            "attention mode mismatch: expected {expected:?}, bundle uses {mode:?}"
        )
        .into());
    }
    if let Some(path) = expected_tokenizer {
        let expected = fs::read(path).map_err(|error| {
            format!(
                "cannot read expected tokenizer '{}': {error}",
                path.display()
            )
        })?;
        if expected != bundle.tokenizer_bytes {
            return Err("expected tokenizer bytes differ from the model bundle tokenizer".into());
        }
    }
    Ok(ModelLogits {
        scores: prompt_logits(&bundle.decoder, tokens, start_position)?,
        manifest_sha256: bundle.manifest_sha256,
        tokenizer_sha256: bundle.manifest.tokenizer.artifact.sha256,
    })
}

/// Identity and optional source logits for a completed checkpoint export.
#[cfg(feature = "autodiff")]
#[derive(Debug, Serialize)]
#[serde(crate = "burn::serde")]
pub struct ExportReport {
    pub mode: InferenceMode,
    pub attention: AttentionConfig,
    pub manifest_sha256: String,
    pub tokenizer_sha256: String,
    pub source_completed_epochs: usize,
    pub source_optimizer_steps: usize,
    pub source_probe: Option<PromptLogits>,
}

/// Validate the completed checkpoint and publish its weights as a model-only bundle.
///
/// A requested source probe is evaluated on the checkpoint's plain decoder before publication.
#[cfg(feature = "autodiff")]
pub fn export_checkpoint(
    checkpoint: &Path,
    output: &Path,
    probe: Option<(&[u32], usize)>,
) -> Result<ExportReport, Box<dyn Error>> {
    use burn::module::Module;

    let source = load_checkpoint(checkpoint)?;
    let model = source.model.valid();
    let source_probe = probe
        .map(|(tokens, start)| prompt_logits(&model, tokens, start))
        .transpose()?;
    let manifest = save_model_bundle(output, &model, &source.tokenizer_bytes)?;
    let manifest_bytes = fs::read(&manifest).map_err(|error| {
        format!(
            "cannot read export manifest '{}': {error}",
            manifest.display()
        )
    })?;
    let attention = model.run_config().attention;
    Ok(ExportReport {
        mode: attention.into(),
        attention,
        manifest_sha256: sha256(&manifest_bytes),
        tokenizer_sha256: source.progress.tokenizer_sha256,
        source_completed_epochs: source.progress.completed_epochs,
        source_optimizer_steps: source.progress.optimizer_steps,
        source_probe,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        artifact::save_model_bundle,
        config::{ModelConfig, RunConfig},
    };
    use burn::module::{Module, ModuleMapper, Param};
    use std::{
        path::PathBuf,
        sync::atomic::{AtomicUsize, Ordering},
    };

    struct Scratch(PathBuf);

    impl Scratch {
        fn create(label: &str) -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            loop {
                let index = NEXT.fetch_add(1, Ordering::Relaxed);
                let path = std::env::temp_dir()
                    .join(format!("race-{label}-{}-{index}", std::process::id()));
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

    fn model_config() -> RunConfig {
        RunConfig {
            model: ModelConfig {
                width: 4,
                heads: 2,
                kv_heads: 2,
                head_dim: 2,
                layers: 2,
                ffn_width: 7,
                vocab_size: 64,
                max_positions: 8,
                rotary_dim: 2,
                rotary_base: 10_000.0,
            },
            attention: AttentionConfig::RacePaperRatio {
                semantics_version: 1,
                tables: 2,
                planes_per_table: 2,
                beta: PaperBeta::Learned {},
            },
            ..RunConfig::default()
        }
    }

    #[test]
    fn prompt_rejects_empty_ids_and_invalid_absolute_positions() {
        let model = Decoder::init(&model_config(), &Device::flex(), 23, 56).unwrap();
        for (tokens, start, reason) in [
            (&[][..], 0, "at least one token"),
            (&[1, 64], 0, "outside model vocabulary"),
            (&[u32::MAX], 0, "outside model vocabulary"),
            (&[1, 2, 3], 6, "exceeding model limit"),
            (&[1], usize::MAX, "exceeding model limit"),
        ] {
            let error = prompt_logits(&model, tokens, start).unwrap_err();
            assert!(error.to_string().contains(reason), "{error}");
        }
        let output = prompt_logits(&model, &[1, 4, 63], 5).unwrap();
        assert_eq!((output.start_position, output.token_count), (5, 3));
        assert_eq!(output.mode, InferenceMode::PaperRatioLearned);
        let full = model
            .forward(Tensor::from_data([[1, 4, 63]], &model.device()), None, 5)
            .unwrap()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(output.logits, full[128..]);
    }

    #[test]
    fn prompt_rejects_non_finite_vocab_logits() {
        struct NonFiniteHead;

        impl ModuleMapper for NonFiniteHead {
            fn map_float<const D: usize>(
                &mut self,
                parameter: Param<Tensor<D>>,
            ) -> Param<Tensor<D>> {
                if parameter.lazy_shape().as_slice() == [4, 64] {
                    return parameter
                        .map(|weight| Tensor::full(weight.shape(), f32::NAN, &weight.device()));
                }
                parameter
            }
        }

        let model = Decoder::init(&model_config(), &Device::flex(), 23, 56)
            .unwrap()
            .map(&mut NonFiniteHead);
        let error = prompt_logits(&model, &[1, 4], 2).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("non-finite final-position logits")
        );
    }

    #[test]
    fn greedy_uses_numeric_ties_and_excludes_only_pad_and_bos() {
        let special_ids = SpecialIds {
            pad: 4,
            bos: 2,
            eos: 1,
        };
        assert_eq!(
            select_token(&[-0.0, 0.0, 10.0, -1.0, 12.0], special_ids, None).unwrap(),
            0
        );
        assert_eq!(
            select_token(&[-0.0, 1.0, 10.0, -1.0, 12.0], special_ids, None).unwrap(),
            1
        );
        assert!(select_token(&[0.0, 0.0, 0.0, 0.0, f32::INFINITY], special_ids, None).is_err());
        assert!(select_token(&[0.0, f32::NAN, 0.0, 0.0, 0.0], special_ids, None).is_err());
        assert!(select_token(&[], special_ids, None).is_err());
    }

    #[test]
    fn seeded_temperature_top_k_and_top_p_keep_the_crossing_token() {
        let special_ids = SpecialIds {
            pad: 0,
            bos: 1,
            eos: 5,
        };
        // After the reserved IDs are removed, weights are proportional to 4, 3, 2, 1.
        let scores = [100.0, 200.0, 4.0f32.ln(), 3.0f32.ln(), 2.0f32.ln(), 0.0];
        let draws = |temperature, top_k, top_p| {
            let mut sampler = StochasticSampler::from_policy(SamplingPolicy::Temperature {
                temperature,
                top_k,
                top_p,
                seed: 29,
            })
            .unwrap();
            (0..64)
                .map(|_| select_token(&scores, special_ids, sampler.as_mut()).unwrap())
                .collect::<Vec<_>>()
        };
        let top_k = draws(1.0, Some(2), None);
        // With K=3, the first token has 4/9 mass. The second crosses P=0.5.
        let top_p = draws(1.0, Some(3), Some(0.5));
        assert_eq!(top_k, top_p);
        assert_eq!(top_p, draws(1.0, Some(3), Some(0.5)));
        assert!(top_p.contains(&2) && top_p.contains(&3));
        assert!(top_p.iter().all(|&id| id == 2 || id == 3));
        assert!(draws(1.0, Some(1), None).iter().all(|&id| id == 2));
        // The same P crosses on token 2 after K truncation, and on token 3 before it.
        assert!(draws(1.0, Some(3), Some(0.425)).iter().all(|&id| id == 2));
        assert!(draws(1.0, None, Some(0.425)).contains(&3));
        // A warmer distribution also needs the second token to reach that P.
        assert!(draws(2.0, Some(3), Some(0.425)).contains(&3));

        let mut extreme = StochasticSampler::from_policy(SamplingPolicy::Temperature {
            temperature: f64::MIN_POSITIVE,
            top_k: None,
            top_p: None,
            seed: 29,
        })
        .unwrap();
        assert_eq!(
            select_token(
                &[0.0, 0.0, f32::MAX, -f32::MAX],
                special_ids,
                extreme.as_mut()
            )
            .unwrap(),
            2
        );
    }

    #[test]
    fn invalid_generation_options_are_rejected_before_loading() {
        let options = [
            (0.0, None, None, "temperature"),
            (f64::INFINITY, None, None, "temperature"),
            (1.0, Some(0), None, "top-k"),
            (1.0, None, Some(f64::NAN), "top-p"),
            (1.0, None, Some(0.0), "top-p"),
            (1.0, None, Some(1.01), "top-p"),
        ];
        let model = Path::new("no-generation-bundle");
        for (temperature, top_k, top_p, reason) in options {
            let policy = SamplingPolicy::Temperature {
                temperature,
                top_k,
                top_p,
                seed: 1,
            };
            for result in [
                generate_model_bundle(model, GenerationPrompt::Text("red"), 1, policy),
                generate_model_bundle_cuda(model, 0, GenerationPrompt::Text("red"), 1, policy),
            ] {
                let error = result.unwrap_err();
                assert!(error.to_string().contains(reason), "{error}");
            }
        }
        for result in [
            generate_model_bundle(
                model,
                GenerationPrompt::Text("red"),
                0,
                SamplingPolicy::Greedy,
            ),
            generate_model_bundle_cuda(
                model,
                0,
                GenerationPrompt::Text("red"),
                0,
                SamplingPolicy::Greedy,
            ),
        ] {
            let error = result.unwrap_err();
            assert!(error.to_string().contains("max-new-tokens"));
        }
    }

    fn zero_head_fixture() -> (Decoder, serde_json::Value) {
        struct ZeroHead;
        impl ModuleMapper for ZeroHead {
            fn map_float<const D: usize>(
                &mut self,
                parameter: Param<Tensor<D>>,
            ) -> Param<Tensor<D>> {
                if parameter.lazy_shape().as_slice() == [4, 64] {
                    return parameter.map(|weight| {
                        Tensor::zeros(weight.shape(), (&weight.device(), DType::F32))
                    });
                }
                parameter
            }
        }

        let source = Decoder::init(&model_config(), &Device::flex(), 23, 56)
            .unwrap()
            .map(&mut ZeroHead);
        let mut tokenizer: serde_json::Value =
            serde_json::from_slice(include_bytes!("../fixtures/tokenizer.json")).unwrap();
        tokenizer["vocabulary"].as_array_mut().unwrap().swap(2, 63);
        tokenizer["special_ids"]["eos"] = 63.into();
        (source, tokenizer)
    }

    #[test]
    fn artifact_generation_uses_verified_tokenizer_and_omits_terminal_decode() {
        let scratch = Scratch::create("e05");
        let (source, mut tokenizer) = zero_head_fixture();
        let output = scratch.0.join("repeat");
        save_model_bundle(&output, &source, &serde_json::to_vec(&tokenizer).unwrap()).unwrap();
        let generate = |prompt, budget| {
            generate_model_bundle(&output, prompt, budget, SamplingPolicy::Greedy).unwrap()
        };

        let repeated = generate(GenerationPrompt::Text("red\tblue"), 3);
        assert_eq!(repeated.mode, InferenceMode::PaperRatioLearned);
        assert_eq!(repeated.generated_ids, [2; 3]);
        assert_eq!(repeated.text, "no no no");
        assert_eq!(repeated.prompt_token_count, 3);
        assert_eq!(repeated.stop_reason, StopReason::TokenLimit);
        assert_eq!(repeated.committed_position, 5);
        assert_eq!(repeated.logical_cache_bytes, 384);
        let token_prompt = |ids| GenerationPrompt::Tokens {
            ids,
            bos: BosPolicy::AsProvided,
        };
        let ids = generate(token_prompt(&[1, 3, 4]), 3);
        assert_eq!(ids.generated_ids, repeated.generated_ids);
        assert_eq!(ids.committed_position, repeated.committed_position);
        let inserted = generate(
            GenerationPrompt::Tokens {
                ids: &[3, 4],
                bos: BosPolicy::PrependIfMissing,
            },
            3,
        );
        assert_eq!(inserted.generated_ids, repeated.generated_ids);
        assert_eq!(inserted.prompt_token_count, repeated.prompt_token_count);
        for (prompt, reason) in [
            (GenerationPrompt::Text("unknown"), "unknown token"),
            (GenerationPrompt::Text("<eos>"), "reserved token"),
            (token_prompt(&[1, 0]), "contains PAD"),
            (token_prompt(&[1, 64]), "outside model vocabulary"),
            (token_prompt(&[1; 9]), "exceeds model limit"),
        ] {
            let error =
                generate_model_bundle(&output, prompt, 1, SamplingPolicy::Greedy).unwrap_err();
            assert!(error.to_string().contains(reason), "{error}");
        }

        let near_limit = [1, 3, 4, 3, 4, 3, 4];
        let context = generate(token_prompt(&near_limit), 3);
        assert_eq!(context.generated_ids, [2]);
        assert_eq!(context.stop_reason, StopReason::ContextLimit);
        assert_eq!(context.committed_position, 7);
        let tied_limits = generate(token_prompt(&near_limit), 1);
        assert_eq!(tied_limits.stop_reason, StopReason::TokenLimit);
        assert_eq!(tied_limits.committed_position, 7);
        let full = generate(token_prompt(&[1; 8]), 3);
        assert!(full.generated_ids.is_empty() && full.text.is_empty());
        assert_eq!(full.stop_reason, StopReason::ContextLimit);
        assert_eq!(full.committed_position, 8);

        tokenizer["vocabulary"].as_array_mut().unwrap().swap(0, 63);
        tokenizer["vocabulary"].as_array_mut().unwrap().swap(1, 7);
        tokenizer["special_ids"] = serde_json::json!({"pad": 63, "bos": 7, "eos": 0});
        let eos_output = scratch.0.join("eos");
        save_model_bundle(
            &eos_output,
            &source,
            &serde_json::to_vec(&tokenizer).unwrap(),
        )
        .unwrap();
        let eos = generate_model_bundle(
            &eos_output,
            GenerationPrompt::Text("red blue red blue red blue"),
            1,
            SamplingPolicy::Greedy,
        )
        .unwrap();
        assert_eq!(eos.prompt_token_count, 7);
        assert_eq!(eos.generated_ids, [0]);
        assert!(eos.text.is_empty());
        assert_eq!(eos.stop_reason, StopReason::Eos);
        assert_eq!(eos.committed_position, 7);
    }

    #[cfg(feature = "native-cubecl-cuda")]
    #[test]
    #[ignore = "Requires a CUDA device and authorization for deferred runtime validation"]
    fn cuda_generation_matches_the_stable_flex_completion_report() {
        use crate::{model::ModelError, race::ReferenceInputError};

        let scratch = Scratch::create("j03-cuda");
        let (source, tokenizer) = zero_head_fixture();
        let output = scratch.0.join("model");
        save_model_bundle(&output, &source, &serde_json::to_vec(&tokenizer).unwrap()).unwrap();
        let flex = generate_model_bundle(
            &output,
            GenerationPrompt::Text("red\tblue"),
            3,
            SamplingPolicy::Greedy,
        )
        .unwrap();
        let unavailable = generate_model_bundle_cuda(
            &output,
            usize::from(u16::MAX) + 1,
            GenerationPrompt::Text("red\tblue"),
            3,
            SamplingPolicy::Greedy,
        )
        .unwrap_err();
        assert!(matches!(
            unavailable.downcast_ref::<ModelError>(),
            Some(ModelError::Reference(
                ReferenceInputError::UnsupportedCudaDevice {
                    tensor: "model",
                    ..
                }
            ))
        ));
        let cuda = generate_model_bundle_cuda(
            &output,
            0,
            GenerationPrompt::Text("red\tblue"),
            3,
            SamplingPolicy::Greedy,
        )
        .unwrap();
        assert_eq!(cuda.generated_ids, [2; 3]);
        assert_eq!(cuda.stop_reason, StopReason::TokenLimit);
        assert_eq!(cuda.committed_position, 5);
        assert_eq!(
            serde_json::to_value(cuda).unwrap(),
            serde_json::to_value(flex).unwrap()
        );
    }

    #[test]
    fn stop_text_holds_cross_word_prefixes_until_they_resolve() {
        let mut text = StopText::new(vec![" red blue".into(), " red black".into()]).unwrap();
        assert_eq!(text.push("bright", false), ("bright".into(), false));
        assert_eq!(text.push("red", true), (String::new(), false));
        assert_eq!(text.push("blue", true), (String::new(), true));
        assert!(text.pending.is_empty());
    }

    #[test]
    fn stop_text_preserves_utf8_and_truncates_at_the_earliest_complete_match() {
        let mut text = StopText::new(vec!["glé".into(), "é glé".into()]).unwrap();
        assert_eq!(text.push("café", false), ("caf".into(), false));
        assert_eq!(text.push("noir", true), ("é noir".into(), false));
        assert_eq!(text.push("café", true), (" caf".into(), false));
        assert_eq!(text.push("glé", true), (String::new(), true));
        assert!(text.pending.is_empty());
    }

    #[test]
    fn cursor_excludes_prompt_from_stops_and_preserves_terminal_order() {
        let scratch = Scratch::create("f04");
        let device = Device::flex();
        let source = Decoder::init(&model_config(), &device, 23, 56).unwrap();
        let directory = scratch.0.join("cursor");
        save_model_bundle(
            &directory,
            &source,
            include_bytes!("../fixtures/tokenizer.json"),
        )
        .unwrap();
        let model = VerifiedRaceModel::load(&directory).unwrap();
        let new_cursor = |prompt, budget| {
            GenerationCursor::new(
                &model,
                GenerationPrompt::Text(prompt),
                budget,
                SamplingPolicy::Greedy,
                vec!["red blue".into()],
            )
            .unwrap()
        };
        let logits = |id| {
            let mut scores = vec![0.0f32; 64];
            scores[id] = 1.0;
            Tensor::from_data(TensorData::new(scores, [1, 64]), &device)
        };

        // The prompt already contains the marker. The generated match lands on both budgets.
        let (mut cursor, prompt) = new_cursor("red blue red blue red", 2);
        assert_eq!(prompt, [1, 3, 4, 3, 4, 3]);
        let GenerationStep::Continue { token, delta } = cursor.advance(logits(3), 6).unwrap()
        else {
            panic!("generation stopped before the marker was complete");
        };
        assert_eq!(token, 3);
        assert!(delta.is_empty());
        let GenerationStep::Done { delta, report } = cursor.advance(logits(4), 7).unwrap() else {
            panic!("generation continued after a complete stop marker");
        };
        assert_eq!(report.stop_reason, StopReason::StopSequence);
        assert_eq!(report.generated_ids, [3, 4]);
        assert_eq!(report.committed_position, 7);
        assert!(delta.is_empty() && report.text.is_empty());

        let (mut cursor, _) = new_cursor("red blue red blue red", 2);
        assert!(matches!(
            cursor.advance(logits(3), 6).unwrap(),
            GenerationStep::Continue { delta, .. } if delta.is_empty()
        ));
        let GenerationStep::Done { delta, report } = cursor.advance(logits(2), 7).unwrap() else {
            panic!("generation continued after EOS");
        };
        assert_eq!(report.stop_reason, StopReason::Eos);
        assert_eq!(report.generated_ids, [3, 2]);
        assert_eq!(report.committed_position, 7);
        assert_eq!(delta, "red");
        assert_eq!(report.text, "red");

        for (budget, reason) in [(1, StopReason::TokenLimit), (2, StopReason::ContextLimit)] {
            let (mut cursor, _) = new_cursor("red blue red blue red blue", budget);
            let GenerationStep::Done { delta, report } = cursor.advance(logits(3), 7).unwrap()
            else {
                panic!("generation continued past its budget");
            };
            assert_eq!(report.stop_reason, reason);
            assert_eq!(report.generated_ids, [3]);
            assert_eq!(report.committed_position, 7);
            assert_eq!(delta, "red");
            assert_eq!(report.text, "red");
        }
    }

    #[cfg(feature = "autodiff")]
    #[test]
    fn checkpoint_source_and_model_export_report_identical_prompt_logits() {
        use crate::{
            checkpoint::EpochOptions,
            data::{PrepareOptions, prepare_data},
            training::{PreparedStepOptions, train_prepared_epochs},
        };
        let scratch = Scratch::create("d03");
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures");
        let tokenizer = fixtures.join("tokenizer.json");
        let dataset = prepare_data(
            &fixtures.join("documents.jsonl"),
            &tokenizer,
            &scratch.0.join("prepared"),
            &PrepareOptions {
                seed: 17,
                window: 4,
                source_revision: None,
                source_license: None,
            },
        )
        .unwrap();
        let checkpoint = scratch.0.join("checkpoint");
        let report = train_prepared_epochs(
            &model_config(),
            &dataset,
            1,
            &checkpoint,
            EpochOptions {
                step: PreparedStepOptions {
                    batch_size: 8,
                    learning_rate: 0.001,
                    data_seed: 29,
                    weight_seed: 42,
                    plane_seed: 99,
                },
                accumulation_steps: 4,
                warmup_updates: 0,
            },
        )
        .unwrap();
        let output = scratch.0.join("export");
        assert!(export_checkpoint(&checkpoint, &output, Some((&[1, 64], 2))).is_err());
        assert!(!output.exists());
        let report_export = export_checkpoint(&checkpoint, &output, Some((&[1, 4, 3], 2))).unwrap();
        let loaded = score_model_bundle(
            &output,
            &[1, 4, 3],
            2,
            Some(InferenceMode::PaperRatioLearned),
            Some(&tokenizer),
        )
        .unwrap();
        assert_eq!(
            report_export.source_optimizer_steps,
            report.progress.optimizer_steps
        );
        assert_eq!(report_export.source_completed_epochs, 1);
        assert_eq!(report_export.manifest_sha256, loaded.manifest_sha256);
        assert_eq!(report_export.tokenizer_sha256, loaded.tokenizer_sha256);
        let source = report_export.source_probe.unwrap();
        assert_eq!(
            source
                .logits
                .iter()
                .map(|logit| logit.to_bits())
                .collect::<Vec<_>>(),
            loaded
                .scores
                .logits
                .iter()
                .map(|logit| logit.to_bits())
                .collect::<Vec<_>>(),
        );
        assert_eq!((source.start_position, source.token_count), (2, 3));

        let error =
            score_model_bundle(&output, &[1], 0, Some(InferenceMode::PaperRatioFixed), None)
                .unwrap_err();
        assert!(error.to_string().contains("attention mode mismatch"));
        let different = scratch.0.join("different-tokenizer.json");
        let mut bytes = fs::read(&tokenizer).unwrap();
        bytes.push(b'\n');
        fs::write(&different, bytes).unwrap();
        let error = score_model_bundle(&output, &[1], 0, None, Some(&different)).unwrap_err();
        assert!(error.to_string().contains("tokenizer bytes differ"));
    }
}
