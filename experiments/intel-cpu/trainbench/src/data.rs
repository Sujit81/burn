//! Story splitting, tokenization and deterministic batch sampling.

use crate::config::{FrozenConfig, sha256_file};
use serde::{Deserialize, Serialize};
use std::{
    error::Error,
    fs,
    path::{Path, PathBuf},
};
use tokenizers::{
    AddedToken, TokenizerBuilder, TokenizerImpl,
    models::bpe::{BPE, BpeTrainerBuilder},
    pre_tokenizers::byte_level::ByteLevel,
};

type BoxError = Box<dyn Error + Send + Sync>;

/// Splits the raw text into trimmed, non-empty stories.
pub fn split_stories<'a>(text: &'a str, separator: &str) -> Vec<&'a str> {
    text.split(separator)
        .map(str::trim)
        .filter(|story| !story.is_empty())
        .collect()
}

/// Returns `(train, eval)` stories. Story `i` is held out when `i % every == every - 1`.
pub fn split_train_eval<'a>(stories: &[&'a str], every: usize) -> (Vec<&'a str>, Vec<&'a str>) {
    let mut train = Vec::new();
    let mut eval = Vec::new();
    for (i, story) in stories.iter().enumerate() {
        if i % every == every - 1 {
            eval.push(*story);
        } else {
            train.push(*story);
        }
    }
    (train, eval)
}

/// SplitMix64: a small, fixed generator so batches do not depend on any library's RNG.
#[derive(Debug, Clone)]
pub struct SplitMix64(u64);

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A value in `0..bound`. The modulo bias is below `bound / 2^64`, which is negligible here.
    pub fn below(&mut self, bound: u64) -> u64 {
        assert!(bound > 0, "bound must be positive");
        self.next_u64() % bound
    }
}

/// One batch as flat row-major token ids, `[batch_size, seq_len]` each.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostBatch {
    pub inputs: Vec<i64>,
    pub targets: Vec<i64>,
}

/// Draws random windows from a token stream. Targets are the inputs shifted by one token.
pub struct WindowSampler<'a> {
    tokens: &'a [u16],
    rng: SplitMix64,
    seq_len: usize,
}

impl<'a> WindowSampler<'a> {
    pub fn new(tokens: &'a [u16], seq_len: usize, seed: u64) -> Self {
        assert!(
            tokens.len() > seq_len + 1,
            "need more than seq_len + 1 = {} tokens, got {}",
            seq_len + 1,
            tokens.len()
        );
        Self {
            tokens,
            rng: SplitMix64::new(seed),
            seq_len,
        }
    }

    pub fn next_batch(&mut self, batch_size: usize) -> HostBatch {
        let span = (self.tokens.len() - self.seq_len - 1) as u64;
        let mut inputs = Vec::with_capacity(batch_size * self.seq_len);
        let mut targets = Vec::with_capacity(batch_size * self.seq_len);
        for _ in 0..batch_size {
            let start = self.rng.below(span) as usize;
            let window = &self.tokens[start..start + self.seq_len + 1];
            inputs.extend(window[..self.seq_len].iter().map(|&t| i64::from(t)));
            targets.extend(window[1..].iter().map(|&t| i64::from(t)));
        }
        HostBatch { inputs, targets }
    }
}

/// Consecutive non-overlapping windows from the start of `tokens`, grouped into batches.
///
/// Returns an error when the stream is too short for `batches * batch_size` windows.
pub fn eval_batches(
    tokens: &[u16],
    seq_len: usize,
    batch_size: usize,
    batches: usize,
) -> Result<Vec<HostBatch>, String> {
    let windows = batches * batch_size;
    let needed = windows * seq_len + 1;
    if tokens.len() < needed {
        return Err(format!(
            "eval stream has {} tokens, {needed} are needed for {windows} windows of {seq_len}",
            tokens.len()
        ));
    }
    Ok((0..batches)
        .map(|b| {
            let mut inputs = Vec::with_capacity(batch_size * seq_len);
            let mut targets = Vec::with_capacity(batch_size * seq_len);
            for w in 0..batch_size {
                let start = (b * batch_size + w) * seq_len;
                let window = &tokens[start..start + seq_len + 1];
                inputs.extend(window[..seq_len].iter().map(|&t| i64::from(t)));
                targets.extend(window[1..].iter().map(|&t| i64::from(t)));
            }
            HostBatch { inputs, targets }
        })
        .collect())
}

/// Files written by `prepare` and read by `train`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DataManifest {
    pub config_name: String,
    pub data_sha256: String,
    pub tokenizer_sha256: String,
    pub train_stories: usize,
    pub eval_stories: usize,
    pub train_tokens: usize,
    pub eval_tokens: usize,
    pub train_file_sha256: String,
    pub eval_file_sha256: String,
}

/// Names of the files inside a prepared data directory.
pub struct DataDir(pub PathBuf);

impl DataDir {
    pub fn train(&self) -> PathBuf {
        self.0.join("train.u16")
    }
    pub fn eval(&self) -> PathBuf {
        self.0.join("eval.u16")
    }
    pub fn manifest(&self) -> PathBuf {
        self.0.join("manifest.json")
    }
}

type BpeTokenizer = TokenizerImpl<
    BPE,
    tokenizers::NormalizerWrapper,
    ByteLevel,
    tokenizers::PostProcessorWrapper,
    ByteLevel,
>;

/// Trains the byte-level BPE tokenizer on the training stories and writes it to `out`.
///
/// This runs once when the baseline is created. Later runs load the stored file, whose hash is in
/// the config, so a change in the trainer's behavior cannot alter a comparison.
pub fn train_tokenizer(
    config: &FrozenConfig,
    data_file: &Path,
    out: &Path,
    scratch: &Path,
) -> Result<(), BoxError> {
    let text = fs::read_to_string(data_file)?;
    let stories = split_stories(&text, &config.data.story_separator);
    let (train, _) = split_train_eval(&stories, config.data.eval_every);
    fs::create_dir_all(scratch)?;
    let train_text = scratch.join("tokenizer-train.txt");
    fs::write(&train_text, train.join("\n"))?;

    let mut trainer = BpeTrainerBuilder::new()
        .show_progress(false)
        .vocab_size(config.tokenizer.vocab_size)
        .min_frequency(2)
        .initial_alphabet(ByteLevel::alphabet().into_iter().collect())
        .special_tokens(vec![AddedToken::from(
            config.tokenizer.eos_token.clone(),
            true,
        )])
        .build();
    let mut tokenizer: BpeTokenizer = TokenizerBuilder::new()
        .with_model(BPE::default())
        .with_pre_tokenizer(Some(ByteLevel::default()))
        .with_decoder(Some(ByteLevel::default()))
        .build()?;
    tokenizer.train_from_files(
        &mut trainer,
        vec![train_text.to_string_lossy().into_owned()],
    )?;
    tokenizer.save(out, false)?;
    fs::remove_file(train_text)?;
    Ok(())
}

/// Verifies the inputs against the config hashes, tokenizes both splits and writes `u16` streams.
pub fn prepare(
    config: &FrozenConfig,
    data_file: &Path,
    tokenizer_file: &Path,
    out: &DataDir,
) -> Result<DataManifest, BoxError> {
    let data_sha256 = sha256_file(data_file)?;
    if data_sha256 != config.data.sha256 {
        return Err(format!(
            "{} has SHA-256 {data_sha256}, the config expects {}",
            data_file.display(),
            config.data.sha256
        )
        .into());
    }
    let tokenizer_sha256 = sha256_file(tokenizer_file)?;
    if tokenizer_sha256 != config.tokenizer.sha256 {
        return Err(format!(
            "{} has SHA-256 {tokenizer_sha256}, the config expects {}",
            tokenizer_file.display(),
            config.tokenizer.sha256
        )
        .into());
    }

    let tokenizer = tokenizers::Tokenizer::from_file(tokenizer_file)?;
    if tokenizer.get_vocab_size(true) != config.tokenizer.vocab_size {
        return Err(format!(
            "tokenizer has {} tokens, the config expects {}",
            tokenizer.get_vocab_size(true),
            config.tokenizer.vocab_size
        )
        .into());
    }
    let eos = tokenizer
        .token_to_id(&config.tokenizer.eos_token)
        .ok_or("the tokenizer does not know the end-of-story token")?;
    let eos = u16::try_from(eos)?;

    let text = fs::read_to_string(data_file)?;
    let stories = split_stories(&text, &config.data.story_separator);
    let (train, eval) = split_train_eval(&stories, config.data.eval_every);

    let encode = |stories: &[&str]| -> Result<Vec<u16>, BoxError> {
        let encodings = tokenizer.encode_batch(stories.to_vec(), false)?;
        let mut tokens = Vec::new();
        for encoding in &encodings {
            for &id in encoding.get_ids() {
                tokens.push(u16::try_from(id)?);
            }
            tokens.push(eos);
        }
        Ok(tokens)
    };
    let train_tokens = encode(&train)?;
    let eval_tokens = encode(&eval)?;

    fs::create_dir_all(&out.0)?;
    write_u16(&out.train(), &train_tokens)?;
    write_u16(&out.eval(), &eval_tokens)?;
    let manifest = DataManifest {
        config_name: config.name.clone(),
        data_sha256,
        tokenizer_sha256,
        train_stories: train.len(),
        eval_stories: eval.len(),
        train_tokens: train_tokens.len(),
        eval_tokens: eval_tokens.len(),
        train_file_sha256: sha256_file(&out.train())?,
        eval_file_sha256: sha256_file(&out.eval())?,
    };
    fs::write(out.manifest(), serde_json::to_string_pretty(&manifest)?)?;
    Ok(manifest)
}

fn write_u16(path: &Path, tokens: &[u16]) -> std::io::Result<()> {
    let mut bytes = Vec::with_capacity(tokens.len() * 2);
    for token in tokens {
        bytes.extend_from_slice(&token.to_le_bytes());
    }
    fs::write(path, bytes)
}

/// Reads a little-endian `u16` token stream.
pub fn read_u16(path: &Path) -> Result<Vec<u16>, BoxError> {
    let bytes = fs::read(path)?;
    if bytes.len() % 2 != 0 {
        return Err(format!("{} has an odd number of bytes", path.display()).into());
    }
    Ok(bytes
        .chunks_exact(2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .collect())
}

/// Loads the prepared streams and checks them against the manifest and the config.
pub fn load_prepared(
    config: &FrozenConfig,
    dir: &DataDir,
) -> Result<(Vec<u16>, Vec<u16>, DataManifest), BoxError> {
    let manifest: DataManifest = serde_json::from_str(&fs::read_to_string(dir.manifest())?)?;
    if manifest.data_sha256 != config.data.sha256
        || manifest.tokenizer_sha256 != config.tokenizer.sha256
    {
        return Err(
            "prepared data was made from different inputs than this config names; \
                    run `trainbench prepare` again"
                .into(),
        );
    }
    for (path, expected) in [
        (dir.train(), &manifest.train_file_sha256),
        (dir.eval(), &manifest.eval_file_sha256),
    ] {
        let actual = sha256_file(&path)?;
        if &actual != expected {
            return Err(format!("{} does not match the manifest", path.display()).into());
        }
    }
    Ok((read_u16(&dir.train())?, read_u16(&dir.eval())?, manifest))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stories_are_split_trimmed_and_empty_ones_dropped() {
        let text = " one \n<|endoftext|>\n\n<|endoftext|>two<|endoftext|>\n";
        assert_eq!(split_stories(text, "<|endoftext|>"), vec!["one", "two"]);
    }

    #[test]
    fn every_nth_story_is_held_out() {
        let stories: Vec<&str> = (0..40).map(|_| "s").collect();
        let (train, eval) = split_train_eval(&stories, 20);
        assert_eq!(eval.len(), 2);
        assert_eq!(train.len(), 38);
    }

    #[test]
    fn splitmix_matches_reference_values() {
        // First outputs of SplitMix64 seeded with 0, from the reference implementation.
        let mut rng = SplitMix64::new(0);
        assert_eq!(rng.next_u64(), 0xE220_A839_7B1D_CDAF);
        assert_eq!(rng.next_u64(), 0x6E78_9E6A_A1B9_65F4);
    }

    #[test]
    fn sampler_is_deterministic_and_targets_are_shifted_inputs() {
        let tokens: Vec<u16> = (0..1000).collect();
        let a = WindowSampler::new(&tokens, 8, 7).next_batch(4);
        let b = WindowSampler::new(&tokens, 8, 7).next_batch(4);
        assert_eq!(a, b);
        for row in 0..4 {
            for i in 0..8 {
                // The stream is 0, 1, 2, ..., so the target is always the input plus one.
                assert_eq!(a.targets[row * 8 + i], a.inputs[row * 8 + i] + 1);
            }
        }
    }

    #[test]
    fn sampler_windows_stay_inside_the_stream() {
        let tokens: Vec<u16> = (0..20).collect();
        let mut sampler = WindowSampler::new(&tokens, 8, 1);
        for _ in 0..200 {
            let batch = sampler.next_batch(2);
            assert!(batch.targets.iter().all(|&t| t < 20));
        }
    }

    #[test]
    fn eval_windows_are_consecutive_and_do_not_overlap() {
        let tokens: Vec<u16> = (0..100).collect();
        let batches = eval_batches(&tokens, 4, 2, 3).unwrap();
        assert_eq!(batches.len(), 3);
        assert_eq!(batches[0].inputs, vec![0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(batches[1].inputs[0], 8);
        assert_eq!(batches[2].targets[7], 24);
    }

    #[test]
    fn eval_windows_report_a_stream_that_is_too_short() {
        let tokens: Vec<u16> = (0..10).collect();
        let err = eval_batches(&tokens, 4, 2, 3).unwrap_err();
        assert!(err.contains("are needed"), "{err}");
    }

    #[test]
    fn u16_streams_round_trip() {
        let dir = std::env::temp_dir().join(format!("trainbench-test-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.u16");
        let tokens = vec![0u16, 1, 255, 256, 4095, u16::MAX];
        write_u16(&path, &tokens).unwrap();
        assert_eq!(read_u16(&path).unwrap(), tokens);
        fs::remove_dir_all(dir).unwrap();
    }
}
