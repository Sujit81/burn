//! The frozen benchmark configuration.
//!
//! A run is only comparable with a recorded baseline when every field here is unchanged, so the
//! config file is hashed and the hash is stored in each run summary.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{fs, io, path::Path};

/// Everything that defines a benchmark run apart from the Burn code under test.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrozenConfig {
    pub name: String,
    pub data: DataConfig,
    pub tokenizer: TokenizerConfig,
    pub model: ModelConfig,
    pub train: TrainConfig,
    pub eval: EvalConfig,
}

/// The raw text file and how it is split into training and evaluation stories.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DataConfig {
    pub file_name: String,
    pub sha256: String,
    pub story_separator: String,
    /// Story `i` (counted over non-empty stories) is held out when `i % eval_every == eval_every - 1`.
    pub eval_every: usize,
}

/// The byte-level BPE tokenizer, trained once and stored next to the config.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TokenizerConfig {
    pub file: String,
    pub sha256: String,
    pub vocab_size: usize,
    pub eos_token: String,
}

/// A pre-norm decoder-only transformer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelConfig {
    pub d_model: usize,
    pub n_heads: usize,
    pub n_layers: usize,
    pub d_ff: usize,
    pub seq_len: usize,
    pub dropout: f64,
}

/// Optimizer, schedule and loop settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrainConfig {
    pub seed: u64,
    pub batch_size: usize,
    pub steps: usize,
    pub warmup_steps: usize,
    pub lr: f64,
    /// The cosine schedule decays to `lr * lr_min_ratio` at the last step.
    pub lr_min_ratio: f64,
    pub beta_1: f32,
    pub beta_2: f32,
    pub epsilon: f32,
    pub weight_decay: f32,
    pub grad_clip_global_norm: f32,
    /// Steps to leave out of the timing statistics (allocator and thread-pool warm-up).
    pub warmup_timing_steps: usize,
    /// Expected size of the rayon pool. The run is refused when the pool differs.
    pub threads: usize,
}

/// Held-out loss measurement.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvalConfig {
    /// Evaluate after every `every` training steps and after the last one.
    pub every: usize,
    /// Number of batches of consecutive, non-overlapping windows from the held-out stream.
    pub batches: usize,
}

/// Errors from loading or validating a config.
#[derive(Debug)]
pub enum ConfigError {
    Io(io::Error),
    Json(serde_json::Error),
    Invalid(String),
}

impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::Json(e) => write!(f, "invalid config JSON: {e}"),
            Self::Invalid(msg) => write!(f, "invalid config: {msg}"),
        }
    }
}

impl std::error::Error for ConfigError {}

impl From<io::Error> for ConfigError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<serde_json::Error> for ConfigError {
    fn from(e: serde_json::Error) -> Self {
        Self::Json(e)
    }
}

impl FrozenConfig {
    /// Parses a config from JSON text and validates it.
    pub fn parse(text: &str) -> Result<Self, ConfigError> {
        let config: Self = serde_json::from_str(text)?;
        config.validate()?;
        Ok(config)
    }

    /// Loads a config file and returns it with the SHA-256 of the file's bytes.
    pub fn load(path: &Path) -> Result<(Self, String), ConfigError> {
        let bytes = fs::read(path)?;
        let text = std::str::from_utf8(&bytes)
            .map_err(|e| ConfigError::Invalid(format!("not UTF-8: {e}")))?;
        Ok((Self::parse(text)?, sha256_hex(&bytes)))
    }

    /// Checks the cross-field constraints that the model and the loop rely on.
    pub fn validate(&self) -> Result<(), ConfigError> {
        let m = &self.model;
        let t = &self.train;
        let invalid = |msg: String| Err(ConfigError::Invalid(msg));
        if m.n_heads == 0 || !m.d_model.is_multiple_of(m.n_heads) {
            return invalid(format!(
                "d_model {} must be a positive multiple of n_heads {}",
                m.d_model, m.n_heads
            ));
        }
        if m.seq_len < 2 {
            return invalid(format!("seq_len {} must be at least 2", m.seq_len));
        }
        if t.batch_size == 0 || t.steps == 0 {
            return invalid("batch_size and steps must be positive".into());
        }
        if t.warmup_steps >= t.steps {
            return invalid(format!(
                "warmup_steps {} must be below steps {}",
                t.warmup_steps, t.steps
            ));
        }
        if t.warmup_timing_steps >= t.steps {
            return invalid(format!(
                "warmup_timing_steps {} must be below steps {}",
                t.warmup_timing_steps, t.steps
            ));
        }
        if self.data.eval_every < 2 {
            return invalid("data.eval_every must be at least 2".into());
        }
        if self.eval.every == 0 || self.eval.batches == 0 {
            return invalid("eval.every and eval.batches must be positive".into());
        }
        if self.tokenizer.vocab_size > usize::from(u16::MAX) + 1 {
            return invalid(format!(
                "vocab_size {} does not fit in u16 token ids",
                self.tokenizer.vocab_size
            ));
        }
        Ok(())
    }
}

/// Lower-case hex SHA-256 of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}

/// Lower-case hex SHA-256 of a file, streamed so large files are not held in memory.
pub fn sha256_file(path: &Path) -> io::Result<String> {
    let mut file = fs::File::open(path)?;
    let mut hasher = Sha256::new();
    io::copy(&mut file, &mut hasher)?;
    Ok(hex(&hasher.finalize()))
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    bytes.iter().fold(String::with_capacity(64), |mut out, b| {
        let _ = write!(out, "{b:02x}");
        out
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const VALID: &str = r#"{
        "name": "t",
        "data": {"file_name": "f.txt", "sha256": "00", "story_separator": "<|endoftext|>", "eval_every": 20},
        "tokenizer": {"file": "t.json", "sha256": "00", "vocab_size": 4096, "eos_token": "<|endoftext|>"},
        "model": {"d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 128, "seq_len": 32, "dropout": 0.1},
        "train": {"seed": 1, "batch_size": 2, "steps": 10, "warmup_steps": 2, "lr": 0.001,
                  "lr_min_ratio": 0.1, "beta_1": 0.9, "beta_2": 0.95, "epsilon": 1e-8,
                  "weight_decay": 0.01, "grad_clip_global_norm": 1.0, "warmup_timing_steps": 2, "threads": 2},
        "eval": {"every": 5, "batches": 2}
    }"#;

    #[test]
    fn parses_a_valid_config() {
        let config = FrozenConfig::parse(VALID).unwrap();
        assert_eq!(config.model.d_model, 64);
        assert_eq!(config.train.threads, 2);
    }

    #[test]
    fn rejects_unknown_fields() {
        let text = VALID.replace("\"name\": \"t\",", "\"name\": \"t\", \"extra\": 1,");
        assert!(matches!(
            FrozenConfig::parse(&text),
            Err(ConfigError::Json(_))
        ));
    }

    #[test]
    fn rejects_heads_that_do_not_divide_the_model_size() {
        let text = VALID.replace("\"n_heads\": 4", "\"n_heads\": 5");
        let err = FrozenConfig::parse(&text).unwrap_err();
        assert!(err.to_string().contains("multiple of n_heads"), "{err}");
    }

    #[test]
    fn rejects_warmup_that_covers_every_step() {
        let text = VALID.replace("\"warmup_steps\": 2", "\"warmup_steps\": 10");
        let err = FrozenConfig::parse(&text).unwrap_err();
        assert!(err.to_string().contains("warmup_steps"), "{err}");
    }

    #[test]
    fn sha256_matches_the_known_digest_of_abc() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
