//! The timed training loop and its summary.

use crate::{
    config::FrozenConfig,
    data::{self, DataDir, DataManifest, HostBatch, WindowSampler},
    model::Gpt,
    stats::Stat,
};
use burn::{
    grad_clipping::GradientClippingConfig,
    optim::{AdamWConfig, GradientsParams},
    prelude::*,
};
use serde::{Deserialize, Serialize};
use std::{error::Error, fs, io::Write, path::Path, process::Command, time::Instant};

type BoxError = Box<dyn Error + Send + Sync>;

/// One optimizer step, with wall-clock milliseconds per phase.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepRecord {
    pub step: usize,
    pub lr: f64,
    pub loss: f32,
    pub data_ms: f64,
    pub forward_ms: f64,
    pub backward_ms: f64,
    pub grads_ms: f64,
    pub optim_ms: f64,
    pub total_ms: f64,
    pub rss_kb: u64,
}

/// Held-out loss after a given step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalRecord {
    pub step: usize,
    pub loss: f32,
    pub ms: f64,
}

/// Where and how the run was made.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Environment {
    pub burn_commit: String,
    pub burn_modified_files: usize,
    pub rustc: String,
    pub cpu_model: String,
    pub logical_cpus: usize,
    pub rayon_threads: usize,
    pub x86_v4: bool,
}

/// Per-phase statistics over the timed steps.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhaseStats {
    pub data: Stat,
    pub forward: Stat,
    pub backward: Stat,
    pub grads: Stat,
    pub optim: Stat,
    pub total: Stat,
}

/// The result of one run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunSummary {
    pub config_name: String,
    pub config_sha256: String,
    /// False when the step count was overridden, so the run is not comparable with a baseline.
    pub frozen: bool,
    pub label: String,
    pub environment: Environment,
    pub data: DataManifest,
    pub params: usize,
    pub steps: usize,
    pub tokens_per_step: usize,
    pub timed_steps: usize,
    pub phases: PhaseStats,
    pub tokens_per_second: f64,
    pub peak_rss_mb: f64,
    pub first_loss: f32,
    pub last10_mean_loss: f32,
    pub eval: Vec<EvalRecord>,
}

/// Learning rate at `step` (0-based): linear warmup, then cosine decay to `lr * lr_min_ratio`.
pub fn learning_rate(step: usize, config: &crate::config::TrainConfig) -> f64 {
    if step < config.warmup_steps {
        return config.lr * (step + 1) as f64 / config.warmup_steps as f64;
    }
    let decay_steps = (config.steps - config.warmup_steps).max(1) as f64;
    let progress = ((step - config.warmup_steps) as f64 / decay_steps).min(1.0);
    let cosine = 0.5 * (1.0 + (std::f64::consts::PI * progress).cos());
    config.lr * (config.lr_min_ratio + (1.0 - config.lr_min_ratio) * cosine)
}

fn ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1e3
}

fn proc_status_kb(key: &str) -> u64 {
    fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|text| {
            text.lines()
                .find(|line| line.starts_with(key))
                .and_then(|line| line.split_whitespace().nth(1)?.parse().ok())
        })
        .unwrap_or(0)
}

fn command_output(program: &str, args: &[&str]) -> String {
    Command::new(program)
        .args(args)
        .output()
        .ok()
        .filter(|out| out.status.success())
        .map(|out| String::from_utf8_lossy(&out.stdout).trim().to_string())
        .unwrap_or_else(|| "unknown".into())
}

fn environment() -> Environment {
    let repo = concat!(env!("CARGO_MANIFEST_DIR"), "/../../..");
    let modified = command_output(
        "git",
        &["-C", repo, "status", "--porcelain", "--", "crates"],
    );
    let cpu_model = fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|text| {
            text.lines()
                .find(|line| line.starts_with("model name"))
                .and_then(|line| line.split_once(':'))
                .map(|(_, name)| name.trim().to_string())
        })
        .unwrap_or_else(|| "unknown".into());
    Environment {
        burn_commit: command_output("git", &["-C", repo, "rev-parse", "HEAD"]),
        burn_modified_files: modified.lines().filter(|l| !l.is_empty()).count(),
        rustc: command_output("rustc", &["--version"]),
        cpu_model,
        logical_cpus: std::thread::available_parallelism().map_or(0, |n| n.get()),
        rayon_threads: rayon::current_num_threads(),
        x86_v4: cfg!(feature = "x86-v4"),
    }
}

/// Mean held-out loss over fixed batches, without autodiff.
fn evaluate(model: &Gpt, batches: &[HostBatch], shape: [usize; 2], device: &Device) -> f32 {
    let valid = model.valid();
    let total: f32 = batches
        .iter()
        .map(|batch| valid.loss(batch, shape, device).into_scalar::<f32>())
        .sum();
    total / batches.len() as f32
}

/// Runs the frozen configuration and writes `steps.jsonl` and `summary.json` to `out`.
///
/// `steps_override` shortens the run for smoke tests and marks the summary as not frozen.
pub fn run(
    config: &FrozenConfig,
    config_sha256: &str,
    data_dir: &DataDir,
    out: &Path,
    label: &str,
    steps_override: Option<usize>,
) -> Result<RunSummary, BoxError> {
    if cfg!(debug_assertions) {
        return Err("timings from a debug build are meaningless; use `cargo run --release`".into());
    }
    let pool = rayon::current_num_threads();
    if pool != config.train.threads {
        return Err(format!(
            "the rayon pool has {pool} threads, the config freezes {}; set RAYON_NUM_THREADS={}",
            config.train.threads, config.train.threads
        )
        .into());
    }
    let (train_tokens, eval_tokens, manifest) = data::load_prepared(config, data_dir)?;

    let mut train_config = config.train.clone();
    if let Some(steps) = steps_override {
        train_config.steps = steps;
        train_config.warmup_steps = train_config.warmup_steps.min(steps.saturating_sub(1));
        train_config.warmup_timing_steps = train_config
            .warmup_timing_steps
            .min(steps.saturating_sub(1));
    }
    let [batch_size, seq_len] = [train_config.batch_size, config.model.seq_len];
    let shape = [batch_size, seq_len];
    let eval_batches = data::eval_batches(&eval_tokens, seq_len, batch_size, config.eval.batches)?;

    let device = Device::flex().autodiff();
    let eval_device = device.clone().inner();
    device.seed(train_config.seed);

    let mut model = Gpt::new(config, &device);
    let params = model.num_params();
    let mut optimizer = AdamWConfig::new()
        .with_beta_1(train_config.beta_1)
        .with_beta_2(train_config.beta_2)
        .with_epsilon(train_config.epsilon)
        .with_weight_decay(train_config.weight_decay)
        .with_grad_clipping(Some(GradientClippingConfig::GlobalNorm(
            train_config.grad_clip_global_norm,
        )))
        .init();
    let mut sampler = WindowSampler::new(&train_tokens, seq_len, train_config.seed);

    fs::create_dir_all(out)?;
    let mut steps_file = fs::File::create(out.join("steps.jsonl"))?;
    let mut records = Vec::with_capacity(train_config.steps);
    let mut eval = Vec::new();

    for step in 0..train_config.steps {
        let lr = learning_rate(step, &train_config);
        let step_start = Instant::now();

        let t = Instant::now();
        let batch = sampler.next_batch(batch_size);
        let data_ms = ms(t);

        let t = Instant::now();
        let loss = model.loss(&batch, shape, &device);
        let loss_value = loss.clone().into_scalar::<f32>();
        let forward_ms = ms(t);

        let t = Instant::now();
        let grads = loss.backward();
        let backward_ms = ms(t);

        let t = Instant::now();
        let grads = GradientsParams::from_grads(grads, &model);
        let grads_ms = ms(t);

        let t = Instant::now();
        model = optimizer.step(lr, model, grads);
        let optim_ms = ms(t);

        let record = StepRecord {
            step,
            lr,
            loss: loss_value,
            data_ms,
            forward_ms,
            backward_ms,
            grads_ms,
            optim_ms,
            total_ms: ms(step_start),
            rss_kb: proc_status_kb("VmRSS:"),
        };
        writeln!(steps_file, "{}", serde_json::to_string(&record)?)?;
        records.push(record);

        let last = step + 1 == train_config.steps;
        if (step + 1) % config.eval.every == 0 || last {
            let t = Instant::now();
            let loss = evaluate(&model, &eval_batches, shape, &eval_device);
            let record = EvalRecord {
                step: step + 1,
                loss,
                ms: ms(t),
            };
            eprintln!(
                "step {:>4}  train {:.4}  eval {:.4}",
                step + 1,
                loss_value,
                record.loss
            );
            eval.push(record);
        } else if (step + 1) % 10 == 0 {
            eprintln!(
                "step {:>4}  train {:.4}  {:.0} ms",
                step + 1,
                loss_value,
                records[step].total_ms
            );
        }
    }

    let timed = &records[train_config.warmup_timing_steps..];
    let stat = |f: fn(&StepRecord) -> f64| {
        Stat::of(&timed.iter().map(f).collect::<Vec<_>>()).expect("at least one timed step")
    };
    let phases = PhaseStats {
        data: stat(|r| r.data_ms),
        forward: stat(|r| r.forward_ms),
        backward: stat(|r| r.backward_ms),
        grads: stat(|r| r.grads_ms),
        optim: stat(|r| r.optim_ms),
        total: stat(|r| r.total_ms),
    };
    let tokens_per_step = batch_size * seq_len;
    let tail = &records[records.len().saturating_sub(10)..];
    let summary = RunSummary {
        config_name: config.name.clone(),
        config_sha256: config_sha256.to_string(),
        frozen: steps_override.is_none(),
        label: label.to_string(),
        environment: environment(),
        data: manifest,
        params,
        steps: train_config.steps,
        tokens_per_step,
        timed_steps: timed.len(),
        tokens_per_second: tokens_per_step as f64 / (phases.total.median / 1e3),
        phases,
        peak_rss_mb: proc_status_kb("VmHWM:") as f64 / 1024.0,
        first_loss: records[0].loss,
        last10_mean_loss: tail.iter().map(|r| r.loss).sum::<f32>() / tail.len() as f32,
        eval,
    };
    fs::write(
        out.join("summary.json"),
        serde_json::to_string_pretty(&summary)?,
    )?;
    Ok(summary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::FrozenConfig;

    fn train_config() -> crate::config::TrainConfig {
        let text = r#"{
            "name": "t",
            "data": {"file_name": "f", "sha256": "0", "story_separator": "x", "eval_every": 20},
            "tokenizer": {"file": "t", "sha256": "0", "vocab_size": 16, "eos_token": "x"},
            "model": {"d_model": 8, "n_heads": 2, "n_layers": 1, "d_ff": 16, "seq_len": 8, "dropout": 0.0},
            "train": {"seed": 1, "batch_size": 1, "steps": 100, "warmup_steps": 10, "lr": 0.01,
                      "lr_min_ratio": 0.1, "beta_1": 0.9, "beta_2": 0.95, "epsilon": 1e-8,
                      "weight_decay": 0.0, "grad_clip_global_norm": 1.0, "warmup_timing_steps": 5, "threads": 1},
            "eval": {"every": 10, "batches": 1}
        }"#;
        FrozenConfig::parse(text).unwrap().train
    }

    #[test]
    fn warmup_is_linear_and_reaches_the_peak() {
        let config = train_config();
        assert!((learning_rate(0, &config) - 0.001).abs() < 1e-12);
        assert!((learning_rate(9, &config) - 0.01).abs() < 1e-12);
        assert!((learning_rate(10, &config) - 0.01).abs() < 1e-12);
    }

    #[test]
    fn cosine_decays_to_the_minimum_ratio_and_never_below() {
        let config = train_config();
        let last = learning_rate(config.steps - 1, &config);
        assert!((0.001 - 1e-12..0.0011).contains(&last), "{last}");
        assert!(learning_rate(50, &config) < learning_rate(11, &config));
    }
}
