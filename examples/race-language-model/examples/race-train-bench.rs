//! Measure a single decoder training route in one fresh Flex CPU process.

use std::{
    env,
    error::Error,
    fs,
    time::{Duration, Instant},
};

use burn::{
    optim::{AdamWConfig, GradientsParams, ModuleOptimizer},
    serde::Serialize,
    tensor::{DType, Device, Tensor},
};
use race_language_model::{
    batch::{InputMode, TokenBatch, TokenBatcher},
    config::{AttentionConfig, ConfigValidationError, PaperBeta, RunConfig},
    model::{Decoder, ModelError},
    race::ReferenceInputError,
    training::next_token_nll,
};
use serde_json::json;
use sha2::{Digest, Sha256};

const WEIGHT_SEED: u64 = 42;
const PLANE_SEED: u64 = 99;
const LEARNING_RATE: f64 = 0.001;
const RACE_BUDGET_BYTES: usize = 512 * 1024 * 1024;
const PAD: u32 = 0;
const FIRST_NONRESERVED: u32 = 3;
const VOCAB_SIZE: u32 = 64;

#[derive(Clone, Copy)]
enum Route {
    Exact,
    ComposedRace,
    NativeRace,
}

impl Route {
    fn parse(route: &str) -> Result<Self, Box<dyn Error>> {
        match route {
            "exact" => Ok(Self::Exact),
            "composed-race" => Ok(Self::ComposedRace),
            "native-race" => Ok(Self::NativeRace),
            _ => Err(format!("unknown benchmark route {route:?}").into()),
        }
    }

    fn attention_path(self) -> &'static str {
        match self {
            Self::Exact => "Masked Exact attention through Burn's autodiff decomposition.",
            Self::ComposedRace => "Composed learned PaperRatio with Flex cumulative sums.",
            Self::NativeRace => {
                "Native learned PaperRatio with streaming forward and chunk-replay backward."
            }
        }
    }

    fn config(self, tokens: usize) -> RunConfig {
        let mut config = RunConfig::default();
        config.model.max_positions = tokens;
        (config.attention, config.execution.reference_budget_bytes) = match self {
            Self::Exact => (AttentionConfig::Exact {}, None),
            Self::ComposedRace | Self::NativeRace => (
                AttentionConfig::RacePaperRatio {
                    semantics_version: 1,
                    tables: 3,
                    planes_per_table: 3,
                    beta: PaperBeta::Learned {},
                },
                Some(RACE_BUDGET_BYTES),
            ),
        };
        config
    }
}

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
struct Sample {
    forward_ns: u64,
    backward_ns: u64,
    optimizer_ns: u64,
    full_step_ns: u64,
    mean_nll: f32,
    gradient_tensors: usize,
}

fn main() -> Result<(), Box<dyn Error>> {
    let arguments: Vec<_> = env::args().skip(1).collect();
    if let [flag, route, tokens, budget] = arguments.as_slice()
        && flag == "--fit"
    {
        return fit(route, tokens.parse()?, budget.parse()?);
    }
    let [route_name, tokens, warmups, iterations] = arguments.as_slice() else {
        return Err(
            "usage: race-train-bench <exact|composed-race|native-race> <tokens> <warmups> <iterations>\n       race-train-bench --fit <composed-race|native-race> <tokens> <budget-bytes>".into(),
        );
    };
    let route = Route::parse(route_name)?;
    let tokens = tokens.parse::<usize>()?;
    let warmups = warmups.parse::<usize>()?;
    let iterations = iterations.parse::<usize>()?;
    if tokens == 0 || iterations == 0 {
        return Err("tokens and measured iterations must be positive".into());
    }
    if warmups
        .checked_add(iterations)
        .is_none_or(|updates| i32::try_from(updates).is_err())
    {
        return Err("total updates exceed the AdamW step count limit".into());
    }

    let config = route.config(tokens);
    let device = Device::flex().autodiff();
    let mut model = Decoder::init(&config, &device, WEIGHT_SEED, PLANE_SEED)?;
    let (batch, lane_supervised_counts, input_sha256) =
        synthetic_batch(tokens, config.model.vocab_size, &device)?;

    let mut optimizer = AdamWConfig::new().init();
    let mut samples = Vec::new();
    samples.try_reserve_exact(iterations)?;
    for _ in 0..warmups {
        (model, _) = step(model, &mut optimizer, &batch, route)?;
    }
    let warm_peak_rss_bytes = peak_rss_bytes()?;
    for _ in 0..iterations {
        let (updated, sample) = step(model, &mut optimizer, &batch, route)?;
        model = updated;
        samples.push(sample);
    }
    let peak_rss_bytes = peak_rss_bytes()?;

    let report = json!({
        "schema_version": 1,
        "backend": "flex",
        "dtype": "f32",
        "route": route_name,
        "attention_path": route.attention_path(),
        "config": config,
        "weight_seed": WEIGHT_SEED,
        "plane_seed": PLANE_SEED,
        "batch_size": lane_supervised_counts.len(),
        "tokens": tokens,
        "lane_supervised_counts": lane_supervised_counts,
        "supervised_count": batch.supervised_count,
        "input_sha256": input_sha256,
        "warmups": warmups,
        "iterations": iterations,
        "optimizer": "adamw_default",
        "learning_rate": LEARNING_RATE,
        "samples": samples,
        "warm_peak_rss_bytes": warm_peak_rss_bytes,
        "peak_rss_bytes": peak_rss_bytes,
        "timing_boundaries": {
            "forward": "Masked decoder logits and next-token mean NLL on the device.",
            "backward": "Mean NLL backward and collection of parameter gradients.",
            "optimizer": "One default AdamW step with the collected gradients.",
            "full_step": "Decoder, NLL, backward, nonempty gradient check, finite loss read, and AdamW. The benchmark uses checked collation and omits the ordinary train-step mask/count and finite-gradient scans.",
            "synchronization": "Native and composed Flex operations execute eagerly on the CPU. The loss scalar is read before AdamW. No additional device synchronization is needed.",
        },
        "memory_method": "Linux /proc/self/status VmHWM in KiB, converted to bytes. This is the process lifetime resident high-water mark at the end of warmups and after all measured updates and includes startup, the allocator, and operator workspace.",
    });
    println!("{}", serde_json::to_string(&report)?);
    Ok(())
}

fn fit(route_name: &str, tokens: usize, budget: usize) -> Result<(), Box<dyn Error>> {
    let route = Route::parse(route_name)?;
    if matches!(route, Route::Exact) || !(1..=2048).contains(&tokens) || budget == 0 {
        return Err(
            "fit requires a RACE route, 1..=2048 tokens, and a positive byte budget".into(),
        );
    }
    let mut config = route.config(tokens);
    config.execution.reference_budget_bytes = Some(budget);
    let device = Device::flex().autodiff();
    let outcome = match Decoder::init(&config, &device, WEIGHT_SEED, PLANE_SEED) {
        Err(ModelError::Config(ConfigValidationError::Reference(
            ReferenceInputError::BudgetExceeded {
                estimated_bytes,
                budget_bytes,
            },
        ))) => fit_rejection("configuration", estimated_bytes, budget_bytes),
        Err(error) => return Err(error.into()),
        Ok(model) => {
            let (batch, lane_supervised_counts, input_sha256) =
                synthetic_batch(tokens, config.model.vocab_size, &device)?;
            match decoder_logits(&model, &batch, route) {
                Err(error) => match error.as_ref() {
                    ModelError::Reference(ReferenceInputError::BudgetExceeded {
                        estimated_bytes,
                        budget_bytes,
                    }) => fit_rejection("batched_forward", *estimated_bytes, *budget_bytes),
                    _ => return Err(error),
                },
                Ok(logits) => {
                    let shape = logits.dims();
                    if shape != [2, tokens, config.model.vocab_size]
                        || logits.dtype() != DType::F32
                        || !logits
                            .detach()
                            .is_finite()
                            .all()
                            .try_into_scalar::<bool>()?
                    {
                        return Err(
                            "fit forward must produce finite FP32 [2,T,vocab] logits".into()
                        );
                    }
                    json!({
                        "status": "accepted",
                        "stage": "batched_forward",
                        "logits_shape": shape,
                        "finite": true,
                        "lane_supervised_counts": lane_supervised_counts,
                        "input_sha256": input_sha256,
                    })
                }
            }
        }
    };
    let report = json!({
        "schema_version": 1,
        "kind": "logical_budget_fit",
        "backend": "flex",
        "dtype": "f32",
        "route": route_name,
        "config": config,
        "weight_seed": WEIGHT_SEED,
        "plane_seed": PLANE_SEED,
        "batch_size": 2,
        "tokens": tokens,
        "budget_bytes": budget,
        "outcome": outcome,
    });
    println!("{}", serde_json::to_string(&report)?);
    Ok(())
}

fn fit_rejection(stage: &str, estimated_bytes: usize, budget_bytes: usize) -> serde_json::Value {
    json!({
        "status": "rejected",
        "stage": stage,
        "error": "BudgetExceeded",
        "estimated_bytes": estimated_bytes,
        "budget_bytes": budget_bytes,
    })
}

fn step(
    model: Decoder,
    optimizer: &mut ModuleOptimizer,
    batch: &TokenBatch,
    route: Route,
) -> Result<(Decoder, Sample), Box<dyn Error>> {
    let start = Instant::now();
    let logits = decoder_logits(&model, batch, route)?;
    let nll = next_token_nll(logits, batch)?;
    let forward_end = Instant::now();
    let grads = GradientsParams::from_grads(nll.mean.clone().backward(), &model);
    let backward_end = Instant::now();

    let gradient_tensors = grads.len();
    if gradient_tensors == 0 {
        return Err("benchmark update produced no parameter gradients".into());
    }
    let data = nll.mean.detach().try_into_data()?;
    let [mean_nll] = data.as_slice::<f32>()? else {
        return Err("benchmark expected one FP32 loss scalar".into());
    };
    if !mean_nll.is_finite() {
        return Err("benchmark update produced a nonfinite mean NLL".into());
    }

    let optimizer_start = Instant::now();
    let model = optimizer.step(LEARNING_RATE, model, grads);
    let end = Instant::now();
    let sample = Sample {
        forward_ns: duration_ns(forward_end - start)?,
        backward_ns: duration_ns(backward_end - forward_end)?,
        optimizer_ns: duration_ns(end - optimizer_start)?,
        full_step_ns: duration_ns(end - start)?,
        mean_nll: *mean_nll,
        gradient_tensors,
    };
    Ok((model, sample))
}

fn decoder_logits(
    model: &Decoder,
    batch: &TokenBatch,
    route: Route,
) -> Result<Tensor<3>, Box<ModelError>> {
    let inputs = batch.inputs.clone();
    let validity = Some(&batch.input_validity);
    match route {
        Route::Exact | Route::ComposedRace => model.forward(inputs, validity, 0),
        Route::NativeRace => model.forward_native_training(inputs, validity, 0),
    }
    .map_err(Box::new)
}

fn synthetic_batch(
    tokens: usize,
    vocab_size: usize,
    device: &Device,
) -> Result<(TokenBatch, [usize; 2], String), Box<dyn Error>> {
    let lanes = [tokens, tokens - tokens / 8];
    let windows = [
        synthetic_window(0, lanes[0])?,
        synthetic_window(1, lanes[1])?,
    ];
    let input_sha256 = window_sha256(&windows);
    let batch = TokenBatcher {
        width: tokens,
        vocab_size,
        pad_id: PAD,
        input_mode: InputMode::Paired,
    }
    .collate(&windows, device)?;
    if batch.supervised_count != lanes.iter().sum::<usize>() {
        return Err("paired synthetic windows have unexpected supervised counts".into());
    }
    Ok((batch, lanes, input_sha256))
}

fn synthetic_window(lane: u32, supervised: usize) -> Result<Vec<u32>, Box<dyn Error>> {
    let length = supervised
        .checked_add(1)
        .ok_or("synthetic window length overflows")?;
    let vocabulary = VOCAB_SIZE - FIRST_NONRESERVED;
    let pattern = (0..vocabulary)
        .map(|position| FIRST_NONRESERVED + (position * 17 + lane * 23) % vocabulary);
    let mut ids = Vec::new();
    ids.try_reserve_exact(length)?;
    ids.extend(pattern.cycle().take(length));
    Ok(ids)
}

fn window_sha256(windows: &[Vec<u32>]) -> String {
    let mut sha256 = Sha256::new();
    for id in windows.iter().flatten() {
        sha256.update(id.to_le_bytes());
    }
    format!("{:x}", sha256.finalize())
}

fn duration_ns(duration: Duration) -> Result<u64, Box<dyn Error>> {
    let ns = u64::try_from(duration.as_nanos())?;
    if ns == 0 {
        return Err("benchmark timer has insufficient resolution".into());
    }
    Ok(ns)
}

fn peak_rss_bytes() -> Result<u64, Box<dyn Error>> {
    let status = fs::read_to_string("/proc/self/status")?;
    let high_water = status
        .lines()
        .find_map(|line| line.strip_prefix("VmHWM:"))
        .ok_or("Linux process status has no VmHWM field")?;
    let mut fields = high_water.split_whitespace();
    let (Some(kib), Some("kB"), None) = (fields.next(), fields.next(), fields.next()) else {
        return Err("Linux VmHWM field is expected in KiB".into());
    };
    kib.parse::<u64>()?
        .checked_mul(1024)
        .filter(|&bytes| bytes > 0)
        .ok_or_else(|| "Linux VmHWM must be positive and fit a byte count".into())
}
