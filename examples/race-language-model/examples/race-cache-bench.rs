//! Compare checked batch-one cached Exact and RACE inference on prepared Flex exports.

use std::{
    env,
    error::Error,
    fs, iter,
    path::Path,
    time::{Duration, Instant},
};

use burn::serde::Serialize;
use race_language_model::{
    artifact::{ModelInitialization, ModelManifest},
    cache::{CacheModelIdentity, SessionId, VerifiedRaceModel},
    data::SpecialIds,
    exact_cache::VerifiedExactModel,
    inference::BosPolicy,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const PROMPT_LENGTHS: [usize; 4] = [4, 16, 32, 56];
const DECODE_STEPS: usize = 4;
const WARMUP_REPETITIONS: usize = 4;
const MEASURED_REPETITIONS: usize = 32;

fn main() -> Result<(), Box<dyn Error>> {
    let arguments: Vec<_> = env::args_os().skip(1).collect();
    let [exact_directory, race_directory] = arguments.as_slice() else {
        return Err("usage: cache-comparator-bench <exact-export> <race-export>".into());
    };
    let exact_directory = Path::new(exact_directory);
    let race_directory = Path::new(race_directory);
    let exact = VerifiedExactModel::load(exact_directory)?;
    let race = VerifiedRaceModel::load(race_directory)?;
    let exact_manifest = verified_manifest(exact_directory, exact.identity())?;
    let race_manifest = verified_manifest(race_directory, race.identity())?;
    check_pair(&exact_manifest, &race_manifest, exact.identity())?;

    let model = &exact.run_config().model;
    let max_prompt = PROMPT_LENGTHS[PROMPT_LENGTHS.len() - 1];
    if model.max_positions < max_prompt + DECODE_STEPS {
        return Err(format!(
            "benchmark needs a context of at least {} positions, got {}",
            max_prompt + DECODE_STEPS,
            model.max_positions
        )
        .into());
    }
    let SpecialIds { pad, bos, eos } = exact_manifest.tokenizer.special_ids;
    let cycle: Vec<_> = (0..u32::try_from(model.vocab_size)?)
        .filter(|id| ![pad, bos, eos].contains(id))
        .take(2)
        .collect();
    let [first, second] = cycle.as_slice() else {
        return Err("benchmark needs two nonreserved token IDs".into());
    };
    let cycle = [*first, *second];
    let forced_ids = std::array::from_fn(|index| cycle[index % cycle.len()]);
    let mut measurements = Vec::with_capacity(PROMPT_LENGTHS.len());
    for prompt_tokens in PROMPT_LENGTHS {
        let prompt: Vec<_> = iter::once(bos)
            .chain(cycle.into_iter().cycle())
            .take(prompt_tokens)
            .collect();
        measurements.push(measure(&exact, &race, &prompt, &forced_ids)?);
    }

    let report = json!({
        "schema_version": 1,
        "backend": "flex",
        "dtype": "f32",
        "model": model,
        "tokenizer_sha256": exact.identity().tokenizer_sha256,
        "warmup_repetitions": WARMUP_REPETITIONS,
        "measured_repetitions": MEASURED_REPETITIONS,
        "decode_steps": DECODE_STEPS,
        "latency_unit": "microseconds",
        "percentile_method": "nearest_rank",
        "timing_boundary": "Checked append through returned logits after session allocation, without sampling or extra host readback.",
        "token_ids": {"bos": bos, "prompt_cycle": cycle, "forced_decode": forced_ids},
        "exact": {
            "manifest_sha256": exact.identity().manifest_sha256,
            "config_sha256": exact.identity().config_sha256,
            "model_sha256": exact_manifest.model_record.sha256,
            "attention": exact_manifest.attention,
            "logical_cache_bytes": exact.logical_cache_bytes(),
            "prefill_logit_rows": "all_appended_rows",
            "cache_implementation": "Fixed-capacity K/V with composed Flex attention over capacity and possible full-buffer copy-on-write during staging.",
        },
        "race": {
            "manifest_sha256": race.identity().manifest_sha256,
            "config_sha256": race.identity().config_sha256,
            "model_sha256": race_manifest.model_record.sha256,
            "attention": race_manifest.attention,
            "logical_cache_bytes": race.layout().logical_bytes,
            "initialization": race_manifest.initialization,
            "prefill_logit_rows": "last_prompt_row",
            "cache_implementation": "Fixed-size mass and weighted-value summaries with the Flex reference readout.",
        },
        "measurements": measurements,
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn verified_manifest(
    directory: &Path,
    identity: &CacheModelIdentity,
) -> Result<ModelManifest, Box<dyn Error>> {
    let path = directory.join("manifest.json");
    let bytes = fs::read(&path)?;
    if format!("{:x}", Sha256::digest(&bytes)) != identity.manifest_sha256 {
        return Err(format!("manifest changed after verification: {}", path.display()).into());
    }
    Ok(serde_json::from_slice(&bytes)?)
}

fn check_pair(
    exact: &ModelManifest,
    race: &ModelManifest,
    exact_identity: &CacheModelIdentity,
) -> Result<(), Box<dyn Error>> {
    if exact.model != race.model
        || exact.position_policy != race.position_policy
        || exact.tokenizer != race.tokenizer
    {
        return Err(
            "benchmark exports must have matching geometry, positions and tokenizer".into(),
        );
    }
    match &race.initialization {
        Some(ModelInitialization::FromExact {
            source_manifest_sha256,
            source_model_sha256,
            ..
        }) if source_manifest_sha256 == &exact_identity.manifest_sha256
            && source_model_sha256 == &exact.model_record.sha256 =>
        {
            Ok(())
        }
        _ => Err("RACE export must record an Exact transfer from the supplied Exact export".into()),
    }
}

#[derive(Default)]
struct Samples {
    prefill: Vec<Duration>,
    decode_one: Vec<Duration>,
}

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
struct Latencies {
    samples: usize,
    p50: f64,
    p95: f64,
}

impl Latencies {
    fn from_samples(mut times: Vec<Duration>) -> Self {
        times.sort_unstable();
        let samples = times.len();
        let nearest_rank = |percent: usize| {
            let rank = (samples * percent).div_ceil(100);
            times[rank - 1].as_secs_f64() * 1_000_000.0
        };
        Self {
            samples,
            p50: nearest_rank(50),
            p95: nearest_rank(95),
        }
    }
}

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
struct TrialSummary {
    prefill: Latencies,
    decode_one: Latencies,
}

impl Samples {
    fn record(&mut self, (prefill, decode_one): (Duration, [Duration; DECODE_STEPS])) {
        self.prefill.push(prefill);
        self.decode_one.extend(decode_one);
    }

    fn summarize(self) -> TrialSummary {
        TrialSummary {
            prefill: Latencies::from_samples(self.prefill),
            decode_one: Latencies::from_samples(self.decode_one),
        }
    }
}

fn measure(
    exact: &VerifiedExactModel,
    race: &VerifiedRaceModel,
    prompt: &[u32],
    forced_ids: &[u32; DECODE_STEPS],
) -> Result<Value, Box<dyn Error>> {
    let mut exact_samples = Samples::default();
    let mut race_samples = Samples::default();
    for repetition in 0..WARMUP_REPETITIONS + MEASURED_REPETITIONS {
        let run_exact = || exact_trial(exact, prompt, forced_ids);
        let run_race = || race_trial(race, prompt, forced_ids);
        // Alternate which model runs first to avoid a fixed order within each pair.
        let (exact_times, race_times) = if repetition.is_multiple_of(2) {
            (run_exact()?, run_race()?)
        } else {
            let race_times = run_race()?;
            (run_exact()?, race_times)
        };
        if repetition >= WARMUP_REPETITIONS {
            exact_samples.record(exact_times);
            race_samples.record(race_times);
        }
    }
    Ok(json!({
        "prompt_tokens": prompt.len(),
        "exact": exact_samples.summarize(),
        "race": race_samples.summarize(),
    }))
}

fn exact_trial(
    model: &VerifiedExactModel,
    prompt: &[u32],
    forced_ids: &[u32; DECODE_STEPS],
) -> Result<(Duration, [Duration; DECODE_STEPS]), Box<dyn Error>> {
    let mut session = model.open_session()?;
    let prefill = time_call(|| session.append(prompt))?;
    check_position(session.position(), prompt.len())?;
    let mut decode_one = [Duration::ZERO; DECODE_STEPS];
    for (index, (&token, duration)) in forced_ids.iter().zip(&mut decode_one).enumerate() {
        *duration = time_call(|| session.append(&[token]))?;
        check_position(session.position(), prompt.len() + index + 1)?;
    }
    Ok((prefill, decode_one))
}

fn race_trial(
    model: &VerifiedRaceModel,
    prompt: &[u32],
    forced_ids: &[u32; DECODE_STEPS],
) -> Result<(Duration, [Duration; DECODE_STEPS]), Box<dyn Error>> {
    let mut session = model.open_session(SessionId(0))?;
    let stamp = session.stamp();
    let prefill = time_call(|| model.prefill(&mut session, &stamp, prompt, BosPolicy::AsProvided))?;
    check_position(session.position(), prompt.len())?;
    let mut decode_one = [Duration::ZERO; DECODE_STEPS];
    for (index, (&token, duration)) in forced_ids.iter().zip(&mut decode_one).enumerate() {
        let stamp = session.stamp();
        *duration = time_call(|| model.decode_one(&mut session, &stamp, token))?;
        check_position(session.position(), prompt.len() + index + 1)?;
    }
    Ok((prefill, decode_one))
}

fn time_call<T, E>(append: impl FnOnce() -> Result<T, E>) -> Result<Duration, E> {
    let started = Instant::now();
    // The checked APIs finish their finite-value read before returning the logits.
    let output = append()?;
    let elapsed = started.elapsed();
    drop(output);
    Ok(elapsed)
}

fn check_position(position: usize, expected: usize) -> Result<(), Box<dyn Error>> {
    if position != expected {
        return Err(format!("cache committed position {position}, expected {expected}").into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn latencies_sort_and_use_nearest_rank_in_microseconds() {
        let times = (1..=32).rev().map(Duration::from_micros).collect();
        let latencies = Latencies::from_samples(times);
        assert_eq!(latencies.samples, 32);
        assert!((latencies.p50 - 16.0).abs() < 1e-9);
        assert!((latencies.p95 - 31.0).abs() < 1e-9);
    }
}
