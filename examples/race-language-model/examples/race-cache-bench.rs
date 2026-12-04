//! Compare checked batch-one cached Exact and RACE inference on prepared Flex exports.

use std::{
    env,
    error::Error,
    ffi::OsStr,
    fs, iter,
    path::Path,
    time::{Duration, Instant},
};

use burn::serde::Serialize;
use race_language_model::{
    artifact::{ModelInitialization, ModelManifest},
    cache::{
        CacheError, CacheModelIdentity, CacheReadoutPreference, CacheSession, PrefillError,
        SessionId, VerifiedRaceModel,
    },
    data::SpecialIds,
    exact_cache::{ExactCacheError, ExactCacheSession, VerifiedExactModel},
    inference::BosPolicy,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const PROMPT_LENGTHS: [usize; 4] = [4, 16, 32, 56];
const DECODE_STEPS: usize = 4;
const WARMUP_REPETITIONS: usize = 4;
const MEASURED_REPETITIONS: usize = 32;
const ISOLATED_WARMUPS: usize = 2;
type TrialTimings = (Duration, [Duration; DECODE_STEPS]);

fn main() -> Result<(), Box<dyn Error>> {
    let arguments: Vec<_> = env::args_os().skip(1).collect();
    match arguments.as_slice() {
        [flag, route, directory, prompt_tokens, repetitions] if flag == "--isolated" => isolated(
            IsolatedRoute::parse(route)?,
            Path::new(directory),
            parse_count(prompt_tokens)?,
            parse_count(repetitions)?,
        ),
        [exact_directory, race_directory] if exact_directory != "--isolated" => {
            compare_pair(Path::new(exact_directory), Path::new(race_directory))
        }
        _ => Err(concat!(
            "usage: cache-comparator-bench <exact-export> <race-export>\n",
            "   or: cache-comparator-bench --isolated <exact|composed-race|native-race> ",
            "<export> <prompt-tokens> <measured-repetitions>"
        )
        .into()),
    }
}

fn parse_count(value: &OsStr) -> Result<usize, Box<dyn Error>> {
    Ok(value.to_str().ok_or("expected an integer count")?.parse()?)
}

struct ForcedSequence {
    bos: u32,
    cycle: [u32; 2],
    decode: [u32; DECODE_STEPS],
}

impl ForcedSequence {
    fn new(manifest: &ModelManifest) -> Result<Self, Box<dyn Error>> {
        let SpecialIds { pad, bos, eos } = manifest.tokenizer.special_ids;
        let cycle: Vec<_> = (0..u32::try_from(manifest.model.vocab_size)?)
            .filter(|id| ![pad, bos, eos].contains(id))
            .take(2)
            .collect();
        let [first, second] = cycle.as_slice() else {
            return Err("benchmark needs two nonreserved token IDs".into());
        };
        let cycle = [*first, *second];
        let decode = std::array::from_fn(|index| cycle[index % cycle.len()]);
        Ok(Self { bos, cycle, decode })
    }

    fn prompt(&self, tokens: usize) -> Vec<u32> {
        iter::once(self.bos)
            .chain(self.cycle.into_iter().cycle())
            .take(tokens)
            .collect()
    }
}

fn compare_pair(exact_directory: &Path, race_directory: &Path) -> Result<(), Box<dyn Error>> {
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
    let sequence = ForcedSequence::new(&exact_manifest)?;
    let mut measurements = Vec::with_capacity(PROMPT_LENGTHS.len());
    for prompt_tokens in PROMPT_LENGTHS {
        let prompt = sequence.prompt(prompt_tokens);
        measurements.push(measure(&exact, &race, &prompt, &sequence.decode)?);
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
        "token_ids": {"bos": sequence.bos, "prompt_cycle": sequence.cycle, "forced_decode": sequence.decode},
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

#[derive(Clone, Copy)]
enum IsolatedRoute {
    Exact,
    ComposedRace,
    NativeRace,
}

impl IsolatedRoute {
    fn parse(value: &OsStr) -> Result<Self, Box<dyn Error>> {
        match value.to_str() {
            Some("exact") => Ok(Self::Exact),
            Some("composed-race") => Ok(Self::ComposedRace),
            Some("native-race") => Ok(Self::NativeRace),
            _ => Err("isolated route must be exact, composed-race or native-race".into()),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::ComposedRace => "composed-race",
            Self::NativeRace => "native-race",
        }
    }

    fn prefill_logit_rows(self) -> &'static str {
        match self {
            Self::Exact => "all_appended_rows",
            Self::ComposedRace | Self::NativeRace => "last_prompt_row",
        }
    }
}

enum IsolatedCache {
    Exact(Box<VerifiedExactModel>),
    Race(VerifiedRaceModel),
}

fn isolated(
    route: IsolatedRoute,
    directory: &Path,
    prompt_tokens: usize,
    repetitions: usize,
) -> Result<(), Box<dyn Error>> {
    if prompt_tokens == 0 || !(1..=64).contains(&repetitions) {
        return Err(
            "isolated prompt must be nonempty and measured repetitions must be in 1..=64".into(),
        );
    }
    let cache = match route {
        IsolatedRoute::Exact => {
            IsolatedCache::Exact(Box::new(VerifiedExactModel::load(directory)?))
        }
        IsolatedRoute::ComposedRace => IsolatedCache::Race(VerifiedRaceModel::load(directory)?),
        IsolatedRoute::NativeRace => IsolatedCache::Race(VerifiedRaceModel::load_with_preference(
            directory,
            CacheReadoutPreference::NativeFlex,
        )?),
    };
    let (identity, config, logical_cache_bytes) = match &cache {
        IsolatedCache::Exact(model) => (
            model.identity(),
            model.run_config(),
            model.logical_cache_bytes(),
        ),
        IsolatedCache::Race(model) => (
            model.identity(),
            model.run_config(),
            model.layout().logical_bytes,
        ),
    };
    let manifest = verified_manifest(directory, identity)?;
    let limit = config.model.max_positions;
    let final_position = prompt_tokens
        .checked_add(DECODE_STEPS)
        .filter(|&end| end <= limit)
        .ok_or("forced decode steps must fit after the prompt")?;
    let sequence = ForcedSequence::new(&manifest)?;
    let prompt = sequence.prompt(prompt_tokens);
    let decode = &sequence.decode;
    let mut input_digest = Sha256::new();
    for id in prompt.iter().chain(decode) {
        input_digest.update(id.to_le_bytes());
    }
    let next = sequence.cycle[0];
    let probe_cutoff = final_position == limit;
    let measurement = match &cache {
        IsolatedCache::Exact(model) => isolated_measurements(
            || exact_trial(model, &prompt, decode),
            |session| exact_cutoff(session, next, limit),
            prompt_tokens,
            repetitions,
            probe_cutoff,
        )?,
        IsolatedCache::Race(model) => isolated_measurements(
            || race_trial(model, &prompt, decode),
            |session| race_cutoff(model, session, next, limit),
            prompt_tokens,
            repetitions,
            probe_cutoff,
        )?,
    };
    let report = json!({
        "schema_version": 1,
        "backend": "flex",
        "dtype": "f32",
        "route": route.name(),
        "config": config,
        "manifest_sha256": identity.manifest_sha256,
        "config_sha256": identity.config_sha256,
        "model_sha256": manifest.model_record.sha256,
        "tokenizer_sha256": identity.tokenizer_sha256,
        "initialization": manifest.initialization,
        "logical_cache_bytes": logical_cache_bytes,
        "prefill_logit_rows": route.prefill_logit_rows(),
        "prompt_tokens": prompt_tokens,
        "decode_steps": DECODE_STEPS,
        "final_position": final_position,
        "input_ids_sha256": format!("{:x}", input_digest.finalize()),
        "token_ids": {"bos": sequence.bos, "prompt_cycle": sequence.cycle, "forced_decode": decode},
        "warmup_repetitions": ISOLATED_WARMUPS,
        "measured_repetitions": repetitions,
        "measurement": measurement,
    });
    println!("{}", serde_json::to_string(&report)?);
    Ok(())
}

fn isolated_measurements<S>(
    mut trial: impl FnMut() -> Result<(TrialTimings, S), Box<dyn Error>>,
    cutoff: impl FnOnce(S) -> Result<Value, Box<dyn Error>>,
    prompt_tokens: usize,
    repetitions: usize,
    probe_cutoff: bool,
) -> Result<Value, Box<dyn Error>> {
    for _ in 0..ISOLATED_WARMUPS {
        trial()?;
    }
    let warm_rss = peak_rss_bytes()?;
    let mut samples = Samples::default();
    let mut raw = Vec::with_capacity(repetitions);
    for _ in 1..repetitions {
        let (times, _) = trial()?;
        samples.record(times);
        raw.push(raw_trial(times)?);
    }
    let (times, session) = trial()?;
    let final_rss = peak_rss_bytes()?;
    let cutoff = if probe_cutoff {
        Some(cutoff(session)?)
    } else {
        None
    };
    samples.record(times);
    raw.push(raw_trial(times)?);
    let prefill_time: Duration = samples.prefill.iter().sum();
    let decode_time: Duration = samples.decode_one.iter().sum();
    let prefill_tokens = prompt_tokens * repetitions;
    let decode_tokens = DECODE_STEPS * repetitions;
    let summary = samples.summarize();
    Ok(json!({
        "samples": raw,
        "prefill": {"latency_us": summary.prefill, "tokens": prefill_tokens,
                    "tokens_per_second": prefill_tokens as f64 / prefill_time.as_secs_f64()},
        "decode_one": {"latency_us": summary.decode_one, "tokens": decode_tokens,
                       "tokens_per_second": decode_tokens as f64 / decode_time.as_secs_f64()},
        "warm_peak_rss_bytes": warm_rss,
        "final_peak_rss_bytes": final_rss,
        "observed_peak_rss_bytes": warm_rss.max(final_rss),
        "context_cutoff": cutoff,
    }))
}

fn raw_trial((prefill, decode_one): TrialTimings) -> Result<Value, Box<dyn Error>> {
    let prefill_ns = duration_ns(prefill)?;
    let decode_one_ns = decode_one
        .into_iter()
        .map(duration_ns)
        .collect::<Result<Vec<_>, _>>()?;
    Ok(json!({"prefill_ns": prefill_ns, "decode_one_ns": decode_one_ns}))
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
    let field = status
        .lines()
        .find_map(|line| line.strip_prefix("VmHWM:"))
        .ok_or("Linux process status has no VmHWM field")?;
    let mut fields = field.split_whitespace();
    let (Some(kib), Some("kB"), None) = (fields.next(), fields.next(), fields.next()) else {
        return Err("Linux VmHWM field is expected in KiB".into());
    };
    kib.parse::<u64>()?
        .checked_mul(1024)
        .filter(|&bytes| bytes > 0)
        .ok_or_else(|| "Linux VmHWM must be positive and fit a byte count".into())
}

fn exact_cutoff(
    mut session: ExactCacheSession<'_>,
    next: u32,
    limit: usize,
) -> Result<Value, Box<dyn Error>> {
    check_position(session.position(), limit)?;
    match session.append(&[next]) {
        Err(ExactCacheError::PositionLimit {
            start,
            tokens: 1,
            limit: checked_limit,
        }) if start == limit && checked_limit == limit => {}
        result => {
            return Err(format!("expected Exact position-limit rejection, got {result:?}").into());
        }
    }
    check_position(session.position(), limit)?;
    Ok(
        json!({"typed_error": "ExactCacheError::PositionLimit", "accepted_position": limit,
              "proposed_end": limit + 1, "kept_position": session.position(),
              "same_stamp_valid": null, "summary_bits_unchanged": null}),
    )
}

fn race_cutoff(
    model: &VerifiedRaceModel,
    mut session: CacheSession,
    next: u32,
    limit: usize,
) -> Result<Value, Box<dyn Error>> {
    check_position(session.position(), limit)?;
    let stamp = session.stamp();
    let before = summary_bits(&session)?;
    match model.decode_one(&mut session, &stamp, next) {
        Err(PrefillError::Cache(CacheError::PositionLimit {
            end,
            limit: checked_limit,
        })) if end == limit + 1 && checked_limit == limit => {}
        result => {
            return Err(format!("expected RACE position-limit rejection, got {result:?}").into());
        }
    }
    check_position(session.position(), limit)?;
    if model.validate_append(&session, &stamp, 0)? != (limit..limit)
        || summary_bits(&session)? != before
    {
        return Err("RACE cutoff changed the stamp or summary bits".into());
    }
    Ok(
        json!({"typed_error": "PrefillError::Cache(CacheError::PositionLimit)",
              "accepted_position": limit, "proposed_end": limit + 1, "kept_position": session.position(),
              "same_stamp_valid": true, "summary_bits_unchanged": true}),
    )
}

fn summary_bits(session: &CacheSession) -> Result<Vec<u32>, Box<dyn Error>> {
    let mut bits = Vec::new();
    for layer in session.summaries() {
        let mass = layer.mass().clone().try_into_data()?.try_to_vec::<f32>()?;
        let weighted = layer
            .weighted_values()
            .clone()
            .try_into_data()?
            .try_to_vec::<f32>()?;
        bits.extend(mass.into_iter().chain(weighted).map(f32::to_bits));
    }
    Ok(bits)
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
    fn record(&mut self, (prefill, decode_one): TrialTimings) {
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
        let run_exact = || exact_trial(exact, prompt, forced_ids).map(|(times, _)| times);
        let run_race = || race_trial(race, prompt, forced_ids).map(|(times, _)| times);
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

fn exact_trial<'a>(
    model: &'a VerifiedExactModel,
    prompt: &[u32],
    forced_ids: &[u32; DECODE_STEPS],
) -> Result<(TrialTimings, ExactCacheSession<'a>), Box<dyn Error>> {
    let mut session = model.open_session()?;
    let prefill = time_call(|| session.append(prompt))?;
    check_position(session.position(), prompt.len())?;
    let mut decode_one = [Duration::ZERO; DECODE_STEPS];
    for (index, (&token, duration)) in forced_ids.iter().zip(&mut decode_one).enumerate() {
        *duration = time_call(|| session.append(&[token]))?;
        check_position(session.position(), prompt.len() + index + 1)?;
    }
    Ok(((prefill, decode_one), session))
}

fn race_trial(
    model: &VerifiedRaceModel,
    prompt: &[u32],
    forced_ids: &[u32; DECODE_STEPS],
) -> Result<(TrialTimings, CacheSession), Box<dyn Error>> {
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
    Ok(((prefill, decode_one), session))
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
