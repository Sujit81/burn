//! Compare checked batch-one cached Exact and RACE inference on verified exports.

use std::{
    env,
    error::Error,
    ffi::{OsStr, OsString},
    fs, iter,
    path::Path,
    time::{Duration, Instant},
};

use burn::{
    serde::Serialize,
    tensor::{DType, Device, FloatDType, Tensor},
};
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
const MATCHED_WARMUPS: usize = 2;
type TrialTimings = (Duration, [Duration; DECODE_STEPS]);
const USAGE: &str = concat!(
    "usage: cache-comparator-bench <exact-export> <race-export>\n",
    "   or: cache-comparator-bench --isolated <exact|composed-race|native-race> ",
    "<export> <prompt-tokens> <measured-repetitions>\n",
    "   or: cache-comparator-bench --matched <flex|cuda:INDEX> ",
    "<exact-export> <race-export> <prompt-tokens> <measured-repetitions>"
);

fn main() -> Result<(), Box<dyn Error>> {
    let arguments: Vec<_> = env::args_os().skip(1).collect();
    run(&arguments)
}

fn run(arguments: &[OsString]) -> Result<(), Box<dyn Error>> {
    match arguments {
        [flag, matched @ ..] if flag == "--matched" => {
            let [selector, exact, race, prompt, repetitions] = matched else {
                return Err(USAGE.into());
            };
            matched_pair(
                MatchedDevice::parse(selector)?,
                Path::new(exact),
                Path::new(race),
                parse_count(prompt)?,
                parse_count(repetitions)?,
            )
        }
        [flag, route, directory, prompt_tokens, repetitions] if flag == "--isolated" => isolated(
            IsolatedRoute::parse(route)?,
            Path::new(directory),
            parse_count(prompt_tokens)?,
            parse_count(repetitions)?,
        ),
        [exact_directory, race_directory] if exact_directory != "--isolated" => {
            compare_pair(Path::new(exact_directory), Path::new(race_directory))
        }
        _ => Err(USAGE.into()),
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

fn input_ids_sha256(prompt: &[u32], decode: &[u32]) -> String {
    let mut digest = Sha256::new();
    for id in prompt.iter().chain(decode) {
        digest.update(id.to_le_bytes());
    }
    format!("{:x}", digest.finalize())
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MatchedDevice {
    Flex,
    Cuda(usize),
}

impl MatchedDevice {
    fn parse(value: &OsStr) -> Result<Self, Box<dyn Error>> {
        if value == "flex" {
            return Ok(Self::Flex);
        }
        let index = value
            .to_str()
            .and_then(|value| value.strip_prefix("cuda:"))
            .filter(|index| !index.is_empty() && index.bytes().all(|byte| byte.is_ascii_digit()))
            .and_then(|index| index.parse().ok())
            .ok_or("matched device must be flex or cuda:INDEX with a nonnegative decimal index")?;
        Ok(Self::Cuda(index))
    }

    fn load_pair(
        self,
        exact: &Path,
        race: &Path,
    ) -> Result<(VerifiedExactModel, VerifiedRaceModel), Box<dyn Error>> {
        match self {
            Self::Flex => Ok((
                VerifiedExactModel::load(exact)?,
                VerifiedRaceModel::load(race)?,
            )),
            Self::Cuda(index) => {
                #[cfg(feature = "native-cubecl-cuda")]
                {
                    Ok((
                        VerifiedExactModel::load_cuda(exact, index)?,
                        VerifiedRaceModel::load_cuda(race, index)?,
                    ))
                }
                #[cfg(not(feature = "native-cubecl-cuda"))]
                {
                    let _ = index;
                    Err("matched CUDA benchmark requires the native-cubecl-cuda feature".into())
                }
            }
        }
    }

    fn strategies(self) -> (Value, Value) {
        match self {
            Self::Flex => (
                json!({"configured": "composed_cached_attention", "actual": "composed_cached_attention"}),
                json!({"configured": "composed_race_reference", "actual": "composed_race_reference"}),
            ),
            Self::Cuda(_) => {
                #[cfg(feature = "native-cubecl-cuda")]
                {
                    use burn_cubecl::kernel::attention::AttentionStrategy;

                    let exact =
                        if matches!(AttentionStrategy::default(), AttentionStrategy::Fallback) {
                            json!({"configured": "fallback", "actual": "fallback"})
                        } else {
                            json!({"configured": "autotune_with_fallback", "actual": null})
                        };
                    (
                        exact,
                        json!({"configured": "native_cubecl_cuda", "actual": "native_cubecl_cuda"}),
                    )
                }
                #[cfg(not(feature = "native-cubecl-cuda"))]
                unreachable!("CUDA cannot load without the feature")
            }
        }
    }
}

fn matched_pair(
    selector: MatchedDevice,
    exact_directory: &Path,
    race_directory: &Path,
    prompt_tokens: usize,
    repetitions: usize,
) -> Result<(), Box<dyn Error>> {
    if prompt_tokens == 0 || !(1..=64).contains(&repetitions) {
        return Err(
            "matched prompt must be nonempty and measured repetitions must be in 1..=64".into(),
        );
    }
    let final_position = prompt_tokens
        .checked_add(DECODE_STEPS)
        .ok_or("matched context size overflows")?;
    let (exact, race) = selector.load_pair(exact_directory, race_directory)?;
    let device = exact.device();
    if device != race.device()
        || device.is_autodiff()
        || device.settings().float_dtype != FloatDType::F32
    {
        return Err("matched models must share the same plain FP32 device".into());
    }
    let exact_manifest = verified_manifest(exact_directory, exact.identity())?;
    let race_manifest = verified_manifest(race_directory, race.identity())?;
    check_pair(&exact_manifest, &race_manifest, exact.identity())?;
    let model = &exact.run_config().model;
    if final_position > model.max_positions {
        return Err("forced decode steps must fit after the matched prompt".into());
    }

    let sequence = ForcedSequence::new(&exact_manifest)?;
    let prompt = sequence.prompt(prompt_tokens);
    let decode = &sequence.decode;
    device.sync()?;
    let loaded_rss = peak_rss_bytes()?;
    let loaded_allocator = cuda_allocator_usage(&device);
    let mut exact_trials = Vec::with_capacity(repetitions);
    let mut race_trials = Vec::with_capacity(repetitions);
    for repetition in 0..MATCHED_WARMUPS + repetitions {
        let run_exact = || matched_exact_trial(&exact, &device, &prompt, decode);
        let run_race = || matched_race_trial(&race, &device, &prompt, decode);
        let (exact_timing, race_timing) = if repetition.is_multiple_of(2) {
            (run_exact()?, run_race()?)
        } else {
            let race_timing = run_race()?;
            (run_exact()?, race_timing)
        };
        if repetition >= MATCHED_WARMUPS {
            exact_trials.push(exact_timing);
            race_trials.push(race_timing);
        }
    }
    device.sync()?;
    let final_rss = peak_rss_bytes()?;
    let final_allocator = cuda_allocator_usage(&device);
    let (exact_strategy, race_strategy) = selector.strategies();
    let (backend, cuda_index) = match selector {
        MatchedDevice::Flex => ("flex", None),
        MatchedDevice::Cuda(index) => ("cuda", Some(index)),
    };
    let report = json!({
        "schema_version": 1,
        "benchmark": "matched_last_row",
        "dtype": "f32",
        "device": {"backend": backend, "cuda_index": cuda_index, "description": device_description(&device)},
        "model": model,
        "workload": {
            "prompt_tokens": prompt_tokens, "decode_steps": DECODE_STEPS, "final_position": final_position,
            "input_ids_sha256": input_ids_sha256(&prompt, decode),
            "token_ids": {"bos": sequence.bos, "prompt_cycle": sequence.cycle, "forced_decode": decode},
            "warmup_repetitions": MATCHED_WARMUPS, "measured_repetitions": repetitions,
        },
        "latency_unit": "microseconds",
        "percentile_method": "nearest_rank",
        "timing_boundary": "Each fresh session is allocated and synchronized before timing. Each timer measures the checked call through returned logits and committed state, including its finite-flag read. Output metadata and cursor checks follow timing. The workload forces token IDs and keeps logits on the device. Exact and RACE alternate first within each pair.",
        "routes": {
            "exact": {
                "manifest_sha256": exact.identity().manifest_sha256, "config_sha256": exact.identity().config_sha256,
                "model_sha256": exact_manifest.model_record.sha256, "tokenizer_sha256": exact.identity().tokenizer_sha256,
                "attention": exact_manifest.attention, "logical_cache_bytes": exact.logical_cache_bytes(),
                "prefill_logit_rows": "last_prompt_row", "strategy": exact_strategy,
                "timing": matched_measurement(exact_trials, prompt_tokens)?,
            },
            "race": {
                "manifest_sha256": race.identity().manifest_sha256, "config_sha256": race.identity().config_sha256,
                "model_sha256": race_manifest.model_record.sha256, "tokenizer_sha256": race.identity().tokenizer_sha256,
                "attention": race_manifest.attention, "initialization": race_manifest.initialization,
                "logical_cache_bytes": race.layout().logical_bytes, "prefill_logit_rows": "last_prompt_row",
                "strategy": race_strategy, "timing": matched_measurement(race_trials, prompt_tokens)?,
            },
        },
        "memory": {
            "host_pair_vm_hwm_bytes": {"after_load": loaded_rss, "after_trials": final_rss},
            "cuda_pair_allocator_usage": {"after_load": loaded_allocator, "after_trials": final_allocator},
            "scope": "Host VmHWM is the Linux process high-water mark for both models, including startup and completed trials at each boundary. CUDA values, when available, are pair-wide snapshots of CubeCL device allocator usage across streams. Logical cache bytes describe retained request state.",
        },
    });
    println!("{}", serde_json::to_string(&report)?);
    Ok(())
}

fn matched_measurement(
    times: Vec<TrialTimings>,
    prompt_tokens: usize,
) -> Result<Value, Box<dyn Error>> {
    let mut samples = Samples::default();
    let mut raw = Vec::with_capacity(times.len());
    for trial in times {
        samples.record(trial);
        raw.push(raw_trial(trial)?);
    }
    let prefill_tokens = prompt_tokens
        .checked_mul(raw.len())
        .ok_or("matched prefill token count overflows")?;
    let decode_tokens = DECODE_STEPS * raw.len();
    let prefill_time: Duration = samples.prefill.iter().sum();
    let decode_time: Duration = samples.decode_one.iter().sum();
    let summary = samples.summarize();
    Ok(json!({
        "samples": raw,
        "prefill": {"latency_us": summary.prefill, "tokens": prefill_tokens,
                    "tokens_per_second": prefill_tokens as f64 / prefill_time.as_secs_f64()},
        "decode_one": {"latency_us": summary.decode_one, "tokens": decode_tokens,
                       "tokens_per_second": decode_tokens as f64 / decode_time.as_secs_f64()},
    }))
}

fn device_description(device: &Device) -> String {
    #[cfg(feature = "native-cubecl-cuda")]
    if let burn::backend::DispatchDevice::Cube(cuda @ burn_cubecl::CubeDevice::Cuda(_)) =
        device.as_dispatch()
    {
        return cuda.client().properties().identity.name.clone();
    }
    format!("{device:?}")
}

fn cuda_allocator_usage(device: &Device) -> Option<Value> {
    #[cfg(feature = "native-cubecl-cuda")]
    if let burn::backend::DispatchDevice::Cube(cuda @ burn_cubecl::CubeDevice::Cuda(_)) =
        device.as_dispatch()
    {
        let report = cuda.client().memory_report(cubecl::MemoryScope::Device);
        return (!report.streams.is_empty()).then(|| json!(report.usage()));
    }
    let _ = device;
    None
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
        "input_ids_sha256": input_ids_sha256(&prompt, decode),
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

fn matched_exact_trial(
    model: &VerifiedExactModel,
    device: &Device,
    prompt: &[u32],
    forced_ids: &[u32; DECODE_STEPS],
) -> Result<TrialTimings, Box<dyn Error>> {
    let mut session = model.open_session()?;
    let vocab = model.run_config().model.vocab_size;
    device.sync()?;
    let prefill = time_matched_call(device, vocab, || session.append_last(prompt))?;
    check_position(session.position(), prompt.len())?;
    let mut decode_one = [Duration::ZERO; DECODE_STEPS];
    for (index, (&token, duration)) in forced_ids.iter().zip(&mut decode_one).enumerate() {
        *duration = time_matched_call(device, vocab, || session.append_last(&[token]))?;
        check_position(session.position(), prompt.len() + index + 1)?;
    }
    Ok((prefill, decode_one))
}

fn matched_race_trial(
    model: &VerifiedRaceModel,
    device: &Device,
    prompt: &[u32],
    forced_ids: &[u32; DECODE_STEPS],
) -> Result<TrialTimings, Box<dyn Error>> {
    let mut session = model.open_session(SessionId(0))?;
    let vocab = model.run_config().model.vocab_size;
    let stamp = session.stamp();
    device.sync()?;
    let prefill = time_matched_call(device, vocab, || {
        model.prefill(&mut session, &stamp, prompt, BosPolicy::AsProvided)
    })?;
    check_position(session.position(), prompt.len())?;
    let mut decode_one = [Duration::ZERO; DECODE_STEPS];
    for (index, (&token, duration)) in forced_ids.iter().zip(&mut decode_one).enumerate() {
        let stamp = session.stamp();
        *duration = time_matched_call(device, vocab, || {
            model.decode_one(&mut session, &stamp, token)
        })?;
        check_position(session.position(), prompt.len() + index + 1)?;
    }
    Ok((prefill, decode_one))
}

fn time_matched_call<E: Error + 'static>(
    device: &Device,
    vocab: usize,
    append: impl FnOnce() -> Result<Tensor<2>, E>,
) -> Result<Duration, Box<dyn Error>> {
    let started = Instant::now();
    // The checked calls read the finite flag after writing new state and logits.
    let logits = append()?;
    let elapsed = started.elapsed();
    if logits.rank() != 2
        || logits.dims() != [1, vocab]
        || logits.dtype() != DType::F32
        || logits.device() != *device
        || logits.device().is_autodiff()
    {
        return Err("matched cache call must return one FP32 vocabulary row on its device".into());
    }
    Ok(elapsed)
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

    fn argument_error(arguments: &[&str]) -> String {
        let arguments: Vec<_> = arguments.iter().copied().map(OsString::from).collect();
        run(&arguments).unwrap_err().to_string()
    }

    #[test]
    fn matched_parser_accepts_explicit_devices_and_rejects_malformed_selectors() {
        assert_eq!(
            MatchedDevice::parse(OsStr::new("flex")).unwrap(),
            MatchedDevice::Flex
        );
        assert_eq!(
            MatchedDevice::parse(OsStr::new("cuda:2")).unwrap(),
            MatchedDevice::Cuda(2)
        );
        for device in [
            "cpu", "cuda", "cuda:", "cuda:-1", "cuda: 1", "cuda:+1", "cuda:1:2",
        ] {
            assert!(
                MatchedDevice::parse(OsStr::new(device)).is_err(),
                "{device}"
            );
        }
        assert_eq!(argument_error(&["--matched", "flex"]), USAGE);
        let overflow = usize::MAX.to_string();
        let args = |prompt, repetitions| {
            [
                "--matched",
                "flex",
                "missing-exact",
                "missing-race",
                prompt,
                repetitions,
            ]
        };
        let counts = "matched prompt must be nonempty and measured repetitions must be in 1..=64";
        assert_eq!(argument_error(&args("0", "1")), counts);
        assert_eq!(argument_error(&args("4", "0")), counts);
        assert_eq!(argument_error(&args("4", "65")), counts);
        assert_eq!(
            argument_error(&args(&overflow, "1")),
            "matched context size overflows"
        );
    }

    #[cfg(not(feature = "native-cubecl-cuda"))]
    #[test]
    fn matched_cuda_requires_its_feature_before_opening_artifacts() {
        assert_eq!(
            argument_error(&[
                "--matched",
                "cuda:0",
                "missing-exact",
                "missing-race",
                "4",
                "1"
            ]),
            "matched CUDA benchmark requires the native-cubecl-cuda feature"
        );
    }

    #[test]
    fn matched_trial_accounting_counts_prefill_tokens_and_each_decode_separately() {
        let times = (
            Duration::from_micros(2),
            [Duration::from_micros(1); DECODE_STEPS],
        );
        let report = matched_measurement(vec![times, times], 6).unwrap();
        assert_eq!(report["samples"].as_array().unwrap().len(), 2);
        assert_eq!(report["prefill"]["latency_us"]["samples"], 2);
        assert_eq!(report["prefill"]["tokens"], 12);
        assert_eq!(report["decode_one"]["latency_us"]["samples"], 8);
        assert_eq!(report["decode_one"]["tokens"], 8);
    }
}
