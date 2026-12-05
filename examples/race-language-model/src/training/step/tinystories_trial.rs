//! A wall-bounded training loop for the standalone TinyStories comparison.

mod optimizer;
#[cfg(test)]
mod readout_audit;
mod worker_wait;

use std::{
    fs,
    io::{BufRead, BufReader, Read},
    path::PathBuf,
};

use super::{
    measured::{InitialParameters, initial_parameters, write_json_new},
    *,
};
#[cfg(feature = "double-beta-v1")]
use crate::double_beta::{self, Identity as DoubleBetaIdentity};
#[cfg(feature = "key-norm-gate-v1")]
use crate::key_norm_gate::{Calibration, Identity as GateIdentity, save_candidate_model};
use crate::{
    artifact::{MANIFEST_FILE, ModelManifest, load_model_bundle, save_model_bundle},
    checkpoint::RestoredCheckpoint,
    data::sha256,
};

pub use crate::model::tinystories_trial::TrialRoute;
pub use optimizer::TrialOptimizer;
pub use worker_wait::WorkerWait;

const SCHEMA: u32 = 1;
const BATCH: usize = 8;
const BUCKET: NonZeroUsize = NonZeroUsize::new(256).unwrap();
const PREFETCH: usize = 2;
const TRACE: &str = "steps.jsonl";
const SNAPSHOTS: &str = "snapshots";
const BOUNDARY: &str = "boundary.json";
const MODEL: &str = "model";
const RESTART: &str = "restart";
const INITIAL_MODEL: &str = "initial-model";

const OPTIONS: EpochOptions = EpochOptions {
    step: PreparedStepOptions {
        batch_size: BATCH,
        learning_rate: 0.003,
        data_seed: 29,
        weight_seed: 42,
        plane_seed: 99,
    },
    accumulation_steps: 1,
    warmup_updates: 100,
};

pub struct TrialOptions<'a> {
    pub route: TrialRoute,
    pub seconds: NonZeroU64,
    pub max_updates: Option<NonZeroUsize>,
    pub snapshot_every: NonZeroUsize,
    pub snapshot_at: &'a [NonZeroUsize],
    pub export_initial: bool,
    pub data_seed: Option<u64>,
    pub weight_seed: Option<u64>,
    pub plane_seed: Option<u64>,
    pub final_save_seconds: NonZeroU64,
    pub resume_snapshot: Option<&'a Path>,
    pub worker_wait: WorkerWait,
    pub optimizer: TrialOptimizer,
    #[cfg(feature = "key-norm-gate-v1")]
    pub key_norm_calibration: Option<&'a Path>,
}

impl TrialOptions<'_> {
    fn epoch_options(&self) -> Result<EpochOptions, &'static str> {
        let mut options = OPTIONS;
        match (self.data_seed, self.weight_seed, self.plane_seed) {
            (None, None, None) => {}
            (Some(data_seed), Some(weight_seed), Some(plane_seed)) => {
                options.step.data_seed = data_seed;
                options.step.weight_seed = weight_seed;
                options.step.plane_seed = plane_seed;
            }
            _ => return Err("provide data, weight, and plane seeds together"),
        }
        Ok(options)
    }
}

#[cfg(test)]
mod option_tests {
    use super::*;

    #[test]
    fn explicit_seeds_resolve_as_one_tuple_without_changing_training_policy() {
        let mut trial = TrialOptions {
            #[cfg(feature = "key-norm-gate-v1")]
            key_norm_calibration: None,
            route: TrialRoute::ExperimentalPaperRatio,
            seconds: NonZeroU64::new(1).unwrap(),
            max_updates: None,
            snapshot_every: BUCKET,
            snapshot_at: &[],
            export_initial: false,
            data_seed: None,
            weight_seed: None,
            plane_seed: None,
            final_save_seconds: NonZeroU64::new(1).unwrap(),
            resume_snapshot: None,
            worker_wait: WorkerWait::default(),
            optimizer: TrialOptimizer::Adamw,
        };
        assert_eq!(trial.epoch_options().unwrap(), OPTIONS);
        trial.data_seed = Some(0);
        assert!(trial.epoch_options().is_err());
        trial.weight_seed = Some(43);
        trial.plane_seed = Some(101);
        let options = trial.epoch_options().unwrap();
        assert_eq!(
            (
                options.step.data_seed,
                options.step.weight_seed,
                options.step.plane_seed
            ),
            (0, 43, 101)
        );
        assert_eq!(options.step.batch_size, OPTIONS.step.batch_size);
        assert_eq!(options.step.learning_rate, OPTIONS.step.learning_rate);
        assert_eq!(options.warmup_updates, OPTIONS.warmup_updates);
        assert_eq!(options.accumulation_steps, OPTIONS.accumulation_steps);
    }
}

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
pub struct TrialReport {
    schema_version: u32,
    route: TrialRoute,
    config: RunConfig,
    options: EpochOptions,
    length_aware: bool,
    length_bucket_size: usize,
    prefetch_batches: usize,
    optimizer: TrialOptimizer,
    optimizer_parameter_counts: optimizer::ParameterCounts,
    worker_wait: WorkerWait,
    rayon_workers: usize,
    polling_workers: usize,
    worker_wait_scope: &'static str,
    shared_kernel_features: [&'static str; 4],
    initial_step: usize,
    #[serde(flatten)]
    initial_parameters: InitialParameters,
    manifest_sha256: String,
    tokenizer_sha256: String,
    progress: EpochProgress,
    stop_reason: StopReason,
    requested_ns: u64,
    final_save_allowance_ns: u64,
    setup_ns: u64,
    training_ns: u64,
    deadline_elapsed_ns: u64,
    deadline_overshoot_ns: u64,
    final_save_ns: u64,
    wall_ns: u64,
    #[serde(flatten)]
    training_timings: TrainingTimings,
    prefetch: PrefetchTimings,
    admissions: Admissions,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    snapshot_at: Vec<NonZeroUsize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    initial_export: Option<InitialExport>,
    #[cfg(feature = "key-norm-gate-v1")]
    #[serde(skip_serializing_if = "Option::is_none")]
    key_norm_gate: Option<GateIdentity>,
    #[cfg(feature = "double-beta-v1")]
    #[serde(skip_serializing_if = "Option::is_none")]
    double_beta: Option<DoubleBetaIdentity>,
    final_snapshot: SnapshotRef,
}

#[derive(Clone, Copy, Serialize)]
#[serde(crate = "burn::serde", rename_all = "snake_case")]
enum StopReason {
    Deadline,
    MaxUpdates,
}

#[derive(Default, Serialize)]
#[serde(crate = "burn::serde")]
struct TrainingTimings {
    /// All receive calls, including a timeout or a batch received after the deadline.
    batch_receive_wait_ns: u64,
    /// Receive time associated with a committed trace row.
    committed_batch_receive_wait_ns: u64,
    /// Committed updates through AdamW and trace row construction, before writes.
    update_ns: u64,
    periodic_snapshot_ns: u64,
}

#[derive(Default, Serialize)]
#[serde(crate = "burn::serde")]
struct PrefetchTimings {
    /// Iterator results, including an unsent final batch when the receiver stops.
    batches_collated: usize,
    batches_sent: usize,
    /// Ordered window selection, optional order fingerprinting, and tensor collation.
    selection_collation_ns: u64,
    /// Wall time inside queue send, including backpressure and a final abandoned send.
    send_wait_ns: u64,
}

#[derive(Clone, Copy, Default, Serialize)]
#[serde(crate = "burn::serde")]
struct Admissions {
    experimental_paper_ratio_layers: usize,
    tiled_exact_layers: usize,
    supplied_native_paper_ratio_layers: usize,
    chunked_vocab_updates: usize,
    dense_vocab_small_updates: usize,
    #[cfg(feature = "key-norm-gate-v1")]
    #[serde(skip_serializing_if = "is_zero")]
    key_norm_gate_v1_layers: usize,
    #[cfg(feature = "double-beta-v1")]
    #[serde(skip_serializing_if = "is_zero")]
    double_beta_v1_layers: usize,
}

#[cfg(any(feature = "key-norm-gate-v1", feature = "double-beta-v1"))]
fn is_zero(value: &usize) -> bool {
    *value == 0
}

impl Admissions {
    fn accepted(route: TrialRoute, layers: usize, chunked: bool) -> Self {
        let mut output = Self::default();
        match route {
            TrialRoute::ExperimentalPaperRatio => output.experimental_paper_ratio_layers = layers,
            TrialRoute::BurnExact => output.tiled_exact_layers = layers,
            TrialRoute::BurnNativePaperRatio => output.supplied_native_paper_ratio_layers = layers,
            #[cfg(feature = "key-norm-gate-v1")]
            TrialRoute::ExperimentalKeyNormGateV1 => output.key_norm_gate_v1_layers = layers,
            #[cfg(feature = "double-beta-v1")]
            TrialRoute::ExperimentalDoubleBetaV1 => output.double_beta_v1_layers = layers,
        }
        output.chunked_vocab_updates = usize::from(chunked);
        output.dense_vocab_small_updates = usize::from(!chunked);
        output
    }

    fn add(&mut self, rhs: Self) -> Result<(), &'static str> {
        #[cfg(feature = "double-beta-v1")]
        {
            self.double_beta_v1_layers =
                add_count(self.double_beta_v1_layers, rhs.double_beta_v1_layers)?;
        }
        #[cfg(feature = "key-norm-gate-v1")]
        {
            self.key_norm_gate_v1_layers =
                add_count(self.key_norm_gate_v1_layers, rhs.key_norm_gate_v1_layers)?;
        }
        self.experimental_paper_ratio_layers = add_count(
            self.experimental_paper_ratio_layers,
            rhs.experimental_paper_ratio_layers,
        )?;
        self.tiled_exact_layers = add_count(self.tiled_exact_layers, rhs.tiled_exact_layers)?;
        self.supplied_native_paper_ratio_layers = add_count(
            self.supplied_native_paper_ratio_layers,
            rhs.supplied_native_paper_ratio_layers,
        )?;
        self.chunked_vocab_updates =
            add_count(self.chunked_vocab_updates, rhs.chunked_vocab_updates)?;
        self.dense_vocab_small_updates = add_count(
            self.dense_vocab_small_updates,
            rhs.dense_vocab_small_updates,
        )?;
        Ok(())
    }
}

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
struct TraceStep {
    step: usize,
    epoch: usize,
    epoch_completed: bool,
    selected_windows: Vec<SelectedWindow>,
    input_count: usize,
    scheduled_positions: usize,
    padded_positions: usize,
    applied_learning_rate: f64,
    batch_receive_wait_ns: u64,
    elapsed_ns: u64,
    #[serde(flatten)]
    metrics: StepMetrics,
    admissions: Admissions,
}

struct TraceFile {
    file: File,
    digest: Sha256,
    bytes: u64,
    initial_step: usize,
}

impl TraceFile {
    fn append(&mut self, row: &TraceStep) -> Result<(), Box<dyn Error>> {
        let mut bytes = serde_json::to_vec(row)?;
        bytes.push(b'\n');
        let total = self
            .bytes
            .checked_add(bytes.len() as u64)
            .ok_or("step trace length overflow")?;
        self.file.write_all(&bytes)?;
        self.digest.update(&bytes);
        self.bytes = total;
        Ok(())
    }
}

#[derive(Deserialize, Serialize)]
#[serde(crate = "burn::serde", deny_unknown_fields)]
struct Boundary {
    schema_version: u32,
    route: TrialRoute,
    initial_step: usize,
    step: usize,
    epoch: usize,
    epoch_completed: bool,
    trace_bytes: u64,
    trace_sha256: String,
    model_manifest_sha256: String,
    #[serde(default, skip_serializing_if = "TrialOptimizer::is_adamw")]
    optimizer: TrialOptimizer,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    optimizer_config: Option<serde_json::Value>,
    restart_manifest_sha256: Option<String>,
    #[cfg(feature = "key-norm-gate-v1")]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    key_norm_gate: Option<GateIdentity>,
    #[cfg(feature = "double-beta-v1")]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    double_beta: Option<DoubleBetaIdentity>,
}

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
struct SnapshotRef {
    step: usize,
    directory: String,
    model_directory: String,
    restart_directory: Option<String>,
    boundary_sha256: String,
}

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
struct InitialExport {
    step: usize,
    model_directory: &'static str,
    model_manifest_sha256: String,
}

fn nanos(elapsed: Duration) -> Result<u64, &'static str> {
    elapsed
        .as_nanos()
        .try_into()
        .map_err(|_| "trial duration exceeds nanosecond report range")
}

fn add_nanos(total: &mut u64, elapsed: u64) -> Result<(), &'static str> {
    *total = total
        .checked_add(elapsed)
        .ok_or("trial cumulative duration overflow")?;
    Ok(())
}

/// Run one strict training route. `started` should precede config loading and CLI setup.
/// A deadline stops new updates and never interrupts an in-flight optimizer update.
/// Final filesystem operations are cooperative; use a process supervisor for a hard bound.
pub fn run_tinystories_trial(
    config: &RunConfig,
    data: &Path,
    output: &Path,
    options: TrialOptions<'_>,
    started: Instant,
) -> Result<TrialReport, Box<dyn Error>> {
    options.route.check_config(config)?;
    config.validate()?;
    let epoch_options = options.epoch_options()?;
    #[cfg(feature = "double-beta-v1")]
    if options.route == TrialRoute::ExperimentalDoubleBetaV1 {
        if options.resume_snapshot.is_some() {
            return Err("double-beta trial snapshots are model-only and cannot be resumed".into());
        }
        if !options.optimizer.is_adamw() {
            return Err("double-beta trial requires AdamW".into());
        }
    }
    #[cfg(feature = "key-norm-gate-v1")]
    let calibration = match (options.route, options.key_norm_calibration) {
        (TrialRoute::ExperimentalKeyNormGateV1, Some(path)) => {
            if options.resume_snapshot.is_some() {
                return Err("key-norm trial snapshots are model-only and cannot be resumed".into());
            }
            let calibration = Calibration::read(path)?;
            calibration.check_trial(config, epoch_options.step.into())?;
            Some(calibration)
        }
        (TrialRoute::ExperimentalKeyNormGateV1, None) => {
            return Err("key-norm trial requires --key-norm-calibration".into());
        }
        (_, Some(_)) => {
            return Err(
                "--key-norm-calibration requires the experimental-key-norm-gate-v1 route".into(),
            );
        }
        (_, None) => None,
    };
    if options.export_initial && options.resume_snapshot.is_some() {
        return Err("an initial export requires a fresh trial".into());
    }
    if options.optimizer == TrialOptimizer::Muon {
        if options.route != TrialRoute::ExperimentalPaperRatio {
            return Err("Muon is available only on the experimental PaperRatio trial route".into());
        }
        if options.resume_snapshot.is_some() {
            return Err("Muon trial snapshots are model-only and cannot be resumed".into());
        }
    }
    let duration = Duration::from_secs(options.seconds.get());
    let final_allowance = Duration::from_secs(options.final_save_seconds.get());
    let requested_ns = nanos(duration)?;
    let final_save_allowance_ns = nanos(final_allowance)?;
    let deadline = started
        .checked_add(duration)
        .ok_or("trial deadline overflow")?;
    let hard_bound = deadline
        .checked_add(final_allowance)
        .ok_or("trial final allowance overflow")?;
    let max_updates = options
        .max_updates
        .map_or(i32::MAX as usize, NonZeroUsize::get);
    if max_updates > i32::MAX as usize {
        return Err("trial exceeds the AdamW update range".into());
    }
    if options
        .snapshot_at
        .iter()
        .any(|step| step.get() > max_updates)
    {
        return Err("an explicit snapshot step exceeds the trial update limit".into());
    }
    fs::create_dir(output)?;
    let result = worker_wait::on_pool(|| {
        sync_directory(output.parent().unwrap_or_else(|| Path::new(".")))
            .map_err(|error| format!("cannot sync trial output parent: {error}"))?;
        run_trial(
            config,
            data,
            output,
            options,
            epoch_options,
            Limits {
                started,
                deadline,
                hard_bound,
                requested_ns,
                final_allowance,
                final_save_allowance_ns,
                max_updates,
            },
            #[cfg(feature = "key-norm-gate-v1")]
            calibration.as_ref(),
        )
        .map_err(|error| error.to_string())
    });
    let result = result
        .map_err(|error| error.to_string())
        .and_then(|result| result);
    match result {
        Ok(report) => {
            write_json_new(&output.join("result.json"), &report)?;
            Ok(report)
        }
        Err(error) => {
            let _ = write_json_new(
                &output.join("failure.json"),
                &serde_json::json!({
                    "schema_version": SCHEMA, "elapsed_ns": nanos(started.elapsed()).ok(), "error": error.to_string(),
                }),
            );
            Err(error.into())
        }
    }
}

struct Limits {
    started: Instant,
    deadline: Instant,
    hard_bound: Instant,
    requested_ns: u64,
    final_allowance: Duration,
    final_save_allowance_ns: u64,
    max_updates: usize,
}

fn run_trial(
    config: &RunConfig,
    data: &Path,
    output: &Path,
    options: TrialOptions<'_>,
    epoch_options: EpochOptions,
    limits: Limits,
    #[cfg(feature = "key-norm-gate-v1")] calibration: Option<&Calibration>,
) -> Result<TrialReport, Box<dyn Error>> {
    let (train, batcher, tokenizer) = load_training(config, data)?;
    #[cfg(feature = "key-norm-gate-v1")]
    if let Some(calibration) = calibration {
        calibration.check_training_data(&train.manifest_sha256, &train.tokenizer_sha256)?;
    }
    let initial_model = init_decoder(config, epoch_options.step)?;
    let initial_parameters = initial_parameters(&initial_model)?;
    let optimizer::Configured {
        instance,
        counts,
        config: muon_policy,
    } = optimizer::configure(options.optimizer, &initial_model)?;
    let execution = EpochExecutionOptions {
        length_aware: true,
        length_bucket_size: Some(BUCKET),
        prefetch_batches: PREFETCH,
        ..EpochExecutionOptions::default()
    };
    let (model, optimizer, mut progress, cursor) = if let Some(snapshot) = options.resume_snapshot {
        let (restored, cursor) = load_snapshot(
            snapshot,
            config,
            &train,
            &tokenizer,
            options.route,
            epoch_options,
        )?;
        (
            restored.model,
            restored.optimizer,
            restored.progress,
            Some(cursor),
        )
    } else {
        (
            initial_model,
            instance,
            expected_progress(&train, epoch_options, 0)?,
            None,
        )
    };
    let order = verify_resume_order(&train, &progress, cursor, execution)?;
    if let Some(policy) = muon_policy {
        progress.optimizer_config = policy;
    }
    let initial_step = progress.optimizer_steps;
    let updates = limits
        .max_updates
        .checked_sub(initial_step)
        .filter(|&n| n > 0)
        .ok_or("trial update limit must exceed the restored step")?;
    let mut snapshot_at = options.snapshot_at.to_vec();
    snapshot_at.sort_unstable();
    snapshot_at.dedup();
    if snapshot_at
        .first()
        .is_some_and(|step| step.get() <= initial_step)
    {
        return Err("explicit snapshot steps must exceed the restored step".into());
    }
    let initial_export = if options.export_initial {
        if Instant::now() >= limits.deadline {
            return Err("trial reached its deadline during setup before any update".into());
        }
        let manifest = publish_model(
            &output.join(INITIAL_MODEL),
            &model,
            &tokenizer,
            #[cfg(feature = "double-beta-v1")]
            options.route,
            #[cfg(feature = "key-norm-gate-v1")]
            calibration,
        )?;
        sync_directory(output)?;
        Some(InitialExport {
            step: 0,
            model_directory: INITIAL_MODEL,
            model_manifest_sha256: sha256(&fs::read(manifest)?),
        })
    } else {
        None
    };
    let batches = OrderedBatches {
        order,
        train: &train,
        batcher: &batcher,
        device: model.device(),
        accumulation_steps: 1,
        updates_remaining: updates,
        batches_in_update: 0,
        length_aware: true,
        fingerprint_order: true,
        order_fingerprint: None,
    };
    prepare_restart_directory(&output.join(SNAPSHOTS))?;
    let trace = TraceFile {
        file: File::create_new(output.join(TRACE))?,
        digest: Sha256::new(),
        bytes: 0,
        initial_step,
    };
    let mut runner = TrialRunner {
        model,
        optimizer,
        progress,
        cursor,
        trace,
        output,
        tokenizer: &tokenizer,
        route: options.route,
        #[cfg(feature = "key-norm-gate-v1")]
        calibration,
        #[cfg(feature = "key-norm-gate-v1")]
        key_norm_gate: calibration.map(Calibration::identity).transpose()?,
        optimizer_kind: options.optimizer,
        snapshot_every: options.snapshot_every,
        snapshot_at: &snapshot_at,
        admissions: Admissions::default(),
        timings: TrainingTimings::default(),
        last_snapshot: None,
        epoch: 0,
    };
    let training_start = Instant::now();
    let setup_ns = nanos(training_start.duration_since(limits.started))?;
    if training_start >= limits.deadline {
        return Err("trial reached its deadline during setup before any update".into());
    }
    let (outcome, polling_workers) = worker_wait::during_training(options.worker_wait, || {
        thread::scope(|scope| {
            let (sender, receiver) = mpsc::sync_channel(PREFETCH);
            let prefetch = thread::Builder::new()
                .name("trial-prefetch".into())
                .spawn_scoped(scope, move || prefetch_batches(batches, sender))?;
            let result = runner.train(&receiver, limits.deadline, limits.max_updates);
            drop(receiver);
            let timings = prefetch
                .join()
                .map_err(|_| "trial prefetch worker panicked")??;
            Ok::<_, Box<dyn Error>>((result?, timings))
        })
    });
    let (stop_reason, prefetch) = outcome?;
    let stopped = Instant::now();
    let deadline_elapsed_ns = nanos(stopped.duration_since(limits.started))?;
    let training_ns = nanos(stopped.duration_since(training_start))?;
    if runner.progress.optimizer_steps == initial_step {
        return Err("trial reached its stopping boundary before committing any update".into());
    }
    let save_deadline = stopped
        .checked_add(limits.final_allowance)
        .ok_or("trial final deadline overflow")?
        .min(limits.hard_bound);
    if Instant::now() >= save_deadline {
        return Err("trial exhausted its wall and final-save allowance".into());
    }
    let final_snapshot = match runner.last_snapshot.take() {
        Some(snapshot) if snapshot.step == runner.progress.optimizer_steps => snapshot,
        _ => runner.publish()?,
    };
    let finished = Instant::now();
    if finished > save_deadline {
        return Err(
            "final snapshot exceeded the trial allowance; durable snapshots were retained".into(),
        );
    }
    Ok(TrialReport {
        schema_version: SCHEMA,
        route: options.route,
        config: config.clone(),
        options: epoch_options,
        length_aware: true,
        length_bucket_size: BUCKET.get(),
        prefetch_batches: PREFETCH,
        optimizer: options.optimizer,
        optimizer_parameter_counts: counts,
        worker_wait: options.worker_wait,
        rayon_workers: worker_wait::WORKERS,
        polling_workers,
        worker_wait_scope: "training_prefetch_and_periodic_snapshots",
        shared_kernel_features: [
            "simd",
            "direct-rope",
            "native-rmsnorm",
            "chunked-vocab-loss",
        ],
        initial_step,
        initial_parameters,
        manifest_sha256: train.manifest_sha256,
        tokenizer_sha256: train.tokenizer_sha256,
        progress: runner.progress,
        stop_reason,
        requested_ns: limits.requested_ns,
        final_save_allowance_ns: limits.final_save_allowance_ns,
        setup_ns,
        training_ns,
        deadline_elapsed_ns,
        deadline_overshoot_ns: deadline_elapsed_ns.saturating_sub(limits.requested_ns),
        final_save_ns: nanos(finished.duration_since(stopped))?,
        wall_ns: nanos(finished.duration_since(limits.started))?,
        training_timings: runner.timings,
        prefetch,
        admissions: runner.admissions,
        #[cfg(feature = "key-norm-gate-v1")]
        key_norm_gate: runner.key_norm_gate,
        #[cfg(feature = "double-beta-v1")]
        double_beta: double_beta_identity(runner.route),
        snapshot_at,
        initial_export,
        final_snapshot,
    })
}

fn prefetch_batches<'a>(
    mut batches: impl Iterator<Item = Result<OrderedBatch<'a>, BatchError>>,
    sender: mpsc::SyncSender<Result<OrderedBatch<'a>, BatchError>>,
) -> Result<PrefetchTimings, &'static str> {
    let mut timings = PrefetchTimings::default();
    loop {
        let started = Instant::now();
        let Some(batch) = batches.next() else { break };
        add_nanos(
            &mut timings.selection_collation_ns,
            nanos(started.elapsed())?,
        )?;
        timings.batches_collated = add_count(timings.batches_collated, 1)?;
        let failed = batch.is_err();
        let started = Instant::now();
        let sent = sender.send(batch).is_ok();
        add_nanos(&mut timings.send_wait_ns, nanos(started.elapsed())?)?;
        if !sent {
            break;
        }
        timings.batches_sent = add_count(timings.batches_sent, 1)?;
        if failed {
            break;
        }
    }
    Ok(timings)
}

struct TrialRunner<'a> {
    model: Decoder,
    optimizer: ModuleOptimizer,
    progress: EpochProgress,
    cursor: Option<RestartCursor>,
    trace: TraceFile,
    output: &'a Path,
    tokenizer: &'a [u8],
    route: TrialRoute,
    #[cfg(feature = "key-norm-gate-v1")]
    calibration: Option<&'a Calibration>,
    #[cfg(feature = "key-norm-gate-v1")]
    key_norm_gate: Option<GateIdentity>,
    optimizer_kind: TrialOptimizer,
    snapshot_every: NonZeroUsize,
    snapshot_at: &'a [NonZeroUsize],
    admissions: Admissions,
    timings: TrainingTimings,
    last_snapshot: Option<SnapshotRef>,
    epoch: usize,
}

impl TrialRunner<'_> {
    fn vocabulary(&self, tokens: &TokenBatch) -> Result<(Tensor<3>, Tensor<2>, usize), ModelError> {
        #[cfg(feature = "key-norm-gate-v1")]
        if let Some(calibration) = self.calibration {
            return self.model.key_norm_vocabulary(
                tokens.inputs.clone(),
                &tokens.input_validity,
                &calibration.layer_scales,
            );
        }
        self.model
            .trial_vocabulary(self.route, tokens.inputs.clone(), &tokens.input_validity)
    }

    fn train(
        &mut self,
        receiver: &mpsc::Receiver<Result<OrderedBatch<'_>, BatchError>>,
        deadline: Instant,
        max_updates: usize,
    ) -> Result<StopReason, Box<dyn Error>> {
        loop {
            let now = Instant::now();
            if self.progress.optimizer_steps == max_updates {
                return Ok(StopReason::MaxUpdates);
            }
            let Some(remaining) = deadline.checked_duration_since(now) else {
                return Ok(StopReason::Deadline);
            };
            let waiting = Instant::now();
            let next = receiver.recv_timeout(remaining);
            let wait_ns = nanos(waiting.elapsed())?;
            add_nanos(&mut self.timings.batch_receive_wait_ns, wait_ns)?;
            let batch = match next {
                Ok(batch) => batch?,
                Err(mpsc::RecvTimeoutError::Timeout) => return Ok(StopReason::Deadline),
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err("trial prefetch ended before the expected update".into());
                }
            };
            if Instant::now() >= deadline {
                return Ok(StopReason::Deadline);
            }
            self.update(batch, wait_ns)?;
            let step = self.progress.optimizer_steps;
            if step == 1
                || step.is_multiple_of(self.snapshot_every.get())
                || self
                    .snapshot_at
                    .iter()
                    .any(|snapshot| snapshot.get() == step)
            {
                let started = Instant::now();
                if started < deadline && step < max_updates {
                    self.last_snapshot = Some(self.publish()?);
                    add_nanos(
                        &mut self.timings.periodic_snapshot_ns,
                        nanos(started.elapsed())?,
                    )?;
                }
            }
        }
    }

    fn update(
        &mut self,
        batch: OrderedBatch<'_>,
        batch_receive_wait_ns: u64,
    ) -> Result<(), Box<dyn Error>> {
        let started = Instant::now();
        let cursor = batch
            .cursor
            .ok_or("trial update has no verified order cursor")?;
        let step = add_count(self.progress.optimizer_steps, 1)?;
        let options = self.progress.options;
        let learning_rate = warmup_lr(options.step.learning_rate, step, options.warmup_updates);
        let tokens = batch.tokens;
        let [rows, time] = tokens.inputs.dims();
        let scheduled_positions = rows
            .checked_mul(time)
            .ok_or("trial position count overflow")?;
        let padded_positions = scheduled_positions
            .checked_sub(tokens.input_count)
            .ok_or("invalid trial input count")?;
        let (hidden, weight, layers) = self.vocabulary(&tokens)?;
        if layers != self.model.run_config().model.layers {
            return Err("trial did not execute the selected attention in every layer".into());
        }
        let chunked = scheduled_positions > chunked_vocab_loss::TILE_ROWS;
        let nll = if chunked {
            chunked_vocab_loss::try_nll(&hidden, &weight, &tokens)?
                .ok_or("required chunked vocabulary loss did not admit trial data")?
        } else {
            let invalid = tokens
                .input_validity
                .clone()
                .bool_not()
                .unsqueeze_dim::<3>(2);
            let logits = burn::tensor::module::linear(hidden, weight, None).mask_fill(invalid, 0.0);
            next_token_nll(logits, &tokens)?
        };
        let (gradients, metrics) =
            gradients_from_nll(&self.model, &tokens, tokens.supervised_count, nll)?;
        let mut progress = self.progress.clone();
        progress.optimizer_steps = step;
        progress.schedule_step = step;
        progress.trained_microbatches = add_count(progress.trained_microbatches, 1)?;
        progress.trained_windows = add_count(progress.trained_windows, batch.windows.len())?;
        progress.trained_input_count = add_count(progress.trained_input_count, tokens.input_count)?;
        progress.trained_supervised_count =
            add_count(progress.trained_supervised_count, metrics.supervised_count)?;
        if batch.completes_epoch {
            progress.completed_epochs = batch.epoch;
        }
        let admissions = Admissions::accepted(self.route, layers, chunked);
        self.admissions.add(admissions)?;
        self.model = self
            .optimizer
            .step(learning_rate, self.model.clone(), gradients);
        self.progress = progress;
        self.cursor = Some(cursor);
        self.epoch = batch.epoch;
        let row = TraceStep {
            step,
            epoch: batch.epoch,
            epoch_completed: batch.completes_epoch,
            selected_windows: batch.windows.into_iter().map(window_identity).collect(),
            input_count: tokens.input_count,
            scheduled_positions,
            padded_positions,
            applied_learning_rate: learning_rate,
            batch_receive_wait_ns,
            elapsed_ns: nanos(started.elapsed())?,
            metrics,
            admissions,
        };
        self.trace.append(&row)?;
        add_nanos(
            &mut self.timings.committed_batch_receive_wait_ns,
            row.batch_receive_wait_ns,
        )?;
        add_nanos(&mut self.timings.update_ns, row.elapsed_ns)?;
        Ok(())
    }

    fn publish(&self) -> Result<SnapshotRef, Box<dyn Error>> {
        self.trace.file.sync_data()?;
        sync_directory(self.output)?;
        let step = self.progress.optimizer_steps;
        let directory = format!("{SNAPSHOTS}/step-{step:010}");
        let parent = self.output.join(&directory);
        fs::create_dir(&parent)?;
        sync_directory(&self.output.join(SNAPSHOTS))?;
        let restartable = self.optimizer_kind.is_adamw();
        #[cfg(feature = "key-norm-gate-v1")]
        let restartable = restartable && self.calibration.is_none();
        #[cfg(feature = "double-beta-v1")]
        let restartable = restartable && self.route != TrialRoute::ExperimentalDoubleBetaV1;
        let restart_manifest_sha256 = if restartable {
            let restart = save_restart(
                &parent.join(RESTART),
                &self.model,
                &self.optimizer,
                self.tokenizer,
                &self.progress,
                self.cursor
                    .ok_or("cannot publish a trial without its committed cursor")?,
            )?;
            Some(sha256(&fs::read(restart)?))
        } else {
            None
        };
        let model = publish_model(
            &parent.join(MODEL),
            &self.model,
            self.tokenizer,
            #[cfg(feature = "double-beta-v1")]
            self.route,
            #[cfg(feature = "key-norm-gate-v1")]
            self.calibration,
        )?;
        let boundary = Boundary {
            schema_version: SCHEMA,
            route: self.route,
            initial_step: self.trace.initial_step,
            step,
            epoch: self.epoch,
            epoch_completed: self.progress.completed_epochs == self.epoch,
            trace_bytes: self.trace.bytes,
            trace_sha256: format!("{:x}", self.trace.digest.clone().finalize()),
            model_manifest_sha256: sha256(&fs::read(model)?),
            optimizer: self.optimizer_kind,
            optimizer_config: (!self.optimizer_kind.is_adamw())
                .then(|| self.progress.optimizer_config.clone()),
            restart_manifest_sha256,
            #[cfg(feature = "key-norm-gate-v1")]
            key_norm_gate: self.key_norm_gate.clone(),
            #[cfg(feature = "double-beta-v1")]
            double_beta: double_beta_identity(self.route),
        };
        let path = parent.join(BOUNDARY);
        write_json_new(&path, &boundary)?;
        Ok(SnapshotRef {
            step,
            model_directory: format!("{directory}/{MODEL}"),
            restart_directory: restartable.then(|| format!("{directory}/{RESTART}")),
            directory,
            boundary_sha256: sha256(&fs::read(path)?),
        })
    }
}

fn publish_model(
    directory: &Path,
    model: &Decoder,
    tokenizer: &[u8],
    #[cfg(feature = "double-beta-v1")] route: TrialRoute,
    #[cfg(feature = "key-norm-gate-v1")] calibration: Option<&Calibration>,
) -> Result<PathBuf, Box<dyn Error>> {
    #[cfg(feature = "double-beta-v1")]
    if route == TrialRoute::ExperimentalDoubleBetaV1 {
        return double_beta::save_candidate_model(directory, model, tokenizer);
    }
    #[cfg(feature = "key-norm-gate-v1")]
    if let Some(calibration) = calibration {
        return save_candidate_model(directory, model, tokenizer, calibration);
    }
    save_model_bundle(directory, model, tokenizer)
}

#[cfg(feature = "double-beta-v1")]
fn double_beta_identity(route: TrialRoute) -> Option<DoubleBetaIdentity> {
    (route == TrialRoute::ExperimentalDoubleBetaV1).then_some(double_beta::IDENTITY)
}

fn load_snapshot(
    snapshot: &Path,
    config: &RunConfig,
    train: &PreparedSplit,
    tokenizer: &[u8],
    route: TrialRoute,
    options: EpochOptions,
) -> Result<(RestoredCheckpoint, RestartCursor), Box<dyn Error>> {
    let boundary: Boundary = serde_json::from_slice(&fs::read(snapshot.join(BOUNDARY))?)?;
    #[cfg(feature = "double-beta-v1")]
    if boundary.double_beta.is_some() || boundary.route == TrialRoute::ExperimentalDoubleBetaV1 {
        return Err("double-beta trial snapshots are model-only and cannot be resumed".into());
    }
    #[cfg(feature = "key-norm-gate-v1")]
    if boundary.key_norm_gate.is_some() || boundary.route == TrialRoute::ExperimentalKeyNormGateV1 {
        return Err("key-norm trial snapshots are model-only and cannot be resumed".into());
    }
    if !boundary.optimizer.is_adamw() {
        return Err("Muon trial snapshots are model-only and cannot be resumed".into());
    }
    let restart_manifest_sha256 = boundary
        .restart_manifest_sha256
        .as_deref()
        .ok_or("trial snapshot has no restart manifest identity")?;
    if boundary.schema_version != SCHEMA
        || boundary.route != route
        || boundary.initial_step >= boundary.step
    {
        return Err("snapshot schema, route, or initial step does not match the trial".into());
    }
    let named = format!("step-{:010}", boundary.step);
    if snapshot.file_name().and_then(|name| name.to_str()) != Some(named.as_str()) {
        return Err("snapshot directory does not match the committed step".into());
    }
    let trace = snapshot
        .parent()
        .and_then(Path::parent)
        .ok_or("snapshot is missing its trace root")?
        .join(TRACE);
    verify_trace_prefix(&trace, &boundary)?;
    let restart = snapshot.join(RESTART);
    let restart_manifest = fs::read(restart.join(MANIFEST_FILE))?;
    if sha256(&restart_manifest) != restart_manifest_sha256 {
        return Err("snapshot restart manifest checksum differs from its boundary".into());
    }
    let model = load_model_bundle(&snapshot.join(MODEL))?;
    #[derive(Deserialize)]
    #[serde(crate = "burn::serde")]
    struct RestartModel {
        model: ModelManifest,
    }
    let restart_model: RestartModel = serde_json::from_slice(&restart_manifest)?;
    if model.manifest_sha256 != boundary.model_manifest_sha256
        || model.decoder.run_config() != config
        || model.tokenizer_bytes != tokenizer
        || model.manifest.model_record != restart_model.model.model_record
    {
        return Err(
            "snapshot model record, config, or tokenizer differs from the trial restart".into(),
        );
    }
    let (restored, cursor) = load_training_checkpoint(&restart, true)?;
    if restored.progress.options != options {
        return Err("snapshot training options or seeds differ from the requested trial".into());
    }
    if restored.model.run_config() != config
        || restored.tokenizer_bytes != tokenizer
        || restored.progress.manifest_sha256 != train.manifest_sha256
        || restored.progress.tokenizer_sha256 != train.tokenizer_sha256
        || restored.progress.optimizer_steps != boundary.step
    {
        return Err("snapshot does not match config, data, settings and committed update".into());
    }
    let cursor = cursor.ok_or("trial snapshot requires an update restart cursor")?;
    let epoch = if boundary.epoch_completed {
        restored.progress.completed_epochs
    } else {
        add_count(restored.progress.completed_epochs, 1)?
    };
    if epoch != boundary.epoch || (cursor.windows_in_epoch == 0) != boundary.epoch_completed {
        return Err("snapshot epoch metadata differs from its committed cursor".into());
    }
    Ok((restored, cursor))
}

fn sync_directory(directory: &Path) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        let directory = if directory.as_os_str().is_empty() {
            Path::new(".")
        } else {
            directory
        };
        File::open(directory)?.sync_all()
    }
    #[cfg(not(unix))]
    {
        let _ = directory;
        Ok(())
    }
}

fn verify_trace_prefix(path: &Path, boundary: &Boundary) -> Result<(), Box<dyn Error>> {
    let mut reader = BufReader::new(File::open(path)?.take(boundary.trace_bytes));
    let mut digest = Sha256::new();
    let mut line = Vec::new();
    let mut count = boundary.initial_step;
    let mut bytes = 0u64;
    loop {
        line.clear();
        let read = reader.read_until(b'\n', &mut line)?;
        if read == 0 {
            break;
        }
        count = add_count(count, 1)?;
        bytes = bytes
            .checked_add(read as u64)
            .ok_or("trace prefix overflow")?;
        if line.last() != Some(&b'\n') {
            return Err("snapshot trace prefix contains a partial record".into());
        }
        let row: serde_json::Value = serde_json::from_slice(&line)?;
        if row["step"].as_u64() != Some(count as u64)
            || (count == boundary.step
                && (row["epoch"].as_u64() != Some(boundary.epoch as u64)
                    || row["epoch_completed"].as_bool() != Some(boundary.epoch_completed)))
        {
            return Err("snapshot trace records do not match its committed boundary".into());
        }
        digest.update(&line);
    }
    if bytes != boundary.trace_bytes
        || count != boundary.step
        || format!("{:x}", digest.finalize()) != boundary.trace_sha256
    {
        return Err("snapshot trace prefix length, step count or checksum mismatch".into());
    }
    Ok(())
}

#[cfg(test)]
mod prefetch_tests {
    use super::*;

    #[test]
    fn producer_distinguishes_queued_and_abandoned_batches() {
        let (sender, receiver) = mpsc::sync_channel(1);
        let timings =
            prefetch_batches(std::iter::once(Err(BatchError::InvalidShape)), sender).unwrap();
        assert_eq!((timings.batches_collated, timings.batches_sent), (1, 1));
        assert!(matches!(
            receiver.recv().unwrap(),
            Err(BatchError::InvalidShape)
        ));

        let (sender, receiver) = mpsc::sync_channel(1);
        drop(receiver);
        let timings = prefetch_batches(
            std::iter::repeat_with(|| Err(BatchError::InvalidShape)),
            sender,
        )
        .unwrap();
        assert_eq!((timings.batches_collated, timings.batches_sent), (1, 0));
    }
}
