//! Monotonic accounting for successful prepared-data optimizer groups.

use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    time::{Duration, Instant},
};

use burn_pack::{AtomicFile, Reader};
use sha2::{Digest, Sha256};

use super::*;
use crate::{artifact::save_model_bundle, data::sha256};

const SCHEMA_VERSION: u32 = 1;
const CUTOFF_MODEL: &str = "cutoff-model";
const EQUAL_WORK_CHECKPOINT: &str = "equal-work-checkpoint";

/// Boundaries and update policy for one measured training process.
pub struct PreparedMeasurementOptions {
    /// AdamW, data order, batch, accumulation and learning-rate schedule settings.
    pub epoch: EpochOptions,
    /// Minimum elapsed seconds over committed measured groups.
    pub measure_seconds: f64,
    /// Committed groups excluded from the measurement and retained in the model.
    pub measurement_warmup_groups: usize,
    /// Predeclared completed epoch at which to save the equal-work checkpoint.
    pub equal_work_epoch: usize,
}

/// Summary of a completed measured training run and its evaluation artifacts.
#[derive(Serialize)]
#[serde(crate = "burn::serde")]
pub struct PreparedMeasurementReport {
    schema_version: u32,
    config: RunConfig,
    options: EpochOptions,
    manifest_sha256: String,
    tokenizer_sha256: String,
    window_width: usize,
    #[serde(flatten)]
    initial_parameters: InitialParameters,
    requested_ns: u64,
    measurement_warmup_groups: usize,
    equal_work_epoch: usize,
    prior_measured_ns: u64,
    cutoff_measured_ns: u64,
    overshoot_ns: u64,
    cutoff_step: usize,
    cutoff_epoch: usize,
    equal_work_progress: EpochProgress,
    final_progress: EpochProgress,
    #[serde(flatten)]
    totals: PhaseTotals,
    timing_ns: RunTimings,
    rss_bytes: RssReadings,
    artifacts: RunArtifacts,
}

#[derive(Clone, Copy, Serialize)]
#[serde(crate = "burn::serde", rename_all = "snake_case")]
enum Phase {
    Warmup,
    Measured,
    Continuation,
}

#[derive(Default, Serialize)]
#[serde(crate = "burn::serde")]
struct PhaseTotals {
    warmup: GroupTotals,
    measured: GroupTotals,
    continuation: GroupTotals,
}

impl PhaseTotals {
    fn record(&mut self, row: &GroupTrace) -> Result<(), &'static str> {
        let totals = match row.phase {
            Phase::Warmup => &mut self.warmup,
            Phase::Measured => &mut self.measured,
            Phase::Continuation => &mut self.continuation,
        };
        totals.record(row)
    }
}

#[derive(Default, Serialize)]
#[serde(crate = "burn::serde")]
struct GroupTotals {
    groups: usize,
    windows: usize,
    input_count: usize,
    supervised_count: usize,
    scheduled_positions: usize,
    padded_positions: usize,
    microbatch_count: usize,
    elapsed_ns: u64,
}

impl GroupTotals {
    fn record(&mut self, row: &GroupTrace) -> Result<(), &'static str> {
        self.groups = add_count(self.groups, 1)?;
        self.windows = add_count(self.windows, row.selected_windows.len())?;
        self.input_count = add_count(self.input_count, row.input_count)?;
        self.supervised_count = add_count(self.supervised_count, row.supervised_count)?;
        self.scheduled_positions = add_count(self.scheduled_positions, row.scheduled_positions)?;
        self.padded_positions = add_count(self.padded_positions, row.padded_positions)?;
        self.microbatch_count = add_count(self.microbatch_count, row.microbatch_count)?;
        self.elapsed_ns = add_time(self.elapsed_ns, row.elapsed_ns)?;
        Ok(())
    }

    fn verify(&self, progress: &EpochProgress) -> Result<(), &'static str> {
        if self.groups != progress.optimizer_steps
            || self.windows != progress.trained_windows
            || self.input_count != progress.trained_input_count
            || self.supervised_count != progress.trained_supervised_count
            || self.microbatch_count != progress.trained_microbatches
        {
            return Err("measured training counters differ from the verified completed epoch");
        }
        Ok(())
    }
}

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
struct GroupTrace {
    step: usize,
    epoch: usize,
    epoch_completed: bool,
    phase: Phase,
    elapsed_ns: u64,
    timings_ns: GroupTimings,
    selected_windows: Vec<SelectedWindow>,
    input_count: usize,
    supervised_count: usize,
    scheduled_positions: usize,
    padded_positions: usize,
    microbatch_count: usize,
    nll_sum: f32,
    applied_learning_rate: f64,
    gradient_tensors: usize,
}

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
struct GroupTimings {
    selection_collation: u64,
    gradients: u64,
    optimizer: u64,
}

#[derive(Default, Serialize)]
#[serde(crate = "burn::serde")]
struct RunTimings {
    setup: u64,
    trace_io: u64,
    artifact_io: u64,
    wall: u64,
}

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
struct RssReadings {
    startup: Option<u64>,
    after_warmup: Option<u64>,
    cutoff: Option<u64>,
    #[serde(rename = "final")]
    final_reading: Option<u64>,
}

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
struct RunArtifacts {
    cutoff_model: ArtifactIdentity,
    equal_work_checkpoint: ArtifactIdentity,
}

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
struct ArtifactIdentity {
    directory: &'static str,
    manifest_sha256: String,
}

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
pub(super) struct InitialParameters {
    initial_shared_weights_sha256: String,
    initial_shared_tensor_count: usize,
    initial_shared_parameter_count: usize,
    initial_route_trainable_parameter_count: usize,
    initial_route_frozen_parameter_count: usize,
}

struct Cutoff {
    step: usize,
    epoch: usize,
    prior_measured_ns: u64,
    artifact: ArtifactIdentity,
}

/// Measure committed AdamW groups using the ordinary prepared-data Flex CPU trainer.
///
/// Successful warm-up groups advance model, optimizer, and data order. The first complete
/// measured group at or beyond the duration publishes the model-only cutoff. The common
/// completed-epoch checkpoint uses the existing resumable format. The run ends at the first
/// completed epoch where both artifacts exist. Per-group traces and artifact writes are
/// outside the measured clock, which uses eager CPU execution through the committed update and
/// release of its collated tensors. The final timed phase covers AdamW and this immediate cleanup.
pub fn train_prepared_measured(
    config: &RunConfig,
    data: &Path,
    output: &Path,
    options: PreparedMeasurementOptions,
) -> Result<PreparedMeasurementReport, Box<dyn Error>> {
    let run_start = Instant::now();
    let startup_rss = peak_rss_bytes();
    let requested_ns = requested_duration_ns(options.measure_seconds)?;
    if options.equal_work_epoch == 0 || options.measurement_warmup_groups >= i32::MAX as usize {
        return Err("measured training requires a positive equal-work epoch and a representable warm-up count".into());
    }
    let (train, batcher, tokenizer) = load_training(config, data)?;
    let equal_work = expected_progress(&train, options.epoch, options.equal_work_epoch)?;
    let mut model = init_decoder(config, options.epoch.step)?;
    let initial_parameters = initial_parameters(&model)?;
    let mut optimizer = AdamWConfig::new().init();
    let mut trainer = UpdateLoop {
        model: &mut model,
        optimizer: &mut optimizer,
        train: &train,
        batcher: &batcher,
    };
    let mut order = TrainingOrder::new(
        train.windows.len(),
        options.epoch.step.batch_size,
        options.epoch.step.data_seed,
    );

    fs::create_dir(output)?;
    let mut trace = BufWriter::new(File::create_new(output.join("groups.jsonl"))?);
    let mut timing_ns = RunTimings {
        setup: elapsed_ns(run_start)?,
        ..RunTimings::default()
    };
    let mut totals = PhaseTotals::default();
    let mut committed = GroupTotals::default();
    let mut cutoff = None;
    let mut equal_work_checkpoint = None;
    let mut after_warmup_rss = (options.measurement_warmup_groups == 0)
        .then(peak_rss_bytes)
        .flatten();
    let mut cutoff_rss = None;

    let final_progress = loop {
        let step = add_count(committed.groups, 1)?;
        if step > i32::MAX as usize {
            return Err("measured training exceeds the AdamW update range".into());
        }
        let phase = if step <= options.measurement_warmup_groups {
            Phase::Warmup
        } else if cutoff.is_none() {
            Phase::Measured
        } else {
            Phase::Continuation
        };
        let started = Instant::now();
        let sample = match trainer.measure_group(&mut order, options.epoch, step, phase, started) {
            Ok(sample) => sample,
            Err(error) => {
                let failure = serde_json::json!({
                    "schema_version": SCHEMA_VERSION,
                    "attempted_step": step,
                    "phase": phase,
                    "committed_groups": committed.groups,
                    "elapsed_ns": elapsed_ns(started)?,
                    "error": error.to_string(),
                });
                if let Err(write_error) = write_json_new(&output.join("failure.json"), &failure) {
                    return Err(format!(
                        "{error}; could not publish failed-group trace: {write_error}"
                    )
                    .into());
                }
                return Err(error);
            }
        };

        let prior_measured_ns = totals.measured.elapsed_ns;
        totals.record(&sample)?;
        committed.record(&sample)?;
        let io_start = Instant::now();
        serde_json::to_writer(&mut trace, &sample)?;
        trace.write_all(b"\n")?;
        trace.flush()?;
        timing_ns.trace_io = add_time(timing_ns.trace_io, elapsed_ns(io_start)?)?;

        if step == options.measurement_warmup_groups {
            after_warmup_rss = peak_rss_bytes();
        }
        if cutoff.is_none() && totals.measured.elapsed_ns >= requested_ns {
            cutoff_rss = peak_rss_bytes();
            sync_trace(&mut trace, &mut timing_ns)?;
            let artifact_start = Instant::now();
            let path = save_model_bundle(&output.join(CUTOFF_MODEL), trainer.model, &tokenizer)?;
            let artifact = artifact_identity(CUTOFF_MODEL, &path)?;
            timing_ns.artifact_io = add_time(timing_ns.artifact_io, elapsed_ns(artifact_start)?)?;
            cutoff = Some(Cutoff {
                step,
                epoch: sample.epoch,
                prior_measured_ns,
                artifact,
            });
        }
        if step == equal_work.optimizer_steps {
            if !sample.epoch_completed || sample.epoch != equal_work.completed_epochs {
                return Err("equal-work checkpoint was reached outside its completed epoch".into());
            }
            committed.verify(&equal_work)?;
            sync_trace(&mut trace, &mut timing_ns)?;
            let artifact_start = Instant::now();
            let path = save_checkpoint(
                &output.join(EQUAL_WORK_CHECKPOINT),
                trainer.model,
                trainer.optimizer,
                &tokenizer,
                &equal_work,
            )?;
            equal_work_checkpoint = Some(artifact_identity(EQUAL_WORK_CHECKPOINT, &path)?);
            timing_ns.artifact_io = add_time(timing_ns.artifact_io, elapsed_ns(artifact_start)?)?;
        }
        if sample.epoch_completed && cutoff.is_some() && equal_work_checkpoint.is_some() {
            let progress = expected_progress(&train, options.epoch, sample.epoch)?;
            committed.verify(&progress)?;
            break progress;
        }
    };

    sync_trace(&mut trace, &mut timing_ns)?;
    let cutoff = cutoff.ok_or("measured training finished without a cutoff")?;
    let equal_work_checkpoint = equal_work_checkpoint
        .ok_or("measured training finished without an equal-work checkpoint")?;
    let rss_bytes = RssReadings {
        startup: startup_rss,
        after_warmup: after_warmup_rss,
        cutoff: cutoff_rss,
        final_reading: peak_rss_bytes(),
    };
    timing_ns.wall = elapsed_ns(run_start)?;
    let report = PreparedMeasurementReport {
        schema_version: SCHEMA_VERSION,
        config: config.clone(),
        options: options.epoch,
        manifest_sha256: train.manifest_sha256,
        tokenizer_sha256: train.tokenizer_sha256,
        window_width: train.max_targets,
        initial_parameters,
        requested_ns,
        measurement_warmup_groups: options.measurement_warmup_groups,
        equal_work_epoch: options.equal_work_epoch,
        prior_measured_ns: cutoff.prior_measured_ns,
        cutoff_measured_ns: totals.measured.elapsed_ns,
        overshoot_ns: totals.measured.elapsed_ns - requested_ns,
        cutoff_step: cutoff.step,
        cutoff_epoch: cutoff.epoch,
        equal_work_progress: equal_work,
        final_progress,
        totals,
        timing_ns,
        rss_bytes,
        artifacts: RunArtifacts {
            cutoff_model: cutoff.artifact,
            equal_work_checkpoint,
        },
    };
    write_json_new(&output.join("summary.json"), &report)?;
    Ok(report)
}

impl UpdateLoop<'_> {
    fn measure_group(
        &mut self,
        order: &mut TrainingOrder,
        options: EpochOptions,
        step: usize,
        phase: Phase,
        started: Instant,
    ) -> Result<GroupTrace, Box<dyn Error>> {
        let (epoch, indices) = order.next_group(options.accumulation_steps);
        let windows = select_windows(self.train, indices);
        let epoch_completed = order.offset == order.indices.len();
        let batches = self.collate_windows(&windows, options.step.batch_size)?;
        let mut input_count = 0;
        let mut scheduled_positions = 0;
        for batch in &batches {
            let [rows, width] = batch.inputs.dims();
            input_count = add_count(input_count, batch.input_count)?;
            scheduled_positions = add_count(
                scheduled_positions,
                rows.checked_mul(width)
                    .ok_or("scheduled position count overflow")?,
            )?;
        }
        let padded_positions = scheduled_positions
            .checked_sub(input_count)
            .ok_or("valid inputs exceeded the scheduled positions")?;
        let applied_learning_rate =
            warmup_lr(options.step.learning_rate, step, options.warmup_updates);
        let collated = Instant::now();
        let (
            GroupMetrics {
                metrics,
                microbatches,
            },
            optimizer_start,
        ) = train_group_at_optimizer(
            self.model,
            self.optimizer,
            &batches,
            applied_learning_rate,
            Instant::now,
        )?;
        let microbatch_count = microbatches.len();
        drop(microbatches);
        drop(batches);
        let end = Instant::now();

        Ok(GroupTrace {
            step,
            epoch,
            epoch_completed,
            phase,
            elapsed_ns: duration_ns(end.duration_since(started))?,
            timings_ns: GroupTimings {
                selection_collation: duration_ns(collated.duration_since(started))?,
                gradients: duration_ns(optimizer_start.duration_since(collated))?,
                optimizer: duration_ns(end.duration_since(optimizer_start))?,
            },
            selected_windows: windows.into_iter().map(window_identity).collect(),
            input_count,
            supervised_count: metrics.supervised_count,
            scheduled_positions,
            padded_positions,
            microbatch_count,
            nll_sum: metrics.nll_sum,
            applied_learning_rate,
            gradient_tensors: metrics.gradient_tensors,
        })
    }
}

fn requested_duration_ns(seconds: f64) -> Result<u64, Box<dyn Error>> {
    let duration = Duration::try_from_secs_f64(seconds)
        .map_err(|_| "measurement seconds must be finite, positive and representable")?;
    let nanos = duration_ns(duration)?;
    if nanos == 0 {
        return Err("measurement duration must be at least one nanosecond".into());
    }
    Ok(nanos)
}

fn duration_ns(duration: Duration) -> Result<u64, &'static str> {
    u64::try_from(duration.as_nanos()).map_err(|_| "training duration exceeds the trace range")
}

fn elapsed_ns(start: Instant) -> Result<u64, &'static str> {
    duration_ns(start.elapsed())
}

fn add_time(left: u64, right: u64) -> Result<u64, &'static str> {
    left.checked_add(right)
        .ok_or("training duration counter overflow")
}

fn peak_rss_bytes() -> Option<u64> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    let mut fields = status
        .lines()
        .find_map(|line| line.strip_prefix("VmHWM:"))?
        .split_whitespace();
    let kib = fields.next()?.parse::<u64>().ok()?;
    (fields.next()? == "kB").then_some(())?;
    kib.checked_mul(1024)
}

fn sync_trace(trace: &mut BufWriter<File>, timing: &mut RunTimings) -> Result<(), Box<dyn Error>> {
    let started = Instant::now();
    trace.flush()?;
    trace.get_ref().sync_all()?;
    timing.trace_io = add_time(timing.trace_io, elapsed_ns(started)?)?;
    Ok(())
}

pub(super) fn write_json_new(path: &Path, record: &impl Serialize) -> Result<(), Box<dyn Error>> {
    let (output, mut file) = AtomicFile::create(path)?;
    serde_json::to_writer(&mut file, record)?;
    file.write_all(b"\n")?;
    drop(file);
    output.commit_new()?;
    Ok(())
}

fn artifact_identity(
    directory: &'static str,
    manifest: &Path,
) -> Result<ArtifactIdentity, Box<dyn Error>> {
    Ok(ArtifactIdentity {
        directory,
        manifest_sha256: sha256(&fs::read(manifest)?),
    })
}

pub(super) fn initial_parameters(model: &Decoder) -> Result<InitialParameters, Box<dyn Error>> {
    let packed = model.clone().into_record().into_bytes()?;
    let mut tensors = Reader::from_bytes(packed)?.into_tensors()?;
    tensors.sort_unstable_by(|a, b| a.name.cmp(&b.name));
    if tensors.windows(2).any(|pair| pair[0].name == pair[1].name) {
        return Err("initial tensor names must be unique".into());
    }
    let mut shared = Vec::new();
    let mut shared_parameters = 0usize;
    let mut route_trainable = 0usize;
    let mut route_frozen = 0usize;
    for tensor in tensors {
        if tensor.dtype != DType::F32 {
            return Err("initial tensors must be FP32".into());
        }
        let elements = tensor
            .shape
            .as_slice()
            .iter()
            .try_fold(1usize, |count, &axis| count.checked_mul(axis))
            .filter(|&count| count > 0)
            .ok_or("initial tensor shape is empty or overflows its parameter count")?;
        let total = if tensor.name.ends_with(".attention.PaperRatio.theta") {
            &mut route_trainable
        } else if tensor.name.ends_with(".attention.PaperRatio.planes")
            || tensor.name.ends_with(".attention.RepoBucketMean.planes")
        {
            &mut route_frozen
        } else {
            shared.push(tensor);
            &mut shared_parameters
        };
        *total = total
            .checked_add(elements)
            .ok_or("initial parameter count overflow")?;
    }
    let count = shared.len();
    if count == 0 {
        return Err("initial record has no shared tensors".into());
    }

    let mut digest = Sha256::new();
    digest.update(b"RACE shared parameter bytes v1\0");
    digest.update((count as u64).to_le_bytes());
    for tensor in shared {
        digest.update((tensor.name.len() as u64).to_le_bytes());
        digest.update(tensor.name.as_bytes());
        digest.update(b"f32\0");
        digest.update((tensor.shape.rank() as u64).to_le_bytes());
        for &dimension in tensor.shape.as_slice() {
            digest.update((dimension as u64).to_le_bytes());
        }
        digest.update(&*tensor.into_bytes()?);
    }
    Ok(InitialParameters {
        initial_shared_weights_sha256: format!("{:x}", digest.finalize()),
        initial_shared_tensor_count: count,
        initial_shared_parameter_count: shared_parameters,
        initial_route_trainable_parameter_count: route_trainable,
        initial_route_frozen_parameter_count: route_frozen,
    })
}
