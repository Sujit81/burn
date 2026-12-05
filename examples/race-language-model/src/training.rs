//! Supervised next-token objective and Flex training.

use burn::tensor::{Bool, DType, Device, Int, Tensor};
use std::fmt;

use crate::{batch::TokenBatch, model::ModelError};

#[cfg(feature = "chunked-vocab-loss")]
mod chunked_vocab_loss;

/// Device-side negative log-likelihood of the valid targets in one batch.
#[derive(Debug)]
pub struct NextTokenNll {
    /// Sum over all supervised positions.
    pub sum: Tensor<1>,
    /// Supervised target count supplied by checked collation.
    pub supervised_count: usize,
    /// Sum divided by the supervised target count.
    pub mean: Tensor<1>,
}

/// A batch or update rejected by the training path.
#[derive(Debug)]
pub enum TrainingError {
    NoSupervisedTargets,
    SupervisedCountOverflow,
    SupervisedCountMismatch,
    TargetWithoutInput,
    InvalidNllInputs,
    InvalidLearningRate,
    AutodiffRequired,
    Model(Box<ModelError>),
    MissingGradients,
    NonFiniteLoss,
    NonFiniteGradients,
    ReadMetrics(String),
}

impl fmt::Display for TrainingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoSupervisedTargets => write!(f, "batch has no supervised next-token targets"),
            Self::SupervisedCountOverflow => {
                write!(f, "optimizer group supervised target count overflows")
            }
            Self::SupervisedCountMismatch => write!(
                f,
                "batch supervised count differs from the target validity mask"
            ),
            Self::TargetWithoutInput => write!(
                f,
                "batch target supervision requires a valid input at the same position"
            ),
            Self::InvalidNllInputs => write!(
                f,
                "NLL requires FP32 [B,T,V] logits and matching signed token IDs and Boolean target validity on the same device"
            ),
            Self::InvalidLearningRate => write!(
                f,
                "learning rate must be finite and strictly positive in FP32"
            ),
            Self::AutodiffRequired => write!(f, "the training step requires an autodiff decoder"),
            Self::Model(error) => error.fmt(f),
            Self::MissingGradients => write!(f, "no decoder parameter gradients were produced"),
            Self::NonFiniteLoss => write!(f, "training loss is not finite"),
            Self::NonFiniteGradients => write!(f, "decoder parameter gradients are not finite"),
            Self::ReadMetrics(error) => write!(f, "cannot read training metrics: {error}"),
        }
    }
}

impl std::error::Error for TrainingError {}

/// Score exactly the batch's target-valid positions without reading tensors on the host.
///
/// `batch.supervised_count` supplies the denominator. When constructing a raw batch,
/// it must equal the number of true elements in `batch.target_validity`. Each supervised
/// target ID must be in `0..V`. Masked target IDs can have any signed value. The input
/// validity mask is reserved for the decoder and does not affect target scoring.
///
/// # Panics
///
/// May panic if a raw supervised target ID falls outside the vocabulary.
pub fn next_token_nll(
    logits: Tensor<3>,
    batch: &TokenBatch,
) -> Result<NextTokenNll, TrainingError> {
    let count = batch.supervised_count;
    if count == 0 {
        return Err(TrainingError::NoSupervisedTargets);
    }
    if logits.rank() != 3 || logits.dtype() != DType::F32 {
        return Err(TrainingError::InvalidNllInputs);
    }
    check_nll_targets(batch, &logits.device(), logits.dims())?;
    let ignored = batch.target_validity.clone().bool_not();
    let ignored_rows: Tensor<3, Bool> = ignored.clone().unsqueeze_dim(2);
    // Replace both masked payloads before operations that can fail or propagate NaNs.
    let safe_targets: Tensor<3, Int> = batch
        .targets
        .clone()
        .mask_fill(ignored.clone(), 0)
        .unsqueeze_dim(2);
    let logits = logits.mask_fill(ignored_rows, 0.0);
    let max = logits.clone().detach().max_dim(2);
    let shifted = logits - max;
    // Normalize only the gathered target while summing over the full vocabulary.
    let target_logits = shifted.clone().gather(2, safe_targets);
    let log_normalizer = shifted.exp().sum_dim(2).log();
    let picked = (target_logits - log_normalizer).squeeze_dim::<2>(2);
    let sum = picked.neg().mask_fill(ignored, 0.0).sum();
    let mean = sum.clone().div_scalar(count as f32);
    Ok(NextTokenNll {
        sum,
        supervised_count: count,
        mean,
    })
}

fn check_nll_targets(
    batch: &TokenBatch,
    device: &Device,
    [rows, time, vocab]: [usize; 3],
) -> Result<(), TrainingError> {
    let targets = &batch.targets;
    let valid = &batch.target_validity;
    if targets.rank() != 2
        || valid.rank() != 2
        || !matches!(targets.dtype(), DType::I32 | DType::I64)
        || !valid.dtype().is_bool()
        || targets.device() != *device
        || valid.device() != *device
        || vocab == 0
        || targets.dims() != [rows, time]
        || valid.dims() != [rows, time]
        || rows
            .checked_mul(time)
            .is_none_or(|positions| batch.supervised_count > positions)
    {
        return Err(TrainingError::InvalidNllInputs);
    }
    Ok(())
}

#[cfg(feature = "autodiff")]
mod step {
    use super::*;
    use burn::{
        module::{Module, ModuleVisitor, Param},
        optim::{AdamWConfig, GradientsAccumulator, GradientsParams, ModuleOptimizer},
        serde::{Deserialize, Serialize},
        tensor::Device,
    };
    use rand::{RngExt, SeedableRng, rngs::StdRng, seq::SliceRandom};
    use sha2::{Digest, Sha256};
    use std::{
        error::Error,
        fs::File,
        io::Write,
        num::{NonZeroU64, NonZeroUsize},
        ops::RangeInclusive,
        path::Path,
        sync::mpsc,
        thread,
        time::{Duration, Instant},
    };

    use crate::{
        batch::{BatchError, InputMode, TokenBatcher},
        checkpoint::{
            EpochOptions, EpochProgress, RestartCursor, VERSION, default_optimizer_config,
            load_training_checkpoint, prepare_restart_directory, save_checkpoint, save_restart,
        },
        config::RunConfig,
        data::{
            DatasetSplit, PreparedSplit, PreparedWindow, load_prepared_split,
            load_prepared_split_with_tokenizer,
        },
        evaluation::{EvaluationMetrics, evaluate_split},
        model::Decoder,
    };

    mod measured;
    pub use measured::{
        PreparedMeasurementOptions, PreparedMeasurementReport, train_prepared_measured,
    };
    #[cfg(feature = "tinystories-trial")]
    mod tinystories_trial;
    #[cfg(feature = "tinystories-trial")]
    pub use tinystories_trial::{
        TrialOptimizer, TrialOptions, TrialReport, TrialRoute, WorkerWait, run_tinystories_trial,
    };

    /// Metrics observed before a successful optimizer update.
    #[derive(Clone, Copy, Debug, Serialize)]
    #[serde(crate = "burn::serde")]
    pub struct StepMetrics {
        /// Sum of valid target negative log-likelihoods.
        pub nll_sum: f32,
        /// Number of supervised positions scored.
        pub supervised_count: usize,
        /// Mean negative log-likelihood over the supervised positions.
        pub mean_nll: f32,
        /// Number of finite parameter gradient tensors produced for this loss.
        pub gradient_tensors: usize,
    }

    /// Check, score and update one batch at position zero.
    ///
    /// Metrics and finite-gradient admission use one reduced read at the step boundary.
    /// Rejection leaves model weights and optimizer state unchanged. Supply a batch collated
    /// against the decoder vocabulary so the token ID preconditions of the model are met.
    pub fn train_step(
        model: &mut Decoder,
        optimizer: &mut ModuleOptimizer,
        batch: &TokenBatch,
        learning_rate: f64,
    ) -> Result<StepMetrics, TrainingError> {
        Ok(train_group(model, optimizer, std::slice::from_ref(batch), learning_rate)?.metrics)
    }

    /// Pre-update metrics for the group and for its members in acquisition order.
    #[derive(Debug)]
    pub struct GroupMetrics {
        pub metrics: StepMetrics,
        pub microbatches: Vec<StepMetrics>,
    }

    /// Apply one optimizer update from the token-weighted loss of an entire microbatch group.
    ///
    /// Each member uses the group's supervised target count as its gradient denominator.
    /// Gradients remain local until all members and the combined gradient pass admission.
    /// Every member must satisfy the same collation and token-ID preconditions as [`train_step`].
    pub fn train_group(
        model: &mut Decoder,
        optimizer: &mut ModuleOptimizer,
        batches: &[TokenBatch],
        learning_rate: f64,
    ) -> Result<GroupMetrics, TrainingError> {
        Ok(train_group_at_optimizer(model, optimizer, batches, learning_rate, || ())?.0)
    }

    fn train_group_at_optimizer<T>(
        model: &mut Decoder,
        optimizer: &mut ModuleOptimizer,
        batches: &[TokenBatch],
        learning_rate: f64,
        at_optimizer: impl FnOnce() -> T,
    ) -> Result<(GroupMetrics, T), TrainingError> {
        check_learning_rate(learning_rate)?;
        let (grads, metrics) = group_gradients(model, batches)?;
        let boundary = at_optimizer();
        *model = optimizer.step(learning_rate, model.clone(), grads);
        Ok((metrics, boundary))
    }

    pub(super) fn group_gradients(
        model: &Decoder,
        batches: &[TokenBatch],
    ) -> Result<(GradientsParams, GroupMetrics), TrainingError> {
        if batches.is_empty() || batches.iter().any(|batch| batch.supervised_count == 0) {
            return Err(TrainingError::NoSupervisedTargets);
        }
        if !model.device().is_autodiff() {
            return Err(TrainingError::AutodiffRequired);
        }
        let target_count = batches.iter().try_fold(0usize, |count, batch| {
            count
                .checked_add(batch.supervised_count)
                .ok_or(TrainingError::SupervisedCountOverflow)
        })?;
        if let [batch] = batches {
            let (grads, metrics) = batch_gradients(model, batch, target_count)?;
            return Ok((
                grads,
                GroupMetrics {
                    metrics,
                    microbatches: vec![metrics],
                },
            ));
        }

        let mut accumulator = GradientsAccumulator::new();
        let mut microbatches = Vec::with_capacity(batches.len());
        for batch in batches {
            let (grads, metrics) = batch_gradients(model, batch, target_count)?;
            accumulator.accumulate(model, grads);
            microbatches.push(metrics);
        }
        let grads = accumulator.grads();
        let finite = finite_gradients(model, &grads)
            .try_into_scalar::<bool>()
            .map_err(|error| TrainingError::ReadMetrics(error.to_string()))?;
        if !finite {
            return Err(TrainingError::NonFiniteGradients);
        }
        let sum: f64 = microbatches
            .iter()
            .map(|metrics| f64::from(metrics.nll_sum))
            .sum();
        let nll_sum = sum as f32;
        let mean_nll = (sum / target_count as f64) as f32;
        if !nll_sum.is_finite() || !mean_nll.is_finite() {
            return Err(TrainingError::NonFiniteLoss);
        }
        let metrics = StepMetrics {
            nll_sum,
            mean_nll,
            supervised_count: target_count,
            gradient_tensors: grads.len(),
        };
        Ok((
            grads,
            GroupMetrics {
                metrics,
                microbatches,
            },
        ))
    }

    fn batch_gradients(
        model: &Decoder,
        batch: &TokenBatch,
        group_target_count: usize,
    ) -> Result<(GradientsParams, StepMetrics), TrainingError> {
        let nll = batch_nll(model, batch)?;
        gradients_from_nll(model, batch, group_target_count, nll)
    }

    fn gradients_from_nll(
        model: &Decoder,
        batch: &TokenBatch,
        group_target_count: usize,
        nll: NextTokenNll,
    ) -> Result<(GradientsParams, StepMetrics), TrainingError> {
        let objective = if nll.supervised_count == group_target_count {
            nll.mean.clone()
        } else {
            nll.sum.clone().div_scalar(group_target_count as f32)
        };
        if !objective.is_tracked() {
            return Err(TrainingError::MissingGradients);
        }
        let grads = GradientsParams::from_grads(objective.backward(), model);
        if grads.is_empty() {
            return Err(TrainingError::MissingGradients);
        }
        let count =
            i64::try_from(nll.supervised_count).map_err(|_| TrainingError::InvalidNllInputs)?;
        let targets = batch.target_validity.clone().int().cast(DType::I64);
        let count_matches = targets.clone().sum().equal_elem(count);
        let supervised_inputs = targets
            .mask_fill(batch.input_validity.clone(), 0)
            .sum()
            .equal_elem(0);
        let gradient_finite = finite_gradients(model, &grads);
        let metrics = Tensor::cat(
            vec![
                nll.sum.detach(),
                nll.mean.detach(),
                count_matches.float(),
                supervised_inputs.float(),
                gradient_finite.float(),
            ],
            0,
        )
        .try_into_data()
        .map_err(|error| TrainingError::ReadMetrics(error.to_string()))?
        .try_to_vec::<f32>()
        .map_err(|error| TrainingError::ReadMetrics(error.to_string()))?;
        let [nll_sum, mean_nll, count_ok, inputs_ok, gradients_ok] = metrics[..] else {
            return Err(TrainingError::ReadMetrics("expected five scalars".into()));
        };
        if count_ok != 1.0 {
            return Err(TrainingError::SupervisedCountMismatch);
        }
        if inputs_ok != 1.0 {
            return Err(TrainingError::TargetWithoutInput);
        }
        if !mean_nll.is_finite() || !nll_sum.is_finite() {
            return Err(TrainingError::NonFiniteLoss);
        }
        if gradients_ok != 1.0 {
            return Err(TrainingError::NonFiniteGradients);
        }

        let metrics = StepMetrics {
            nll_sum,
            supervised_count: nll.supervised_count,
            mean_nll,
            gradient_tensors: grads.len(),
        };
        Ok((grads, metrics))
    }

    fn batch_nll(model: &Decoder, batch: &TokenBatch) -> Result<NextTokenNll, TrainingError> {
        #[cfg(feature = "chunked-vocab-loss")]
        if chunked_vocab_loss::eligible_batch(&batch.inputs, &model.device()) {
            let (hidden, weight) = model
                .training_vocabulary(batch.inputs.clone(), &batch.input_validity)
                .map_err(|error| TrainingError::Model(Box::new(error)))?;
            if let Some(nll) = chunked_vocab_loss::try_nll(&hidden, &weight, batch)? {
                return Ok(nll);
            }
            let ignored = batch
                .input_validity
                .clone()
                .bool_not()
                .unsqueeze_dim::<3>(2);
            let logits = burn::tensor::module::linear(hidden, weight, None).mask_fill(ignored, 0.0);
            return next_token_nll(logits, batch);
        }

        let logits = model
            .forward(batch.inputs.clone(), Some(&batch.input_validity), 0)
            .map_err(|error| TrainingError::Model(Box::new(error)))?;
        next_token_nll(logits, batch)
    }

    fn check_learning_rate(learning_rate: f64) -> Result<(), TrainingError> {
        let lr_fp32 = learning_rate as f32;
        if !lr_fp32.is_finite() || lr_fp32 <= 0.0 {
            return Err(TrainingError::InvalidLearningRate);
        }
        Ok(())
    }

    fn finite_gradients(model: &Decoder, gradients: &GradientsParams) -> Tensor<1, Bool> {
        struct Finite<'a> {
            gradients: &'a GradientsParams,
            checks: Vec<Tensor<1, Bool>>,
        }

        impl ModuleVisitor for Finite<'_> {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                if let Some(grad) = self.gradients.get::<D>(param.id) {
                    self.checks.push(grad.is_finite().all());
                }
            }
        }

        let mut visitor = Finite {
            gradients,
            checks: Vec::with_capacity(gradients.len()),
        };
        model.visit(&mut visitor);
        Tensor::cat(visitor.checks, 0).all()
    }

    /// Workload selection and update settings for the first prepared-data step.
    #[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
    #[serde(crate = "burn::serde", deny_unknown_fields)]
    pub struct PreparedStepOptions {
        pub batch_size: usize,
        pub learning_rate: f64,
        pub data_seed: u64,
        pub weight_seed: u64,
        pub plane_seed: u64,
    }

    /// Document and token offset of one selected window in batch order.
    #[derive(Serialize)]
    #[serde(crate = "burn::serde")]
    pub struct SelectedWindow {
        pub document_id: String,
        pub start: usize,
    }

    /// Reproducible workload and metrics from the prepared-data command.
    #[derive(Serialize)]
    #[serde(crate = "burn::serde")]
    pub struct PreparedStepReport {
        pub config: RunConfig,
        pub manifest_sha256: String,
        pub tokenizer_sha256: String,
        #[serde(flatten)]
        pub options: PreparedStepOptions,
        pub selected_windows: Vec<SelectedWindow>,
        pub window_width: usize,
        pub input_count: usize,
        pub optimizer_steps: usize,
        #[serde(flatten)]
        pub metrics: StepMetrics,
    }

    /// Verify and select local training windows, then run one AdamW update on Flex.
    pub fn train_prepared_step(
        config: &RunConfig,
        data: &Path,
        options: PreparedStepOptions,
    ) -> Result<PreparedStepReport, Box<dyn Error>> {
        let (split, batcher, _) = load_training(config, data)?;
        if options.batch_size == 0 || options.batch_size > split.windows.len() {
            return Err(format!(
                "batch size {} must be in 1..={} for the verified train split",
                options.batch_size,
                split.windows.len()
            )
            .into());
        }
        let mut order =
            TrainingOrder::new(split.windows.len(), options.batch_size, options.data_seed);
        let (_, indices) = order.next_batch();
        let windows = select_windows(&split, indices);
        let mut model = init_decoder(config, options)?;
        let mut optimizer = AdamWConfig::new().init();
        let (input_count, metrics) = update_windows(
            &mut model,
            &mut optimizer,
            &batcher,
            &windows,
            options.learning_rate,
        )?;
        let selected_windows = windows.iter().copied().map(window_identity).collect();
        Ok(PreparedStepReport {
            config: config.clone(),
            manifest_sha256: split.manifest_sha256,
            tokenizer_sha256: split.tokenizer_sha256,
            options,
            selected_windows,
            window_width: split.max_targets,
            input_count,
            optimizer_steps: 1,
            metrics,
        })
    }

    /// A fixed update budget and the batch capacities used for training and evaluation.
    #[derive(Clone, Copy, Serialize)]
    #[serde(crate = "burn::serde")]
    pub struct PreparedSmokeOptions {
        #[serde(flatten)]
        pub step: PreparedStepOptions,
        pub updates: usize,
        pub eval_batch_size: usize,
        pub accumulation_steps: usize,
        pub warmup_updates: usize,
    }

    /// Ordered workload and pre-update loss for one optimizer step.
    #[derive(Serialize)]
    #[serde(crate = "burn::serde")]
    pub struct SmokeStep {
        pub step: usize,
        pub epoch: usize,
        pub selected_windows: Vec<SelectedWindow>,
        pub input_count: usize,
        pub applied_learning_rate: f64,
        pub microbatch_count: usize,
        pub microbatches: Vec<SmokeMicrobatch>,
        #[serde(flatten)]
        pub metrics: StepMetrics,
    }

    /// Workload and unscaled loss of one member of an optimizer group.
    #[derive(Serialize)]
    #[serde(crate = "burn::serde")]
    pub struct SmokeMicrobatch {
        pub selected_windows: Vec<SelectedWindow>,
        pub input_count: usize,
        #[serde(flatten)]
        pub metrics: StepMetrics,
    }

    /// Matched training workload and held-out metrics for one decoder run.
    #[derive(Serialize)]
    #[serde(crate = "burn::serde")]
    pub struct PreparedSmokeReport {
        pub config: RunConfig,
        pub manifest_sha256: String,
        pub tokenizer_sha256: String,
        #[serde(flatten)]
        pub options: PreparedSmokeOptions,
        pub optimizer: &'static str,
        pub optimizer_config: AdamWConfig,
        pub optimizer_steps: usize,
        pub window_width: usize,
        pub trained_input_count: usize,
        pub trained_supervised_count: usize,
        pub trained_microbatches: usize,
        pub steps: Vec<SmokeStep>,
        pub validation_windows: Vec<SelectedWindow>,
        pub initial_validation: EvaluationMetrics,
        pub final_validation: EvaluationMetrics,
    }

    /// Compare initial and trained validation loss for a fixed local optimizer workload.
    ///
    /// Shuffles the train shard once per epoch from the data seed. The last group in an epoch
    /// includes every remaining window, and may have fewer microbatches or a shorter final batch.
    /// Training stops at the requested committed update count. The first warmup update uses
    /// base LR divided by the warmup length. The final warmup update and later updates use base LR.
    /// Validation runs before and after training.
    pub fn train_prepared_smoke(
        config: &RunConfig,
        data: &Path,
        options: PreparedSmokeOptions,
    ) -> Result<PreparedSmokeReport, Box<dyn Error>> {
        let step_options = options.step;
        if options.updates == 0
            || step_options.batch_size == 0
            || options.eval_batch_size == 0
            || options.accumulation_steps == 0
        {
            return Err(
                "updates, train/evaluation batch sizes and accumulation steps must be positive"
                    .into(),
            );
        }
        check_learning_rate(step_options.learning_rate)?;
        check_learning_rate(warmup_lr(
            step_options.learning_rate,
            1,
            options.warmup_updates,
        ))?;
        let (train, batcher, _) = load_training(config, data)?;
        let validation = load_prepared_split(data, DatasetSplit::Validation)?;
        check_validation_identity(&train, &validation)?;
        let mut model = init_decoder(config, step_options)?;
        let optimizer_config = AdamWConfig::new();
        let mut optimizer = optimizer_config.init();
        let initial_validation =
            evaluate_split(&model, &validation, &batcher, options.eval_batch_size)?;
        let run = UpdateLoop {
            model: &mut model,
            optimizer: &mut optimizer,
            train: &train,
            batcher: &batcher,
        }
        .run(
            EpochOptions {
                step: step_options,
                accumulation_steps: options.accumulation_steps,
                warmup_updates: options.warmup_updates,
            },
            TrainingOrder::new(
                train.windows.len(),
                step_options.batch_size,
                step_options.data_seed,
            ),
            None,
            options.updates,
            EpochExecutionOptions::default(),
        )?;
        let final_validation =
            evaluate_split(&model, &validation, &batcher, options.eval_batch_size)?;
        Ok(PreparedSmokeReport {
            config: config.clone(),
            manifest_sha256: train.manifest_sha256,
            tokenizer_sha256: train.tokenizer_sha256,
            options,
            optimizer: "adamw",
            optimizer_config,
            optimizer_steps: run.optimizer_steps,
            window_width: train.max_targets,
            trained_input_count: run.input_count,
            trained_supervised_count: run.supervised_count,
            trained_microbatches: run.microbatches,
            steps: run.steps,
            validation_windows: validation.windows.iter().map(window_identity).collect(),
            initial_validation,
            final_validation,
        })
    }

    fn warmup_lr(base: f64, step: usize, warmup_updates: usize) -> f64 {
        if step < warmup_updates {
            base * (step as f64 / warmup_updates as f64)
        } else {
            base
        }
    }

    /// Committed epoch progress and the steps executed by this command.
    #[derive(Serialize)]
    #[serde(crate = "burn::serde")]
    pub struct EpochReport {
        pub config: RunConfig,
        pub initial_progress: EpochProgress,
        pub progress: EpochProgress,
        /// Steps executed by this command, empty when written to a JSONL step log.
        pub steps: Vec<SmokeStep>,
    }

    /// Runtime controls for completed-epoch training.
    #[derive(Clone, Copy, Default)]
    pub struct EpochExecutionOptions<'a> {
        /// New JSONL file for the committed step records.
        pub step_log: Option<&'a Path>,
        /// Pad to the largest actual width in each planned batch.
        /// Set this on both training and resume to use the same tensor shapes.
        pub length_aware: bool,
        /// Length-sort seeded pools of this many windows before shuffling their microbatches.
        /// Requires length-aware padding and a multiple of the configured batch size.
        pub length_bucket_size: Option<NonZeroUsize>,
        /// Maximum number of collated microbatches queued ahead of training.
        /// Zero collates inline. A worker can hold one additional batch while waiting.
        pub prefetch_batches: usize,
        /// Optional restart bundles published at committed update boundaries.
        pub restart: Option<RestartOptions<'a>>,
    }

    /// Publication settings for distinct committed-update restart directories.
    #[derive(Clone, Copy)]
    pub struct RestartOptions<'a> {
        /// Parent directory for immutable, step-numbered restart bundles.
        pub directory: &'a Path,
        /// Interval between restart publications.
        pub cadence: RestartCadence,
    }

    /// Publish restarts by committed update count or monotonic wall time.
    #[derive(Clone, Copy)]
    pub enum RestartCadence {
        /// Publish at global committed optimizer steps divisible by this interval.
        Updates(NonZeroUsize),
        /// Publish at the first committed group at or after the elapsed interval.
        Seconds(NonZeroU64),
    }

    impl RestartCadence {
        fn is_due(self, step: usize, elapsed: impl FnOnce() -> Duration) -> bool {
            match self {
                Self::Updates(every) => step.is_multiple_of(every.get()),
                Self::Seconds(every) => elapsed() >= Duration::from_secs(every.get()),
            }
        }
    }

    /// Train from the configured seeds and save a new completed-epoch checkpoint.
    pub fn train_prepared_epochs(
        config: &RunConfig,
        data: &Path,
        epochs: usize,
        save: &Path,
        options: EpochOptions,
    ) -> Result<EpochReport, Box<dyn Error>> {
        train_prepared_epochs_with_execution(
            config,
            data,
            epochs,
            save,
            options,
            EpochExecutionOptions::default(),
        )
    }

    /// Train complete epochs using the supplied runtime controls.
    ///
    /// With a log path, the returned report has an empty `steps` array. Each line records
    /// one committed optimizer update. Successfully written lines remain on training or
    /// checkpoint publication errors.
    pub fn train_prepared_epochs_with_execution(
        config: &RunConfig,
        data: &Path,
        epochs: usize,
        save: &Path,
        options: EpochOptions,
        execution: EpochExecutionOptions<'_>,
    ) -> Result<EpochReport, Box<dyn Error>> {
        let (train, batcher, tokenizer) = load_training(config, data)?;
        let initial = expected_progress(&train, options, 0)?;
        let target = advance_progress(&train, &initial, epochs)?;
        let order = TrainingOrder::from_progress(&train, &initial, execution)?;
        let mut model = init_decoder(config, options.step)?;
        let mut optimizer = AdamWConfig::new().init();
        let report = UpdateLoop {
            model: &mut model,
            optimizer: &mut optimizer,
            train: &train,
            batcher: &batcher,
        }
        .complete_epochs(initial, target, execution, order, &tokenizer)?;
        save_checkpoint(save, &model, &optimizer, &tokenizer, &report.progress)?;
        Ok(report)
    }

    /// Verify the current training data and continue from a committed epoch boundary.
    pub fn resume_prepared_epochs(
        checkpoint: &Path,
        data: &Path,
        epochs: usize,
        save: Option<&Path>,
    ) -> Result<EpochReport, Box<dyn Error>> {
        resume_prepared_epochs_with_execution(
            checkpoint,
            data,
            epochs,
            save,
            EpochExecutionOptions::default(),
        )
    }

    /// Resume training from a completed epoch or a committed optimizer update.
    ///
    /// From an update restart, finishing an in-progress epoch counts toward the requested epochs.
    /// With a log path, the returned report has an empty `steps` array. The recorded
    /// step and epoch numbers continue from the checkpoint. Successfully written lines
    /// remain on training or checkpoint publication errors.
    pub fn resume_prepared_epochs_with_execution(
        checkpoint: &Path,
        data: &Path,
        epochs: usize,
        save: Option<&Path>,
        execution: EpochExecutionOptions<'_>,
    ) -> Result<EpochReport, Box<dyn Error>> {
        let (mut state, cursor) = load_training_checkpoint(checkpoint, true)?;
        let (train, batcher, tokenizer) = load_training(state.model.run_config(), data)?;
        if state.tokenizer_bytes != tokenizer
            || state.progress.manifest_sha256 != train.manifest_sha256
        {
            return Err(
                "checkpoint training dataset or tokenizer identity differs from the verified data"
                    .into(),
            );
        }
        let order = verify_resume_order(&train, &state.progress, cursor, execution)?;
        let target = advance_progress(&train, &state.progress, epochs)?;
        let report = UpdateLoop {
            model: &mut state.model,
            optimizer: &mut state.optimizer,
            train: &train,
            batcher: &batcher,
        }
        .complete_epochs(state.progress, target, execution, order, &tokenizer)?;
        if let Some(save) = save {
            save_checkpoint(
                save,
                &state.model,
                &state.optimizer,
                &tokenizer,
                &report.progress,
            )?;
        }
        Ok(report)
    }

    fn verify_resume_order<'a>(
        train: &'a PreparedSplit,
        progress: &EpochProgress,
        cursor: Option<RestartCursor>,
        execution: EpochExecutionOptions<'_>,
    ) -> Result<TrainingOrder<'a>, Box<dyn Error>> {
        let mut expected = expected_progress(train, progress.options, progress.completed_epochs)?;
        if let Some(cursor) = cursor {
            if cursor.length_aware != execution.length_aware {
                return Err("update restart requires the saved length-aware setting".into());
            }
            if cursor.length_bucket_size != execution.length_bucket_size {
                return Err("update restart requires the saved length-bucket size".into());
            }
        }
        let mut order = TrainingOrder::from_progress(train, progress, execution)?;
        if let Some(cursor) = cursor {
            let offset = cursor.windows_in_epoch;
            if offset != 0 {
                let batch_size = progress.options.step.batch_size;
                let microbatches = offset / batch_size;
                let accumulation = progress.options.accumulation_steps;
                if offset >= train.windows.len()
                    || !offset.is_multiple_of(batch_size)
                    || !microbatches.is_multiple_of(accumulation)
                {
                    return Err(
                        "update restart cursor is outside a committed group boundary".into(),
                    );
                }
                if progress.completed_epochs > 0 {
                    order.reshuffle();
                }
                order.offset = offset;
                let tokens = order.indices[..offset]
                    .iter()
                    .try_fold(0usize, |count, &index| {
                        add_count(count, train.windows[index].tokens.len() - 1)
                    })?;
                expected.optimizer_steps =
                    add_count(expected.optimizer_steps, microbatches / accumulation)?;
                expected.schedule_step = expected.optimizer_steps;
                expected.trained_windows = add_count(expected.trained_windows, offset)?;
                expected.trained_input_count = add_count(expected.trained_input_count, tokens)?;
                expected.trained_supervised_count =
                    add_count(expected.trained_supervised_count, tokens)?;
                expected.trained_microbatches =
                    add_count(expected.trained_microbatches, microbatches)?;
            }
            if cursor.epoch_order_sha256 != order.fingerprint() {
                return Err(
                    "update restart shuffled order differs from the verified dataset".into(),
                );
            }
        }
        if *progress != expected {
            return Err(
                "checkpoint counters or policy differ from the verified training boundary".into(),
            );
        }
        Ok(order)
    }

    fn advance_progress(
        train: &PreparedSplit,
        initial: &EpochProgress,
        epochs: usize,
    ) -> Result<EpochProgress, Box<dyn Error>> {
        if epochs == 0 {
            return Err("epoch count must be positive".into());
        }
        let target = initial
            .completed_epochs
            .checked_add(epochs)
            .ok_or("completed epoch count overflow")?;
        expected_progress(train, initial.options, target)
    }

    fn expected_progress(
        train: &PreparedSplit,
        options: EpochOptions,
        epochs: usize,
    ) -> Result<EpochProgress, Box<dyn Error>> {
        if options.step.batch_size == 0
            || options.accumulation_steps == 0
            || train.windows.is_empty()
        {
            return Err("epoch training requires a nonempty train split and positive batch and accumulation sizes".into());
        }
        check_learning_rate(options.step.learning_rate)?;
        check_learning_rate(warmup_lr(
            options.step.learning_rate,
            1,
            options.warmup_updates,
        ))?;
        let microbatches = train.windows.len().div_ceil(options.step.batch_size);
        let updates = microbatches.div_ceil(options.accumulation_steps);
        let tokens = train
            .windows
            .iter()
            .try_fold(0usize, |count, row| add_count(count, row.tokens.len() - 1))?;
        let total = |count: usize| {
            count
                .checked_mul(epochs)
                .ok_or("epoch training counter overflow")
        };
        let optimizer_steps = total(updates)?;
        if optimizer_steps > i32::MAX as usize {
            return Err("epoch plan exceeds the AdamW update range".into());
        }
        Ok(EpochProgress {
            schema_version: VERSION,
            manifest_sha256: train.manifest_sha256.clone(),
            tokenizer_sha256: train.tokenizer_sha256.clone(),
            window_width: train.max_targets,
            completed_epochs: epochs,
            optimizer_steps,
            trained_windows: total(train.windows.len())?,
            trained_input_count: total(tokens)?,
            trained_supervised_count: total(tokens)?,
            trained_microbatches: total(microbatches)?,
            schedule_step: optimizer_steps,
            optimizer_config: default_optimizer_config()?,
            options,
        })
    }

    #[derive(Default)]
    struct UpdateReport {
        completed_epochs: usize,
        optimizer_steps: usize,
        windows: usize,
        input_count: usize,
        supervised_count: usize,
        microbatches: usize,
        steps: Vec<SmokeStep>,
    }

    struct RestartWriter<'a> {
        options: RestartOptions<'a>,
        initial: &'a EpochProgress,
        tokenizer: &'a [u8],
        last_saved: Instant,
    }

    impl RestartWriter<'_> {
        fn publish(
            &mut self,
            model: &Decoder,
            optimizer: &ModuleOptimizer,
            step: usize,
            run: &UpdateReport,
            cursor: RestartCursor,
        ) -> Result<(), Box<dyn Error>> {
            let mut progress = self.initial.clone();
            progress.completed_epochs = run.completed_epochs;
            progress.optimizer_steps = step;
            progress.schedule_step = step;
            progress.trained_windows = add_count(progress.trained_windows, run.windows)?;
            progress.trained_input_count =
                add_count(progress.trained_input_count, run.input_count)?;
            progress.trained_supervised_count =
                add_count(progress.trained_supervised_count, run.supervised_count)?;
            progress.trained_microbatches =
                add_count(progress.trained_microbatches, run.microbatches)?;
            let directory = self.options.directory.join(format!("step-{step:010}"));
            save_restart(
                &directory,
                model,
                optimizer,
                self.tokenizer,
                &progress,
                cursor,
            )?;
            self.last_saved = Instant::now();
            Ok(())
        }
    }

    struct UpdateLoop<'a> {
        model: &'a mut Decoder,
        optimizer: &'a mut ModuleOptimizer,
        train: &'a PreparedSplit,
        batcher: &'a TokenBatcher,
    }

    impl<'a> UpdateLoop<'a> {
        fn complete_epochs(
            mut self,
            initial: EpochProgress,
            progress: EpochProgress,
            execution: EpochExecutionOptions<'_>,
            order: TrainingOrder<'a>,
            tokenizer: &[u8],
        ) -> Result<EpochReport, Box<dyn Error>> {
            let run = self.run(
                initial.options,
                order,
                Some((&initial, tokenizer)),
                progress.optimizer_steps - initial.optimizer_steps,
                execution,
            )?;
            if run.completed_epochs != progress.completed_epochs
                || add_count(initial.optimizer_steps, run.optimizer_steps)?
                    != progress.optimizer_steps
                || add_count(initial.trained_windows, run.windows)? != progress.trained_windows
                || add_count(initial.trained_input_count, run.input_count)?
                    != progress.trained_input_count
                || add_count(initial.trained_supervised_count, run.supervised_count)?
                    != progress.trained_supervised_count
                || add_count(initial.trained_microbatches, run.microbatches)?
                    != progress.trained_microbatches
            {
                return Err("training did not finish the planned completed epoch boundary".into());
            }
            Ok(EpochReport {
                config: self.model.run_config().clone(),
                initial_progress: initial,
                progress,
                steps: run.steps,
            })
        }

        fn run(
            &mut self,
            options: EpochOptions,
            order: TrainingOrder<'a>,
            start: Option<(&EpochProgress, &[u8])>,
            updates: usize,
            execution: EpochExecutionOptions<'_>,
        ) -> Result<UpdateReport, Box<dyn Error>> {
            let log = execution
                .step_log
                .map(|path| {
                    File::create_new(path)
                        .map(|file| (path, file))
                        .map_err(|error| {
                            format!("cannot create step log {}: {error}", path.display())
                        })
                })
                .transpose()?;
            let completed_steps = start.map_or(0, |(progress, _)| progress.optimizer_steps);
            let end = add_count(completed_steps, updates)?;
            if end > i32::MAX as usize {
                return Err("training plan exceeds the AdamW update range".into());
            }
            let batches = OrderedBatches {
                order,
                train: self.train,
                batcher: self.batcher,
                device: self.model.device(),
                accumulation_steps: options.accumulation_steps,
                updates_remaining: updates,
                batches_in_update: 0,
                length_aware: execution.length_aware,
                fingerprint_order: execution.restart.is_some(),
                order_fingerprint: None,
            };
            let mut report = UpdateReport {
                completed_epochs: start.map_or(0, |(progress, _)| progress.completed_epochs),
                ..Default::default()
            };
            if log.is_none() {
                report.steps.try_reserve_exact(updates).map_err(|error| {
                    format!("cannot reserve the optimizer step report: {error}")
                })?;
            }
            let steps = completed_steps + 1..=end;
            let restart = execution
                .restart
                .map(|options| {
                    let (initial, tokenizer) =
                        start.ok_or("restart publication requires epoch progress")?;
                    prepare_restart_directory(options.directory)?;
                    Ok::<_, Box<dyn Error>>(RestartWriter {
                        options,
                        initial,
                        tokenizer,
                        last_saved: Instant::now(),
                    })
                })
                .transpose()?;
            if execution.prefetch_batches == 0 {
                return self.run_batches(options, steps, report, log, restart, batches);
            }
            thread::scope(|scope| {
                let (sender, receiver) = mpsc::sync_channel(execution.prefetch_batches);
                let worker = thread::Builder::new()
                    .name("race-epoch-prefetch".into())
                    .spawn_scoped(scope, move || {
                        for batch in batches {
                            let failed = batch.is_err();
                            if sender.send(batch).is_err() || failed {
                                break;
                            }
                        }
                    })?;
                let result =
                    self.run_batches(options, steps, report, log, restart, receiver.iter());
                // Release the sender even when training rejects an update with a full queue.
                drop(receiver);
                worker
                    .join()
                    .map_err(|_| "epoch prefetch worker panicked")?;
                result
            })
        }

        fn run_batches(
            &mut self,
            options: EpochOptions,
            steps: RangeInclusive<usize>,
            mut report: UpdateReport,
            mut log: Option<(&Path, File)>,
            mut restart: Option<RestartWriter<'_>>,
            mut input: impl Iterator<Item = Result<OrderedBatch<'a>, BatchError>>,
        ) -> Result<UpdateReport, Box<dyn Error>> {
            let mut line = Vec::new();
            for step in steps {
                let mut windows = Vec::new();
                let mut batches = Vec::new();
                let (epoch, completes_epoch, cursor) = loop {
                    let batch = input
                        .next()
                        .ok_or("batch input ended before the planned update")??;
                    windows.extend(batch.windows);
                    batches.push(batch.tokens);
                    if batch.completes_update {
                        break (batch.epoch, batch.completes_epoch, batch.cursor);
                    }
                };
                let chunks = windows.chunks(options.step.batch_size);
                let input_count = batches
                    .iter()
                    .try_fold(0usize, |count, batch| add_count(count, batch.input_count))?;
                let applied_learning_rate =
                    warmup_lr(options.step.learning_rate, step, options.warmup_updates);
                let GroupMetrics {
                    metrics,
                    microbatches,
                } = train_group(self.model, self.optimizer, &batches, applied_learning_rate)?;
                let microbatch_count = microbatches.len();
                if completes_epoch {
                    report.completed_epochs = epoch;
                }
                report.optimizer_steps += 1;
                report.windows = add_count(report.windows, windows.len())?;
                report.microbatches = add_count(report.microbatches, microbatch_count)?;
                report.input_count = add_count(report.input_count, input_count)?;
                report.supervised_count =
                    add_count(report.supervised_count, metrics.supervised_count)?;
                let pending_restart = restart.as_mut().filter(|writer| {
                    writer
                        .options
                        .cadence
                        .is_due(step, || writer.last_saved.elapsed())
                });
                let record = SmokeStep {
                    step,
                    epoch,
                    input_count,
                    applied_learning_rate,
                    microbatch_count,
                    metrics,
                    selected_windows: windows.iter().copied().map(window_identity).collect(),
                    microbatches: chunks
                        .zip(batches)
                        .zip(microbatches)
                        .map(|((rows, batch), metrics)| SmokeMicrobatch {
                            selected_windows: rows.iter().copied().map(window_identity).collect(),
                            input_count: batch.input_count,
                            metrics,
                        })
                        .collect(),
                };
                if let Some((path, file)) = &mut log {
                    line.clear();
                    serde_json::to_writer(&mut line, &record)?;
                    line.push(b'\n');
                    file.write_all(&line).map_err(|error| {
                        format!(
                            "cannot write step {step} to log {}: {error}",
                            path.display()
                        )
                    })?;
                    if pending_restart.is_some() {
                        // A published restart must never run ahead of its durable trace prefix.
                        file.sync_data().map_err(|error| {
                            format!("cannot sync step {step} in log {}: {error}", path.display())
                        })?;
                    }
                } else {
                    report.steps.push(record);
                }
                if let Some(restart) = pending_restart {
                    let cursor = cursor.ok_or("committed update is missing its restart cursor")?;
                    restart.publish(self.model, self.optimizer, step, &report, cursor)?;
                }
            }
            Ok(report)
        }

        fn collate_windows(
            &self,
            windows: &[&PreparedWindow],
            batch_size: usize,
        ) -> Result<Vec<TokenBatch>, BatchError> {
            let device = self.model.device();
            windows
                .chunks(batch_size)
                .map(|rows| self.batcher.collate(rows, &device))
                .collect()
        }
    }

    struct OrderedBatch<'a> {
        windows: Vec<&'a PreparedWindow>,
        tokens: TokenBatch,
        epoch: usize,
        completes_epoch: bool,
        completes_update: bool,
        cursor: Option<RestartCursor>,
    }

    struct OrderedBatches<'a> {
        order: TrainingOrder<'a>,
        train: &'a PreparedSplit,
        batcher: &'a TokenBatcher,
        device: Device,
        accumulation_steps: usize,
        updates_remaining: usize,
        batches_in_update: usize,
        length_aware: bool,
        fingerprint_order: bool,
        order_fingerprint: Option<(usize, [u8; 32])>,
    }

    impl<'a> Iterator for OrderedBatches<'a> {
        type Item = Result<OrderedBatch<'a>, BatchError>;

        fn next(&mut self) -> Option<Self::Item> {
            if self.updates_remaining == 0 {
                return None;
            }
            let (epoch, indices) = self.order.next_batch();
            let windows = select_windows(self.train, indices);
            let completes_epoch = self.order.offset == self.order.indices.len();
            if self.fingerprint_order
                && self
                    .order_fingerprint
                    .is_none_or(|(fingerprinted, _)| fingerprinted != epoch)
            {
                self.order_fingerprint = Some((epoch, self.order.fingerprint()));
            }
            let cursor = self
                .order_fingerprint
                .map(|(_, epoch_order_sha256)| RestartCursor {
                    windows_in_epoch: if completes_epoch {
                        0
                    } else {
                        self.order.offset
                    },
                    epoch_order_sha256,
                    length_aware: self.length_aware,
                    length_bucket_size: self.order.length_buckets.map(|buckets| buckets.size),
                });
            self.batches_in_update += 1;
            let completes_update =
                completes_epoch || self.batches_in_update == self.accumulation_steps;
            if completes_update {
                self.batches_in_update = 0;
                self.updates_remaining -= 1;
            }
            let batcher = TokenBatcher {
                width: if self.length_aware {
                    windows
                        .iter()
                        .map(|window| window.tokens.len() - 1)
                        .max()
                        .unwrap_or(self.batcher.width)
                        .min(self.batcher.width)
                } else {
                    self.batcher.width
                },
                vocab_size: self.batcher.vocab_size,
                pad_id: self.batcher.pad_id,
                input_mode: self.batcher.input_mode,
            };
            Some(
                batcher
                    .collate(&windows, &self.device)
                    .map(|tokens| OrderedBatch {
                        windows,
                        tokens,
                        epoch,
                        completes_epoch,
                        completes_update,
                        cursor,
                    }),
            )
        }
    }

    fn add_count(left: usize, right: usize) -> Result<usize, &'static str> {
        left.checked_add(right).ok_or("training counter overflow")
    }

    fn load_training(
        config: &RunConfig,
        data: &Path,
    ) -> Result<(PreparedSplit, TokenBatcher, Vec<u8>), Box<dyn Error>> {
        config.validate()?;
        let (split, tokenizer) = load_prepared_split_with_tokenizer(data, DatasetSplit::Train)?;
        if split.vocab_size != config.model.vocab_size {
            return Err(format!(
                "prepared tokenizer vocabulary {} differs from model vocabulary {}",
                split.vocab_size, config.model.vocab_size
            )
            .into());
        }
        if split.max_targets > config.model.max_positions {
            return Err(format!(
                "prepared window width {} exceeds model position limit {}",
                split.max_targets, config.model.max_positions
            )
            .into());
        }
        let batcher = TokenBatcher {
            width: split.max_targets,
            vocab_size: config.model.vocab_size,
            pad_id: split.special_ids.pad,
            input_mode: InputMode::Paired,
        };
        Ok((split, batcher, tokenizer))
    }

    fn check_validation_identity(
        train: &PreparedSplit,
        validation: &PreparedSplit,
    ) -> Result<(), &'static str> {
        if train.manifest_sha256 != validation.manifest_sha256
            || train.tokenizer_sha256 != validation.tokenizer_sha256
            || train.vocab_size != validation.vocab_size
            || train.special_ids != validation.special_ids
            || train.max_targets != validation.max_targets
        {
            return Err("validation split dataset identity differs from the train split");
        }
        Ok(())
    }

    fn init_decoder(
        config: &RunConfig,
        options: PreparedStepOptions,
    ) -> Result<Decoder, ModelError> {
        Decoder::init(
            config,
            &Device::flex().autodiff(),
            options.weight_seed,
            options.plane_seed,
        )
    }

    fn update_windows(
        model: &mut Decoder,
        optimizer: &mut ModuleOptimizer,
        batcher: &TokenBatcher,
        windows: &[&PreparedWindow],
        learning_rate: f64,
    ) -> Result<(usize, StepMetrics), Box<dyn Error>> {
        let batch = batcher.collate(windows, &model.device())?;
        let metrics = train_step(model, optimizer, &batch, learning_rate)?;
        Ok((batch.input_count, metrics))
    }

    fn select_windows<'a>(split: &'a PreparedSplit, indices: &[usize]) -> Vec<&'a PreparedWindow> {
        indices.iter().map(|&index| &split.windows[index]).collect()
    }

    fn window_identity(window: &PreparedWindow) -> SelectedWindow {
        SelectedWindow {
            document_id: window.document_id.clone(),
            start: window.start,
        }
    }

    #[derive(Clone, Copy)]
    struct LengthBuckets<'a> {
        windows: &'a [PreparedWindow],
        size: NonZeroUsize,
    }

    struct TrainingOrder<'a> {
        rng: StdRng,
        indices: Vec<usize>,
        batch_size: usize,
        offset: usize,
        epoch: usize,
        length_buckets: Option<LengthBuckets<'a>>,
    }

    impl<'a> TrainingOrder<'a> {
        fn new(windows: usize, batch_size: usize, seed: u64) -> Self {
            let mut rng = StdRng::seed_from_u64(seed);
            let mut indices: Vec<_> = (0..windows).collect();
            indices.shuffle(&mut rng);
            Self {
                rng,
                indices,
                batch_size,
                offset: 0,
                epoch: 1,
                length_buckets: None,
            }
        }

        fn from_progress(
            train: &'a PreparedSplit,
            progress: &EpochProgress,
            execution: EpochExecutionOptions<'_>,
        ) -> Result<Self, &'static str> {
            let mut order = Self::new(
                train.windows.len(),
                progress.options.step.batch_size,
                progress.options.step.data_seed,
            );
            if let Some(size) = execution.length_bucket_size {
                if !execution.length_aware {
                    return Err("length bucketing requires length-aware padding");
                }
                if !size.get().is_multiple_of(order.batch_size) {
                    return Err("length-bucket size must be a positive multiple of batch size");
                }
                order.length_buckets = Some(LengthBuckets {
                    windows: &train.windows,
                    size,
                });
                order.apply_length_buckets();
            }
            order.replay_completed_epochs(progress.completed_epochs);
            Ok(order)
        }

        fn fingerprint(&self) -> [u8; 32] {
            let mut hasher = Sha256::new();
            for &index in &self.indices {
                hasher.update((index as u64).to_le_bytes());
            }
            hasher.finalize().into()
        }

        fn next_batch(&mut self) -> (usize, &[usize]) {
            self.next_group(1)
        }

        fn next_group(&mut self, accumulation_steps: usize) -> (usize, &[usize]) {
            if self.offset == self.indices.len() {
                self.reshuffle();
            }
            let start = self.offset;
            self.offset = start
                .saturating_add(self.batch_size.saturating_mul(accumulation_steps))
                .min(self.indices.len());
            (self.epoch, &self.indices[start..self.offset])
        }

        fn reshuffle(&mut self) {
            for (index, item) in self.indices.iter_mut().enumerate() {
                *item = index;
            }
            self.indices.shuffle(&mut self.rng);
            self.offset = 0;
            self.epoch += 1;
            self.apply_length_buckets();
        }

        fn apply_length_buckets(&mut self) {
            let Some(buckets) = self.length_buckets else {
                return;
            };
            let batch_size = self.batch_size;
            for pool in self.indices.chunks_mut(buckets.size.get()) {
                pool.sort_by_key(|&index| buckets.windows[index].tokens.len() - 1);
                // A short final microbatch remains at the end of the epoch.
                let full_batches = pool.len() / batch_size;
                for batch in (1..full_batches).rev() {
                    let other = self.rng.random_range(0..=batch);
                    if other != batch {
                        let (previous, current) = pool.split_at_mut(batch * batch_size);
                        let offset = other * batch_size;
                        previous[offset..offset + batch_size]
                            .swap_with_slice(&mut current[..batch_size]);
                    }
                }
            }
        }

        fn replay_completed_epochs(&mut self, completed: usize) {
            if completed > 0 {
                for _ in 1..completed {
                    self.reshuffle();
                }
                self.offset = self.indices.len();
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::{
            checkpoint::load_checkpoint,
            config::{AttentionConfig, PaperBeta},
            data::{PrepareOptions, SpecialIds, prepare_data},
        };
        use std::{
            fs,
            path::PathBuf,
            sync::atomic::{AtomicUsize, Ordering},
        };

        struct Scratch(PathBuf);

        impl Scratch {
            fn create() -> Self {
                static NEXT: AtomicUsize = AtomicUsize::new(0);
                loop {
                    let index = NEXT.fetch_add(1, Ordering::Relaxed);
                    let path = std::env::temp_dir()
                        .join(format!("race-d02-{}-{index}", std::process::id()));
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

        fn tensor_bytes(bytes: burn::tensor::Bytes) -> Vec<(String, Option<u64>, Vec<u8>)> {
            burn_pack::Reader::from_bytes(bytes)
                .unwrap()
                .into_tensors()
                .unwrap()
                .into_iter()
                .map(|tensor| {
                    (
                        tensor.name.clone(),
                        tensor.param_id,
                        tensor.to_bytes().unwrap().to_vec(),
                    )
                })
                .collect()
        }

        fn assert_optimizer_state(expected: &ModuleOptimizer, actual: &ModuleOptimizer) {
            let expected = expected.into_bytes().unwrap().shared();
            let actual = actual.into_bytes().unwrap().shared();
            let expected_pack = burn_pack::Reader::from_bytes(expected.clone()).unwrap();
            let actual_pack = burn_pack::Reader::from_bytes(actual.clone()).unwrap();
            assert_eq!(expected_pack.metadata(), actual_pack.metadata());
            assert_eq!(expected_pack.scalars(), actual_pack.scalars());
            assert_eq!(tensor_bytes(expected), tensor_bytes(actual));
        }

        #[cfg(feature = "chunked-vocab-loss")]
        #[test]
        fn chunked_vocabulary_checkpoint_replays_updates_and_state() {
            let root = Scratch::create();
            let documents = root.0.join("documents.jsonl");
            let text = (0..7)
                .map(|index| {
                    format!(
                        "{{\"id\":\"doc-{index}\",\"text\":\"{}blue\"}}\n",
                        "red ".repeat(128 - index)
                    )
                })
                .collect::<String>();
            fs::write(&documents, text).unwrap();
            let tokenizer = Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/tokenizer.json");
            let data = prepare_data(
                &documents,
                &tokenizer,
                &root.0.join("data"),
                &PrepareOptions {
                    seed: 17,
                    window: 130,
                    source_revision: None,
                    source_license: None,
                },
            )
            .unwrap();
            let mut config = RunConfig::default();
            config.model.width = 4;
            config.model.heads = 2;
            config.model.kv_heads = 2;
            config.model.head_dim = 2;
            config.model.rotary_dim = 2;
            config.model.ffn_width = 7;
            config.model.max_positions = 130;
            config.attention = AttentionConfig::RacePaperRatio {
                semantics_version: 1,
                tables: 2,
                planes_per_table: 2,
                beta: PaperBeta::Learned {},
            };
            let options = EpochOptions {
                step: PreparedStepOptions {
                    batch_size: 2,
                    learning_rate: 0.001,
                    data_seed: 29,
                    weight_seed: 42,
                    plane_seed: 99,
                },
                accumulation_steps: 2,
                warmup_updates: 4,
            };
            let first = root.0.join("first");
            let full = root.0.join("full");
            let intermediate = root.0.join("intermediate");
            let replayed = root.0.join("replayed");
            let initial = train_prepared_epochs(&config, &data, 1, &first, options).unwrap();
            let restored = load_checkpoint(&first).unwrap();
            let (train, batcher, _) = load_training(&config, &data).unwrap();
            let batch = batcher
                .collate(&train.windows[..2], &restored.model.device())
                .unwrap();
            let (hidden, weight) = restored
                .model
                .training_vocabulary(batch.inputs.clone(), &batch.input_validity)
                .unwrap();
            assert_eq!(batch.inputs.dims(), [2, 130]);
            assert!(
                chunked_vocab_loss::try_nll(&hidden, &weight, &batch)
                    .unwrap()
                    .is_some()
            );

            let continuous = resume_prepared_epochs(&first, &data, 2, Some(&full)).unwrap();
            let partial = resume_prepared_epochs(&first, &data, 1, Some(&intermediate)).unwrap();
            let resumed = resume_prepared_epochs(&intermediate, &data, 1, Some(&replayed)).unwrap();
            assert_eq!(initial.progress.completed_epochs, 1);
            assert_eq!(resumed.initial_progress, partial.progress);
            assert_eq!(resumed.progress, continuous.progress);
            assert_eq!(resumed.progress.completed_epochs, 3);
            assert_eq!(
                serde_json::to_string(&resumed.steps).unwrap(),
                serde_json::to_string(&continuous.steps[partial.steps.len()..]).unwrap()
            );
            let full = load_checkpoint(&full).unwrap();
            let replayed = load_checkpoint(&replayed).unwrap();
            assert_eq!(
                tensor_bytes(full.model.into_record().into_bytes().unwrap()),
                tensor_bytes(replayed.model.into_record().into_bytes().unwrap())
            );
            assert_optimizer_state(&full.optimizer, &replayed.optimizer);
        }

        #[test]
        fn learned_checkpoint_resume_matches_uninterrupted_update_and_state() {
            let root = Scratch::create();
            let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures");
            let data = prepare_data(
                &fixture.join("documents.jsonl"),
                &fixture.join("tokenizer.json"),
                &root.0.join("data"),
                &PrepareOptions {
                    seed: 17,
                    window: 4,
                    source_revision: None,
                    source_license: None,
                },
            )
            .unwrap();
            let mut config = RunConfig::default();
            config.model.width = 4;
            config.model.heads = 2;
            config.model.kv_heads = 2;
            config.model.head_dim = 2;
            config.model.rotary_dim = 2;
            config.model.ffn_width = 7;
            config.model.max_positions = 8;
            config.attention = AttentionConfig::RacePaperRatio {
                semantics_version: 1,
                tables: 2,
                planes_per_table: 2,
                beta: PaperBeta::Learned {},
            };
            let options = EpochOptions {
                step: PreparedStepOptions {
                    batch_size: 8,
                    learning_rate: 0.001,
                    data_seed: 29,
                    weight_seed: 42,
                    plane_seed: 99,
                },
                accumulation_steps: 4,
                warmup_updates: 4,
            };
            let (train, batcher, tokenizer) = load_training(&config, &data).unwrap();
            let initial = expected_progress(&train, options, 0).unwrap();
            let first_epoch = expected_progress(&train, options, 1).unwrap();
            let final_epoch = expected_progress(&train, options, 2).unwrap();
            assert_eq!(
                (
                    final_epoch.optimizer_steps,
                    final_epoch.trained_supervised_count
                ),
                (4, 332)
            );
            let mut staged = init_decoder(&config, options.step).unwrap();
            let mut uninterrupted = staged.clone();
            let initial_tensors = tensor_bytes(staged.clone().into_record().into_bytes().unwrap());
            let mut staged_optimizer = AdamWConfig::new().init();
            let mut full_optimizer = AdamWConfig::new().init();
            let order =
                TrainingOrder::from_progress(&train, &initial, EpochExecutionOptions::default())
                    .unwrap();
            let restart_dir = root.0.join("restarts");
            let full = UpdateLoop {
                model: &mut uninterrupted,
                optimizer: &mut full_optimizer,
                train: &train,
                batcher: &batcher,
            }
            .complete_epochs(
                initial.clone(),
                final_epoch.clone(),
                EpochExecutionOptions {
                    restart: Some(RestartOptions {
                        directory: &restart_dir,
                        cadence: RestartCadence::Updates(NonZeroUsize::MIN),
                    }),
                    ..Default::default()
                },
                order,
                &tokenizer,
            )
            .unwrap();
            let order =
                TrainingOrder::from_progress(&train, &initial, EpochExecutionOptions::default())
                    .unwrap();
            let partial = UpdateLoop {
                model: &mut staged,
                optimizer: &mut staged_optimizer,
                train: &train,
                batcher: &batcher,
            }
            .complete_epochs(
                initial,
                first_epoch.clone(),
                EpochExecutionOptions::default(),
                order,
                &tokenizer,
            )
            .unwrap();
            let output = root.0.join("checkpoint");
            save_checkpoint(
                &output,
                &staged,
                &staged_optimizer,
                &tokenizer,
                &partial.progress,
            )
            .unwrap();
            let mut restored = load_checkpoint(&output).unwrap();
            assert_eq!(restored.progress, first_epoch);
            assert_eq!(restored.tokenizer_bytes, tokenizer);
            assert_eq!(
                tensor_bytes(staged.clone().into_record().into_bytes().unwrap()),
                tensor_bytes(restored.model.clone().into_record().into_bytes().unwrap())
            );
            assert_optimizer_state(&staged_optimizer, &restored.optimizer);

            let step_log = root.0.join("resume.jsonl");
            let order = TrainingOrder::from_progress(
                &train,
                &restored.progress,
                EpochExecutionOptions::default(),
            )
            .unwrap();
            let resumed = UpdateLoop {
                model: &mut restored.model,
                optimizer: &mut restored.optimizer,
                train: &train,
                batcher: &batcher,
            }
            .complete_epochs(
                restored.progress,
                final_epoch,
                EpochExecutionOptions {
                    step_log: Some(&step_log),
                    prefetch_batches: 2,
                    ..Default::default()
                },
                order,
                &tokenizer,
            )
            .unwrap();
            assert_eq!(resumed.progress, full.progress);
            assert!(resumed.steps.is_empty());
            let jsonl = fs::read_to_string(step_log).unwrap();
            assert!(jsonl.ends_with('\n'));
            let expected: Vec<String> = full.steps[2..]
                .iter()
                .map(|record| serde_json::to_string(record).unwrap())
                .collect();
            assert_eq!(jsonl.lines().collect::<Vec<_>>(), expected);
            assert_eq!(full.steps[2].applied_learning_rate, 0.00075);
            let final_tensors =
                tensor_bytes(uninterrupted.clone().into_record().into_bytes().unwrap());
            assert_eq!(
                final_tensors,
                tensor_bytes(restored.model.clone().into_record().into_bytes().unwrap())
            );
            let mut theta_count = 0;
            let mut plane_count = 0;
            for (initial, trained) in initial_tensors.iter().zip(&final_tensors) {
                if initial.0.ends_with(".planes") {
                    assert_eq!(initial, trained);
                    plane_count += 1;
                } else if initial.0.ends_with(".theta") {
                    assert_ne!(initial.2, trained.2);
                    theta_count += 1;
                }
            }
            assert_eq!((plane_count, theta_count), (2, 2));
            assert_optimizer_state(&full_optimizer, &restored.optimizer);
            for (step, epochs) in [(1, 2), (3, 1)] {
                let restart = restart_dir.join(format!("step-{step:010}"));
                assert!(load_checkpoint(&restart).is_err());
                let output = root.0.join(format!("resume-update-{step}"));
                let resumed = resume_prepared_epochs_with_execution(
                    &restart,
                    &data,
                    epochs,
                    Some(&output),
                    EpochExecutionOptions {
                        prefetch_batches: 2,
                        ..Default::default()
                    },
                )
                .unwrap();
                assert_eq!(resumed.initial_progress.optimizer_steps, step);
                assert_eq!(resumed.progress, full.progress);
                assert_eq!(
                    serde_json::to_string(&resumed.steps).unwrap(),
                    serde_json::to_string(&full.steps[step..]).unwrap()
                );
                let resumed = load_checkpoint(&output).unwrap();
                assert_eq!(
                    final_tensors,
                    tensor_bytes(resumed.model.into_record().into_bytes().unwrap())
                );
                assert_optimizer_state(&full_optimizer, &resumed.optimizer);
                let error = resume_prepared_epochs_with_execution(
                    &restart,
                    &data,
                    epochs,
                    None,
                    EpochExecutionOptions {
                        length_aware: true,
                        ..Default::default()
                    },
                )
                .err()
                .unwrap();
                assert!(error.to_string().contains("saved length-aware setting"));
            }
            let validation = load_prepared_split(&data, DatasetSplit::Validation).unwrap();
            check_validation_identity(&train, &validation).unwrap();
            let logits = |model: &Decoder| {
                let model = model.valid();
                let batch = batcher
                    .collate(&validation.windows, &model.device())
                    .unwrap();
                assert_eq!(batch.supervised_count, 11);
                model
                    .forward(batch.inputs, Some(&batch.input_validity), 0)
                    .unwrap()
                    .into_data()
            };
            assert_eq!(
                logits(&uninterrupted).as_bytes(),
                logits(&restored.model).as_bytes()
            );
        }

        #[test]
        fn seeded_order_replays_and_keeps_each_epoch_tail() {
            let schedule = |seed| {
                let mut order = TrainingOrder::new(5, 2, seed);
                (0..7)
                    .map(|_| {
                        let (epoch, indices) = order.next_batch();
                        (epoch, indices.to_vec())
                    })
                    .collect::<Vec<_>>()
            };
            let steps = schedule(17);
            assert_eq!(steps, schedule(17));
            assert_ne!(steps, schedule(18));
            assert_eq!(
                steps
                    .iter()
                    .map(|(epoch, indices)| (*epoch, indices.len()))
                    .collect::<Vec<_>>(),
                [(1, 2), (1, 2), (1, 1), (2, 2), (2, 2), (2, 1), (3, 2)]
            );
            for epoch in steps[..6].as_chunks::<3>().0 {
                let mut indices = epoch
                    .iter()
                    .flat_map(|(_, rows)| rows.iter().copied())
                    .collect::<Vec<_>>();
                indices.sort_unstable();
                assert_eq!(indices, [0, 1, 2, 3, 4]);
            }
        }

        #[test]
        fn group_tail_and_warmup_follow_committed_updates() {
            let mut order = TrainingOrder::new(47, 8, 29);
            let base = 0.006;
            let expected = [(1, 32, 0.002), (1, 15, 0.004), (2, 32, base), (2, 15, base)];
            for (index, (epoch, length, lr)) in expected.into_iter().enumerate() {
                let (actual_epoch, indices) = order.next_group(4);
                assert_eq!((actual_epoch, indices.len()), (epoch, length));
                assert!((warmup_lr(base, index + 1, 3) - lr).abs() < 1e-15);
            }
            assert_eq!(warmup_lr(base, 1, 0), base);
            assert_eq!(warmup_lr(base, 1, 1), base);
            assert!(
                check_learning_rate(warmup_lr(f64::from(f32::from_bits(1)), 1, usize::MAX))
                    .is_err()
            );
        }

        fn variable_length_split(
            widths: impl Iterator<Item = usize>,
            max_targets: usize,
        ) -> PreparedSplit {
            PreparedSplit {
                manifest_sha256: String::new(),
                tokenizer_sha256: String::new(),
                vocab_size: 8,
                special_ids: SpecialIds {
                    pad: 0,
                    bos: 1,
                    eos: 2,
                },
                max_targets,
                windows: widths
                    .enumerate()
                    .map(|(start, width)| PreparedWindow {
                        document_id: "fixture".into(),
                        start,
                        tokens: vec![3; width + 1],
                    })
                    .collect(),
            }
        }

        #[test]
        fn length_aware_batches_keep_planned_groups_and_tail() {
            let train = variable_length_split(1..6, 8);
            let batcher = TokenBatcher {
                width: train.max_targets,
                vocab_size: train.vocab_size,
                pad_id: train.special_ids.pad,
                input_mode: InputMode::Paired,
            };
            let mut planned = TrainingOrder::new(train.windows.len(), 2, 29);
            let batches = OrderedBatches {
                order: TrainingOrder::new(train.windows.len(), 2, 29),
                train: &train,
                batcher: &batcher,
                device: Device::flex().autodiff(),
                accumulation_steps: 2,
                updates_remaining: 4,
                batches_in_update: 0,
                length_aware: true,
                fingerprint_order: false,
                order_fingerprint: None,
            };
            let mut actual = batches.map(Result::unwrap);
            for _ in 0..4 {
                let (epoch, indices) = planned.next_group(2);
                let mut expected = indices.chunks(2).peekable();
                while let Some(indices) = expected.next() {
                    let batch = actual.next().unwrap();
                    assert_eq!(batch.epoch, epoch);
                    assert_eq!(
                        batch
                            .windows
                            .iter()
                            .map(|row| row.start)
                            .collect::<Vec<_>>(),
                        indices
                    );
                    let width = indices
                        .iter()
                        .map(|&index| train.windows[index].tokens.len() - 1)
                        .max()
                        .unwrap();
                    assert_eq!(batch.tokens.inputs.dims(), [indices.len(), width]);
                    assert_eq!(batch.completes_update, expected.peek().is_none());
                    assert_eq!(batch.completes_epoch, indices.len() == 1);
                }
            }
            assert!(actual.next().is_none());
        }

        #[test]
        fn length_buckets_reduce_padding_and_replay_a_committed_group() {
            let train = variable_length_split(
                (0usize..25).map(|index| if index.is_multiple_of(2) { 8 } else { 1 }),
                8,
            );
            let options = EpochOptions {
                step: PreparedStepOptions {
                    batch_size: 2,
                    learning_rate: 0.001,
                    data_seed: 29,
                    weight_seed: 42,
                    plane_seed: 99,
                },
                accumulation_steps: 2,
                warmup_updates: 4,
            };
            let initial = expected_progress(&train, options, 0).unwrap();
            let execution = EpochExecutionOptions {
                length_aware: true,
                length_bucket_size: NonZeroUsize::new(8),
                ..Default::default()
            };
            let baseline =
                TrainingOrder::from_progress(&train, &initial, EpochExecutionOptions::default())
                    .unwrap();
            let mut bucketed = TrainingOrder::from_progress(&train, &initial, execution).unwrap();
            let pairs = |index: usize| train.windows[index].tokens.len() - 1;
            let padding = |order: &TrainingOrder<'_>| {
                order
                    .indices
                    .chunks(2)
                    .map(|batch| {
                        let lengths = batch.iter().copied().map(pairs);
                        lengths.clone().max().unwrap() * batch.len() - lengths.sum::<usize>()
                    })
                    .sum::<usize>()
            };
            assert!(padding(&bucketed) < padding(&baseline));
            for epoch in 1..=2 {
                let mut covered = Vec::new();
                for batch in 0..13 {
                    let (actual_epoch, rows) = bucketed.next_batch();
                    assert_eq!(
                        (actual_epoch, rows.len()),
                        (epoch, if batch == 12 { 1 } else { 2 })
                    );
                    covered.extend_from_slice(rows);
                }
                covered.sort_unstable();
                assert_eq!(covered, (0..25).collect::<Vec<_>>());
            }

            let (_, rows) = bucketed.next_group(options.accumulation_steps);
            let tokens = rows.iter().copied().map(pairs).sum::<usize>();
            let mut progress = expected_progress(&train, options, 2).unwrap();
            progress.optimizer_steps += 1;
            progress.schedule_step += 1;
            progress.trained_windows += 4;
            progress.trained_input_count += tokens;
            progress.trained_supervised_count += tokens;
            progress.trained_microbatches += 2;
            let cursor = RestartCursor {
                windows_in_epoch: 4,
                epoch_order_sha256: bucketed.fingerprint(),
                length_aware: true,
                length_bucket_size: execution.length_bucket_size,
            };
            let mut resumed =
                verify_resume_order(&train, &progress, Some(cursor), execution).unwrap();
            for _ in 0..7 {
                assert_eq!(
                    resumed.next_group(options.accumulation_steps),
                    bucketed.next_group(options.accumulation_steps)
                );
            }
            assert!(
                verify_resume_order(
                    &train,
                    &progress,
                    Some(cursor),
                    EpochExecutionOptions {
                        length_bucket_size: NonZeroUsize::new(4),
                        ..execution
                    }
                )
                .is_err()
            );
            assert!(
                TrainingOrder::from_progress(
                    &train,
                    &initial,
                    EpochExecutionOptions {
                        length_aware: false,
                        ..execution
                    }
                )
                .is_err()
            );
            assert!(
                TrainingOrder::from_progress(
                    &train,
                    &initial,
                    EpochExecutionOptions {
                        length_bucket_size: NonZeroUsize::new(3),
                        ..execution
                    }
                )
                .is_err()
            );
        }

        #[test]
        fn hourly_restart_waits_for_elapsed_interval() {
            let hourly = RestartCadence::Seconds(NonZeroU64::new(3600).unwrap());
            assert!(!hourly.is_due(1, || Duration::from_secs(3599)));
            assert!(hourly.is_due(2, || Duration::from_secs(3600)));
            assert!(hourly.is_due(3, || Duration::from_secs(7200)));
            assert!(!hourly.is_due(4, || Duration::ZERO));
        }

        #[test]
        fn validation_identity_covers_provenance_and_batch_geometry() {
            let split = || PreparedSplit {
                manifest_sha256: "manifest".into(),
                tokenizer_sha256: "tokenizer".into(),
                vocab_size: 8,
                special_ids: SpecialIds {
                    pad: 0,
                    bos: 1,
                    eos: 2,
                },
                max_targets: 4,
                windows: Vec::new(),
            };
            let train = split();
            assert!(check_validation_identity(&train, &split()).is_ok());
            for validation in [
                PreparedSplit {
                    manifest_sha256: "other".into(),
                    ..split()
                },
                PreparedSplit {
                    tokenizer_sha256: "other".into(),
                    ..split()
                },
                PreparedSplit {
                    vocab_size: 9,
                    ..split()
                },
                PreparedSplit {
                    max_targets: 5,
                    ..split()
                },
            ] {
                assert!(check_validation_identity(&train, &validation).is_err());
            }
        }
    }
}

#[cfg(feature = "autodiff")]
pub use step::{
    EpochExecutionOptions, EpochReport, GroupMetrics, PreparedMeasurementOptions,
    PreparedMeasurementReport, PreparedSmokeOptions, PreparedSmokeReport, PreparedStepOptions,
    PreparedStepReport, RestartCadence, RestartOptions, SelectedWindow, SmokeMicrobatch, SmokeStep,
    StepMetrics, resume_prepared_epochs, resume_prepared_epochs_with_execution, train_group,
    train_prepared_epochs, train_prepared_epochs_with_execution, train_prepared_measured,
    train_prepared_smoke, train_prepared_step, train_step,
};
#[cfg(feature = "tinystories-trial")]
pub use step::{
    TrialOptimizer, TrialOptions, TrialReport, TrialRoute, WorkerWait, run_tinystories_trial,
};

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Device;

    use crate::batch::{InputMode, TokenBatcher};

    #[test]
    fn next_token_nll_scores_eos_and_excludes_masked_sentinels_and_terminal_input() {
        let device = Device::flex();
        #[cfg(feature = "autodiff")]
        let device = device.autodiff();
        let mut batch = TokenBatcher {
            width: 4,
            vocab_size: 3,
            pad_id: 0,
            input_mode: InputMode::IncludeTerminal,
        }
        .collate(&[[1, 1, 2]], &device)
        .unwrap();
        assert_eq!((batch.input_count, batch.supervised_count), (3, 2));
        batch.targets = Tensor::from_data([[1, 2, i32::MIN, i32::MAX]], &device);
        let logits = Tensor::from_data(
            [[
                [0.0f32, 2.0f32.ln(), 0.0],
                [0.0, 0.0, 3.0f32.ln()],
                [f32::NAN, f32::NAN, f32::INFINITY],
                [f32::NEG_INFINITY, f32::NAN, f32::NAN],
            ]],
            &device,
        );
        #[cfg(feature = "autodiff")]
        let logits = logits.require_grad();
        let nll = next_token_nll(logits.clone(), &batch).unwrap();
        let expected = (10.0f32 / 3.0).ln();
        assert_eq!(nll.supervised_count, 2);
        assert!((nll.sum.into_scalar::<f32>() - expected).abs() < 1e-6);
        assert!((nll.mean.clone().into_scalar::<f32>() - expected / 2.0).abs() < 1e-6);

        #[cfg(feature = "autodiff")]
        {
            let gradients = nll.mean.backward();
            let grad = logits
                .grad(&gradients)
                .unwrap()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            let expected = [0.125, -0.25, 0.125, 0.1, 0.1, -0.2];
            for (actual, expected) in grad[..6].iter().zip(expected) {
                assert!((actual - expected).abs() < 1e-6);
            }
            assert_eq!(grad[6..], [0.0; 6]);
        }
    }

    #[test]
    fn next_token_nll_keeps_dense_extreme_logits_stable() {
        let device = Device::flex();
        #[cfg(feature = "autodiff")]
        let device = device.autodiff();
        let batch = TokenBatcher {
            width: 1,
            vocab_size: 3,
            pad_id: 0,
            input_mode: InputMode::Paired,
        }
        .collate(&[[2, 1], [2, 1]], &device)
        .unwrap();
        let logits = Tensor::from_data([[[1e20f32, 1e20, -1e20]], [[0.0, -1000.0, 0.0]]], &device);
        #[cfg(feature = "autodiff")]
        let logits = logits.require_grad();
        let nll = next_token_nll(logits.clone(), &batch).unwrap();
        let expected_mean = 500.0 + std::f32::consts::LN_2;
        assert_eq!(nll.supervised_count, 2);
        assert!((nll.sum.into_scalar::<f32>() - 2.0 * expected_mean).abs() < 1e-4);
        assert!((nll.mean.clone().into_scalar::<f32>() - expected_mean).abs() < 1e-4);

        #[cfg(feature = "autodiff")]
        {
            let gradients = nll.mean.backward();
            let grad = logits
                .grad(&gradients)
                .unwrap()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            assert_eq!(grad, [0.25, -0.25, 0.0, 0.25, -0.5, 0.25]);
        }
    }

    #[test]
    fn next_token_nll_propagates_supervised_nonfinite_losses() {
        let device = Device::flex();
        let batch = TokenBatcher {
            width: 1,
            vocab_size: 3,
            pad_id: 0,
            input_mode: InputMode::Paired,
        }
        .collate(&[[2, 1]], &device)
        .unwrap();
        let loss = |row| {
            let logits = Tensor::from_data([[row]], &device);
            next_token_nll(logits, &batch)
                .unwrap()
                .sum
                .into_scalar::<f32>()
        };
        assert_eq!(loss([0.0, f32::NEG_INFINITY, 0.0]), f32::INFINITY);
        for row in [
            [f32::NAN, 0.0, 0.0],
            [f32::INFINITY, 0.0, 0.0],
            [f32::NEG_INFINITY; 3],
        ] {
            assert!(loss(row).is_nan());
        }
    }

    #[cfg(feature = "autodiff")]
    mod update {
        use super::*;
        use crate::{
            config::{AttentionConfig, ModelConfig, PaperBeta, RunConfig},
            model::Decoder,
            training::step::group_gradients,
        };
        use burn::{
            module::{Module, ModuleVisitor, Param, ParamId},
            optim::{AdamWConfig, GradientsParams},
        };

        const EXACT: AttentionConfig = AttentionConfig::Exact {};
        const PAPER: AttentionConfig = AttentionConfig::RacePaperRatio {
            semantics_version: 1,
            tables: 2,
            planes_per_table: 2,
            beta: PaperBeta::Fixed {},
        };
        const LEARNED: AttentionConfig = AttentionConfig::RacePaperRatio {
            semantics_version: 1,
            tables: 2,
            planes_per_table: 2,
            beta: PaperBeta::Learned {},
        };

        const BATCHER: TokenBatcher = TokenBatcher {
            width: 4,
            vocab_size: 8,
            pad_id: 0,
            input_mode: InputMode::Paired,
        };

        const ROWS: [&[u32]; 2] = [&[1, 3, 4, 2], &[1, 5, 3, 4, 2]];

        fn fixture(profile: AttentionConfig) -> (Decoder, TokenBatch) {
            let device = Device::flex().autodiff();
            let mut config = RunConfig {
                model: ModelConfig {
                    width: 4,
                    heads: 2,
                    kv_heads: 2,
                    head_dim: 2,
                    layers: 2,
                    ffn_width: 7,
                    vocab_size: 8,
                    max_positions: 8,
                    rotary_dim: 2,
                    rotary_base: 10_000.0,
                },
                attention: profile,
                ..RunConfig::default()
            };
            if profile == EXACT {
                config.execution.reference_budget_bytes = None;
            }
            let decoder = Decoder::init(&config, &device, 123, 456).unwrap();
            let batch = BATCHER.collate(&ROWS, &device).unwrap();
            (decoder, batch)
        }

        #[derive(Debug, PartialEq)]
        struct ParameterState {
            id: ParamId,
            trainable: bool,
            rank: usize,
            bits: Vec<u32>,
        }

        #[derive(Default)]
        struct Parameters(Vec<ParameterState>);

        impl ModuleVisitor for Parameters {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                let data = param.val().into_data().try_to_vec::<f32>().unwrap();
                self.0.push(ParameterState {
                    id: param.id,
                    trainable: param.is_require_grad(),
                    rank: D,
                    bits: data.into_iter().map(f32::to_bits).collect(),
                });
            }
        }

        fn parameters(model: &Decoder) -> Vec<ParameterState> {
            let mut parameters = Parameters::default();
            model.visit(&mut parameters);
            parameters.0
        }

        fn parameter_gradient(grads: &GradientsParams, param: &ParameterState) -> Option<Vec<f32>> {
            let grad = match param.rank {
                1 => grads.get::<1>(param.id),
                2 => grads.get::<2>(param.id).map(|t| t.reshape([-1])),
                3 => grads.get::<3>(param.id).map(|t| t.reshape([-1])),
                _ => panic!("unexpected parameter rank"),
            };
            grad.map(|g| g.into_data().try_to_vec::<f32>().unwrap())
        }

        #[test]
        fn uneven_microbatch_gradients_and_two_adamw_updates_match_one_batch() {
            for profile in [EXACT, LEARNED] {
                let (mut grouped, joined) = fixture(profile);
                let device = grouped.device();
                let batches = ROWS.map(|row| BATCHER.collate(&[row], &device).unwrap());
                assert_eq!(
                    batches.each_ref().map(|batch| batch.supervised_count),
                    [3, 4]
                );
                let state = parameters(&grouped);
                let mut single = grouped.clone();
                let (split_grads, split) = group_gradients(&grouped, &batches).unwrap();
                let (full_grads, full) =
                    group_gradients(&single, std::slice::from_ref(&joined)).unwrap();
                assert_eq!(split.metrics.supervised_count, 7);
                assert_eq!(split_grads.len(), full_grads.len());
                assert!((split.metrics.mean_nll - full.metrics.mean_nll).abs() < 2e-6);
                for param in &state {
                    let actual = parameter_gradient(&split_grads, param);
                    let expected = parameter_gradient(&full_grads, param);
                    if param.trainable {
                        let (actual, expected) = (actual.unwrap(), expected.unwrap());
                        assert_eq!(actual.len(), expected.len());
                        for (actual, expected) in actual.into_iter().zip(expected) {
                            assert!(
                                (actual - expected).abs() < 2e-6 + 2e-5 * expected.abs(),
                                "{profile:?}, {}: {actual} vs {expected}",
                                param.id
                            );
                        }
                    } else {
                        assert!(actual.is_none() && expected.is_none());
                    }
                }

                let mut grouped_optimizer = AdamWConfig::new().init();
                let mut single_optimizer = AdamWConfig::new().init();
                for lr in [0.0005, 0.001] {
                    let group =
                        train_group(&mut grouped, &mut grouped_optimizer, &batches, lr).unwrap();
                    let full = train_step(&mut single, &mut single_optimizer, &joined, lr).unwrap();
                    assert_eq!(
                        group
                            .microbatches
                            .iter()
                            .map(|m| m.supervised_count)
                            .collect::<Vec<_>>(),
                        [3, 4]
                    );
                    assert!((group.metrics.mean_nll - full.mean_nll).abs() < 2e-6);
                    assert_eq!(
                        grouped_optimizer.to_record().len(),
                        single_optimizer.to_record().len()
                    );
                    for (before, (actual, expected)) in state
                        .iter()
                        .zip(parameters(&grouped).into_iter().zip(parameters(&single)))
                    {
                        if before.trainable {
                            for (actual, expected) in actual.bits.into_iter().zip(expected.bits) {
                                assert!(
                                    (f32::from_bits(actual) - f32::from_bits(expected)).abs()
                                        < 3e-6,
                                    "{profile:?}, {}",
                                    before.id
                                );
                            }
                        } else {
                            assert_eq!(actual.bits, before.bits);
                            assert_eq!(expected.bits, before.bits);
                        }
                    }
                }
            }
        }

        #[test]
        fn rejected_later_microbatch_leaves_existing_adamw_state_and_weights_intact() {
            let (mut model, joined) = fixture(PAPER);
            let device = model.device();
            let mut batches = ROWS.map(|row| BATCHER.collate(&[row], &device).unwrap());
            let mut optimizer = AdamWConfig::new().init();
            train_step(&mut model, &mut optimizer, &joined, 0.001).unwrap();
            let mut control = model.clone();
            let mut control_optimizer = optimizer.clone();
            let before = parameters(&model);
            batches[1].supervised_count = 3;
            assert!(matches!(
                train_group(&mut model, &mut optimizer, &batches, 0.001),
                Err(TrainingError::SupervisedCountMismatch)
            ));
            assert_eq!(parameters(&model), before);
            train_step(&mut model, &mut optimizer, &joined, 0.001).unwrap();
            train_step(&mut control, &mut control_optimizer, &joined, 0.001).unwrap();
            assert_eq!(parameters(&model), parameters(&control));
        }

        #[test]
        fn adamw_updates_common_weights_and_learned_theta_with_frozen_planes() {
            for profile in [EXACT, PAPER, LEARNED] {
                let (mut model, batch) = fixture(profile);
                let before = parameters(&model);
                let logits = model
                    .forward(batch.inputs.clone(), Some(&batch.input_validity), 0)
                    .unwrap();
                let grads = GradientsParams::from_grads(
                    next_token_nll(logits, &batch).unwrap().mean.backward(),
                    &model,
                );
                for param in &before {
                    let grad = parameter_gradient(&grads, param);
                    if param.trainable {
                        let values = grad.unwrap();
                        assert!(
                            values.iter().all(|x| x.is_finite()),
                            "{profile:?}, {}",
                            param.id
                        );
                        assert!(
                            values.iter().any(|&x| x != 0.0),
                            "{profile:?}, {}",
                            param.id
                        );
                    } else {
                        assert!(grad.is_none(), "{profile:?}, {}", param.id);
                    }
                }

                // Exclude decoupled weight decay so parameter changes prove a gradient update.
                let mut optimizer = AdamWConfig::new().with_weight_decay(0.0).init();
                let metrics = train_step(&mut model, &mut optimizer, &batch, 0.001).unwrap();
                assert!(metrics.mean_nll.is_finite() && metrics.mean_nll > 0.0);
                assert_eq!(metrics.supervised_count, 7);
                assert_eq!(metrics.gradient_tensors, grads.len());
                assert!(!optimizer.to_record().is_empty());
                let after = parameters(&model);
                assert_eq!(before.len(), after.len());
                let mut planes = 0;
                let mut thetas = 0;
                for (before, after) in before.iter().zip(&after) {
                    assert_eq!(before.id, after.id);
                    if before.trainable {
                        assert_ne!(before.bits, after.bits, "{profile:?}, {}", before.id);
                        thetas += usize::from(before.rank == 1 && before.bits.len() == 1);
                    } else {
                        assert_eq!(before.bits, after.bits);
                        assert_eq!(after.rank, 3);
                        planes += 1;
                    }
                }
                assert_eq!(planes, if profile == EXACT { 0 } else { 2 });
                assert_eq!(thetas, if profile == LEARNED { 2 } else { 0 });
            }
        }

        #[test]
        fn rejects_untracked_and_inconsistent_batches_without_optimizer_mutation() {
            let (mut model, mut batch) = fixture(EXACT);
            let before = parameters(&model);
            let mut optimizer = AdamWConfig::new().init();
            for lr in [0.0, -1.0, f64::NAN, f64::MAX, f64::MIN_POSITIVE] {
                assert!(matches!(
                    train_step(&mut model, &mut optimizer, &batch, lr),
                    Err(TrainingError::InvalidLearningRate)
                ));
            }
            batch.supervised_count = 0;
            assert!(matches!(
                train_step(&mut model, &mut optimizer, &batch, 0.001),
                Err(TrainingError::NoSupervisedTargets)
            ));
            batch.supervised_count = 6;
            assert!(matches!(
                train_step(&mut model, &mut optimizer, &batch, 0.001),
                Err(TrainingError::SupervisedCountMismatch)
            ));
            batch.supervised_count = 7;
            let original = batch.input_validity.clone();
            batch.input_validity =
                Tensor::from_data([[false, true, true, false], [true; 4]], &model.device());
            assert!(matches!(
                train_step(&mut model, &mut optimizer, &batch, 0.001),
                Err(TrainingError::TargetWithoutInput)
            ));
            batch.input_validity = original;
            assert_eq!(parameters(&model), before);
            assert!(optimizer.to_record().is_empty());

            let mut frozen = model.no_grad();
            let before = parameters(&frozen);
            assert!(frozen.device().is_autodiff());
            assert!(matches!(
                train_step(&mut frozen, &mut optimizer, &batch, 0.001),
                Err(TrainingError::MissingGradients)
            ));
            assert_eq!(parameters(&frozen), before);
            assert!(optimizer.to_record().is_empty());
        }
    }
}
