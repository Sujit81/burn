//! Supervised next-token objective and Flex training.

use burn::tensor::{Bool, DType, Int, Tensor, activation::log_softmax};
use std::fmt;

use crate::{batch::TokenBatch, model::ModelError};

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
    let targets = &batch.targets;
    let valid = &batch.target_validity;
    if logits.rank() != 3
        || targets.rank() != 2
        || valid.rank() != 2
        || logits.dtype() != DType::F32
        || !matches!(targets.dtype(), DType::I32 | DType::I64)
        || !valid.dtype().is_bool()
        || logits.device() != targets.device()
        || logits.device() != valid.device()
    {
        return Err(TrainingError::InvalidNllInputs);
    }
    let [rows, time, vocab] = logits.dims();
    if vocab == 0
        || targets.dims() != [rows, time]
        || valid.dims() != [rows, time]
        || rows
            .checked_mul(time)
            .is_none_or(|positions| count > positions)
    {
        return Err(TrainingError::InvalidNllInputs);
    }

    let ignored = valid.clone().bool_not();
    let ignored_rows: Tensor<3, Bool> = ignored.clone().unsqueeze_dim(2);
    // Replace both masked payloads before operations that can fail or propagate NaNs.
    let safe_targets: Tensor<3, Int> = targets
        .clone()
        .mask_fill(ignored.clone(), 0)
        .unsqueeze_dim(2);
    let logits = logits.mask_fill(ignored_rows, 0.0);
    let picked = log_softmax(logits, 2)
        .gather(2, safe_targets)
        .squeeze_dim::<2>(2);
    let sum = picked.neg().mask_fill(ignored, 0.0).sum();
    let mean = sum.clone().div_scalar(count as f32);
    Ok(NextTokenNll {
        sum,
        supervised_count: count,
        mean,
    })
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
    use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
    use std::{error::Error, path::Path};

    use crate::{
        batch::{InputMode, TokenBatcher},
        checkpoint::{
            EpochOptions, EpochProgress, VERSION, default_optimizer_config, load_checkpoint,
            save_checkpoint,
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
        let logits = model
            .forward(batch.inputs.clone(), Some(&batch.input_validity), 0)
            .map_err(|error| TrainingError::Model(Box::new(error)))?;
        let nll = next_token_nll(logits, batch)?;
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
            0,
            0,
            options.updates,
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
            optimizer_steps: run.steps.len(),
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
        pub steps: Vec<SmokeStep>,
    }

    /// Train from the configured seeds and save a new completed-epoch checkpoint.
    pub fn train_prepared_epochs(
        config: &RunConfig,
        data: &Path,
        epochs: usize,
        save: &Path,
        options: EpochOptions,
    ) -> Result<EpochReport, Box<dyn Error>> {
        let (train, batcher, tokenizer) = load_training(config, data)?;
        let initial = expected_progress(&train, options, 0)?;
        let target = advance_progress(&train, &initial, epochs)?;
        let mut model = init_decoder(config, options.step)?;
        let mut optimizer = AdamWConfig::new().init();
        let report = UpdateLoop {
            model: &mut model,
            optimizer: &mut optimizer,
            train: &train,
            batcher: &batcher,
        }
        .complete_epochs(initial, target)?;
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
        let mut state = load_checkpoint(checkpoint)?;
        let (train, batcher, tokenizer) = load_training(state.model.run_config(), data)?;
        if state.tokenizer_bytes != tokenizer
            || state.progress.manifest_sha256 != train.manifest_sha256
        {
            return Err(
                "checkpoint training dataset or tokenizer identity differs from the verified data"
                    .into(),
            );
        }
        let expected = expected_progress(
            &train,
            state.progress.options,
            state.progress.completed_epochs,
        )?;
        if state.progress != expected {
            return Err("checkpoint counters or policy do not describe a completed epoch of the verified dataset".into());
        }
        let target = advance_progress(&train, &state.progress, epochs)?;
        let report = UpdateLoop {
            model: &mut state.model,
            optimizer: &mut state.optimizer,
            train: &train,
            batcher: &batcher,
        }
        .complete_epochs(state.progress, target)?;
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
        windows: usize,
        input_count: usize,
        supervised_count: usize,
        microbatches: usize,
        steps: Vec<SmokeStep>,
    }

    struct UpdateLoop<'a> {
        model: &'a mut Decoder,
        optimizer: &'a mut ModuleOptimizer,
        train: &'a PreparedSplit,
        batcher: &'a TokenBatcher,
    }

    impl UpdateLoop<'_> {
        fn complete_epochs(
            mut self,
            initial: EpochProgress,
            progress: EpochProgress,
        ) -> Result<EpochReport, Box<dyn Error>> {
            let run = self.run(
                initial.options,
                initial.completed_epochs,
                initial.optimizer_steps,
                progress.optimizer_steps - initial.optimizer_steps,
            )?;
            if run.steps.last().map(|step| step.epoch) != Some(progress.completed_epochs)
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
            completed_epochs: usize,
            completed_steps: usize,
            updates: usize,
        ) -> Result<UpdateReport, Box<dyn Error>> {
            let step_options = options.step;
            let mut report = UpdateReport::default();
            report
                .steps
                .try_reserve_exact(updates)
                .map_err(|error| format!("cannot reserve the optimizer step report: {error}"))?;
            let end = add_count(completed_steps, updates)?;
            if end > i32::MAX as usize {
                return Err("training plan exceeds the AdamW update range".into());
            }
            let mut order = TrainingOrder::new(
                self.train.windows.len(),
                step_options.batch_size,
                step_options.data_seed,
            );
            order.replay_completed_epochs(completed_epochs);
            for step in completed_steps + 1..=end {
                let (epoch, indices) = order.next_group(options.accumulation_steps);
                let windows = select_windows(self.train, indices);
                let chunks = windows.chunks(step_options.batch_size);
                let batches = self.collate_windows(&windows, step_options.batch_size)?;
                let input_count = batches
                    .iter()
                    .try_fold(0usize, |count, batch| add_count(count, batch.input_count))?;
                let applied_learning_rate =
                    warmup_lr(step_options.learning_rate, step, options.warmup_updates);
                let GroupMetrics {
                    metrics,
                    microbatches,
                } = train_group(self.model, self.optimizer, &batches, applied_learning_rate)?;
                let microbatch_count = microbatches.len();
                report.windows = add_count(report.windows, windows.len())?;
                report.microbatches = add_count(report.microbatches, microbatch_count)?;
                report.input_count = add_count(report.input_count, input_count)?;
                report.supervised_count =
                    add_count(report.supervised_count, metrics.supervised_count)?;
                report.steps.push(SmokeStep {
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
                });
            }
            Ok(report)
        }

        fn collate_windows(
            &self,
            windows: &[&PreparedWindow],
            batch_size: usize,
        ) -> Result<Vec<TokenBatch>, crate::batch::BatchError> {
            let device = self.model.device();
            windows
                .chunks(batch_size)
                .map(|rows| self.batcher.collate(rows, &device))
                .collect()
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

    struct TrainingOrder {
        rng: StdRng,
        indices: Vec<usize>,
        batch_size: usize,
        offset: usize,
        epoch: usize,
    }

    impl TrainingOrder {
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
            }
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
            let full = UpdateLoop {
                model: &mut uninterrupted,
                optimizer: &mut full_optimizer,
                train: &train,
                batcher: &batcher,
            }
            .complete_epochs(initial.clone(), final_epoch.clone())
            .unwrap();
            let partial = UpdateLoop {
                model: &mut staged,
                optimizer: &mut staged_optimizer,
                train: &train,
                batcher: &batcher,
            }
            .complete_epochs(initial, first_epoch.clone())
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

            let resumed = UpdateLoop {
                model: &mut restored.model,
                optimizer: &mut restored.optimizer,
                train: &train,
                batcher: &batcher,
            }
            .complete_epochs(restored.progress, final_epoch)
            .unwrap();
            assert_eq!(resumed.progress, full.progress);
            assert_eq!(
                serde_json::to_value(&resumed.steps).unwrap(),
                serde_json::to_value(&full.steps[2..]).unwrap()
            );
            assert_eq!(resumed.steps[0].applied_learning_rate, 0.00075);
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
    EpochReport, GroupMetrics, PreparedMeasurementOptions, PreparedMeasurementReport,
    PreparedSmokeOptions, PreparedSmokeReport, PreparedStepOptions, PreparedStepReport,
    SelectedWindow, SmokeMicrobatch, SmokeStep, StepMetrics, resume_prepared_epochs, train_group,
    train_prepared_epochs, train_prepared_measured, train_prepared_smoke, train_prepared_step,
    train_step,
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
