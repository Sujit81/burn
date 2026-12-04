//! Supervised next-token objective and one-step Flex training.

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
        optim::{AdamWConfig, GradientsParams, ModuleOptimizer},
        serde::Serialize,
        tensor::Device,
    };
    use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
    use std::{error::Error, path::Path};

    use crate::{
        batch::{InputMode, TokenBatcher},
        config::RunConfig,
        data::{DatasetSplit, load_prepared_split},
        model::Decoder,
    };

    /// Metrics observed before a successful optimizer update.
    #[derive(Debug, Serialize)]
    #[serde(crate = "burn::serde")]
    pub struct StepMetrics {
        /// Sum of valid target negative log-likelihoods.
        pub nll_sum: f32,
        /// Number of supervised positions scored.
        pub supervised_count: usize,
        /// Mean negative log-likelihood over the supervised positions.
        pub mean_nll: f32,
        /// Number of finite parameter gradient tensors supplied to the optimizer.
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
        let lr_fp32 = learning_rate as f32;
        if !lr_fp32.is_finite() || lr_fp32 <= 0.0 {
            return Err(TrainingError::InvalidLearningRate);
        }
        if batch.supervised_count == 0 {
            return Err(TrainingError::NoSupervisedTargets);
        }
        if !model.device().is_autodiff() {
            return Err(TrainingError::AutodiffRequired);
        }

        let logits = model
            .forward(batch.inputs.clone(), Some(&batch.input_validity), 0)
            .map_err(|error| TrainingError::Model(Box::new(error)))?;
        let nll = next_token_nll(logits, batch)?;
        if !nll.mean.is_tracked() {
            return Err(TrainingError::MissingGradients);
        }
        let grads = GradientsParams::from_grads(nll.mean.backward(), model);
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

        let gradient_tensors = grads.len();
        *model = optimizer.step(learning_rate, model.clone(), grads);
        Ok(StepMetrics {
            nll_sum,
            supervised_count: nll.supervised_count,
            mean_nll,
            gradient_tensors,
        })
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
    #[derive(Clone, Copy, Serialize)]
    #[serde(crate = "burn::serde")]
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
        config.validate()?;
        let split = load_prepared_split(data, DatasetSplit::Train)?;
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
        if options.batch_size == 0 || options.batch_size > split.windows.len() {
            return Err(format!(
                "batch size {} must be in 1..={} for the verified train split",
                options.batch_size,
                split.windows.len()
            )
            .into());
        }
        let mut order: Vec<_> = (0..split.windows.len()).collect();
        order.shuffle(&mut StdRng::seed_from_u64(options.data_seed));
        let windows: Vec<_> = order[..options.batch_size]
            .iter()
            .map(|&index| &split.windows[index])
            .collect();
        let device = Device::flex().autodiff();
        let batch = TokenBatcher {
            width: split.max_targets,
            vocab_size: config.model.vocab_size,
            pad_id: split.special_ids.pad,
            input_mode: InputMode::Paired,
        }
        .collate(&windows, &device)?;
        let mut model = Decoder::init(config, &device, options.weight_seed, options.plane_seed)?;
        let mut optimizer = AdamWConfig::new().init();
        let metrics = train_step(&mut model, &mut optimizer, &batch, options.learning_rate)?;
        Ok(PreparedStepReport {
            config: config.clone(),
            manifest_sha256: split.manifest_sha256,
            tokenizer_sha256: split.tokenizer_sha256,
            options,
            selected_windows: windows
                .iter()
                .map(|row| SelectedWindow {
                    document_id: row.document_id.clone(),
                    start: row.start,
                })
                .collect(),
            window_width: split.max_targets,
            input_count: batch.input_count,
            optimizer_steps: 1,
            metrics,
        })
    }
}

#[cfg(feature = "autodiff")]
pub use step::{
    PreparedStepOptions, PreparedStepReport, SelectedWindow, StepMetrics, train_prepared_step,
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
            let batch = TokenBatcher {
                width: 4,
                vocab_size: 8,
                pad_id: 0,
                input_mode: InputMode::Paired,
            }
            .collate(&[&[1, 3, 4, 2][..], &[1, 5, 3, 4, 2]], &device)
            .unwrap();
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
                    let grad = match param.rank {
                        1 => grads.get::<1>(param.id).map(|t| t.reshape([-1])),
                        2 => grads.get::<2>(param.id).map(|t| t.reshape([-1])),
                        3 => grads.get::<3>(param.id).map(|t| t.reshape([-1])),
                        _ => panic!("unexpected parameter rank"),
                    };
                    if param.trainable {
                        let values = grad.unwrap().into_data().try_to_vec::<f32>().unwrap();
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
