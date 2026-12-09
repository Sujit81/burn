use burn_core as burn;
use burn_core::tensor::IndexingUpdateOp;

use alloc::string::ToString;
use alloc::vec;
use alloc::vec::Vec;
use burn::module::{Content, DisplaySettings, ModuleDisplay};
use burn::tensor::activation::{log_softmax, softmax};
use burn::tensor::{Bool, Device, Int, Tensor, assert_shape, s};
use burn::{config::Config, module::Module};

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use num_traits::Float;

/// Configuration to create a [Cross-entropy loss](CrossEntropyLoss) using the [init function](CrossEntropyLossConfig::init).
#[derive(Config, Debug)]
pub struct CrossEntropyLossConfig {
    /// Create padded cross entropy.
    ///
    /// Prevents pad tokens from impacting loss calculation.
    ///
    /// An entirely padded batch returns NaN, since the mean has no valid samples.
    pub pad_tokens: Option<Vec<usize>>,
    /// Create weighted cross-entropy.
    ///
    /// The loss of a specific sample will simply be given by: weight * log(p(x)) * 1,
    ///
    /// # Pre-conditions
    ///   - The order of the weight vector should correspond to the label integer assignment.
    ///   - Targets assigned negative Int's will not be allowed.
    pub weights: Option<Vec<f32>>,

    /// Create cross-entropy with label smoothing.
    ///
    /// Hard labels {0, 1} will be changed to y_smoothed = y(1 - a) + a / nr_classes.
    /// Alpha = 0 would be the same as default.
    pub smoothing: Option<f32>,

    /// Create cross-entropy with probabilities as input instead of logits.
    ///
    #[config(default = true)]
    pub logits: bool,
}

impl CrossEntropyLossConfig {
    /// Initialize [Cross-entropy loss](CrossEntropyLoss).
    pub fn init(&self, device: &Device) -> CrossEntropyLoss {
        self.assertions();
        CrossEntropyLoss {
            pad_tokens: self.pad_tokens.clone(),
            weights: self
                .weights
                .as_ref()
                .map(|e| Tensor::<1>::from_floats(e.as_slice(), device)),
            smoothing: self.smoothing,
            logits: self.logits,
        }
    }

    fn assertions(&self) {
        if let Some(alpha) = self.smoothing {
            assert!(
                (0.0..=1.).contains(&alpha),
                "Alpha of Cross-entropy loss with smoothed labels should be in interval [0, 1]. Got {alpha}"
            );
        };
        if let Some(weights) = self.weights.as_ref() {
            assert!(
                weights.iter().all(|e| e > &0.),
                "Weights of cross-entropy have to be positive."
            );
        }
    }
}

/// Calculate the cross entropy loss from the input logits and the targets.
///
/// Should be created using [CrossEntropyLossConfig]
#[derive(Module, Debug)]
#[module(custom_display)]
pub struct CrossEntropyLoss {
    /// Pad tokens to ignore in the loss calculation.
    pub pad_tokens: Option<Vec<usize>>,
    /// Weights for cross-entropy.
    pub weights: Option<Tensor<1>>,
    /// Label smoothing factor.
    pub smoothing: Option<f32>,
    /// Use logits as input.
    pub logits: bool,
}

impl ModuleDisplay for CrossEntropyLoss {
    fn custom_settings(&self) -> Option<DisplaySettings> {
        DisplaySettings::new()
            .with_new_line_after_attribute(false)
            .optional()
    }

    fn custom_content(&self, content: Content) -> Option<Content> {
        let pad_tokens = if let Some(pad_tokens) = &self.pad_tokens {
            alloc::format!("Vec<0..{}>", pad_tokens.len())
        } else {
            "None".to_string()
        };

        content
            .add("pad_tokens", &pad_tokens)
            .add("weights", &self.weights)
            .add("smoothing", &self.smoothing)
            .add("logits", &self.logits)
            .optional()
    }
}

impl CrossEntropyLoss {
    /// For backward compatibility.
    pub fn new(pad_index: Option<usize>, device: &Device) -> Self {
        CrossEntropyLossConfig::new()
            .with_pad_tokens(pad_index.map(|e| vec![e]))
            .init(device)
    }

    /// Compute the criterion on the input tensor.
    ///
    /// # Shapes
    ///
    /// - logits: `[batch_size, num_targets]`
    /// - targets: `[batch_size]`
    pub fn forward(&self, logits: Tensor<2>, targets: Tensor<1, Int>) -> Tensor<1> {
        Self::assertions(logits.clone(), targets.clone());
        let (sum, normalizer) = self.forward_parts(logits, targets);
        sum.neg() / normalizer
    }

    /// The criterion over batches wider than a [b, num_targets] logits buffer can afford:
    /// `targets`' rows in chunks of at most `rows`, each chunk's masked and weighted losses
    /// summed, the mean of the sums at the end — equal to [`forward`](Self::forward), with at
    /// most `rows × num_targets` of loss state live at once instead of the batch's.
    ///
    /// Under autodiff the chunks are computed without autodiff and the exact gradient is
    /// injected as one `logits · c` step — `backward` propagates `c` instead of walking
    /// every chunk's taped `log_softmax` and gather, so the only `[b, num_targets]` addition
    /// to the tape is `c` itself. Probability inputs (`logits` false) keep the taping
    /// chunks: their gradient is not the softmax's.
    ///
    /// # Shapes
    ///
    /// As [`forward`](Self::forward). `rows` of zero panics.
    pub fn forward_chunked(
        &self,
        logits: Tensor<2>,
        targets: Tensor<1, Int>,
        rows: usize,
    ) -> Tensor<1> {
        Self::assertions(logits.clone(), targets.clone());
        assert!(rows > 0, "a chunk holds at least one row");
        let [batch_size] = targets.dims();
        if batch_size <= rows {
            return self.forward(logits, targets);
        }
        if self.logits && logits.is_autodiff() {
            return self.forward_chunked_tracked(logits, targets, rows);
        }
        let (mut sum, mut normalizer) = self.accumulators(&logits);
        for first in (0..batch_size).step_by(rows) {
            let last = (first + rows).min(batch_size);
            let (n, d) = self.forward_parts(
                logits.clone().slice(s![first..last, ..]),
                targets.clone().slice(s![first..last]),
            );
            sum = sum + n;
            normalizer = normalizer + d;
        }
        sum.neg() / normalizer
    }

    /// `forward_chunked` for logits on an autodiff device: the same forward on
    /// `logits.without_autodiff()`, plus `(loss − Σ logits·c).detach() + Σ logits·c` —
    /// the value is `loss` exactly, and `backward` hands `c = ∂loss/∂logits` to `logits`
    /// through a single `mul`+`sum` step. `c` is computed chunk by chunk ([`grad_chunk`])
    /// on tensors without autodiff — the recompute-per-chunk backward, bounded at
    /// `rows × num_targets` of workspace plus the gradient's own `[b, num_targets]`.
    fn forward_chunked_tracked(
        &self,
        logits: Tensor<2>,
        targets: Tensor<1, Int>,
        rows: usize,
    ) -> Tensor<1> {
        let [batch_size, nr_classes] = logits.dims();
        let detached = logits.clone().without_autodiff();
        let (mut sum, mut normalizer) = self.accumulators(&detached);
        let mut grads = Vec::with_capacity(batch_size.div_ceil(rows));
        for first in (0..batch_size).step_by(rows) {
            let last = (first + rows).min(batch_size);
            let chunk = detached.clone().slice(s![first..last, ..]);
            let targets_chunk = targets.clone().slice(s![first..last]);
            let (n, d) = self.forward_parts(chunk.clone(), targets_chunk.clone());
            sum = sum + n;
            normalizer = normalizer + d;
            grads.push(self.grad_chunk(chunk, targets_chunk));
        }
        // Masked rows carry no loss and no gradient; the normalizer divides once, after
        // every chunk's sum.
        let mut grad = Tensor::cat(grads, 0);
        if let Some(mask) = self.padding_mask(&targets) {
            grad = grad.mask_fill(
                mask.unsqueeze_dim::<2>(1).expand([batch_size, nr_classes]),
                0,
            );
        }
        let grad = grad.div(normalizer.clone().reshape([1, 1]));
        let loss = sum.neg() / normalizer;
        (loss - (detached * grad.clone()).sum()).detach() + (logits * grad).sum()
    }

    /// `∂ loss·normalizer/∂ logits` of a chunk before the mask and the division: the
    /// per-row `softmax − targets` — `p·Σ_k w_k t_k − w_j t_j` smoothed,
    /// `w_i·(p_j − δ_{j,t_i})` otherwise.
    fn grad_chunk(&self, logits: Tensor<2>, targets: Tensor<1, Int>) -> Tensor<2> {
        let [batch_size, nr_classes] = logits.dims();
        let probs = softmax(logits, 1);
        match self.smoothing {
            Some(alpha) => {
                let targets_matrix =
                    Self::compute_smoothed_targets([batch_size, nr_classes], targets, alpha);
                let weights = self.weights.as_ref().map_or_else(
                    || Tensor::ones([1, nr_classes], &targets_matrix.device()),
                    |weights| weights.clone().without_autodiff().reshape([1, nr_classes]),
                );
                let weighted = targets_matrix * weights;
                probs * weighted.clone().sum_dim(1) - weighted
            }
            None => {
                let onehot =
                    Self::compute_smoothed_targets([batch_size, nr_classes], targets.clone(), 0.0);
                let grad = probs - onehot;
                match &self.weights {
                    Some(weights) => {
                        grad * weights
                            .clone()
                            .without_autodiff()
                            .gather(0, targets)
                            .unsqueeze_dim::<2>(1)
                    }
                    None => grad,
                }
            }
        }
    }

    /// Zero `(sum, normalizer)` accumulators in the dtypes `forward_parts` yields: `logits`'s
    /// for the sum, `weights`' — the counts are weighted — or `logits`'s for the normalizer.
    fn accumulators(&self, logits: &Tensor<2>) -> (Tensor<1>, Tensor<1>) {
        let device = logits.device();
        let sum = Tensor::<1>::zeros([1], (&device, logits.dtype()));
        let normalizer = Tensor::<1>::zeros(
            [1],
            (
                &device,
                self.weights
                    .as_ref()
                    .map(|weights| weights.dtype())
                    .unwrap_or_else(|| logits.dtype()),
            ),
        );
        (sum, normalizer)
    }

    /// The masked and weighted losses of a batch and its normalizer, summed: `forward`'s
    /// numerator and denominator before the division.
    fn forward_parts(&self, logits: Tensor<2>, targets: Tensor<1, Int>) -> (Tensor<1>, Tensor<1>) {
        match self.smoothing {
            Some(alpha) => self.forward_smoothed_parts(logits, targets, alpha),
            _ => self.forward_default_parts(logits, targets),
        }
    }

    fn forward_default_parts(
        &self,
        logits: Tensor<2>,
        targets: Tensor<1, Int>,
    ) -> (Tensor<1>, Tensor<1>) {
        let [batch_size] = targets.dims();
        let mask = self.padding_mask(&targets);
        let target_indices = targets.clone().reshape([batch_size, 1]);
        let tensor = if self.logits {
            log_softmax(logits, 1).gather(1, target_indices)
        } else {
            Self::clamp_probs(logits).gather(1, target_indices).log()
        };
        let tensor = tensor.reshape([batch_size]);
        let (tensor, weights) = match &self.weights {
            Some(weights) => {
                let weights = weights.clone().gather(0, targets);
                (tensor * weights.clone(), Some(weights))
            }
            None => (tensor, None),
        };
        Self::reduce_sum(tensor, weights, mask)
    }

    fn forward_smoothed_parts(
        &self,
        logits: Tensor<2>,
        targets: Tensor<1, Int>,
        alpha: f32,
    ) -> (Tensor<1>, Tensor<1>) {
        let mask = self.padding_mask(&targets);
        let tensor = if self.logits {
            log_softmax(logits, 1)
        } else {
            Self::clamp_probs(logits).log()
        };
        let [batch_size, nr_classes] = tensor.dims();
        let tensor = tensor
            * Self::compute_smoothed_targets([batch_size, nr_classes], targets.clone(), alpha);
        let (tensor, weights) = match &self.weights {
            Some(weights) => {
                let tensor = tensor
                    * weights
                        .clone()
                        .reshape([1, nr_classes])
                        .repeat_dim(0, batch_size);
                let weights = weights.clone().gather(0, targets);
                (tensor, Some(weights))
            }
            None => (tensor, None),
        };
        let tensor = tensor.sum_dim(1).squeeze_dim::<1>(1);
        Self::reduce_sum(tensor, weights, mask)
    }

    /// Clamps probabilities away from zero so their log stays finite.
    fn clamp_probs(probs: Tensor<2>) -> Tensor<2> {
        // TODO: finfo stable eps
        let finfo = probs.dtype().finfo().unwrap();
        let eps = finfo.min_positive.sqrt();
        probs.clamp_min(eps)
    }

    fn compute_smoothed_targets(
        shape: [usize; 2],
        targets: Tensor<1, Int>,
        alpha: f32,
    ) -> Tensor<2> {
        let [batch_size, nr_classes] = shape;
        let device = &targets.device();
        let targets_matrix = Tensor::<2>::zeros(shape, device).scatter(
            1,
            targets.reshape([batch_size, 1]),
            Tensor::ones([batch_size, 1], device),
            IndexingUpdateOp::Add,
        );
        targets_matrix * (1. - alpha) + alpha / nr_classes as f32
    }

    fn padding_mask(&self, targets: &Tensor<1, Int>) -> Option<Tensor<1, Bool>> {
        self.pad_tokens.as_ref().and_then(|pad_tokens| {
            pad_tokens
                .iter()
                .map(|token| targets.clone().equal_scalar(*token as i64))
                .reduce(|mask, token_mask| mask.bool_or(token_mask))
        })
    }

    /// `tensor`'s masked entries summed and its masked normalizer summed: the numerator and
    /// denominator a mean divides.
    fn reduce_sum(
        tensor: Tensor<1>,
        weights: Option<Tensor<1>>,
        mask: Option<Tensor<1, Bool>>,
    ) -> (Tensor<1>, Tensor<1>) {
        let normalizer = weights.unwrap_or_else(|| tensor.ones_like());
        let tensor = Self::apply_mask(tensor, mask.clone());
        let normalizer = Self::apply_mask(normalizer, mask);
        (tensor.sum(), normalizer.sum())
    }

    fn apply_mask(mut tensor: Tensor<1>, mask: Option<Tensor<1, Bool>>) -> Tensor<1> {
        if let Some(mask) = mask {
            tensor = tensor.mask_fill(mask, 0);
        }

        tensor
    }

    fn assertions(logits: Tensor<2>, targets: Tensor<1, Int>) {
        let [batch_size, _] = logits.dims();
        assert_shape!(targets, [batch_size]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{Distribution, TensorData, loss::cross_entropy_with_logits};
    use burn::tensor::{FloatDType, Tolerance};
    type FT = f32;

    macro_rules! setup {
        () => {{
            let [batch_size, num_targets] = [4, 5];
            let device = Default::default();
            let logits = Tensor::<2>::random(
                [batch_size, num_targets],
                Distribution::Normal(0., 1.0),
                &device,
            );
            let targets = Tensor::<1, Int>::from_data(TensorData::from([2, 0, 4, 1]), &device);
            let targets_logits = Tensor::<2>::from_data(
                TensorData::from([
                    [0.0, 0.0, 1.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0, 1.0],
                    [0.0, 1.0, 0.0, 0.0, 0.0],
                ]),
                &device,
            );
            (logits, targets, targets_logits)
        }};
    }

    macro_rules! setup_padded {
        () => {{
            let [batch_size, num_targets, pad_index] = [4, 5, 1];
            let device = Default::default();
            let logits = Tensor::<2>::random(
                [batch_size, num_targets],
                Distribution::Normal(0., 1.0),
                &device,
            );
            let targets =
                Tensor::<1, Int>::from_data(TensorData::from([2, 0, 4, pad_index as i64]), &device);
            let targets_logits = Tensor::<2>::from_data(
                TensorData::from([
                    [0.0, 0.0, 0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0, 1.0],
                    [0.0, 0.0, 0.0, 0.0, 0.0],
                ]),
                &device,
            );
            (logits, targets, targets_logits)
        }};
    }

    /// `forward_chunked` equals `forward` at every chunk size — including sizes that do not
    /// divide the batch — over weights, smoothing and padding.
    #[test]
    fn test_cross_entropy_loss_chunked_matches_forward() {
        let (logits, targets, _) = setup!();
        let (padded_logits, padded_targets, _) = setup_padded!();
        let device = Default::default();
        for loss in [
            CrossEntropyLossConfig::new().init(&device),
            CrossEntropyLossConfig::new()
                .with_weights(Some(vec![1.0, 2., 3., 4., 5.]))
                .init(&device),
            CrossEntropyLossConfig::new()
                .with_smoothing(Some(0.2))
                .init(&device),
            CrossEntropyLossConfig::new()
                .with_pad_tokens(Some(vec![1]))
                .init(&device),
        ] {
            let (l, t) = if loss.pad_tokens.is_some() {
                (padded_logits.clone(), padded_targets.clone())
            } else {
                (logits.clone(), targets.clone())
            };
            let full = loss.forward(l.clone(), t.clone());
            for rows in [1, 2, 3, 5, 10] {
                loss.forward_chunked(l.clone(), t.clone(), rows)
                    .into_data()
                    .assert_approx_eq::<FT>(&full.clone().into_data(), Tolerance::default());
            }
        }
        // A batch of one chunk or smaller forwards unchanged; zero rows panic.
        let loss = CrossEntropyLossConfig::new().init(&device);
        loss.forward_chunked(logits.clone(), targets.clone(), 4)
            .into_data()
            .assert_approx_eq::<FT>(
                &loss.forward(logits, targets).into_data(),
                Tolerance::default(),
            );
    }

    /// `forward_chunked` in reduced precision: the accumulators take the logits' dtype, so
    /// `f16` and `bf16` inputs compare with `forward` at dtype tolerance rather than hitting
    /// a mixed-dtype add.
    #[test]
    fn test_cross_entropy_loss_chunked_half_precision() {
        let (logits, targets, _) = setup!();
        let device = Device::default();
        let loss = CrossEntropyLossConfig::new().init(&device);
        for dtype in [FloatDType::F16, FloatDType::BF16] {
            let logits = logits.clone().cast(dtype);
            let full = loss.forward(logits.clone(), targets.clone());
            for rows in [1, 3] {
                loss.forward_chunked(logits.clone(), targets.clone(), rows)
                    .into_data()
                    .assert_approx_eq::<FT>(
                        &full.clone().into_data(),
                        Tolerance::rel_abs(1e-2, 1e-2),
                    );
            }
        }
    }

    /// On an autodiff device `forward_chunked` injects the exact gradient: its `backward`
    /// hands logits the same `[batch, num_targets]` gradient as `forward`'s full tape, at
    /// every chunk size and under weights, smoothing and padding — and the loss value is
    /// unchanged by the injection.
    #[test]
    fn test_cross_entropy_loss_chunked_grad_matches_forward() {
        let (logits_data, targets, _) = setup!();
        let (padded_logits_data, padded_targets, _) = setup_padded!();
        let device = Device::default().autodiff();
        for loss in [
            CrossEntropyLossConfig::new().init(&device),
            CrossEntropyLossConfig::new()
                .with_weights(Some(vec![1.0, 2., 3., 4., 5.]))
                .init(&device),
            CrossEntropyLossConfig::new()
                .with_smoothing(Some(0.2))
                .init(&device),
            CrossEntropyLossConfig::new()
                .with_weights(Some(vec![1.0, 2., 3., 4., 5.]))
                .with_smoothing(Some(0.2))
                .init(&device),
            CrossEntropyLossConfig::new()
                .with_pad_tokens(Some(vec![1]))
                .init(&device),
        ] {
            let (l, t) = if loss.pad_tokens.is_some() {
                (padded_logits_data.clone(), padded_targets.clone())
            } else {
                (logits_data.clone(), targets.clone())
            };
            let logits = l.clone().autodiff().require_grad();
            let grads = loss.forward(logits.clone(), t.clone()).backward();
            let expected = logits.grad(&grads).expect("the forward leaf keeps a grad");
            for rows in [1, 2, 3, 5] {
                let logits = l.clone().autodiff().require_grad();
                let chunked = loss.forward_chunked(logits.clone(), t.clone(), rows);
                chunked.clone().into_data().assert_approx_eq::<FT>(
                    &loss.forward(l.clone().detach(), t.clone()).into_data(),
                    Tolerance::default(),
                );
                let grads = chunked.backward();
                logits
                    .grad(&grads)
                    .expect("the chunked leaf keeps a grad")
                    .into_data()
                    .assert_approx_eq::<FT>(&expected.clone().into_data(), Tolerance::default());
            }
        }
    }

    #[test]
    #[should_panic(expected = "a chunk holds at least one row")]
    fn test_cross_entropy_loss_chunked_rejects_zero_rows() {
        let (logits, targets, _) = setup!();
        CrossEntropyLossConfig::new()
            .init(&targets.device())
            .forward_chunked(logits, targets, 0);
    }

    #[test]
    #[should_panic(expected = "assert_shape!(targets, [batch_size]): axis 0 expected 4, got 3")]
    fn test_cross_entropy_loss_targets_must_match_batch_size() {
        let (logits, _, _) = setup!();
        let device = logits.device();
        let targets = Tensor::<1, Int>::from_data(TensorData::from([2, 0, 4]), &device);
        let _ = CrossEntropyLossConfig::new()
            .init(&device)
            .forward(logits, targets);
    }

    #[test]
    fn test_cross_entropy_loss_with_weights() {
        let (logits, targets, targets_logits) = setup!();
        let weights = vec![1.0, 2., 3., 4., 5.];
        let device = Default::default();
        let loss_1 = CrossEntropyLossConfig::new()
            .with_weights(Some(weights.clone()))
            .init(&device)
            .forward(logits.clone(), targets);
        let tensor = log_softmax(logits, 1);
        let loss_2 = tensor
            * targets_logits
            * Tensor::<1>::from_floats(weights.as_slice(), &device)
                .unsqueeze()
                .repeat_dim(0, 4);
        let loss_2 = loss_2.sum().neg() / (1. + 2. + 3. + 5.);
        loss_1
            .into_data()
            .assert_approx_eq::<FT>(&loss_2.into_data(), Tolerance::default());
    }

    #[test]
    fn test_label_smoothing_with_weights_and_alpha_zero() {
        let (logits, targets, _) = setup!();
        let device = Default::default();
        let weights = vec![1.0, 2., 3., 4., 5.];
        let loss_1 = CrossEntropyLossConfig::new()
            .with_weights(Some(weights.clone()))
            .init(&device)
            .forward(logits.clone(), targets.clone());
        let loss_2 = CrossEntropyLossConfig::new()
            .with_weights(Some(weights.clone()))
            .with_smoothing(Some(0.))
            .init(&device)
            .forward(logits.clone(), targets);
        loss_1
            .into_data()
            .assert_approx_eq::<FT>(&loss_2.into_data(), Tolerance::default());
    }

    #[test]
    fn test_cross_entropy_loss() {
        let (logits, targets, targets_logits) = setup!();
        let device = Default::default();
        let loss_1 = CrossEntropyLossConfig::new()
            .init(&device)
            .forward(logits.clone(), targets);
        let loss_2 = cross_entropy_with_logits(logits, targets_logits);

        loss_1
            .into_data()
            .assert_approx_eq::<FT>(&loss_2.into_data(), Tolerance::default());
    }

    #[test]
    fn test_label_smoothing_alpha_equal_zero() {
        let (logits, targets, _) = setup!();
        let device = Default::default();
        let loss_1 = CrossEntropyLossConfig::new()
            .init(&device)
            .forward(logits.clone(), targets.clone());
        let loss_2 = CrossEntropyLossConfig::new()
            .with_smoothing(Some(0.))
            .init(&device)
            .forward(logits, targets);

        loss_1
            .into_data()
            .assert_approx_eq::<FT>(&loss_2.into_data(), Tolerance::default());
    }

    #[test]
    fn test_cross_entropy_loss_with_pad_token() {
        let (logits, targets, targets_logits) = setup_padded!();
        let device = logits.device();
        let pad_index = 1;

        let loss_1 = CrossEntropyLossConfig::new()
            .with_pad_tokens(Some(vec![pad_index, 2]))
            .init(&device)
            .forward(logits.clone(), targets);
        let valid_indices = Tensor::<1, Int>::from_data(TensorData::from([1i64, 2]), &device);
        let loss_2 = cross_entropy_with_logits(
            logits.select(0, valid_indices.clone()),
            targets_logits.select(0, valid_indices),
        );

        loss_1
            .into_data()
            .assert_approx_eq::<FT>(&loss_2.into_data(), Tolerance::default());
    }

    #[test]
    fn test_label_smoothing_with_zero_alpha_and_pad_token() {
        let (logits, targets, _) = setup_padded!();
        let pad_index = 1;

        let loss_1 = CrossEntropyLossConfig::new()
            .with_pad_tokens(Some(vec![pad_index, 2]))
            .init(&logits.device())
            .forward(logits.clone(), targets.clone());
        let loss_2 = CrossEntropyLossConfig::new()
            .with_pad_tokens(Some(vec![pad_index, 2]))
            .with_smoothing(Some(0.))
            .init(&logits.device())
            .forward(logits.clone(), targets);

        loss_1
            .into_data()
            .assert_approx_eq::<FT>(&loss_2.into_data(), Tolerance::default());
    }

    #[test]
    fn test_label_smoothing_target_conversion() {
        let (logits, targets, _) = setup!();
        let smoothed_targets =
            CrossEntropyLoss::compute_smoothed_targets(logits.dims(), targets, 0.05);
        let targets_logits = Tensor::<2>::from_data(
            TensorData::from([
                [0.01, 0.01, 0.96, 0.01, 0.01],
                [0.96, 0.01, 0.01, 0.01, 0.01],
                [0.01, 0.01, 0.01, 0.01, 0.96],
                [0.01, 0.96, 0.01, 0.01, 0.01],
            ]),
            &Default::default(),
        );
        smoothed_targets
            .into_data()
            .assert_approx_eq::<FT>(&targets_logits.into_data(), Tolerance::default());
    }

    #[test]
    fn test_label_smoothing() {
        let (logits, targets, _) = setup!();
        let device = Default::default();
        let loss_1 = CrossEntropyLossConfig::new()
            .with_smoothing(Some(0.05))
            .init(&device)
            .forward(logits.clone(), targets);
        let targets_logits = Tensor::<2>::from_data(
            TensorData::from([
                [0.01, 0.01, 0.96, 0.01, 0.01],
                [0.96, 0.01, 0.01, 0.01, 0.01],
                [0.01, 0.01, 0.01, 0.01, 0.96],
                [0.01, 0.96, 0.01, 0.01, 0.01],
            ]),
            &device,
        );

        let x = log_softmax(logits, 1);
        let loss_2 = (x * targets_logits).sum_dim(1).mean().neg();

        loss_1
            .into_data()
            .assert_approx_eq::<FT>(&loss_2.into_data(), Tolerance::default());
    }

    #[test]
    fn test_logits_flag_affects_output() {
        let device = Default::default();

        let probs = Tensor::<2>::from_data(
            TensorData::from([
                [0.1, 0.2, 0.7, 0.0, 0.0],
                [0.7, 0.1, 0.1, 0.1, 0.0],
                [0.2, 0.2, 0.2, 0.2, 0.2],
                [0.0, 0.3, 0.3, 0.2, 0.2],
            ]),
            &device,
        );

        let targets = Tensor::<1, Int>::from_data(TensorData::from([2, 0, 4, 1]), &device);

        let loss_logits = CrossEntropyLossConfig::new()
            .init(&device)
            .forward(probs.clone(), targets.clone());

        let loss_probs = CrossEntropyLossConfig::new()
            .with_logits(false)
            .init(&device)
            .forward(probs, targets);

        // They must differ if logits flag is implemented correctly
        let loss_logits = loss_logits.into_data();
        let loss_probs = loss_probs.into_data();

        loss_logits.assert_approx_eq::<f32>(&TensorData::from([1.354197]), Tolerance::default());
        loss_probs.assert_approx_eq::<f32>(&TensorData::from([0.88169014]), Tolerance::default());

        assert_ne!(
            loss_logits.as_slice::<f32>().unwrap(),
            loss_probs.as_slice::<f32>().unwrap(),
            "logits flag should change computation (log_softmax vs log)"
        );
    }

    #[test]
    fn test_label_smoothing_with_zero_probabilities() {
        let device = Default::default();

        let probs = Tensor::<2>::from_data(
            TensorData::from([
                [0.1, 0.2, 0.7, 0.0, 0.0],
                [0.7, 0.1, 0.1, 0.1, 0.0],
                [0.2, 0.2, 0.2, 0.2, 0.2],
                [0.0, 0.3, 0.3, 0.2, 0.2],
            ]),
            &device,
        );
        let targets = Tensor::<1, Int>::from_data(TensorData::from([2, 0, 4, 1]), &device);

        let loss_default = CrossEntropyLossConfig::new()
            .with_logits(false)
            .init(&device)
            .forward(probs.clone(), targets.clone());
        let loss_no_smoothing = CrossEntropyLossConfig::new()
            .with_logits(false)
            .with_smoothing(Some(0.0))
            .init(&device)
            .forward(probs.clone(), targets.clone());
        let loss_smoothed = CrossEntropyLossConfig::new()
            .with_logits(false)
            .with_smoothing(Some(0.1))
            .init(&device)
            .forward(probs, targets);

        // Zero probabilities are clamped like in the non-smoothed path, so alpha = 0
        // matches it and alpha > 0 stays finite.
        loss_no_smoothing
            .into_data()
            .assert_approx_eq::<FT>(&loss_default.into_data(), Tolerance::default());
        loss_smoothed
            .into_data()
            .assert_approx_eq::<FT>(&TensorData::from([1.7929223]), Tolerance::default());
    }

    fn assert_padding_invariant(weights: Option<Vec<f32>>, smoothing: Option<f32>, logits: bool) {
        let device = Default::default();
        let valid_input = Tensor::<2>::from_data(
            TensorData::from([[0.7f32, 0.2, 0.1], [0.1, 0.7, 0.2]]),
            &device,
        );
        let valid_targets = Tensor::<1, Int>::from_data(TensorData::from([0i64, 1]), &device);
        let padded_input = Tensor::<2>::from_data(
            TensorData::from([
                [0.7f32, 0.2, 0.1],
                [0.1, 0.7, 0.2],
                [0.2, 0.3, 0.5],
                [0.3, 0.2, 0.5],
            ]),
            &device,
        );
        let padded_targets =
            Tensor::<1, Int>::from_data(TensorData::from([0i64, 1, 2, 2]), &device);

        let create_loss = || {
            CrossEntropyLossConfig::new()
                .with_pad_tokens(Some(vec![2]))
                .with_weights(weights.clone())
                .with_smoothing(smoothing)
                .with_logits(logits)
                .init(&device)
        };
        let expected = create_loss().forward(valid_input, valid_targets);
        let actual = create_loss().forward(padded_input, padded_targets);

        actual
            .into_data()
            .assert_approx_eq::<FT>(&expected.into_data(), Tolerance::default());
    }

    #[test]
    fn padding_does_not_change_default_loss() {
        assert_padding_invariant(None, None, true);
    }

    #[test]
    fn padding_does_not_change_weighted_loss() {
        assert_padding_invariant(Some(vec![1.0, 2.0, 4.0]), None, true);
    }

    #[test]
    fn padding_does_not_change_smoothed_loss() {
        assert_padding_invariant(None, Some(0.1), true);
    }

    #[test]
    fn padding_does_not_change_smoothed_weighted_loss() {
        assert_padding_invariant(Some(vec![1.0, 2.0, 4.0]), Some(0.1), true);
    }

    #[test]
    fn padding_does_not_change_probability_loss() {
        assert_padding_invariant(None, None, false);
    }

    #[test]
    fn multiple_pad_tokens_are_excluded_from_normalization() {
        let device = Default::default();
        let valid_input = Tensor::<2>::from_data(TensorData::from([[0.7f32, 0.2, 0.1]]), &device);
        let valid_targets = Tensor::<1, Int>::from_data(TensorData::from([0i64]), &device);
        let padded_input = Tensor::<2>::from_data(
            TensorData::from([[0.7f32, 0.2, 0.1], [0.2, 0.6, 0.2], [0.1, 0.2, 0.7]]),
            &device,
        );
        let padded_targets = Tensor::<1, Int>::from_data(TensorData::from([0i64, 1, 2]), &device);

        let create_loss = || {
            CrossEntropyLossConfig::new()
                .with_pad_tokens(Some(vec![1, 2]))
                .init(&device)
        };
        let expected = create_loss().forward(valid_input, valid_targets);
        let actual = create_loss().forward(padded_input, padded_targets);

        actual
            .into_data()
            .assert_approx_eq::<FT>(&expected.into_data(), Tolerance::default());
    }

    #[test]
    fn empty_pad_token_list_behaves_like_no_padding() {
        let device = Default::default();
        let input = Tensor::<2>::from_data(
            TensorData::from([[0.7f32, 0.2, 0.1], [0.1, 0.7, 0.2]]),
            &device,
        );
        let targets = Tensor::<1, Int>::from_data(TensorData::from([0i64, 1]), &device);

        let expected = CrossEntropyLossConfig::new()
            .init(&device)
            .forward(input.clone(), targets.clone());
        let actual = CrossEntropyLossConfig::new()
            .with_pad_tokens(Some(vec![]))
            .init(&device)
            .forward(input, targets);

        actual
            .into_data()
            .assert_approx_eq::<FT>(&expected.into_data(), Tolerance::default());
    }

    #[test]
    fn entirely_padded_batch_returns_nan() {
        let device = Default::default();
        let input = Tensor::<2>::from_data(
            TensorData::from([[0.7f32, 0.2, 0.1], [0.1, 0.2, 0.7]]),
            &device,
        );
        let targets = Tensor::<1, Int>::from_data(TensorData::from([2i64, 2]), &device);

        let loss = CrossEntropyLossConfig::new()
            .with_pad_tokens(Some(vec![2]))
            .init(&device)
            .forward(input, targets)
            .into_scalar::<FT>();

        assert!(loss.is_nan());
    }

    #[cfg(feature = "std")]
    #[test]
    fn padded_targets_have_zero_gradient_without_scaling_valid_gradients() {
        let device = Device::default().autodiff();
        let logits = Tensor::<2>::from_data(
            TensorData::from([[2.0f32, 0.0, -1.0], [0.0, 0.0, 0.0]]),
            &device,
        )
        .require_grad();
        let targets = Tensor::<1, Int>::from_data(TensorData::from([0i64, 2]), &device);

        let loss = CrossEntropyLossConfig::new()
            .with_pad_tokens(Some(vec![2]))
            .init(&device)
            .forward(logits.clone(), targets);
        let grads = loss.backward();
        let grads_logits = logits.grad(&grads).unwrap();

        let expected = TensorData::from([[-0.1562053f32, 0.1141952, 0.04201007], [0.0, 0.0, 0.0]]);
        grads_logits
            .into_data()
            .assert_approx_eq::<FT>(&expected, Tolerance::relative(1e-4));
    }

    #[test]
    fn display() {
        let config = CrossEntropyLossConfig::new()
            .with_weights(Some(alloc::vec![3., 7., 0.9]))
            .with_smoothing(Some(0.5));
        let loss = config.init(&Default::default());

        assert_eq!(
            alloc::format!("{loss}"),
            "CrossEntropyLoss {pad_tokens: None, weights: Tensor {rank: 1, shape: [3]}, smoothing: 0.5, logits: true}"
        );
    }
}
