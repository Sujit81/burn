//! Token-weighted teacher-forced evaluation for the example decoder.

use burn::{
    module::Module,
    serde::Serialize,
    tensor::{DType, Tensor},
};
use std::error::Error;

use crate::{
    batch::{InputMode, TokenBatch, TokenBatcher},
    data::PreparedSplit,
    model::{Decoder, ModelError},
    training::next_token_nll,
};

/// Corpus-level metrics accumulated over all supervised tokens.
#[derive(Clone, Copy, Debug, Serialize)]
#[serde(crate = "burn::serde")]
pub struct EvaluationMetrics {
    pub nll_sum: f64,
    pub supervised_count: usize,
    pub mean_nll: f64,
    pub perplexity: f64,
    pub correct_count: usize,
    pub accuracy: f64,
    pub batch_count: usize,
}

/// Score every window of the prepared split in shard order, including the last short batch.
///
/// Use the checked batcher configured for this decoder. Scoring uses validation-mode weights,
/// with target validity governing both NLL and teacher-forced accuracy.
pub fn evaluate_split(
    model: &Decoder,
    split: &PreparedSplit,
    batcher: &TokenBatcher,
    batch_size: usize,
) -> Result<EvaluationMetrics, Box<dyn Error>> {
    evaluate_split_inner(model, split, batcher, batch_size, false, ordinary_logits)
}

/// Score a prepared split in shard order, padding each paired batch to its longest window.
///
/// The supplied batcher must match the prepared split and use paired inputs. Each batch width
/// is bounded by the verified split width. Batch membership and target masks are preserved.
pub fn evaluate_split_length_aware(
    model: &Decoder,
    split: &PreparedSplit,
    batcher: &TokenBatcher,
    batch_size: usize,
) -> Result<EvaluationMetrics, Box<dyn Error>> {
    evaluate_split_inner(model, split, batcher, batch_size, true, ordinary_logits)
}

fn ordinary_logits(model: &Decoder, batch: &TokenBatch) -> Result<Tensor<3>, ModelError> {
    model.forward(batch.inputs.clone(), Some(&batch.input_validity), 0)
}

#[cfg(feature = "key-norm-gate-v1")]
pub(crate) fn evaluate_key_norm(
    model: &Decoder,
    split: &PreparedSplit,
    batcher: &TokenBatcher,
    batch_size: usize,
    length_aware: bool,
    scales: &[f32],
) -> Result<EvaluationMetrics, Box<dyn Error>> {
    evaluate_split_inner(
        model,
        split,
        batcher,
        batch_size,
        length_aware,
        |model, batch| model.key_norm_logits(batch.inputs.clone(), &batch.input_validity, scales),
    )
}

#[cfg(feature = "double-beta-v1")]
pub(crate) fn evaluate_double_beta(
    model: &Decoder,
    split: &PreparedSplit,
    batcher: &TokenBatcher,
    batch_size: usize,
    length_aware: bool,
) -> Result<EvaluationMetrics, Box<dyn Error>> {
    evaluate_split_inner(
        model,
        split,
        batcher,
        batch_size,
        length_aware,
        |model, batch| model.double_beta_logits(batch.inputs.clone(), &batch.input_validity),
    )
}

fn evaluate_split_inner(
    model: &Decoder,
    split: &PreparedSplit,
    batcher: &TokenBatcher,
    batch_size: usize,
    length_aware: bool,
    logits: impl Fn(&Decoder, &TokenBatch) -> Result<Tensor<3>, ModelError>,
) -> Result<EvaluationMetrics, Box<dyn Error>> {
    if length_aware && batcher.input_mode != InputMode::Paired {
        return Err("length-aware evaluation requires paired inputs".into());
    }
    if batch_size == 0 || split.windows.is_empty() {
        return Err(
            "evaluation requires a positive batch size and a nonempty validation split".into(),
        );
    }
    let config = model.model_config();
    if split.vocab_size != config.vocab_size || split.max_targets > config.max_positions {
        return Err(
            "evaluation split vocabulary or window width is incompatible with the decoder".into(),
        );
    }
    if split.vocab_size != batcher.vocab_size
        || split.special_ids.pad != batcher.pad_id
        || split.max_targets != batcher.width
    {
        return Err("evaluation batcher does not match the prepared split".into());
    }
    let model = model.valid();
    let device = model.device();
    let mut totals = EvaluationTotals::default();
    for windows in split.windows.chunks(batch_size) {
        let adjusted;
        let batcher = if length_aware {
            let width = windows
                .iter()
                .map(|window| window.tokens.len().saturating_sub(1))
                .max()
                .unwrap_or_default()
                .max(1)
                .min(batcher.width);
            adjusted = TokenBatcher { width, ..*batcher };
            &adjusted
        } else {
            batcher
        };
        let batch = batcher.collate(windows, &device)?;
        let logits = logits(&model, &batch)?;
        let nll = next_token_nll(logits.clone(), &batch)?;
        let correct = logits
            .argmax(2)
            .squeeze_dim::<2>(2)
            .cast(batch.targets.dtype())
            .equal(batch.targets)
            .int()
            .cast(DType::I64)
            .mask_fill(batch.target_validity.bool_not(), 0)
            .sum()
            .try_into_scalar::<i64>()?;
        totals.add(
            f64::from(nll.sum.try_into_scalar::<f32>()?),
            nll.supervised_count,
            usize::try_from(correct)?,
        )?;
    }
    totals.finish()
}

#[derive(Default)]
struct EvaluationTotals {
    nll_sum: f64,
    supervised_count: usize,
    correct_count: usize,
    batch_count: usize,
}

impl EvaluationTotals {
    fn add(&mut self, nll: f64, supervised: usize, correct: usize) -> Result<(), Box<dyn Error>> {
        let nll_sum = self.nll_sum + nll;
        if !nll_sum.is_finite() || supervised == 0 || correct > supervised {
            return Err("invalid validation loss or target count".into());
        }
        *self = Self {
            nll_sum,
            supervised_count: self
                .supervised_count
                .checked_add(supervised)
                .ok_or("validation target count overflow")?,
            correct_count: self
                .correct_count
                .checked_add(correct)
                .ok_or("validation correct count overflow")?,
            batch_count: self
                .batch_count
                .checked_add(1)
                .ok_or("validation batch count overflow")?,
        };
        Ok(())
    }

    fn finish(self) -> Result<EvaluationMetrics, Box<dyn Error>> {
        if self.supervised_count == 0 {
            return Err("validation has no supervised targets".into());
        }
        let mean_nll = self.nll_sum / self.supervised_count as f64;
        let perplexity = mean_nll.exp();
        if !perplexity.is_finite() {
            return Err("validation perplexity is not finite".into());
        }
        Ok(EvaluationMetrics {
            nll_sum: self.nll_sum,
            supervised_count: self.supervised_count,
            mean_nll,
            perplexity,
            correct_count: self.correct_count,
            accuracy: self.correct_count as f64 / self.supervised_count as f64,
            batch_count: self.batch_count,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Device;

    use crate::{
        batch::InputMode,
        config::{AttentionConfig, ModelConfig, RunConfig},
        data::{PreparedWindow, SpecialIds},
    };

    fn fixture(exact: bool) -> (Decoder, PreparedSplit, TokenBatcher) {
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
            ..RunConfig::default()
        };
        if exact {
            config.attention = AttentionConfig::Exact {};
            config.execution.reference_budget_bytes = None;
        }
        let split = PreparedSplit {
            manifest_sha256: "fixture".into(),
            tokenizer_sha256: "fixture".into(),
            vocab_size: 8,
            special_ids: SpecialIds {
                pad: 0,
                bos: 1,
                eos: 2,
            },
            max_targets: 4,
            windows: [vec![1, 2], vec![1, 3, 2], vec![1, 4, 5, 4, 2]]
                .into_iter()
                .enumerate()
                .map(|(index, tokens)| PreparedWindow {
                    document_id: format!("doc-{index}"),
                    start: 0,
                    tokens,
                })
                .collect(),
        };
        let batcher = TokenBatcher {
            width: 4,
            vocab_size: 8,
            pad_id: 0,
            input_mode: InputMode::Paired,
        };
        (
            Decoder::init(&config, &Device::flex(), 123, 456).unwrap(),
            split,
            batcher,
        )
    }

    #[test]
    fn aggregates_nll_by_tokens_and_exponentiates_once() {
        let mut totals = EvaluationTotals::default();
        totals.add(2.0, 1, 1).unwrap();
        totals.add(3.0, 3, 1).unwrap();
        let metrics = totals.finish().unwrap();
        assert_eq!(metrics.nll_sum, 5.0);
        assert_eq!(metrics.supervised_count, 4);
        assert_eq!(metrics.mean_nll, 1.25);
        assert_eq!(metrics.perplexity, 1.25f64.exp());
        assert_eq!(metrics.accuracy, 0.5);
        assert!(EvaluationTotals::default().finish().is_err());
    }

    #[test]
    fn unequal_validation_windows_score_the_same_across_batch_groupings() {
        for exact in [true, false] {
            let (model, split, batcher) = fixture(exact);
            let one = evaluate_split(&model, &split, &batcher, 1).unwrap();
            let two = evaluate_split(&model, &split, &batcher, 2).unwrap();
            let all = evaluate_split(&model, &split, &batcher, 3).unwrap();
            let narrow = evaluate_split_length_aware(&model, &split, &batcher, 2).unwrap();
            assert_eq!(
                [
                    one.batch_count,
                    two.batch_count,
                    all.batch_count,
                    narrow.batch_count
                ],
                [3, 2, 1, 2]
            );
            for metrics in [one, two, all, narrow] {
                assert_eq!(metrics.supervised_count, 7);
                assert_eq!(metrics.correct_count, one.correct_count);
                assert!((metrics.mean_nll - one.mean_nll).abs() < 2e-6);
                assert!((metrics.perplexity - one.perplexity).abs() < 2e-5);
            }
        }
    }

    #[test]
    fn rejects_compatible_split_and_batcher_with_a_different_decoder_vocab() {
        let (model, mut split, mut batcher) = fixture(true);
        split.vocab_size = 9;
        batcher.vocab_size = 9;
        split.windows[0].tokens[1] = 8;
        let error = evaluate_split(&model, &split, &batcher, 1).unwrap_err();
        assert!(error.to_string().contains("incompatible with the decoder"));
    }
}
