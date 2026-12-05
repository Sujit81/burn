//! Strict attention routes for the standalone trial. Existing decoder entry points are unchanged.

use burn::{
    serde::{Deserialize, Serialize},
    tensor::activation::{softmax, softplus},
};
use clap::ValueEnum;

use super::*;
use crate::paper_ratio_boundary_experiment::{
    Projected, SLOTS, training_context, training_workspace,
};

#[cfg(feature = "double-beta-v1")]
use crate::double_beta::{LayerBeta, effective_beta};
#[cfg(any(feature = "key-norm-gate-v1", feature = "double-beta-v1"))]
use crate::paper_ratio_boundary_experiment::{evaluation_context, evaluation_workspace};

#[cfg(all(test, feature = "double-beta-v1"))]
mod double_beta_tests;
#[cfg(test)]
mod trained_parity;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize, ValueEnum)]
#[serde(crate = "burn::serde", rename_all = "kebab-case")]
pub enum TrialRoute {
    ExperimentalPaperRatio,
    BurnExact,
    BurnNativePaperRatio,
    #[cfg(feature = "key-norm-gate-v1")]
    #[value(name = "experimental-key-norm-gate-v1")]
    #[serde(rename = "experimental-key-norm-gate-v1")]
    ExperimentalKeyNormGateV1,
    #[cfg(feature = "double-beta-v1")]
    #[value(name = "experimental-double-beta-v1")]
    #[serde(rename = "experimental-double-beta-v1")]
    ExperimentalDoubleBetaV1,
}

impl TrialRoute {
    pub(crate) fn check_config(self, config: &RunConfig) -> Result<(), ModelError> {
        let paper_ratio = matches!(
            config.attention,
            AttentionConfig::RacePaperRatio {
                semantics_version: 1,
                tables: 3,
                planes_per_table: 3,
                beta: PaperBeta::Learned {},
            }
        );
        let compatible = match self {
            Self::BurnExact => matches!(config.attention, AttentionConfig::Exact {}),
            Self::ExperimentalPaperRatio | Self::BurnNativePaperRatio => paper_ratio,
            #[cfg(feature = "key-norm-gate-v1")]
            Self::ExperimentalKeyNormGateV1 => paper_ratio,
            #[cfg(feature = "double-beta-v1")]
            Self::ExperimentalDoubleBetaV1 => paper_ratio,
        };
        if !compatible {
            return Err(ModelError::TrialAttention(format!(
                "route {} is incompatible with config attention {:?}",
                self.to_possible_value()
                    .expect("known trial route")
                    .get_name(),
                config.attention,
            )));
        }
        Ok(())
    }
}

impl Decoder {
    pub(crate) fn muon_hidden_matrix_ids(&self) -> Vec<ParamId> {
        self.layers
            .iter()
            .flat_map(|layer| {
                [
                    &layer.query,
                    &layer.key,
                    &layer.value,
                    &layer.output,
                    &layer.ffn_in,
                    &layer.ffn_out,
                ]
                .map(|linear| linear.weight.id)
            })
            .collect()
    }

    pub(crate) fn trial_vocabulary(
        &self,
        route: TrialRoute,
        tokens: Tensor<2, Int>,
        validity: &Tensor<2, Bool>,
    ) -> Result<(Tensor<3>, Tensor<2>, usize), ModelError> {
        let dims = self.check_forward(&tokens, Some(validity), 0)?;
        let device = self.device();
        if !device.is_autodiff() {
            return Err(ModelError::NativeTrainingRequiresAutodiff);
        }
        check_native_training_device("trial decoder", device).map_err(ModelError::Reference)?;
        let visibility = Visibility::new(Some(validity), false);
        let mut layers = 0usize;
        let hidden = self.encode_layers(
            tokens,
            RotaryPositions::Uniform(0),
            &visibility,
            |index, attention, ProjectedQkv { query, key, value }| {
                let qkv = [query, key, value];
                let readout = match (route, attention) {
                    (TrialRoute::BurnExact, LayerAttention::Exact { scale }) => {
                        tiled_exact_attention::try_context(qkv.each_ref(), Some(validity), *scale)
                            .ok_or_else(|| {
                                layer_error(index, "tiled Exact did not admit the projected inputs")
                            })
                    }
                    (
                        TrialRoute::BurnNativePaperRatio,
                        LayerAttention::PaperRatio {
                            planes,
                            theta: Some(theta),
                            budget,
                        },
                    ) => native_flex_training_context(
                        qkv,
                        &planes.val(),
                        Some(validity),
                        ReferenceReadout::LearnedPaperRatio(&theta.val()),
                        *budget,
                    )
                    .map_err(|error| layer_error(index, error)),
                    (
                        TrialRoute::ExperimentalPaperRatio,
                        LayerAttention::PaperRatio {
                            planes,
                            theta: Some(theta),
                            budget,
                        },
                    ) => experimental(qkv, &planes.val(), &theta.val(), validity, dims, *budget)
                        .map_err(|error| layer_error(index, error)),
                    #[cfg(feature = "double-beta-v1")]
                    (
                        TrialRoute::ExperimentalDoubleBetaV1,
                        LayerAttention::PaperRatio {
                            planes,
                            theta: Some(theta),
                            budget,
                        },
                    ) => experimental_context(
                        qkv,
                        &planes.val(),
                        &theta.val(),
                        validity,
                        dims,
                        *budget,
                        ExperimentalMode::DoubleBeta { training: true },
                    )
                    .map_err(|error| layer_error(index, error)),
                    _ => Err(layer_error(
                        index,
                        "attention parameters do not match the selected route",
                    )),
                }?;
                layers += 1;
                Ok(readout)
            },
        )?;
        Ok((
            apply_rms_norm(&self.final_norm, hidden),
            self.vocabulary.weight.val(),
            layers,
        ))
    }

    #[cfg(feature = "double-beta-v1")]
    pub(crate) fn double_beta_logits(
        &self,
        tokens: Tensor<2, Int>,
        validity: &Tensor<2, Bool>,
    ) -> Result<Tensor<3>, ModelError> {
        if self.device().is_autodiff() {
            return Err(ModelError::TrialAttention(
                "double-beta evaluation requires plain Flex".into(),
            ));
        }
        let hidden = self.campaign_encode(tokens, validity, |_, _| {
            ExperimentalMode::DoubleBeta { training: false }
        })?;
        Ok(Visibility::new(Some(validity), false).zero_rows(self.project_logits(hidden)))
    }

    #[cfg(feature = "double-beta-v1")]
    pub(crate) fn double_beta_layers(&self) -> Result<Vec<LayerBeta>, Box<dyn std::error::Error>> {
        TrialRoute::ExperimentalDoubleBetaV1.check_config(self.run_config())?;
        self.layers
            .iter()
            .enumerate()
            .map(|(layer, value)| {
                let LayerAttention::PaperRatio {
                    theta: Some(theta), ..
                } = &value.attention
                else {
                    return Err("double-beta metadata requires original learned theta".into());
                };
                let theta = theta.val().without_autodiff();
                let effective_beta = effective_beta(theta.clone()).try_into_scalar::<f32>()?;
                let theta = theta.try_into_scalar::<f32>()?;
                if !theta.is_finite() || !effective_beta.is_finite() {
                    return Err(
                        "double-beta metadata requires finite theta and effective beta".into(),
                    );
                }
                Ok(LayerBeta {
                    layer,
                    theta,
                    effective_beta,
                })
            })
            .collect()
    }

    #[cfg(feature = "key-norm-gate-v1")]
    pub(crate) fn key_norm_vocabulary(
        &self,
        tokens: Tensor<2, Int>,
        validity: &Tensor<2, Bool>,
        scales: &[f32],
    ) -> Result<(Tensor<3>, Tensor<2>, usize), ModelError> {
        if !self.device().is_autodiff() {
            return Err(ModelError::NativeTrainingRequiresAutodiff);
        }
        let hidden = self.key_norm_hidden(tokens, validity, scales, true)?;
        Ok((
            apply_rms_norm(&self.final_norm, hidden),
            self.vocabulary.weight.val(),
            self.layers.len(),
        ))
    }

    #[cfg(feature = "key-norm-gate-v1")]
    pub(crate) fn key_norm_logits(
        &self,
        tokens: Tensor<2, Int>,
        validity: &Tensor<2, Bool>,
        scales: &[f32],
    ) -> Result<Tensor<3>, ModelError> {
        if self.device().is_autodiff() {
            return Err(ModelError::TrialAttention(
                "key-norm evaluation requires plain Flex".into(),
            ));
        }
        let hidden = self.key_norm_hidden(tokens, validity, scales, false)?;
        Ok(Visibility::new(Some(validity), false).zero_rows(self.project_logits(hidden)))
    }

    #[cfg(feature = "key-norm-gate-v1")]
    pub(crate) fn key_norm_development_keys(
        &self,
        tokens: Tensor<2, Int>,
        validity: &Tensor<2, Bool>,
    ) -> Result<Vec<Tensor<4>>, ModelError> {
        let mut keys = Vec::with_capacity(self.layers.len());
        self.campaign_encode(tokens, validity, |_, key| {
            keys.push(key.clone());
            ExperimentalMode::UnweightedEvaluation
        })?;
        Ok(keys)
    }

    #[cfg(feature = "key-norm-gate-v1")]
    fn key_norm_hidden(
        &self,
        tokens: Tensor<2, Int>,
        validity: &Tensor<2, Bool>,
        scales: &[f32],
        training: bool,
    ) -> Result<Tensor<3>, ModelError> {
        if training {
            check_native_training_device("key-norm trial decoder", self.device())
                .map_err(ModelError::Reference)?;
        }
        if scales.len() != self.layers.len() || scales.iter().any(|&x| !x.is_finite() || x <= 0.0) {
            return Err(ModelError::TrialAttention(
                "invalid key-norm layer scales".into(),
            ));
        }
        self.campaign_encode(tokens, validity, |index, _| ExperimentalMode::KeyNorm {
            scale: scales[index],
            training,
        })
    }

    #[cfg(any(feature = "key-norm-gate-v1", feature = "double-beta-v1"))]
    fn campaign_encode(
        &self,
        tokens: Tensor<2, Int>,
        validity: &Tensor<2, Bool>,
        mut operator: impl FnMut(usize, &Tensor<4>) -> ExperimentalMode,
    ) -> Result<Tensor<3>, ModelError> {
        let dims = self.check_forward(&tokens, Some(validity), 0)?;
        let visibility = Visibility::new(Some(validity), false);
        self.encode_layers(
            tokens,
            RotaryPositions::Uniform(0),
            &visibility,
            |index, attention, ProjectedQkv { query, key, value }| {
                let LayerAttention::PaperRatio {
                    planes,
                    theta: Some(theta),
                    budget,
                } = attention
                else {
                    return Err(layer_error(
                        index,
                        "experimental route requires learned PaperRatio",
                    ));
                };
                let mode = operator(index, &key);
                experimental_context(
                    [query, key, value],
                    &planes.val(),
                    &theta.val(),
                    validity,
                    dims,
                    *budget,
                    mode,
                )
                .map_err(|error| layer_error(index, error))
            },
        )
    }
}

fn layer_error(index: usize, error: impl fmt::Display) -> ModelError {
    ModelError::TrialAttention(format!("trial attention layer {index}: {error}"))
}

fn experimental(
    qkv: [Tensor<4>; 3],
    planes: &Tensor<3>,
    theta: &Tensor<1>,
    validity: &Tensor<2, Bool>,
    dims: [usize; 4],
    budget: usize,
) -> Result<Tensor<4>, Box<dyn std::error::Error>> {
    experimental_context(
        qkv,
        planes,
        theta,
        validity,
        dims,
        budget,
        ExperimentalMode::Unweighted,
    )
}

#[derive(Clone, Copy)]
enum ExperimentalMode {
    Unweighted,
    #[cfg(feature = "key-norm-gate-v1")]
    UnweightedEvaluation,
    #[cfg(feature = "key-norm-gate-v1")]
    KeyNorm {
        scale: f32,
        training: bool,
    },
    #[cfg(feature = "double-beta-v1")]
    DoubleBeta {
        training: bool,
    },
}

fn experimental_context(
    [query, key, value]: [Tensor<4>; 3],
    planes: &Tensor<3>,
    theta: &Tensor<1>,
    validity: &Tensor<2, Bool>,
    dims: [usize; 4],
    budget: usize,
    mode: ExperimentalMode,
) -> Result<Tensor<4>, Box<dyn std::error::Error>> {
    let [b, h, t, d] = dims;
    let assignment =
        checked_reference_dimensions(dims, [3, 3, d], None, true, budget)?.estimated_bytes;
    let contiguous_values = dims
        .into_iter()
        .try_fold(size_of::<f32>(), usize::checked_mul)
        .ok_or(ReferenceInputError::SizeOverflow)?;
    let (extra, workspace) = match mode {
        ExperimentalMode::Unweighted => (0, training_workspace(dims)?.total_bytes),
        #[cfg(feature = "key-norm-gate-v1")]
        ExperimentalMode::UnweightedEvaluation => (0, evaluation_workspace(dims)?),
        #[cfg(feature = "key-norm-gate-v1")]
        ExperimentalMode::KeyNorm { training, .. } => (
            crate::key_norm_gate::scratch_bytes(dims)?,
            if training {
                training_workspace(dims)?.total_bytes
            } else {
                evaluation_workspace(dims)?
            },
        ),
        #[cfg(feature = "double-beta-v1")]
        ExperimentalMode::DoubleBeta { training } => (
            // The additional effective-beta scalar is shared by Q and K.
            size_of::<f32>(),
            if training {
                training_workspace(dims)?.total_bytes
            } else {
                evaluation_workspace(dims)?
            },
        ),
    };
    let pre_readout = assignment
        .checked_add(contiguous_values)
        .and_then(|n| n.checked_add(extra))
        .ok_or(ReferenceInputError::SizeOverflow)?;
    let estimated_bytes = pre_readout
        .checked_add(workspace)
        .ok_or(ReferenceInputError::SizeOverflow)?;
    if estimated_bytes > budget {
        return Err(ReferenceInputError::BudgetExceeded {
            estimated_bytes,
            budget_bytes: budget,
        }
        .into());
    }

    let blocked = validity.clone().bool_not().reshape([b, 1, t, 1]);
    #[cfg(feature = "key-norm-gate-v1")]
    let key_weight = match mode {
        ExperimentalMode::KeyNorm { scale, .. } => Some(crate::key_norm_gate::weight(
            key.clone().mask_fill(blocked.clone(), 0.0),
            scale,
        )),
        _ => None,
    };
    let rows = b * h * t;
    let planes = planes.clone().reshape([9, d]).transpose();
    let corners: [[f32; 3]; 8] = std::array::from_fn(|corner| {
        [4, 2, 1].map(|bit| if corner & bit == 0 { -1.0 } else { 1.0 })
    });
    let corners = Tensor::<2>::from_data(corners, &theta.device()).transpose();
    let beta = match mode {
        #[cfg(feature = "double-beta-v1")]
        ExperimentalMode::DoubleBeta { .. } => effective_beta(theta.clone()),
        _ => softplus(theta.clone(), 1.0),
    }
    .reshape([1, 1]);
    let [query, key] = [query, key].map(|projected| {
        let projected = projected.mask_fill(blocked.clone(), 0.0);
        let magnitude = projected.clone().detach().abs().max_dim(3);
        let zero = magnitude.clone().equal_elem(0.0);
        let bounded = projected / magnitude.mask_fill(zero.clone(), 1.0);
        let unit = (bounded.clone()
            / bounded
                .square()
                .sum_dim(3)
                .mask_fill(zero.clone(), 1.0)
                .sqrt())
        .mask_fill(zero, 0.0);
        let hyperplanes = unit
            .reshape([rows, d])
            .matmul(planes.clone())
            .reshape([rows * 3, 3]);
        let logits = (hyperplanes.tanh() * beta.clone()).matmul(corners.clone());
        softmax(logits, 1).reshape([b, h, t, SLOTS])
    });
    #[cfg(feature = "key-norm-gate-v1")]
    let key = if let Some(weight) = key_weight {
        key * weight
    } else {
        key
    };
    // The head view is normally strided. Flex reshape materializes it when needed and
    // its adjoint maps back through the original projection without touching padding payloads.
    let value = value.reshape([b, h, t * d]).reshape(dims);
    let projected = Projected {
        query: &query,
        key: &key,
        value: &value,
        validity: Some(validity),
    };
    let remaining = budget - pre_readout;
    #[cfg(feature = "double-beta-v1")]
    if matches!(mode, ExperimentalMode::DoubleBeta { training: false }) {
        return Ok(evaluation_context(projected, remaining)?);
    }
    #[cfg(feature = "key-norm-gate-v1")]
    if matches!(
        mode,
        ExperimentalMode::UnweightedEvaluation
            | ExperimentalMode::KeyNorm {
                training: false,
                ..
            }
    ) {
        return Ok(evaluation_context(projected, remaining)?);
    }
    Ok(training_context(projected, remaining)?)
}

#[cfg(all(test, feature = "key-norm-gate-v1"))]
mod key_norm_tests {
    use super::*;

    #[test]
    fn key_norm_layer_admits_the_exact_budget_and_masks_poison_before_the_gate() {
        let dims = [1, 1, 3, 2];
        let device = Device::flex();
        let build = |tail| {
            [
                Tensor::from_data([[[[1.0_f32, 0.0], [1.0, 0.0], [tail, tail]]]], &device),
                Tensor::from_data([[[[1.0_f32, 0.0], [2.0, 0.0], [tail, tail]]]], &device),
                Tensor::from_data([[[[0.0_f32, 2.0], [1.0, 0.0], [tail, tail]]]], &device),
            ]
        };
        let planes = Tensor::ones([3, 3, 2], &device);
        let theta = Tensor::from_data([0.54_f32], &device);
        let mask = Tensor::from_data([[true, true, false]], &device);
        let budget = checked_reference_dimensions(dims, [3, 3, 2], None, true, usize::MAX)
            .unwrap()
            .estimated_bytes
            + dims.into_iter().product::<usize>() * size_of::<f32>()
            + crate::key_norm_gate::scratch_bytes(dims).unwrap()
            + evaluation_workspace(dims).unwrap();
        let mode = ExperimentalMode::KeyNorm {
            scale: 1.0,
            training: false,
        };
        let error = experimental_context(
            build(f32::NAN),
            &planes,
            &theta,
            &mask,
            dims,
            budget - 1,
            mode,
        )
        .unwrap_err();
        assert!(matches!(
            error.downcast_ref::<ReferenceInputError>(),
            Some(ReferenceInputError::BudgetExceeded { estimated_bytes, budget_bytes })
                if *estimated_bytes == budget && *budget_bytes == budget - 1
        ));
        let values = |tail| {
            experimental_context(build(tail), &planes, &theta, &mask, dims, budget, mode)
                .unwrap()
                .to_data()
                .try_to_vec::<f32>()
                .unwrap()
        };
        assert_eq!(values(f32::NAN), values(7.0));
        // The visible keys have the same direction and distinct norms, so post-softmax
        // weighting must add a relative difference that would cancel before normalization.
        for (actual, expected) in
            values(0.0)
                .into_iter()
                .zip([0.0, 2.0, 1.3 / 2.3, 2.0 / 2.3, 0.0, 0.0])
        {
            assert!((actual - expected).abs() < 2.0e-6);
        }
    }
}
