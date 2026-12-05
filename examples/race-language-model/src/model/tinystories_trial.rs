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

#[cfg(test)]
mod trained_parity;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize, ValueEnum)]
#[serde(crate = "burn::serde", rename_all = "kebab-case")]
pub enum TrialRoute {
    ExperimentalPaperRatio,
    BurnExact,
    BurnNativePaperRatio,
}

impl TrialRoute {
    pub(crate) fn check_config(self, config: &RunConfig) -> Result<(), ModelError> {
        let compatible = match self {
            Self::BurnExact => matches!(config.attention, AttentionConfig::Exact {}),
            Self::ExperimentalPaperRatio | Self::BurnNativePaperRatio => matches!(
                config.attention,
                AttentionConfig::RacePaperRatio {
                    semantics_version: 1,
                    tables: 3,
                    planes_per_table: 3,
                    beta: PaperBeta::Learned {},
                }
            ),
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
}

fn layer_error(index: usize, error: impl fmt::Display) -> ModelError {
    ModelError::TrialAttention(format!("trial attention layer {index}: {error}"))
}

fn experimental(
    [query, key, value]: [Tensor<4>; 3],
    planes: &Tensor<3>,
    theta: &Tensor<1>,
    validity: &Tensor<2, Bool>,
    dims: [usize; 4],
    budget: usize,
) -> Result<Tensor<4>, Box<dyn std::error::Error>> {
    let [b, h, t, d] = dims;
    let assignment =
        checked_reference_dimensions(dims, [3, 3, d], None, true, budget)?.estimated_bytes;
    let contiguous_values = dims
        .into_iter()
        .try_fold(size_of::<f32>(), usize::checked_mul)
        .ok_or(ReferenceInputError::SizeOverflow)?;
    let remaining = budget
        .checked_sub(assignment)
        .and_then(|left| left.checked_sub(contiguous_values))
        .unwrap_or(0);
    let workspace = training_workspace(dims)?.total_bytes;
    if workspace > remaining {
        return Err(ReferenceInputError::BudgetExceeded {
            estimated_bytes: assignment
                .checked_add(contiguous_values)
                .and_then(|n| n.checked_add(workspace))
                .ok_or(ReferenceInputError::SizeOverflow)?,
            budget_bytes: budget,
        }
        .into());
    }

    let blocked = validity.clone().bool_not().reshape([b, 1, t, 1]);
    let rows = b * h * t;
    let planes = planes.clone().reshape([9, d]).transpose();
    let corners: [[f32; 3]; 8] = std::array::from_fn(|corner| {
        [4, 2, 1].map(|bit| if corner & bit == 0 { -1.0 } else { 1.0 })
    });
    let corners = Tensor::<2>::from_data(corners, &theta.device()).transpose();
    let beta = softplus(theta.clone(), 1.0).reshape([1, 1]);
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
    // The head view is normally strided. Flex reshape materializes it when needed and
    // its adjoint maps back through the original projection without touching padding payloads.
    let value = value.reshape([b, h, t * d]).reshape(dims);
    Ok(training_context(
        Projected {
            query: &query,
            key: &key,
            value: &value,
            validity: Some(validity),
        },
        remaining,
    )?)
}
