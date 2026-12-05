//! Optimizer selection for the standalone trial.

use std::error::Error;

use burn::{
    module::{Module, ModuleVisitor, Param, ParamGroup, ParamId},
    optim::{AdamWConfig, AdjustLrFn, ModuleOptimizer, MuonConfig, decay::WeightDecayConfig},
    serde::{Deserialize, Serialize},
    tensor::Tensor,
};
use clap::ValueEnum;

use super::{OPTIONS, default_optimizer_config};
use crate::model::Decoder;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize, ValueEnum)]
#[serde(crate = "burn::serde", rename_all = "snake_case")]
pub enum TrialOptimizer {
    #[default]
    Adamw,
    Muon,
}

impl TrialOptimizer {
    pub(super) fn is_adamw(&self) -> bool {
        *self == Self::Adamw
    }
}

#[derive(Default, Serialize)]
#[serde(crate = "burn::serde")]
pub(super) struct ParameterCounts {
    muon_tensors: usize,
    muon_parameters: usize,
    adamw_tensors: usize,
    adamw_parameters: usize,
    frozen_tensors: usize,
    frozen_parameters: usize,
}

pub(super) struct Configured {
    pub instance: ModuleOptimizer,
    pub counts: ParameterCounts,
    pub config: Option<serde_json::Value>,
}

pub(super) fn configure(
    kind: TrialOptimizer,
    model: &Decoder,
) -> Result<Configured, Box<dyn Error>> {
    let instance = AdamWConfig::new().init();
    let eligible = if kind.is_adamw() {
        Vec::new()
    } else {
        model.muon_hidden_matrix_ids()
    };
    let counts = parameter_counts(model, &eligible);
    if kind.is_adamw() {
        return Ok(Configured {
            instance,
            counts,
            config: None,
        });
    }
    if counts.muon_tensors != eligible.len() || eligible.is_empty() {
        return Err("trial Muon requires every designated matrix to be trainable".into());
    }
    // Keep control base LR and decay. Burn applies the shape adjustment to the
    // Muon update while all other trainable parameters use default AdamW.
    let muon = MuonConfig::new()
        .with_adjust_lr_fn(AdjustLrFn::MatchRmsAdamW)
        .with_weight_decay(Some(WeightDecayConfig::new(1e-4)));
    let config = serde_json::json!({
        "kind": "muon_with_adamw",
        "base_learning_rate": OPTIONS.step.learning_rate,
        "muon": muon,
        "fallback_adamw": default_optimizer_config()?,
        "muon_group": ["query.weight", "key.weight", "value.weight", "output.weight", "ffn_in.weight", "ffn_out.weight"],
    });
    Ok(Configured {
        instance: instance.with_group(ParamGroup::from_ids(eligible), muon.build(), None),
        counts,
        config: Some(config),
    })
}

fn parameter_counts(model: &Decoder, eligible: &[ParamId]) -> ParameterCounts {
    struct Count<'a> {
        eligible: &'a [ParamId],
        counts: ParameterCounts,
    }
    impl ModuleVisitor for Count<'_> {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            let elements = param.lazy_shape().num_elements();
            let counts = &mut self.counts;
            let (tensors, parameters) = if !param.is_require_grad() {
                (&mut counts.frozen_tensors, &mut counts.frozen_parameters)
            } else if self.eligible.contains(&param.id) {
                assert_eq!(D, 2, "only hidden matrices may enter Muon");
                (&mut counts.muon_tensors, &mut counts.muon_parameters)
            } else {
                (&mut counts.adamw_tensors, &mut counts.adamw_parameters)
            };
            *tensors += 1;
            *parameters += elements;
        }
    }
    let mut visitor = Count {
        eligible,
        counts: ParameterCounts::default(),
    };
    model.visit(&mut visitor);
    visitor.counts
}

#[cfg(test)]
mod tests {
    use burn::{optim::GradientsParams, tensor::Device};

    use super::*;
    use crate::config::{AttentionConfig, PaperBeta, RunConfig};

    fn values(model: &Decoder) -> Vec<(ParamId, bool, Vec<u32>)> {
        #[derive(Default)]
        struct Tensors(Vec<(ParamId, bool, Vec<u32>)>);
        impl ModuleVisitor for Tensors {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                let values = param.val().into_data().try_to_vec::<f32>().unwrap();
                self.0.push((
                    param.id,
                    param.is_require_grad(),
                    values.into_iter().map(f32::to_bits).collect(),
                ));
            }
        }
        let mut tensors = Tensors::default();
        model.visit(&mut tensors);
        tensors.0
    }

    #[test]
    fn grouped_muon_changes_only_hidden_matrix_updates_relative_to_adamw() {
        let config = RunConfig {
            attention: AttentionConfig::RacePaperRatio {
                semantics_version: 1,
                tables: 3,
                planes_per_table: 3,
                beta: PaperBeta::Learned {},
            },
            ..RunConfig::default()
        };
        let device = Device::flex().autodiff();
        let model = Decoder::init(&config, &device, 42, 99).unwrap();
        let before = values(&model);
        let eligible = model.muon_hidden_matrix_ids();
        let mut muon = configure(TrialOptimizer::Muon, &model).unwrap();
        let mut adamw = configure(TrialOptimizer::Adamw, &model).unwrap();
        assert_eq!(muon.counts.muon_tensors, 12);
        assert_eq!(muon.counts.muon_parameters, 65_536);
        assert_eq!(muon.counts.frozen_tensors, 2);
        assert_eq!(muon.counts.frozen_parameters, 288);
        assert_eq!(adamw.counts.muon_tensors, 0);
        assert_eq!(
            muon.counts.adamw_parameters + muon.counts.muon_parameters,
            adamw.counts.adamw_parameters
        );
        assert_eq!(
            muon.config.as_ref().unwrap()["muon"]["adjust_lr_fn"],
            "MatchRmsAdamW"
        );

        let gradients = || {
            let input = Tensor::from_data([[1i32, 3, 4, 8, 5, 2]], &device);
            let value = model.forward(input, None, 0).unwrap().square().mean();
            GradientsParams::from_grads(value.backward(), &model)
        };
        let a = adamw.instance.step(0.003, model.clone(), gradients());
        let m = muon.instance.step(0.003, model.clone(), gradients());
        let mut different = 0;
        for (((id, active, initial), (aid, _, a)), (mid, _, m)) in
            before.into_iter().zip(values(&a)).zip(values(&m))
        {
            assert_eq!(id, aid);
            assert_eq!(id, mid);
            assert!(m.iter().all(|&bits| f32::from_bits(bits).is_finite()));
            if eligible.contains(&id) {
                assert!(active);
                assert_ne!(m, a);
                different += 1;
            } else {
                assert_eq!(m, a);
                if !active {
                    assert_eq!(m, initial);
                }
            }
        }
        assert_eq!(different, 12);
    }
}
