//! Read-only diagnostics for the provided decoder and its native Flex training route.

use std::{
    path::PathBuf,
    sync::atomic::{AtomicUsize, Ordering},
};

use burn::{
    module::{Module, ModuleVisitor, Param},
    optim::{AdamWConfig, GradientsParams},
    tensor::{Device, Gradients, Tensor},
};

use crate::{
    artifact::save_model_bundle,
    batch::{InputMode, TokenBatcher},
    cache::{SessionId, VerifiedRaceModel},
    config::{AttentionConfig, PaperBeta, RunConfig},
    inference::BosPolicy,
    model::Decoder,
    training::next_token_nll,
};

use super::{fixtures::values, tests::close};

fn learned_config() -> RunConfig {
    let mut config = RunConfig {
        attention: AttentionConfig::RacePaperRatio {
            semantics_version: 1,
            tables: 3,
            planes_per_table: 3,
            beta: PaperBeta::Learned {},
        },
        ..RunConfig::default()
    };
    config.model.width = 8;
    config.model.heads = 2;
    config.model.kv_heads = 2;
    config.model.head_dim = 4;
    config.model.rotary_dim = 4;
    config.model.ffn_width = 13;
    config
}

struct Parameter {
    shape: Vec<usize>,
    value: Vec<f32>,
    grad: Option<Vec<f32>>,
}

fn parameters(model: &Decoder, gradients: Option<&Gradients>) -> Vec<Parameter> {
    struct Capture<'a> {
        gradients: Option<&'a Gradients>,
        parameters: Vec<Parameter>,
    }

    impl ModuleVisitor for Capture<'_> {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            let tensor = param.val();
            let grad = self
                .gradients
                .and_then(|grad| tensor.grad(grad))
                .map(values);
            self.parameters.push(Parameter {
                shape: tensor.dims().to_vec(),
                value: values(tensor),
                grad,
            });
        }
    }
    let mut capture = Capture {
        gradients,
        parameters: Vec::new(),
    };
    model.visit(&mut capture);
    capture.parameters
}

#[test]
fn supplied_native_decoder_matches_composed_loss_gradients_and_one_update() {
    let config = learned_config();
    let device = Device::flex().autodiff();
    let make = || Decoder::init(&config, &device, 42, 99).unwrap();
    let composed = make();
    let native = make();
    let batch = TokenBatcher {
        width: 33,
        vocab_size: 64,
        pad_id: 0,
        input_mode: InputMode::Paired,
    }
    .collate(
        &[
            (1..=34).collect::<Vec<_>>(),
            (2..=21).rev().collect::<Vec<_>>(),
        ],
        &device,
    )
    .unwrap();
    let start = 7;
    let expected = composed
        .forward(batch.inputs.clone(), Some(&batch.input_validity), start)
        .unwrap();
    let actual = native
        .forward_native_training(batch.inputs.clone(), Some(&batch.input_validity), start)
        .unwrap();
    close(&values(actual.clone()), &values(expected.clone()));
    let actual = next_token_nll(actual, &batch).unwrap();
    let expected = next_token_nll(expected, &batch).unwrap();
    assert_eq!(actual.supervised_count, expected.supervised_count);
    close(&values(actual.sum), &values(expected.sum));
    close(&values(actual.mean.clone()), &values(expected.mean.clone()));
    let ag = actual.mean.backward();
    let eg = expected.mean.backward();
    let native_before = parameters(&native, Some(&ag));
    let composed_before = parameters(&composed, Some(&eg));
    let mut learned = 0;
    let mut frozen = 0;
    for (actual, expected) in native_before.iter().zip(&composed_before) {
        assert_eq!(actual.shape, expected.shape);
        assert_eq!(actual.value, expected.value);
        if actual.shape == [3, 3, 4] {
            frozen += 1;
            assert!(actual.grad.is_none() && expected.grad.is_none());
        } else {
            let ag = actual.grad.as_ref().unwrap();
            let eg = expected.grad.as_ref().unwrap();
            close(ag, eg);
            if actual.shape == [1] {
                learned += 1;
                assert!(ag[0].abs() > 1e-7);
            }
        }
    }
    assert_eq!(learned, config.model.layers);
    assert_eq!(frozen, config.model.layers);

    let model_gradients = GradientsParams::from_grads(ag, &native);
    let expected_gradients = GradientsParams::from_grads(eg, &composed);
    let native = AdamWConfig::new()
        .init()
        .step(0.0001, native, model_gradients);
    let composed = AdamWConfig::new()
        .init()
        .step(0.0001, composed, expected_gradients);
    let native_after = parameters(&native, None);
    let composed_after = parameters(&composed, None);
    for ((actual, expected), before) in native_after.iter().zip(&composed_after).zip(native_before)
    {
        close(&actual.value, &expected.value);
        if actual.shape == [3, 3, 4] {
            assert_eq!(actual.value, before.value);
        } else if actual.shape == [1] {
            assert_ne!(actual.value, before.value);
        }
    }
}

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn supplied_cache_lifecycle_read_only_composed_and_native_oracles() {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let scratch = Scratch(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../target")
            .join(format!(
                "race-i29-cache-test-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed),
            )),
    );
    std::fs::create_dir(&scratch.0).unwrap();
    let bundle = scratch.0.join("bundle");
    let model = Decoder::init(&learned_config(), &Device::flex(), 42, 99).unwrap();
    save_model_bundle(
        &bundle,
        &model,
        include_bytes!("../../fixtures/tokenizer.json"),
    )
    .unwrap();
    let composed = VerifiedRaceModel::load(&bundle).unwrap();
    let native = VerifiedRaceModel::load_native_flex(&bundle).unwrap();
    let mut a = composed.open_session(SessionId(0)).unwrap();
    let mut b = native.open_session(SessionId(1)).unwrap();
    let (a_stamp, b_stamp) = (a.stamp(), b.stamp());
    let prompt: Vec<_> = (1..=17).collect();
    let expected = composed
        .prefill(&mut a, &a_stamp, &prompt, BosPolicy::AsProvided)
        .unwrap();
    let actual = native
        .prefill(&mut b, &b_stamp, &prompt, BosPolicy::AsProvided)
        .unwrap();
    close(&values(actual), &values(expected));
    assert_eq!((a.position(), b.position()), (17, 17));
    let (a_stamp, b_stamp) = (a.stamp(), b.stamp());
    let saved: Vec<_> = b
        .summaries()
        .iter()
        .map(|layer| values(layer.mass().clone()))
        .collect();
    assert!(native.append(&mut b, &b_stamp, &[0, 7]).is_err());
    assert_eq!(b.position(), 17);
    for (layer, saved) in b.summaries().iter().zip(saved) {
        assert_eq!(values(layer.mass().clone()), saved);
    }
    let expected = composed.append(&mut a, &a_stamp, &[9, 11, 12]).unwrap();
    let actual = native.append(&mut b, &b_stamp, &[9, 11, 12]).unwrap();
    close(&values(actual), &values(expected));
    for (actual, expected) in b.summaries().iter().zip(a.summaries()) {
        close(
            &values(actual.mass().clone()),
            &values(expected.mass().clone()),
        );
        close(
            &values(actual.weighted_values().clone()),
            &values(expected.weighted_values().clone()),
        );
    }
    b.reset().unwrap();
    assert_eq!(b.position(), 0);
    assert!(b.summaries().iter().all(|layer| {
        values(layer.mass().clone())
            .iter()
            .all(|&x| x.to_bits() == 0)
    }));
}
