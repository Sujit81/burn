//! Deferred Exact CUDA cache checks using the same device and an uncached reference.

use std::{any::Any, fs};

use burn::{
    backend::{Cube, ops::attention::attention_fallback},
    module::Module,
};
use burn_cubecl::{CubeBackend, tensor::CubeTensor};

use super::tests::{PoisonToken, Scratch, TOKENIZER, TOKENS, fixture, fp32, input};
use super::*;
use crate::{artifact::save_model_bundle, cache::CacheError, race::ReferenceInputError};

fn primitive<T: Any>(input: impl Any) -> T {
    let boxed: Box<dyn Any> = Box::new(input);
    *boxed
        .downcast::<T>()
        .ok()
        .expect("unfused CubeCL primitive")
}

fn uncached(model: &VerifiedExactModel, tokens: &[u32]) -> (Vec<f32>, Vec<Vec<f32>>) {
    // Reuse the verified decoder projection and RoPE traversal but explicitly call
    // the uncached fallback over exactly the supplied prefix on the CUDA device.
    let mut kv = Vec::new();
    let logits = model
        .decoder
        .infer_exact_chunk(
            input(tokens, &model.device()),
            0,
            ExactCacheDevice::Cuda,
            ExactCacheLogits::AllRows,
            |_, [query, key, value], scale| {
                kv.extend([fp32(key.clone()), fp32(value.clone())]);
                let [query, key, value] = [query, key, value].map(|tensor| {
                    primitive::<CubeTensor>(tensor.try_into_primitive::<Cube>().unwrap())
                });
                let context = attention_fallback::<CubeBackend>(
                    query,
                    key,
                    value,
                    None,
                    None,
                    AttentionModuleOptions {
                        scale: Some(scale),
                        is_causal: true,
                        ..Default::default()
                    },
                );
                Tensor::from_primitive::<Cube>(primitive(context))
            },
        )
        .unwrap();
    (fp32(logits), kv)
}

fn assert_close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() <= 2e-4 + 2e-4 * expected.abs(),
            "element {index}: {actual} versus {expected}"
        );
    }
}

fn cache_rows(session: &ExactCacheSession<'_>) -> Vec<Vec<f32>> {
    let model = session.model;
    assert_eq!(session.layers.len(), 2);
    let rows: Vec<_> = session
        .layers
        .iter()
        .flat_map(|layer| [&layer.key, &layer.value])
        .map(|tensor| {
            assert!(valid_output(tensor, &model.device(), [1, 2, 8, 2]));
            fp32(tensor.clone())
        })
        .collect();
    assert_eq!(
        rows.iter().map(Vec::len).sum::<usize>() * DType::F32.size(),
        512
    );
    assert_eq!(model.logical_cache_bytes(), 512);
    rows
}

fn cache_bits(session: &ExactCacheSession<'_>) -> Vec<Vec<u32>> {
    cache_rows(session)
        .into_iter()
        .map(|row| row.into_iter().map(f32::to_bits).collect())
        .collect()
}

fn assert_kv_prefix(session: &ExactCacheSession<'_>, reference: &[Vec<f32>]) {
    let position = session.position();
    let rows = cache_rows(session);
    assert_eq!(rows.len(), reference.len());
    for (actual, expected) in rows.iter().zip(reference) {
        for (actual, expected) in actual
            .as_chunks::<16>()
            .0
            .iter()
            .zip(expected.chunks_exact(2 * position))
        {
            assert_close(&actual[..2 * position], expected);
            assert!(
                actual[2 * position..]
                    .iter()
                    .all(|value| value.to_bits() == 0)
            );
        }
    }
}

#[test]
#[ignore = "Requires an unfused CUDA device and authorization for deferred runtime validation"]
fn cuda_exact_all_and_last_rows_match_uncached_at_irregular_boundaries() {
    let scratch = Scratch::create();
    let path = scratch.0.join("exact");
    save_model_bundle(&path, &fixture(AttentionConfig::Exact {}), TOKENIZER).unwrap();
    let cuda = VerifiedExactModel::load_cuda(&path, 0).unwrap();
    let flex = VerifiedExactModel::load(&path).unwrap();
    assert_eq!(cuda.device(), Device::cuda(0));
    assert_eq!(cuda.identity(), flex.identity());
    assert_eq!(cuda.run_config(), flex.run_config());
    let vocab = cuda.run_config().model.vocab_size;
    let mut all = cuda.open_session().unwrap();
    let mut last = cuda.open_session().unwrap();
    let isolation = cuda.open_session().unwrap();
    let empty = cache_bits(&isolation);
    assert!(empty.iter().flatten().all(|&value| value == 0));
    for end in [2, 5, 6, 8] {
        let start = all.position();
        let tokens = &TOKENS[start..end];
        let logits = all.append(tokens).unwrap();
        let boundary = last.append_last(tokens).unwrap();
        assert_eq!(logits.dims(), [1, tokens.len(), vocab]);
        assert_eq!(boundary.dims(), [1, vocab]);
        assert_eq!(logits.device(), cuda.device());
        assert_eq!(boundary.device(), cuda.device());
        let (expected, kv) = uncached(&cuda, &TOKENS[..end]);
        assert_close(&fp32(logits), &expected[start * vocab..]);
        assert_close(&fp32(boundary), &expected[(end - 1) * vocab..]);
        assert_eq!(all.position(), end);
        assert_eq!(last.position(), end);
        assert_kv_prefix(&all, &kv);
        assert_kv_prefix(&last, &kv);
    }
    let committed = cache_bits(&last);
    assert!(matches!(
        last.append_last(&[17]),
        Err(ExactCacheError::PositionLimit {
            start: 8,
            limit: 8,
            ..
        })
    ));
    assert_eq!(last.position(), TOKENS.len());
    assert_eq!(cache_bits(&last), committed);
    assert_eq!(isolation.position(), 0);
    assert_eq!(cache_bits(&isolation), empty);
}

#[test]
#[ignore = "Requires an unfused CUDA device and authorization for deferred runtime validation"]
fn cuda_exact_last_row_rejects_poison_without_mutating_the_full_backing() {
    let scratch = Scratch::create();
    let path = scratch.0.join("poison");
    let source = fixture(AttentionConfig::Exact {}).map(&mut PoisonToken);
    save_model_bundle(&path, &source, TOKENIZER).unwrap();
    let model = VerifiedExactModel::load_cuda(&path, 0).unwrap();
    let mut session = model.open_session().unwrap();
    session.append(&[1, 3]).unwrap();
    // Snapshot bits only. Do not retain extra GPU handles that could mask an aliasing bug.
    let committed = cache_bits(&session);
    assert!(matches!(
        session.append_last(&[0]),
        Err(ExactCacheError::PaddingToken { index: 0 })
    ));
    assert!(matches!(
        session.append_last(&[64]),
        Err(ExactCacheError::TokenOutsideVocabulary { id: 64, .. })
    ));
    assert!(matches!(
        session.append_last(&[4, 63]),
        Err(ExactCacheError::NonfiniteOutput)
    ));
    assert_eq!(session.position(), 2);
    assert_eq!(cache_bits(&session), committed);
    let retry = session.append_last(&[4, 5]).unwrap();
    let (expected, kv) = uncached(&model, &[1, 3, 4, 5]);
    assert_close(&fp32(retry), &expected[3 * 64..]);
    assert_eq!(session.position(), 4);
    assert_kv_prefix(&session, &kv);
}

#[test]
#[ignore = "Requires the CUDA feature and authorization for deferred admission validation"]
fn cuda_exact_loader_rejects_wrong_artifact_and_bad_device_before_transfer() {
    let scratch = Scratch::create();
    let exact = scratch.0.join("exact");
    save_model_bundle(&exact, &fixture(AttentionConfig::Exact {}), TOKENIZER).unwrap();
    let invalid_index = usize::from(u16::MAX) + 1;
    let error = VerifiedExactModel::load_cuda(&exact, invalid_index).unwrap_err();
    assert!(matches!(
        error.downcast_ref::<ModelError>(),
        Some(ModelError::Reference(
            ReferenceInputError::UnsupportedCudaDevice {
                tensor: "model",
                ..
            }
        ))
    ));

    let missing_index = usize::from(u16::MAX);
    let error = VerifiedExactModel::load_cuda(&exact, missing_index).unwrap_err();
    assert!(
        matches!(error.downcast_ref::<CacheError>(), Some(CacheError::CudaDeviceUnavailable { index, .. }) if *index == missing_index)
    );

    let race = scratch.0.join("race");
    save_model_bundle(&race, &fixture(RunConfig::default().attention), TOKENIZER).unwrap();
    let error = VerifiedExactModel::load_cuda(&race, invalid_index).unwrap_err();
    assert!(matches!(
        error.downcast_ref::<ExactCacheError>(),
        Some(ExactCacheError::UnsupportedAttention)
    ));

    let record = exact.join("model.bpk");
    let mut bytes = fs::read(&record).unwrap();
    bytes[0] ^= 1;
    fs::write(record, bytes).unwrap();
    let error = VerifiedExactModel::load_cuda(&exact, invalid_index).unwrap_err();
    assert!(
        error.to_string().contains("model.bpk") && error.to_string().contains("checksum mismatch")
    );
}
