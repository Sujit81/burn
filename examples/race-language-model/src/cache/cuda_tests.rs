//! Deferred verification of the CUDA cache entry point from CPU-authored native exports.

use std::fs;

use burn::module::Module;

use super::tests::{
    FIXED, LEARNED, PoisonToken, REPO, Scratch, SetTheta, TOKENIZER, fixture_decoder, fp32,
    fp32_bits, prefilled,
};
use super::*;
use crate::artifact::save_model_bundle;
use crate::race::ReferenceInputError;

const MAX_POSITIONS: usize = 8;
const PROMPT: [u32; MAX_POSITIONS] = [1, 14, 29, 8, 41, 5, 2, 16];

fn assert_close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() <= 2e-4 + 2e-4 * expected.abs(),
            "element {index}: {actual} versus {expected}"
        );
    }
}

fn assert_prefix(actual: &CacheSession, expected: &CacheSession) {
    assert_eq!(actual.position(), expected.position());
    assert_eq!(actual.summaries().len(), expected.summaries().len());
    for (actual, expected) in actual.summaries().iter().zip(expected.summaries()) {
        assert_close(&fp32(actual.mass()), &fp32(expected.mass()));
        assert_close(
            &fp32(actual.weighted_values()),
            &fp32(expected.weighted_values()),
        );
    }
}

fn cache_bits(session: &CacheSession, device: &Device) -> Vec<(Vec<u32>, Vec<u32>)> {
    let layout = session.model().layout();
    assert_eq!(layout.layers, 2);
    assert_eq!(session.summaries().len(), layout.layers);
    let rows: Vec<_> = session
        .summaries()
        .iter()
        .map(|state| {
            assert!(valid_output(
                state.mass(),
                [1, layout.heads, layout.slots],
                device
            ));
            assert!(valid_output(
                state.weighted_values(),
                [1, layout.heads, layout.slots, layout.head_dim],
                device
            ));
            (fp32_bits(state.mass()), fp32_bits(state.weighted_values()))
        })
        .collect();
    let elements: usize = rows
        .iter()
        .map(|(mass, weighted)| mass.len() + weighted.len())
        .sum();
    assert_eq!(elements * DType::F32.size(), layout.logical_bytes);
    assert_eq!(layout.logical_bytes, 384);
    rows
}

#[test]
#[ignore = "Requires a CUDA device and authorization for deferred runtime validation"]
fn cuda_cache_matches_flex_for_all_profiles_through_capacity_and_reset() {
    let scratch = Scratch::create();
    for (index, attention) in [FIXED, LEARNED, REPO].into_iter().enumerate() {
        let path = scratch.0.join(index.to_string());
        let source = fixture_decoder(attention, MAX_POSITIONS).map(&mut SetTheta);
        save_model_bundle(&path, &source, TOKENIZER).unwrap();
        let cuda = VerifiedRaceModel::load_cuda(&path, 0).unwrap();
        let flex = VerifiedRaceModel::load(&path).unwrap();
        let device = cuda.device();
        assert_eq!(device, Device::cuda(0));
        assert_eq!(cuda.identity(), flex.identity());
        assert_eq!(cuda.run_config(), flex.run_config());
        assert_eq!(cuda.layout(), flex.layout());
        assert!(!cuda.same_instance(&flex));

        let input = Tensor::from_data([PROMPT.map(i64::from)], (&flex.device(), DType::I64));
        let full = fp32(&flex.0.decoder.forward(input, None, 0).unwrap());
        let vocab = flex.run_config().model.vocab_size;
        let mut session = cuda.open_session(SessionId(5)).unwrap();
        let stamp = session.stamp();
        assert!(matches!(
            flex.validate_append(&session, &stamp, 1),
            Err(CacheError::WrongModel)
        ));
        let same_id = cuda.open_session(SessionId(5)).unwrap();
        assert!(matches!(
            cuda.validate_append(&same_id, &stamp, 1),
            Err(CacheError::WrongSession)
        ));
        cache_bits(&session, &device);

        for end in [2, 5, 7, MAX_POSITIONS] {
            let start = session.position();
            let stamp = session.stamp();
            let logits = match end - start {
                _ if start == 0 => cuda.prefill(
                    &mut session,
                    &stamp,
                    &PROMPT[1..end],
                    BosPolicy::PrependIfMissing,
                ),
                1 => cuda.decode_one(&mut session, &stamp, PROMPT[start]),
                _ => cuda.append(&mut session, &stamp, &PROMPT[start..end]),
            }
            .unwrap();
            assert_eq!(logits.dims(), [1, vocab]);
            assert_eq!(logits.dtype(), DType::F32);
            assert_eq!(logits.device(), device);
            assert_close(&fp32(&logits), &full[(end - 1) * vocab..end * vocab]);
            assert_eq!(session.position(), end);
            assert_prefix(&session, &prefilled(&flex, 6, &PROMPT[..end]));
            cache_bits(&session, &device);
        }

        let committed = cache_bits(&session, &device);
        let stale = session.stamp();
        assert!(matches!(
            cuda.decode_one(&mut session, &stale, 17),
            Err(PrefillError::Cache(CacheError::PositionLimit {
                end: 9,
                limit: MAX_POSITIONS
            }))
        ));
        assert_eq!(session.position(), MAX_POSITIONS);
        assert_eq!(cache_bits(&session, &device), committed);
        session.reset().unwrap();
        assert_eq!(session.position(), 0);
        for (mass, weighted) in cache_bits(&session, &device) {
            assert!(mass.into_iter().chain(weighted).all(|bits| bits == 0));
        }
        assert!(matches!(
            cuda.decode_one(&mut session, &stale, 17),
            Err(PrefillError::Cache(CacheError::StaleGeneration))
        ));
        let stamp = session.stamp();
        let logits = cuda
            .prefill(&mut session, &stamp, &PROMPT, BosPolicy::AsProvided)
            .unwrap();
        assert_close(&fp32(&logits), &full[(MAX_POSITIONS - 1) * vocab..]);
        assert_prefix(&session, &prefilled(&flex, 6, &PROMPT));
    }
}

#[test]
#[ignore = "Requires a CUDA device and authorization for deferred runtime validation"]
fn cuda_cache_rejects_multiple_active_requests_and_rolls_back_a_poisoned_append() {
    let scratch = Scratch::create();
    let path = scratch.0.join("poisoned");
    let source = fixture_decoder(LEARNED, MAX_POSITIONS)
        .map(&mut SetTheta)
        .map(&mut PoisonToken(63));
    save_model_bundle(&path, &source, TOKENIZER).unwrap();
    let model = VerifiedRaceModel::load_cuda(&path, 0).unwrap();
    let device = model.device();
    let mut first = prefilled(&model, 1, &[1, 3]);
    let mut second = prefilled(&model, 2, &[1, 11, 12]);
    let stamps = [first.stamp(), second.stamp()];
    let committed = [cache_bits(&first, &device), cache_bits(&second, &device)];

    assert!(matches!(
        model.append_batch(&mut [
            BatchChunk {
                session: &mut first,
                stamp: &stamps[0],
                tokens: &[4]
            },
            BatchChunk {
                session: &mut second,
                stamp: &stamps[1],
                tokens: &[13]
            },
        ]),
        Err(PrefillError::Cache(CacheError::UnsupportedCudaBatch {
            active: 2
        }))
    ));
    assert!(matches!(
        model.append_batch(&mut [
            BatchChunk {
                session: &mut first,
                stamp: &stamps[0],
                tokens: &[]
            },
            BatchChunk {
                session: &mut second,
                stamp: &stamps[1],
                tokens: &[63]
            },
        ]),
        Err(PrefillError::NonfiniteOutput)
    ));
    assert_eq!((first.position(), second.position()), (2, 3));
    assert_eq!(
        [cache_bits(&first, &device), cache_bits(&second, &device)],
        committed
    );

    let logits = model
        .append_batch(&mut [
            BatchChunk {
                session: &mut first,
                stamp: &stamps[0],
                tokens: &[],
            },
            BatchChunk {
                session: &mut second,
                stamp: &stamps[1],
                tokens: &[13],
            },
        ])
        .unwrap();
    assert!(logits[0].is_none());
    let flex = VerifiedRaceModel::load(&path).unwrap();
    let mut expected = flex.open_session(SessionId(3)).unwrap();
    let stamp = expected.stamp();
    let expected_logits = flex
        .prefill(
            &mut expected,
            &stamp,
            &[1, 11, 12, 13],
            BosPolicy::AsProvided,
        )
        .unwrap();
    assert_close(&fp32(logits[1].as_ref().unwrap()), &fp32(&expected_logits));
    assert_prefix(&second, &expected);
    assert_eq!(first.position(), 2);
    assert_eq!(cache_bits(&first, &device), committed[0]);
}

#[test]
#[ignore = "Requires the CUDA feature for deferred source acceptance"]
fn cuda_loader_rejects_exact_and_corrupt_exports_before_device_selection() {
    let scratch = Scratch::create();
    let exact = scratch.0.join("exact");
    save_model_bundle(
        &exact,
        &fixture_decoder(AttentionConfig::Exact {}, MAX_POSITIONS),
        TOKENIZER,
    )
    .unwrap();
    let error = VerifiedRaceModel::load_cuda(&exact, usize::MAX).unwrap_err();
    assert!(matches!(
        error.downcast_ref::<CacheError>(),
        Some(CacheError::UnsupportedAttention)
    ));

    let corrupt = scratch.0.join("corrupt");
    save_model_bundle(&corrupt, &fixture_decoder(FIXED, MAX_POSITIONS), TOKENIZER).unwrap();
    let record = corrupt.join("model.bpk");
    let mut bytes = fs::read(&record).unwrap();
    bytes[0] ^= 1;
    fs::write(record, bytes).unwrap();
    let error = VerifiedRaceModel::load_cuda(&corrupt, usize::MAX).unwrap_err();
    assert!(
        error.to_string().contains("model.bpk") && error.to_string().contains("checksum mismatch")
    );
}

#[test]
#[ignore = "Requires the CUDA feature and authorization for deferred device discovery"]
fn cuda_loader_rejects_an_unavailable_index_for_a_valid_export() {
    let scratch = Scratch::create();
    let path = scratch.0.join("valid");
    save_model_bundle(&path, &fixture_decoder(FIXED, MAX_POSITIONS), TOKENIZER).unwrap();

    let outside_wire_range = usize::from(u16::MAX) + 1;
    let error = VerifiedRaceModel::load_cuda(&path, outside_wire_range).unwrap_err();
    assert!(matches!(
        error.downcast_ref::<ModelError>(),
        Some(ModelError::Reference(
            ReferenceInputError::UnsupportedCudaDevice {
                tensor: "model",
                ..
            }
        ))
    ));

    let unexposed = usize::from(u16::MAX);
    let error = VerifiedRaceModel::load_cuda(&path, unexposed).unwrap_err();
    assert!(matches!(
        error.downcast_ref::<CacheError>(),
        Some(CacheError::CudaDeviceUnavailable {
            index,
            reason: DeviceUnavailable::NoSuchDevice { .. },
        }) if *index == unexposed
    ));
}

#[cfg(target_pointer_width = "64")]
#[test]
#[ignore = "Requires the CUDA feature for deferred source acceptance"]
fn cuda_loader_rejects_an_oversized_rolling_summary_before_device_selection() {
    let scratch = Scratch::create();
    let path = scratch.0.join("oversized-summary");
    // Small weight tensors still describe 2^28 buckets. The rolling U tensor needs
    // 2^32 bytes, beyond the CUDA kernel's checked addressing range.
    let attention = AttentionConfig::RacePaperRatio {
        semantics_version: 1,
        tables: 1,
        planes_per_table: 28,
        beta: crate::config::PaperBeta::Fixed {},
    };
    let mut config = super::tests::fixture_config(attention, 1);
    config.execution.reference_budget_bytes = Some(usize::MAX);
    let source = Decoder::init(&config, &Device::flex(), 46, 91).unwrap();
    save_model_bundle(&path, &source, TOKENIZER).unwrap();
    let error = VerifiedRaceModel::load_cuda(&path, usize::MAX).unwrap_err();
    assert!(matches!(
        error.downcast_ref::<ModelError>(),
        Some(ModelError::Reference(ReferenceInputError::SizeOverflow))
    ));
}
