use super::super::{
    causal_forward, native_flex_backward::BACKWARD_CHUNK_TOKENS, native_flex_training_context,
};
use super::*;
use burn::tensor::TensorData;

const BUDGET: usize = 1 << 20;

fn fixture_inputs(device: &Device) -> [Tensor<4>; 3] {
    [QUERY, KEY, VALUE].map(|rows| Tensor::from_data([[rows]], (device, DType::F32)))
}

fn theta(device: &Device) -> Tensor<1> {
    Tensor::from_data([THETA_INITIAL as f32], (device, DType::F32))
}

fn backward(context: Tensor<4>, adjoints: Tensor<4>) -> Gradients {
    (context * adjoints).sum().backward()
}

#[test]
fn native_training_matches_pinned_f64_gradients_for_all_profiles() {
    let device = Device::flex().autodiff();
    let planes = Tensor::from_data(PLANES, (&device, DType::F32));
    let theta = theta(&device).require_grad();
    for (profile, readout, expected) in [
        (
            "fixed PaperRatio",
            ReferenceReadout::Fixed(RaceMode::PaperRatio),
            &PAPER_QKV,
        ),
        (
            "learned PaperRatio",
            ReferenceReadout::LearnedPaperRatio(&theta),
            &PAPER_QKV,
        ),
        (
            "RepoBucketMean",
            ReferenceReadout::Fixed(RaceMode::RepoBucketMean),
            &REPO_QKV,
        ),
    ] {
        let inputs = fixture_inputs(&device).map(Tensor::require_grad);
        let output =
            native_flex_training_context(inputs.clone(), &planes, None, readout, BUDGET).unwrap();
        let grads = backward(
            output,
            Tensor::from_data([[ADJOINTS]], (&device, DType::F32)),
        );
        assert_qkv(profile, &inputs, &grads, expected);
        if matches!(readout, ReferenceReadout::LearnedPaperRatio(_)) {
            let error = assert_close("theta", &grad(&theta, &grads), &[PAPER_THETA]);
            eprintln!("{profile} native theta max absolute error: {error:.3e}");
        }
    }
}

#[test]
fn native_training_registers_only_tracked_parents_and_supports_theta_alone() {
    let plain = Device::flex();
    let device = plain.clone().autodiff();
    let planes = Tensor::from_data(PLANES, (&plain, DType::F32));
    let adjoints = Tensor::from_data([[ADJOINTS]], (&plain, DType::F32));
    for tracked in 0..=3 {
        let mut inputs = fixture_inputs(&plain);
        if tracked < inputs.len() {
            inputs[tracked] = inputs[tracked].clone().autodiff().require_grad();
        }
        let theta = if tracked == 3 {
            theta(&device).require_grad()
        } else {
            theta(&plain)
        };
        let output = native_flex_training_context(
            inputs.clone(),
            &planes,
            None,
            ReferenceReadout::LearnedPaperRatio(&theta),
            BUDGET,
        )
        .unwrap();
        assert!(output.is_tracked());
        let grads = backward(output, adjoints.clone());
        for (index, input) in inputs.iter().enumerate() {
            if index == tracked {
                assert_close("tracked parent", &grad(input, &grads), &PAPER_QKV[index]);
            } else {
                assert!(input.grad(&grads).is_none());
            }
        }
        if tracked == 3 {
            assert_close("tracked theta", &grad(&theta, &grads), &[PAPER_THETA]);
        } else {
            assert!(theta.grad(&grads).is_none());
        }
    }
}

fn maximum_error(actual: &[f32], expected: &[f32]) -> f32 {
    assert_eq!(actual.len(), expected.len());
    actual
        .iter()
        .zip(expected)
        .fold(0.0f32, |maximum, (&a, &b)| {
            assert!(a.is_finite() && b.is_finite());
            maximum.max((a - b).abs())
        })
}

#[test]
fn native_training_matches_composed_across_replayed_chunks_and_poisoned_padding() {
    const TOKENS: usize = BACKWARD_CHUNK_TOKENS + 5;
    const VALID: usize = TOKENS - 2;
    const DIMS: [usize; 4] = [2, 2, TOKENS, 3];
    const CONTEXT_ATOL: f32 = 3.0e-6;
    const GRADIENT_ATOL: f32 = 2.0e-5;

    let device = Device::flex().autodiff();
    let planes = Tensor::from_data(PLANES, (&device, DType::F32));
    let validity = Tensor::from_data(
        [
            std::array::from_fn::<_, TOKENS, _>(|position| position < VALID),
            [false; TOKENS],
        ],
        &device,
    );
    let inputs = || {
        [0, 1, 2].map(|input| {
            let values = (0..DIMS.iter().product::<usize>())
                .map(|cell| {
                    let token = (cell / 3) % TOKENS;
                    if cell >= 2 * TOKENS * 3 || token >= VALID {
                        f32::NAN
                    } else {
                        ((input * 29 + cell * 13) % 59) as f32 / 23.0 - 1.0
                    }
                })
                .collect::<Vec<_>>();
            Tensor::<4>::from_data(TensorData::new(values, DIMS), (&device, DType::F32))
                .require_grad()
        })
    };
    // Only later positions receive local adjoints, so earlier valid values depend on the suffix.
    let adjoints = (0..DIMS.iter().product::<usize>())
        .map(|cell| {
            let token = (cell / 3) % TOKENS;
            if token < BACKWARD_CHUNK_TOKENS {
                0.0
            } else {
                ((cell * 11) % 17) as f32 / 9.0 - 0.5
            }
        })
        .collect::<Vec<_>>();
    let adjoints = Tensor::from_data(TensorData::new(adjoints, DIMS), (&device, DType::F32));
    for (profile, mode, learned) in [
        ("fixed PaperRatio", RaceMode::PaperRatio, false),
        ("learned PaperRatio", RaceMode::PaperRatio, true),
        ("RepoBucketMean", RaceMode::RepoBucketMean, false),
    ] {
        let actual_inputs = inputs();
        let expected_inputs = inputs();
        let actual_theta = learned.then(|| theta(&device).require_grad());
        let expected_theta = learned.then(|| theta(&device).require_grad());
        let actual_profile = actual_theta.as_ref().map_or(
            ReferenceReadout::Fixed(mode),
            ReferenceReadout::LearnedPaperRatio,
        );
        let expected_profile = expected_theta.as_ref().map_or(
            ReferenceReadout::Fixed(mode),
            ReferenceReadout::LearnedPaperRatio,
        );
        let actual = native_flex_training_context(
            actual_inputs.clone(),
            &planes,
            Some(&validity),
            actual_profile,
            BUDGET,
        )
        .unwrap();
        let expected = causal_forward(
            expected_inputs.clone(),
            &planes,
            Some(&validity),
            expected_profile,
            BUDGET,
            None,
        )
        .unwrap()
        .context;
        let ctx_error = maximum_error(
            actual.to_data().as_slice::<f32>().unwrap(),
            expected.to_data().as_slice::<f32>().unwrap(),
        );
        assert!(ctx_error <= CONTEXT_ATOL, "{profile} context: {ctx_error}");
        let actual_grads = backward(actual, adjoints.clone());
        let expected_grads = backward(expected, adjoints.clone());
        let mut errors = [0.0; 3];
        for (index, (actual, expected)) in actual_inputs.iter().zip(&expected_inputs).enumerate() {
            let actual = grad(actual, &actual_grads);
            let expected = grad(expected, &expected_grads);
            errors[index] = maximum_error(&actual, &expected);
            assert!(
                errors[index] <= GRADIENT_ATOL,
                "{profile} QKV {index}: {}",
                errors[index]
            );
            let (streams, remainder) = actual.as_chunks::<{ TOKENS * 3 }>();
            assert!(remainder.is_empty());
            for (stream, cells) in streams.iter().enumerate() {
                let masked = if stream < 2 {
                    &cells[VALID * 3..]
                } else {
                    cells
                };
                assert!(masked.iter().all(|&value| value == 0.0));
            }
            if index == 2 {
                assert!(
                    actual[..3].iter().any(|grad| grad.abs() > 1.0e-5),
                    "{profile} early value must see a later chunk's loss"
                );
            }
        }
        let theta_error =
            actual_theta
                .as_ref()
                .zip(expected_theta.as_ref())
                .map(|(actual, expected)| {
                    let error = maximum_error(
                        &grad(actual, &actual_grads),
                        &grad(expected, &expected_grads),
                    );
                    assert!(error <= GRADIENT_ATOL, "{profile} theta: {error}");
                    error
                });
        eprintln!(
            "{profile} replay max absolute errors context={ctx_error:.3e} QKV={errors:?} theta={theta_error:?}"
        );
    }
}

#[test]
fn native_training_untracked_preserves_default_autodiff_context_and_plain_results() {
    let plain = Device::flex();
    let device = plain.clone().autodiff();
    let planes = Tensor::from_data(PLANES, (&plain, DType::F32));
    let mode = ReferenceReadout::Fixed(RaceMode::RepoBucketMean);
    let plain_output =
        native_flex_training_context(fixture_inputs(&plain), &planes, None, mode, BUDGET).unwrap();
    let ad_output =
        native_flex_training_context(fixture_inputs(&device), &planes, None, mode, BUDGET).unwrap();
    assert!(!plain_output.is_autodiff() && !plain_output.is_tracked());
    assert!(ad_output.is_autodiff() && !ad_output.is_tracked());
    assert_eq!(plain_output.device(), plain);
    assert_eq!(ad_output.device(), device);
    assert_eq!(
        ad_output.device().gradient_checkpointing_strategy(),
        Some(burn::tensor::GradientCheckpointingStrategy::Disabled)
    );
    for output in [&plain_output, &ad_output] {
        assert_eq!(output.dims(), [1, 1, VALUE.len(), VALUE[0].len()]);
        assert_eq!(output.dtype(), DType::F32);
    }
    let plain_data = plain_output.to_data();
    let ad_data = ad_output.to_data();
    let plain = plain_data.as_slice::<f32>().unwrap();
    let autodiff = ad_data.as_slice::<f32>().unwrap();
    #[cfg(not(feature = "simd"))]
    assert_eq!(plain, autodiff);
    #[cfg(feature = "simd")]
    {
        // Plain Flex uses fused SIMD softmax. Autodiff composes the same operation
        // from separate FP32 ops, including division instead of reciprocal multiplication.
        // One ULP was observed. Four allows for SIMD widths and bounds the
        // absolute error below 1e-6 at every magnitude in this fixture.
        const MAX_ULPS: u32 = 4;
        assert_eq!(plain.len(), autodiff.len());
        let mut maximum = 0;
        for (index, (&plain, &autodiff)) in plain.iter().zip(autodiff).enumerate() {
            assert!(
                plain.is_finite() && autodiff.is_finite(),
                "context index {index}"
            );
            let ulps = if plain == autodiff {
                0
            } else {
                plain.to_bits().abs_diff(autodiff.to_bits())
            };
            assert!(
                ulps <= MAX_ULPS,
                "context index {index}: {plain} versus {autodiff}, {ulps} ULP"
            );
            maximum = maximum.max(ulps);
        }
        eprintln!("SIMD RepoBucketMean plain/ad max ULP difference: {maximum}");
    }
}

#[test]
fn native_training_checks_budget_and_rejects_nondefault_autodiff() {
    let device = Device::flex().autodiff();
    let balanced = device.clone().gradient_checkpointing();
    let planes = Tensor::from_data(PLANES, (&device, DType::F32));
    let validity = Tensor::from_data([[true, true, false]], &device);
    let learned = theta(&device).require_grad();
    let mode = ReferenceReadout::LearnedPaperRatio(&learned);
    let inputs = fixture_inputs(&device).map(Tensor::require_grad);
    // Assignments 1376 + scalar beta 24 + native forward/backward/suffix 1536 + masks 6.
    let admitted = 2_942;
    let run = |inputs, budget| {
        native_flex_training_context(inputs, &planes, Some(&validity), mode, budget)
    };
    assert_eq!(
        run(inputs.clone(), admitted - 1).unwrap_err(),
        ReferenceInputError::BudgetExceeded {
            estimated_bytes: admitted,
            budget_bytes: admitted - 1,
        }
    );
    assert!(run(inputs.clone(), admitted).unwrap().is_tracked());
    let bad_theta = theta(&balanced).require_grad();
    assert!(matches!(
        native_flex_training_context(
            inputs,
            &planes,
            None,
            ReferenceReadout::LearnedPaperRatio(&bad_theta),
            BUDGET
        ),
        Err(ReferenceInputError::UnsupportedNativeTrainingDevice {
            tensor: "theta",
            ..
        })
    ));
}

#[test]
fn native_training_zero_overlap_has_zero_context_and_leaf_adjoints() {
    let device = Device::flex().autodiff();
    let inputs = [1.0f32, -1.0, 5.0]
        .map(|value| Tensor::<4>::from_data([[[[value]]]], (&device, DType::F32)).require_grad());
    let planes = Tensor::from_data([[[1.0f32]]], (&device, DType::F32));
    let theta = Tensor::<1>::from_data([1_000.0f32], (&device, DType::F32)).require_grad();
    let output = native_flex_training_context(
        inputs.clone(),
        &planes,
        None,
        ReferenceReadout::LearnedPaperRatio(&theta),
        BUDGET,
    )
    .unwrap();
    assert_eq!(output.to_data().as_slice::<f32>().unwrap(), &[0.0]);
    let grads = output.sum().backward();
    for input in &inputs {
        assert_eq!(grad(input, &grads), [0.0]);
    }
    assert_eq!(grad(&theta, &grads), [0.0]);
}
