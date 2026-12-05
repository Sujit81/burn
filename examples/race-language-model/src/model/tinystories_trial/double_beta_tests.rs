use super::*;

const DIMS: [usize; 4] = [1, 1, 5, 2];

fn qkv(device: &Device, future: f32) -> [Tensor<4>; 3] {
    let masked = [f32::NAN; 2];
    [
        [masked, [1.0, -0.2], [-0.2, 1.0], masked, [future, 0.75]],
        [masked, [0.3, 0.8], [-0.8, -0.2], masked, [0.7, future]],
        [masked, [1.0, -2.5], [2.5, 0.3], masked, [future, -future]],
    ]
    .map(|rows| Tensor::from_data([[rows]], device))
}

fn planes(device: &Device) -> Tensor<3> {
    Tensor::from_data(
        [
            [[0.1, 0.75], [-0.7, 0.35], [0.41, -0.55]],
            [[0.7, 0.01], [0.35, 0.95], [-0.25, 0.25]],
            [[0.25, -0.25], [0.3, -0.7], [0.2, 1.1]],
        ],
        device,
    )
}

fn compare(actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(a.is_finite() && b.is_finite());
        assert!(
            (a - b).abs() <= tolerance * (1.0 + b.abs()),
            "{index}: {a} != {b}"
        );
    }
}

fn data<const R: usize>(values: Tensor<R>) -> Vec<f32> {
    values.to_data().try_to_vec().unwrap()
}

#[test]
fn double_beta_both_assignments_and_theta_qkv_adjoints_match_the_composed_oracle() {
    for theta_value in [-0.43_f32, 0.91] {
        let device = Device::flex().autodiff();
        let mask = Tensor::from_data([[false, true, true, false, true]], &device);
        let input = qkv(&device, 0.4).map(Tensor::require_grad);
        let reference_input = qkv(&device, 0.4).map(Tensor::require_grad);
        let theta = Tensor::from_data([theta_value], &device).require_grad();
        let reference_theta = Tensor::from_data([theta_value], &device).require_grad();
        let layer_planes = planes(&device);
        let [q, k, v] = reference_input.clone();
        // 1 + exp(theta + log(2 + exp(theta))) = (1 + exp(theta))².
        // This independent transformation differentiates back to the same original theta leaf.
        let transformed = reference_theta.clone() + (reference_theta.clone().exp() + 2.0).log();
        let expected = crate::race::learned_paper_ratio_forward(
            q,
            k,
            v,
            &layer_planes,
            &transformed,
            Some(&mask),
            usize::MAX,
        )
        .unwrap()
        .context;
        let actual = experimental_context(
            input.clone(),
            &layer_planes,
            &theta,
            &mask,
            DIMS,
            usize::MAX,
            ExperimentalMode::DoubleBeta { training: true },
        )
        .unwrap();
        compare(&data(actual.clone()), &data(expected.clone()), 2e-5);

        let upstream = Tensor::from_data(
            [[[
                [0.7, -0.2],
                [-0.45, 0.3],
                [1.1, 0.8],
                [-0.5, 0.8],
                [0.34, -0.61],
            ]]],
            &device,
        );
        let gradients = (actual * upstream.clone()).sum().backward();
        let expected_gradients = (expected * upstream).sum().backward();
        for (leaf, reference) in input.iter().zip(&reference_input) {
            let gradient = data(leaf.grad(&gradients).unwrap());
            compare(
                &gradient,
                &data(reference.grad(&expected_gradients).unwrap()),
                5e-5,
            );
            assert_eq!(&gradient[0..2], [0.0; 2]);
            assert_eq!(&gradient[6..8], [0.0; 2]);
            assert!(gradient.iter().any(|x| x.abs() > 1e-4));
        }
        let theta_gradient = data(theta.grad(&gradients).unwrap());
        compare(
            &theta_gradient,
            &data(reference_theta.grad(&expected_gradients).unwrap()),
            5e-5,
        );
        assert!(theta_gradient[0].abs() > 1e-4);
        assert!(layer_planes.grad(&gradients).is_none());

        let plain = Device::flex();
        let plain_theta = Tensor::from_data([theta_value], &plain);
        let mask = Tensor::from_data([[false, true, true, false, true]], &plain);
        let mode = ExperimentalMode::DoubleBeta { training: false };
        let run = |future, budget| {
            experimental_context(
                qkv(&plain, future),
                &planes(&plain),
                &plain_theta,
                &mask,
                DIMS,
                budget,
                mode,
            )
        };
        let budget = checked_reference_dimensions(DIMS, [3, 3, 2], None, true, usize::MAX)
            .unwrap()
            .estimated_bytes
            + DIMS.into_iter().product::<usize>() * size_of::<f32>()
            + size_of::<f32>()
            + evaluation_workspace(DIMS).unwrap();
        let error = run(0.4, budget - 1).unwrap_err();
        assert!(matches!(error.downcast_ref::<ReferenceInputError>(),
            Some(ReferenceInputError::BudgetExceeded {estimated_bytes, budget_bytes})
            if *estimated_bytes == budget && *budget_bytes == budget - 1));
        let plain_output = data(run(0.4, budget).unwrap());
        let changed = data(run(41.0, budget).unwrap());
        assert_eq!(plain_output[..8], changed[..8]);
        assert_ne!(plain_output[8..], changed[8..]);
        compare(&plain_output[..4], &[0.0, 0.0, 1.0, -2.5], 1e-6);
        assert_eq!(&plain_output[6..8], [0.0; 2]);
        let tracked = Device::flex().autodiff();
        let tracked_output = experimental_context(
            qkv(&tracked, 0.4).map(Tensor::require_grad),
            &planes(&tracked),
            &Tensor::from_data([theta_value], &tracked).require_grad(),
            &Tensor::from_data([[false, true, true, false, true]], &tracked),
            DIMS,
            usize::MAX,
            ExperimentalMode::DoubleBeta { training: true },
        )
        .unwrap();
        // Plain Flex's fused softmax and autodiff's decomposed softmax can round
        // differently with SIMD, even though both feed the same FP32 boundary scan.
        let tracked_output = data(tracked_output);
        assert_eq!(plain_output.len(), tracked_output.len());
        assert_eq!(&tracked_output[0..2], [0.0; 2]);
        assert_eq!(&tracked_output[6..8], [0.0; 2]);
        let max_ulps = plain_output
            .iter()
            .copied()
            .zip(tracked_output)
            .map(|(plain, tracked)| {
                assert!(plain.is_finite() && tracked.is_finite());
                if plain == tracked {
                    0
                } else {
                    plain.to_bits().abs_diff(tracked.to_bits())
                }
            })
            .max()
            .unwrap();
        assert!(
            max_ulps <= 2,
            "plain/tracked difference {max_ulps} ULP at theta {theta_value}"
        );
        eprintln!("plain/tracked maximum at theta {theta_value}: {max_ulps} ULP");
    }
}
