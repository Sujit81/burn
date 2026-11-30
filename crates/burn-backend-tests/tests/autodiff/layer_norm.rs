use super::*;
use burn_tensor::module::layer_norm;
use burn_tensor::{Device, TensorData, Tolerance};

const EPSILON: f64 = 1e-5;

/// `layer_norm` written with the primitive ops, as the backend default computes it.
fn layer_norm_from_primitives(
    x: TestTensor<3>,
    gamma: TestTensor<1>,
    beta: Option<TestTensor<1>>,
) -> TestTensor<3> {
    let mean = x.clone().mean_dim(2);
    let centered = x - mean;
    let var = centered.clone().square().mean_dim(2);
    let [_, _, d] = centered.dims();
    let scaled = centered / (var + EPSILON).sqrt() * gamma.reshape([1, 1, d]);
    match beta {
        Some(beta) => scaled + beta.reshape([1, 1, d]),
        None => scaled,
    }
}

fn inputs(device: &Device) -> (TestTensor<3>, TestTensor<1>, TestTensor<1>, TestTensor<3>) {
    let x = TensorData::from([
        [
            [0.5, -1.0, 2.0, 0.0],
            [1.5, 0.25, -0.75, 3.0],
            [-2.0, 0.5, 1.0, 0.75],
        ],
        [
            [2.5, 1.0, -0.5, 0.0],
            [-1.25, 0.0, 0.5, 1.75],
            [0.25, -0.25, 2.0, -1.0],
        ],
    ]);
    // Distinct weights: the gradient of a plain sum over a layer norm is zero.
    let weights = TensorData::from([
        [
            [1.0, 2.0, 3.0, 4.0],
            [0.5, -1.0, 2.5, 0.0],
            [3.0, 1.0, -2.0, 0.25],
        ],
        [
            [-1.0, 0.5, 1.5, 2.0],
            [2.0, 3.0, -0.5, 1.0],
            [0.0, -3.0, 1.0, 2.5],
        ],
    ]);
    (
        TestTensor::from_data(x, device),
        TestTensor::from_data([1.5, 0.5, -1.0, 2.0], device),
        TestTensor::from_data([0.25, -0.5, 1.0, 0.0], device),
        TestTensor::from_data(weights, device),
    )
}

/// The gradients of the layer norm match those of the primitive ops it replaces, for each
/// choice of which inputs are tracked and with and without a bias. Squaring the output makes the
/// next backward step read it, so a checkpointed run recomputes the layer norm from its inputs.
#[test]
fn test_layer_norm_grad_matches_the_primitive_ops() {
    let device = AutodiffDevice::new();
    let track = |tensor: TestTensor<1>, tracked: bool| {
        if tracked {
            tensor.require_grad()
        } else {
            tensor
        }
    };

    for (track_x, track_gamma, track_beta, with_beta) in [
        (true, true, true, true),
        (true, true, false, false),
        (true, false, false, true),
        (false, true, true, true),
        (false, true, false, false),
        (false, false, true, true),
    ] {
        let (x, gamma, beta, weights) = inputs(&device);
        let x_fused = if track_x {
            x.clone().require_grad()
        } else {
            x.clone()
        };
        let x_reference = if track_x { x.require_grad() } else { x };
        let (gamma_fused, gamma_reference) =
            (track(gamma.clone(), track_gamma), track(gamma, track_gamma));
        let (beta_fused, beta_reference) =
            (track(beta.clone(), track_beta), track(beta, track_beta));

        let y = layer_norm(
            x_fused.clone(),
            gamma_fused.clone(),
            with_beta.then(|| beta_fused.clone()),
            EPSILON,
        );
        let grads = (y.clone() * y * weights.clone()).sum().backward();
        let y = layer_norm_from_primitives(
            x_reference.clone(),
            gamma_reference.clone(),
            with_beta.then(|| beta_reference.clone()),
        );
        let expected = (y.clone() * y * weights).sum().backward();

        // An input that is not tracked, or a bias that doesn't enter the layer norm, gets no gradient.
        let checks = [
            (
                "x",
                x_fused.grad(&grads).map(|g| g.to_data()),
                x_reference.grad(&expected).map(|g| g.to_data()),
                track_x,
            ),
            (
                "gamma",
                gamma_fused.grad(&grads).map(|g| g.to_data()),
                gamma_reference.grad(&expected).map(|g| g.to_data()),
                track_gamma,
            ),
            (
                "beta",
                beta_fused.grad(&grads).map(|g| g.to_data()),
                beta_reference.grad(&expected).map(|g| g.to_data()),
                track_beta && with_beta,
            ),
        ];
        for (name, fused, reference, has_grad) in checks {
            let context = format!(
                "{name} (x {track_x}, gamma {track_gamma}, beta {track_beta}, with beta {with_beta})"
            );
            assert_eq!(fused.is_some(), has_grad, "gradient of {context}");
            if let Some(fused) = fused {
                fused.assert_approx_eq::<FloatElem>(&reference.unwrap(), Tolerance::permissive());
            }
        }
    }
}

#[test]
fn test_layer_norm_grad_of_a_matrix_with_no_rows_is_zero() {
    let device = AutodiffDevice::new();
    let x = TestTensor::<2>::zeros([0, 4], &device).require_grad();
    let gamma = TestTensor::<1>::ones([4], &device).require_grad();
    let beta = TestTensor::<1>::zeros([4], &device).require_grad();

    let grads = layer_norm(x.clone(), gamma.clone(), Some(beta.clone()), EPSILON)
        .sum()
        .backward();

    assert_eq!(x.grad(&grads).unwrap().dims(), [0, 4]);
    let zeros = TensorData::from([0.0; 4]);
    for grad in [gamma.grad(&grads).unwrap(), beta.grad(&grads).unwrap()] {
        grad.to_data()
            .assert_approx_eq::<FloatElem>(&zeros, Tolerance::default());
    }
}
