use super::*;
use burn_tensor::Tolerance;
use burn_tensor::{TensorData, activation};

#[test]
fn test_softmax_grad() {
    let data_1 = TensorData::from([[0.0, 1.0], [3.0, 4.0]]);
    let data_2 = TensorData::from([[6.0, 7.0], [9.0, 10.0]]);
    let device = AutodiffDevice::new();
    let tensor_1 = TestTensor::<2>::from_data(data_1, &device).require_grad();
    let tensor_2 = TestTensor::<2>::from_data(data_2, &device).require_grad();

    let tensor_3 = tensor_1.clone().matmul(tensor_2.clone());
    let tensor_4 = activation::softmax(tensor_3, 1).matmul(tensor_2.clone());

    let grads = tensor_4.backward();
    let grad_1 = tensor_1.grad(&grads).unwrap();
    let grad_2 = tensor_2.grad(&grads).unwrap();

    let expected = TensorData::from([[1.179665, 1.179661], [0.005462, 0.005463]]);

    grad_1
        .to_data()
        .assert_approx_eq::<FloatElem>(&expected, Tolerance::rel_abs(0.05, 0.5));

    let expected = TensorData::from([[0.253469, 0.286237], [0.528630, 2.931664]]);
    grad_2
        .to_data()
        .assert_approx_eq::<FloatElem>(&expected, Tolerance::rel_abs(0.05, 0.05));
}

/// `softmax` written with the primitive ops, as the backend default computes it.
fn softmax_from_primitives<const D: usize>(x: TestTensor<D>, dim: usize) -> TestTensor<D> {
    let max = x.clone().detach().max_dim(dim);
    let exp = (x - max).exp();
    exp.clone() / exp.sum_dim(dim)
}

#[test]
fn test_softmax_grad_matches_the_primitive_ops_along_every_dim() {
    let device = AutodiffDevice::new();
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
    // Distinct weights: the gradient of a plain sum over a softmax is zero.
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

    for dim in 0..3 {
        let fused = TestTensor::<3>::from_data(x.clone(), &device).require_grad();
        let reference = TestTensor::<3>::from_data(x.clone(), &device).require_grad();
        let weights = TestTensor::<3>::from_data(weights.clone(), &device);

        // Squaring the output makes the next backward step read it, so a checkpointed run has to
        // recompute the softmax along the right `dim`.
        let y = activation::softmax(fused.clone(), dim);
        let grads = (y.clone() * y * weights.clone()).sum().backward();
        let y = softmax_from_primitives(reference.clone(), dim);
        let expected_grads = (y.clone() * y * weights).sum().backward();

        fused
            .grad(&grads)
            .unwrap()
            .to_data()
            .assert_approx_eq::<FloatElem>(
                &reference.grad(&expected_grads).unwrap().to_data(),
                Tolerance::permissive(),
            );
    }
}

#[test]
fn test_softmax_grad_of_masked_entries_is_zero() {
    let neg_inf = f32::NEG_INFINITY;
    let device = AutodiffDevice::new();
    let x = TestTensor::<2>::from_data([[1.0, neg_inf, 0.0], [neg_inf, 2.0, neg_inf]], &device)
        .require_grad();
    let weights = TestTensor::<2>::from_data([[1.0, 5.0, 3.0], [4.0, 2.0, 7.0]], &device);

    let grads = (activation::softmax(x.clone(), 1) * weights)
        .sum()
        .backward();
    let grad = x.grad(&grads).unwrap();

    assert!(!grad.clone().contains_nan().into_scalar::<bool>());
    // Row 0: y = [0.7311, 0, 0.2689], so dx = y * (w - sum(w * y)) = [-0.3932, 0, 0.3932].
    // Row 1 has one live entry, a constant softmax, so nothing flows back.
    let expected = TensorData::from([[-0.3932, 0.0, 0.3932], [0.0, 0.0, 0.0]]);
    grad.to_data()
        .assert_approx_eq::<FloatElem>(&expected, Tolerance::permissive());
}

#[test]
fn test_log_softmax_grad() {
    let data_1 = TensorData::from([[0.0, 1.0], [3.0, 4.0]]);
    let data_2 = TensorData::from([[6.0, 7.0], [9.0, 10.0]]);
    let device = AutodiffDevice::new();
    let tensor_1 = TestTensor::<2>::from_data(data_1, &device).require_grad();
    let tensor_2 = TestTensor::<2>::from_data(data_2, &device).require_grad();

    let tensor_3 = tensor_1.clone().matmul(tensor_2.clone());
    let tensor_4 = activation::log_softmax(tensor_3, 1).matmul(tensor_2.clone());

    let grads = tensor_4.backward();
    let grad_1 = tensor_1.grad(&grads).unwrap();
    let grad_2 = tensor_2.grad(&grads).unwrap();

    let expected = TensorData::from([[-4.3939, -4.3939], [-12.9709, -12.9709]]);
    // f16 gradients from log-softmax + matmul amplify error, so we increase the tolerance
    // to account for limited precision and large representable step sizes in this range.
    let tolerance = Tolerance::permissive().set_half_precision_relative(6e-2);

    grad_1
        .to_data()
        .assert_approx_eq::<FloatElem>(&expected, tolerance);

    let expected = TensorData::from([[30.5984, -47.2267], [55.9631, -56.5914]]);
    grad_2
        .to_data()
        .assert_approx_eq::<FloatElem>(&expected, tolerance);
}

#[test]
fn test_quiet_softmax_grad() {
    let data = TensorData::from([
        [f32::NEG_INFINITY, f32::NEG_INFINITY],
        [f32::NEG_INFINITY, 0.0],
    ]);
    let device = AutodiffDevice::new();
    let tensor = TestTensor::<2>::from_data(data, &device).require_grad();

    let output = activation::quiet_softmax(tensor.clone(), 1);
    let grads = output.sum().backward();
    let grad = tensor.grad(&grads).unwrap();

    assert!(!grad.clone().contains_nan().into_scalar::<bool>());
    let expected = TensorData::from([[0.0, 0.0], [0.0, 0.25]]);
    grad.to_data()
        .assert_approx_eq::<FloatElem>(&expected, Tolerance::default());
}
