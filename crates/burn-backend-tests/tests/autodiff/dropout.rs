use super::*;
use burn_tensor::module;

#[test]
fn should_diff_dropout_through_its_mask() {
    let device = AutodiffDevice::new();
    let input = TestTensor::<1>::ones([4096], &device).require_grad();

    let output = module::dropout(input.clone(), 0.5);
    let grads = output.clone().sum().backward();

    // For x = 1 the output is the mask, which is also d(sum(x * mask)) / dx. A gradient through
    // a different mask than the forward used would zero other elements.
    let grad = input.grad(&grads).unwrap();
    grad.into_data().assert_eq(&output.into_data(), true);
}
