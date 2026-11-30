use super::*;
use burn_tensor::Tolerance;
use burn_tensor::{TensorData, activation};

#[test]
fn test_gelu() {
    let tensor = TestTensor::<2>::from([[
        0.5447, 0.9809, 0.4114, 0.1398, 0.8045, 0.4103, 0.2388, 0.5262, 0.6677, 0.6737,
    ]]);
    let output = activation::gelu(tensor);
    let expected = TensorData::from([[
        0.3851, 0.8207, 0.2714, 0.0777, 0.6351, 0.2704, 0.1419, 0.3687, 0.4993, 0.5051,
    ]]);

    // Low precision to allow approximation implementation using tanh
    output.into_data().assert_approx_eq::<FloatElem>(
        &expected,
        Tolerance::default().set_half_precision_absolute(2e-3),
    );
}

#[test]
fn test_gelu_d1() {
    let tensor = TestTensor::<1>::from([-3.0, 0.0, 3.0]);

    let output = activation::gelu(tensor);

    output.into_data().assert_approx_eq::<FloatElem>(
        &TensorData::from([0.0, 0.0, 3.0]),
        Tolerance::absolute(0.01),
    );
}

#[test]
fn test_gelu_matches_the_erf_definition() {
    // x * Phi(x) with the exact normal CDF. The tanh approximation is off by 4e-4 at -3, so
    // this tolerance tells the two apart. It also covers the tails, where `1 + erf(x / sqrt(2))`
    // nears 0 and nears 2.
    let tensor = TestTensor::<1>::from([-6.0, -3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0, 6.0]);

    let output = activation::gelu(tensor);

    let expected = TensorData::from([
        -5.9195259e-9,
        -0.0040496941,
        -0.15865525,
        -0.15426877,
        0.0,
        0.34573123,
        0.84134475,
        2.9959503,
        6.0,
    ]);
    let tolerance = Tolerance::rel_abs(1e-4, 1e-5)
        .set_half_precision_relative(1e-2)
        .set_half_precision_absolute(1e-2);
    output
        .into_data()
        .assert_approx_eq::<FloatElem>(&expected, tolerance);
}
