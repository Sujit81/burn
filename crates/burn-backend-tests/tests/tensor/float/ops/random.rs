use super::*;
use burn_tensor::{Device, Distribution, ElementConversion, TensorData, Tolerance};

#[test]
fn rand_default() {
    let tensor = TestTensor::<1>::random([20], Distribution::Default, &Default::default());

    // check that the tensor is within the range of [0..1) (1 is exclusive)
    // the conversion can ceil the value if `FloatElem` is less precise than f32
    let low = 0.elem::<FloatElem>();
    let high = 1.elem::<FloatElem>();
    if FloatElem::EPSILON.elem::<f32>() > f32::EPSILON {
        tensor.into_data().assert_within_range_inclusive(low..=high);
    } else {
        tensor.into_data().assert_within_range(low..high);
    }
}

#[test]
fn rand_uniform() {
    let tensor = TestTensor::<1>::random([20], Distribution::Uniform(4., 5.), &Default::default());
    let low = 4.elem::<FloatElem>();
    let high = 5.elem::<FloatElem>();

    if FloatElem::EPSILON.elem::<f32>() > f32::EPSILON {
        tensor.into_data().assert_within_range_inclusive(low..=high);
    } else {
        tensor.into_data().assert_within_range(low..high);
    }
}

#[test]
fn rand_bernoulli() {
    let tensor = TestTensor::<1>::random([20], Distribution::Bernoulli(1.), &Default::default());

    tensor.into_data().assert_eq(
        &TensorData::new::<FloatElem, _>(vec![1.elem(); 20], [20]),
        true,
    );
}

/// Elements per window checked in the large-draw tests. A backend that generates a large draw in
/// independent blocks, as Flex does, has blocks that are a multiple of this.
const WINDOW: usize = 1 << 14;
const LARGE: usize = 1 << 18;

#[test]
fn rand_large_draw_does_not_repeat_a_window() {
    let tensor = TestTensor::<1>::random([LARGE], Distribution::Default, &Default::default());
    let values = tensor.into_data().try_to_vec::<FloatElem>().unwrap();

    let windows: Vec<_> = values.chunks(WINDOW).collect();
    for (i, first) in windows.iter().enumerate() {
        for (j, second) in windows.iter().enumerate().skip(i + 1) {
            assert_ne!(first, second, "windows {i} and {j} are identical");
        }
    }
}

#[test]
fn rand_large_bernoulli_keeps_its_probability_in_every_window() {
    let tensor =
        TestTensor::<1>::random([LARGE], Distribution::Bernoulli(0.5), &Default::default());
    let values = tensor.into_data().try_to_vec::<FloatElem>().unwrap();

    let one = 1.elem::<FloatElem>();
    for (i, window) in values.chunks(WINDOW).enumerate() {
        let ones = window.iter().filter(|value| **value == one).count();
        let rate = ones as f64 / window.len() as f64;
        // 0.5 +- 0.04 is about 10 standard deviations for a window of 16384 draws.
        assert!((rate - 0.5).abs() < 0.04, "window {i} has {rate} ones");
    }
}

#[test]
#[ignore] // TODO: mark serial for backends that handle the same devices (e.g. fusion)?
fn test_seed_reproducibility() {
    let device = Device::default();
    device.seed(42);
    let t1 = TestTensor::<1>::random([5], Distribution::Default, &device);
    device.seed(42);
    let t2 = TestTensor::<1>::random([5], Distribution::Default, &device);

    t1.into_data()
        .assert_approx_eq::<FloatElem>(&t2.into_data(), Tolerance::default());
}
