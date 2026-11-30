use super::*;
use burn_tensor::TensorData;
use burn_tensor::Tolerance;
use burn_tensor::module::adamw_step;
use burn_tensor::ops::AdamWStepOptions;

const PARAM: [f32; 8] = [0.5, -0.4, 0.3, -0.2, 0.9, -0.7, 0.1, -0.05];
const GRAD: [f32; 8] = [0.2, 0.3, -0.25, -0.1, 0.05, -0.4, 0.15, 0.35];
/// After the step the first moment is on the other side of zero from the parameter at indices
/// 3 and 4, where a cautious decay is skipped.
const MOMENT_1: [f32; 8] = [0.1, -0.2, 0.15, 0.1, -0.05, -0.3, 0.08, -0.12];
const MOMENT_2: [f32; 8] = [0.04, 0.09, 0.02, 0.05, 0.01, 0.16, 0.03, 0.08];
/// Alternately far above and below the updated second moment.
const MAX_MOMENT_2: [f32; 8] = [0.5, 0.01, 0.5, 0.01, 0.5, 0.01, 0.5, 0.01];

fn options(cautious_weight_decay: bool) -> AdamWStepOptions {
    AdamWStepOptions {
        lr: 0.1,
        decay_rate: 0.05,
        beta_1: 0.9,
        beta_2: 0.999,
        epsilon: 1e-8,
        bias_correction_1: 1.0 - 0.9f32.powi(3),
        bias_correction_2: 1.0 - 0.999f32.powi(3),
        cautious_weight_decay,
    }
}

fn tensor(values: [f32; 8]) -> TestTensor<1> {
    TestTensor::from_data(values, &Default::default())
}

struct Expected {
    param: Vec<f32>,
    moment_1: Vec<f32>,
    moment_2: Vec<f32>,
    max_moment_2: Vec<f32>,
}

/// The step as the formulas of the AdamW paper write it, in f64.
fn reference(options: &AdamWStepOptions, amsgrad: bool) -> Expected {
    let (b1, b2) = (options.beta_1 as f64, options.beta_2 as f64);
    let mut expected = Expected {
        param: vec![],
        moment_1: vec![],
        moment_2: vec![],
        max_moment_2: vec![],
    };
    for i in 0..PARAM.len() {
        let (param, grad) = (PARAM[i] as f64, GRAD[i] as f64);
        let moment_1 = b1 * MOMENT_1[i] as f64 + (1.0 - b1) * grad;
        let moment_2 = b2 * MOMENT_2[i] as f64 + (1.0 - b2) * grad * grad;
        let max_moment_2 = (MAX_MOMENT_2[i] as f64).max(moment_2);
        let second = if amsgrad { max_moment_2 } else { moment_2 };

        let delta = (moment_1 / options.bias_correction_1 as f64)
            / ((second / options.bias_correction_2 as f64).sqrt() + options.epsilon as f64);
        let decay = param * options.decay_rate;
        let opposed = (param >= 0.0) != (moment_1 >= 0.0);
        let decayed = match (options.cautious_weight_decay, opposed) {
            (true, true) => param,
            _ => param - decay,
        };

        expected.param.push((decayed - options.lr * delta) as f32);
        expected.moment_1.push(moment_1 as f32);
        expected.moment_2.push(moment_2 as f32);
        expected.max_moment_2.push(max_moment_2 as f32);
    }
    expected
}

fn assert_values(actual: TestTensor<1>, expected: &[f32]) {
    actual.into_data().assert_approx_eq::<FloatElem>(
        &TensorData::from(expected),
        Tolerance::relative(1e-4)
            .set_half_precision_relative(5e-2)
            .set_half_precision_absolute(1e-3),
    );
}

fn run(options: AdamWStepOptions, amsgrad: bool) {
    let step = adamw_step(
        tensor(PARAM),
        tensor(GRAD),
        tensor(MOMENT_1),
        tensor(MOMENT_2),
        amsgrad.then(|| tensor(MAX_MOMENT_2)),
        options,
    );
    let expected = reference(&options, amsgrad);

    assert_values(step.param, &expected.param);
    assert_values(step.moment_1, &expected.moment_1);
    assert_values(step.moment_2, &expected.moment_2);
    match step.max_moment_2 {
        Some(max) => {
            assert!(amsgrad, "a maximum came back without one going in");
            assert_values(max, &expected.max_moment_2);
        }
        None => assert!(!amsgrad, "the maximum didn't come back"),
    }
}

#[test]
fn adamw_step_decays_the_parameter_and_follows_the_adaptive_moments() {
    run(options(false), false);
}

#[test]
fn adamw_step_decays_only_where_the_update_agrees_with_cautious_weight_decay() {
    run(options(true), false);
}

#[test]
fn adamw_step_divides_by_the_running_maximum_of_the_second_moment_with_amsgrad() {
    run(options(false), true);
}

#[test]
#[should_panic(expected = "grad shape")]
fn adamw_step_rejects_a_gradient_of_another_shape() {
    let device = Default::default();
    let _ = adamw_step(
        tensor(PARAM),
        TestTensor::<1>::zeros([4], &device),
        tensor(MOMENT_1),
        tensor(MOMENT_2),
        None,
        options(false),
    );
}
