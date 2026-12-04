//! End-to-end gradients through the public projected-input reference calls.

use burn::tensor::{Bool, DType, Device, FloatDType, Gradients, Tensor};

use super::readout::tests::{KEY, PLANES, QUERY, VALUE};
use super::{CausalOutput, RaceMode, ReferenceInputError, ReferenceReadout};
use super::{learned_paper_ratio_forward, paper_ratio_forward, repo_bucket_mean_forward};

#[cfg(feature = "native-flex")]
#[path = "native_flex_autodiff_tests.rs"]
mod native_flex_autodiff_tests;

// A04 gradient_visibility_v1.yaml defines the adjoints, theta, f64 step, and FP32 comparison.
// The reference gradients use central differences (step 1e-5) of the A03 scalar oracle.
const ADJOINTS: [[f32; 3]; 3] = [[0.4, -0.3, 0.6], [-0.2, 0.8, 0.1], [0.7, -0.5, 0.2]];
const THETA_INITIAL: f64 = 0.541324854612918;
const PAPER_THETA: f64 = -0.028391188733323244;
const ATOL: f64 = 1.0e-4;
const RTOL: f64 = 1.0e-3;
const LEARNED_BUDGET: usize = 2_868;
const PAPER_QKV: [[f64; 9]; 3] = [
    [
        0.0,
        0.0,
        0.0,
        -0.07753214483763315,
        -0.024858400937688426,
        0.018643800703266322,
        0.031444243808742556,
        -0.02548920663425491,
        0.01869964050271733,
    ],
    [
        0.0,
        -0.030028809527848917,
        -0.26626434002086086,
        -0.09721522877814691,
        -0.06254409965489316,
        0.04690807471341429,
        0.07900032301666471,
        0.0025335075370946925,
        -0.03696665396013543,
    ],
    [
        0.614941623555687,
        -0.11907333248295514,
        0.7413905964703814,
        0.14469993505628054,
        0.2193293620500469,
        0.11850699173088229,
        0.14035844138060583,
        -0.10025602956709177,
        0.0401024118357185,
    ],
];
const REPO_QKV: [[f64; 9]; 3] = [
    [
        4.4528825071665773e-07,
        -6.830092047493963e-08,
        -1.9984014443252815e-07,
        -0.30002685504904036,
        -0.2832180355127889,
        0.15984520929102075,
        -0.004172282874748134,
        0.010156670260386136,
        -0.003872494991341568,
    ],
    [
        0.41641247832124856,
        -0.025100347178508283,
        -0.38467532235131324,
        -0.12398515032430167,
        -0.13378733507707352,
        0.08738354231319077,
        0.10516894652923268,
        0.010970439578983358,
        -0.08797497015322618,
    ],
    [
        1.1958703463932352,
        -0.14888176247396245,
        1.488595908005763,
        0.2818456282582815,
        0.37908109868922674,
        0.21931848435130516,
        0.32227988486788206,
        -0.23019991779449353,
        0.09207996711779741,
    ],
];

fn forward(
    [query, key, value]: [Tensor<4>; 3],
    planes: &Tensor<3>,
    validity: Option<&Tensor<2, Bool>>,
    readout: ReferenceReadout<'_>,
    budget: usize,
) -> Result<CausalOutput, ReferenceInputError> {
    match readout {
        ReferenceReadout::Fixed(RaceMode::PaperRatio) => {
            paper_ratio_forward(query, key, value, planes, validity, budget)
        }
        ReferenceReadout::Fixed(RaceMode::RepoBucketMean) => {
            repo_bucket_mean_forward(query, key, value, planes, validity, budget)
        }
        ReferenceReadout::LearnedPaperRatio(theta) => {
            learned_paper_ratio_forward(query, key, value, planes, theta, validity, budget)
        }
    }
}

fn backward(output: CausalOutput, adjoints: Tensor<4>) -> Gradients {
    (output.context * adjoints).sum().backward()
}

fn grad<const D: usize>(input: &Tensor<D>, gradients: &Gradients) -> Vec<f32> {
    input
        .grad(gradients)
        .expect("tracked input gradient")
        .into_data()
        .as_slice::<f32>()
        .unwrap()
        .to_vec()
}

fn assert_close(label: &str, actual: &[f32], expected: &[f64]) -> f64 {
    assert_eq!(actual.len(), expected.len(), "{label}");
    let mut max_error = 0.0_f64;
    for (i, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        let error = (f64::from(actual) - expected).abs();
        assert!(
            error <= ATOL + RTOL * expected.abs(),
            "{label}[{i}]: {actual} vs {expected}"
        );
        max_error = max_error.max(error);
    }
    max_error
}

fn assert_qkv(
    label: &str,
    inputs: &[Tensor<4>; 3],
    gradients: &Gradients,
    expected: &[[f64; 9]; 3],
) {
    for ((name, leaf), expected) in ["Q", "K", "V"].into_iter().zip(inputs).zip(expected) {
        let error = assert_close(name, &grad(leaf, gradients), expected);
        println!("{label} {name} max absolute error: {error:.3e}");
    }
}

#[test]
fn fixed_modes_qkv_gradients_match_f64_central_differences() {
    let device = Device::flex().autodiff();
    let planes = Tensor::from_data(PLANES, (&device, DType::F32));
    for (mode, expected) in [
        (RaceMode::PaperRatio, &PAPER_QKV),
        (RaceMode::RepoBucketMean, &REPO_QKV),
    ] {
        let inputs = [QUERY, KEY, VALUE]
            .map(|rows| Tensor::<4>::from_data([[rows]], (&device, DType::F32)).require_grad());
        let adjoints = Tensor::from_data([[ADJOINTS]], (&device, DType::F32));
        let output = forward(
            inputs.clone(),
            &planes,
            None,
            ReferenceReadout::Fixed(mode),
            usize::MAX,
        )
        .unwrap();
        let gradients = backward(output, adjoints);
        assert_qkv(&format!("{mode:?}"), &inputs, &gradients, expected);
    }
}

#[test]
fn learned_paper_ratio_theta_and_qkv_match_f64_central_differences() {
    let device = Device::flex().autodiff();
    let planes = Tensor::from_data(PLANES, (&device, DType::F32));
    let theta =
        Tensor::<1>::from_data([THETA_INITIAL as f32], (&device, DType::F32)).require_grad();
    let inputs = [QUERY, KEY, VALUE]
        .map(|rows| Tensor::<4>::from_data([[rows]], (&device, DType::F32)).require_grad());
    let run = |budget| {
        forward(
            inputs.clone(),
            &planes,
            None,
            ReferenceReadout::LearnedPaperRatio(&theta),
            budget,
        )
    };
    assert_eq!(
        run(LEARNED_BUDGET - 1).unwrap_err(),
        ReferenceInputError::BudgetExceeded {
            estimated_bytes: LEARNED_BUDGET,
            budget_bytes: LEARNED_BUDGET - 1
        }
    );
    let adjoints = Tensor::from_data([[ADJOINTS]], (&device, DType::F32));
    let gradients = backward(run(LEARNED_BUDGET).unwrap(), adjoints);
    assert_qkv("learned PaperRatio", &inputs, &gradients, &PAPER_QKV);
    let error = assert_close("theta", &grad(&theta, &gradients), &[PAPER_THETA]);
    println!("learned PaperRatio theta max absolute error: {error:.3e}");
}

#[test]
fn masked_nan_gradients_are_zero_and_trimmed_gradients_match() {
    let device = Device::flex().autodiff();
    let planes = Tensor::from_data(PLANES, (&device, DType::F32));
    let validity = Tensor::from_data([[true, true, false], [false; 3]], &device);
    let nan = [f32::NAN; 3];
    for (mode, learned) in [
        (RaceMode::PaperRatio, false),
        (RaceMode::RepoBucketMean, false),
        (RaceMode::PaperRatio, true),
    ] {
        let theta = || {
            learned.then(|| {
                Tensor::<1>::from_data([THETA_INITIAL as f32], (&device, DType::F32)).require_grad()
            })
        };
        let padded_theta = theta();
        let trimmed_theta = theta();
        let padded = [QUERY, KEY, VALUE].map(|rows| {
            Tensor::<4>::from_data(
                [[[rows[0], rows[1], nan]], [[nan; 3]]],
                (&device, DType::F32),
            )
            .require_grad()
        });
        let trimmed = [QUERY, KEY, VALUE].map(|rows| {
            Tensor::<4>::from_data([[[rows[0], rows[1]]]], (&device, DType::F32)).require_grad()
        });
        let padded_output = forward(
            padded.clone(),
            &planes,
            Some(&validity),
            padded_theta.as_ref().map_or(
                ReferenceReadout::Fixed(mode),
                ReferenceReadout::LearnedPaperRatio,
            ),
            usize::MAX,
        )
        .unwrap();
        let trimmed_output = forward(
            trimmed.clone(),
            &planes,
            None,
            trimmed_theta.as_ref().map_or(
                ReferenceReadout::Fixed(mode),
                ReferenceReadout::LearnedPaperRatio,
            ),
            usize::MAX,
        )
        .unwrap();
        let padded_grads = backward(
            padded_output,
            Tensor::from_data([[ADJOINTS]; 2], (&device, DType::F32)),
        );
        let trimmed_grads = backward(
            trimmed_output,
            Tensor::from_data([[[ADJOINTS[0], ADJOINTS[1]]]], (&device, DType::F32)),
        );
        for ((name, padded), trimmed) in ["Q", "K", "V"].into_iter().zip(&padded).zip(&trimmed) {
            let padded = grad(padded, &padded_grads);
            let trimmed = grad(trimmed, &trimmed_grads)
                .into_iter()
                .map(f64::from)
                .collect::<Vec<_>>();
            assert!(
                trimmed.iter().all(|value| value.is_finite())
                    && trimmed.iter().any(|&value| value != 0.0),
                "{mode:?} learned={learned} trimmed {name} must have a finite nonzero gradient"
            );
            let error = assert_close(name, &padded[..6], &trimmed);
            assert_eq!(&padded[6..], &[0.0; 12], "{mode:?} masked {name}");
            println!("{mode:?} learned={learned} {name} padded vs trimmed max error: {error:.3e}");
        }
        if let (Some(padded), Some(trimmed)) = (padded_theta, trimmed_theta) {
            let trimmed = grad(&trimmed, &trimmed_grads);
            assert!(trimmed[0].is_finite() && trimmed[0] != 0.0);
            let error = assert_close(
                "padded theta",
                &grad(&padded, &padded_grads),
                &[f64::from(trimmed[0])],
            );
            println!("learned PaperRatio theta padded vs trimmed max error: {error:.3e}");
        }
    }
}

#[test]
fn learned_forward_rejects_incompatible_theta_metadata() {
    let device = Device::flex().autodiff();
    let planes = Tensor::from_data(PLANES, (&device, DType::F32));
    let run = |theta| {
        let [query, key, value] =
            [QUERY, KEY, VALUE].map(|rows| Tensor::from_data([[rows]], (&device, DType::F32)));
        learned_paper_ratio_forward(query, key, value, &planes, theta, None, LEARNED_BUDGET)
    };
    let wrong_rank =
        Tensor::<1>::from_bridge(Tensor::<2>::zeros([1, 1], (&device, DType::F32)).into_bridge());
    let wrong_shape = Tensor::<1>::zeros([2], (&device, DType::F32));
    let wrong_dtype = Tensor::<1>::zeros([1], (&device, DType::F32)).cast(FloatDType::F64);
    assert!(matches!(
        run(&wrong_rank),
        Err(ReferenceInputError::RankMismatch {
            tensor: "theta",
            expected: 1,
            actual: 2
        })
    ));
    assert!(matches!(
        run(&wrong_shape),
        Err(ReferenceInputError::ShapeMismatch {
            tensor: "theta",
            ..
        })
    ));
    assert!(matches!(
        run(&wrong_dtype),
        Err(ReferenceInputError::DTypeMismatch {
            tensor: "theta",
            actual: DType::F64,
            ..
        })
    ));
}
