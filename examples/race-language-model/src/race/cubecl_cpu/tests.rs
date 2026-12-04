use burn::tensor::{Gradients, TensorData};

use super::super::{causal_forward, paper_ratio_forward, readout::tests::PLANES};
use super::*;

const TOKENS: usize = CHUNK_TOKENS + 5;
const VALID: usize = TOKENS - 2;
const DIMS: [usize; 4] = [2, 3, TOKENS, 3];
const BUDGET: usize = 1 << 20;

fn input_tensors(device: &Device, masked: bool) -> [Tensor<4>; 3] {
    let [batch, heads, tokens, width] = DIMS;
    [0, 1, 2].map(|input| {
        let values: Vec<_> = (0..batch * tokens * heads * width)
            .map(|cell| {
                let token = cell / (heads * width) % tokens;
                if masked && (cell < tokens * heads * width || !valid_token(token)) {
                    f32::NAN
                } else {
                    ((input * 29 + cell * 13) % 59) as f32 / 23.0 - 1.0
                }
            })
            .collect();
        Tensor::from_data(
            TensorData::new(values, [batch, tokens, heads, width]),
            (device, DType::F32),
        )
        .swap_dims(1, 2)
    })
}

const fn valid_token(token: usize) -> bool {
    token < VALID && token != 5
}

fn planes(device: &Device) -> Tensor<3> {
    Tensor::from_data(PLANES, (device, DType::F32))
}

fn theta(device: &Device) -> Tensor<1> {
    Tensor::from_data([0.76f32], (device, DType::F32))
}

fn readback<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    assert_eq!(tensor.dtype(), DType::F32);
    tensor.into_data().try_to_vec::<f32>().unwrap()
}

fn grad<const D: usize>(tensor: &Tensor<D>, grads: &Gradients) -> Vec<f32> {
    readback(tensor.grad(grads).expect("tracked gradient"))
}

fn assert_close(label: &str, actual: &[f32], expected: &[f32], atol: f32) -> f32 {
    assert_eq!(actual.len(), expected.len(), "{label}");
    let mut max_error = 0.0f32;
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        let error = (actual - expected).abs();
        assert!(
            error <= atol,
            "{label} [{index}] {actual} vs {expected}: {error}"
        );
        max_error = max_error.max(error);
    }
    max_error
}

fn masked_rows_are_zero(values: &[f32]) {
    let (rows, remainder) = values.as_chunks::<3>();
    assert!(remainder.is_empty());
    for (row, channels) in rows.iter().enumerate() {
        if row < DIMS[1] * TOKENS || !valid_token(row % TOKENS) {
            assert!(channels.iter().all(|&value| value == 0.0));
        }
    }
}

#[test]
fn all_profiles_match_flex_through_masked_multistream_chunk_replay() {
    if FUSED {
        return;
    }
    let cpu = Device::cpu().autodiff();
    let flex = Device::flex().autodiff();
    let validity = |device: &Device| {
        let rows: [[bool; 2]; TOKENS] = std::array::from_fn(|token| [false, valid_token(token)]);
        Tensor::from_data(rows, device).swap_dims(0, 1)
    };
    let adjoints = |device: &Device| {
        let values = (0..DIMS.iter().product())
            .map(|cell| {
                if (cell / 3) % TOKENS < CHUNK_TOKENS {
                    0.0f32
                } else {
                    ((cell * 11) % 17) as f32 / 9.0 - 0.5
                }
            })
            .collect::<Vec<_>>();
        Tensor::from_data(TensorData::new(values, DIMS), (device, DType::F32))
    };

    for (label, mode, learned) in [
        ("fixed PaperRatio", RaceMode::PaperRatio, false),
        ("learned PaperRatio", RaceMode::PaperRatio, true),
        ("RepoBucketMean", RaceMode::RepoBucketMean, false),
    ] {
        let [cpu_inputs, flex_inputs] =
            [&cpu, &flex].map(|dev| input_tensors(dev, true).map(Tensor::require_grad));
        let [cpu_theta, flex_theta] = [&cpu, &flex].map(|dev| theta(dev).require_grad());
        let readout = |theta| {
            if learned {
                ReferenceReadout::LearnedPaperRatio(theta)
            } else {
                ReferenceReadout::Fixed(mode)
            }
        };
        let actual = cubecl_cpu_training_context(
            cpu_inputs.clone(),
            &planes(&cpu),
            Some(&validity(&cpu)),
            readout(&cpu_theta),
            BUDGET,
        )
        .unwrap();
        let expected = causal_forward(
            flex_inputs.clone(),
            &planes(&flex),
            Some(&validity(&flex)),
            readout(&flex_theta),
            BUDGET,
            None,
        )
        .unwrap()
        .context;
        assert_eq!(actual.device(), cpu);
        assert!(actual.is_autodiff() && actual.is_tracked());
        let actual_context = readback(actual.clone());
        let ctx_error = assert_close(label, &actual_context, &readback(expected.clone()), 1.0e-5);
        masked_rows_are_zero(&actual_context);

        let actual_grads = (actual * adjoints(&cpu)).sum().backward();
        let expected_grads = (expected * adjoints(&flex)).sum().backward();
        let mut errors = [0.0; 3];
        for index in 0..3 {
            let actual = grad(&cpu_inputs[index], &actual_grads);
            let expected = grad(&flex_inputs[index], &expected_grads);
            errors[index] = assert_close(label, &actual, &expected, 4.0e-5);
            masked_rows_are_zero(&actual);
            if index == 2 {
                let first_active = DIMS[1] * TOKENS * DIMS[3];
                assert!(
                    actual[first_active..first_active + DIMS[3]]
                        .iter()
                        .any(|&value| value.abs() > 1.0e-5),
                    "first active value must see later-chunk adjoints"
                );
            }
        }
        let theta_error = learned.then(|| {
            let actual = grad(&cpu_theta, &actual_grads);
            let expected = grad(&flex_theta, &expected_grads);
            assert!(actual[0].abs() > 1.0e-5);
            assert_close(label, &actual, &expected, 4.0e-5)
        });
        eprintln!(
            "CubeCL CPU {label} max errors context={ctx_error:.3e} QKV={errors:?} theta={theta_error:?}"
        );
    }
}

#[test]
fn plain_and_default_autodiff_preserve_partial_tracking() {
    if FUSED {
        return;
    }
    let cpu = Device::cpu();
    let ad_cpu = cpu.clone().autodiff();
    let mode = ReferenceReadout::Fixed(RaceMode::PaperRatio);
    let plain_inputs = input_tensors(&cpu, false);
    let planes = planes(&cpu);
    let plain =
        cubecl_cpu_training_context(plain_inputs.clone(), &planes, None, mode, BUDGET).unwrap();
    let ad = cubecl_cpu_training_context(
        plain_inputs.clone().map(Tensor::autodiff),
        &planes,
        None,
        mode,
        BUDGET,
    )
    .unwrap();
    assert!(!plain.is_autodiff());
    assert!(ad.is_autodiff() && !ad.is_tracked());
    assert_close(
        "plain and untracked",
        &readback(ad),
        &readback(plain),
        1.0e-6,
    );

    let [query, key, value] = plain_inputs;
    let value = value.autodiff().require_grad();
    let output = cubecl_cpu_training_context(
        [query.clone(), key.clone(), value.clone()],
        &planes,
        None,
        mode,
        BUDGET,
    )
    .unwrap();
    let grads = output.square().sum().backward();
    assert!(
        grad(&value, &grads)
            .iter()
            .any(|&value| value.abs() > 1.0e-5)
    );
    assert!(query.grad(&grads).is_none() && key.grad(&grads).is_none());

    let inputs = input_tensors(&cpu, false);
    let theta = theta(&ad_cpu).require_grad();
    let output = cubecl_cpu_training_context(
        inputs.clone(),
        &planes,
        None,
        ReferenceReadout::LearnedPaperRatio(&theta),
        BUDGET,
    )
    .unwrap();
    let grads = output.square().sum().backward();
    assert!(grad(&theta, &grads)[0].abs() > 1.0e-5);
    assert!(inputs.iter().all(|input| input.grad(&grads).is_none()));
}

#[test]
fn zero_overlap_skips_local_adjoint_and_carries_later_chunk_suffix() {
    if FUSED {
        return;
    }
    const LENGTH: usize = CHUNK_TOKENS + 1;
    let cpu = Device::cpu();
    let qkv = [1, 1, LENGTH, 1];
    let dims = checked_training_dimensions(qkv, [1, 1, 1], false, BUDGET).unwrap();
    let geometry = Geometry::checked(&dims).unwrap();
    let primitive = |values: Vec<f32>, shape| {
        let tensor = Tensor::<4>::from_data(TensorData::new(values, shape), (&cpu, DType::F32));
        into_contiguous(plain_float(tensor, "fixture").unwrap())
    };
    let mut query = [[f32::NAN; 2]; LENGTH];
    query[0] = [0.0, 1.0];
    query[LENGTH - 1] = [0.5, 0.5];
    let mut key = [[f32::NAN; 2]; LENGTH];
    key[0] = [1.0, 0.0];
    key[LENGTH - 1] = [0.0, 1.0];
    let mut value = [f32::NAN; LENGTH];
    value[0] = 2.0;
    value[LENGTH - 1] = 4.0;
    let mut upstream = [f32::NAN; LENGTH];
    upstream[0] = 7.0;
    upstream[LENGTH - 1] = 2.0;
    let mut validity = [0.0f32; LENGTH];
    validity[0] = 1.0;
    validity[LENGTH - 1] = 1.0;
    let validity = Tensor::<2>::from_data([validity], (&cpu, DType::F32));
    let inputs = ReadoutBuffers {
        query: primitive(query.as_flattened().to_vec(), geometry.assignment_shape()),
        key: primitive(key.as_flattened().to_vec(), geometry.assignment_shape()),
        value: primitive(value.to_vec(), qkv),
        validity: into_contiguous(plain_float(validity, "fixture validity").unwrap()),
    };
    let readback_raw = |tensor| {
        let tensor = convert_primitive(tensor, "fixture output").unwrap();
        readback(Tensor::<4>::from_primitive::<Cube>(tensor))
    };

    let actual = readback_raw(forward::run(&inputs, &geometry, RaceMode::PaperRatio));
    let mut expected = [0.0f32; LENGTH];
    expected[LENGTH - 1] = 3.0;
    assert_eq!(actual, expected);

    let [query_grad, key_grad, value_grad] = backward::run(
        &inputs,
        primitive(upstream.to_vec(), qkv),
        &geometry,
        RaceMode::PaperRatio,
    )
    .map(readback_raw);
    let mut expected_query = [[0.0f32; 2]; LENGTH];
    expected_query[LENGTH - 1] = [-2.0, 2.0];
    let mut expected_key = [[0.0f32; 2]; LENGTH];
    expected_key[0] = [-1.0, -1.0];
    expected_key[LENGTH - 1] = [1.0, 1.0];
    let mut expected_value = [0.0f32; LENGTH];
    expected_value[0] = 1.0;
    expected_value[LENGTH - 1] = 1.0;
    assert_eq!(query_grad.as_slice(), expected_query.as_flattened());
    assert_eq!(key_grad.as_slice(), expected_key.as_flattened());
    assert_eq!(value_grad, expected_value);
}

#[test]
fn rejects_incompatible_devices_and_dtype_before_launch() {
    let cpu = Device::cpu();
    let flex = Device::flex();
    let mode = ReferenceReadout::Fixed(RaceMode::PaperRatio);
    let cpu_planes = planes(&cpu);
    let [query, cpu_key, value] = input_tensors(&cpu, false);
    let flex_key = Tensor::<4>::ones(DIMS, &flex);
    assert!(matches!(
        paper_ratio_forward(
            query.clone(),
            flex_key.clone(),
            value.clone(),
            &cpu_planes,
            None,
            BUDGET
        ),
        Err(ReferenceInputError::DeviceMismatch { tensor: "key", .. })
    ));
    assert!(matches!(
        cubecl_cpu_training_context(
            [query.clone(), flex_key, value.clone()],
            &cpu_planes,
            None,
            mode,
            BUDGET
        ),
        Err(ReferenceInputError::DeviceMismatch { tensor: "key", .. })
    ));
    assert!(matches!(
        cubecl_cpu_training_context(
            input_tensors(&flex, false),
            &planes(&flex),
            None,
            mode,
            BUDGET
        ),
        Err(ReferenceInputError::UnsupportedCubeclCpuDevice {
            tensor: "query",
            ..
        })
    ));
    if FUSED {
        assert!(matches!(
            cubecl_cpu_training_context([query, cpu_key, value], &cpu_planes, None, mode, BUDGET),
            Err(ReferenceInputError::UnsupportedCubeclCpuDevice {
                tensor: "query",
                ..
            })
        ));
        return;
    }

    let balanced = cpu.clone().autodiff().gradient_checkpointing();
    let key = Tensor::ones(DIMS, &balanced);
    assert!(matches!(
        cubecl_cpu_training_context(
            [query.clone(), key, value.clone()],
            &cpu_planes,
            None,
            mode,
            BUDGET
        ),
        Err(ReferenceInputError::UnsupportedCubeclCpuDevice { tensor: "key", .. })
    ));
    assert!(matches!(
        cubecl_cpu_training_context(
            [query, cpu_key, value.cast(FloatDType::F64)],
            &cpu_planes,
            None,
            mode,
            BUDGET
        ),
        Err(ReferenceInputError::DTypeMismatch {
            tensor: "value",
            actual: DType::F64,
            ..
        })
    ));
}

#[test]
fn checks_workspace_and_flattened_indices_before_launch() {
    let overflow = checked_training_dimensions(
        [1, 1, 1, u32::MAX as usize],
        [2, 2, u32::MAX as usize],
        false,
        usize::MAX,
    );
    assert_eq!(overflow, Err(ReferenceInputError::SizeOverflow));
    if FUSED {
        return;
    }
    let cpu = Device::cpu();
    let inputs = input_tensors(&cpu, false);
    let planes = planes(&cpu);
    let mode = ReferenceReadout::Fixed(RaceMode::RepoBucketMean);
    let estimate = checked_training_dimensions(DIMS, planes.dims(), false, usize::MAX)
        .unwrap()
        .estimated_bytes;
    assert_eq!(estimate, 54_512 + 38_280); // Shared assignments and native readout/replay.
    assert_eq!(
        cubecl_cpu_training_context(inputs.clone(), &planes, None, mode, estimate - 1).unwrap_err(),
        ReferenceInputError::BudgetExceeded {
            estimated_bytes: estimate,
            budget_bytes: estimate - 1
        }
    );
    let unmasked = readback(
        cubecl_cpu_training_context(inputs.clone(), &planes, None, mode, estimate).unwrap(),
    );
    assert!(unmasked.iter().all(|value| value.is_finite()));
    for store in [BoolStore::U8, BoolStore::U32] {
        let dtype = DType::Bool(store);
        let data = TensorData::from([[true; TOKENS]; 2]).convert_dtype(dtype);
        let raw = CubeBackend::bool_from_data(data, &CubeDevice::Cpu(cubecl::cpu::CpuDevice));
        let validity = Tensor::<2, Bool>::from_primitive::<Cube>(
            convert_primitive(raw, "fixture validity").unwrap(),
        );
        assert_eq!(validity.dtype(), dtype);
        let masked =
            cubecl_cpu_training_context(inputs.clone(), &planes, Some(&validity), mode, estimate)
                .unwrap();
        assert_eq!(readback(masked), unmasked);
    }
}

#[test]
fn rejects_shape_correct_cube_input_with_short_stride_metadata() {
    if FUSED {
        return;
    }
    let cpu = Device::cpu();
    let [query, key, value] = input_tensors(&cpu, false);
    let mut primitive = plain_float(query, "fixture").unwrap();
    *primitive.meta.strides_mut() = [1].into();
    let primitive = convert_primitive(primitive, "fixture").unwrap();
    let query = Tensor::<4>::from_primitive::<Cube>(primitive);
    assert_eq!(query.dims(), DIMS);
    assert_eq!(
        cubecl_cpu_training_context(
            [query, key, value],
            &planes(&cpu),
            None,
            ReferenceReadout::Fixed(RaceMode::PaperRatio),
            BUDGET,
        )
        .unwrap_err(),
        ReferenceInputError::InvalidCubeclCpuStorage { tensor: "query" },
    );
}
