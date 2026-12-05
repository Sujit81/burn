//! Host checks for the shared forward kernel and deferred CUDA correctness tests.

use burn::tensor::{Bool, BoolStore, DType, Device, Tensor, TensorData};
use burn_cubecl::CubeDevice;
use cubecl::device::CudaDevice;

use super::super::{
    CausalOutput, RaceMode, ReferenceInputError, ReferenceReadout, cubecl_cuda_forward,
    learned_paper_ratio_forward, paper_ratio_forward, repo_bucket_mean_forward,
};
use super::{checked_cuda_storage, cuda_float};

const BATCH: usize = 2;
const HEADS: usize = 3;
const TOKENS: usize = 7;
const WIDTH: usize = 3;
const BUDGET: usize = 1 << 20;
const VALID: [[bool; TOKENS]; BATCH] = [
    [true, false, true, true, true, false, true],
    [false, true, true, false, true, true, false],
];

fn planes(device: &Device) -> Tensor<3> {
    Tensor::from_data(
        [
            [[0.8f32, -0.35, 0.22], [0.21, 0.6, -0.45]],
            [[-0.3, 0.18, 0.52], [0.46, -0.14, 0.73]],
        ],
        (device, DType::F32),
    )
}

fn strided_inputs(device: &Device) -> [Tensor<4>; 3] {
    [0, 1, 2].map(|input| {
        let values: Vec<_> = (0..BATCH * TOKENS * HEADS * WIDTH)
            .map(|cell| {
                let position = cell / (HEADS * WIDTH);
                if VALID[position / TOKENS][position % TOKENS] {
                    ((input * 29 + cell * 13) % 59) as f32 / 23.0 - 1.0
                } else {
                    f32::NAN
                }
            })
            .collect();
        Tensor::from_data(
            TensorData::new(values, [BATCH, TOKENS, HEADS, WIDTH]),
            (device, DType::F32),
        )
        .swap_dims(1, 2)
    })
}

fn strided_validity(device: &Device, store: BoolStore) -> Tensor<2, Bool> {
    let rows: [[bool; BATCH]; TOKENS] =
        std::array::from_fn(|token| std::array::from_fn(|batch| VALID[batch][token]));
    let validity = Tensor::from_data(rows, (device, DType::Bool(store))).transpose();
    assert_eq!(validity.dtype(), DType::Bool(store));
    validity
}

fn token_slice(qkv: &[Tensor<4>; 3], start: usize, end: usize) -> [Tensor<4>; 3] {
    qkv.clone()
        .map(|x| x.slice([0..BATCH, 0..HEADS, start..end, 0..WIDTH]))
}

fn composed(
    [q, k, v]: [Tensor<4>; 3],
    planes: &Tensor<3>,
    validity: &Tensor<2, Bool>,
    readout: ReferenceReadout<'_>,
) -> CausalOutput {
    match readout {
        ReferenceReadout::Fixed(RaceMode::PaperRatio) => {
            paper_ratio_forward(q, k, v, planes, Some(validity), BUDGET)
        }
        ReferenceReadout::LearnedPaperRatio(theta) => {
            learned_paper_ratio_forward(q, k, v, planes, theta, Some(validity), BUDGET)
        }
        ReferenceReadout::Fixed(RaceMode::RepoBucketMean) => {
            repo_bucket_mean_forward(q, k, v, planes, Some(validity), BUDGET)
        }
    }
    .unwrap()
}

fn values<const D: usize>(tensor: &Tensor<D>) -> Vec<f32> {
    tensor.to_data().try_to_vec::<f32>().unwrap()
}

fn bits<const D: usize>(tensor: &Tensor<D>) -> Vec<u32> {
    values(tensor).into_iter().map(f32::to_bits).collect()
}

fn assert_close<const D: usize>(actual: &Tensor<D>, expected: &Tensor<D>, device: &Device) {
    assert_eq!(actual.dims(), expected.dims());
    assert_eq!(actual.dtype(), DType::F32);
    assert_eq!(actual.device(), *device);
    assert!(!actual.device().is_autodiff());
    for (index, (actual, expected)) in values(actual).into_iter().zip(values(expected)).enumerate()
    {
        assert!(
            (actual - expected).abs() <= 2.0e-4 + 2.0e-4 * expected.abs(),
            "element {index}: {actual} versus {expected}"
        );
    }
}

#[cfg(feature = "native-cubecl-cpu")]
#[test]
fn raw_forward_carry_specializations_run_on_cubecl_cpu() {
    use burn::backend::ops::FloatTensorOps;
    use burn_cubecl::CubeBackend;
    use cubecl::prelude::{CubeCount, CubeDim};

    use super::{Geometry, ReadoutBuffers, forward, wrap_output};

    let device = CubeDevice::Cpu(cubecl::cpu::CpuDevice);
    let upload = |data| CubeBackend::float_from_data(data, &device);
    let geometry = Geometry {
        qkv: [2, 1, 3, 1],
        slots: 1,
        streams: 2,
    };
    let assignments = upload(TensorData::new(vec![1.0f32; 6], geometry.qkv));
    let value = upload(TensorData::new(
        vec![4.0f32, f32::NAN, 8.0, f32::NAN, f32::NAN, f32::NAN],
        geometry.qkv,
    ));
    let validity = upload(TensorData::new(
        vec![1.0f32, 0.0, 1.0, 0.0, 0.0, 0.0],
        [2, 3],
    ));
    assert_eq!(value.client.name(), "cpu");

    let prior_mass = upload(TensorData::new(vec![2.0f32, -0.0], [2, 1, 1]));
    let prior_weighted = upload(TensorData::new(vec![8.0f32, -0.0], [2, 1, 1, 1]));
    for (previous, context, mass, weighted) in [
        (
            None,
            [4.0f32, 0.0, 6.0, 0.0, 0.0, 0.0],
            [2.0, 0.0],
            [12.0, 0.0],
        ),
        (
            Some((prior_mass, prior_weighted)),
            [4.0, 0.0, 5.0, 0.0, 0.0, 0.0],
            [4.0, -0.0],
            [20.0, -0.0],
        ),
    ] {
        let (actual_context, actual_mass, actual_weighted) = forward::run(
            ReadoutBuffers {
                query: assignments.clone(),
                key: assignments.clone(),
                value: value.clone(),
                validity: validity.clone(),
                previous,
            },
            &geometry,
            RaceMode::PaperRatio,
            (CubeCount::Static(2, 1, 1), CubeDim::new_1d(1)),
        );
        assert_eq!(
            bits(&wrap_output::<4>(actual_context, "context").unwrap()),
            context.map(f32::to_bits)
        );
        assert_eq!(
            bits(&wrap_output::<3>(actual_mass, "final mass").unwrap()),
            mass.map(f32::to_bits)
        );
        assert_eq!(
            bits(&wrap_output::<4>(actual_weighted, "final weighted values").unwrap()),
            weighted.map(f32::to_bits)
        );
    }
}

#[test]
#[ignore = "Requires a CUDA device and authorization for deferred runtime validation"]
fn cuda_profiles_match_composed_with_strides_poisoned_padding_and_irregular_carry() {
    let device = Device::cuda(0);
    let qkv = strided_inputs(&device);
    let planes = planes(&device);
    let theta = Tensor::from_data([0.76f32], (&device, DType::F32));
    for store in [BoolStore::U8, BoolStore::U32] {
        let valid = strided_validity(&device, store);
        for mode in [
            ReferenceReadout::Fixed(RaceMode::PaperRatio),
            ReferenceReadout::LearnedPaperRatio(&theta),
            ReferenceReadout::Fixed(RaceMode::RepoBucketMean),
        ] {
            let expected = composed(qkv.clone(), &planes, &valid, mode);
            let one_shot =
                cubecl_cuda_forward(qkv.clone(), &planes, Some(&valid), mode, BUDGET, None)
                    .unwrap();
            assert_close(&one_shot.context, &expected.context, &device);
            assert_close(&one_shot.final_mass, &expected.final_mass, &device);
            assert_close(
                &one_shot.final_weighted_values,
                &expected.final_weighted_values,
                &device,
            );
            let context_bits = bits(&one_shot.context);
            let (rows, remainder) = context_bits.as_chunks::<WIDTH>();
            assert!(remainder.is_empty());
            for (row, coords) in rows.iter().enumerate() {
                if !VALID[row / (HEADS * TOKENS)][row % TOKENS] {
                    assert_eq!(coords, &[0; WIDTH]);
                }
            }

            let mut previous: Option<CausalOutput> = None;
            for (start, end) in [(0, 2), (2, 6), (6, TOKENS)] {
                let seed = previous
                    .as_ref()
                    .map(|old| (&old.final_mass, &old.final_weighted_values));
                let actual = cubecl_cuda_forward(
                    token_slice(&qkv, start, end),
                    &planes,
                    Some(&valid.clone().slice([0..BATCH, start..end])),
                    mode,
                    BUDGET,
                    seed,
                )
                .unwrap();
                let rows =
                    expected
                        .context
                        .clone()
                        .slice([0..BATCH, 0..HEADS, start..end, 0..WIDTH]);
                assert_close(&actual.context, &rows, &device);
                let expected_prefix = composed(
                    token_slice(&qkv, 0, end),
                    &planes,
                    &valid.clone().slice([0..BATCH, 0..end]),
                    mode,
                );
                assert_close(&actual.final_mass, &expected_prefix.final_mass, &device);
                assert_close(
                    &actual.final_weighted_values,
                    &expected_prefix.final_weighted_values,
                    &device,
                );
                previous = Some(actual);
            }
        }
    }
}

#[test]
#[ignore = "Requires a CUDA device and authorization for deferred runtime validation"]
fn cuda_rejects_a_raw_buffer_with_foreign_device_metadata() {
    let device = Device::cuda(0);
    let tensor = Tensor::<1>::from_data([1.0f32], (&device, DType::F32));
    let mut raw = cuda_float(tensor, "value").unwrap();
    // Adjust the declaration only, so no second CUDA device needs to exist.
    raw.device = CubeDevice::Cuda(CudaDevice::new(1));
    let declared = Device::cuda(1);
    assert!(matches!(
        checked_cuda_storage(raw, "value", &declared),
        Err(ReferenceInputError::InvalidCudaStorage { tensor: "value" })
    ));
}

#[test]
#[ignore = "Requires a CUDA device and authorization for deferred runtime validation"]
fn cuda_preserves_carried_fp32_grouping_and_inactive_summary_bits() {
    let device = Device::cuda(0);
    let fp32 = (&device, DType::F32);
    let q = Tensor::from_data([[[[0.0f32], [0.0]]], [[[f32::NAN], [f32::NAN]]]], fp32);
    let v = Tensor::from_data([[[[-2.0e8f32], [2.0]]], [[[f32::NAN], [f32::NAN]]]], fp32);
    let planes = Tensor::from_data([[[1.0f32]]], fp32);
    let mask = Tensor::<2, Bool>::from_data([[true, true], [false, false]], &device);
    let mass = Tensor::from_data([[[1.0f32, 1.0]], [[-0.0, 2.0]]], fp32);
    let weighted = Tensor::from_data([[[[1.0e8f32], [1.0e8]]], [[[-0.0], [13.0]]]], fp32);
    let mass_before = bits(&mass);
    let weighted_before = bits(&weighted);
    let actual = cubecl_cuda_forward(
        [q.clone(), q, v],
        &planes,
        Some(&mask),
        ReferenceReadout::Fixed(RaceMode::PaperRatio),
        BUDGET,
        Some((&mass, &weighted)),
    )
    .unwrap();

    // The local -1e8 + 1 rounds to -1e8. Initializing the stream from the carry
    // would cancel first and leave a spurious nonzero value at the second token.
    assert_eq!(bits(&actual.context), [0; 4]);
    assert_eq!(values(&actual.final_mass)[..2], [2.0, 2.0]);
    assert_eq!(bits(&actual.final_weighted_values)[..2], [0; 2]);
    assert_eq!(bits(&actual.final_mass)[2..], mass_before[2..]);
    assert_eq!(
        bits(&actual.final_weighted_values)[2..],
        weighted_before[2..]
    );
    assert_eq!(bits(&mass), mass_before);
    assert_eq!(bits(&weighted), weighted_before);
}

#[test]
#[ignore = "Requires a CUDA device and authorization for deferred runtime validation"]
fn cuda_paper_zero_overlap_and_exact_public_budget_admission() {
    let device = Device::cuda(0);
    let fp32 = (&device, DType::F32);
    let [q, k, v] = [1.0f32, -1.0, 7.0].map(|scalar| Tensor::from_data([[[[scalar]]]], fp32));
    let plane = Tensor::from_data([[[1.0f32]]], fp32);
    let theta = Tensor::from_data([1000.0f32], fp32);
    let mode = ReferenceReadout::LearnedPaperRatio(&theta);
    let run = |budget| {
        cubecl_cuda_forward(
            [q.clone(), k.clone(), v.clone()],
            &plane,
            None,
            mode,
            budget,
            None,
        )
    };
    let Err(ReferenceInputError::BudgetExceeded {
        estimated_bytes,
        budget_bytes: 1,
    }) = run(1)
    else {
        panic!("one byte must reject this projected readout");
    };
    assert!(matches!(
        run(estimated_bytes - 1),
        Err(ReferenceInputError::BudgetExceeded { estimated_bytes: required, budget_bytes })
            if required == estimated_bytes && budget_bytes + 1 == required
    ));
    let actual = run(estimated_bytes).unwrap();
    assert_eq!(bits(&actual.context), [0]);
    assert_eq!(values(&actual.final_mass), [1.0, 0.0]);
    assert_eq!(values(&actual.final_weighted_values), [7.0, 0.0]);

    let wrong_mass = Tensor::<3>::zeros([1, 1, 1], fp32);
    assert!(matches!(
        cubecl_cuda_forward(
            [q.clone(), k.clone(), v.clone()],
            &plane,
            None,
            mode,
            BUDGET,
            Some((&wrong_mass, &actual.final_weighted_values))
        ),
        Err(ReferenceInputError::ShapeMismatch {
            tensor: "prefix mass",
            ..
        })
    ));
    let half_value = v.clone().cast(DType::F16);
    assert!(matches!(
        cubecl_cuda_forward([q, k, half_value], &plane, None, mode, BUDGET, None),
        Err(ReferenceInputError::DTypeMismatch {
            tensor: "value",
            actual: DType::F16,
            ..
        })
    ));
}

#[cfg(feature = "flex")]
#[test]
#[ignore = "Requires a CUDA-feature build for deferred runtime validation"]
fn cuda_route_rejects_plain_flex_inputs_without_a_fallback() {
    let device = Device::flex();
    let qkv = strided_inputs(&device);
    let result = cubecl_cuda_forward(
        qkv,
        &planes(&device),
        None,
        ReferenceReadout::Fixed(RaceMode::PaperRatio),
        BUDGET,
        None,
    );
    assert!(matches!(
        result,
        Err(ReferenceInputError::UnsupportedCudaDevice { tensor: "query", actual })
            if *actual == device
    ));
}
