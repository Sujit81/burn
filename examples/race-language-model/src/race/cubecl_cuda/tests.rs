//! Host checks for the shared forward kernel and deferred CUDA correctness tests.

use burn::{
    backend::ops::BoolTensorOps,
    tensor::{Bool, BoolStore, DType, Device, Tensor, TensorData},
};
use burn_cubecl::{Cube, CubeBackend, CubeDevice};
use cubecl::device::CudaDevice;

use super::super::{
    CausalOutput, RaceMode, ReferenceInputError, ReferenceReadout, cubecl_cuda_forward,
    learned_paper_ratio_forward, paper_ratio_forward, repo_bucket_mean_forward,
};
use super::{cast_primitive, checked_cuda_storage, cuda_float};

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

fn strided_validity_data(store: BoolStore) -> TensorData {
    let rows: [[bool; BATCH]; TOKENS] =
        std::array::from_fn(|token| std::array::from_fn(|batch| VALID[batch][token]));
    TensorData::from(rows).convert_dtype(DType::Bool(store))
}

fn strided_cuda_validity(store: BoolStore) -> Tensor<2, Bool> {
    let device = CubeDevice::Cuda(CudaDevice::new(0));
    let raw = CubeBackend::bool_from_data(strided_validity_data(store), &device);
    let validity =
        Tensor::<2, Bool>::from_primitive::<Cube>(cast_primitive(raw).unwrap()).transpose();
    assert_eq!(validity.dtype(), DType::Bool(store));
    validity
}

#[cfg(feature = "flex")]
fn strided_flex_validity(store: BoolStore) -> Tensor<2, Bool> {
    use burn::backend::{Flex, FlexDevice};

    let raw = Flex::bool_from_data(strided_validity_data(store), &FlexDevice);
    let validity = Tensor::<2, Bool>::from_primitive::<Flex>(raw).transpose();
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
        let valid = strided_cuda_validity(store);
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
fn cuda_resident_path_rejects_plain_flex_inputs() {
    use super::cubecl_cuda_forward_with_prefix;

    let device = Device::flex();
    let qkv = strided_inputs(&device);
    let result = cubecl_cuda_forward_with_prefix(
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

#[cfg(feature = "flex")]
struct FlexFixture {
    qkv: [Tensor<4>; 3],
    planes: Tensor<3>,
    validity: Tensor<2, Bool>,
    theta: Tensor<1>,
    mass: Tensor<3>,
    weighted: Tensor<4>,
}

#[cfg(feature = "flex")]
impl FlexFixture {
    // Assignment and learned beta: 85 FP32 cells. Readout: 26 FP32 cells.
    // Upload: Q/K/V 6, plane 1, U32 validity 2, theta 1, carry A/U 4.
    const COMPLETE_BUDGET: usize = (85 + 26 + 14) * 4;

    fn new() -> Self {
        let device = Device::flex();
        let fp32 = (&device, DType::F32);
        let projected = Tensor::from_data([[[[2.0f32], [3.0]]]], fp32);
        let validity = Tensor::<2, Bool>::from_data(
            [[true, false], [false, true]],
            (&device, DType::Bool(BoolStore::Native)),
        )
        .slice([0..2, 0..1])
        .transpose();
        Self {
            qkv: [projected.clone(), projected.clone(), projected],
            planes: Tensor::from_data([[[0.8f32]]], fp32),
            validity,
            theta: Tensor::from_data([0.76f32], fp32),
            mass: Tensor::from_data([[[1.0f32, -0.0]]], fp32),
            weighted: Tensor::from_data([[[[2.0f32], [-0.0]]]], fp32),
        }
    }

    fn forward(&self, budget: usize) -> Result<CausalOutput, ReferenceInputError> {
        cubecl_cuda_forward(
            self.qkv.clone(),
            &self.planes,
            Some(&self.validity),
            ReferenceReadout::LearnedPaperRatio(&self.theta),
            budget,
            Some((&self.mass, &self.weighted)),
        )
    }
}

#[cfg(feature = "flex")]
#[test]
fn cuda_flex_staging_checks_shapes_storage_and_complete_budget_before_discovery() {
    use burn::{
        backend::{
            Flex,
            flex::{FlexTensor, Layout},
        },
        tensor::{Bytes, Shape},
    };

    let device = Device::flex();
    let mut fixture = FlexFixture::new();
    assert!(matches!(
        fixture.forward(FlexFixture::COMPLETE_BUDGET - 1),
        Err(ReferenceInputError::BudgetExceeded {
            estimated_bytes: 500,
            budget_bytes: 499
        })
    ));
    fixture.planes = Tensor::zeros([1, 1, 2], (&device, DType::F32));
    assert!(matches!(
        fixture.forward(BUDGET),
        Err(ReferenceInputError::ShapeMismatch {
            tensor: "planes",
            ..
        })
    ));

    let mut fixture = FlexFixture::new();
    fixture.qkv[0] = Tensor::<4>::from_primitive::<Flex>(FlexTensor::new(
        Bytes::from_elems(vec![1.0f32]),
        Layout::contiguous(Shape::new([1, 1, 2, 1])),
        DType::F32,
    ));
    assert!(matches!(
        fixture.forward(BUDGET),
        Err(ReferenceInputError::InvalidCudaStorage { tensor: "query" })
    ));

    let mut fixture = FlexFixture::new();
    fixture.validity = Tensor::<2, Bool>::from_primitive::<Flex>(FlexTensor::new(
        Bytes::from_elems(vec![1u8, 2]),
        Layout::contiguous(Shape::new([1, 2])),
        DType::Bool(BoolStore::Native),
    ));
    assert!(matches!(
        fixture.forward(BUDGET),
        Err(ReferenceInputError::InvalidCudaStorage { tensor: "validity" })
    ));
}

#[cfg(all(feature = "flex", feature = "autodiff"))]
#[test]
fn cuda_flex_staging_rejects_autodiff_theta_on_the_same_physical_device() {
    let mut fixture = FlexFixture::new();
    let autodiff = Device::flex().autodiff();
    fixture.theta = Tensor::from_data([0.76f32], (&autodiff, DType::F32)).require_grad();
    assert_eq!(fixture.theta.device(), fixture.qkv[0].device());
    assert!(fixture.theta.device().is_autodiff());
    assert!(matches!(
        fixture.forward(BUDGET),
        Err(ReferenceInputError::UnsupportedCudaDevice {
            tensor: "theta",
            ..
        })
    ));
}

#[cfg(feature = "flex")]
#[test]
#[ignore = "Requires a host without a CUDA device"]
fn cuda_flex_staging_reports_unavailable_device_zero_on_driverless_host() {
    use cubecl::{RuntimeId, device::DeviceUnavailable};

    assert!(matches!(
        FlexFixture::new().forward(FlexFixture::COMPLETE_BUDGET),
        Err(ReferenceInputError::CudaDeviceUnavailable {
            index: 0,
            reason: DeviceUnavailable::NoSuchDevice {
                runtime: RuntimeId::Cuda,
                available: 0
            },
        })
    ));
}

#[cfg(feature = "flex")]
#[test]
#[ignore = "Requires a CUDA device and authorization for deferred runtime validation"]
fn cuda_flex_staging_matches_resident_learned_readout_with_strided_views_and_carry() {
    fn carry(device: &Device) -> (Tensor<3>, Tensor<4>) {
        let fp32 = (device, DType::F32);
        let mass = (0..BATCH * HEADS * 8)
            .map(|cell| (cell % 7 + 1) as f32 / 8.0)
            .collect();
        let weighted = (0..BATCH * HEADS * 8 * WIDTH)
            .map(|cell| (cell % 13) as f32 / 8.0 - 0.75)
            .collect();
        (
            Tensor::from_data(TensorData::new(mass, [BATCH, HEADS, 8]), fp32),
            Tensor::from_data(TensorData::new(weighted, [BATCH, HEADS, 8, WIDTH]), fp32),
        )
    }

    let cpu = Device::flex();
    let cuda = Device::cuda(0);
    let (cuda_mass, cuda_weighted) = carry(&cuda);
    let cuda_theta = Tensor::from_data([0.76f32], (&cuda, DType::F32));
    let expected = cubecl_cuda_forward(
        strided_inputs(&cuda),
        &planes(&cuda),
        Some(&strided_cuda_validity(BoolStore::U32)),
        ReferenceReadout::LearnedPaperRatio(&cuda_theta),
        BUDGET,
        Some((&cuda_mass, &cuda_weighted)),
    )
    .unwrap();
    let (cpu_mass, cpu_weighted) = carry(&cpu);
    let cpu_theta = Tensor::from_data([0.76f32], (&cpu, DType::F32));
    for store in [BoolStore::Native, BoolStore::U8] {
        let actual = cubecl_cuda_forward(
            strided_inputs(&cpu),
            &planes(&cpu),
            Some(&strided_flex_validity(store)),
            ReferenceReadout::LearnedPaperRatio(&cpu_theta),
            BUDGET,
            Some((&cpu_mass, &cpu_weighted)),
        )
        .unwrap();
        assert_close(&actual.context, &expected.context, &cuda);
        assert_close(&actual.final_mass, &expected.final_mass, &cuda);
        assert_close(
            &actual.final_weighted_values,
            &expected.final_weighted_values,
            &cuda,
        );
    }
}
