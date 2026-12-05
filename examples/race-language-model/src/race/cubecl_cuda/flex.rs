//! Checked host upload for the public CUDA projected forward entry point.

use burn::{
    backend::{Flex, flex::FlexTensor, ops::BoolTensorOps},
    tensor::{AllocationProperty, Bool, BoolStore, DType, Device, Tensor, TensorData},
};
use burn_cubecl::{Cube, CubeBackend, CubeDevice};

use super::{
    CausalOutput, PrefixInput, ReferenceDimensions, ReferenceInputError, ReferenceReadout,
    cast_primitive, check_plain, checked_product, forward_resident, invalid_storage,
    validate_forward,
};
use crate::race::flex_storage::check_layout;

const UPLOADED_BOOL: DType = DType::Bool(BoolStore::U32);

pub(super) fn forward(
    qkv: [Tensor<4>; 3],
    planes: &Tensor<3>,
    validity: Option<&Tensor<2, Bool>>,
    readout: ReferenceReadout<'_>,
    budget_bytes: usize,
    previous: Option<PrefixInput<'_>>,
) -> Result<CausalOutput, ReferenceInputError> {
    let (dims, upload) = HostInputs::read(qkv, planes, validity, readout, budget_bytes, previous)?;
    let index = 0;
    let device = CubeDevice::cuda(index)
        .map_err(|reason| ReferenceInputError::CudaDeviceUnavailable { index, reason })?;
    check_plain("query", &Device::new(device.clone()))?;
    let StagedInputs {
        qkv,
        planes,
        validity,
        theta,
        previous,
    } = upload.stage(&device)?;
    let readout = theta.as_ref().map_or_else(
        || ReferenceReadout::Fixed(readout.mode()),
        ReferenceReadout::LearnedPaperRatio,
    );
    let previous = previous
        .as_ref()
        .map(|(mass, weighted_values)| PrefixInput {
            mass,
            weighted_values,
        });
    forward_resident(qkv, &planes, validity.as_ref(), readout, previous, &dims)
}

struct HostInputs {
    qkv: [TensorData; 3],
    planes: TensorData,
    validity: Option<TensorData>,
    theta: Option<TensorData>,
    previous: Option<(TensorData, TensorData)>,
}

struct StagedInputs {
    qkv: [Tensor<4>; 3],
    planes: Tensor<3>,
    validity: Option<Tensor<2, Bool>>,
    theta: Option<Tensor<1>>,
    previous: Option<(Tensor<3>, Tensor<4>)>,
}

impl HostInputs {
    fn read(
        qkv: [Tensor<4>; 3],
        planes: &Tensor<3>,
        validity: Option<&Tensor<2, Bool>>,
        readout: ReferenceReadout<'_>,
        budget_bytes: usize,
        previous: Option<PrefixInput<'_>>,
    ) -> Result<(ReferenceDimensions, Self), ReferenceInputError> {
        let dims = validate_forward(
            qkv.each_ref(),
            planes,
            validity,
            readout,
            usize::MAX,
            previous,
        )?;
        let theta = match readout {
            ReferenceReadout::Fixed(_) => None,
            ReferenceReadout::LearnedPaperRatio(theta) => Some(theta),
        };
        let [query, key, value] = qkv;
        check_float(&query, "query")?;
        check_float(&key, "key")?;
        check_float(&value, "value")?;
        check_float(planes, "planes")?;
        if let Some(mask) = validity {
            check_mask(mask)?;
        }
        if let Some(theta) = theta {
            check_float(theta, "theta")?;
        }
        if let Some(prior) = previous {
            check_float(prior.mass, "prefix mass")?;
            check_float(prior.weighted_values, "prefix weighted values")?;
        }
        check_budget(
            &dims,
            validity.is_some(),
            theta.is_some(),
            previous.is_some(),
            budget_bytes,
        )?;

        // Materialize the logical views and convert validity before any CUDA discovery.
        let upload = Self {
            qkv: [
                host_float(query, "query")?,
                host_float(key, "key")?,
                host_float(value, "value")?,
            ],
            planes: host_float(planes.clone(), "planes")?,
            validity: validity
                .map(|mask| {
                    mask.try_to_data_dtype(UPLOADED_BOOL)
                        .map_err(|_| invalid_storage("validity"))
                })
                .transpose()?,
            theta: theta
                .map(|theta| host_float(theta.clone(), "theta"))
                .transpose()?,
            previous: previous
                .map(|prior| -> Result<_, ReferenceInputError> {
                    Ok((
                        host_float(prior.mass.clone(), "prefix mass")?,
                        host_float(prior.weighted_values.clone(), "prefix weighted values")?,
                    ))
                })
                .transpose()?,
        };
        Ok((dims, upload))
    }

    fn stage(self, device: &CubeDevice) -> Result<StagedInputs, ReferenceInputError> {
        // Tensor::from_data resolves Boolean storage to the device default.
        let validity = self
            .validity
            .map(|data| -> Result<_, ReferenceInputError> {
                let mask = CubeBackend::bool_from_data(data, device);
                let mask = cast_primitive(mask).ok_or_else(|| invalid_storage("validity"))?;
                Ok(Tensor::from_primitive::<Cube>(mask))
            })
            .transpose()?;
        let device = Device::new(device.clone());
        let fp32 = (&device, DType::F32);
        Ok(StagedInputs {
            qkv: self.qkv.map(|data| Tensor::from_data(data, fp32)),
            planes: Tensor::from_data(self.planes, fp32),
            validity,
            theta: self.theta.map(|data| Tensor::from_data(data, fp32)),
            previous: self.previous.map(|(mass, weighted)| {
                (
                    Tensor::from_data(mass, fp32),
                    Tensor::from_data(weighted, fp32),
                )
            }),
        })
    }
}

fn check_budget(
    dims: &ReferenceDimensions,
    masked: bool,
    learned: bool,
    carried: bool,
    budget_bytes: usize,
) -> Result<(), ReferenceInputError> {
    let [batch, heads, tokens, width] = dims.qkv;
    let staged_elements = [
        checked_product([3, batch, heads, tokens, width])?,
        checked_product(dims.planes)?,
        checked_product([usize::from(masked), batch, tokens])?,
        usize::from(learned),
        checked_product([usize::from(carried), batch, heads, dims.slots])?,
        checked_product([usize::from(carried), batch, heads, dims.slots, width])?,
    ];
    // All uploads use four-byte entries, including the canonical CUDA Bool(U32) mask.
    let estimated_bytes = staged_elements
        .into_iter()
        .try_fold(0usize, usize::checked_add)
        .and_then(|elements| elements.checked_mul(size_of::<f32>()))
        .and_then(|upload| dims.estimated_bytes.checked_add(upload))
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or(ReferenceInputError::SizeOverflow)?;
    if estimated_bytes > budget_bytes {
        return Err(ReferenceInputError::BudgetExceeded {
            estimated_bytes,
            budget_bytes,
        });
    }
    Ok(())
}

fn check_float<const D: usize>(
    tensor: &Tensor<D>,
    name: &'static str,
) -> Result<(), ReferenceInputError> {
    check_plain(name, &tensor.device())?;
    let primitive = tensor
        .clone()
        .try_into_primitive::<Flex>()
        .map_err(|_| invalid_storage(name))?;
    check_storage(&primitive, name)
}

fn check_mask(tensor: &Tensor<2, Bool>) -> Result<(), ReferenceInputError> {
    check_plain("validity", &tensor.device())?;
    let actual = tensor.dtype();
    if !matches!(actual, DType::Bool(BoolStore::Native | BoolStore::U8)) {
        return Err(ReferenceInputError::DTypeMismatch {
            tensor: "validity",
            expected: "Bool(Native) or Bool(U8)",
            actual,
        });
    }
    let primitive = tensor
        .clone()
        .try_into_primitive::<Flex>()
        .map_err(|_| invalid_storage("validity"))?;
    check_storage(&primitive, "validity")
}

fn check_storage(primitive: &FlexTensor, name: &'static str) -> Result<(), ReferenceInputError> {
    if primitive.data_arc().property() == AllocationProperty::Device {
        return Err(invalid_storage(name));
    }
    check_layout(primitive).ok_or_else(|| invalid_storage(name))
}

fn host_float<const D: usize>(
    tensor: Tensor<D>,
    name: &'static str,
) -> Result<TensorData, ReferenceInputError> {
    tensor
        .try_into_data_dtype(DType::F32)
        .map_err(|_| invalid_storage(name))
}

#[cfg(all(test, feature = "native-cubecl-cpu"))]
#[test]
fn flex_upload_preserves_strided_views_and_optional_payloads_on_cubecl_cpu() {
    use burn::backend::FlexDevice;

    let flex = Device::flex();
    let cpu_runtime = CubeDevice::Cpu(cubecl::cpu::CpuDevice);
    let cpu = Device::new(cpu_runtime.clone());
    let fp32 = (&flex, DType::F32);
    let qkv = [2.0f32, 4.0, 6.0].map(|start| {
        Tensor::from_data([[[[start, 555.0], [start + 1.0, 555.0]]]], fp32).slice([
            0..1,
            0..1,
            0..2,
            0..1,
        ])
    });
    let planes = Tensor::from_data([[[0.81f32]]], fp32);
    let theta = Tensor::from_data([0.76f32], fp32);
    let mass = Tensor::from_data([[[1.0f32, -0.0]]], fp32);
    let weighted_values = Tensor::from_data([[[[2.0f32], [-0.0]]]], fp32);
    let readout = ReferenceReadout::LearnedPaperRatio(&theta);
    let prior = Some(PrefixInput {
        mass: &mass,
        weighted_values: &weighted_values,
    });
    for store in [BoolStore::Native, BoolStore::U8] {
        let data =
            TensorData::from([[true, false], [false, true]]).convert_dtype(DType::Bool(store));
        let validity =
            Tensor::<2, Bool>::from_primitive::<Flex>(Flex::bool_from_data(data, &FlexDevice))
                .slice([0..2, 0..1])
                .transpose();
        assert_eq!(validity.dtype(), DType::Bool(store));
        let (_, upload) =
            HostInputs::read(qkv.clone(), &planes, Some(&validity), readout, 500, prior).unwrap();
        let staged = upload.stage(&cpu_runtime).unwrap();
        for (tensor, expected) in
            staged
                .qkv
                .into_iter()
                .zip([[2.0f32, 3.0], [4.0, 5.0], [6.0, 7.0]])
        {
            assert_eq!(tensor.device(), cpu);
            assert_eq!(tensor.into_data().try_into_vec::<f32>().unwrap(), expected);
        }
        assert_eq!(staged.planes.device(), cpu);
        assert_eq!(
            staged.planes.into_data().try_into_vec::<f32>().unwrap(),
            [0.81]
        );
        let validity = staged.validity.unwrap();
        assert_eq!(validity.device(), cpu);
        assert_eq!(validity.dtype(), UPLOADED_BOOL);
        assert_eq!(validity.into_data().try_into_vec::<u32>().unwrap(), [1, 0]);
        let theta = staged.theta.unwrap();
        assert_eq!(theta.device(), cpu);
        assert_eq!(theta.into_data().try_into_vec::<f32>().unwrap(), [0.76]);
        let (mass, weighted) = staged.previous.unwrap();
        assert_eq!(mass.device(), cpu);
        assert_eq!(weighted.device(), cpu);
        for (actual, first) in [(mass.into_data(), 1.0f32), (weighted.into_data(), 2.0)] {
            let bits: Vec<_> = actual
                .try_into_vec::<f32>()
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect();
            assert_eq!(bits, [first.to_bits(), (-0.0f32).to_bits()]);
        }
    }

    let [query, key, _] = qkv;
    let foreign_value = Tensor::<4>::zeros(query.dims(), (&cpu, DType::F32));
    assert!(matches!(
        super::cubecl_cuda_forward(
            [query, key, foreign_value],
            &planes,
            None,
            readout,
            500,
            None
        ),
        Err(ReferenceInputError::DeviceMismatch {
            tensor: "value",
            ..
        })
    ));
}
