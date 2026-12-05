//! Direct CubeCL CUDA source for the projected FP32 forward operator.

use burn::{
    backend::ops::BoolTensorOps,
    tensor::{Bool, BoolStore, DType, Device, FloatDType, Tensor},
};
use burn_cubecl::{
    Cube, CubeBackend, CubeDevice, FUSED, kernel::into_contiguous, ops::numeric::ones,
    tensor::CubeTensor,
};
use cubecl::{
    RuntimeId,
    prelude::{CubeCount, CubeDim},
};

use super::{
    Assignments, CausalOutput, PrefixInput, ReadoutInput, ReadoutWorkspace, ReferenceDimensions,
    ReferenceInputError, ReferenceReadout, checked_dimensions, checked_product,
    cubecl_storage::{cast_primitive, empty_f32, within_backing_storage},
    readout::causal_assignments,
    validate_inputs,
};

#[cfg(feature = "flex")]
mod flex;
mod forward;
#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Debug)]
struct Geometry {
    qkv: [usize; 4],
    slots: usize,
    streams: u32,
}

impl Geometry {
    fn checked(dims: &ReferenceDimensions) -> Result<Self, ReferenceInputError> {
        let [batch, heads, tokens, width] = dims.qkv;
        let slots = dims.slots;
        let streams = checked_product([batch, heads])?;
        // Bound both flat indexes and byte offsets for the 32-bit launch.
        for elements in [
            checked_product([streams, tokens, slots])?,
            checked_product([streams, tokens, width])?,
            checked_product([streams, slots, width])?,
            checked_product([batch, tokens])?,
        ] {
            let bytes = checked_product([elements, size_of::<f32>()])?;
            u32::try_from(bytes).map_err(|_| ReferenceInputError::SizeOverflow)?;
        }
        Ok(Self {
            qkv: dims.qkv,
            slots,
            streams: u32::try_from(streams).map_err(|_| ReferenceInputError::SizeOverflow)?,
        })
    }

    fn readout_bytes(self, carries_prefix: bool) -> Result<usize, ReferenceInputError> {
        let [batch, heads, tokens, width] = self.qkv;
        let summaries = 1 + usize::from(carries_prefix);
        let buffers = [
            // Contiguous Q/K assignments, contiguous V and output context.
            checked_product([2, batch, heads, tokens, self.slots])?,
            checked_product([2, batch, heads, tokens, width])?,
            // Canonical validity, its contiguous copy and validity temporaries.
            checked_product([3, batch, tokens])?,
            // Final state doubles as working storage. Strided carry may need copies.
            checked_product([summaries, batch, heads, self.slots])?,
            checked_product([summaries, batch, heads, self.slots, width])?,
        ];
        buffers
            .into_iter()
            .try_fold(0usize, usize::checked_add)
            .and_then(|elements| elements.checked_mul(size_of::<f32>()))
            .ok_or(ReferenceInputError::SizeOverflow)
    }

    fn launch(self, value: &CubeTensor) -> Result<(CubeCount, CubeDim), ReferenceInputError> {
        let hardware = &value.client.properties().hardware;
        let units = 128
            .min(hardware.max_units_per_cube)
            .min(hardware.max_cube_dim.0);
        let failure = || ReferenceInputError::UnsupportedCudaLaunch {
            streams: self.streams,
        };
        if units == 0 {
            return Err(failure());
        }
        let blocks = self.streams.div_ceil(units);
        if blocks > hardware.max_cube_count.0 || blocks.checked_mul(units).is_none() {
            return Err(failure());
        }
        Ok((CubeCount::Static(blocks, 1, 1), CubeDim::new_1d(units)))
    }
}

pub(crate) fn checked_forward_dimensions(
    qkv: [usize; 4],
    planes: [usize; 3],
    learned_scale: bool,
    carries_prefix: bool,
    budget_bytes: usize,
) -> Result<ReferenceDimensions, ReferenceInputError> {
    let mut dims = checked_dimensions(qkv, planes, None, learned_scale, usize::MAX, false)?;
    let readout_bytes = Geometry::checked(&dims)?.readout_bytes(carries_prefix)?;
    dims.estimated_bytes = dims
        .estimated_bytes
        .checked_add(readout_bytes)
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or(ReferenceInputError::SizeOverflow)?;
    if dims.estimated_bytes > budget_bytes {
        return Err(ReferenceInputError::BudgetExceeded {
            estimated_bytes: dims.estimated_bytes,
            budget_bytes,
        });
    }
    Ok(dims)
}

struct ReadoutBuffers {
    query: CubeTensor,
    key: CubeTensor,
    value: CubeTensor,
    validity: CubeTensor,
    previous: Option<(CubeTensor, CubeTensor)>,
}

/// Compute projected v1 RACE context and compact inclusive summaries on CUDA.
///
/// Homogeneous plain CUDA FP32 inputs run on their existing device. With the
/// `flex` feature, homogeneous plain Flex FP32 inputs upload to checked CUDA
/// device zero. Both paths require unfused execution and return CUDA-resident
/// context and summaries. The optional previous pair contains `[B,H,S]` mass
/// and `[B,H,S,D]` weighted values from the prior prefix on the input device.
///
/// The budget covers logical assignment, readout and layout buffers. For Flex
/// inputs it also includes the destination payload of every uploaded tensor,
/// with four bytes per validity entry. Host copies and allocator overhead are
/// outside this logical estimate.
pub fn cubecl_cuda_forward(
    qkv: [Tensor<4>; 3],
    planes: &Tensor<3>,
    validity: Option<&Tensor<2, Bool>>,
    readout: ReferenceReadout<'_>,
    budget_bytes: usize,
    previous: Option<(&Tensor<3>, &Tensor<4>)>,
) -> Result<CausalOutput, ReferenceInputError> {
    let previous = previous.map(|(mass, weighted_values)| PrefixInput {
        mass,
        weighted_values,
    });
    #[cfg(feature = "flex")]
    if qkv[0].device() == Device::flex() {
        return flex::forward(qkv, planes, validity, readout, budget_bytes, previous);
    }
    cubecl_cuda_forward_with_prefix(qkv, planes, validity, readout, budget_bytes, previous)
}

pub(crate) fn cubecl_cuda_forward_with_prefix(
    qkv: [Tensor<4>; 3],
    planes: &Tensor<3>,
    validity: Option<&Tensor<2, Bool>>,
    readout: ReferenceReadout<'_>,
    budget_bytes: usize,
    previous: Option<PrefixInput<'_>>,
) -> Result<CausalOutput, ReferenceInputError> {
    let dims = validate_forward(
        qkv.each_ref(),
        planes,
        validity,
        readout,
        budget_bytes,
        previous,
    )?;
    forward_resident(qkv, planes, validity, readout, previous, &dims)
}

fn validate_forward(
    [query, key, value]: [&Tensor<4>; 3],
    planes: &Tensor<3>,
    validity: Option<&Tensor<2, Bool>>,
    readout: ReferenceReadout<'_>,
    budget_bytes: usize,
    previous: Option<PrefixInput<'_>>,
) -> Result<ReferenceDimensions, ReferenceInputError> {
    validate_inputs(
        query,
        key,
        Some(ReadoutInput {
            value,
            readout,
            previous,
            workspace: ReadoutWorkspace::CubeclCudaForward,
        }),
        planes,
        validity,
        budget_bytes,
    )
}

fn forward_resident(
    [query, key, value]: [Tensor<4>; 3],
    planes: &Tensor<3>,
    validity: Option<&Tensor<2, Bool>>,
    readout: ReferenceReadout<'_>,
    previous: Option<PrefixInput<'_>>,
    dims: &ReferenceDimensions,
) -> Result<CausalOutput, ReferenceInputError> {
    let geometry = Geometry::checked(dims)?;
    // Validate every externally supplied primitive before issuing device operations.
    cuda_float(query.clone(), "query")?;
    cuda_float(key.clone(), "key")?;
    cuda_float(planes.clone(), "planes")?;
    if let ReferenceReadout::LearnedPaperRatio(theta) = readout {
        cuda_float(theta.clone(), "theta")?;
    }
    let value = cuda_float(value, "value")?;
    let mask = validity.map(cuda_mask).transpose()?;
    let previous = previous
        .map(|prior| -> Result<_, ReferenceInputError> {
            Ok((
                cuda_float(prior.mass.clone(), "prefix mass")?,
                cuda_float(prior.weighted_values.clone(), "prefix weighted values")?,
            ))
        })
        .transpose()?;
    let launch = geometry.launch(&value)?;

    let [batch, _, tokens, _] = geometry.qkv;
    let canonical_mask = into_contiguous(match mask {
        Some(mask) => CubeBackend::bool_into_float(mask, FloatDType::F32),
        None => ones(value.device.clone(), [batch, tokens].into(), DType::F32),
    });
    let Assignments { query, key } =
        causal_assignments([query, key], planes, validity, readout, dims);
    let inputs = ReadoutBuffers {
        query: into_contiguous(cuda_float(query, "query assignments")?),
        key: into_contiguous(cuda_float(key, "key assignments")?),
        value: into_contiguous(value),
        validity: canonical_mask,
        previous: previous
            .map(|(mass, weighted)| (into_contiguous(mass), into_contiguous(weighted))),
    };
    let (context, mass, weighted) = forward::run(inputs, &geometry, readout.mode(), launch);
    Ok(CausalOutput {
        context: wrap_output(context, "context")?,
        final_mass: wrap_output(mass, "final mass")?,
        final_weighted_values: wrap_output(weighted, "final weighted values")?,
    })
}

fn cuda_float<const D: usize>(
    tensor: Tensor<D>,
    name: &'static str,
) -> Result<CubeTensor, ReferenceInputError> {
    let device = tensor.device();
    check_plain(name, &device)?;
    let primitive = tensor
        .try_into_primitive::<Cube>()
        .map_err(|_| unsupported_device(name, &device))?;
    checked_cuda_storage(
        cast_primitive(primitive).ok_or_else(|| invalid_storage(name))?,
        name,
        &device,
    )
}

fn cuda_mask(tensor: &Tensor<2, Bool>) -> Result<CubeTensor, ReferenceInputError> {
    let device = tensor.device();
    check_plain("validity", &device)?;
    let actual = tensor.dtype();
    if !matches!(actual, DType::Bool(BoolStore::U8 | BoolStore::U32)) {
        return Err(ReferenceInputError::DTypeMismatch {
            tensor: "validity",
            expected: "Bool(U8) or Bool(U32)",
            actual,
        });
    }
    let primitive = tensor
        .clone()
        .try_into_primitive::<Cube>()
        .map_err(|_| unsupported_device("validity", &device))?;
    checked_cuda_storage(
        cast_primitive(primitive).ok_or_else(|| invalid_storage("validity"))?,
        "validity",
        &device,
    )
}

fn check_plain(name: &'static str, device: &Device) -> Result<(), ReferenceInputError> {
    if FUSED || device.is_autodiff() || device.settings().float_dtype != FloatDType::F32 {
        return Err(unsupported_device(name, device));
    }
    Ok(())
}

fn checked_cuda_storage(
    tensor: CubeTensor,
    name: &'static str,
    device: &Device,
) -> Result<CubeTensor, ReferenceInputError> {
    let CubeDevice::Cuda(cuda) = &tensor.device else {
        return Err(unsupported_device(name, device));
    };
    // Extension-created primitives can declare a different device from their
    // storage. Compare the allocation and client against CUDA's raw device ID.
    let service = tensor.client.service_id();
    if u16::try_from(cuda.index).is_err()
        || tensor.client.name() != "cuda"
        || tensor.handle.service != service
        || service.device != RuntimeId::strip(tensor.device.to_id())
    {
        return Err(invalid_storage(name));
    }
    // A contiguous subview can retain its full backing when passed to a
    // kernel. The U32 launcher must also be able to encode that handle.
    if tensor.meta.is_tiled()
        || u32::try_from(tensor.handle.size()).is_err()
        || !within_backing_storage(&tensor)
    {
        return Err(invalid_storage(name));
    }
    Ok(tensor)
}

fn unsupported_device(tensor: &'static str, device: &Device) -> ReferenceInputError {
    ReferenceInputError::UnsupportedCudaDevice {
        tensor,
        actual: Box::new(device.clone()),
    }
}

fn invalid_storage(tensor: &'static str) -> ReferenceInputError {
    ReferenceInputError::InvalidCudaStorage { tensor }
}

fn wrap_output<const D: usize>(
    tensor: CubeTensor,
    name: &'static str,
) -> Result<Tensor<D>, ReferenceInputError> {
    Ok(Tensor::from_primitive::<Cube>(
        cast_primitive(tensor).ok_or_else(|| invalid_storage(name))?,
    ))
}
