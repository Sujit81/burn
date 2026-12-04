//! Projected RACE training on the unfused CubeCL CPU runtime.

use std::any::Any;

use burn::{
    backend::{
        BackendTypes,
        autodiff::{
            Autodiff,
            checkpoint::{base::Checkpointer, strategy::NoCheckpointing},
            grads::Gradients,
            ops::{Backward, Ops, OpsKind},
        },
        ops::BoolTensorOps,
    },
    tensor::{
        Bool, BoolStore, DType, Device, FloatDType, GradientCheckpointingStrategy, Shape, Tensor,
    },
};
use burn_cubecl::{
    Cube, CubeBackend, CubeDevice, FUSED,
    kernel::into_contiguous,
    ops::numeric::{empty_device_contiguous_dtype, ones},
    tensor::CubeTensor,
};
use cubecl::prelude::{CubeCount, CubeDim};

use super::{
    Assignments, RaceMode, ReadoutInput, ReadoutWorkspace, ReferenceDimensions,
    ReferenceInputError, ReferenceReadout, checked_dimensions, checked_product,
    readout::causal_assignments, validate_inputs,
};

mod backward;
mod forward;
#[cfg(test)]
mod tests;

const CHUNK_TOKENS: usize = 16;

type DispatchAutodiff = Autodiff<Cube, NoCheckpointing>;
type CpuAutodiff = Autodiff<CubeBackend, NoCheckpointing>;
type CpuAutodiffTensor = <CpuAutodiff as BackendTypes>::FloatTensorPrimitive;

#[derive(Clone, Copy, Debug)]
struct Geometry {
    qkv: [usize; 4],
    slots: usize,
    summary: usize,
    chunks: usize,
    replay_rows: usize,
}

impl Geometry {
    fn checked(dims: &ReferenceDimensions) -> Result<Self, ReferenceInputError> {
        let [batch, heads, tokens, width] = dims.qkv;
        let slots = dims.slots;
        let state_width = width
            .checked_add(1)
            .ok_or(ReferenceInputError::SizeOverflow)?;
        let summary = checked_product([slots, state_width])?;
        let chunks = tokens.div_ceil(CHUNK_TOKENS);
        let replay_rows = tokens.min(CHUNK_TOKENS);
        let streams = checked_product([batch, heads])?;
        // The kernels map units to streams with 32-bit flattened element indices.
        for size in [
            checked_product([streams, tokens, slots])?,
            checked_product([streams, tokens, width])?,
            checked_product([batch, tokens])?,
            checked_product([streams, chunks, summary])?,
            checked_product([streams, replay_rows, summary])?,
        ] {
            u32::try_from(size).map_err(|_| ReferenceInputError::SizeOverflow)?;
        }
        Ok(Self {
            qkv: dims.qkv,
            slots,
            summary,
            chunks,
            replay_rows,
        })
    }

    fn streams(&self) -> usize {
        self.qkv[0] * self.qkv[1]
    }

    fn assignment_shape(&self) -> [usize; 4] {
        let [batch, heads, tokens, _] = self.qkv;
        [batch, heads, tokens, self.slots]
    }

    fn readout_bytes(&self) -> Result<usize, ReferenceInputError> {
        let [batch, _, tokens, width] = self.qkv;
        let streams = self.streams();
        let buffers = [
            // Worst-case contiguous Q/K and their gradients.
            checked_product([4, streams, tokens, self.slots])?,
            // Contiguous V and upstream gradient, output context and V gradient.
            checked_product([4, streams, tokens, width])?,
            // Canonical FP32 validity, its contiguous copy and validity temporaries.
            checked_product([4, batch, tokens])?,
            // Forward summary, chunk-start checkpoints, local replay, suffix and context row.
            checked_product([streams, self.summary])?,
            checked_product([streams, self.chunks, self.summary])?,
            checked_product([streams, self.replay_rows, self.summary])?,
            checked_product([streams, self.summary])?,
            checked_product([streams, width])?,
        ];
        buffers
            .into_iter()
            .try_fold(0usize, usize::checked_add)
            .and_then(|elements| elements.checked_mul(size_of::<f32>()))
            .ok_or(ReferenceInputError::SizeOverflow)
    }
}

pub(super) fn checked_training_dimensions(
    qkv: [usize; 4],
    planes: [usize; 3],
    learned_scale: bool,
    budget_bytes: usize,
) -> Result<ReferenceDimensions, ReferenceInputError> {
    let mut dims = checked_dimensions(qkv, planes, None, learned_scale, usize::MAX, false)?;
    let readout_bytes = Geometry::checked(&dims)?.readout_bytes()?;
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

/// Compute the v1 causal context on unfused CubeCL CPU with FP32 state and chunk replay.
///
/// Projected inputs, frozen planes, and optional true-valid `[B,T]` visibility follow
/// [`super::validate_reference_inputs`]. Inputs use plain CubeCL CPU or autodiff with Burn
/// gradient checkpointing disabled. Tracked queries, keys, values, and learned scale are
/// differentiable. Untracked inputs retain their existing differentiation behavior.
///
/// The budget covers logical assignments, layout copies, context, gradients, and replay
/// workspace on the device. It excludes existing inputs, allocator overhead, and caller
/// operations. Shape, dtype, device, and budget violations produce typed errors before launch.
pub fn cubecl_cpu_training_context(
    [query, key, value]: [Tensor<4>; 3],
    planes: &Tensor<3>,
    validity: Option<&Tensor<2, Bool>>,
    readout: ReferenceReadout<'_>,
    budget_bytes: usize,
) -> Result<Tensor<4>, ReferenceInputError> {
    let dims = validate_inputs(
        &query,
        &key,
        Some(ReadoutInput {
            value: &value,
            readout,
            previous: None,
            workspace: ReadoutWorkspace::CubeclCpuTraining,
        }),
        planes,
        validity,
        budget_bytes,
    )?;
    let geometry = Geometry::checked(&dims)?;
    for (name, tensor) in [("query", &query), ("key", &key), ("value", &value)] {
        check_device(name, tensor.device())?;
        check_storage(&plain_float(tensor.clone(), name)?, name)?;
    }
    check_device("planes", planes.device())?;
    check_storage(&plain_float(planes.clone(), "planes")?, "planes")?;
    if let ReferenceReadout::LearnedPaperRatio(theta) = readout {
        check_device("theta", theta.device())?;
        check_storage(&plain_float(theta.clone(), "theta")?, "theta")?;
    }
    let plain_mask = validity.map(checked_mask).transpose()?;
    let raw_value = plain_float(value.clone(), "value")?;
    let [batch, _, tokens, _] = geometry.qkv;
    let canonical_mask = into_contiguous(match plain_mask {
        Some(mask) => CubeBackend::bool_into_float(mask, FloatDType::F32),
        None => ones(raw_value.device.clone(), [batch, tokens].into(), DType::F32),
    });
    let assignments = causal_assignments([query, key], planes, validity, readout, &dims);
    context(
        assignments,
        value,
        raw_value,
        canonical_mask,
        geometry,
        readout.mode(),
    )
}

fn check_device(tensor: &'static str, actual: Device) -> Result<(), ReferenceInputError> {
    if FUSED
        || actual != Device::cpu()
        || actual.gradient_checkpointing_strategy() == Some(GradientCheckpointingStrategy::Balanced)
    {
        return Err(ReferenceInputError::UnsupportedCubeclCpuDevice {
            tensor,
            actual: Box::new(actual),
        });
    }
    Ok(())
}

fn check_storage(tensor: &CubeTensor, name: &'static str) -> Result<(), ReferenceInputError> {
    if tensor.meta.shape().rank() != tensor.meta.strides().rank() {
        return Err(invalid_storage(name));
    }
    let length = tensor
        .meta
        .shape()
        .iter()
        .zip(tensor.meta.strides().iter())
        .try_fold(1usize, |total, (&dim, &stride)| {
            total.checked_add(dim.checked_sub(1)?.checked_mul(stride)?)
        })
        .and_then(|end| end.checked_mul(tensor.dtype.size()))
        .and_then(|end| u64::try_from(end).ok());
    let start = tensor.handle.offset_start.unwrap_or(0);
    let available = tensor
        .handle
        .size()
        .checked_sub(start)
        .and_then(|size| size.checked_sub(tensor.handle.offset_end.unwrap_or(0)));
    if !matches!(tensor.device, CubeDevice::Cpu(_))
        || tensor.qparams.is_some()
        || !start.is_multiple_of(tensor.dtype.size() as u64)
        || !matches!((length, available), (Some(needed), Some(available)) if needed <= available)
    {
        return Err(invalid_storage(name));
    }
    Ok(())
}

fn checked_mask(mask: &Tensor<2, Bool>) -> Result<CubeTensor, ReferenceInputError> {
    check_device("validity", mask.device())?;
    let actual = mask.dtype();
    if !matches!(actual, DType::Bool(BoolStore::U8 | BoolStore::U32)) {
        return Err(ReferenceInputError::DTypeMismatch {
            tensor: "validity",
            expected: "Bool(U8) or Bool(U32)",
            actual,
        });
    }
    let primitive = mask
        .clone()
        .without_autodiff()
        .try_into_primitive::<Cube>()
        .map_err(|_| invalid_storage("validity"))?;
    let primitive = convert_primitive(primitive, "validity")?;
    check_storage(&primitive, "validity")?;
    Ok(primitive)
}

fn plain_float<const D: usize>(
    tensor: Tensor<D>,
    name: &'static str,
) -> Result<CubeTensor, ReferenceInputError> {
    let primitive = tensor
        .without_autodiff()
        .try_into_primitive::<Cube>()
        .map_err(|_| invalid_storage(name))?;
    convert_primitive(primitive, name)
}

fn autodiff_float(
    tensor: Tensor<4>,
    name: &'static str,
) -> Result<CpuAutodiffTensor, ReferenceInputError> {
    let primitive = tensor
        .autodiff()
        .try_into_primitive::<DispatchAutodiff>()
        .map_err(|_| invalid_storage(name))?;
    convert_primitive(primitive, name)
}

// Dispatch exposes the Cube alias, which can resolve to Fusion<CubeBackend> through feature
// unification. After the capability check, an identity downcast bridges it to the raw type.
fn convert_primitive<Source: Any, Target: Any>(
    value: Source,
    name: &'static str,
) -> Result<Target, ReferenceInputError> {
    (&mut Some(value) as &mut dyn Any)
        .downcast_mut::<Option<Target>>()
        .and_then(Option::take)
        .ok_or_else(|| invalid_storage(name))
}

fn invalid_storage(tensor: &'static str) -> ReferenceInputError {
    ReferenceInputError::InvalidCubeclCpuStorage { tensor }
}

#[derive(Clone, Debug)]
struct ReadoutBuffers {
    query: CubeTensor,
    key: CubeTensor,
    value: CubeTensor,
    validity: CubeTensor,
}

fn empty_f32(like: &CubeTensor, shape: impl Into<Shape>) -> CubeTensor {
    empty_device_contiguous_dtype(
        like.client.clone(),
        like.device.clone(),
        shape.into(),
        DType::F32,
    )
}

fn stream_launch(like: &CubeTensor, geometry: &Geometry) -> (CubeCount, CubeDim) {
    let streams = u32::try_from(geometry.streams()).expect("validated CPU stream count");
    let hardware = &like.client.properties().hardware;
    // CubeCL CPU schedules units across workers and loops over cubes inside each unit.
    let units = streams.min(
        hardware
            .max_units_per_cube
            .min(hardware.max_cube_dim.0)
            .max(1),
    );
    (
        CubeCount::Static(streams.div_ceil(units), 1, 1),
        CubeDim::new_1d(units),
    )
}

fn context(
    assignments: Assignments,
    value: Tensor<4>,
    raw_value: CubeTensor,
    validity: CubeTensor,
    geometry: Geometry,
    mode: RaceMode,
) -> Result<Tensor<4>, ReferenceInputError> {
    let Assignments { query, key } = assignments;
    let inputs = ReadoutBuffers {
        query: into_contiguous(plain_float(query.clone(), "query assignments")?),
        key: into_contiguous(plain_float(key.clone(), "key assignments")?),
        value: into_contiguous(raw_value),
        validity,
    };
    let output = forward::run(&inputs, &geometry, mode);
    if !query.is_autodiff() && !key.is_autodiff() && !value.is_autodiff() {
        return Ok(Tensor::from_primitive::<Cube>(convert_primitive(
            output, "context",
        )?));
    }

    let query = autodiff_float(query, "query assignments")?;
    let key = autodiff_float(key, "key assignments")?;
    let value = autodiff_float(value, "value")?;
    let output = match ReadoutBackward
        .prepare::<NoCheckpointing>([query.node(), key.node(), value.node()])
        .compute_bound()
        .stateful()
    {
        OpsKind::Tracked(prep) => prep.finish(
            ReadoutState {
                inputs,
                geometry,
                mode,
            },
            output,
        ),
        OpsKind::UnTracked(prep) => prep.finish(output),
    };
    Ok(Tensor::from_primitive::<DispatchAutodiff>(
        convert_primitive(output, "context")?,
    ))
}

#[derive(Clone, Debug)]
struct ReadoutState {
    inputs: ReadoutBuffers,
    geometry: Geometry,
    mode: RaceMode,
}

#[derive(Debug)]
struct ReadoutBackward;

impl Backward<CubeBackend, 3> for ReadoutBackward {
    type State = ReadoutState;

    fn backward(self, ops: Ops<Self::State, 3>, grads: &mut Gradients, _: &mut Checkpointer) {
        let ReadoutState {
            inputs,
            geometry,
            mode,
        } = ops.state;
        let gradient = into_contiguous(grads.consume::<CubeBackend>(&ops.node));
        let input_grads = backward::run(&inputs, gradient, &geometry, mode);
        for (parent, gradient) in ops.parents.into_iter().zip(input_grads) {
            if let Some(parent) = parent {
                grads.register::<CubeBackend>(parent.id, gradient);
            }
        }
    }
}
