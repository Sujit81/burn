//! Isolated P3/L3 experiment for projected PaperRatio readout on Flex FP32.
//!
//! The experiment accepts assignments after table softmax. It does not select or
//! modify a decoder, assignment implementation, training route, or cache backend.

mod kernel;

#[cfg(all(test, feature = "native-flex"))]
mod diagnostic;
#[cfg(test)]
mod fixtures;
#[cfg(all(test, feature = "tinystories-trial"))]
pub(crate) mod readout_audit;
#[cfg(test)]
mod tests;

use std::{fmt, sync::Arc};

use burn::{
    backend::{
        BackendTypes, Flex,
        autodiff::{
            Autodiff,
            checkpoint::{base::Checkpointer, strategy::NoCheckpointing},
            grads::Gradients,
            ops::{Backward, Ops, OpsKind},
        },
        flex::FlexTensor,
    },
    tensor::{Bool, BoolStore, DType, Device, GradientCheckpointingStrategy, Tensor, TensorData},
};

/// Three tables of eight corners in table-major order.
pub const SLOTS: usize = 24;
const BLOCK: usize = 16;
type NativeAd = Autodiff<Flex, NoCheckpointing>;
type AdTensor = <NativeAd as BackendTypes>::FloatTensorPrimitive;

/// Post-softmax Q/K assignments `[B,H,T,24]`, values `[B,H,T,D]`, and true-is-valid `[B,T]`.
///
/// Projected tensors must be contiguous Flex FP32. Validity may use Native or U8
/// Boolean storage. A masked row is skipped before reading any float payload.
#[derive(Clone, Copy)]
pub struct Projected<'a> {
    pub query: &'a Tensor<4>,
    pub key: &'a Tensor<4>,
    pub value: &'a Tensor<4>,
    pub validity: Option<&'a Tensor<2, Bool>>,
}

/// Experimental admission or append failure.
#[derive(Debug, PartialEq, Eq)]
pub enum ExperimentError {
    Shape(&'static str),
    Storage(&'static str),
    Device(&'static str),
    Untracked,
    SizeOverflow,
    Budget {
        required: usize,
        limit: usize,
    },
    Position {
        lane: usize,
        expected: usize,
        proposed: usize,
    },
    PositionLimit {
        lane: usize,
        end: usize,
        limit: usize,
    },
    NonFinite,
}

impl fmt::Display for ExperimentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Shape(name) => write!(f, "invalid experimental {name} shape"),
            Self::Storage(name) => write!(
                f,
                "unsupported experimental {name} dtype or contiguous storage"
            ),
            Self::Device(name) => write!(
                f,
                "unsupported experimental {name} device or autodiff strategy"
            ),
            Self::Untracked => write!(
                f,
                "experimental training requires a tracked projected input"
            ),
            Self::SizeOverflow => write!(f, "experimental workspace size overflow"),
            Self::Budget { required, limit } => write!(
                f,
                "experimental workspace needs {required} bytes with a limit of {limit}"
            ),
            Self::Position {
                lane,
                expected,
                proposed,
            } => write!(
                f,
                "lane {lane} expected start {expected}, received {proposed}"
            ),
            Self::PositionLimit { lane, end, limit } => {
                write!(f, "lane {lane} ends at {end}, above limit {limit}")
            }
            Self::NonFinite => write!(f, "nonfinite experimental append output or carry"),
        }
    }
}

impl std::error::Error for ExperimentError {}

/// Logical experimental training allocation, exclusive of caller-owned inputs and AD bookkeeping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrainingWorkspace {
    pub total_bytes: usize,
    pub boundary_bytes: usize,
    pub replay_bytes_per_stream: usize,
}

#[derive(Clone, Copy, Debug)]
struct Geometry {
    dims: [usize; 4],
    streams: usize,
    summary: usize,
    blocks: usize,
    assigned: usize,
    values: usize,
    states: usize,
}

impl Geometry {
    fn checked(dims: [usize; 4]) -> Result<Self, ExperimentError> {
        let [batch, heads, tokens, width] = dims;
        if dims.contains(&0) {
            return Err(ExperimentError::Shape("projected input"));
        }
        let streams = product([batch, heads])?;
        let summary = product([
            SLOTS,
            width.checked_add(1).ok_or(ExperimentError::SizeOverflow)?,
        ])?;
        Ok(Self {
            dims,
            streams,
            summary,
            blocks: tokens.div_ceil(BLOCK),
            assigned: product([streams, tokens, SLOTS])?,
            values: product([streams, tokens, width])?,
            states: product([streams, summary])?,
        })
    }

    fn training(self) -> Result<TrainingWorkspace, ExperimentError> {
        let [_, _, tokens, width] = self.dims;
        let boundary = product([self.states, self.blocks])?;
        let replay = product([tokens.min(BLOCK), self.summary])?;
        // Output and optional contiguous upstream plus all three gradients; also charge
        // forward running state and all backward scratch even if their lifetimes differ.
        let total_bytes = float_bytes([
            self.values,
            self.values,
            self.values,
            self.assigned,
            self.assigned,
            self.states,
            boundary,
            product([self.streams, replay])?,
            self.states,
            product([self.streams, width])?,
        ])?;
        Ok(TrainingWorkspace {
            total_bytes,
            boundary_bytes: float_bytes([boundary])?,
            replay_bytes_per_stream: float_bytes([replay])?,
        })
    }

    fn inference(self) -> Result<usize, ExperimentError> {
        let fp32 = float_bytes([self.values, self.states, self.states])?;
        bytes_with_positions(fp32, product([2, self.dims[0]])?)
    }
}

/// Compute the training readout workspace for `[B,H,T,D]` before allocating.
pub fn training_workspace(dims: [usize; 4]) -> Result<TrainingWorkspace, ExperimentError> {
    Geometry::checked(dims)?.training()
}

#[cfg(any(feature = "key-norm-gate-v1", feature = "double-beta-v1"))]
pub(crate) fn evaluation_workspace(dims: [usize; 4]) -> Result<usize, ExperimentError> {
    let geometry = Geometry::checked(dims)?;
    float_bytes([geometry.values, geometry.states])
}

fn product<const N: usize>(dims: [usize; N]) -> Result<usize, ExperimentError> {
    dims.into_iter()
        .try_fold(1, usize::checked_mul)
        .ok_or(ExperimentError::SizeOverflow)
}

fn float_bytes<const N: usize>(counts: [usize; N]) -> Result<usize, ExperimentError> {
    counts
        .into_iter()
        .try_fold(0, usize::checked_add)
        .and_then(|count| count.checked_mul(size_of::<f32>()))
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or(ExperimentError::SizeOverflow)
}

fn bytes_with_positions(fp32: usize, positions: usize) -> Result<usize, ExperimentError> {
    fp32.checked_add(product([positions, size_of::<usize>()])?)
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or(ExperimentError::SizeOverflow)
}

fn authorize(required: usize, limit: usize) -> Result<(), ExperimentError> {
    if required > limit {
        Err(ExperimentError::Budget { required, limit })
    } else {
        Ok(())
    }
}

fn device(device: Device, training: bool, name: &'static str) -> Result<(), ExperimentError> {
    if device != Device::flex()
        || (device.is_autodiff()
            && (!training
                || device.gradient_checkpointing_strategy()
                    != Some(GradientCheckpointingStrategy::Disabled)))
    {
        return Err(ExperimentError::Device(name));
    }
    Ok(())
}

impl<'a> Projected<'a> {
    fn geometry(self) -> Result<Geometry, ExperimentError> {
        for (tensor, name) in self.floats() {
            if tensor.rank() != 4 {
                return Err(ExperimentError::Shape(name));
            }
        }
        let shape = self.value.dims();
        let [b, h, t, _] = shape;
        for (tensor, name) in [
            (self.query, "query assignments"),
            (self.key, "key assignments"),
        ] {
            if tensor.dims() != [b, h, t, SLOTS] {
                return Err(ExperimentError::Shape(name));
            }
        }
        if self
            .validity
            .is_some_and(|mask| mask.rank() != 2 || mask.dims() != [b, t])
        {
            return Err(ExperimentError::Shape("validity"));
        }
        Geometry::checked(shape)
    }

    fn floats(self) -> [(&'a Tensor<4>, &'static str); 3] {
        [
            (self.query, "query assignments"),
            (self.key, "key assignments"),
            (self.value, "values"),
        ]
    }
}

fn dense_span(tensor: &FlexTensor) -> Option<std::ops::Range<usize>> {
    let layout = tensor.layout();
    if layout.shape().num_dims() != layout.strides().len() || !tensor.is_contiguous() {
        return None;
    }
    let size = tensor.dtype().size();
    let bytes = tensor.bytes();
    if !bytes.len().is_multiple_of(size) || bytes.as_ptr().align_offset(size) != 0 {
        return None;
    }
    let count = layout
        .shape()
        .as_slice()
        .iter()
        .try_fold(1usize, |n, &dim| n.checked_mul(dim))?;
    let start = layout.start_offset();
    let end = start.checked_add(count)?;
    (end <= bytes.len() / size).then_some(start..end)
}

fn fp32(tensor: &FlexTensor) -> Option<&[f32]> {
    (tensor.dtype() == DType::F32).then_some(())?;
    let span = dense_span(tensor)?;
    tensor.storage::<f32>().get(span)
}

fn mask_bytes(mask: &FlexTensor) -> Option<&[u8]> {
    matches!(mask.dtype(), DType::Bool(BoolStore::Native | BoolStore::U8)).then_some(())?;
    let span = dense_span(mask)?;
    mask.storage::<u8>().get(span)
}

fn checked_validity(
    input: Projected<'_>,
    training: bool,
) -> Result<Option<FlexTensor>, ExperimentError> {
    input
        .validity
        .map(|mask| {
            device(mask.device(), training, "validity")?;
            let error = ExperimentError::Storage("validity");
            let tensor = mask
                .clone()
                .without_autodiff()
                .try_into_primitive::<Flex>()
                .map_err(|_| ExperimentError::Storage("validity"))?;
            mask_bytes(&tensor).ok_or(error)?;
            Ok(tensor)
        })
        .transpose()
}

fn plain(tensor: &Tensor<4>, name: &'static str) -> Result<FlexTensor, ExperimentError> {
    device(tensor.device(), false, name)?;
    let raw = tensor
        .clone()
        .try_into_primitive::<Flex>()
        .map_err(|_| ExperimentError::Storage(name))?;
    fp32(&raw).ok_or(ExperimentError::Storage(name))?;
    Ok(raw)
}

fn tracked(tensor: &Tensor<4>, name: &'static str) -> Result<AdTensor, ExperimentError> {
    device(tensor.device(), true, name)?;
    let raw = tensor
        .clone()
        .autodiff()
        .try_into_primitive::<NativeAd>()
        .map_err(|_| ExperimentError::Storage(name))?;
    fp32(raw.primitive()).ok_or(ExperimentError::Storage(name))?;
    Ok(raw)
}

/// Train the isolated causal readout without a carried summary. The returned context is the
/// only differentiable output. Its tape stores a prefix strictly before each 16-token block.
pub fn training_context(input: Projected<'_>, budget: usize) -> Result<Tensor<4>, ExperimentError> {
    let geometry = input.geometry()?;
    authorize(geometry.training()?.total_bytes, budget)?;
    if !input.floats().iter().any(|(tensor, _)| tensor.is_tracked()) {
        return Err(ExperimentError::Untracked);
    }
    let validity = checked_validity(input, true)?;
    let [(q, q_name), (k, k_name), (v, v_name)] = input.floats();
    let (q, k, v) = (
        tracked(q, q_name)?,
        tracked(k, k_name)?,
        tracked(v, v_name)?,
    );
    let run = kernel::forward(
        geometry,
        views(
            [q.primitive(), k.primitive(), v.primitive()],
            validity.as_ref(),
        ),
        None,
        true,
    );
    #[cfg(all(test, feature = "tinystories-trial"))]
    readout_audit::observe(
        geometry,
        views(
            [q.primitive(), k.primitive(), v.primitive()],
            validity.as_ref(),
        ),
        &run,
    );
    let output = raw_output(run.context, geometry.dims);
    let output = match BoundaryBackward
        .prepare::<NoCheckpointing>([q.node(), k.node(), v.node()])
        .compute_bound()
        .stateful()
    {
        OpsKind::Tracked(prep) => prep.finish(
            Tape {
                geometry,
                inputs: [q.into_primitive(), k.into_primitive(), v.into_primitive()],
                validity,
                boundaries: Arc::new(run.boundaries.expect("training forward saves boundaries")),
            },
            output,
        ),
        OpsKind::UnTracked(prep) => prep.finish(output),
    };
    Ok(Tensor::from_primitive::<NativeAd>(output))
}

#[cfg(any(feature = "key-norm-gate-v1", feature = "double-beta-v1"))]
pub(crate) fn evaluation_context(
    input: Projected<'_>,
    budget: usize,
) -> Result<Tensor<4>, ExperimentError> {
    let geometry = input.geometry()?;
    authorize(evaluation_workspace(geometry.dims)?, budget)?;
    let validity = checked_validity(input, false)?;
    let [(q, q_name), (k, k_name), (v, v_name)] = input.floats();
    let inputs = [plain(q, q_name)?, plain(k, k_name)?, plain(v, v_name)?];
    let run = kernel::forward(
        geometry,
        views(inputs.each_ref(), validity.as_ref()),
        None,
        false,
    );
    if run
        .context
        .iter()
        .chain(&run.summaries)
        .any(|value| !value.is_finite())
    {
        return Err(ExperimentError::NonFinite);
    }
    Ok(Tensor::from_primitive::<Flex>(raw_output(
        run.context,
        geometry.dims,
    )))
}

fn views<'a>(qkv: [&'a FlexTensor; 3], validity: Option<&'a FlexTensor>) -> kernel::Inputs<'a> {
    kernel::Inputs {
        qkv: qkv.map(|tensor| fp32(tensor).expect("admitted projected FP32")),
        validity: validity.map(|mask| mask_bytes(mask).expect("admitted validity")),
    }
}

fn raw_output(values: Vec<f32>, shape: [usize; 4]) -> FlexTensor {
    FlexTensor::from_data(TensorData::new(values, shape))
}

#[derive(Clone, Debug)]
struct Tape {
    geometry: Geometry,
    inputs: [FlexTensor; 3],
    validity: Option<FlexTensor>,
    boundaries: Arc<Vec<f32>>,
}

#[derive(Debug)]
struct BoundaryBackward;

impl Backward<Flex, 3> for BoundaryBackward {
    type State = Tape;

    fn backward(self, ops: Ops<Tape, 3>, gradients: &mut Gradients, _: &mut Checkpointer) {
        let tape = ops.state;
        let adjoint = gradients.consume::<Flex>(&ops.node);
        let adjoint = if adjoint.is_contiguous() {
            adjoint
        } else {
            adjoint.to_contiguous()
        };
        let derivatives = kernel::backward(
            tape.geometry,
            views(tape.inputs.each_ref(), tape.validity.as_ref()),
            fp32(&adjoint).expect("experimental context FP32 adjoint"),
            &tape.boundaries,
        );
        let [b, h, t, _] = tape.geometry.dims;
        let assigned = [b, h, t, SLOTS];
        for ((parent, values), shape) in
            ops.parents
                .into_iter()
                .zip(derivatives)
                .zip([assigned, assigned, tape.geometry.dims])
        {
            if let Some(parent) = parent {
                gradients.register::<Flex>(parent.id, raw_output(values, shape));
            }
        }
    }
}

/// Independent carried inference state for caller-projected inputs on plain Flex.
///
/// The caller must rotate Q/K at the supplied absolute starts before assigning slots.
/// This cache is separate from verified model sessions and stores no history or training tape.
pub struct ProjectedCache {
    shape: [usize; 3],
    max_position: usize,
    positions: Vec<usize>,
    carry: Vec<f32>,
}

impl ProjectedCache {
    /// Create zero summaries and zero cursors. The budget includes the persistent state.
    pub fn new(
        [b, h, d]: [usize; 3],
        max_position: usize,
        budget: usize,
    ) -> Result<Self, ExperimentError> {
        let geometry = Geometry::checked([b, h, 1, d])?;
        authorize(
            bytes_with_positions(float_bytes([geometry.states])?, b)?,
            budget,
        )?;
        Ok(Self {
            shape: [b, h, d],
            max_position,
            positions: vec![0; b],
            carry: vec![0.0; geometry.states],
        })
    }

    /// Current absolute position of each lane.
    pub fn positions(&self) -> &[usize] {
        &self.positions
    }

    /// Interleaved `[B,H,24,1+D]`, with mass followed by the weighted value for each slot.
    pub fn summaries(&self) -> &[f32] {
        &self.carry
    }

    /// Stage and commit a projected append. Starts must equal the current cursors.
    /// Each lane advances through its last valid row, skipping trailing padding. Interior
    /// holes consume their absolute position but never update A/U. A parked lane retains every bit.
    pub fn append(
        &mut self,
        input: Projected<'_>,
        starts: &[usize],
        budget: usize,
    ) -> Result<Tensor<4>, ExperimentError> {
        let geometry = input.geometry()?;
        let [b, h, t, d] = geometry.dims;
        if self.shape != [b, h, d] || starts.len() != b {
            return Err(ExperimentError::Shape("cache lanes"));
        }
        authorize(geometry.inference()?, budget)?;
        let validity = checked_validity(input, false)?;
        let mask = validity.as_ref().and_then(mask_bytes);
        let mut positions = Vec::with_capacity(b);
        for (lane, (&expected, &start)) in self.positions.iter().zip(starts).enumerate() {
            if expected != start {
                return Err(ExperimentError::Position {
                    lane,
                    expected,
                    proposed: start,
                });
            }
            let count = mask.map_or(t, |mask| {
                mask[lane * t..(lane + 1) * t]
                    .iter()
                    .rposition(|&valid| valid != 0)
                    .map_or(0, |last| last + 1)
            });
            let end = start
                .checked_add(count)
                .ok_or(ExperimentError::SizeOverflow)?;
            if end > self.max_position {
                return Err(ExperimentError::PositionLimit {
                    lane,
                    end,
                    limit: self.max_position,
                });
            }
            positions.push(end);
        }
        let [(q, q_name), (k, k_name), (v, v_name)] = input.floats();
        let inputs = [plain(q, q_name)?, plain(k, k_name)?, plain(v, v_name)?];
        let run = kernel::forward(
            geometry,
            views(inputs.each_ref(), validity.as_ref()),
            Some(&self.carry),
            false,
        );
        if run
            .context
            .iter()
            .chain(&run.summaries)
            .any(|value| !value.is_finite())
        {
            return Err(ExperimentError::NonFinite);
        }
        let output = Tensor::from_primitive::<Flex>(raw_output(run.context, geometry.dims));
        self.positions = positions;
        self.carry = run.summaries;
        Ok(output)
    }
}
