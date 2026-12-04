//! Autodiff registration for the native Flex training context.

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
    tensor::{Bool, Device, GradientCheckpointingStrategy, Tensor},
};

use super::{
    Assignments, RaceMode, ReadoutInput, ReadoutWorkspace, ReferenceDimensions,
    ReferenceInputError, ReferenceReadout, native_flex, native_flex_backward,
    readout::causal_assignments, validate_inputs,
};

type NativeAutodiff = Autodiff<Flex, NoCheckpointing>;
type NativeAutodiffTensor = <NativeAutodiff as BackendTypes>::FloatTensorPrimitive;

/// Differentiate the v1 causal context on Flex FP32 with native chunk replay.
///
/// Uses the projected inputs and optional right-padded Boolean validity described by
/// [`validate_reference_inputs`](super::validate_reference_inputs). Supports plain Flex inputs
/// and Flex with autodiff and gradient checkpointing disabled. Plain inputs act as constants.
/// Native and U8 validity storage are supported.
///
/// The budget covers shared assignment buffers and the native forward and backward logical
/// buffers, including layout copies, gradient arrays, checkpoints, and bounded replay storage.
/// Existing inputs, autodiff/runtime overhead, and the caller's other operations are excluded.
pub fn native_flex_training_context(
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
            workspace: ReadoutWorkspace::NativeFlexTraining,
        }),
        planes,
        validity,
        budget_bytes,
    )?;
    for (name, tensor) in [("query", &query), ("key", &key), ("value", &value)] {
        check_float(tensor, name)?;
    }
    check_float(planes, "planes")?;
    if let ReferenceReadout::LearnedPaperRatio(theta) = readout {
        check_float(theta, "theta")?;
    }
    let plain_validity = validity.map(plain_training_validity).transpose()?;
    let assignments = causal_assignments([query, key], planes, validity, readout, &dims);
    context(assignments, value, plain_validity, readout.mode(), dims)
}

pub(crate) fn check_native_training_device(
    tensor: &'static str,
    actual: Device,
) -> Result<(), ReferenceInputError> {
    if actual != Device::flex()
        || (actual.is_autodiff()
            && actual.gradient_checkpointing_strategy()
                != Some(GradientCheckpointingStrategy::Disabled))
    {
        return Err(ReferenceInputError::UnsupportedNativeTrainingDevice {
            tensor,
            actual: Box::new(actual),
        });
    }
    Ok(())
}

pub(crate) fn check_native_training_validity(
    mask: &Tensor<2, Bool>,
) -> Result<(), ReferenceInputError> {
    plain_training_validity(mask).map(drop)
}

fn plain_training_validity(mask: &Tensor<2, Bool>) -> Result<Tensor<2, Bool>, ReferenceInputError> {
    check_native_training_device("validity", mask.device())?;
    let mask = mask.clone().without_autodiff();
    native_flex::check_mask_storage(&mask)?;
    Ok(mask)
}

fn check_float<const D: usize>(
    tensor: &Tensor<D>,
    name: &'static str,
) -> Result<(), ReferenceInputError> {
    check_native_training_device(name, tensor.device())?;
    native_flex::check_float_storage(&tensor.clone().without_autodiff(), name)
}

fn context(
    assignments: Assignments,
    value: Tensor<4>,
    validity: Option<Tensor<2, Bool>>,
    mode: RaceMode,
    dims: ReferenceDimensions,
) -> Result<Tensor<4>, ReferenceInputError> {
    if !assignments.query.is_autodiff() && !assignments.key.is_autodiff() && !value.is_autodiff() {
        return Ok(native_flex::causal_readout(
            assignments,
            value,
            validity.as_ref(),
            mode,
            None,
            &dims,
        )?
        .context);
    }
    let query = autodiff_primitive(assignments.query, "query assignments")?;
    let key = autodiff_primitive(assignments.key, "key assignments")?;
    let value = autodiff_primitive(value, "value")?;
    let output = native_flex::causal_readout(
        Assignments {
            query: Tensor::from_primitive::<Flex>(query.primitive().clone()),
            key: Tensor::from_primitive::<Flex>(key.primitive().clone()),
        },
        Tensor::from_primitive::<Flex>(value.primitive().clone()),
        validity.as_ref(),
        mode,
        None,
        &dims,
    )?
    .context
    .try_into_primitive::<Flex>()
    .map_err(|_| ReferenceInputError::InvalidNativeStorage { tensor: "context" })?;
    let result = match NativeReadoutBackward
        .prepare::<NoCheckpointing>([query.node(), key.node(), value.node()])
        .compute_bound()
        .stateful()
    {
        OpsKind::Tracked(prep) => prep.finish(
            ReadoutState {
                inputs: [
                    query.into_primitive(),
                    key.into_primitive(),
                    value.into_primitive(),
                ],
                validity,
                mode,
                dims,
            },
            output,
        ),
        OpsKind::UnTracked(prep) => prep.finish(output),
    };
    Ok(Tensor::from_primitive::<NativeAutodiff>(result))
}

fn autodiff_primitive(
    tensor: Tensor<4>,
    name: &'static str,
) -> Result<NativeAutodiffTensor, ReferenceInputError> {
    tensor
        .autodiff()
        .try_into_primitive::<NativeAutodiff>()
        .map_err(|_| ReferenceInputError::InvalidNativeStorage { tensor: name })
}

#[derive(Clone, Debug)]
struct ReadoutState {
    inputs: [FlexTensor; 3],
    validity: Option<Tensor<2, Bool>>,
    mode: RaceMode,
    dims: ReferenceDimensions,
}

#[derive(Debug)]
struct NativeReadoutBackward;

impl Backward<Flex, 3> for NativeReadoutBackward {
    type State = ReadoutState;

    fn backward(self, ops: Ops<Self::State, 3>, grads: &mut Gradients, _: &mut Checkpointer) {
        let ReadoutState {
            inputs,
            validity,
            mode,
            dims,
        } = ops.state;
        let [query, key, value] = inputs.map(Tensor::<4>::from_primitive::<Flex>);
        let gradient = Tensor::from_primitive::<Flex>(grads.consume::<Flex>(&ops.node));
        let input_grads = native_flex_backward::causal_backward(
            Assignments { query, key },
            value,
            validity.as_ref(),
            mode,
            gradient,
            &dims,
        )
        .expect("native Flex RACE backward must accept the validated inputs and output gradient");
        for (parent, gradient) in ops.parents.into_iter().zip(input_grads) {
            if let Some(parent) = parent {
                grads.register::<Flex>(
                    parent.id,
                    gradient
                        .try_into_primitive::<Flex>()
                        .expect("native Flex RACE backward returned a Flex gradient"),
                );
            }
        }
    }
}
