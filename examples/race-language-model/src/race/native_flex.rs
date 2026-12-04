//! Streaming FP32 prefix and readout for the plain Flex primitive.

use std::ops::Range;

use burn::{
    backend::{Flex, flex::FlexTensor},
    tensor::{Bool, BoolStore, DType, Tensor, TensorData},
};
use rayon::prelude::*;

use super::{
    Assignments, CausalOutput, PrefixInput, RaceMode, ReferenceDimensions, ReferenceInputError,
    checked_product, readout::REPO_BUCKET_EPSILON,
};

#[derive(Clone, Copy)]
struct SummarySlices<'a> {
    mass: &'a [f32],
    weighted: &'a [f32],
}

/// Read already-admitted FP32 assignments and values from plain Flex storage.
///
/// Independent batch/head streams are parallel. Each stream scans its time axis
/// in order, reusing its final-snapshot buffers for the local running totals.
pub(super) fn causal_readout(
    assignments: Assignments,
    value: Tensor<4>,
    validity: Option<&Tensor<2, Bool>>,
    mode: RaceMode,
    previous: Option<PrefixInput<'_>>,
    dims: &ReferenceDimensions,
) -> Result<CausalOutput, ReferenceInputError> {
    let [batch, heads, tokens, width] = dims.qkv;
    let slots = dims.slots;
    let assignment_stride = checked_product([tokens, slots])?;
    let value_stride = checked_product([tokens, width])?;
    let summary_stride = checked_product([slots, width])?;
    let streams = checked_product([batch, heads])?;
    let context_len = checked_product([streams, value_stride])?;
    let mass_len = checked_product([streams, slots])?;
    let weighted_len = checked_product([streams, summary_stride])?;

    let query = unpack_float(assignments.query, "query assignments")?;
    let key = unpack_float(assignments.key, "key assignments")?;
    let value = unpack_float(value, "value")?;
    let validity = validity.map(unpack_mask).transpose()?;
    let previous = previous
        .map(|prefix| -> Result<_, ReferenceInputError> {
            Ok((
                unpack_float(prefix.mass.clone(), "prefix mass")?,
                unpack_float(prefix.weighted_values.clone(), "prefix weighted values")?,
            ))
        })
        .transpose()?;

    let query = float_window(&query, "query assignments")?;
    let key = float_window(&key, "key assignments")?;
    let value = float_window(&value, "value")?;
    let validity = validity.as_ref().map(mask_window).transpose()?;
    let previous = previous
        .as_ref()
        .map(|(mass, weighted)| -> Result<_, ReferenceInputError> {
            Ok(SummarySlices {
                mass: float_window(mass, "prefix mass")?,
                weighted: float_window(weighted, "prefix weighted values")?,
            })
        })
        .transpose()?;

    let mut context = vec![0.0; context_len];
    let mut mass = vec![0.0; mass_len];
    let mut weighted = vec![0.0; weighted_len];
    context
        .par_chunks_exact_mut(value_stride)
        .zip(mass.par_chunks_exact_mut(slots))
        .zip(weighted.par_chunks_exact_mut(summary_stride))
        .enumerate()
        .for_each(|(stream, ((context, mass), weighted))| {
            let assignment_start = stream * assignment_stride;
            let value_start = stream * value_stride;
            let mask_start = (stream / heads) * tokens;
            let previous = previous.map(|prefix| SummarySlices {
                mass: &prefix.mass[stream * slots..(stream + 1) * slots],
                weighted: &prefix.weighted[stream * summary_stride..(stream + 1) * summary_stride],
            });
            if let (1, Some(previous)) = (tokens, previous) {
                if validity.is_some_and(|mask| mask[mask_start] == 0) {
                    mass.copy_from_slice(previous.mass);
                    weighted.copy_from_slice(previous.weighted);
                    return;
                }
                insert_one_carried(
                    mass,
                    weighted,
                    &key[assignment_start..assignment_start + slots],
                    &value[value_start..value_start + width],
                    previous,
                );
                read_row(
                    mode,
                    &query[assignment_start..assignment_start + slots],
                    context,
                    SummarySlices { mass, weighted },
                    None,
                );
                return;
            }

            let mut updated = false;
            for token in 0..tokens {
                if validity.is_some_and(|mask| mask[mask_start + token] == 0) {
                    continue;
                }
                updated = true;
                let slot_start = assignment_start + token * slots;
                let query_row = &query[slot_start..slot_start + slots];
                let key_row = &key[slot_start..slot_start + slots];
                let value_index = value_start + token * width;
                let value_row = &value[value_index..value_index + width];

                insert_token(mass, weighted, key_row, value_row);
                read_row(
                    mode,
                    query_row,
                    &mut context[token * width..(token + 1) * width],
                    SummarySlices { mass, weighted },
                    previous,
                );
            }
            if let Some(previous) = previous {
                if updated {
                    for (local, &carry) in mass.iter_mut().zip(previous.mass) {
                        *local += carry;
                    }
                    for (local, &carry) in weighted.iter_mut().zip(previous.weighted) {
                        *local += carry;
                    }
                } else {
                    mass.copy_from_slice(previous.mass);
                    weighted.copy_from_slice(previous.weighted);
                }
            }
        });

    Ok(CausalOutput {
        context: wrap_output(context, dims.qkv),
        final_mass: wrap_output(mass, [batch, heads, slots]),
        final_weighted_values: wrap_output(weighted, [batch, heads, slots, width]),
    })
}

fn insert_one_carried(
    mass: &mut [f32],
    weighted: &mut [f32],
    key: &[f32],
    value: &[f32],
    previous: SummarySlices<'_>,
) {
    let width = value.len();
    for (slot, ((mass, weighted), &key)) in mass
        .iter_mut()
        .zip(weighted.chunks_exact_mut(width))
        .zip(key)
        .enumerate()
    {
        // Keep the local scan's initial +0 addition before merging the carry.
        // In particular, inserting a negative zero must not bypass that addition.
        *mass = (0.0 + key) + previous.mass[slot];
        let carry = &previous.weighted[slot * width..(slot + 1) * width];
        for ((output, &value), &carry) in weighted.iter_mut().zip(value).zip(carry) {
            *output = (0.0 + key * value) + carry;
        }
    }
}

pub(super) fn insert_token(mass: &mut [f32], weighted: &mut [f32], key: &[f32], value: &[f32]) {
    for ((mass, weighted), &key) in mass
        .iter_mut()
        .zip(weighted.chunks_exact_mut(value.len()))
        .zip(key)
    {
        *mass += key;
        for (accumulator, &value) in weighted.iter_mut().zip(value) {
            *accumulator += key * value;
        }
    }
}

fn read_row(
    mode: RaceMode,
    query: &[f32],
    context: &mut [f32],
    local: SummarySlices<'_>,
    previous: Option<SummarySlices<'_>>,
) {
    let width = context.len();
    // Apply the carry to each local prefix, preserving the composed chunk grouping.
    let total_mass = |slot| {
        let local = local.mass[slot];
        previous.map_or(local, |state| local + state.mass[slot])
    };
    let total_value = |index| {
        let local = local.weighted[index];
        previous.map_or(local, |state| local + state.weighted[index])
    };
    match mode {
        RaceMode::PaperRatio => {
            let mut denominator = 0.0;
            for (slot, &probability) in query.iter().enumerate() {
                denominator += probability * total_mass(slot);
                for (coordinate, output) in context.iter_mut().enumerate() {
                    *output += probability * total_value(slot * width + coordinate);
                }
            }
            if denominator == 0.0 {
                context.fill(0.0);
            } else {
                for output in context {
                    *output /= denominator;
                }
            }
        }
        RaceMode::RepoBucketMean => {
            for (slot, &probability) in query.iter().enumerate() {
                let denominator = total_mass(slot) + REPO_BUCKET_EPSILON;
                for (coordinate, output) in context.iter_mut().enumerate() {
                    *output += probability * (total_value(slot * width + coordinate) / denominator);
                }
            }
        }
    }
}

/// Check primitive extents before invoking composed Flex tensor operations.
pub(super) fn check_float_storage<const D: usize>(
    tensor: &Tensor<D>,
    name: &'static str,
) -> Result<(), ReferenceInputError> {
    check_layout(&float_primitive(tensor.clone(), name)?, name)
}

pub(super) fn check_mask_storage(tensor: &Tensor<2, Bool>) -> Result<(), ReferenceInputError> {
    check_layout(&mask_primitive(tensor)?, "validity")
}

pub(super) fn unpack_float<const D: usize>(
    tensor: Tensor<D>,
    name: &'static str,
) -> Result<FlexTensor, ReferenceInputError> {
    contiguous(float_primitive(tensor, name)?, name)
}

fn float_primitive<const D: usize>(
    tensor: Tensor<D>,
    name: &'static str,
) -> Result<FlexTensor, ReferenceInputError> {
    tensor
        .try_into_primitive::<Flex>()
        .map_err(|_| ReferenceInputError::InvalidNativeStorage { tensor: name })
}

pub(super) fn unpack_mask(tensor: &Tensor<2, Bool>) -> Result<FlexTensor, ReferenceInputError> {
    contiguous(mask_primitive(tensor)?, "validity")
}

fn mask_primitive(tensor: &Tensor<2, Bool>) -> Result<FlexTensor, ReferenceInputError> {
    let actual = tensor.dtype();
    if !matches!(actual, DType::Bool(BoolStore::Native | BoolStore::U8)) {
        return Err(ReferenceInputError::DTypeMismatch {
            tensor: "validity",
            expected: "Bool(Native) or Bool(U8)",
            actual,
        });
    }
    tensor
        .clone()
        .try_into_primitive::<Flex>()
        .map_err(|_| ReferenceInputError::InvalidNativeStorage { tensor: "validity" })
}

fn contiguous(tensor: FlexTensor, name: &'static str) -> Result<FlexTensor, ReferenceInputError> {
    check_layout(&tensor, name)?;
    if tensor.layout().is_contiguous() {
        Ok(tensor)
    } else {
        Ok(tensor.to_contiguous())
    }
}

fn check_layout(tensor: &FlexTensor, name: &'static str) -> Result<(), ReferenceInputError> {
    let invalid = || ReferenceInputError::InvalidNativeStorage { tensor: name };
    let layout = tensor.layout();
    let dims = layout.shape().as_slice();
    let strides = layout.strides();
    let bytes = tensor.bytes();
    let element_size = tensor.dtype().size();
    if dims.len() != strides.len()
        || !bytes.len().is_multiple_of(element_size)
        || bytes.as_ptr().align_offset(element_size) != 0
    {
        return Err(invalid());
    }
    let start = isize::try_from(layout.start_offset()).map_err(|_| invalid())?;
    let (mut low, mut high) = (start, start);
    for (&extent, &stride) in dims.iter().zip(strides) {
        let last_index = extent
            .checked_sub(1)
            .and_then(|index| isize::try_from(index).ok())
            .ok_or_else(invalid)?;
        let displacement = last_index.checked_mul(stride).ok_or_else(invalid)?;
        low = low.checked_add(displacement.min(0)).ok_or_else(invalid)?;
        high = high.checked_add(displacement.max(0)).ok_or_else(invalid)?;
    }
    if low < 0 || high as usize >= bytes.len() / element_size {
        return Err(invalid());
    }
    Ok(())
}

fn contiguous_range(
    tensor: &FlexTensor,
    name: &'static str,
) -> Result<Range<usize>, ReferenceInputError> {
    tensor
        .layout()
        .contiguous_offsets()
        .map(|(start, end)| start..end)
        .ok_or(ReferenceInputError::InvalidNativeStorage { tensor: name })
}

pub(super) fn float_window<'a>(
    tensor: &'a FlexTensor,
    name: &'static str,
) -> Result<&'a [f32], ReferenceInputError> {
    tensor
        .storage::<f32>()
        .get(contiguous_range(tensor, name)?)
        .ok_or(ReferenceInputError::InvalidNativeStorage { tensor: name })
}

pub(super) fn mask_window(tensor: &FlexTensor) -> Result<&[u8], ReferenceInputError> {
    tensor
        .storage::<u8>()
        .get(contiguous_range(tensor, "validity")?)
        .ok_or(ReferenceInputError::InvalidNativeStorage { tensor: "validity" })
}

pub(super) fn wrap_output<const D: usize>(values: Vec<f32>, shape: [usize; D]) -> Tensor<D> {
    Tensor::from_primitive::<Flex>(FlexTensor::from_data(TensorData::new(values, shape)))
}
