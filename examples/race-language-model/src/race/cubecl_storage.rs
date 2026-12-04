//! Common storage checks for the direct CubeCL RACE routes.

use std::any::Any;

use burn::tensor::{DType, Shape};
use burn_cubecl::{ops::numeric::empty_device_contiguous_dtype, tensor::CubeTensor};

pub(super) fn within_backing_storage(tensor: &CubeTensor) -> bool {
    if tensor.meta.shape().rank() != tensor.meta.strides().rank() {
        return false;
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
    tensor.qparams.is_none()
        && start.is_multiple_of(tensor.dtype.size() as u64)
        && matches!((length, available), (Some(needed), Some(available)) if needed <= available)
}

// Dispatch uses Cube even when the fusion feature changes its concrete type.
// Direct kernel callers check that feature before requesting the raw primitive.
pub(super) fn cast_primitive<Source: Any, Target: Any>(value: Source) -> Option<Target> {
    (&mut Some(value) as &mut dyn Any)
        .downcast_mut::<Option<Target>>()
        .and_then(Option::take)
}

pub(super) fn empty_f32(like: &CubeTensor, shape: impl Into<Shape>) -> CubeTensor {
    empty_device_contiguous_dtype(
        like.client.clone(),
        like.device.clone(),
        shape.into(),
        DType::F32,
    )
}
