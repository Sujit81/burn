//! Cumulative operations along a dimension.

use alloc::vec;
use burn_backend::Element;
use burn_std::Bytes;
use bytemuck::Pod;
use num_traits::{Bounded, Num};
#[cfg(feature = "rayon")]
use rayon::prelude::*;

use crate::{FlexTensor, Layout};

/// Cumulative sum along a dimension.
///
/// For each position along `dim`, output contains the sum of all elements
/// from index 0 up to and including that position.
pub fn cumsum<E: Element + Pod + Default + Copy + Num>(
    tensor: FlexTensor,
    dim: usize,
) -> FlexTensor {
    cumulative_op(tensor, dim, E::zero(), |acc, val| acc + val)
}

/// Cumulative product along a dimension.
pub fn cumprod<E: Element + Pod + Default + Copy + Num>(
    tensor: FlexTensor,
    dim: usize,
) -> FlexTensor {
    cumulative_op(tensor, dim, E::one(), |acc, val| acc * val)
}

/// Generic cumulative operation along a dimension.
///
/// Uses blocked iteration for cache-friendly access: processes contiguous
/// inner blocks together rather than striding across memory one element at
/// a time.
fn cumulative_op<E: Element + Pod + Default + Copy, F>(
    tensor: FlexTensor,
    dim: usize,
    init: E,
    op: F,
) -> FlexTensor
where
    F: Fn(E, E) -> E,
{
    let tensor = tensor.to_contiguous();
    let shape = tensor.layout().shape().clone();
    let ndims = shape.num_dims();

    assert!(
        dim < ndims,
        "dim {} out of bounds for {} dimensions",
        dim,
        ndims
    );

    let data: &[E] = tensor.storage();
    let total_size = shape.num_elements();
    let mut result = vec![E::default(); total_size];

    let dim_size = shape[dim];
    // Contiguous block size after the cumulative dimension
    let inner_size: usize = shape[dim + 1..].iter().product();
    // Number of outer blocks (dimensions before the cumulative dimension)
    let outer_size: usize = shape[..dim].iter().product();
    let block_size = dim_size * inner_size;

    if inner_size == 1 {
        // Scalar accumulator path: accumulator stays in a register.
        for outer in 0..outer_size {
            let base = outer * dim_size;
            let mut acc = init;
            for i in 0..dim_size {
                acc = op(acc, data[base + i]);
                result[base + i] = acc;
            }
        }
    } else {
        // Blocked path: process contiguous inner blocks together for
        // cache-friendly access when the cumulative dim is not last.
        let mut acc = vec![init; inner_size];
        for outer in 0..outer_size {
            let base = outer * block_size;
            acc.fill(init);
            for i in 0..dim_size {
                let offset = base + i * inner_size;
                for j in 0..inner_size {
                    acc[j] = op(acc[j], data[offset + j]);
                    result[offset + j] = acc[j];
                }
            }
        }
    }

    let bytes = Bytes::from_elems(result);
    FlexTensor::new(bytes, Layout::contiguous(shape), E::dtype())
}

/// Cumulative operation for half-precision types, accumulating in f32.
fn cumulative_op_half<E: Element + Pod + Default + Copy, F>(
    tensor: FlexTensor,
    dim: usize,
    init: f32,
    op: F,
    to_f32: fn(E) -> f32,
    from_f32: fn(f32) -> E,
) -> FlexTensor
where
    F: Fn(f32, f32) -> f32,
{
    let tensor = tensor.to_contiguous();
    let shape = tensor.layout().shape().clone();
    let ndims = shape.num_dims();

    assert!(
        dim < ndims,
        "dim {} out of bounds for {} dimensions",
        dim,
        ndims
    );

    let data: &[E] = tensor.storage();
    let total_size = shape.num_elements();
    let mut result = vec![E::default(); total_size];

    let dim_size = shape[dim];
    let inner_size: usize = shape[dim + 1..].iter().product();
    let outer_size: usize = shape[..dim].iter().product();
    let block_size = dim_size * inner_size;

    // Accumulator buffer for f32 intermediate values
    let mut acc = vec![init; inner_size];

    for outer in 0..outer_size {
        let base = outer * block_size;

        // Reset accumulators
        acc.fill(init);

        for i in 0..dim_size {
            let offset = base + i * inner_size;
            for j in 0..inner_size {
                acc[j] = op(acc[j], to_f32(data[offset + j]));
                result[offset + j] = from_f32(acc[j]);
            }
        }
    }

    let bytes = Bytes::from_elems(result);
    FlexTensor::new(bytes, Layout::contiguous(shape), E::dtype())
}

// Type-specific wrappers

pub fn cumsum_f32(tensor: FlexTensor, dim: usize) -> FlexTensor {
    #[cfg(feature = "rayon")]
    {
        let shape = tensor.layout().shape();
        if shape.num_elements() >= super::PARALLEL_THRESHOLD
            && dim < shape.num_dims()
            && shape[dim] > 1
            && shape[..dim].iter().product::<usize>() > 1
        {
            return cumsum_f32_parallel(tensor, dim);
        }
    }
    cumsum::<f32>(tensor, dim)
}

#[cfg(feature = "rayon")]
fn cumsum_f32_parallel(tensor: FlexTensor, dim: usize) -> FlexTensor {
    let layout = tensor.layout();
    let shape = layout.shape();
    let inner_size: usize = shape[dim + 1..].iter().product();
    let block_size = shape[dim] * inner_size;
    let output_layout = Layout::contiguous(shape.clone());
    // Autodiff reverses the scan axis. For a full backing reversed on just that
    // axis, read the rows backwards instead of materializing a contiguous copy.
    let reversed = layout.start_offset() == block_size - inner_size
        && tensor.storage::<f32>().len() == shape.num_elements()
        && layout
            .strides()
            .iter()
            .zip(output_layout.strides())
            .enumerate()
            .all(|(axis, (&actual, &stride))| {
                shape[axis] == 1 || actual == if axis == dim { -stride } else { stride }
            });
    let tensor = if reversed {
        tensor
    } else {
        tensor.into_contiguous()
    };
    let input = tensor.storage::<f32>();
    let mut output = vec![0.0f32; input.len()];
    // Split only between complete scans so no task changes the addition order.
    let min_task_elements = super::PARALLEL_THRESHOLD / 4;
    let chunk_size = min_task_elements.div_ceil(block_size) * block_size;
    input
        .par_chunks(chunk_size)
        .zip(output.par_chunks_mut(chunk_size))
        .for_each(|(input, output)| {
            for (input, output) in input
                .chunks_exact(block_size)
                .zip(output.chunks_exact_mut(block_size))
            {
                let input_rows = input.chunks_exact(inner_size);
                if reversed {
                    cumsum_f32_rows(input_rows.rev(), output, inner_size);
                } else {
                    cumsum_f32_rows(input_rows, output, inner_size);
                }
            }
        });
    FlexTensor::new(Bytes::from_elems(output), output_layout, f32::dtype())
}

#[cfg(feature = "rayon")]
fn cumsum_f32_rows<'a>(
    mut input: impl Iterator<Item = &'a [f32]>,
    output: &mut [f32],
    inner_size: usize,
) {
    if inner_size == 1 {
        let mut acc = 0.0;
        for (row, out) in input.zip(output) {
            acc += row[0];
            *out = acc;
        }
        return;
    }
    let mut output = output.chunks_exact_mut(inner_size);
    let mut previous = output.next().expect("nonempty output scan block");
    let first = input.next().expect("nonempty input scan block");
    for (&value, out) in first.iter().zip(previous.iter_mut()) {
        *out = 0.0 + value;
    }
    for (input, out) in input.zip(output) {
        for ((&acc, &value), dst) in previous.iter().zip(input).zip(out.iter_mut()) {
            *dst = acc + value;
        }
        previous = out;
    }
}

pub fn cumsum_f64(tensor: FlexTensor, dim: usize) -> FlexTensor {
    cumsum::<f64>(tensor, dim)
}

pub fn cumprod_f32(tensor: FlexTensor, dim: usize) -> FlexTensor {
    cumprod::<f32>(tensor, dim)
}

pub fn cumprod_f64(tensor: FlexTensor, dim: usize) -> FlexTensor {
    cumprod::<f64>(tensor, dim)
}

/// Cumulative min along a dimension.
pub fn cummin<E: Element + Pod + Default + Copy + Ord + Bounded>(
    tensor: FlexTensor,
    dim: usize,
) -> FlexTensor {
    cumulative_op(tensor, dim, E::max_value(), Ord::min)
}

pub fn cummin_f32(tensor: FlexTensor, dim: usize) -> FlexTensor {
    cumulative_op(tensor, dim, f32::INFINITY, |acc, val| {
        if val.is_nan() || val < acc { val } else { acc }
    })
}

pub fn cummin_f64(tensor: FlexTensor, dim: usize) -> FlexTensor {
    cumulative_op(tensor, dim, f64::INFINITY, |acc, val| {
        if val.is_nan() || val < acc { val } else { acc }
    })
}

/// Cumulative max along a dimension.
pub fn cummax<E: Element + Pod + Default + Copy + Ord + Bounded>(
    tensor: FlexTensor,
    dim: usize,
) -> FlexTensor {
    cumulative_op(tensor, dim, E::min_value(), Ord::max)
}

pub fn cummax_f32(tensor: FlexTensor, dim: usize) -> FlexTensor {
    cumulative_op(tensor, dim, f32::NEG_INFINITY, |acc, val| {
        if val.is_nan() || val > acc { val } else { acc }
    })
}

pub fn cummax_f64(tensor: FlexTensor, dim: usize) -> FlexTensor {
    cumulative_op(tensor, dim, f64::NEG_INFINITY, |acc, val| {
        if val.is_nan() || val > acc { val } else { acc }
    })
}

pub fn cumsum_half<E: Element + Pod + Default + Copy>(
    tensor: FlexTensor,
    dim: usize,
    to_f32: fn(E) -> f32,
    from_f32: fn(f32) -> E,
) -> FlexTensor {
    cumulative_op_half(tensor, dim, 0.0, |acc, val| acc + val, to_f32, from_f32)
}

pub fn cumprod_half<E: Element + Pod + Default + Copy>(
    tensor: FlexTensor,
    dim: usize,
    to_f32: fn(E) -> f32,
    from_f32: fn(f32) -> E,
) -> FlexTensor {
    cumulative_op_half(tensor, dim, 1.0, |acc, val| acc * val, to_f32, from_f32)
}

pub fn cummin_half<E: Element + Pod + Default + Copy>(
    tensor: FlexTensor,
    dim: usize,
    to_f32: fn(E) -> f32,
    from_f32: fn(f32) -> E,
) -> FlexTensor {
    cumulative_op_half(
        tensor,
        dim,
        f32::INFINITY,
        |acc, val| if val.is_nan() || val < acc { val } else { acc },
        to_f32,
        from_f32,
    )
}

pub fn cummax_half<E: Element + Pod + Default + Copy>(
    tensor: FlexTensor,
    dim: usize,
    to_f32: fn(E) -> f32,
    from_f32: fn(f32) -> E,
) -> FlexTensor {
    cumulative_op_half(
        tensor,
        dim,
        f32::NEG_INFINITY,
        |acc, val| if val.is_nan() || val > acc { val } else { acc },
        to_f32,
        from_f32,
    )
}

// Cumsum / cumprod / cummin / cummax coverage (basic, stride variants,
// NaN propagation, int dtype) lives in
// crates/burn-backend-tests/tests/tensor/{float,int}/ops/cumulative.rs so
// every backend is exercised. When adding new tests, keep them here only
// if they probe flex-specific kernel internals; otherwise add them
// there.

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Flex;
    use alloc::vec::Vec;
    use burn_backend::{TensorData, ops::FloatTensorOps};

    fn fixture(shape: [usize; 3]) -> FlexTensor {
        let pattern = [16_777_216.0f32, 1.0, -16_777_216.0, -0.0, 0.25, -1.0, 3.0];
        let values: Vec<_> = pattern
            .into_iter()
            .cycle()
            .take(shape.iter().product())
            .collect();
        FlexTensor::from_data(TensorData::new(values, shape))
    }

    fn check_order(input: FlexTensor, dim: usize) {
        let contiguous = input.to_contiguous();
        let shape = contiguous.layout().shape();
        let steps = shape[dim];
        let inner: usize = shape[dim + 1..].iter().product();
        let outer: usize = shape[..dim].iter().product();
        let values = contiguous.storage::<f32>();
        let actual = cumsum_f32(input, dim);
        assert_eq!(*actual.layout(), Layout::contiguous(shape.clone()));
        let result = actual.storage::<f32>();
        assert_eq!(result.len(), values.len());
        for block in 0..outer {
            for lane in 0..inner {
                let mut expected = 0.0f32;
                for step in 0..steps {
                    let index = (block * steps + step) * inner + lane;
                    expected += values[index];
                    assert_eq!(
                        result[index].to_bits(),
                        expected.to_bits(),
                        "at index {index}"
                    );
                }
            }
        }
    }

    #[test]
    fn f32_scan_keeps_order_across_large_outer_blocks_and_views() {
        let backing = fixture([6, 16_384, 4]);
        for start in [0, 1] {
            let narrowed = backing.narrow(0, start, 4);
            check_order(narrowed.clone(), 1);
            check_order(Flex::float_flip(narrowed.permute(&[0, 2, 1]), &[2]), 2);
        }
        check_order(backing, 0);
        check_order(Flex::float_flip(fixture([4, 16_384, 4]), &[1]), 1);
        check_order(Flex::float_flip(fixture([4, 4, 16_384]), &[1, 2]), 2);
    }

    #[test]
    fn f32_scan_accepts_empty_and_width_one_axes() {
        for shape in [[0, 3, 7], [2, 0, 7], [2, 3, 0], [2, 1, 7]] {
            check_order(fixture(shape), 1);
        }
        check_order(fixture([2, 3, 0]).permute(&[2, 0, 1]), 1);
    }
}
