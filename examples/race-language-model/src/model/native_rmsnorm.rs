//! Row-parallel FP32 normalization for the decoder's native Flex tensors.

#[cfg(feature = "autodiff")]
use burn::{
    backend::autodiff::{
        Autodiff,
        checkpoint::{base::Checkpointer, strategy::NoCheckpointing},
        grads::Gradients,
        ops::{Backward, Ops, OpsKind},
    },
    tensor::GradientCheckpointingStrategy,
};
use burn::{
    backend::{Flex, flex::FlexTensor},
    tensor::{DType, Device, Tensor, TensorData},
};
use rayon::prelude::*;

const ROWS_PER_BLOCK: usize = 32;

/// Try the native path, leaving the original tensors available for Burn's portable RMSNorm.
pub(super) fn try_forward(input: &Tensor<3>, gamma: &Tensor<1>, epsilon: f64) -> Option<Tensor<3>> {
    if input.rank() != 3 || gamma.rank() != 1 {
        return None;
    }
    let shape = input.dims();
    let epsilon = epsilon as f32;
    if shape.contains(&0) || gamma.dims() != [shape[2]] || !epsilon.is_finite() || epsilon <= 0.0 {
        return None;
    }
    let flex = Device::flex();
    if input.device() != flex || gamma.device() != flex {
        return None;
    }

    if input.is_autodiff() || gamma.is_autodiff() {
        #[cfg(feature = "autodiff")]
        return autodiff_forward(input, gamma, shape, epsilon);
        #[cfg(not(feature = "autodiff"))]
        return None;
    }

    let input = input.clone().try_into_primitive::<Flex>().ok()?;
    let gamma = gamma.clone().try_into_primitive::<Flex>().ok()?;
    let (output, _) = forward(&input, &gamma, shape, epsilon)?;
    Some(Tensor::from_primitive::<Flex>(output))
}

fn dense_fp32(tensor: &FlexTensor) -> Option<&[f32]> {
    let layout = tensor.layout();
    let count = layout
        .shape()
        .as_slice()
        .iter()
        .try_fold(1usize, |size, &dim| size.checked_mul(dim))?;
    let end = layout.start_offset().checked_add(count)?;
    let size = DType::F32.size();
    let bytes = tensor.bytes();
    if tensor.dtype() != DType::F32
        || layout.shape().num_dims() != layout.strides().len()
        || !bytes.len().is_multiple_of(size)
        || bytes.as_ptr().align_offset(size) != 0
        || end > bytes.len() / size
    {
        return None;
    }
    tensor.as_slice::<f32>()
}

fn forward(
    input: &FlexTensor,
    gamma: &FlexTensor,
    shape: [usize; 3],
    epsilon: f32,
) -> Option<(FlexTensor, Vec<f32>)> {
    let width = shape[2];
    let input = dense_fp32(input)?;
    let gamma = dense_fp32(gamma)?;
    let mut inverse = vec![0.0; input.len() / width];
    let mut output = vec![0.0; input.len()];
    output
        .par_chunks_mut(width)
        .zip(input.par_chunks(width))
        .zip(inverse.par_iter_mut())
        .with_min_len(ROWS_PER_BLOCK)
        .for_each(|((output, input), inverse)| {
            let mean_square = input.iter().map(|value| value * value).sum::<f32>() / width as f32;
            *inverse = (mean_square + epsilon).sqrt().recip();
            for ((out, &x), &scale) in output.iter_mut().zip(input).zip(gamma) {
                *out = (x * *inverse) * scale;
            }
        });
    // Delegate exceptional statistics to Burn before registering a different backward graph.
    if inverse
        .iter()
        .any(|&value| !value.is_finite() || value <= 0.0)
    {
        return None;
    }
    Some((
        FlexTensor::from_data(TensorData::new(output, shape)),
        inverse,
    ))
}

#[cfg(feature = "autodiff")]
type NativeAutodiff = Autodiff<Flex, NoCheckpointing>;

#[cfg(feature = "autodiff")]
fn autodiff_forward(
    input: &Tensor<3>,
    gamma: &Tensor<1>,
    shape: [usize; 3],
    epsilon: f32,
) -> Option<Tensor<3>> {
    if [input.device(), gamma.device()].iter().any(|device| {
        device.is_autodiff()
            && device.gradient_checkpointing_strategy()
                != Some(GradientCheckpointingStrategy::Disabled)
    }) {
        return None;
    }
    let input = input
        .clone()
        .autodiff()
        .try_into_primitive::<NativeAutodiff>()
        .ok()?;
    let gamma = gamma
        .clone()
        .autodiff()
        .try_into_primitive::<NativeAutodiff>()
        .ok()?;
    let (output, inverse) = forward(input.primitive(), gamma.primitive(), shape, epsilon)?;
    let result = match RmsBackward
        .prepare::<NoCheckpointing>([input.node(), gamma.node()])
        .compute_bound()
        .stateful()
    {
        OpsKind::Tracked(prep) => prep.finish(
            RmsTape {
                input: input.into_primitive(),
                gamma: gamma.into_primitive(),
                inverse,
                shape,
            },
            output,
        ),
        OpsKind::UnTracked(prep) => prep.finish(output),
    };
    Some(Tensor::from_primitive::<NativeAutodiff>(result))
}

#[cfg(feature = "autodiff")]
#[derive(Clone, Debug)]
struct RmsTape {
    input: FlexTensor,
    gamma: FlexTensor,
    inverse: Vec<f32>,
    shape: [usize; 3],
}

#[cfg(feature = "autodiff")]
#[derive(Debug)]
struct RmsBackward;

#[cfg(feature = "autodiff")]
impl Backward<Flex, 2> for RmsBackward {
    type State = RmsTape;

    fn backward(self, ops: Ops<Self::State, 2>, grads: &mut Gradients, _: &mut Checkpointer) {
        let tape = ops.state;
        let [input_node, gamma_node] = ops.parents;
        let gradient = grads.consume::<Flex>(&ops.node);
        let gradient = if gradient.is_contiguous() {
            gradient
        } else {
            gradient.to_contiguous()
        };
        let input = dense_fp32(&tape.input).expect("admitted contiguous RMSNorm input");
        let gamma = dense_fp32(&tape.gamma).expect("admitted contiguous RMSNorm scale");
        let upstream = dense_fp32(&gradient).expect("contiguous Flex RMSNorm upstream gradient");
        assert_eq!(
            upstream.len(),
            input.len(),
            "RMSNorm upstream gradient size"
        );
        let (dx, dgamma) = backward(input, gamma, upstream, &tape.inverse);
        if let Some(node) = input_node {
            grads.register::<Flex>(
                node.id,
                FlexTensor::from_data(TensorData::new(dx, tape.shape)),
            );
        }
        if let Some(node) = gamma_node {
            grads.register::<Flex>(
                node.id,
                FlexTensor::from_data(TensorData::new(dgamma, [gamma.len()])),
            );
        }
    }
}

#[cfg(feature = "autodiff")]
fn backward(
    input: &[f32],
    gamma: &[f32],
    upstream: &[f32],
    inverse: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let width = gamma.len();
    let rows = inverse.len();
    // These products are bounded by rows * width, the admitted input window length.
    let block_elements = rows.min(ROWS_PER_BLOCK) * width;
    let mut partials = vec![0.0; rows.div_ceil(ROWS_PER_BLOCK) * width];
    let mut dx = vec![0.0; input.len()];
    dx.par_chunks_mut(block_elements)
        .zip(input.par_chunks(block_elements))
        .zip(upstream.par_chunks(block_elements))
        .zip(inverse.par_chunks(ROWS_PER_BLOCK))
        .zip(partials.par_chunks_mut(width))
        .for_each(|((((dx, x), dy), inverse), partial)| {
            for (((dx, x), dy), &r) in dx
                .chunks_mut(width)
                .zip(x.chunks(width))
                .zip(dy.chunks(width))
                .zip(inverse)
            {
                // z = x*r and g = dy*gamma. The row gradient is r*(g - z*mean(g*z)).
                let correction = x
                    .iter()
                    .zip(dy)
                    .zip(gamma)
                    .map(|((&x, &dy), &scale)| (dy * scale) * (x * r))
                    .sum::<f32>()
                    / width as f32;
                for (((dx, &x), &dy), (&scale, dg)) in dx
                    .iter_mut()
                    .zip(x)
                    .zip(dy)
                    .zip(gamma.iter().zip(partial.iter_mut()))
                {
                    let z = x * r;
                    *dx = r * (dy * scale - z * correction);
                    *dg += dy * z;
                }
            }
        });
    // Keep the reduction order fixed even when the worker count changes.
    let mut dgamma = vec![0.0; width];
    for partial in partials.chunks(width) {
        for (dg, &part) in dgamma.iter_mut().zip(partial) {
            *dg += part;
        }
    }
    (dx, dgamma)
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::{module::Param, nn::RmsNorm};

    const TIME: usize = 17;
    const EPSILON: f64 = 3e-4;

    fn value(index: usize) -> f32 {
        ((index * 13 + 7) % 29) as f32 / 16.0 - 0.75
    }

    fn fixtures(width: usize, device: &Device) -> (Tensor<3>, Tensor<1>) {
        let mut input = vec![f32::NAN; TIME * width];
        input.extend((0..2 * TIME * width).map(|index| match index / width {
            0 => 0.0,
            1 => value(index) * 4096.0,
            _ => value(index) * 0.5,
        }));
        let mut gamma = vec![f32::NAN];
        gamma.extend((0..width).map(value));
        (
            Tensor::from_data(TensorData::new(input, [3, TIME, width]), device).narrow(0, 1, 2),
            Tensor::from_data(TensorData::new(gamma, [width + 1]), device).narrow(0, 1, width),
        )
    }

    fn values<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
        tensor.into_data().try_to_vec::<f32>().unwrap()
    }

    fn reference_inverse(input: &[f32], width: usize) -> Vec<f64> {
        input
            .chunks(width)
            .map(|x| {
                (x.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / width as f64 + EPSILON)
                    .sqrt()
                    .recip()
            })
            .collect()
    }

    fn assert_close(actual: &[f32], expected: impl IntoIterator<Item = f64>) {
        let expected: Vec<_> = expected.into_iter().collect();
        assert_eq!(actual.len(), expected.len());
        for (index, (&actual, expected)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (f64::from(actual) - expected).abs() <= 2e-5 * (1.0 + expected.abs()),
                "entry {index}: {actual} vs {expected}"
            );
        }
    }

    #[test]
    fn native_rmsnorm_forward_matches_burn_and_f64_on_offset_rows() {
        let device = Device::flex();
        for width in [1, 17, 64] {
            let (input, gamma) = fixtures(width, &device);
            let normalized = try_forward(&input, &gamma, EPSILON).unwrap();
            assert_eq!(normalized.dims(), [2, TIME, width]);
            assert_eq!(normalized.device(), device);
            assert_eq!(normalized.dtype(), DType::F32);
            let actual = values(normalized);
            let x = values(input.clone());
            let scale = values(gamma.clone());
            let norm = RmsNorm {
                gamma: Param::from_tensor(gamma),
                epsilon: EPSILON,
            };
            assert_close(
                &actual,
                values(norm.forward(input)).into_iter().map(f64::from),
            );
            let inverse = reference_inverse(&x, width);
            assert_close(
                &actual,
                x.iter()
                    .enumerate()
                    .map(|(i, &x)| f64::from(x) * inverse[i / width] * f64::from(scale[i % width])),
            );
            assert!(actual[..width].iter().all(|&x| x == 0.0));
        }
    }

    #[test]
    fn native_rmsnorm_declines_unsupported_inputs_for_portable_fallback() {
        let device = Device::flex();
        let (input, gamma) = fixtures(4, &device);
        let norm = RmsNorm {
            gamma: Param::from_tensor(gamma.clone()),
            epsilon: EPSILON,
        };
        let strided = input.clone().swap_dims(0, 1);
        assert!(try_forward(&strided, &gamma, EPSILON).is_none());
        assert_eq!(
            values(super::super::apply_rms_norm(&norm, strided.clone())),
            values(norm.forward(strided))
        );

        let wrong_scale = gamma.clone().narrow(0, 0, 3);
        assert!(try_forward(&input, &wrong_scale, EPSILON).is_none());
        assert!(try_forward(&Tensor::zeros([1, 0, 4], &device), &gamma, EPSILON).is_none());
        assert!(try_forward(&input.clone().cast(DType::F64), &gamma, EPSILON).is_none());
        assert!(try_forward(&input, &gamma, 0.0).is_none());
        let overflow = Tensor::full([1, 1, 4], f32::MAX, &device);
        assert!(try_forward(&overflow, &gamma, EPSILON).is_none());
        assert_eq!(
            values(super::super::apply_rms_norm(&norm, overflow.clone())),
            values(norm.forward(overflow))
        );
    }

    #[cfg(feature = "autodiff")]
    struct Observed {
        output: Vec<f32>,
        dx: Option<Vec<f32>>,
        dgamma: Option<Vec<f32>>,
    }

    #[cfg(feature = "autodiff")]
    fn observe(width: usize, track_input: bool, track_gamma: bool, use_native: bool) -> Observed {
        let device = Device::flex().autodiff();
        let (input, gamma) = fixtures(width, &device);
        let input = input.set_require_grad(track_input);
        let norm = RmsNorm {
            gamma: Param::from_tensor(gamma).set_require_grad(track_gamma),
            epsilon: EPSILON,
        };
        let gamma = norm.gamma.val();
        let output = if use_native {
            try_forward(&input, &gamma, EPSILON).unwrap()
        } else {
            norm.forward(input.clone())
        };
        let dy: Vec<_> = (0..2 * TIME * width)
            .map(|index| value(index + 4))
            .collect();
        let dy = Tensor::<3>::from_data(TensorData::new(dy, [2, TIME, width]), &device);
        // Transpose the loss's upstream to exercise backward beyond a plain flat objective.
        let gradients = (output.clone().swap_dims(0, 1) * dy.swap_dims(0, 1))
            .sum()
            .backward();
        Observed {
            output: values(output),
            dx: input.grad(&gradients).map(values),
            dgamma: gamma.grad(&gradients).map(values),
        }
    }

    #[cfg(feature = "autodiff")]
    #[test]
    fn native_rmsnorm_gradients_match_burn_and_f64_with_partial_tracking() {
        let device = Device::flex();
        let width = 17;
        let (input, gamma) = fixtures(width, &device);
        let x = values(input);
        let gamma = values(gamma);
        let inverse = reference_inverse(&x, width);
        let mut expected_dx = Vec::new();
        let mut expected_dgamma = vec![0.0; width];
        for (row, (x, &r)) in x.chunks(width).zip(&inverse).enumerate() {
            let dy = |i| f64::from(value(row * width + i + 4));
            let dot = x
                .iter()
                .zip(&gamma)
                .enumerate()
                .map(|(i, (&x, &scale))| dy(i) * f64::from(scale) * f64::from(x))
                .sum::<f64>();
            for (i, (&x, &scale)) in x.iter().zip(&gamma).enumerate() {
                expected_dx.push(
                    r * dy(i) * f64::from(scale) - f64::from(x) * r.powi(3) * dot / width as f64,
                );
                expected_dgamma[i] += dy(i) * f64::from(x) * r;
            }
        }
        for (track_input, track_gamma) in [(true, true), (true, false), (false, true)] {
            let native = observe(width, track_input, track_gamma, true);
            let reference = observe(width, track_input, track_gamma, false);
            assert_eq!(native.dx.is_some(), track_input);
            assert_eq!(native.dgamma.is_some(), track_gamma);
            assert_close(&native.output, reference.output.into_iter().map(f64::from));
            if let Some(actual) = native.dx {
                assert_close(&actual, reference.dx.unwrap().into_iter().map(f64::from));
                assert_close(&actual, expected_dx.iter().copied());
            }
            if let Some(actual) = native.dgamma {
                assert_close(
                    &actual,
                    reference.dgamma.unwrap().into_iter().map(f64::from),
                );
                assert_close(&actual, expected_dgamma.iter().copied());
            }
        }
    }

    #[cfg(feature = "autodiff")]
    #[test]
    fn native_rmsnorm_fixed_blocks_match_bits_at_one_and_three_workers() {
        let measure = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| observe(17, true, true, true))
        };
        let one = measure(1);
        let three = measure(3);
        let bits = |slice: Vec<f32>| slice.into_iter().map(f32::to_bits).collect::<Vec<_>>();
        assert_eq!(bits(one.output), bits(three.output));
        assert_eq!(bits(one.dx.unwrap()), bits(three.dx.unwrap()));
        assert_eq!(bits(one.dgamma.unwrap()), bits(three.dgamma.unwrap()));
    }

    #[cfg(feature = "autodiff")]
    #[test]
    fn native_rmsnorm_leaves_checkpointing_to_burn() {
        let device = Device::flex().autodiff().gradient_checkpointing();
        let (input, gamma) = fixtures(4, &device);
        let input = input.require_grad();
        let norm = RmsNorm {
            gamma: Param::from_tensor(gamma),
            epsilon: EPSILON,
        };
        assert!(try_forward(&input, &norm.gamma.val(), EPSILON).is_none());
        let output = super::super::apply_rms_norm(&norm, input.clone());
        assert_eq!(
            output.gradient_checkpointing_strategy(),
            Some(GradientCheckpointingStrategy::Balanced)
        );
        let gradients = output.sum().backward();
        assert!(input.grad(&gradients).is_some());
    }
}
