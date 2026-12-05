//! An optional SwiGLU activation for already-projected tensors.

use burn::tensor::{Tensor, activation::silu};

/// Applies `silu(gate) * up` with Burn's normal tensor broadcasting semantics.
///
/// With `native-swiglu`, matching nonempty contiguous Flex FP32 inputs use a fused
/// elementwise kernel. Strided inputs, broadcasting and unsupported autodiff modes
/// use Burn's composition. The caller supplies both projections.
pub fn projected_swiglu<const D: usize>(gate: Tensor<D>, up: Tensor<D>) -> Tensor<D> {
    #[cfg(feature = "native-swiglu")]
    if let Some(output) = native::try_forward(&gate, &up) {
        return output;
    }
    silu(gate) * up
}

#[cfg(feature = "native-swiglu")]
mod native {
    use burn::{
        backend::{
            Flex,
            autodiff::{
                Autodiff,
                checkpoint::{base::Checkpointer, strategy::NoCheckpointing},
                grads::Gradients,
                ops::{Backward, Ops, OpsKind},
            },
            flex::FlexTensor,
        },
        tensor::{DType, Device, GradientCheckpointingStrategy, Tensor, TensorData},
    };
    use rayon::prelude::*;

    type NativeAutodiff = Autodiff<Flex, NoCheckpointing>;
    const MIN_CHUNK: usize = 4_096;

    pub(super) fn try_forward<const D: usize>(
        gate: &Tensor<D>,
        up: &Tensor<D>,
    ) -> Option<Tensor<D>> {
        if gate.rank() != D
            || up.rank() != D
            || gate.dims() != up.dims()
            || gate.dims().contains(&0)
            || gate.dtype() != DType::F32
            || up.dtype() != DType::F32
            || [gate, up]
                .iter()
                .any(|tensor| tensor.device() != Device::flex())
        {
            return None;
        }
        if gate.is_autodiff() || up.is_autodiff() {
            return autodiff_forward(gate, up);
        }

        let gate = gate.clone().try_into_primitive::<Flex>().ok()?;
        let up = up.clone().try_into_primitive::<Flex>().ok()?;
        Some(Tensor::from_primitive::<Flex>(forward(&gate, &up)?))
    }

    fn dense_fp32(tensor: &FlexTensor) -> Option<&[f32]> {
        let layout = tensor.layout();
        if tensor.dtype() != DType::F32 || layout.shape().num_dims() != layout.strides().len() {
            return None;
        }
        let count = layout
            .shape()
            .as_slice()
            .iter()
            .try_fold(1usize, |n, &dim| n.checked_mul(dim))?;
        let bytes = tensor.bytes();
        let size = size_of::<f32>();
        if !bytes.len().is_multiple_of(size)
            || bytes.as_ptr().align_offset(size) != 0
            || layout.start_offset().checked_add(count)? > bytes.len() / size
        {
            return None;
        }
        tensor.as_slice::<f32>()
    }

    fn sigmoid(value: f32) -> f32 {
        let exp = (-value.abs()).exp();
        if value >= 0.0 {
            1.0 / (1.0 + exp)
        } else {
            exp / (1.0 + exp)
        }
    }

    fn forward(gate: &FlexTensor, up: &FlexTensor) -> Option<FlexTensor> {
        let shape = gate.layout().shape().clone();
        let gate = dense_fp32(gate)?;
        let up = dense_fp32(up)?;
        let mut output = vec![0.0; gate.len()];
        output
            .par_iter_mut()
            .zip(gate)
            .zip(up)
            .with_min_len(MIN_CHUNK)
            .for_each(|((out, &gate), &up)| *out = (gate * sigmoid(gate)) * up);
        Some(FlexTensor::from_data(TensorData::new(output, shape)))
    }

    fn autodiff_forward<const D: usize>(gate: &Tensor<D>, up: &Tensor<D>) -> Option<Tensor<D>> {
        if [gate.device(), up.device()].iter().any(|device| {
            device.is_autodiff()
                && device.gradient_checkpointing_strategy()
                    != Some(GradientCheckpointingStrategy::Disabled)
        }) {
            return None;
        }
        let gate = gate
            .clone()
            .autodiff()
            .try_into_primitive::<NativeAutodiff>()
            .ok()?;
        let up = up
            .clone()
            .autodiff()
            .try_into_primitive::<NativeAutodiff>()
            .ok()?;
        let output = forward(gate.primitive(), up.primitive())?;
        let output = match SwiGluBackward
            .prepare::<NoCheckpointing>([gate.node(), up.node()])
            .compute_bound()
            .stateful()
        {
            OpsKind::Tracked(prep) => {
                prep.finish([gate.into_primitive(), up.into_primitive()], output)
            }
            OpsKind::UnTracked(prep) => prep.finish(output),
        };
        Some(Tensor::from_primitive::<NativeAutodiff>(output))
    }

    #[derive(Debug)]
    struct SwiGluBackward;

    impl Backward<Flex, 2> for SwiGluBackward {
        type State = [FlexTensor; 2];

        fn backward(
            self,
            ops: Ops<Self::State, 2>,
            gradients: &mut Gradients,
            _: &mut Checkpointer,
        ) {
            let tracked = ops.parents.each_ref().map(Option::is_some);
            let upstream = gradients.consume::<Flex>(&ops.node);
            for (parent, gradient) in ops
                .parents
                .into_iter()
                .zip(backward(&ops.state, upstream, tracked))
            {
                if let (Some(parent), Some(gradient)) = (parent, gradient) {
                    gradients.register::<Flex>(parent.id, gradient);
                }
            }
        }
    }

    fn gate_gradient(gate: f32, up: f32, upstream: f32, s: f32) -> f32 {
        let d = upstream * up;
        // Same ordered products as Mul, SiLU, and the Flex sigmoid backward.
        d * s + ((d * gate) * s) * (1.0 - s)
    }

    fn backward(
        [gate, up]: &[FlexTensor; 2],
        upstream: FlexTensor,
        tracked: [bool; 2],
    ) -> [Option<FlexTensor>; 2] {
        let shape = gate.layout().shape().clone();
        let upstream = if upstream.is_contiguous() {
            upstream
        } else {
            upstream.to_contiguous()
        };
        let g = dense_fp32(&upstream).expect("Flex FP32 SwiGLU upstream");
        let gate = dense_fp32(gate).expect("admitted SwiGLU gate");
        let up = dense_fp32(up).expect("admitted SwiGLU up projection");
        let mut output = tracked.map(|tracked| tracked.then(|| vec![0.0; gate.len()]));
        match &mut output {
            [Some(dgate), Some(dup)] => {
                dgate
                    .par_iter_mut()
                    .zip(dup)
                    .with_min_len(MIN_CHUNK)
                    .enumerate()
                    .for_each(|(i, (dgate, dup))| {
                        let s = sigmoid(gate[i]);
                        *dgate = gate_gradient(gate[i], up[i], g[i], s);
                        *dup = g[i] * (gate[i] * s);
                    });
            }
            [Some(dgate), None] => {
                dgate
                    .par_iter_mut()
                    .with_min_len(MIN_CHUNK)
                    .enumerate()
                    .for_each(|(i, dgate)| {
                        *dgate = gate_gradient(gate[i], up[i], g[i], sigmoid(gate[i]));
                    });
            }
            [None, Some(dup)] => {
                dup.par_iter_mut()
                    .with_min_len(MIN_CHUNK)
                    .enumerate()
                    .for_each(|(i, dup)| {
                        *dup = g[i] * (gate[i] * sigmoid(gate[i]));
                    });
            }
            [None, None] => {}
        }
        output.map(|gradient| {
            gradient.map(|gradient| FlexTensor::from_data(TensorData::new(gradient, shape.clone())))
        })
    }

    #[cfg(test)]
    mod tests {
        use burn::{
            module::Param,
            nn::{Linear, SwiGlu},
            tensor::activation::silu,
        };

        use super::*;
        use crate::{
            config::{AttentionConfig, PaperBeta, RunConfig},
            model::Decoder,
            swiglu::projected_swiglu,
        };

        fn values<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
            tensor.into_data().try_to_vec::<f32>().unwrap()
        }

        fn compare(actual: &[f32], expected: &[f32]) {
            assert_eq!(actual.len(), expected.len());
            for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
                let same = if expected.is_nan() {
                    actual.is_nan()
                } else if !expected.is_finite() || expected == 0.0 {
                    actual.to_bits() == expected.to_bits()
                } else {
                    (actual - expected).abs() <= 2e-6 * (1.0 + expected.abs())
                };
                assert!(same, "entry {index}: {actual:?} vs {expected:?}");
            }
        }

        fn sample(len: usize, seed: usize) -> Vec<f32> {
            (0..len)
                .map(|i| ((i * (seed + 5) + seed * 3) % 31) as f32 / 8.0 - 1.875)
                .collect()
        }

        #[test]
        fn matches_composition_and_independent_parents_with_offset_tails() {
            let plain = Device::flex();
            let device = plain.clone().autodiff();
            for width in [1, 17, 129] {
                let pair = |device: &Device, track: [bool; 2]| {
                    [2, 4].map(|seed| {
                        let tensor = Tensor::<3>::from_data(
                            TensorData::new(sample(3 * 4 * width, seed), [3, 4, width]),
                            device,
                        )
                        .narrow(0, 1, 2);
                        if device.is_autodiff() {
                            tensor.set_require_grad(track[seed / 2 - 1])
                        } else {
                            tensor
                        }
                    })
                };
                let [gate, up] = pair(&plain, [false; 2]);
                let raw = gate.clone().try_into_primitive::<Flex>().unwrap();
                assert!(raw.is_contiguous() && raw.layout().start_offset() == 4 * width);
                let actual = try_forward(&gate, &up).unwrap();
                assert_eq!(actual.dims(), [2, 4, width]);
                assert_eq!(actual.dtype(), DType::F32);
                assert_eq!(actual.device(), plain);
                compare(&values(actual), &values(silu(gate) * up));

                let upstream = Tensor::from_data(
                    TensorData::new(sample(2 * 4 * width, 7), [2, 4, width]),
                    &device,
                );
                for track in [[true, true], [true, false], [false, true]] {
                    let [gate, up] = pair(&device, track);
                    let [reference_gate, reference_up] = pair(&device, track);
                    let native = try_forward(&gate, &up).unwrap();
                    let reference = silu(reference_gate.clone()) * reference_up.clone();
                    compare(&values(native.clone()), &values(reference.clone()));
                    let native = (native * upstream.clone()).sum().backward();
                    let reference = (reference * upstream.clone()).sum().backward();
                    for ((native_parent, expected_parent), track) in
                        [(gate, reference_gate), (up, reference_up)]
                            .into_iter()
                            .zip(track)
                    {
                        let actual = native_parent.grad(&native);
                        let expected = expected_parent.grad(&reference);
                        assert_eq!(actual.is_some(), track);
                        assert_eq!(expected.is_some(), track);
                        if let (Some(actual), Some(expected)) = (actual, expected) {
                            let actual = values(actual);
                            assert!(actual.iter().any(|&value| value != 0.0));
                            compare(&actual, &values(expected));
                        }
                    }
                }
            }
        }

        #[test]
        fn preserves_saturation_signed_zeros_and_nonfinite_classification() {
            let device = Device::flex().autodiff();
            let make = || {
                [
                    [
                        -0.0,
                        0.0,
                        -0.0,
                        0.0,
                        18.0,
                        -18.0,
                        90.0,
                        -90.0,
                        -104.0,
                        f32::NEG_INFINITY,
                        f32::INFINITY,
                        f32::NAN,
                        2.0,
                        -3.0,
                        f32::MAX,
                        0.0,
                        -1.0,
                    ],
                    [
                        2.0,
                        -2.0,
                        -2.0,
                        0.0,
                        2.0,
                        1.0,
                        -1.0,
                        -2.0,
                        1.0,
                        1.0,
                        -1.0,
                        1.0,
                        f32::INFINITY,
                        f32::NAN,
                        2.0,
                        f32::NEG_INFINITY,
                        4.0,
                    ],
                ]
                .map(|row| Tensor::<1>::from_data(row, &device).require_grad())
            };
            let upstream = Tensor::from_data(
                [
                    1.0,
                    -1.0,
                    -0.0,
                    0.0,
                    1.0,
                    1.0,
                    -1.0,
                    2.0,
                    1.0,
                    1.0,
                    1.0,
                    1.0,
                    0.0,
                    -1.0,
                    2.0,
                    1.0,
                    f32::NAN,
                ],
                &device,
            );
            let [gate, up] = make();
            let [reference_gate, reference_up] = make();
            let actual = try_forward(&gate, &up).unwrap();
            let reference = silu(reference_gate.clone()) * reference_up.clone();
            let actual_values = values(actual.clone());
            compare(&actual_values, &values(reference.clone()));
            assert_eq!(
                actual_values[..4]
                    .iter()
                    .copied()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>(),
                [(-0.0_f32).to_bits(), (-0.0_f32).to_bits(), 0, 0]
            );
            let actual = (actual * upstream.clone()).sum().backward();
            let reference = (reference * upstream).sum().backward();
            compare(
                &values(gate.grad(&actual).unwrap()),
                &values(reference_gate.grad(&reference).unwrap()),
            );
            compare(
                &values(up.grad(&actual).unwrap()),
                &values(reference_up.grad(&reference).unwrap()),
            );
        }

        #[test]
        fn accumulates_alias_gradients_and_uses_strided_upstream() {
            let plain = Device::flex();
            let device = plain.clone().autodiff();
            let make = || {
                Tensor::<3>::from_data(TensorData::new(sample(42, 2), [2, 3, 7]), &device)
                    .require_grad()
            };
            let input = make();
            let reference = make();
            let upstream =
                FlexTensor::from_data(TensorData::new(sample(42, 3), [2, 7, 3])).transpose(1, 2);
            assert!(!upstream.is_contiguous());
            let upstream_tensor = Tensor::from_primitive::<Flex>(upstream.clone()).autodiff();
            let output = try_forward(&input, &input).unwrap();
            let reference_output = silu(reference.clone()) * reference.clone();
            let native = (output * upstream_tensor.clone()).sum().backward();
            let expected = (reference_output * upstream_tensor).sum().backward();
            compare(
                &values(input.grad(&native).unwrap()),
                &values(reference.grad(&expected).unwrap()),
            );

            let raw = make()
                .without_autodiff()
                .try_into_primitive::<Flex>()
                .unwrap();
            let [Some(gate), Some(up)] = backward(&[raw.clone(), raw], upstream, [true; 2]) else {
                panic!("expected both projected gradients")
            };
            let combined: Vec<_> = dense_fp32(&gate)
                .unwrap()
                .iter()
                .zip(dense_fp32(&up).unwrap())
                .map(|(gate, up)| gate + up)
                .collect();
            compare(&combined, &values(reference.grad(&expected).unwrap()));
        }

        #[test]
        fn rejects_unsupported_layout_dtype_and_checkpointing_for_composition() {
            let plain = Device::flex();
            let gate = Tensor::<2>::from_data([[1.0f32, -2.0], [3.0, -4.0]], &plain);
            let up = Tensor::from_data([[2.0f32, 4.0], [1.0, 3.0]], &plain);
            let strided = gate.clone().transpose();
            for (gate, up) in [
                (strided, up.clone()),
                (gate.clone(), up.clone().narrow(0, 0, 1)),
                (gate.clone(), up.clone().narrow(0, 0, 1).expand([2, 2])),
            ] {
                assert!(try_forward(&gate, &up).is_none());
                compare(
                    &values(projected_swiglu(gate.clone(), up.clone())),
                    &values(silu(gate) * up),
                );
            }
            assert!(
                try_forward(&gate.clone().cast(DType::F64), &up.clone().cast(DType::F64)).is_none()
            );
            let checkpointed = plain.autodiff().gradient_checkpointing();
            let gate =
                Tensor::<2>::from_data([[1.0f32, -2.0], [3.0, -4.0]], &checkpointed).require_grad();
            let up = Tensor::from_data([[2.0f32, 4.0], [1.0, 3.0]], &checkpointed).require_grad();
            assert!(try_forward(&gate, &up).is_none());
            let expected = silu(gate.clone()) * up.clone();
            let actual = projected_swiglu(gate, up);
            assert!(actual.is_tracked());
            compare(&values(actual), &values(expected));
        }

        #[test]
        fn matches_on_one_and_three_rayon_workers_for_multiple_blocks_and_tail() {
            const ELEMENTS: usize = 8 * MIN_CHUNK + 17;
            let run = |threads| {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                pool.install(|| {
                    assert_eq!(rayon::current_num_threads(), threads);
                    let device = Device::flex().autodiff();
                    let [gate, up, g] = [2, 3, 7].map(|seed| {
                        Tensor::<1>::from_data(
                            TensorData::new(sample(ELEMENTS, seed), [ELEMENTS]),
                            &device,
                        )
                    });
                    let gate = gate.require_grad();
                    let up = up.require_grad();
                    let output = try_forward(&gate, &up).unwrap();
                    let gradients = (output.clone() * g).sum().backward();
                    [
                        output,
                        gate.grad(&gradients).unwrap(),
                        up.grad(&gradients).unwrap(),
                    ]
                    .map(|tensor| {
                        values(tensor)
                            .into_iter()
                            .map(f32::to_bits)
                            .collect::<Vec<_>>()
                    })
                })
            };
            assert_eq!(run(1), run(3));
        }

        #[test]
        fn matches_burn_swiglu_with_test_projections_on_exact_and_learned_paper_outputs() {
            let device = Device::flex().autodiff();
            let make_swiglu = || {
                let linear = |seed| Linear {
                    weight: Param::from_tensor(Tensor::from_data(
                        TensorData::new(sample(64 * 7, seed), [64, 7]),
                        &device,
                    )),
                    bias: None,
                };
                SwiGlu {
                    linear_inner: linear(2),
                    linear_outer: linear(4),
                }
            };
            for attention in [
                AttentionConfig::Exact {},
                AttentionConfig::RacePaperRatio {
                    semantics_version: 1,
                    tables: 2,
                    planes_per_table: 2,
                    beta: PaperBeta::Learned {},
                },
            ] {
                let mut config = RunConfig {
                    attention,
                    ..RunConfig::default()
                };
                config.model.width = 8;
                config.model.heads = 2;
                config.model.kv_heads = 2;
                config.model.head_dim = 4;
                config.model.rotary_dim = 4;
                config.model.ffn_width = 13;
                config.model.max_positions = 16;
                if matches!(attention, AttentionConfig::Exact {}) {
                    config.execution.reference_budget_bytes = None;
                }
                let model = Decoder::init(&config, &device, 123, 456).unwrap();
                let inputs = || {
                    let ids = Tensor::from_data([[1i32, 3, 4, 5, 6], [1, 2, 3, 4, 5]], &device);
                    let mask =
                        Tensor::from_data([[false, true, false, true, true], [false; 5]], &device);
                    model.forward(ids, Some(&mask), 7).unwrap()
                };
                let native = make_swiglu();
                let reference = make_swiglu();
                let input = inputs();
                let gate = native.linear_inner.forward(input.clone());
                let up = native.linear_outer.forward(input);
                let actual = try_forward(&gate, &up).unwrap();
                let expected = reference.forward(inputs());
                assert_eq!(actual.dims(), [2, 5, 7]);
                compare(&values(actual.clone()), &values(expected.clone()));
                let grad = Tensor::from_data(TensorData::new(sample(70, 7), [2, 5, 7]), &device);
                let actual = (actual * grad.clone()).sum().backward();
                let expected = (expected * grad).sum().backward();
                for (native, reference) in [
                    (native.linear_inner, reference.linear_inner),
                    (native.linear_outer, reference.linear_outer),
                ] {
                    let native = values(native.weight.val().grad(&actual).unwrap());
                    let reference = values(reference.weight.val().grad(&expected).unwrap());
                    assert!(native.iter().any(|&value| value != 0.0));
                    compare(&native, &reference);
                }
            }
        }
    }
}
