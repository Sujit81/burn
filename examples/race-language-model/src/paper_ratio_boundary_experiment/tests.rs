use burn::{
    backend::{FlexDevice, ops::BoolTensorOps},
    nn::RotaryEncodingConfig,
};

use crate::race::{
    CausalOutput, PrefixInput, ReferenceReadout, causal_forward, learned_paper_ratio_forward,
};

use super::fixtures::{fixed_planes, learned_assignment, mask_for, projected_qkv, sample, values};
use super::*;

pub(super) fn close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() <= 6e-5 * (1.0 + expected.abs()),
            "entry {index}: {actual:?} versus {expected:?}"
        );
    }
}

fn input<'a>([query, key, value]: &'a [Tensor<4>; 3], mask: &'a Tensor<2, Bool>) -> Projected<'a> {
    Projected {
        query,
        key,
        value,
        validity: Some(mask),
    }
}

#[test]
fn learned_assignments_and_beta_gradients_match_provided_composed_readout_at_boundaries() {
    let device = Device::flex().autodiff();
    for time in [15, 16, 17, 31, 32, 33] {
        let dims = [2, 2, time, 4];
        let tiny = 2.0f32.powi(-80);
        let leaf = || {
            let [q, k, v] = projected_qkv(dims, &device);
            let q = q.slice_assign(
                [0..1, 0..1, 3..4, 0..4],
                Tensor::<4>::from_data([[[[tiny, -2.0 * tiny, tiny, 0.0]]]], &device),
            );
            let k = k.slice_assign(
                [0..1, 0..1, 4..5, 0..4],
                Tensor::zeros([1, 1, 1, 4], &device),
            );
            [q, k, v].map(Tensor::require_grad)
        };
        let [q, k, v] = leaf();
        let [rq, rk, rv] = leaf();
        let planes = fixed_planes(&device, 4);
        let theta = Tensor::from_data([0.73_f32], &device).require_grad();
        let reference_theta = Tensor::from_data([0.73_f32], &device).require_grad();
        let validity = mask_for(time, &device);
        let projected = [
            learned_assignment(q.clone(), &planes, &theta, &validity),
            learned_assignment(k.clone(), &planes, &theta, &validity),
            v.clone(),
        ];
        let budget = training_workspace(dims).unwrap().total_bytes;
        let actual = training_context(input(&projected, &validity), budget).unwrap();
        let expected = learned_paper_ratio_forward(
            rq.clone(),
            rk.clone(),
            rv.clone(),
            &planes,
            &reference_theta,
            Some(&validity),
            usize::MAX,
        )
        .unwrap()
        .context;
        close(&values(actual.clone()), &values(expected.clone()));
        let g = Tensor::from_data(TensorData::new(sample(16 * time, 3), dims), &device);
        let a = (actual * g.clone()).sum().backward();
        let e = (expected * g).sum().backward();
        for (index, (p, reference)) in [(q, rq), (k, rk), (v, rv)].into_iter().enumerate() {
            let actual = values(p.grad(&a).unwrap());
            let expected = values(reference.grad(&e).unwrap());
            assert!(actual.iter().any(|&x| x.abs() > 1e-6));
            assert!(actual[8 * time..].iter().all(|&x| x == 0.0));
            if index == 0 {
                // Compare the tiny raw row in its input units: multiplying by the
                // scale undoes the chain rule's inverse-scale amplification.
                assert!(actual[12..16].iter().any(|x| x.abs() > 1e15));
                for (&a, &e) in actual[12..16].iter().zip(&expected[12..16]) {
                    let (a, e) = (a * tiny, e * tiny);
                    assert!(
                        (a - e).abs() <= 2e-7 + 2e-3 * e.abs(),
                        "normalized tiny Q: {a:?} versus {e:?}"
                    );
                }
                close(&actual[..12], &expected[..12]);
                close(&actual[16..], &expected[16..]);
            } else {
                close(&actual, &expected);
            }
        }
        let actual = values(theta.grad(&a).unwrap());
        assert!(actual[0].abs() > 1e-6);
        close(&actual, &values(reference_theta.grad(&e).unwrap()));
        assert!(planes.grad(&a).is_none() && planes.grad(&e).is_none());
    }
}

fn composed_assigned([query, key, value]: &[Tensor<4>; 3], mask: &Tensor<2, Bool>) -> Tensor<4> {
    let [b, _, t, _] = value.dims();
    let blocked = mask.clone().bool_not().reshape([b, 1, t, 1]);
    let keys = key.clone().mask_fill(blocked.clone(), 0.0);
    let values = value.clone().mask_fill(blocked.clone(), 0.0);
    let mass = keys.clone().cumsum(2);
    let weighted = (keys.unsqueeze_dim::<5>(4) * values.unsqueeze_dim::<5>(3)).cumsum(2);
    let denominator = (query.clone() * mass).sum_dim(3);
    let off = denominator.clone().equal_elem(0.0).bool_or(blocked);
    let numerator = (query.clone().unsqueeze_dim::<5>(4) * weighted)
        .sum_dim(3)
        .squeeze_dim::<4>(3);
    (numerator / denominator.mask_fill(off.clone(), 1.0)).mask_fill(off, 0.0)
}

fn assert_strided_adjoint(context: Tensor<4>) -> Tensor<4> {
    #[derive(Debug)]
    struct AssertStrided;

    impl Backward<Flex, 1> for AssertStrided {
        type State = ();

        fn backward(self, ops: Ops<(), 1>, gradients: &mut Gradients, _: &mut Checkpointer) {
            let adjoint = gradients.consume::<Flex>(&ops.node);
            assert!(!adjoint.is_contiguous());
            gradients.register::<Flex>(ops.parents[0].as_ref().unwrap().id, adjoint);
        }
    }

    let context = context.try_into_primitive::<NativeAd>().unwrap();
    let output = AssertStrided
        .prepare::<NoCheckpointing>([context.node()])
        .compute_bound()
        .stateless(context.into_primitive());
    Tensor::from_primitive::<NativeAd>(output)
}

#[test]
fn assigned_qkv_outputs_and_gradients_match_the_differentiable_oracle_and_worker_pools() {
    let run = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                assert_eq!(rayon::current_num_threads(), threads);
                let (b, h, t, d) = (2, 2, 33, 4);
                let device = Device::flex().autodiff();
                let leaf = || {
                    [2, 7, 3].map(|seed| {
                        let width = if seed == 3 { d } else { SLOTS };
                        let mut data = sample(b * h * t * width, seed);
                        if width == SLOTS {
                            data.iter_mut().for_each(|x| *x = (2.0 + *x) / 16.0);
                        }
                        Tensor::<4>::from_data(TensorData::new(data, [b, h, t, width]), &device)
                            .require_grad()
                    })
                };
                let qkv = leaf();
                let reference = leaf();
                let mask = mask_for(t, &device);
                let g = Tensor::from_data(
                    TensorData::new(sample(b * h * t * d, 11), [b, h, d, t]),
                    &device,
                );
                let actual = training_context(input(&qkv, &mask), usize::MAX).unwrap();
                let expected = composed_assigned(&reference, &mask);
                let result = values(actual.clone());
                close(&result, &values(expected.clone()));
                let a = (assert_strided_adjoint(actual).swap_dims(2, 3) * g.clone())
                    .sum()
                    .backward();
                let e = (expected.swap_dims(2, 3) * g).sum().backward();
                let grads = qkv.into_iter().zip(reference).map(|(actual, expected)| {
                    let actual = values(actual.grad(&a).unwrap());
                    close(&actual, &values(expected.grad(&e).unwrap()));
                    actual
                });
                std::iter::once(result)
                    .chain(grads)
                    .flatten()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>()
            })
    };
    assert_eq!(run(1), run(3));
}

#[test]
fn masked_nan_rows_do_not_interrupt_future_suffix_and_tiny_mass_is_not_clamped() {
    let device = Device::flex().autodiff();
    const T: usize = BLOCK + 1;
    let row = |slot| std::array::from_fn(|i| if i == slot { 1.0f32 } else { 0.0 });
    let mut q = [[f32::NAN; SLOTS]; T];
    let mut k = q;
    let mut v = [[f32::NAN; 1]; T];
    let mut valid = [false; T];
    (q[0], q[BLOCK]) = (row(1), row(0));
    (k[0], k[BLOCK]) = (row(0), row(0));
    (v[0], v[BLOCK]) = ([2.0], [6.0]);
    (valid[0], valid[BLOCK]) = (true, true);
    let [q, k, v] = [
        Tensor::<4>::from_data([[q]], &device),
        Tensor::from_data([[k]], &device),
        Tensor::from_data([[v]], &device),
    ]
    .map(Tensor::require_grad);
    let dtype = DType::Bool(BoolStore::U8);
    let raw_mask = Flex::bool_from_data(
        TensorData::from([[false; T], valid]).convert_dtype(dtype),
        &FlexDevice,
    );
    let mask = Tensor::<2, Bool>::from_primitive::<Flex>(raw_mask).narrow(0, 1, 1);
    assert_eq!(mask.dtype(), dtype);
    let mut g = [[f32::NAN; 1]; T];
    (g[0], g[BLOCK]) = ([17.0], [1.0]);
    let g = Tensor::from_data([[g]], &device);
    let qkv = [q, k, v];
    let raw = qkv.each_ref().map(|x| {
        x.clone()
            .without_autodiff()
            .try_into_primitive::<Flex>()
            .unwrap()
    });
    let raw_mask = mask
        .clone()
        .without_autodiff()
        .try_into_primitive::<Flex>()
        .unwrap();
    let geometry = Geometry::checked([1, 1, T, 1]).unwrap();
    let prototype = kernel::forward(geometry, views(raw.each_ref(), Some(&raw_mask)), None, true);
    let boundaries = prototype.boundaries.unwrap();
    assert_eq!(boundaries.len(), 2 * geometry.summary);
    assert!(
        boundaries[..geometry.summary]
            .iter()
            .all(|&x| x.to_bits() == 0)
    );
    assert_eq!(
        &boundaries[geometry.summary..geometry.summary + 2],
        &[1.0, 2.0]
    );
    let inference = kernel::forward(
        geometry,
        views(raw.each_ref(), Some(&raw_mask)),
        None,
        false,
    );
    assert!(inference.boundaries.is_none());
    let actual = training_context(input(&qkv, &mask), usize::MAX).unwrap();
    let forward = values(actual.clone());
    assert!(forward[..BLOCK].iter().all(|&x| x.to_bits() == 0));
    assert_eq!(forward[BLOCK], 4.0);
    let backward = (actual * g).sum().backward();
    let [dq, dk, dv] = qkv.map(|input| values(input.grad(&backward).unwrap()));
    assert!(dq.iter().all(|&x| x == 0.0));
    assert_eq!((dk[0], dk[BLOCK * SLOTS]), (-1.0, 1.0));
    assert!(dk[1..BLOCK * SLOTS].iter().all(|&x| x == 0.0));
    assert_eq!((dv[0], dv[BLOCK]), (0.5, 0.5));
    assert!(dv[1..BLOCK].iter().all(|&x| x == 0.0));

    let mut tiny = [0.0; SLOTS];
    tiny[0] = 2.0f32.powi(-40);
    let qkv = [
        Tensor::<4>::from_data([[[tiny]]], &device),
        Tensor::from_data([[[tiny]]], &device),
        Tensor::from_data([[[[2.0f32]]]], &device),
    ]
    .map(Tensor::require_grad);
    let mask = Tensor::from_data([[true]], &device);
    let actual = training_context(input(&qkv, &mask), usize::MAX).unwrap();
    assert_eq!(values(actual.clone()), [2.0]);
    let grad = actual.sum().backward();
    assert_eq!(values(qkv[0].grad(&grad).unwrap()), [0.0; SLOTS]);
    assert_eq!(values(qkv[1].grad(&grad).unwrap()), [0.0; SLOTS]);
    assert_eq!(values(qkv[2].grad(&grad).unwrap()), [1.0]);
}

#[test]
fn workspace_and_backend_admission_precede_training_allocations() {
    let workspace = training_workspace([8, 4, 4096, 16]).unwrap();
    assert_eq!(workspace.boundary_bytes, 12 * 1024 * 1024 + 768 * 1024);
    assert_eq!(workspace.replay_bytes_per_stream, 25 * 1024 + 512);
    assert!(matches!(
        training_workspace([usize::MAX, 4, 4096, 16]),
        Err(ExperimentError::SizeOverflow)
    ));
    let device = Device::flex().autodiff();
    let mk = |device: &Device| {
        [SLOTS, SLOTS, 2].map(|width| Tensor::<4>::ones([1, 2, 3, width], device).require_grad())
    };
    let qkv = mk(&device);
    let mask = Tensor::from_data([[true; 3]], &device);
    let required = training_workspace([1, 2, 3, 2]).unwrap().total_bytes;
    assert!(
        matches!(training_context(input(&qkv, &mask), required - 1), Err(ExperimentError::Budget { required: n, .. }) if n == required)
    );
    assert!(training_context(input(&qkv, &mask), required).is_ok());
    let mut strided = mk(&device);
    let raw = FlexTensor::from_data(TensorData::new(vec![1.0_f32; 6 * SLOTS], [1, 2, SLOTS, 3]));
    strided[0] = Tensor::from_primitive::<Flex>(raw.transpose(2, 3))
        .autodiff()
        .require_grad();
    assert!(matches!(
        training_context(input(&strided, &mask), required),
        Err(ExperimentError::Storage("query assignments"))
    ));
    let balanced = device.gradient_checkpointing();
    assert!(matches!(
        training_context(input(&mk(&balanced), &mask), required),
        Err(ExperimentError::Device("query assignments"))
    ));
}

fn cache_inputs(starts: [usize; 3], tokens: usize, device: &Device) -> [Tensor<4>; 3] {
    let rope = RotaryEncodingConfig::new(48, 4).init(device);
    [2, 5, 7].map(|seed| {
        let lanes = starts
            .into_iter()
            .enumerate()
            .map(|(lane, start)| {
                let x = Tensor::<4>::from_data(
                    TensorData::new(
                        sample(2 * tokens * 4, seed + lane + start),
                        [1, 2, tokens, 4],
                    ),
                    device,
                );
                if seed == 7 { x } else { rope.apply(x, start) }
            })
            .collect();
        Tensor::cat(lanes, 0)
    })
}

fn expected_summaries(output: &CausalOutput) -> Vec<f32> {
    let mass = values(output.final_mass.clone());
    let weighted = values(output.final_weighted_values.clone());
    let (rows, rest) = weighted.as_chunks::<4>();
    assert!(rest.is_empty());
    mass.into_iter()
        .zip(rows)
        .flat_map(|(mass, u)| [mass, u[0], u[1], u[2], u[3]])
        .collect()
}

#[test]
fn carried_readout_mixed_absolute_offsets_and_masked_rollback() {
    let run = |workers| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| {
                assert_eq!(rayon::current_num_threads(), workers);
                cache_fixture()
            })
    };
    assert_eq!(run(1), run(3));
}

fn cache_fixture() -> Vec<u32> {
    let device = Device::flex();
    let mut cache = ProjectedCache::new([3, 2, 4], 48, usize::MAX).unwrap();
    let parked = cache.carry.len() - 2 * SLOTS * 5;
    cache.carry[parked] = -0.0;
    cache.carry[parked + 1] = -0.0;
    let theta = Tensor::from_data([0.73_f32], &device);
    let planes = fixed_planes(&device, 4);
    let run = |starts, lengths: [usize; 3], time, poison, previous| {
        let [q, k, mut v] = cache_inputs(starts, time, &device);
        let mask = (0..3 * time)
            .map(|i| i % time < lengths[i / time] && i % time != 2)
            .collect::<Vec<_>>();
        let mask = Tensor::from_data(TensorData::new(mask, [3, time]), &device);
        if poison {
            v = v.slice_assign(
                [0..1, 0..1, 0..1, 0..4],
                Tensor::<4>::full([1, 1, 1, 4], f32::NAN, &device),
            );
        }
        let assigned = [
            learned_assignment(q.clone(), &planes, &theta, &mask),
            learned_assignment(k.clone(), &planes, &theta, &mask),
            v.clone(),
        ];
        let expected = (!poison).then(|| {
            causal_forward(
                [q, k, v],
                &planes,
                Some(&mask),
                ReferenceReadout::LearnedPaperRatio(&theta),
                usize::MAX,
                previous,
            )
            .unwrap()
        });
        (assigned, mask, expected)
    };
    let (first, mask, expected) = run([0, 0, 0], [17, 5, 0], 18, false, None);
    let expected = expected.unwrap();
    close(
        &values(
            cache
                .append(input(&first, &mask), &[0, 0, 0], usize::MAX)
                .unwrap(),
        ),
        &values(expected.context.clone()),
    );
    close(cache.summaries(), &expected_summaries(&expected));
    assert_eq!(cache.positions(), [17, 5, 0]);
    let state_before: Vec<_> = cache
        .summaries()
        .iter()
        .copied()
        .map(f32::to_bits)
        .collect();
    assert_eq!(&state_before[parked..parked + 2], &[(-0.0f32).to_bits(); 2]);
    let previous = Some(PrefixInput {
        mass: &expected.final_mass,
        weighted_values: &expected.final_weighted_values,
    });
    let (poisoned, mask, _) = run([17, 5, 0], [4, 7, 0], 7, true, previous);
    assert!(matches!(
        cache.append(input(&poisoned, &mask), &[17, 5, 0], usize::MAX),
        Err(ExperimentError::NonFinite)
    ));
    assert_eq!(cache.positions(), [17, 5, 0]);
    assert!(
        cache
            .summaries()
            .iter()
            .zip(&state_before)
            .all(|(value, &bits)| value.to_bits() == bits)
    );

    let (next, mask, expected) = run([17, 5, 0], [4, 7, 0], 7, false, previous);
    let expected = expected.unwrap();
    let budget = Geometry::checked([3, 2, 7, 4])
        .unwrap()
        .inference()
        .unwrap();
    assert!(matches!(
        cache.append(input(&next, &mask), &[16, 5, 0], budget),
        Err(ExperimentError::Position { lane: 0, .. })
    ));
    assert!(matches!(
        cache.append(input(&next, &mask), &[17, 5, 0], budget - 1),
        Err(ExperimentError::Budget { .. })
    ));
    let context = values(
        cache
            .append(input(&next, &mask), &[17, 5, 0], budget)
            .unwrap(),
    );
    close(&context, &values(expected.context.clone()));
    close(cache.summaries(), &expected_summaries(&expected));
    assert_eq!(cache.positions(), [21, 12, 0]);
    assert!(
        cache.summaries()[parked..]
            .iter()
            .zip(&state_before[parked..])
            .all(|(value, &bits)| value.to_bits() == bits)
    );
    context
        .iter()
        .chain(cache.summaries())
        .map(|&x| x.to_bits())
        .collect()
}
