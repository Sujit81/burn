use super::readout::tests::{KEY, PLANES, QUERY, VALUE, assert_pinned_oracle};
use super::*;
use burn::{
    backend::{
        Flex, FlexDevice,
        flex::{FlexTensor, Layout},
        ops::BoolTensorOps,
    },
    tensor::{BoolStore, Bytes, FloatDType, TensorData},
};

const BATCH: usize = 3;
const HEADS: usize = 2;
const TOKENS: usize = 9;
const WIDTH: usize = 3;
const BUCKETS: usize = 4;
const SLOTS: usize = 8;
const VALID: [usize; BATCH] = [TOKENS, 5, 0];
const BUDGET: usize = 1 << 20;
const CONTEXT_ATOL: f32 = 3.0e-6;
const STATE_ATOL: f32 = 2.0e-6;

fn profiles(theta: &Tensor<1>) -> [(&str, ReferenceReadout<'_>); 3] {
    [
        ("fixed paper", ReferenceReadout::Fixed(RaceMode::PaperRatio)),
        ("learned paper", ReferenceReadout::LearnedPaperRatio(theta)),
        ("repo", ReferenceReadout::Fixed(RaceMode::RepoBucketMean)),
    ]
}

fn projected_views(device: &Device) -> [Tensor<4>; 3] {
    const STORAGE_TOKENS: usize = TOKENS + 2;
    let shape = [BATCH, HEADS, WIDTH, STORAGE_TOKENS];
    [0, 1, 2].map(|kind| {
        let mut values = Vec::new();
        for (batch, valid) in VALID.into_iter().enumerate() {
            for head in 0..HEADS {
                for channel in 0..WIDTH {
                    for offset in 0..STORAGE_TOKENS {
                        let value = if (1..=valid).contains(&offset) {
                            let code =
                                (kind * 23 + batch * 17 + head * 13 + offset * 7 + channel * 3)
                                    % 31;
                            (code as f32 - 15.0) / 7.0
                        } else {
                            f32::NAN
                        };
                        values.push(value);
                    }
                }
            }
        }
        let tensor = Tensor::<4>::from_data(TensorData::new(values, shape), (device, DType::F32));
        let view = tensor
            .slice([0..BATCH, 0..HEADS, 0..WIDTH, 1..TOKENS + 1])
            .swap_dims(2, 3);
        let primitive = view.clone().try_into_primitive::<Flex>().unwrap();
        assert!(primitive.layout().start_offset() > 0);
        assert!(!primitive.is_contiguous());
        view
    })
}

fn validity_view(store: BoolStore) -> Tensor<2, Bool> {
    let data = std::array::from_fn::<_, { TOKENS + 2 }, _>(|offset| {
        VALID.map(|valid| (1..=valid).contains(&offset))
    });
    let data = TensorData::from(data).convert_dtype(DType::Bool(store));
    let tensor = Tensor::<2, Bool>::from_primitive::<Flex>(Flex::bool_from_data(data, &FlexDevice));
    let view = tensor.slice([1..TOKENS + 1, 0..BATCH]).transpose();
    let primitive = view.clone().try_into_primitive::<Flex>().unwrap();
    assert_eq!(view.dtype(), DType::Bool(store));
    assert!(primitive.layout().start_offset() > 0);
    assert!(!primitive.is_contiguous());
    view
}

fn qkv_slice(qkv: &[Tensor<4>; 3], start: usize, end: usize) -> [Tensor<4>; 3] {
    qkv.clone()
        .map(|tensor| tensor.slice([0..BATCH, 0..HEADS, start..end, 0..WIDTH]))
}

fn strided_prefix(state: &CausalOutput, device: &Device) -> (Tensor<3>, Tensor<4>) {
    let mass_pad = Tensor::zeros([BATCH, HEADS, SLOTS], (device, DType::F32));
    let value_pad = Tensor::zeros([BATCH, HEADS, SLOTS, WIDTH], (device, DType::F32));
    let mass = Tensor::cat(vec![mass_pad, state.final_mass.clone()], 2).slice([
        0..BATCH,
        0..HEADS,
        SLOTS..2 * SLOTS,
    ]);
    let weighted_values = Tensor::cat(vec![value_pad, state.final_weighted_values.clone()], 3)
        .slice([0..BATCH, 0..HEADS, 0..SLOTS, WIDTH..2 * WIDTH]);
    let mass_primitive = mass.clone().try_into_primitive::<Flex>().unwrap();
    let weighted_primitive = weighted_values
        .clone()
        .try_into_primitive::<Flex>()
        .unwrap();
    assert!(mass_primitive.layout().start_offset() > 0 && !mass_primitive.is_contiguous());
    assert!(weighted_primitive.layout().start_offset() > 0 && !weighted_primitive.is_contiguous());
    (mass, weighted_values)
}

fn prefix(state: &CausalOutput) -> PrefixInput<'_> {
    PrefixInput {
        mass: &state.final_mass,
        weighted_values: &state.final_weighted_values,
    }
}

fn f32_bits(data: TensorData) -> Vec<u32> {
    data.as_slice::<f32>()
        .unwrap()
        .iter()
        .map(|value| value.to_bits())
        .collect()
}

fn assert_last_channel_bits(values: &[u32], expected: u32) {
    let (rows, remainder) = values.as_chunks::<WIDTH>();
    assert!(remainder.is_empty());
    for row in rows {
        assert_eq!(row[WIDTH - 1], expected);
    }
}

fn max_error<const D: usize>(actual: &Tensor<D>, expected: &Tensor<D>) -> f32 {
    assert_eq!(actual.dims(), expected.dims());
    assert_eq!(actual.dtype(), DType::F32);
    let actual = actual.to_data();
    let expected = expected.to_data();
    let actual = actual.as_slice::<f32>().unwrap();
    let expected = expected.as_slice::<f32>().unwrap();
    actual.iter().zip(expected).fold(0.0f32, |max, (a, b)| {
        assert!(a.is_finite() && b.is_finite());
        max.max((a - b).abs())
    })
}

#[derive(Debug, Default)]
struct Errors {
    context: f32,
    mass: f32,
    weighted_values: f32,
}

impl Errors {
    fn compare(&mut self, actual: &CausalOutput, expected: &CausalOutput) {
        self.context = self
            .context
            .max(max_error(&actual.context, &expected.context));
        self.mass = self
            .mass
            .max(max_error(&actual.final_mass, &expected.final_mass));
        self.weighted_values = self.weighted_values.max(max_error(
            &actual.final_weighted_values,
            &expected.final_weighted_values,
        ));
        assert!(self.context <= CONTEXT_ATOL, "{self:?}");
        assert!(self.mass <= STATE_ATOL, "{self:?}");
        assert!(self.weighted_values <= STATE_ATOL, "{self:?}");
    }
}

#[test]
fn native_matches_the_independent_v1_oracles() {
    let device = Device::flex();
    let planes = Tensor::from_data(PLANES, (&device, DType::F32));
    let qkv = [QUERY, KEY, VALUE].map(|rows| Tensor::from_data([[rows]], (&device, DType::F32)));
    for mode in [RaceMode::PaperRatio, RaceMode::RepoBucketMean] {
        let output = native_flex_forward(
            qkv.clone(),
            &planes,
            None,
            ReferenceReadout::Fixed(mode),
            BUDGET,
        )
        .unwrap();
        assert_pinned_oracle(output, mode);
    }
}

#[test]
fn native_reads_contiguous_offset_windows_and_keeps_zero_overlap_context_zero() {
    let device = Device::flex();
    let qkv = [1.0f32, -1.0, 7.0].map(|value| {
        let storage = Tensor::<4>::from_data([[[[91.0], [value], [-37.0]]]], (&device, DType::F32));
        let view = storage.slice([0..1, 0..1, 1..2, 0..1]);
        let primitive = view.clone().try_into_primitive::<Flex>().unwrap();
        assert!(primitive.is_contiguous());
        assert_eq!(primitive.layout().start_offset(), 1);
        assert_eq!(primitive.storage::<f32>().len(), 3);
        view
    });
    let validity =
        Tensor::<2, Bool>::from_data([[false, true, false]], &device).slice([0..1, 1..2]);
    let mask_primitive = validity.clone().try_into_primitive::<Flex>().unwrap();
    assert!(mask_primitive.is_contiguous());
    assert_eq!(mask_primitive.layout().start_offset(), 1);
    let planes = Tensor::from_data([[[1.0f32]]], (&device, DType::F32));
    let theta = Tensor::from_data([1_000.0f32], (&device, DType::F32));
    let readout = ReferenceReadout::LearnedPaperRatio(&theta);

    // At this scale the opposite projections put their entire mass in disjoint buckets.
    let expected =
        causal_forward(qkv.clone(), &planes, Some(&validity), readout, BUDGET, None).unwrap();
    let actual = native_flex_forward(qkv, &planes, Some(&validity), readout, BUDGET).unwrap();
    Errors::default().compare(&actual, &expected);
    assert_eq!(actual.context.to_data().as_slice::<f32>().unwrap(), &[0.0]);
    assert_eq!(
        actual.final_mass.to_data().as_slice::<f32>().unwrap(),
        &[1.0, 0.0]
    );
    assert_eq!(
        actual
            .final_weighted_values
            .to_data()
            .as_slice::<f32>()
            .unwrap(),
        &[7.0, 0.0]
    );
}

#[test]
fn native_all_invalid_chunk_preserves_signed_zero_carry_bits() {
    let device = Device::flex();
    let nan = Tensor::from_data([[[[f32::NAN], [f32::NAN]]]], (&device, DType::F32));
    let qkv = [nan.clone(), nan.clone(), nan];
    let validity = Tensor::from_data([[false, false]], &device);
    let planes = Tensor::from_data([[[1.0f32]]], (&device, DType::F32));
    let mass = Tensor::from_data([[[-0.0f32, 2.0]]], (&device, DType::F32));
    let weighted_values = Tensor::from_data([[[[-0.0f32], [-5.5]]]], (&device, DType::F32));
    let previous = Some(PrefixInput {
        mass: &mass,
        weighted_values: &weighted_values,
    });
    for mode in [RaceMode::PaperRatio, RaceMode::RepoBucketMean] {
        let readout = ReferenceReadout::Fixed(mode);
        let output = native_flex_forward_with_prefix(
            qkv.clone(),
            &planes,
            Some(&validity),
            readout,
            BUDGET,
            previous,
        )
        .unwrap();
        let expected = causal_forward(
            qkv.clone(),
            &planes,
            Some(&validity),
            readout,
            BUDGET,
            previous,
        )
        .unwrap();
        Errors::default().compare(&output, &expected);
        assert_eq!(
            output.context.to_data().as_slice::<f32>().unwrap(),
            &[0.0; 2]
        );
        assert_eq!(
            f32_bits(output.final_mass.to_data()),
            f32_bits(mass.to_data())
        );
        assert_eq!(
            f32_bits(output.final_weighted_values.to_data()),
            f32_bits(weighted_values.to_data())
        );
    }
}

#[test]
fn native_one_token_carry_preserves_ordered_updates_and_masked_bits() {
    let device = Device::flex();
    let planes = Tensor::from_data(PLANES, (&device, DType::F32));
    let theta = Tensor::from_data([1.75f32], (&device, DType::F32));
    let qkv = projected_views(&device);
    let validity = validity_view(BoolStore::U8);
    let position = VALID[1];
    let prompt_mask = validity.clone().slice([0..BATCH, 0..position]);
    let token_mask = validity.slice([0..BATCH, position..position + 1]);
    let [query, key, value] = qkv_slice(&qkv, position, position + 1);
    let signed_zero = -0.0f32;
    let token = [
        query,
        key,
        value.slice_assign(
            [0..1, 0..HEADS, 0..1, WIDTH - 1..WIDTH],
            Tensor::from_data([[[[signed_zero]]; HEADS]], (&device, DType::F32)),
        ),
    ];
    assert_last_channel_bits(
        &f32_bits(token[2].to_data())[..HEADS * WIDTH],
        signed_zero.to_bits(),
    );
    let mass_stride = HEADS * SLOTS;
    let weighted_stride = mass_stride * WIDTH;

    for (profile, readout) in profiles(&theta) {
        let mut prompt = causal_forward(
            qkv_slice(&qkv, 0, position),
            &planes,
            Some(&prompt_mask),
            readout,
            BUDGET,
            None,
        )
        .unwrap();
        // Only the first batch row appends. The second has a nonempty carry, and the third is empty.
        prompt.final_mass = prompt.final_mass.slice_assign(
            [BATCH - 1..BATCH, 0..HEADS, 0..SLOTS],
            Tensor::from_data([[[signed_zero; SLOTS]; HEADS]], (&device, DType::F32)),
        );
        prompt.final_weighted_values = prompt.final_weighted_values.slice_assign(
            [0..BATCH, 0..HEADS, 0..SLOTS, WIDTH - 1..WIDTH],
            Tensor::from_data(
                [[[[signed_zero]; SLOTS]; HEADS]; BATCH],
                (&device, DType::F32),
            ),
        );
        let (mass, weighted_values) = strided_prefix(&prompt, &device);
        let old_mass = f32_bits(mass.to_data());
        let old_weighted = f32_bits(weighted_values.to_data());
        assert!(
            old_mass[(BATCH - 1) * mass_stride..]
                .iter()
                .all(|value| *value == signed_zero.to_bits())
        );
        assert_last_channel_bits(&old_weighted, signed_zero.to_bits());

        let expected = causal_forward(
            token.clone(),
            &planes,
            Some(&token_mask),
            readout,
            BUDGET,
            Some(prefix(&prompt)),
        )
        .unwrap();
        let actual = native_flex_forward_with_prefix(
            token.clone(),
            &planes,
            Some(&token_mask),
            readout,
            BUDGET,
            Some(PrefixInput {
                mass: &mass,
                weighted_values: &weighted_values,
            }),
        )
        .unwrap();
        let mut errors = Errors::default();
        errors.compare(&actual, &expected);

        let context = f32_bits(actual.context.to_data());
        assert!(context[HEADS * WIDTH..].iter().all(|value| *value == 0));
        let final_mass = f32_bits(actual.final_mass.to_data());
        let final_weighted = f32_bits(actual.final_weighted_values.to_data());
        assert_eq!(f32_bits(mass.to_data()), old_mass);
        assert_eq!(f32_bits(weighted_values.to_data()), old_weighted);
        assert_eq!(final_mass[mass_stride..], old_mass[mass_stride..]);
        assert_eq!(
            final_weighted[weighted_stride..],
            old_weighted[weighted_stride..]
        );
        // A valid (-0 * K) adds to local +0 before merging the carried -0.
        assert_last_channel_bits(&final_weighted[..weighted_stride], 0.0f32.to_bits());
        assert_ne!(final_mass[..mass_stride], old_mass[..mass_stride]);

        let compact_mass = actual.final_mass.try_into_primitive::<Flex>().unwrap();
        let compact_weighted = actual
            .final_weighted_values
            .try_into_primitive::<Flex>()
            .unwrap();
        assert_eq!(compact_mass.storage::<f32>().len(), BATCH * mass_stride);
        assert_eq!(
            compact_weighted.storage::<f32>().len(),
            BATCH * weighted_stride
        );
        eprintln!("{profile} one-token carry maximum absolute errors: {errors:?}");
    }
}

#[test]
fn native_matches_composed_and_isolated_streams_on_offset_padded_views() {
    let device = Device::flex();
    let planes = Tensor::from_data(PLANES, (&device, DType::F32));
    let theta = Tensor::from_data([1.75f32], (&device, DType::F32));
    let qkv = projected_views(&device);
    let validity = validity_view(BoolStore::U8);
    for (profile, readout) in profiles(&theta) {
        let mut errors = Errors::default();
        let packed =
            native_flex_forward(qkv.clone(), &planes, Some(&validity), readout, BUDGET).unwrap();
        let composed =
            causal_forward(qkv.clone(), &planes, Some(&validity), readout, BUDGET, None).unwrap();
        errors.compare(&packed, &composed);
        for (batch, valid) in VALID.into_iter().enumerate() {
            for head in 0..HEADS {
                let b = batch..batch + 1;
                let h = head..head + 1;
                let context =
                    packed
                        .context
                        .clone()
                        .slice([b.clone(), h.clone(), 0..TOKENS, 0..WIDTH]);
                let mass = packed
                    .final_mass
                    .clone()
                    .slice([b.clone(), h.clone(), 0..SLOTS]);
                let weighted_values = packed.final_weighted_values.clone().slice([
                    b.clone(),
                    h.clone(),
                    0..SLOTS,
                    0..WIDTH,
                ]);
                let context_data = context.to_data();
                let context_data = context_data.as_slice::<f32>().unwrap();
                assert!(
                    context_data[valid * WIDTH..]
                        .iter()
                        .all(|&value| value == 0.0)
                );
                let mass_data = mass.to_data();
                let (tables, remainder) =
                    mass_data.as_slice::<f32>().unwrap().as_chunks::<BUCKETS>();
                assert!(remainder.is_empty());
                for table in tables {
                    assert!((table.iter().sum::<f32>() - valid as f32).abs() <= 3.0e-6);
                }
                if valid == 0 {
                    assert!(
                        weighted_values
                            .to_data()
                            .as_slice::<f32>()
                            .unwrap()
                            .iter()
                            .all(|&value| value == 0.0)
                    );
                    continue;
                }
                let single = qkv
                    .clone()
                    .map(|tensor| tensor.slice([b.clone(), h.clone(), 0..valid, 0..WIDTH]));
                let isolated = native_flex_forward(single, &planes, None, readout, BUDGET).unwrap();
                errors.compare(
                    &CausalOutput {
                        context: context.slice([0..1, 0..1, 0..valid, 0..WIDTH]),
                        final_mass: mass,
                        final_weighted_values: weighted_values,
                    },
                    &isolated,
                );
            }
        }
        eprintln!("{profile} packed/isolated maximum absolute errors: {errors:?}");
    }
}

#[test]
fn native_uneven_chunks_carry_compact_state_and_match_one_shot() {
    let device = Device::flex();
    let planes = Tensor::from_data(PLANES, (&device, DType::F32));
    let theta = Tensor::from_data([1.75f32], (&device, DType::F32));
    let qkv = projected_views(&device);
    let validity = validity_view(BoolStore::Native);
    for (profile, readout) in profiles(&theta) {
        let mut errors = Errors::default();
        let one_shot =
            causal_forward(qkv.clone(), &planes, Some(&validity), readout, BUDGET, None).unwrap();
        let mut native_state = None;
        let mut composed_state = None;
        let boundaries = [0, 1, 4, 6, TOKENS];
        for pair in boundaries.windows(2) {
            let [start, end] = [pair[0], pair[1]];
            let inputs = qkv_slice(&qkv, start, end);
            let mask = validity.clone().slice([0..BATCH, start..end]);
            let previous = native_state
                .as_ref()
                .map(|state| strided_prefix(state, &device));
            let actual = native_flex_forward_with_prefix(
                inputs.clone(),
                &planes,
                Some(&mask),
                readout,
                BUDGET,
                previous
                    .as_ref()
                    .map(|(mass, weighted_values)| PrefixInput {
                        mass,
                        weighted_values,
                    }),
            )
            .unwrap();
            let composed = causal_forward(
                inputs,
                &planes,
                Some(&mask),
                readout,
                BUDGET,
                composed_state.as_ref().map(prefix),
            )
            .unwrap();
            errors.compare(&actual, &composed);
            let expected_context =
                one_shot
                    .context
                    .clone()
                    .slice([0..BATCH, 0..HEADS, start..end, 0..WIDTH]);
            let error = max_error(&actual.context, &expected_context);
            errors.context = errors.context.max(error);
            assert!(
                error <= CONTEXT_ATOL,
                "{profile} chunk {start}..{end}: {error}"
            );
            native_state = Some(actual);
            composed_state = Some(composed);
        }
        let final_state = native_state.unwrap();
        errors.mass = errors
            .mass
            .max(max_error(&final_state.final_mass, &one_shot.final_mass));
        errors.weighted_values = errors.weighted_values.max(max_error(
            &final_state.final_weighted_values,
            &one_shot.final_weighted_values,
        ));
        assert!(
            errors.mass <= STATE_ATOL && errors.weighted_values <= STATE_ATOL,
            "{errors:?}"
        );
        eprintln!("{profile} carried/one-shot maximum absolute errors: {errors:?}");
    }
}

#[test]
fn native_checks_mask_carry_and_learned_workspace_at_the_budget_boundary() {
    let device = Device::flex();
    let qkv = [QUERY, KEY, VALUE].map(|rows| Tensor::from_data([[rows]], (&device, DType::F32)));
    let planes = Tensor::from_data(PLANES, (&device, DType::F32));
    let theta = Tensor::from_data([1.75f32], (&device, DType::F32));
    let mask = Tensor::from_data([[true, true, false]], &device);
    let mass = Tensor::zeros([1, 1, 8], &device);
    let weighted_values = Tensor::zeros([1, 1, 8, 3], &device);
    let previous = Some(PrefixInput {
        mass: &mass,
        weighted_values: &weighted_values,
    });
    let readout = ReferenceReadout::LearnedPaperRatio(&theta);
    // 1,376 bytes of assignments + 24 beta + 392 readout + 128 carry copies + 3 mask.
    let admitted = 1_923;
    let run = |budget| {
        native_flex_forward_with_prefix(
            qkv.clone(),
            &planes,
            Some(&mask),
            readout,
            budget,
            previous,
        )
    };
    assert!(run(admitted).is_ok());
    assert_eq!(
        run(admitted - 1).unwrap_err(),
        ReferenceInputError::BudgetExceeded {
            estimated_bytes: admitted,
            budget_bytes: admitted - 1,
        }
    );
    assert!(matches!(
        causal_forward(qkv, &planes, Some(&mask), readout, admitted, previous,),
        Err(ReferenceInputError::BudgetExceeded { .. })
    ));
}

#[test]
fn native_rejects_malformed_shapes_dtypes_and_u32_validity() {
    let device = Device::flex();
    let q = Tensor::<4>::zeros([1, 1, 2, 3], &device);
    let planes = Tensor::from_data(PLANES, (&device, DType::F32));
    let mode = ReferenceReadout::Fixed(RaceMode::PaperRatio);
    let empty = Tensor::<4>::empty([1, 1, 0, 3], &device);
    assert_eq!(
        native_flex_forward(
            [empty.clone(), empty.clone(), empty],
            &planes,
            None,
            mode,
            BUDGET
        )
        .unwrap_err(),
        ReferenceInputError::EmptySequence,
    );
    let run = |value, mask, previous| {
        native_flex_forward_with_prefix(
            [q.clone(), q.clone(), value],
            &planes,
            mask,
            mode,
            BUDGET,
            previous,
        )
    };
    let mask = TensorData::from([[true, false]]).convert_dtype(DType::Bool(BoolStore::U32));
    let mask = Tensor::<2, Bool>::from_primitive::<Flex>(Flex::bool_from_data(mask, &FlexDevice));
    assert!(matches!(
        run(q.clone(), Some(&mask), None),
        Err(ReferenceInputError::DTypeMismatch {
            tensor: "validity",
            actual: DType::Bool(BoolStore::U32),
            ..
        })
    ));
    assert!(matches!(
        run(q.clone().cast(FloatDType::F64), None, None),
        Err(ReferenceInputError::DTypeMismatch {
            tensor: "value",
            ..
        })
    ));
    let wrong_rank = Tensor::<4>::from_bridge(Tensor::<3>::zeros([1, 2, 3], &device).into_bridge());
    assert!(matches!(
        run(wrong_rank, None, None),
        Err(ReferenceInputError::RankMismatch {
            tensor: "value",
            ..
        })
    ));
    let mass = Tensor::zeros([1, 1, 9], &device);
    let weighted_values = Tensor::zeros([1, 1, 8, 3], &device);
    assert!(matches!(
        run(
            q.clone(),
            None,
            Some(PrefixInput {
                mass: &mass,
                weighted_values: &weighted_values
            })
        ),
        Err(ReferenceInputError::ShapeMismatch {
            tensor: "prefix mass",
            ..
        })
    ));
}

#[test]
fn native_rejects_short_extension_storage_before_assigning() {
    let device = Device::flex();
    let q = Tensor::<4>::zeros([1, 1, 2, 3], &device);
    let planes = Tensor::from_data(PLANES, (&device, DType::F32));
    let mode = ReferenceReadout::Fixed(RaceMode::PaperRatio);
    let bad_query = Tensor::<4>::from_primitive::<Flex>(FlexTensor::new(
        Bytes::from_elems(vec![0.0f32]),
        Layout::contiguous(Shape::new(q.dims())),
        DType::F32,
    ));
    let bad_mask = Tensor::<2, Bool>::from_primitive::<Flex>(FlexTensor::new(
        Bytes::from_elems(vec![1u8]),
        Layout::contiguous(Shape::new([1, 2])),
        DType::Bool(BoolStore::U8),
    ));
    for (name, result) in [
        (
            "query",
            native_flex_forward(
                [bad_query, q.clone(), q.clone()],
                &planes,
                None,
                mode,
                BUDGET,
            ),
        ),
        (
            "validity",
            native_flex_forward(
                [q.clone(), q.clone(), q],
                &planes,
                Some(&bad_mask),
                mode,
                BUDGET,
            ),
        ),
    ] {
        assert_eq!(
            result.unwrap_err(),
            ReferenceInputError::InvalidNativeStorage { tensor: name }
        );
    }
}

#[cfg(feature = "autodiff")]
#[test]
fn native_rejects_autodiff_on_the_query_and_mixed_inputs() {
    let device = Device::flex();
    let autodiff = device.clone().autodiff();
    let q = Tensor::<4>::zeros([1, 1, 2, 3], &device);
    let planes = Tensor::from_data(PLANES, (&device, DType::F32));
    let ad_query = Tensor::<4>::zeros(q.dims(), &autodiff).require_grad();
    let ad_theta = Tensor::from_data([1.0f32], (&autodiff, DType::F32)).require_grad();
    let ad_mass = Tensor::zeros([1, 1, 8], &autodiff);
    let weighted_values = Tensor::zeros([1, 1, 8, 3], &device);
    let fixed = ReferenceReadout::Fixed(RaceMode::PaperRatio);
    let error = native_flex_forward(
        [ad_query, q.clone(), q.clone()],
        &planes,
        None,
        fixed,
        BUDGET,
    )
    .unwrap_err();
    assert!(matches!(
        error,
        ReferenceInputError::UnsupportedNativeDevice {
            tensor: "query",
            ..
        }
    ));
    let error = native_flex_forward(
        [q.clone(), q.clone(), q.clone()],
        &planes,
        None,
        ReferenceReadout::LearnedPaperRatio(&ad_theta),
        BUDGET,
    )
    .unwrap_err();
    assert!(matches!(
        error,
        ReferenceInputError::UnsupportedNativeDevice {
            tensor: "theta",
            ..
        }
    ));
    let error = native_flex_forward_with_prefix(
        [q.clone(), q.clone(), q],
        &planes,
        None,
        fixed,
        BUDGET,
        Some(PrefixInput {
            mass: &ad_mass,
            weighted_values: &weighted_values,
        }),
    )
    .unwrap_err();
    assert!(matches!(
        error,
        ReferenceInputError::UnsupportedNativeDevice {
            tensor: "prefix mass",
            ..
        }
    ));
}
