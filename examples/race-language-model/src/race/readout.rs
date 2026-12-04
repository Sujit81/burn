#[cfg(feature = "native-flex")]
use burn::tensor::Device;
use burn::tensor::{Bool, DType, Int, Tensor, activation::softplus};

use super::assignment::projected_assignments_checked;
#[cfg(feature = "native-flex")]
use super::native_flex;
use super::{
    Assignments, PrefixInput, RaceMode, ReadoutInput, ReadoutWorkspace, ReferenceDimensions,
    ReferenceInputError, ReferenceReadout, validate_inputs,
};

pub(super) const REPO_BUCKET_EPSILON: f32 = 1.0e-6;

/// Context and final inclusive prefix summaries of a causal reference call.
#[derive(Debug)]
pub struct CausalOutput {
    /// Context `[B,H,T,D]` before the model output projection.
    pub context: Tensor<4>,
    /// Final mass `[B,H,L*R]` in table-major order.
    pub final_mass: Tensor<3>,
    /// Final weighted values `[B,H,L*R,D]` in table-major order.
    pub final_weighted_values: Tensor<4>,
}

/// Run the full causal PaperRatio reference with fixed beta of one.
///
/// Inputs follow [`validate_reference_inputs`](super::validate_reference_inputs). A valid query sees its own
/// key/value update and all earlier valid updates. Padding does not enter the
/// summaries. Invalid and zero-overlap queries have zero context.
pub fn paper_ratio_forward(
    query: Tensor<4>,
    key: Tensor<4>,
    value: Tensor<4>,
    planes: &Tensor<3>,
    validity: Option<&Tensor<2, Bool>>,
    budget_bytes: usize,
) -> Result<CausalOutput, ReferenceInputError> {
    causal_forward(
        [query, key, value],
        planes,
        validity,
        ReferenceReadout::Fixed(RaceMode::PaperRatio),
        budget_bytes,
        None,
    )
}

/// Run causal PaperRatio with the layer's FP32 `[1]` parameter `theta`.
///
/// The assignment scale is `softplus(theta)` and stays on the tensor graph.
/// Callers can train `theta` on an autodiff device or reuse it for inference.
/// The budget includes the scalar forward buffers needed to compute the scale.
pub fn learned_paper_ratio_forward(
    query: Tensor<4>,
    key: Tensor<4>,
    value: Tensor<4>,
    planes: &Tensor<3>,
    theta: &Tensor<1>,
    validity: Option<&Tensor<2, Bool>>,
    budget_bytes: usize,
) -> Result<CausalOutput, ReferenceInputError> {
    causal_forward(
        [query, key, value],
        planes,
        validity,
        ReferenceReadout::LearnedPaperRatio(theta),
        budget_bytes,
        None,
    )
}

/// Run the causal RepoBucketMean reference with fixed post-tanh scale `1 / sqrt(D)`.
///
/// Tensor inputs follow [`validate_reference_inputs`](super::validate_reference_inputs). The budget accounts for
/// this mode's logical forward buffers, including per-bucket means. For each
/// slot, the readout divides the weighted prefix values by mass plus `1e-6`,
/// then sums the query-weighted means across all slots. Invalid queries have zero context.
pub fn repo_bucket_mean_forward(
    query: Tensor<4>,
    key: Tensor<4>,
    value: Tensor<4>,
    planes: &Tensor<3>,
    validity: Option<&Tensor<2, Bool>>,
    budget_bytes: usize,
) -> Result<CausalOutput, ReferenceInputError> {
    causal_forward(
        [query, key, value],
        planes,
        validity,
        ReferenceReadout::Fixed(RaceMode::RepoBucketMean),
        budget_bytes,
        None,
    )
}

pub(crate) fn causal_forward(
    [query, key, value]: [Tensor<4>; 3],
    planes: &Tensor<3>,
    validity: Option<&Tensor<2, Bool>>,
    readout: ReferenceReadout<'_>,
    budget_bytes: usize,
    previous: Option<PrefixInput<'_>>,
) -> Result<CausalOutput, ReferenceInputError> {
    let dims = validate_inputs(
        &query,
        &key,
        Some(ReadoutInput {
            value: &value,
            readout,
            previous,
            workspace: ReadoutWorkspace::Composed,
        }),
        planes,
        validity,
        budget_bytes,
    )?;
    let assignments = causal_assignments([query, key], planes, validity, readout, &dims);
    Ok(causal_readout(
        assignments,
        value,
        validity,
        readout.mode(),
        previous,
    ))
}

/// Run the v1 causal operator on plain Flex FP32 with compact running summaries.
///
/// Q/K/V, planes, and right-padded validity follow
/// [`validate_reference_inputs`](super::validate_reference_inputs). The validity mask uses
/// native or U8 Boolean storage. Noncontiguous tensors may be materialized for the readout.
/// Inputs and outputs use Flex without autodiff.
///
/// The logical budget includes shared assignment buffers, optional learned beta, contiguous
/// readout copies, context, and compact mass and weighted values. Existing inputs, allocator
/// overhead, and operator temporaries outside this estimate are excluded.
#[cfg(feature = "native-flex")]
pub fn native_flex_forward(
    qkv: [Tensor<4>; 3],
    planes: &Tensor<3>,
    validity: Option<&Tensor<2, Bool>>,
    readout: ReferenceReadout<'_>,
    budget_bytes: usize,
) -> Result<CausalOutput, ReferenceInputError> {
    super::native_flex_forward_with_prefix(qkv, planes, validity, readout, budget_bytes, None)
}

/// Run one chunk with optional summaries committed before the first supplied position.
#[cfg(feature = "native-flex")]
pub(crate) fn native_flex_forward_with_prefix(
    [query, key, value]: [Tensor<4>; 3],
    planes: &Tensor<3>,
    validity: Option<&Tensor<2, Bool>>,
    readout: ReferenceReadout<'_>,
    budget_bytes: usize,
    previous: Option<PrefixInput<'_>>,
) -> Result<CausalOutput, ReferenceInputError> {
    let dims = validate_inputs(
        &query,
        &key,
        Some(ReadoutInput {
            value: &value,
            readout,
            previous,
            workspace: ReadoutWorkspace::NativeFlex,
        }),
        planes,
        validity,
        budget_bytes,
    )?;
    let theta = match readout {
        ReferenceReadout::Fixed(_) => None,
        ReferenceReadout::LearnedPaperRatio(theta) => Some(theta),
    };
    let flex = Device::flex();
    for (tensor, actual) in [
        ("query", query.device()),
        ("key", key.device()),
        ("value", value.device()),
        ("planes", planes.device()),
    ]
    .into_iter()
    .chain(theta.map(|theta| ("theta", theta.device())))
    .chain(validity.map(|mask| ("validity", mask.device())))
    .chain(previous.into_iter().flat_map(|prefix| {
        [
            ("prefix mass", prefix.mass.device()),
            ("prefix weighted values", prefix.weighted_values.device()),
        ]
    })) {
        if actual != flex || actual.is_autodiff() {
            return Err(ReferenceInputError::UnsupportedNativeDevice {
                tensor,
                actual: Box::new(actual),
            });
        }
    }
    // Extension tensors can have shape-correct metadata over an invalid backing layout.
    native_flex::check_float_storage(&query, "query")?;
    native_flex::check_float_storage(&key, "key")?;
    native_flex::check_float_storage(planes, "planes")?;
    if let Some(theta) = theta {
        native_flex::check_float_storage(theta, "theta")?;
    }
    if let Some(mask) = validity {
        native_flex::check_mask_storage(mask)?;
    }
    let assignments = causal_assignments([query, key], planes, validity, readout, &dims);
    native_flex::causal_readout(
        assignments,
        value,
        validity,
        readout.mode(),
        previous,
        &dims,
    )
}

pub(super) fn causal_assignments(
    [query, key]: [Tensor<4>; 2],
    planes: &Tensor<3>,
    validity: Option<&Tensor<2, Bool>>,
    readout: ReferenceReadout<'_>,
    dims: &ReferenceDimensions,
) -> Assignments {
    let beta = match readout {
        ReferenceReadout::Fixed(_) => None,
        ReferenceReadout::LearnedPaperRatio(theta) => Some(softplus(theta.clone(), 1.0)),
    };
    projected_assignments_checked(query, key, planes, validity, readout.mode(), beta, dims)
}

fn causal_readout(
    assignments: Assignments,
    value: Tensor<4>,
    validity: Option<&Tensor<2, Bool>>,
    mode: RaceMode,
    previous: Option<PrefixInput<'_>>,
) -> CausalOutput {
    let [batch, _, tokens, _] = value.dims();
    let invalid = validity.map(|mask| mask.clone().reshape([batch, 1, tokens, 1]).bool_not());
    let prefix = Prefix::new(assignments.key, value, invalid.as_ref(), previous);
    let context = match mode {
        RaceMode::PaperRatio => prefix.paper_ratio_context(assignments.query, invalid.as_ref()),
        RaceMode::RepoBucketMean => {
            prefix.repo_bucket_mean_context(assignments.query, invalid.as_ref())
        }
    };
    prefix.finish(context)
}

struct Prefix {
    mass: Tensor<4>,
    weighted_values: Tensor<5>,
}

impl Prefix {
    fn new(
        mut key: Tensor<4>,
        mut value: Tensor<4>,
        invalid: Option<&Tensor<4, Bool>>,
        previous: Option<PrefixInput<'_>>,
    ) -> Self {
        if let Some(invalid) = invalid {
            key = key.mask_fill(invalid.clone(), 0.0);
            value = value.mask_fill(invalid.clone(), 0.0);
        }

        let weighted_updates = key.clone().unsqueeze_dim::<5>(4) * value.unsqueeze_dim::<5>(3);
        let mut mass = key.cumsum(2);
        let mut weighted_values = weighted_updates.cumsum(2);
        if let Some(previous) = previous {
            // The singleton time axis broadcasts each committed layer into every
            // inclusive prefix of the new chunk.
            mass = mass + previous.mass.clone().unsqueeze_dim(2);
            weighted_values = weighted_values + previous.weighted_values.clone().unsqueeze_dim(2);
        }
        Self {
            mass,
            weighted_values,
        }
    }

    fn paper_ratio_context(
        &self,
        query: Tensor<4>,
        invalid: Option<&Tensor<4, Bool>>,
    ) -> Tensor<4> {
        let mut denominator = (query.clone() * self.mass.clone()).sum_dim(3);
        if let Some(invalid) = invalid {
            // Fold invalid queries into the zero-mass check across Boolean storage types.
            denominator = denominator.mask_fill(invalid.clone(), 0.0);
        }
        let inactive = denominator.clone().equal_elem(0.0);
        let safe_denominator = denominator.mask_fill(inactive.clone(), 1.0);
        let numerator = weighted_slot_sum(query, self.weighted_values.clone());
        (numerator / safe_denominator).mask_fill(inactive, 0.0)
    }

    fn repo_bucket_mean_context(
        &self,
        query: Tensor<4>,
        invalid: Option<&Tensor<4, Bool>>,
    ) -> Tensor<4> {
        let denominator = self
            .mass
            .clone()
            .add_scalar(REPO_BUCKET_EPSILON)
            .unsqueeze_dim::<5>(4);
        let means = self.weighted_values.clone() / denominator;
        let mut context = weighted_slot_sum(query, means);
        if let Some(invalid) = invalid {
            context = context.mask_fill(invalid.clone(), 0.0);
        }
        context
    }

    fn finish(self, context: Tensor<4>) -> CausalOutput {
        // Flex select materializes compact output storage for the snapshots.
        // Flex supports I64 indices, and the admitted buffer sizes bound the last index.
        let last = (self.mass.dims()[2] - 1) as i64;
        let index = Tensor::<1, Int>::from_data([last], (&context.device(), DType::I64));
        CausalOutput {
            context,
            final_mass: self.mass.select(2, index.clone()).squeeze_dim(2),
            final_weighted_values: self.weighted_values.select(2, index).squeeze_dim(2),
        }
    }
}

fn weighted_slot_sum(query: Tensor<4>, values: Tensor<5>) -> Tensor<4> {
    (query.unsqueeze_dim::<5>(4) * values)
        .sum_dim(3)
        .squeeze_dim(3)
}

#[cfg(all(test, feature = "flex"))]
pub(super) mod tests {
    use super::*;
    use burn::{
        backend::{Flex, FlexDevice, ops::BoolTensorOps},
        tensor::{BoolStore, Device, TensorData},
    };

    // Projected inputs and expected results from the f64 oracle in
    // docs/race/fixtures/causal_oracle_v1.yaml (T=3, D=3, L=P=2).
    pub(in crate::race) const QUERY: [[f32; 3]; 3] =
        [[2.0, 0.0, 0.0], [0.0, 3.0, 4.0], [2.0, 1.0, -2.0]];
    pub(in crate::race) const KEY: [[f32; 3]; 3] =
        [[1.0, 0.0, 0.0], [0.0, -3.0, -4.0], [1.0, -2.0, 2.0]];
    pub(in crate::race) const VALUE: [[f32; 3]; 3] =
        [[2.0, -1.0, 0.5], [-1.0, 3.0, 2.0], [4.0, 0.5, -2.0]];
    pub(in crate::race) const PLANES: [[[f32; 3]; 2]; 2] = [
        [[1.0, 0.5, -0.25], [-0.75, 0.25, 1.0]],
        [[0.5, -1.0, 0.5], [0.25, 0.75, -0.5]],
    ];
    const CONTEXT: [[f64; 3]; 3] = [
        [2.0, -1.0, 0.5],
        [0.5268661676424837, 0.9641784431433551, 1.236566916178758],
        [1.359986158710888, 0.6888187013456757, 0.5192388319788864],
    ];
    const MASS: [f64; 8] = [
        0.8085209131367799,
        0.5019689335995612,
        1.166711751533875,
        0.5227984017297842,
        0.4454448995518719,
        0.4028211346064555,
        1.24023915786319,
        0.9114948079784824,
    ];
    const WEIGHTED_VALUES: [[f64; 3]; 8] = [
        [0.716022265458111, 1.31390058353504, 0.5231878873656745],
        [1.419603922425665, 0.4470296793789243, -0.4980077679944858],
        [1.550785742585709, 0.5387927240400555, 0.7363592698327223],
        [1.313588069530515, 0.2002770130459798, -0.261539389203911],
        [0.5092317973942396, 0.5891536100242434, 0.2242918280038486],
        [0.3027694911544961, 0.4152710568410774, 0.3997127008793624],
        [2.84884851692131, 0.9961866500461783, -0.5459965090868088],
        [1.339150194529954, 0.4993886830885008, 0.4219919802035977],
    ];
    // Repo parity against pinned PyTorch is in the RACEA03-I1 receipt.
    const REPO_CONTEXT: [[f64; 3]; 3] = [
        [3.999985233877011, -1.999992616938506, 0.9999963084692528],
        [1.350339452213451, 1.532871487032487, 2.324821954878654],
        [2.95584057286078, 1.310539750034724, 0.831475039298228],
    ];
    const REPO_MASS: [f64; 8] = [
        0.8819048096743666,
        0.6720425422439825,
        0.8784321360735947,
        0.5676205120080562,
        0.5075064103275177,
        0.3954841400639732,
        1.248208319536905,
        0.8488011300716037,
    ];
    const REPO_WEIGHTED_VALUES: [[f64; 3]; 8] = [
        [0.7350479563132514, 1.341890242630931, 0.6485726157820483],
        [1.742522769958938, 0.5709442820555206, -0.501922917387383],
        [1.15351023015986, 0.4257919437787571, 0.5609823604375337],
        [1.368919043567951, 0.161373531534791, -0.207632058832199],
        [0.8760305115291083, 0.4335657102278592, 0.05116990470723168],
        [0.530082661219221, 0.1966640232879766, 0.2402366377558356],
        [2.436125097098704, 1.225229402477526, -0.2072477090211376],
        [1.157761730152967, 0.6445408640066379, 0.4158411665580703],
    ];
    const ATOL: f64 = 1.0e-6;
    const ORACLE_BUDGET: usize = 2_844;
    const REPO_ORACLE_BUDGET: usize = 3_060;

    fn tensor<const B: usize, const H: usize, const T: usize, const D: usize>(
        values: [[[[f32; D]; T]; H]; B],
        device: &Device,
    ) -> Tensor<4> {
        Tensor::from_data(values, (device, DType::F32))
    }

    fn assert_close(actual: &[f32], expected: &[f64]) {
        assert_eq!(actual.len(), expected.len());
        for (i, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (f64::from(actual) - expected).abs() <= ATOL,
                "element {i}: {actual} vs {expected}"
            );
        }
    }

    fn assert_projected_oracle(
        output: CausalOutput,
        expected_context: &[[f64; 3]; 3],
        expected_mass: &[f64; 8],
        expected_weighted_values: &[[f64; 3]; 8],
    ) {
        assert_eq!(output.context.dims(), [1, 1, 3, 3]);
        assert_eq!(output.final_mass.dims(), [1, 1, 8]);
        assert_eq!(output.final_weighted_values.dims(), [1, 1, 8, 3]);
        let context = output.context.into_data();
        let context = context.as_slice::<f32>().unwrap();
        assert_close(context, expected_context.as_flattened());
        assert_close(
            output.final_mass.to_data().as_slice::<f32>().unwrap(),
            expected_mass,
        );
        assert_close(
            output
                .final_weighted_values
                .to_data()
                .as_slice::<f32>()
                .unwrap(),
            expected_weighted_values.as_flattened(),
        );

        let mass = output.final_mass.try_into_primitive::<Flex>().unwrap();
        let weighted_values = output
            .final_weighted_values
            .try_into_primitive::<Flex>()
            .unwrap();
        assert_eq!(mass.storage::<f32>().len(), 8);
        assert_eq!(weighted_values.storage::<f32>().len(), 24);
    }

    #[cfg(feature = "native-flex")]
    pub(in crate::race) fn assert_pinned_oracle(output: CausalOutput, mode: RaceMode) {
        match mode {
            RaceMode::PaperRatio => {
                assert_projected_oracle(output, &CONTEXT, &MASS, &WEIGHTED_VALUES)
            }
            RaceMode::RepoBucketMean => {
                assert_projected_oracle(output, &REPO_CONTEXT, &REPO_MASS, &REPO_WEIGHTED_VALUES)
            }
        }
    }

    #[test]
    fn matches_independent_context_and_final_summaries_with_inclusive_first_token() {
        let device = Device::flex();
        let planes = Tensor::from_data(PLANES, (&device, DType::F32));
        let output = paper_ratio_forward(
            tensor([[QUERY]], &device),
            tensor([[KEY]], &device),
            tensor([[VALUE]], &device),
            &planes,
            None,
            ORACLE_BUDGET,
        )
        .unwrap();
        let first = output.context.clone().slice_dim(2, 0).into_data();
        assert_eq!(first.as_slice::<f32>().unwrap(), &VALUE[0]);
        assert_projected_oracle(output, &CONTEXT, &MASS, &WEIGHTED_VALUES);
    }

    #[test]
    fn repo_matches_pinned_reference_context_and_final_summaries() {
        let device = Device::flex();
        let planes = Tensor::from_data(PLANES, (&device, DType::F32));
        let run = |budget| {
            repo_bucket_mean_forward(
                tensor([[QUERY]], &device),
                tensor([[KEY]], &device),
                tensor([[VALUE]], &device),
                &planes,
                None,
                budget,
            )
        };
        let output = run(REPO_ORACLE_BUDGET).unwrap();
        assert_projected_oracle(output, &REPO_CONTEXT, &REPO_MASS, &REPO_WEIGHTED_VALUES);
        assert_eq!(
            run(REPO_ORACLE_BUDGET - 1).unwrap_err(),
            ReferenceInputError::BudgetExceeded {
                estimated_bytes: REPO_ORACLE_BUDGET,
                budget_bytes: REPO_ORACLE_BUDGET - 1,
            }
        );
    }

    #[test]
    fn carried_context_inserts_current_row_without_exposing_the_future() {
        let device = Device::flex();
        let planes = Tensor::from_data(PLANES, (&device, DType::F32));
        for (mode, expected) in [
            (RaceMode::PaperRatio, CONTEXT),
            (RaceMode::RepoBucketMean, REPO_CONTEXT),
        ] {
            let run = |queries, keys, values, previous| {
                causal_forward(
                    [queries, keys, values],
                    &planes,
                    None,
                    ReferenceReadout::Fixed(mode),
                    usize::MAX,
                    previous,
                )
                .unwrap()
            };
            let first = run(
                tensor([[[QUERY[0]]]], &device),
                tensor([[[KEY[0]]]], &device),
                tensor([[[VALUE[0]]]], &device),
                None,
            );
            let previous = Some(PrefixInput {
                mass: &first.final_mass,
                weighted_values: &first.final_weighted_values,
            });
            let chunk = |values: [[f32; 3]; 2], previous| {
                run(
                    tensor([[[QUERY[1], QUERY[2]]]], &device),
                    tensor([[[KEY[1], KEY[2]]]], &device),
                    tensor([[values]], &device),
                    previous,
                )
                .context
                .into_data()
                .try_to_vec::<f32>()
                .unwrap()
            };
            let values = [VALUE[1], VALUE[2]];
            let carried = chunk(values, previous);
            assert_close(&carried, &expected.as_flattened()[3..]);
            let without_history = chunk(values, None);
            assert_ne!(carried[..3], without_history[..3]);

            let future_changed = chunk([VALUE[1], [41.0, -20.0, 14.0]], previous);
            assert_eq!(carried[..3], future_changed[..3]);
            assert_ne!(carried[3..], future_changed[3..]);
            let current_changed = chunk([[15.0, 23.0, -19.0], VALUE[2]], previous);
            assert_ne!(carried[..3], current_changed[..3]);
        }
    }

    #[test]
    fn repo_normalizes_buckets_with_epsilon_and_sums_tables() {
        // The exact `multi_table_reduction` fixture from docs/race/fixtures/mode_contract_v1.yaml.
        let device = Device::flex();
        let query = tensor([[[[1.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 1.0]]]], &device);
        let assignments = Assignments {
            key: query.clone(),
            query,
        };
        let value = tensor([[[[4.0, 2.0], [4.0, 8.0]]]], &device);
        let output = causal_readout(assignments, value, None, RaceMode::RepoBucketMean, None);
        let expected = [
            8_000_000.0 / 1_000_001.0,
            4_000_000.0 / 1_000_001.0,
            16_000_012_000_000.0 / 2_000_003_000_001.0,
            26_000_018_000_000.0 / 2_000_003_000_001.0,
        ];
        assert_close(
            output.context.into_data().as_slice::<f32>().unwrap(),
            &expected,
        );
        assert_eq!(
            output.final_mass.into_data().as_slice::<f32>().unwrap(),
            &[2.0, 0.0, 1.0, 1.0]
        );
        assert_eq!(
            output
                .final_weighted_values
                .into_data()
                .as_slice::<f32>()
                .unwrap(),
            &[8.0, 10.0, 0.0, 0.0, 4.0, 2.0, 4.0, 8.0],
        );
    }

    #[test]
    fn future_valid_token_changes_its_own_output_without_changing_prior_context() {
        let device = Device::flex();
        let planes = Tensor::from_data(PLANES, (&device, DType::F32));
        let run = |q, k, v| {
            paper_ratio_forward(
                tensor([[q]], &device),
                tensor([[k]], &device),
                tensor([[v]], &device),
                &planes,
                None,
                ORACLE_BUDGET,
            )
            .unwrap()
        };
        let original = run(QUERY, KEY, VALUE).context.into_data();
        let changed = run(
            [QUERY[0], QUERY[1], [5.0, -1.0, 4.0]],
            [KEY[0], KEY[1], [-5.0, 3.0, 2.0]],
            [VALUE[0], VALUE[1], [-12.0, 9.0, 7.0]],
        )
        .context
        .into_data();
        let original = original.as_slice::<f32>().unwrap();
        let changed = changed.as_slice::<f32>().unwrap();
        assert_eq!(&original[..6], &changed[..6]);
        assert_ne!(&original[6..], &changed[6..]);
    }

    #[test]
    fn nan_padding_matches_trimmed_context_and_summaries_across_heads() {
        let device = Device::flex();
        let planes = Tensor::from_data(PLANES, (&device, DType::F32));
        let nan = [f32::NAN; 3];
        let padded =
            |rows: [[f32; 3]; 3]| tensor([[[rows[0], rows[1], nan]; 2], [[nan; 3]; 2]], &device);
        // Match an explicit U8 validity mask with the default native Boolean comparison output.
        let data = TensorData::from([[true, true, false], [false; 3]])
            .convert_dtype(DType::Bool(BoolStore::U8));
        let validity =
            Tensor::<2, Bool>::from_primitive::<Flex>(Flex::bool_from_data(data, &FlexDevice));
        assert_eq!(validity.dtype(), DType::Bool(BoolStore::U8));
        for mode in [RaceMode::PaperRatio, RaceMode::RepoBucketMean] {
            let trimmed = causal_forward(
                [
                    tensor([[[QUERY[0], QUERY[1]]]], &device),
                    tensor([[[KEY[0], KEY[1]]]], &device),
                    tensor([[[VALUE[0], VALUE[1]]]], &device),
                ],
                &planes,
                None,
                ReferenceReadout::Fixed(mode),
                usize::MAX,
                None,
            )
            .unwrap();
            let output = causal_forward(
                [padded(QUERY), padded(KEY), padded(VALUE)],
                &planes,
                Some(&validity),
                ReferenceReadout::Fixed(mode),
                usize::MAX,
                None,
            )
            .unwrap();
            assert_eq!(output.context.dims(), [2, 2, 3, 3]);
            assert_eq!(output.final_mass.dims(), [2, 2, 8]);
            assert_eq!(output.final_weighted_values.dims(), [2, 2, 8, 3]);

            let context = output.context.into_data();
            let mass = output.final_mass.into_data();
            let weighted_values = output.final_weighted_values.into_data();
            let trimmed_context = trimmed.context.into_data();
            let trimmed_mass = trimmed.final_mass.into_data();
            let trimmed_weighted_values = trimmed.final_weighted_values.into_data();
            let (context, []) = context.as_slice::<f32>().unwrap().as_chunks::<9>() else {
                panic!("context heads")
            };
            let (mass, []) = mass.as_slice::<f32>().unwrap().as_chunks::<8>() else {
                panic!("mass heads")
            };
            let (weighted_values, []) =
                weighted_values.as_slice::<f32>().unwrap().as_chunks::<24>()
            else {
                panic!("weighted value heads")
            };

            for h in 0..2 {
                assert_eq!(&context[h][..6], trimmed_context.as_slice::<f32>().unwrap());
                assert_eq!(&context[h][6..], &[0.0; 3]);
                assert_eq!(&mass[h], trimmed_mass.as_slice::<f32>().unwrap());
                assert_eq!(
                    &weighted_values[h],
                    trimmed_weighted_values.as_slice::<f32>().unwrap()
                );
            }
            assert_eq!(&context[2..], &[[0.0; 9]; 2]);
            assert_eq!(&mass[2..], &[[0.0; 8]; 2]);
            assert_eq!(&weighted_values[2..], &[[0.0; 24]; 2]);
        }
    }

    #[test]
    fn valid_zero_overlap_returns_zero_context_with_nonempty_summaries() {
        // From the hard assignment `valid_zero_overlap` case in gradient_visibility_v1.yaml.
        let device = Device::flex();
        let assignments = Assignments {
            query: tensor([[[[1.0, 0.0]]]], &device),
            key: tensor([[[[0.0, 1.0]]]], &device),
        };
        let value = tensor([[[[2.0, -3.0]]]], &device);
        let validity = Tensor::from_data([[true]], &device);
        let output = causal_readout(
            assignments,
            value,
            Some(&validity),
            RaceMode::PaperRatio,
            None,
        );
        assert_eq!(
            output.context.into_data().as_slice::<f32>().unwrap(),
            &[0.0, 0.0]
        );
        assert_eq!(
            output.final_mass.into_data().as_slice::<f32>().unwrap(),
            &[0.0, 1.0]
        );
        assert_eq!(
            output
                .final_weighted_values
                .into_data()
                .as_slice::<f32>()
                .unwrap(),
            &[0.0, 0.0, 2.0, -3.0]
        );
    }

    #[test]
    fn public_forward_preserves_full_budget_and_empty_sequence_errors() {
        let device = Device::flex();
        let planes = Tensor::from_data(PLANES, (&device, DType::F32));
        assert_eq!(
            paper_ratio_forward(
                tensor([[QUERY]], &device),
                tensor([[KEY]], &device),
                tensor([[VALUE]], &device),
                &planes,
                None,
                ORACLE_BUDGET - 1,
            )
            .unwrap_err(),
            ReferenceInputError::BudgetExceeded {
                estimated_bytes: ORACLE_BUDGET,
                budget_bytes: ORACLE_BUDGET - 1
            }
        );
        let empty = Tensor::<4>::empty([1, 1, 0, 3], (&device, DType::F32));
        assert_eq!(
            paper_ratio_forward(
                empty.clone(),
                empty.clone(),
                empty,
                &planes,
                None,
                usize::MAX
            )
            .unwrap_err(),
            ReferenceInputError::EmptySequence
        );
    }
}
