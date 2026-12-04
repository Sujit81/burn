use burn::tensor::{Bool, DType, Int, Tensor};

use super::assignment::projected_assignments_checked;
use super::{Assignments, RaceMode, ReferenceInputError, validate_reference_inputs};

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
/// Inputs follow [`validate_reference_inputs`]. A valid query sees its own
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
    let dims = validate_reference_inputs(&query, &key, &value, planes, validity, budget_bytes)?;
    let assignments =
        projected_assignments_checked(query, key, planes, validity, RaceMode::PaperRatio, &dims);
    Ok(paper_ratio_readout(assignments, value, validity))
}

fn paper_ratio_readout(
    assignments: Assignments,
    value: Tensor<4>,
    validity: Option<&Tensor<2, Bool>>,
) -> CausalOutput {
    let [batch, _, tokens, _] = value.dims();
    let invalid = validity.map(|mask| mask.clone().reshape([batch, 1, tokens, 1]).bool_not());
    let prefix = Prefix::new(assignments.key, value, invalid.as_ref());
    let context = prefix.paper_ratio_context(assignments.query, invalid.as_ref());
    prefix.finish(context)
}

struct Prefix {
    mass: Tensor<4>,
    weighted_values: Tensor<5>,
}

impl Prefix {
    fn new(mut key: Tensor<4>, mut value: Tensor<4>, invalid: Option<&Tensor<4, Bool>>) -> Self {
        if let Some(invalid) = invalid {
            key = key.mask_fill(invalid.clone(), 0.0);
            value = value.mask_fill(invalid.clone(), 0.0);
        }

        let weighted_values = key.clone().unsqueeze_dim::<5>(4) * value.unsqueeze_dim::<5>(3);
        Self {
            mass: key.cumsum(2),
            weighted_values: weighted_values.cumsum(2),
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
        let numerator = (query.unsqueeze_dim::<5>(4) * self.weighted_values.clone())
            .sum_dim(3)
            .squeeze_dim::<4>(3);
        (numerator / safe_denominator).mask_fill(inactive, 0.0)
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

#[cfg(all(test, feature = "flex"))]
mod tests {
    use super::*;
    use burn::{
        backend::{Flex, FlexDevice, ops::BoolTensorOps},
        tensor::{BoolStore, Device, TensorData},
    };

    // Projected inputs and expected results from the f64 oracle in
    // docs/race/fixtures/causal_oracle_v1.yaml (PaperRatio, T=3, D=3, L=P=2).
    const QUERY: [[f32; 3]; 3] = [[2.0, 0.0, 0.0], [0.0, 3.0, 4.0], [2.0, 1.0, -2.0]];
    const KEY: [[f32; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, -3.0, -4.0], [1.0, -2.0, 2.0]];
    const VALUE: [[f32; 3]; 3] = [[2.0, -1.0, 0.5], [-1.0, 3.0, 2.0], [4.0, 0.5, -2.0]];
    const PLANES: [[[f32; 3]; 2]; 2] = [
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
    const ATOL: f64 = 1.0e-6;
    const ORACLE_BUDGET: usize = 2_844;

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

        assert_eq!(output.context.dims(), [1, 1, 3, 3]);
        assert_eq!(output.final_mass.dims(), [1, 1, 8]);
        assert_eq!(output.final_weighted_values.dims(), [1, 1, 8, 3]);
        let context = output.context.into_data();
        let context = context.as_slice::<f32>().unwrap();
        assert_close(context, CONTEXT.as_flattened());
        assert_eq!(&context[..3], &VALUE[0]);
        assert_close(
            output.final_mass.to_data().as_slice::<f32>().unwrap(),
            &MASS,
        );
        assert_close(
            output
                .final_weighted_values
                .to_data()
                .as_slice::<f32>()
                .unwrap(),
            WEIGHTED_VALUES.as_flattened(),
        );

        let mass = output.final_mass.try_into_primitive::<Flex>().unwrap();
        let weighted_values = output
            .final_weighted_values
            .try_into_primitive::<Flex>()
            .unwrap();
        assert_eq!(mass.storage::<f32>().len(), 8);
        assert_eq!(weighted_values.storage::<f32>().len(), 24);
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
        let trimmed = paper_ratio_forward(
            tensor([[[QUERY[0], QUERY[1]]]], &device),
            tensor([[[KEY[0], KEY[1]]]], &device),
            tensor([[[VALUE[0], VALUE[1]]]], &device),
            &planes,
            None,
            usize::MAX,
        )
        .unwrap();

        let nan = [f32::NAN; 3];
        let padded =
            |rows: [[f32; 3]; 3]| tensor([[[rows[0], rows[1], nan]; 2], [[nan; 3]; 2]], &device);
        // Match an explicit U8 validity mask with the default native Boolean comparison output.
        let data = TensorData::from([[true, true, false], [false; 3]])
            .convert_dtype(DType::Bool(BoolStore::U8));
        let validity =
            Tensor::<2, Bool>::from_primitive::<Flex>(Flex::bool_from_data(data, &FlexDevice));
        assert_eq!(validity.dtype(), DType::Bool(BoolStore::U8));
        let output = paper_ratio_forward(
            padded(QUERY),
            padded(KEY),
            padded(VALUE),
            &planes,
            Some(&validity),
            usize::MAX,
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
        let (weighted_values, []) = weighted_values.as_slice::<f32>().unwrap().as_chunks::<24>()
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
        let output = paper_ratio_readout(assignments, value, Some(&validity));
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
