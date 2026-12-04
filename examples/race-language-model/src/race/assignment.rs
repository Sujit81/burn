use burn::tensor::{Bool, DType, Device, Tensor, TensorData, activation::softmax};

use super::{ReferenceDimensions, ReferenceInputError, validate_inputs};

/// V1 RACE mode, including its Q/K preprocessing and assignment scale.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RaceMode {
    /// Safe unit-L2 Q/K with fixed beta of one.
    PaperRatio,
    /// Supplied Q/K with a fixed post-tanh scale of `1 / sqrt(D)`.
    RepoBucketMean,
}

/// Per-table-normalized probabilities in table-major order.
#[derive(Debug)]
pub struct Assignments {
    /// Query probabilities `[B,H,T,L*R]`.
    pub query: Tensor<4>,
    /// Key probabilities `[B,H,T,L*R]`.
    pub key: Tensor<4>,
}

/// Compute soft assignments from the projected FP32 Q/K and fixed planes.
///
/// Q/K have shape `[B,H,T,D]`, planes have shape `[L,P,D]`, and optional validity
/// has shape `[B,T]`, with true for valid tokens. Invalid payloads are selected
/// to zero before projection and yield uniform assignments within each table.
/// The causal readout applies visibility separately.
///
/// The budget sums logical forward buffers for corners, packed planes, Q/K
/// sanitation and normalization, packed rows, projection and its transforms,
/// logits, and assignments. Admission allows for the full normalization path
/// in either mode. The estimate excludes existing inputs, Boolean buffers,
/// host and backend temporaries, allocator overhead, and autodiff storage.
pub fn projected_assignments(
    query: Tensor<4>,
    key: Tensor<4>,
    planes: &Tensor<3>,
    validity: Option<&Tensor<2, Bool>>,
    mode: RaceMode,
    budget_bytes: usize,
) -> Result<Assignments, ReferenceInputError> {
    let dims = validate_inputs(&query, &key, None, planes, validity, budget_bytes)?;
    Ok(projected_assignments_checked(
        query, key, planes, validity, mode, None, &dims,
    ))
}

/// Reuse the dimensions from the full-reference admission at causal call sites.
pub(super) fn projected_assignments_checked(
    query: Tensor<4>,
    key: Tensor<4>,
    planes: &Tensor<3>,
    validity: Option<&Tensor<2, Bool>>,
    mode: RaceMode,
    learned_beta: Option<Tensor<1>>,
    dims: &ReferenceDimensions,
) -> Assignments {
    let [batch, heads, tokens, width] = dims.qkv;
    let [tables, bits, _] = dims.planes;
    let rows = batch * heads * tokens;
    let plane_columns = tables * bits;
    let device = query.device();
    let packed_planes = planes.clone().reshape([plane_columns, width]).transpose();
    let corners = corner_matrix(bits, dims.buckets_per_table, &device);
    let invalid = validity.map(|mask| mask.clone().reshape([batch, 1, tokens, 1]).bool_not());
    let fixed_beta = match mode {
        RaceMode::PaperRatio => 1.0,
        RaceMode::RepoBucketMean => 1.0 / (width as f32).sqrt(),
    };
    let learned_beta = learned_beta.map(|beta| beta.reshape([1, 1]));

    let [query, key] = [query, key].map(|mut input| {
        if let Some(invalid) = &invalid {
            input = input.mask_fill(invalid.clone(), 0.0);
        }
        if mode == RaceMode::PaperRatio {
            input = unit_l2(input);
        }

        let projection = input.reshape([rows, width]).matmul(packed_planes.clone());
        let projected = projection.reshape([rows * tables, bits]).tanh();
        let scaled = match &learned_beta {
            Some(beta) => projected * beta.clone(),
            None => projected.mul_scalar(fixed_beta),
        };
        let logits = scaled.matmul(corners.clone());
        softmax(logits, 1).reshape([batch, heads, tokens, dims.slots])
    });

    Assignments { query, key }
}

fn corner_matrix(bits: usize, buckets: usize, device: &Device) -> Tensor<2> {
    let mut values = Vec::with_capacity(bits * buckets);
    for bit in (0..bits).rev() {
        for bucket in 0..buckets {
            values.push(if bucket & (1usize << bit) == 0 {
                -1.0f32
            } else {
                1.0
            });
        }
    }
    Tensor::from_data(
        TensorData::new(values, [bits, buckets]),
        (device, DType::F32),
    )
}

fn unit_l2(input: Tensor<4>) -> Tensor<4> {
    // Scaling by a positive row maximum cancels in normalization and bounds
    // the squared elements. The scale therefore needs no input derivative.
    let magnitude = input.clone().detach().abs().max_dim(3);
    let zero = magnitude.clone().equal_elem(0.0);
    let scaled = input / magnitude.mask_fill(zero.clone(), 1.0);
    let norm = scaled
        .clone()
        .square()
        .sum_dim(3)
        .mask_fill(zero.clone(), 1.0)
        .sqrt();
    (scaled / norm).mask_fill(zero, 0.0)
}

#[cfg(all(test, feature = "flex"))]
mod tests {
    use super::*;

    // From docs/race/fixtures/assignment_contract_v1.yaml, in Q0, Q1, K0, K1 order.
    // The fixture uses 60-digit scalar softmax. FP32 comparisons use absolute error.
    const VECTORS: [[f32; 3]; 4] = [
        [3.0, 4.0, 0.0],
        [0.0; 3],
        [-2.0, 1.0, 2.0],
        [1.0, -2.0, 2.0],
    ];
    const PLANES: [[[f32; 3]; 2]; 2] = [
        [[1.0, 0.5, -0.25], [-0.75, 0.25, 1.0]],
        [[0.5, -1.0, 0.5], [0.25, 0.75, -0.5]],
    ];
    const PAPER: [[f64; 8]; 4] = [
        [
            0.1109875435619738,
            0.06800496043202632,
            0.5090805659142427,
            0.3119269300917572,
            0.1569306581300246,
            0.5589734321675235,
            0.06227560183812309,
            0.2218203078643288,
        ],
        [0.25; 8],
        [
            0.1180976398321419,
            0.6442449548333574,
            0.03681649019093623,
            0.2008409151435645,
            0.4064156142086847,
            0.249021438588615,
            0.2136524952675318,
            0.1309104519351685,
        ],
        [
            0.2210548997402932,
            0.3607728047873301,
            0.1588769907834902,
            0.2592953046888864,
            0.1261730817512263,
            0.03542283696871515,
            0.654620658280626,
            0.1837834229994325,
        ],
    ];
    const REPO: [[f64; 8]; 4] = [
        [
            0.1742288322237889,
            0.06542182949895246,
            0.5527828562536632,
            0.2075664820235954,
            0.1817069534319939,
            0.5758338672731769,
            0.05815728683805338,
            0.1843018924567758,
        ],
        [0.25; 8],
        [
            0.1805502158511836,
            0.5721681370300714,
            0.05931402441886369,
            0.1879676226998812,
            0.4774133125301199,
            0.2292872906805495,
            0.1981391213593438,
            0.09516027542998674,
        ],
        [
            0.2045070803819173,
            0.425816897182592,
            0.119940485728619,
            0.2497355367068718,
            0.1813829700129938,
            0.05863216115367581,
            0.5743317598514293,
            0.1856531089819011,
        ],
    ];
    const PROFILES: [(RaceMode, [[f64; 8]; 4]); 2] = [
        (RaceMode::PaperRatio, PAPER),
        (RaceMode::RepoBucketMean, REPO),
    ];
    const ATOL: f64 = 1.0e-6;

    fn assert_rows(output: &Tensor<4>, expected: impl IntoIterator<Item = [f64; 8]>) {
        assert_eq!(output.dtype(), DType::F32);
        let output = output.to_data();
        let (rows, remainder) = output.as_slice::<f32>().unwrap().as_chunks::<8>();
        assert!(remainder.is_empty(), "incomplete assignment row");
        let mut rows = rows.iter();
        for (i, expected) in expected.into_iter().enumerate() {
            let row = rows.next().expect("missing assignment row");
            for (j, (&actual, expected)) in row.iter().zip(expected).enumerate() {
                assert!(
                    (f64::from(actual) - expected).abs() <= ATOL,
                    "row {i}, bucket {j}: {actual} vs {expected}"
                );
            }
            let (tables, remainder) = row.as_chunks::<4>();
            assert!(remainder.is_empty(), "incomplete assignment table");
            for table in tables {
                assert!((table.iter().copied().map(f64::from).sum::<f64>() - 1.0).abs() <= ATOL);
            }
        }
        assert!(rows.next().is_none(), "unexpected assignment rows");
    }

    #[test]
    fn matches_fixed_plane_fixture_for_both_modes() {
        let device = Device::flex();
        let corners = corner_matrix(2, 4, &device).to_data();
        assert_eq!(
            corners.as_slice::<f32>().unwrap(),
            &[-1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0, 1.0]
        );
        let q = Tensor::from_data([[[VECTORS[0], VECTORS[1]]]], (&device, DType::F32));
        let k = Tensor::from_data([[[VECTORS[2], VECTORS[3]]]], (&device, DType::F32));
        let planes = Tensor::from_data(PLANES, (&device, DType::F32));
        // 8 corners + 12 packed planes + 84 vector + 20 scalar + 48 projection
        // + 64 assignment-domain FP32 elements, with no readout buffers.
        let budget = 944;
        for (mode, expected) in PROFILES {
            let result =
                projected_assignments(q.clone(), k.clone(), &planes, None, mode, budget).unwrap();
            assert_eq!(result.query.dims(), [1, 1, 2, 8]);
            assert_eq!(result.key.dims(), [1, 1, 2, 8]);
            assert_rows(&result.query, [expected[0], expected[1]]);
            assert_rows(&result.key, [expected[2], expected[3]]);
        }
        assert_eq!(
            projected_assignments(q, k, &planes, None, RaceMode::PaperRatio, budget - 1)
                .unwrap_err(),
            ReferenceInputError::BudgetExceeded {
                estimated_bytes: budget,
                budget_bytes: budget - 1
            }
        );
    }

    #[test]
    fn preserves_batch_head_and_token_order_for_transposed_inputs() {
        let device = Device::flex();
        let planes = Tensor::from_data(PLANES, (&device, DType::F32));
        // Store rows in [H,B,T,D], then transpose H and B for non-contiguous [B,H,T,D].
        let q_ids = [[[0, 1], [2, 3]], [[3, 0], [1, 2]]];
        let k_ids = [[[1, 2], [0, 3]], [[2, 3], [0, 1]]];
        let vectors = |ids: [[[usize; 2]; 2]; 2]| {
            let data = ids.map(|head| head.map(|batch| batch.map(|id| VECTORS[id])));
            Tensor::<4>::from_data(data, (&device, DType::F32)).swap_dims(0, 1)
        };
        let q = vectors(q_ids);
        let k = vectors(k_ids);
        for (mode, expected) in PROFILES {
            let result =
                projected_assignments(q.clone(), k.clone(), &planes, None, mode, usize::MAX)
                    .unwrap();
            for (output, ids) in [(&result.query, q_ids), (&result.key, k_ids)] {
                assert_eq!(output.dims(), [2, 2, 2, 8]);
                let ordered = [ids[0][0], ids[1][0], ids[0][1], ids[1][1]];
                assert_rows(output, ordered.into_iter().flatten().map(|id| expected[id]));
            }
        }
    }

    #[test]
    fn masked_nan_payloads_produce_uniform_rows_in_both_modes() {
        let device = Device::flex();
        let nan_row = [f32::NAN; 3];
        let q = Tensor::from_data(
            [[[VECTORS[0], nan_row]], [[nan_row, VECTORS[3]]]],
            (&device, DType::F32),
        );
        let k = Tensor::from_data(
            [[[VECTORS[2], nan_row]], [[nan_row, VECTORS[0]]]],
            (&device, DType::F32),
        );
        let planes = Tensor::from_data(PLANES, (&device, DType::F32));
        let validity = Tensor::from_data([[true, false], [false, true]], &device);
        for (mode, expected) in PROFILES {
            let result = projected_assignments(
                q.clone(),
                k.clone(),
                &planes,
                Some(&validity),
                mode,
                usize::MAX,
            )
            .unwrap();
            let uniform = [0.25; 8];
            assert_rows(&result.query, [expected[0], uniform, uniform, expected[3]]);
            assert_rows(&result.key, [expected[2], uniform, uniform, expected[0]]);
        }
    }

    #[test]
    fn paper_unit_l2_preserves_direction_when_naive_squaring_overflows_or_underflows() {
        let device = Device::flex();
        let vectors = Tensor::from_data(
            [[[[3.0e30f32, 4.0e30, 0.0], [3.0e-30, 4.0e-30, 0.0]]]],
            (&device, DType::F32),
        );
        let planes = Tensor::from_data(PLANES, (&device, DType::F32));
        let result = projected_assignments(
            vectors.clone(),
            vectors,
            &planes,
            None,
            RaceMode::PaperRatio,
            usize::MAX,
        )
        .unwrap();
        assert_rows(&result.query, [PAPER[0]; 2]);
        assert_rows(&result.key, [PAPER[0]; 2]);
    }

    #[test]
    fn assignment_api_rejects_rank_shape_and_dtype_errors_before_projecting() {
        let device = Device::flex();
        let q = Tensor::<4>::zeros([1, 1, 2, 3], (&device, DType::F32));
        let k = Tensor::<4>::zeros([1, 2, 2, 3], (&device, DType::F32));
        let planes = Tensor::<3>::from_data(PLANES, (&device, DType::F32));
        let rank_three =
            Tensor::<4>::from_bridge(Tensor::<3>::zeros([1, 2, 3], &device).into_bridge());
        let wide_planes = planes.clone().cast(burn::tensor::FloatDType::F64);
        let mode = RaceMode::PaperRatio;
        assert!(matches!(
            projected_assignments(rank_three, q.clone(), &planes, None, mode, usize::MAX),
            Err(ReferenceInputError::RankMismatch {
                tensor: "query",
                ..
            })
        ));
        assert!(matches!(
            projected_assignments(q.clone(), k, &planes, None, mode, usize::MAX),
            Err(ReferenceInputError::ShapeMismatch { tensor: "key", .. })
        ));
        assert!(matches!(
            projected_assignments(q.clone(), q, &wide_planes, None, mode, usize::MAX),
            Err(ReferenceInputError::DTypeMismatch {
                tensor: "planes",
                ..
            })
        ));
    }
}
