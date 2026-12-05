//! Input boundary, soft assignments, and causal readout for the v1 RACE reference.

use burn::tensor::{Bool, DType, Device, Shape, Tensor, kind::Basic};
use std::fmt;

mod assignment;
#[cfg(feature = "native-cubecl-cpu")]
mod cubecl_cpu;
#[cfg(feature = "native-cubecl-cuda")]
mod cubecl_cuda;
#[cfg(any(feature = "native-cubecl-cpu", feature = "native-cubecl-cuda"))]
mod cubecl_storage;
#[cfg(any(
    feature = "native-flex",
    all(feature = "flex", feature = "native-cubecl-cuda")
))]
mod flex_storage;
#[cfg(all(test, feature = "flex", feature = "autodiff"))]
mod gradients;
#[cfg(feature = "native-flex")]
mod native_flex;
#[cfg(all(feature = "native-flex", feature = "autodiff"))]
mod native_flex_autodiff;
#[cfg(all(feature = "native-flex", feature = "autodiff"))]
mod native_flex_backward;
#[cfg(all(test, feature = "native-flex"))]
mod native_flex_tests;
mod readout;

pub use assignment::{Assignments, RaceMode, projected_assignments};
#[cfg(feature = "native-cubecl-cpu")]
pub use cubecl_cpu::cubecl_cpu_training_context;
#[cfg(feature = "native-cubecl-cuda")]
pub use cubecl_cuda::cubecl_cuda_forward;
#[cfg(all(feature = "flex", feature = "native-cubecl-cuda"))]
pub(crate) use cubecl_cuda::{
    checked_forward_dimensions as checked_cuda_forward_dimensions, cubecl_cuda_forward_with_prefix,
};
#[cfg(all(feature = "native-flex", feature = "autodiff"))]
pub use native_flex_autodiff::native_flex_training_context;
#[cfg(all(feature = "native-flex", feature = "autodiff"))]
pub(crate) use native_flex_autodiff::{
    check_native_training_device, check_native_training_validity,
};
#[cfg(feature = "flex")]
pub(crate) use readout::causal_forward;
#[cfg(feature = "native-flex")]
pub use readout::native_flex_forward;
#[cfg(feature = "native-flex")]
pub(crate) use readout::native_flex_forward_with_prefix;
pub use readout::{
    CausalOutput, learned_paper_ratio_forward, paper_ratio_forward, repo_bucket_mean_forward,
};

/// Assignment scale and readout profile for the version 1 RACE operator.
#[derive(Clone, Copy)]
pub enum ReferenceReadout<'a> {
    /// Use the fixed scale for the given mode.
    Fixed(RaceMode),
    /// Use `softplus(theta)` with a PaperRatio FP32 `[1]` parameter.
    LearnedPaperRatio(&'a Tensor<1>),
}

/// Compact inclusive summaries committed before the first position of this call.
#[derive(Clone, Copy)]
pub(crate) struct PrefixInput<'a> {
    pub mass: &'a Tensor<3>,
    pub weighted_values: &'a Tensor<4>,
}

#[derive(Clone, Copy)]
struct ReadoutInput<'a> {
    value: &'a Tensor<4>,
    readout: ReferenceReadout<'a>,
    previous: Option<PrefixInput<'a>>,
    workspace: ReadoutWorkspace,
}

#[derive(Clone, Copy)]
enum ReadoutWorkspace {
    Composed,
    #[cfg(feature = "native-cubecl-cpu")]
    CubeclCpuTraining,
    #[cfg(feature = "native-cubecl-cuda")]
    CubeclCudaForward,
    #[cfg(feature = "native-flex")]
    NativeFlex,
    #[cfg(all(feature = "native-flex", feature = "autodiff"))]
    NativeFlexTraining,
}

impl ReferenceReadout<'_> {
    fn mode(self) -> RaceMode {
        match self {
            Self::Fixed(mode) => mode,
            Self::LearnedPaperRatio(_) => RaceMode::PaperRatio,
        }
    }
}

/// Shapes and checked sketch sizes for an admitted reference call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReferenceDimensions {
    /// Common projected tensor shape `[B, H, T, D]`.
    pub qkv: [usize; 4],
    /// Canonical plane tensor shape `[L, P, D]`.
    pub planes: [usize; 3],
    /// Buckets per table, `2^P`.
    pub buckets_per_table: usize,
    /// Flattened buckets across tables, `L * 2^P`.
    pub slots: usize,
    /// Sum of logical FP32 buffer sizes plus the final selection index, when present.
    pub estimated_bytes: usize,
}

/// Why an input cannot be used by the v1 RACE operator.
#[derive(Debug, PartialEq, Eq)]
pub enum ReferenceInputError {
    EmptySequence,
    RankMismatch {
        tensor: &'static str,
        expected: usize,
        actual: usize,
    },
    ZeroDimension {
        tensor: &'static str,
        actual: Shape,
    },
    ShapeMismatch {
        tensor: &'static str,
        expected: Shape,
        actual: Shape,
    },
    DTypeMismatch {
        tensor: &'static str,
        expected: &'static str,
        actual: DType,
    },
    DeviceMismatch {
        tensor: &'static str,
        expected: Box<Device>,
        actual: Box<Device>,
    },
    #[cfg(feature = "native-cubecl-cpu")]
    UnsupportedCubeclCpuDevice {
        tensor: &'static str,
        actual: Box<Device>,
    },
    #[cfg(feature = "native-cubecl-cpu")]
    InvalidCubeclCpuStorage {
        tensor: &'static str,
    },
    #[cfg(feature = "native-cubecl-cuda")]
    UnsupportedCudaDevice {
        tensor: &'static str,
        actual: Box<Device>,
    },
    #[cfg(all(feature = "flex", feature = "native-cubecl-cuda"))]
    CudaDeviceUnavailable {
        index: usize,
        reason: cubecl::device::DeviceUnavailable,
    },
    #[cfg(feature = "native-cubecl-cuda")]
    InvalidCudaStorage {
        tensor: &'static str,
    },
    #[cfg(feature = "native-cubecl-cuda")]
    UnsupportedCudaLaunch {
        streams: u32,
    },
    #[cfg(feature = "native-flex")]
    UnsupportedNativeDevice {
        tensor: &'static str,
        actual: Box<Device>,
    },
    #[cfg(all(feature = "native-flex", feature = "autodiff"))]
    UnsupportedNativeTrainingDevice {
        tensor: &'static str,
        actual: Box<Device>,
    },
    #[cfg(feature = "native-flex")]
    InvalidNativeStorage {
        tensor: &'static str,
    },
    SizeOverflow,
    BudgetExceeded {
        estimated_bytes: usize,
        budget_bytes: usize,
    },
}

impl fmt::Display for ReferenceInputError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptySequence => write!(
                f,
                "RACE full forward requires T > 0. Empty sequences use the prefill no-op."
            ),
            Self::RankMismatch {
                tensor,
                expected,
                actual,
            } => write!(f, "RACE {tensor} has rank {actual}, expected {expected}"),
            Self::ZeroDimension { tensor, actual } => {
                write!(f, "RACE {tensor} has a zero dimension in {actual:?}")
            }
            Self::ShapeMismatch {
                tensor,
                expected,
                actual,
            } => write!(
                f,
                "RACE {tensor} has shape {actual:?}, expected {expected:?}"
            ),
            Self::DTypeMismatch {
                tensor,
                expected,
                actual,
            } => write!(f, "RACE {tensor} has dtype {actual:?}, expected {expected}"),
            Self::DeviceMismatch {
                tensor,
                expected,
                actual,
            } => write!(f, "RACE {tensor} is on {actual:?}, expected {expected:?}"),
            #[cfg(feature = "native-cubecl-cpu")]
            Self::UnsupportedCubeclCpuDevice { tensor, actual } => write!(
                f,
                "RACE CubeCL CPU {tensor} is on {actual:?}, expected unfused CubeCL CPU with gradient checkpointing disabled"
            ),
            #[cfg(feature = "native-cubecl-cpu")]
            Self::InvalidCubeclCpuStorage { tensor } => {
                write!(f, "RACE CubeCL CPU {tensor} has incompatible storage")
            }
            #[cfg(feature = "native-cubecl-cuda")]
            Self::UnsupportedCudaDevice { tensor, actual } => write!(
                f,
                "RACE CUDA {tensor} is on {actual:?}, expected plain unfused CUDA without autodiff"
            ),
            #[cfg(all(feature = "flex", feature = "native-cubecl-cuda"))]
            Self::CudaDeviceUnavailable { index, reason } => {
                write!(f, "RACE CUDA device {index} is unavailable ({reason})")
            }
            #[cfg(feature = "native-cubecl-cuda")]
            Self::InvalidCudaStorage { tensor } => {
                write!(f, "RACE CUDA {tensor} has incompatible storage")
            }
            #[cfg(feature = "native-cubecl-cuda")]
            Self::UnsupportedCudaLaunch { streams } => {
                write!(
                    f,
                    "RACE CUDA cannot launch a one-dimensional grid for {streams} streams"
                )
            }
            #[cfg(feature = "native-flex")]
            Self::UnsupportedNativeDevice { tensor, actual } => write!(
                f,
                "RACE native {tensor} is on {actual:?}, expected Flex without autodiff"
            ),
            #[cfg(all(feature = "native-flex", feature = "autodiff"))]
            Self::UnsupportedNativeTrainingDevice { tensor, actual } => write!(
                f,
                "RACE native training {tensor} is on {actual:?}, expected Flex with default or disabled autodiff"
            ),
            #[cfg(feature = "native-flex")]
            Self::InvalidNativeStorage { tensor } => {
                write!(f, "RACE native {tensor} has incompatible Flex storage")
            }
            Self::SizeOverflow => write!(f, "RACE sketch or reference buffer size overflows"),
            Self::BudgetExceeded {
                estimated_bytes,
                budget_bytes,
            } => write!(
                f,
                "RACE reference estimates {estimated_bytes} bytes, exceeding its {budget_bytes}-byte budget"
            ),
        }
    }
}

impl std::error::Error for ReferenceInputError {}

/// Validate the projected inputs and PaperRatio budget before any reference tensor operations.
///
/// All Q/K/V tensors must share an FP32 `[B, H, T, D]` shape. Planes are FP32 `[L, P, D]`.
/// The optional Boolean validity tensor has shape `[B, T]` and true marks a valid token.
/// Tensor metadata is inspected without reading values, so the caller supplies right padding.
/// All inputs must share the query's physical device, as defined by [`Device`] equality.
///
/// The byte budget includes the logical assignment buffers described by [`projected_assignments`]
/// plus the buffers for masked keys and values, prefix mass and weighted values, the PaperRatio
/// readout, its output context, and the two final summaries with their selection index. The
/// estimate sums logical forward buffers. It excludes existing inputs, Boolean buffers, host
/// and backend temporaries, allocator overhead, and autodiff storage.
pub fn validate_reference_inputs(
    query: &Tensor<4>,
    key: &Tensor<4>,
    value: &Tensor<4>,
    planes: &Tensor<3>,
    validity: Option<&Tensor<2, Bool>>,
    budget_bytes: usize,
) -> Result<ReferenceDimensions, ReferenceInputError> {
    validate_inputs(
        query,
        key,
        Some(ReadoutInput {
            value,
            readout: ReferenceReadout::Fixed(RaceMode::PaperRatio),
            previous: None,
            workspace: ReadoutWorkspace::Composed,
        }),
        planes,
        validity,
        budget_bytes,
    )
}

fn validate_inputs(
    query: &Tensor<4>,
    key: &Tensor<4>,
    readout: Option<ReadoutInput<'_>>,
    planes: &Tensor<3>,
    validity: Option<&Tensor<2, Bool>>,
    budget_bytes: usize,
) -> Result<ReferenceDimensions, ReferenceInputError> {
    let qkv = checked_dims("query", query)?;
    let [batch, heads, tokens, width] = qkv;
    if tokens == 0 {
        return Err(ReferenceInputError::EmptySequence);
    }
    check_nonzero("query", qkv)?;

    let device = query.device();
    check_fp32("query", query.dtype())?;
    for (name, tensor) in [("key", key)]
        .into_iter()
        .chain(readout.map(|input| ("value", input.value)))
    {
        check_shape(name, checked_dims(name, tensor)?, qkv)?;
        check_fp32(name, tensor.dtype())?;
        check_device(name, tensor.device(), &device)?;
    }

    let plane_shape = checked_dims("planes", planes)?;
    let [tables, bits, _] = plane_shape;
    check_nonzero("planes", plane_shape)?;
    check_shape("planes", plane_shape, [tables, bits, width])?;

    check_fp32("planes", planes.dtype())?;
    check_device("planes", planes.device(), &device)?;

    let mode = readout.map(|input| input.readout);
    if let Some(ReferenceReadout::LearnedPaperRatio(theta)) = mode {
        check_shape("theta", checked_dims("theta", theta)?, [1])?;
        check_fp32("theta", theta.dtype())?;
        check_device("theta", theta.device(), &device)?;
    }

    if let Some(mask) = validity {
        check_shape("validity", checked_dims("validity", mask)?, [batch, tokens])?;
        let actual = mask.dtype();
        if !actual.is_bool() {
            return Err(ReferenceInputError::DTypeMismatch {
                tensor: "validity",
                expected: "Boolean",
                actual,
            });
        }
        check_device("validity", mask.device(), &device)?;
    }

    let previous = readout.and_then(|input| input.previous);
    let learned_scale = matches!(mode, Some(ReferenceReadout::LearnedPaperRatio(_)));
    let dimensions = match readout.map(|input| input.workspace) {
        None | Some(ReadoutWorkspace::Composed) => checked_dimensions(
            qkv,
            plane_shape,
            mode.map(ReferenceReadout::mode),
            learned_scale,
            budget_bytes,
            previous.is_some(),
        ),
        #[cfg(feature = "native-cubecl-cpu")]
        Some(ReadoutWorkspace::CubeclCpuTraining) => {
            cubecl_cpu::checked_training_dimensions(qkv, plane_shape, learned_scale, budget_bytes)
        }
        #[cfg(feature = "native-cubecl-cuda")]
        Some(ReadoutWorkspace::CubeclCudaForward) => cubecl_cuda::checked_forward_dimensions(
            qkv,
            plane_shape,
            learned_scale,
            previous.is_some(),
            budget_bytes,
        ),
        #[cfg(feature = "native-flex")]
        Some(ReadoutWorkspace::NativeFlex) => checked_native_dimensions(
            qkv,
            plane_shape,
            learned_scale,
            validity.is_some(),
            previous.is_some(),
            budget_bytes,
        ),
        #[cfg(all(feature = "native-flex", feature = "autodiff"))]
        Some(ReadoutWorkspace::NativeFlexTraining) => checked_native_training_dimensions(
            qkv,
            plane_shape,
            learned_scale,
            validity.is_some(),
            budget_bytes,
        ),
    }?;
    if let Some(previous) = previous {
        let slots = dimensions.slots;
        let mass = previous.mass;
        let weighted = previous.weighted_values;
        check_shape(
            "prefix mass",
            checked_dims("prefix mass", mass)?,
            [batch, heads, slots],
        )?;
        check_fp32("prefix mass", mass.dtype())?;
        check_device("prefix mass", mass.device(), &device)?;
        check_shape(
            "prefix weighted values",
            checked_dims("prefix weighted values", weighted)?,
            [batch, heads, slots, width],
        )?;
        check_fp32("prefix weighted values", weighted.dtype())?;
        check_device("prefix weighted values", weighted.device(), &device)?;
    }
    Ok(dimensions)
}

fn checked_dims<const D: usize, K: Basic>(
    name: &'static str,
    tensor: &Tensor<D, K>,
) -> Result<[usize; D], ReferenceInputError> {
    // Extension wrappers can preserve the element kind while supplying a different rank.
    let actual = tensor.rank();
    if actual != D {
        return Err(ReferenceInputError::RankMismatch {
            tensor: name,
            expected: D,
            actual,
        });
    }
    Ok(tensor.dims())
}

fn check_nonzero<const D: usize>(
    tensor: &'static str,
    dims: [usize; D],
) -> Result<(), ReferenceInputError> {
    if dims.contains(&0) {
        return Err(ReferenceInputError::ZeroDimension {
            tensor,
            actual: Shape::new(dims),
        });
    }
    Ok(())
}

fn check_shape<const D: usize>(
    tensor: &'static str,
    actual: [usize; D],
    expected: [usize; D],
) -> Result<(), ReferenceInputError> {
    if actual != expected {
        return Err(ReferenceInputError::ShapeMismatch {
            tensor,
            expected: Shape::new(expected),
            actual: Shape::new(actual),
        });
    }
    Ok(())
}

fn check_fp32(tensor: &'static str, actual: DType) -> Result<(), ReferenceInputError> {
    if actual != DType::F32 {
        return Err(ReferenceInputError::DTypeMismatch {
            tensor,
            expected: "FP32",
            actual,
        });
    }
    Ok(())
}

fn check_device(
    tensor: &'static str,
    actual: Device,
    expected: &Device,
) -> Result<(), ReferenceInputError> {
    if &actual != expected {
        return Err(ReferenceInputError::DeviceMismatch {
            tensor,
            expected: Box::new(expected.clone()),
            actual: Box::new(actual),
        });
    }
    Ok(())
}

/// Check allocation estimates for already validated nonzero projected and plane shapes.
pub(crate) fn checked_reference_dimensions(
    qkv: [usize; 4],
    planes: [usize; 3],
    mode: Option<RaceMode>,
    learned_scale: bool,
    budget_bytes: usize,
) -> Result<ReferenceDimensions, ReferenceInputError> {
    checked_dimensions(qkv, planes, mode, learned_scale, budget_bytes, false)
}

/// Check the additional logical buffers for broadcasting the committed prefix into a chunk.
#[cfg(feature = "flex")]
pub(crate) fn checked_append_dimensions(
    qkv: [usize; 4],
    planes: [usize; 3],
    mode: RaceMode,
    learned_scale: bool,
    budget_bytes: usize,
) -> Result<ReferenceDimensions, ReferenceInputError> {
    checked_dimensions(qkv, planes, Some(mode), learned_scale, budget_bytes, true)
}

fn checked_dimensions(
    qkv: [usize; 4],
    planes: [usize; 3],
    mode: Option<RaceMode>,
    learned_scale: bool,
    budget_bytes: usize,
    carries_prefix: bool,
) -> Result<ReferenceDimensions, ReferenceInputError> {
    let [batch, heads, tokens, width] = qkv;
    let [tables, bits, _] = planes;
    let buckets_per_table = u32::try_from(bits)
        .ok()
        .and_then(|shift| 1usize.checked_shl(shift))
        .ok_or(ReferenceInputError::SizeOverflow)?;
    let slots = checked_product([tables, buckets_per_table])?;
    let token_heads = checked_product([batch, heads, tokens])?;
    let plane_columns = checked_product([tables, bits])?;

    let assignment_buffers = [
        // Corners and packed planes.
        checked_product([bits, buckets_per_table])?,
        checked_product([width, plane_columns])?,
        // Per Q/K: sanitized, absolute, scaled, squared, normalized, zero-selected, packed rows.
        checked_product([14, token_heads, width])?,
        // Per Q/K: max magnitude, safe magnitude, squared norm, safe squared norm, norm.
        checked_product([10, token_heads])?,
        // Per Q/K: projections, tanh values, scaled values, corner logits, probabilities.
        checked_product([6, token_heads, plane_columns])?,
        checked_product([4, token_heads, slots])?,
    ];
    let (readout_buffers, index_bytes) = if let Some(mode) = mode {
        let (expanded_values, context_buffers, denominator_rows) = match mode {
            // K×V, U, and q×U. Masked V, numerator, ratio, and selected context.
            // The denominator has raw, masked, and safe variants.
            RaceMode::PaperRatio => (3, 4, 3),
            // K×V, U, bucket means, and weighted means. Masked V, summed and selected context.
            // The epsilon-adjusted mass is per slot, counted below.
            RaceMode::RepoBucketMean => (4, 3, 0),
        };
        (
            [
                // Masked K, prefix A, and q×A (Paper) or A+eps (Repo).
                checked_product([3, token_heads, slots])?,
                checked_product([expanded_values, token_heads, slots, width])?,
                checked_product([context_buffers, token_heads, width])?,
                checked_product([denominator_rows, token_heads])?,
                // Materialized final mass and weighted values.
                checked_product([batch, heads, slots])?,
                checked_product([batch, heads, slots, width])?,
            ],
            DType::I64.size(),
        )
    } else {
        ([0; 6], 0)
    };
    let carried_buffers = if carries_prefix {
        // One mass and one weighted-values result. Compact input summaries and
        // their singleton-time views are not allocated by the addition.
        [
            checked_product([token_heads, slots])?,
            checked_product([token_heads, slots, width])?,
        ]
    } else {
        [0; 2]
    };
    // Softplus produces six scalar FP32 buffers: scale, cap, exp, log1p, divide, select.
    let beta_buffers = if learned_scale { 6 } else { 0 };
    let estimated_bytes = assignment_buffers
        .into_iter()
        .chain(readout_buffers)
        .chain(carried_buffers)
        .chain([beta_buffers])
        .try_fold(0usize, usize::checked_add)
        .and_then(|elements| elements.checked_mul(DType::F32.size()))
        .and_then(|bytes| bytes.checked_add(index_bytes))
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or(ReferenceInputError::SizeOverflow)?;
    if estimated_bytes > budget_bytes {
        return Err(ReferenceInputError::BudgetExceeded {
            estimated_bytes,
            budget_bytes,
        });
    }

    Ok(ReferenceDimensions {
        qkv,
        planes,
        buckets_per_table,
        slots,
        estimated_bytes,
    })
}

#[cfg(feature = "native-flex")]
pub(crate) fn checked_native_dimensions(
    qkv: [usize; 4],
    planes: [usize; 3],
    learned_scale: bool,
    masked: bool,
    carries_prefix: bool,
    budget_bytes: usize,
) -> Result<ReferenceDimensions, ReferenceInputError> {
    let mut dims = checked_dimensions(qkv, planes, None, learned_scale, usize::MAX, false)?;
    let [batch, heads, tokens, width] = qkv;
    let slots = dims.slots;
    let summaries = 1 + usize::from(carries_prefix);
    let readout_elements = [
        // Worst-case contiguous copies of both assignments and the value, plus the context.
        checked_product([2, batch, heads, tokens, slots])?,
        checked_product([2, batch, heads, tokens, width])?,
        // Compact output states also serve as working storage. A strided carry can need a copy.
        checked_product([summaries, batch, heads, slots])?,
        checked_product([summaries, batch, heads, slots, width])?,
    ];
    let mask_bytes = checked_product([usize::from(masked), batch, tokens])?;
    dims.estimated_bytes = readout_elements
        .into_iter()
        .try_fold(0usize, usize::checked_add)
        .and_then(|elements| elements.checked_mul(DType::F32.size()))
        .and_then(|bytes| bytes.checked_add(mask_bytes))
        .and_then(|bytes| bytes.checked_add(dims.estimated_bytes))
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or(ReferenceInputError::SizeOverflow)?;
    if dims.estimated_bytes > budget_bytes {
        return Err(ReferenceInputError::BudgetExceeded {
            estimated_bytes: dims.estimated_bytes,
            budget_bytes,
        });
    }
    Ok(dims)
}

#[cfg(all(feature = "native-flex", feature = "autodiff"))]
pub(crate) fn checked_native_training_dimensions(
    qkv: [usize; 4],
    planes: [usize; 3],
    learned_scale: bool,
    masked: bool,
    budget_bytes: usize,
) -> Result<ReferenceDimensions, ReferenceInputError> {
    let mut dims = checked_dimensions(qkv, planes, None, learned_scale, usize::MAX, false)?;
    let readout_bytes = native_flex_backward::training_readout_bytes(&dims, masked)?;
    dims.estimated_bytes = dims
        .estimated_bytes
        .checked_add(readout_bytes)
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or(ReferenceInputError::SizeOverflow)?;
    if dims.estimated_bytes > budget_bytes {
        return Err(ReferenceInputError::BudgetExceeded {
            estimated_bytes: dims.estimated_bytes,
            budget_bytes,
        });
    }
    Ok(dims)
}

fn checked_product<const N: usize>(sizes: [usize; N]) -> Result<usize, ReferenceInputError> {
    sizes
        .into_iter()
        .try_fold(1usize, usize::checked_mul)
        .ok_or(ReferenceInputError::SizeOverflow)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_sketch_and_buffer_overflow_without_allocating_tensors() {
        let shapes = [
            ([1; 4], [1, usize::BITS as usize, 1]),
            ([1; 4], [usize::MAX, 1, 1]),
            ([usize::MAX, 2, 1, 1], [1, 1, 1]),
            ([1, 1, usize::MAX / 100, 1], [1, 1, 1]),
        ];
        for (qkv, planes) in shapes {
            assert_eq!(
                checked_reference_dimensions(
                    qkv,
                    planes,
                    Some(RaceMode::PaperRatio),
                    false,
                    usize::MAX
                ),
                Err(ReferenceInputError::SizeOverflow)
            );
        }
    }

    #[cfg(feature = "flex")]
    mod flex {
        use super::*;
        use burn::tensor::FloatDType;

        const QKV: [usize; 4] = [2, 3, 4, 8];
        const PLANES: [usize; 3] = [2, 3, 8];

        #[test]
        fn validates_fp32_inputs_with_and_without_a_mask_and_enforces_the_budget() {
            let device = Device::flex();
            let qkv = Tensor::zeros(QKV, &device);
            let planes = Tensor::zeros(PLANES, &device);
            let validity = Tensor::from_data([[true, true, true, false], [true; 4]], &device);
            let estimated_bytes = 69_896;
            for mask in [None, Some(&validity)] {
                let dimensions =
                    validate_reference_inputs(&qkv, &qkv, &qkv, &planes, mask, estimated_bytes);
                assert_eq!(
                    dimensions,
                    Ok(ReferenceDimensions {
                        qkv: QKV,
                        planes: PLANES,
                        buckets_per_table: 8,
                        slots: 16,
                        estimated_bytes,
                    })
                );
            }

            assert_eq!(
                validate_reference_inputs(
                    &qkv,
                    &qkv,
                    &qkv,
                    &planes,
                    Some(&validity),
                    estimated_bytes - 1
                ),
                Err(ReferenceInputError::BudgetExceeded {
                    estimated_bytes,
                    budget_bytes: estimated_bytes - 1,
                })
            );
        }

        #[test]
        fn rejects_incompatible_heads_widths_and_mask_shape() {
            let device = Device::flex();
            let qkv = Tensor::zeros(QKV, &device);
            let planes = Tensor::zeros(PLANES, &device);
            let key = Tensor::zeros([2, 1, 4, 8], &device);
            let value = Tensor::zeros([2, 3, 4, 7], &device);
            let wrong_planes = Tensor::zeros([2, 3, 7], &device);
            let wrong_mask = Tensor::from_data([[true; 4]], &device);
            for (tensor, result) in [
                (
                    "key",
                    validate_reference_inputs(&qkv, &key, &qkv, &planes, None, usize::MAX),
                ),
                (
                    "value",
                    validate_reference_inputs(&qkv, &qkv, &value, &planes, None, usize::MAX),
                ),
                (
                    "planes",
                    validate_reference_inputs(&qkv, &qkv, &qkv, &wrong_planes, None, usize::MAX),
                ),
                (
                    "validity",
                    validate_reference_inputs(
                        &qkv,
                        &qkv,
                        &qkv,
                        &planes,
                        Some(&wrong_mask),
                        usize::MAX,
                    ),
                ),
            ] {
                assert!(
                    matches!(result, Err(ReferenceInputError::ShapeMismatch { tensor: bad, .. }) if bad == tensor)
                );
            }
        }

        #[test]
        fn rejects_malformed_actual_ranks_from_extension_wrappers() {
            let device = Device::flex();
            let qkv = Tensor::zeros(QKV, &device);
            let planes = Tensor::zeros(PLANES, &device);
            let rank_three =
                Tensor::<4>::from_bridge(Tensor::<3>::zeros([2, 3, 4], &device).into_bridge());
            let rank_five = Tensor::<4>::from_bridge(
                Tensor::<5>::zeros([2, 3, 4, 8, 1], &device).into_bridge(),
            );
            let wrong_planes =
                Tensor::<3>::from_bridge(Tensor::<2>::zeros([2, 3], &device).into_bridge());
            let wrong_mask = Tensor::<2, Bool>::from_bridge(
                Tensor::<1, Bool>::from_data([true, false], &device).into_bridge(),
            );

            for (tensor, expected, actual, result) in [
                (
                    "query",
                    4,
                    3,
                    validate_reference_inputs(&rank_three, &qkv, &qkv, &planes, None, usize::MAX),
                ),
                (
                    "key",
                    4,
                    5,
                    validate_reference_inputs(&qkv, &rank_five, &qkv, &planes, None, usize::MAX),
                ),
                (
                    "value",
                    4,
                    3,
                    validate_reference_inputs(&qkv, &qkv, &rank_three, &planes, None, usize::MAX),
                ),
                (
                    "planes",
                    3,
                    2,
                    validate_reference_inputs(&qkv, &qkv, &qkv, &wrong_planes, None, usize::MAX),
                ),
                (
                    "validity",
                    2,
                    1,
                    validate_reference_inputs(
                        &qkv,
                        &qkv,
                        &qkv,
                        &planes,
                        Some(&wrong_mask),
                        usize::MAX,
                    ),
                ),
            ] {
                assert_eq!(
                    result,
                    Err(ReferenceInputError::RankMismatch {
                        tensor,
                        expected,
                        actual
                    })
                );
            }
        }

        #[test]
        fn rejects_non_fp32_qkv_and_planes() {
            let device = Device::flex();
            let qkv = Tensor::<4>::zeros(QKV, &device);
            let planes = Tensor::<3>::zeros(PLANES, &device);
            let wide_qkv = qkv.clone().cast(FloatDType::F64);
            let wide_planes = planes.clone().cast(FloatDType::F64);
            for (tensor, result) in [
                (
                    "query",
                    validate_reference_inputs(&wide_qkv, &qkv, &qkv, &planes, None, usize::MAX),
                ),
                (
                    "key",
                    validate_reference_inputs(&qkv, &wide_qkv, &qkv, &planes, None, usize::MAX),
                ),
                (
                    "value",
                    validate_reference_inputs(&qkv, &qkv, &wide_qkv, &planes, None, usize::MAX),
                ),
                (
                    "planes",
                    validate_reference_inputs(&qkv, &qkv, &qkv, &wide_planes, None, usize::MAX),
                ),
            ] {
                assert_eq!(
                    result,
                    Err(ReferenceInputError::DTypeMismatch {
                        tensor,
                        expected: "FP32",
                        actual: DType::F64,
                    })
                );
            }
        }

        #[test]
        fn rejects_empty_full_forward_and_zero_head_or_sketch_dimensions() {
            let device = Device::flex();
            let planes = Tensor::zeros(PLANES, &device);
            let empty = Tensor::empty([2, 3, 0, 8], &device);
            let no_heads = Tensor::empty([2, 0, 4, 8], &device);
            let qkv = Tensor::zeros(QKV, &device);
            let no_planes = Tensor::empty([2, 0, 8], &device);
            assert_eq!(
                validate_reference_inputs(&empty, &empty, &empty, &planes, None, usize::MAX),
                Err(ReferenceInputError::EmptySequence)
            );
            assert!(matches!(
                validate_reference_inputs(
                    &no_heads,
                    &no_heads,
                    &no_heads,
                    &planes,
                    None,
                    usize::MAX
                ),
                Err(ReferenceInputError::ZeroDimension {
                    tensor: "query",
                    ..
                })
            ));
            assert!(matches!(
                validate_reference_inputs(&qkv, &qkv, &qkv, &no_planes, None, usize::MAX),
                Err(ReferenceInputError::ZeroDimension {
                    tensor: "planes",
                    ..
                })
            ));
        }
    }
}
