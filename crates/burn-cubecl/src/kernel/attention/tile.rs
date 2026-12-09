//! Attention's forward pass through cubek's autotune over its tile-DSL routines
//! ([`launch_tuned`]), for the attentions [`forward_serves`] admits.

use core::num::NonZeroUsize;

use super::{kept_arrivals, kept_lengths};
use crate::{
    CubeBackend,
    kernel::cast,
    ops::{expand, swap_dims},
    tensor::CubeTensor,
};
use burn_backend::ops::{AttentionCache, AttentionModuleOptions, CausalAlignment};
use burn_backend::{DType, Shape, cubecl::dtype_to_storage_type};
use cubecl::features::TypeUsage;
use cubek::attention::kernels::select::problem::QueryPositions;
use cubek::attention::kernels::tune::{AttentionTuneInputs, launch_tuned};
use cubek::attention::kernels::{
    AttentionScoring, AttentionTensors, AttentionVisibility, QueryPlacement, ScoreScale,
};
use cubek::std::autotune::GroupPriority;

/// Whether the tile routines take `query`, `key` and `value` as operands: one element, which they
/// are verified on and the device runs, and query heads that split evenly over the key heads.
pub(crate) fn routines_take(query: &CubeTensor, key: &CubeTensor, value: &CubeTensor) -> bool {
    let (q_shape, k_shape) = (query.meta.shape(), key.meta.shape());
    let element = dtype_to_storage_type(query.dtype);
    let elements = key.dtype == query.dtype
        && value.dtype == query.dtype
        && AttentionTensors::VERIFIED.contains(&element)
        && query
            .client
            .properties()
            .type_usage(element)
            .is_superset(TypeUsage::Arithmetic | TypeUsage::Buffer);
    let grouped = k_shape[1] != 0 && q_shape[1].is_multiple_of(k_shape[1]);
    elements && grouped
}

/// How `options` score an attention whose query heads are `head_dim` wide: the keys a query sees,
/// placed by their window and causal alignment, and the scale, standard where they give none.
pub(crate) fn scoring(options: &AttentionModuleOptions, head_dim: usize) -> AttentionScoring {
    AttentionScoring {
        visibility: visibility(options),
        scale: match options.scale {
            Some(scale) => ScoreScale::Custom(scale as f32),
            None => ScoreScale::standard(head_dim),
        },
    }
}

/// Which keys `options` let a query see. A window is bottom-right aligned and owns both edges,
/// while a causal edge without one sits where [`causal_alignment`](AttentionModuleOptions::causal_alignment)
/// places it.
pub(crate) fn visibility(options: &AttentionModuleOptions) -> AttentionVisibility {
    match options.sliding_window {
        Some(window) => AttentionVisibility::Windowed {
            window: NonZeroUsize::new(window as usize)
                .expect("attention sliding_window must be at least one key"),
            queries: QueryPlacement::Last,
        },
        None => AttentionVisibility::new(
            options.is_causal,
            None,
            match options.causal_alignment {
                CausalAlignment::BottomRight => QueryPlacement::Last,
                CausalAlignment::TopLeft => QueryPlacement::First,
            },
        ),
    }
}

/// Whether the tile routines can state `options`' visibility as one query placement: a window is
/// always bottom-right aligned, so a top-left causal edge over different query and key lengths
/// would need both edges at once, which a single placement cannot express.
pub(crate) fn visibility_serves(
    options: &AttentionModuleOptions,
    seq_q: usize,
    seq_k: usize,
) -> bool {
    options.sliding_window.is_none()
        || !options.is_causal
        || options.causal_alignment == CausalAlignment::BottomRight
        || seq_q == seq_k
}

/// Whether the tile routines serve the forward pass of an attention of `query` against `key` and
/// `value` with `options`: operands they [take](routines_take), no additive bias and no softcap.
/// A mask, a custom scale, a causal mask anchored at either corner and a sliding window they read,
/// except a top-left causal edge combined with a window over different query and key lengths, and
/// a mask over a key/value cache (`masked_cache`).
pub fn forward_serves(
    query: &CubeTensor,
    key: &CubeTensor,
    value: &CubeTensor,
    has_bias: bool,
    masked_cache: bool,
    options: &AttentionModuleOptions,
) -> bool {
    routines_take(query, key, value)
        && !has_bias
        && !masked_cache
        && options.softcap.is_none()
        && visibility_serves(options, query.meta.shape()[2], key.meta.shape()[2])
}

/// Executes attention through cubek's autotune over its tile-DSL routines, over a key/value
/// `cache` when one is given. Without one, every position of `key` and `value` is attended; with
/// one, each sequence attends its first `lengths[b]` positions, a single query among the routines
/// that serve one, counting in at counters kept for its device and stream.
///
/// `Some` of the output where the routines launch; `None` where they decline what
/// [`forward_serves`] admitted — `serves` re-implements cubek's admission, so a drift between
/// them, today or after a cubek bump, is a `None` the caller serves decomposed rather than a
/// panic mid-dispatch. Debug builds still panic on the drift.
pub fn attention_autotune(
    query: CubeTensor,
    key: CubeTensor,
    value: CubeTensor,
    mask: Option<CubeTensor>,
    cache: Option<AttentionCache<CubeBackend>>,
    options: AttentionModuleOptions,
) -> Option<CubeTensor> {
    // What forward_serves declines outright the routines decline too.
    if options.softcap.is_some() || (mask.is_some() && cache.is_some()) {
        return None;
    }
    let (client, device, dtype) = (query.client.clone(), query.device.clone(), query.dtype);
    let [batch, heads, seq_q, head_dim] = query.meta.shape().dims::<4>();
    let seq_kv = key.meta.shape()[2];
    let positions = QueryPositions::of(seq_q);
    let scoring = scoring(&options, head_dim);
    let (query, key, value) = (query.plain(), key.plain(), value.plain());
    let inputs = match cache {
        Some(AttentionCache { lengths, pages }) => {
            let arrivals = matches!(positions, QueryPositions::One)
                .then(|| kept_arrivals(&client, &device, batch * heads));
            match AttentionTuneInputs::new(
                &client,
                query,
                key,
                value,
                pages.map(|pages| u32s(pages).plain()),
                u32s(lengths).plain(),
                arrivals.map(CubeTensor::plain),
                scoring,
            ) {
                Ok(inputs) => inputs,
                Err(why) => return declined(why),
            }
        }
        None => {
            let lengths = kept_lengths(&client, &device, batch, seq_kv as u32);
            match AttentionTuneInputs::new(
                &client,
                query,
                key,
                value,
                None,
                lengths.plain(),
                None,
                scoring,
            ) {
                // burn's key and value are the call's own, every position attended: the
                // autotune key holds their extent rather than standing for a cache's.
                Ok(inputs) => inputs.attending_every_position(),
                Err(why) => return declined(why),
            }
        }
    };
    // A mask broadcast over the batch or the heads is read at stride zero there, never copied.
    let inputs = match mask {
        Some(mask) => {
            let scores = Shape::new([batch, heads, seq_q, seq_kv]);
            inputs.with_mask(expand(mask, scores).plain())
        }
        None => inputs,
    };
    let out = launch_tuned(positions, &device, inputs, GroupPriority::DEFAULT);
    // The routines write `[b, q, h, dv]`, a token's heads adjacent; burn's attention is
    // `[b, h, q, dv]`, viewed without a copy.
    let out = CubeTensor::new(client, out.handle, *out.metadata, device, dtype);
    Some(swap_dims(out, 1, 2))
}

/// `tensor` as `u32` for the routines' counters: itself when it already is one — the cast of a
/// `u32` buffer only launches a copy kernel.
fn u32s(tensor: CubeTensor) -> CubeTensor {
    match tensor.dtype {
        DType::U32 => tensor,
        _ => cast(tensor, DType::U32),
    }
}

/// A `None` for `why`, cubek's refusal of a call [`forward_serves`] admitted — predicate drift,
/// loud in a debug build, fallen back on in a release one.
fn declined<T>(why: cubecl::tile::launch::Refusal) -> Option<T> {
    debug_assert!(
        false,
        "forward_serves admitted what cubek declined: {why:?}"
    );
    let _ = why;
    None
}

#[cfg(all(
    test,
    any(
        feature = "wgpu",
        feature = "metal",
        feature = "cpu",
        feature = "cuda",
        feature = "hip"
    )
))]
mod tests {
    use super::*;

    use crate::kernel::attention::{AttentionStrategy, attention};
    use crate::kernel::comparison::greater_elem;
    use crate::ops::{from_data, into_data_sync};
    use crate::{CubeBackend, CubeDevice};
    use burn_backend::ops::attention::{attention_fallback, attention_fallback_over_cache};
    use burn_backend::{BoolStore, DType, Shape, TensorData, Tolerance};
    use cubecl::prelude::InputScalar;

    /// `queries` positions of `heads` over `keys` of `kv_heads`, `dim` wide, f32 noise.
    fn operands(
        device: &CubeDevice,
        [batch, heads, queries, keys, kv_heads, dim]: [usize; 6],
    ) -> (CubeTensor, CubeTensor, CubeTensor) {
        let tensor = |shape: [usize; 4]| {
            let n = shape.iter().product::<usize>();
            from_data(
                TensorData::new(
                    (0..n)
                        .map(|i| i as f32 % 17.0 * 0.05 - 0.4)
                        .collect::<Vec<_>>(),
                    Shape::new(shape),
                ),
                device,
            )
        };
        (
            tensor([batch, heads, queries, dim]),
            tensor([batch, kv_heads, keys, dim]),
            tensor([batch, kv_heads, keys, dim]),
        )
    }

    /// The decomposed attention of the same operands: what a fallback must equal.
    fn composed(
        query: &CubeTensor,
        key: &CubeTensor,
        value: &CubeTensor,
        options: AttentionModuleOptions,
    ) -> CubeTensor {
        attention_fallback::<CubeBackend>(
            query.clone(),
            key.clone(),
            value.clone(),
            None,
            None,
            options,
        )
    }

    /// A serves-admitted attention launches through the tile routines and matches the
    /// decomposed path — the fused path exercised on this host's runtime.
    #[test]
    fn attention_autotune_serves_and_matches_the_fallback() {
        let device = CubeDevice::default();
        let (query, key, value) = operands(&device, [1, 2, 4, 4, 1, 8]);
        let options = AttentionModuleOptions {
            is_causal: true,
            ..Default::default()
        };
        let out = attention_autotune(
            query.clone(),
            key.clone(),
            value.clone(),
            None,
            None,
            options,
        )
        .expect("a GQA, causal, unmasked attention is served");
        into_data_sync(out).assert_approx_eq::<f32>(
            &into_data_sync(composed(&query, &key, &value, options)),
            Tolerance::rel_abs(1e-4, 1e-4),
        );
    }

    /// A softcap `forward_serves` never admits returns `None` rather than panicking.
    #[test]
    fn attention_autotune_declines_a_softcap() {
        let device = CubeDevice::default();
        let (query, key, value) = operands(&device, [1, 1, 2, 2, 1, 4]);
        let options = AttentionModuleOptions {
            softcap: Some(2.0),
            ..Default::default()
        };
        assert!(attention_autotune(query, key, value, None, None, options).is_none());
    }

    /// A mask over a cache `forward_serves` never admits returns `None` rather than panicking.
    #[test]
    fn attention_autotune_declines_a_masked_cache() {
        let device = CubeDevice::default();
        let (query, key, value) = operands(&device, [1, 1, 1, 4, 1, 4]);
        let mask = greater_elem(
            from_data(
                TensorData::new(vec![1.0f32; 4], Shape::new([1, 1, 1, 4])),
                &device,
            ),
            InputScalar::new(0.0, dtype_to_storage_type(DType::F32)),
            DType::Bool(BoolStore::U8),
        );
        let cache = AttentionCache {
            lengths: from_data(TensorData::new(vec![4i32], Shape::new([1])), &device),
            pages: None,
        };
        let out = attention_autotune(
            query,
            key,
            value,
            Some(mask),
            Some(cache),
            Default::default(),
        );
        assert!(out.is_none());
    }

    /// `forward_serves` admits exactly what the routines take: over a matrix of shapes, dtypes,
    /// masks, caches and options, `attention()` — the dispatch every caller goes through —
    /// returns the decomposed attention's output without a panic whatever `serves` answered,
    /// and where `serves` admits, `attention_autotune` returns `Some` of a real launch. A `None`
    /// there would mean drift between the predicate and cubek's own admission — the dispatch
    /// panic the Option contract replaced.
    #[test]
    fn forward_serves_tracks_autotune_admission() {
        let device = CubeDevice::default();
        let base = AttentionModuleOptions::default();
        // (heads, kv_heads, queries, keys, mask, bias, cache, options) → forward_serves's answer.
        type Spec = (
            usize,
            usize,
            usize,
            usize,
            bool,
            bool,
            bool,
            AttentionModuleOptions,
        );
        let cases: [(Spec, bool); 13] = [
            ((2, 1, 4, 4, false, false, false, base), true),
            ((2, 2, 4, 4, false, false, false, base), true),
            ((2, 1, 4, 4, true, false, false, base), true), // a mask is read
            ((2, 1, 4, 4, false, true, false, base), false), // an additive bias
            ((2, 1, 1, 4, true, false, true, base), false), // a mask over a cache
            ((2, 1, 1, 4, false, false, true, base), true), // decode over a cache
            (
                (
                    2,
                    1,
                    4,
                    4,
                    false,
                    false,
                    false,
                    AttentionModuleOptions {
                        is_causal: true,
                        ..base
                    },
                ),
                true,
            ),
            (
                (
                    2,
                    1,
                    4,
                    6,
                    false,
                    false,
                    false,
                    AttentionModuleOptions {
                        is_causal: true,
                        sliding_window: Some(3),
                        causal_alignment: CausalAlignment::TopLeft,
                        ..base
                    },
                ),
                false, // window + top-left causal over q != s
            ),
            (
                (
                    2,
                    1,
                    6,
                    6,
                    false,
                    false,
                    false,
                    AttentionModuleOptions {
                        is_causal: true,
                        sliding_window: Some(3),
                        causal_alignment: CausalAlignment::TopLeft,
                        ..base
                    },
                ),
                true, // same over q == s
            ),
            (
                (
                    2,
                    1,
                    4,
                    4,
                    false,
                    false,
                    false,
                    AttentionModuleOptions {
                        sliding_window: Some(2),
                        ..base
                    },
                ),
                true,
            ),
            (
                (
                    2,
                    1,
                    4,
                    4,
                    false,
                    false,
                    false,
                    AttentionModuleOptions {
                        scale: Some(0.5),
                        ..base
                    },
                ),
                true,
            ),
            (
                (
                    2,
                    1,
                    4,
                    4,
                    false,
                    false,
                    false,
                    AttentionModuleOptions {
                        softcap: Some(2.0),
                        ..base
                    },
                ),
                false,
            ),
            (
                (
                    2,
                    1,
                    4,
                    4,
                    false,
                    false,
                    false,
                    AttentionModuleOptions {
                        softcap: Some(1.0),
                        is_causal: true,
                        ..base
                    },
                ),
                false,
            ),
        ];
        for ((heads, kv_heads, queries, keys, masked, biased, cached, options), served) in cases {
            let (query, key, value) = operands(&device, [1, heads, queries, keys, kv_heads, 4]);
            // A mask as burn's call sites make one: `Bool(U8)` — `Bool(Native)` is not a
            // storage element any cubecl runtime supports.
            let mask = masked.then(|| {
                greater_elem(
                    from_data(
                        TensorData::new(
                            vec![1.0f32; heads * queries * keys],
                            Shape::new([1, heads, queries, keys]),
                        ),
                        &device,
                    ),
                    InputScalar::new(0.0, dtype_to_storage_type(DType::F32)),
                    DType::Bool(BoolStore::U8),
                )
            });
            let bias = biased.then(|| {
                from_data(
                    TensorData::new(
                        vec![0.01f32; heads * queries * keys],
                        Shape::new([1, heads, queries, keys]),
                    ),
                    &device,
                )
            });
            let cache = cached.then(|| AttentionCache {
                lengths: from_data(TensorData::new(vec![keys as i32], Shape::new([1])), &device),
                pages: None,
            });
            let admits = forward_serves(&query, &key, &value, biased, masked && cached, &options);
            assert_eq!(admits, served, "case {heads}x{kv_heads} q{queries} k{keys}");
            let expected = match &cache {
                Some(cache) => attention_fallback_over_cache::<CubeBackend>(
                    query.clone(),
                    key.clone(),
                    value.clone(),
                    mask.clone(),
                    bias.clone(),
                    cache.clone(),
                    options,
                ),
                None => attention_fallback::<CubeBackend>(
                    query.clone(),
                    key.clone(),
                    value.clone(),
                    mask.clone(),
                    bias.clone(),
                    options,
                ),
            };
            let dispatched = attention(
                query.clone(),
                key.clone(),
                value.clone(),
                mask.clone(),
                bias,
                cache.clone(),
                options,
                AttentionStrategy::Autotune,
            );
            into_data_sync(dispatched)
                .assert_approx_eq::<f32>(&into_data_sync(expected), Tolerance::rel_abs(1e-4, 1e-4));
            if admits {
                assert!(
                    attention_autotune(query, key, value, mask, cache, options).is_some(),
                    "case {heads}x{kv_heads} q{queries} k{keys}"
                );
            }
        }
        // An uneven head group and an element the routines do not take refuse before cubek —
        // the group also fails the API's own check, so it is asserted, not dispatched.
        let (q3, k2, v2) = operands(&device, [1, 3, 4, 4, 2, 4]);
        assert!(!forward_serves(&q3, &k2, &v2, false, false, &base));
        // f64 is refused before cubek — and the decomposed path's own matmul autotune
        // declines it too, so it is asserted, not dispatched.
        let wide = from_data(
            TensorData::new(vec![0.0f64; 8], Shape::new([1, 1, 2, 4])),
            &device,
        );
        assert!(!forward_serves(&wide, &wide, &wide, false, false, &base));
    }

    /// A grouped-head attention over a single decode position counts in at the kept counters
    /// and matches the decomposed path.
    #[test]
    fn attention_autotune_decodes_over_a_cache() {
        let device = CubeDevice::default();
        let (query, key, value) = operands(&device, [1, 2, 1, 6, 1, 4]);
        let cache = AttentionCache {
            lengths: from_data(TensorData::new(vec![6i32], Shape::new([1])), &device),
            pages: None,
        };
        let out = attention_autotune(
            query.clone(),
            key.clone(),
            value.clone(),
            None,
            Some(cache),
            Default::default(),
        )
        .expect("a decode over a cache is served");
        into_data_sync(out).assert_approx_eq::<f32>(
            &into_data_sync(composed(&query, &key, &value, Default::default())),
            Tolerance::rel_abs(1e-4, 1e-4),
        );
    }
}
