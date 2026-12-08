#[cfg(feature = "autotune")]
use super::{attention_autotune, forward_serves};
use crate::{CubeBackend, tensor::CubeTensor};
use burn_backend::ops::{
    AttentionCache, AttentionModuleOptions,
    attention::{attention_fallback, attention_fallback_over_cache},
};

#[cfg(not(feature = "autotune"))]
static FALLBACK_NOTED: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

/// Without the `autotune` feature the tile routines are not compiled and every attention runs
/// the decomposed path — the speedup is silently lost, so the first call says so once.
#[cfg(not(feature = "autotune"))]
fn note_permanent_fallback() {
    if !FALLBACK_NOTED.swap(true, core::sync::atomic::Ordering::Relaxed) {
        log::warn!(
            "attention runs the decomposed fallback: the `autotune` feature is off, \
             so the tile routines are not compiled"
        );
    }
}

#[derive(Debug)]
/// Strategy used to select which attention implementation to run.
pub enum AttentionStrategy {
    /// Separate kernels: the scores materialized, then the softmax, then the product with the
    /// values.
    Fallback,

    /// cubek's tile-DSL routine measured fastest for the attention on this device, where the
    /// routines serve it ([`forward_serves`]), and the fallback otherwise.
    #[cfg(feature = "autotune")]
    Autotune,
}

impl Default for AttentionStrategy {
    fn default() -> Self {
        // if autotune is enabled, default to autotune
        #[cfg(feature = "autotune")]
        return AttentionStrategy::Autotune;

        // if autotune is disabled, default to fallback to make sure it runs
        #[cfg(not(feature = "autotune"))]
        AttentionStrategy::Fallback
    }
}

/// Launch an attention kernel with given strategy, over a key/value `cache` when one is given.
#[allow(clippy::too_many_arguments)]
pub fn attention(
    query: CubeTensor,
    key: CubeTensor,
    value: CubeTensor,
    mask: Option<CubeTensor>,
    attn_bias: Option<CubeTensor>,
    cache: Option<AttentionCache<CubeBackend>>,
    options: AttentionModuleOptions,
    strategy: AttentionStrategy,
) -> CubeTensor {
    match strategy {
        #[cfg(feature = "autotune")]
        AttentionStrategy::Autotune
            if forward_serves(
                &query,
                &key,
                &value,
                attn_bias.is_some(),
                mask.is_some() && cache.is_some(),
                &options,
            ) =>
        {
            match attention_autotune(
                query.clone(),
                key.clone(),
                value.clone(),
                mask.clone(),
                cache.clone(),
                options,
            ) {
                Some(out) => out,
                // cubek declined what `forward_serves` admitted — predicate drift, which the
                // decomposed attention serves rather than a panic mid-dispatch.
                None => decomposed(query, key, value, mask, attn_bias, cache, options),
            }
        }
        _ => {
            #[cfg(not(feature = "autotune"))]
            note_permanent_fallback();
            decomposed(query, key, value, mask, attn_bias, cache, options)
        }
    }
}

/// Attention's decomposed path: the fallback kernels, over `cache` when one is given.
#[allow(clippy::too_many_arguments)]
fn decomposed(
    query: CubeTensor,
    key: CubeTensor,
    value: CubeTensor,
    mask: Option<CubeTensor>,
    attn_bias: Option<CubeTensor>,
    cache: Option<AttentionCache<CubeBackend>>,
    options: AttentionModuleOptions,
) -> CubeTensor {
    match cache {
        Some(cache) => attention_fallback_over_cache::<CubeBackend>(
            query, key, value, mask, attn_bias, cache, options,
        ),
        None => attention_fallback::<CubeBackend>(query, key, value, mask, attn_bias, options),
    }
}
