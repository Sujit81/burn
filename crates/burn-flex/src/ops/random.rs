//! Random tensor generation.
//!
//! A draw of up to [`BLOCK`] elements uses one generator seeded by the operation key. A larger
//! draw is cut into blocks of [`BLOCK`] elements. Each block has its own generator, seeded by a
//! child of the key from [`RandomKey::split`], and the blocks are filled in parallel when the
//! `rayon` feature is enabled. A block's values depend on the key and the block's index only, so
//! the tensor is the same on any number of threads and with or without `rayon`.

use alloc::vec;
use alloc::vec::Vec;
use burn_backend::{Distribution, Element, RandomKey, TensorData};
use burn_std::Shape;
use burn_std::rand::SeedableRng;

use crate::backend::FlexRng;

/// Number of elements drawn from one generator.
///
/// This is large enough that seeding a generator costs nothing next to filling a block, and small
/// enough that a block stays in the L2 cache and a draw of a few blocks already uses every thread.
const BLOCK: usize = 1 << 16;

/// Draws a tensor of `shape` and element type `E` from `distribution`.
pub(crate) fn random_data<E: Element>(
    shape: Shape,
    distribution: Distribution,
    key: RandomKey,
) -> TensorData {
    draw(shape, key, |block: &mut [E], key| {
        fill_block(block, distribution, key)
    })
}

/// Draws the mask of a dropout layer of `shape`: `1 / keep_prob` where an element is kept and `0`
/// elsewhere.
///
/// This is the Bernoulli draw of [`random_data`] for the same key, times `1 / keep_prob`, with the
/// scaling done on each block while it is still in the cache.
pub(crate) fn dropout_mask_data(shape: Shape, keep_prob: f64, key: RandomKey) -> TensorData {
    let distribution = Distribution::Bernoulli(keep_prob);
    let scale = (1.0 / keep_prob) as f32;
    draw(shape, key, |block: &mut [f32], key| {
        fill_block(block, distribution, key);
        for value in block {
            *value *= scale;
        }
    })
}

/// Allocates `shape` and has `fill` write it one block at a time, a block of up to [`BLOCK`]
/// elements with its own key as described in the module documentation.
fn draw<E: Element>(
    shape: Shape,
    key: RandomKey,
    fill: impl Fn(&mut [E], RandomKey) + Sync,
) -> TensorData {
    // Zeroed storage comes straight from the allocator for the common element types.
    let mut values = vec![E::zeroed(); shape.num_elements()];

    if values.len() <= BLOCK {
        fill(&mut values, key);
    } else {
        let keys: Vec<RandomKey> = key.split().take(values.len().div_ceil(BLOCK)).collect();
        fill_blocks(&mut values, &keys, fill);
    }
    TensorData::new(values, shape)
}

fn fill_block<E: Element>(block: &mut [E], distribution: Distribution, key: RandomKey) {
    let mut rng = FlexRng::seed_from_u64(key.seed());
    E::random_fill(distribution, &mut rng, block);
}

#[cfg(feature = "rayon")]
fn fill_blocks<E: Element>(
    values: &mut [E],
    keys: &[RandomKey],
    fill: impl Fn(&mut [E], RandomKey) + Sync,
) {
    use rayon::prelude::*;

    values
        .par_chunks_mut(BLOCK)
        .zip(keys)
        .for_each(|(block, key)| fill(block, *key));
}

#[cfg(not(feature = "rayon"))]
fn fill_blocks<E: Element>(
    values: &mut [E],
    keys: &[RandomKey],
    fill: impl Fn(&mut [E], RandomKey) + Sync,
) {
    for (block, key) in values.chunks_mut(BLOCK).zip(keys) {
        fill(block, *key);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    const KEY: RandomKey = RandomKey::new(42);

    fn values(data: &TensorData) -> Vec<f32> {
        data.try_to_vec::<f32>().unwrap()
    }

    #[test]
    fn a_draw_of_one_block_uses_the_key_directly() {
        let distribution = Distribution::Normal(0.0, 1.0);
        let mut rng = FlexRng::seed_from_u64(KEY.seed());

        let drawn = random_data::<f32>(Shape::new([BLOCK]), distribution, KEY);

        let expected = TensorData::random::<f32, _, _>([BLOCK], distribution, &mut rng);
        assert_eq!(values(&drawn), values(&expected));
    }

    #[test]
    fn a_larger_draw_is_one_block_per_child_key_with_a_shorter_last_block() {
        // Normal consumes a varying number of words per value, so a block that read past its
        // end would shift every later one.
        let distribution = Distribution::Normal(0.0, 1.0);
        let len = 2 * BLOCK + 17;

        let drawn = random_data::<f32>(Shape::new([len]), distribution, KEY);

        let mut expected = Vec::new();
        for (index, child) in KEY.split().take(3).enumerate() {
            let block_len = (len - index * BLOCK).min(BLOCK);
            let mut rng = FlexRng::seed_from_u64(child.seed());
            let block = TensorData::random::<f32, _, _>([block_len], distribution, &mut rng);
            expected.extend(values(&block));
        }
        assert_eq!(values(&drawn), expected);
    }

    #[test]
    fn a_dropout_mask_is_the_scaled_bernoulli_draw_for_the_same_key() {
        let keep_prob = 0.9;
        let scale = (1.0 / keep_prob) as f32;
        // One block, then three with a short last one.
        for len in [BLOCK - 3, 2 * BLOCK + 17] {
            let shape = Shape::new([len]);

            let mask = dropout_mask_data(shape.clone(), keep_prob, KEY);

            let drawn = random_data::<f32>(shape, Distribution::Bernoulli(keep_prob), KEY);
            let expected: Vec<f32> = values(&drawn).iter().map(|value| value * scale).collect();
            assert_eq!(values(&mask), expected, "{len} elements");
        }
    }

    #[cfg(feature = "rayon")]
    #[test]
    fn the_thread_count_does_not_change_the_values() {
        let distribution = Distribution::Bernoulli(0.1);
        let draw_on = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| random_data::<f32>(Shape::new([5 * BLOCK + 1]), distribution, KEY))
        };

        let one = draw_on(1);
        assert_eq!(values(&one), values(&draw_on(3)));
        assert_eq!(values(&one), values(&draw_on(8)));
    }
}
