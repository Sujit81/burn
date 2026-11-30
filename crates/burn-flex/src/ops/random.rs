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
    // Zeroed storage comes straight from the allocator for the common element types.
    let mut values = vec![E::zeroed(); shape.num_elements()];

    if values.len() <= BLOCK {
        fill_block(&mut values, distribution, key);
    } else {
        let keys: Vec<RandomKey> = key.split().take(values.len().div_ceil(BLOCK)).collect();
        fill_blocks(&mut values, distribution, &keys);
    }
    TensorData::new(values, shape)
}

fn fill_block<E: Element>(block: &mut [E], distribution: Distribution, key: RandomKey) {
    let mut rng = FlexRng::seed_from_u64(key.seed());
    E::random_fill(distribution, &mut rng, block);
}

#[cfg(feature = "rayon")]
fn fill_blocks<E: Element>(values: &mut [E], distribution: Distribution, keys: &[RandomKey]) {
    use rayon::prelude::*;

    values
        .par_chunks_mut(BLOCK)
        .zip(keys)
        .for_each(|(block, key)| fill_block(block, distribution, *key));
}

#[cfg(not(feature = "rayon"))]
fn fill_blocks<E: Element>(values: &mut [E], distribution: Distribution, keys: &[RandomKey]) {
    for (block, key) in values.chunks_mut(BLOCK).zip(keys) {
        fill_block(block, distribution, *key);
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
