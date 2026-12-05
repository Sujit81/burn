//! Local deterministic Gaussian draws for frozen campaign operators.

use burn::tensor::{Distribution, Shape, TensorData};
use rand::{SeedableRng, rngs::StdRng};

use super::*;

#[derive(Debug)]
pub(super) struct Bank {
    pub(super) layer_seed: u64,
    pub(super) planes: Vec<f32>,
    pub(super) sha256: String,
}

pub(super) fn fp32_sha256(planes: &[f32]) -> String {
    sha256(
        &planes
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>(),
    )
}

pub(super) fn sample(
    domain: &str,
    seed: u64,
    layer: usize,
    width: usize,
    shape: impl Into<Shape>,
) -> Result<Bank, Box<dyn Error>> {
    let mut hash = Sha256::new();
    hash.update(domain.as_bytes());
    for value in [seed, u64::try_from(layer)?, u64::try_from(width)?] {
        hash.update(value.to_le_bytes());
    }
    let layer_seed = u64::from_le_bytes(hash.finalize()[..8].try_into()?);
    let mut rng = StdRng::seed_from_u64(layer_seed);
    let planes = TensorData::random::<f32, _, _>(shape, Distribution::Normal(0.0, 1.0), &mut rng)
        .try_to_vec()?;
    let sha256 = fp32_sha256(&planes);
    Ok(Bank {
        layer_seed,
        planes,
        sha256,
    })
}
