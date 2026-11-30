//! Small summary statistics for timing samples.

use serde::{Deserialize, Serialize};

/// Summary of a set of samples.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Stat {
    pub median: f64,
    pub mean: f64,
    pub p90: f64,
    pub min: f64,
    pub max: f64,
}

impl Stat {
    /// Returns `None` for an empty slice or when any sample is NaN.
    pub fn of(samples: &[f64]) -> Option<Self> {
        if samples.is_empty() || samples.iter().any(|v| v.is_nan()) {
            return None;
        }
        let mut sorted = samples.to_vec();
        sorted.sort_by(f64::total_cmp);
        Some(Self {
            median: quantile(&sorted, 0.5),
            mean: sorted.iter().sum::<f64>() / sorted.len() as f64,
            p90: quantile(&sorted, 0.9),
            min: sorted[0],
            max: sorted[sorted.len() - 1],
        })
    }
}

/// Linear-interpolated quantile of an ascending, non-empty slice.
fn quantile(sorted: &[f64], q: f64) -> f64 {
    let position = q * (sorted.len() - 1) as f64;
    let low = position.floor() as usize;
    let high = position.ceil() as usize;
    sorted[low] + (sorted[high] - sorted[low]) * (position - low as f64)
}

/// Median of an unsorted slice. Panics on an empty slice or NaN.
pub fn median(samples: &[f64]) -> f64 {
    Stat::of(samples)
        .expect("median needs non-empty, non-NaN samples")
        .median
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn odd_and_even_medians() {
        assert_eq!(median(&[3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(&[4.0, 1.0, 3.0, 2.0]), 2.5);
    }

    #[test]
    fn p90_interpolates_between_samples() {
        let stat = Stat::of(&[1.0, 2.0, 3.0, 4.0, 5.0]).unwrap();
        assert!((stat.p90 - 4.6).abs() < 1e-12);
        assert_eq!((stat.min, stat.max), (1.0, 5.0));
    }

    #[test]
    fn empty_or_nan_samples_give_none() {
        assert!(Stat::of(&[]).is_none());
        assert!(Stat::of(&[1.0, f64::NAN]).is_none());
    }
}
