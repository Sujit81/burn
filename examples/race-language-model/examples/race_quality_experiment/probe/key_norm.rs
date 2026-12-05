//! Registered positive key-norm treatment and paired summaries.

use std::error::Error;

use burn::serde::Serialize;

use super::oracle::KeyNormRow;

pub(super) const CONSTANT_WEIGHT: f64 = 2.0;
pub(super) const TIE_TOLERANCE: f64 = 1e-12;

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
pub(super) struct LayerCalibration {
    layer: usize,
    valid_key_norms: usize,
    pub(super) median_l2: f64,
}

pub(super) fn fit_layer(
    layer: usize,
    mut norms: Vec<f64>,
) -> Result<LayerCalibration, Box<dyn Error>> {
    if norms.iter().any(|&norm| !norm.is_finite() || norm < 0.0) {
        return Err("development key norms must be finite and nonnegative".into());
    }
    let Some(median_l2) = median(&mut norms).filter(|&value| value > 0.0) else {
        return Err(format!("layer {layer} needs a positive development key-norm median").into());
    };
    Ok(LayerCalibration {
        layer,
        valid_key_norms: norms.len(),
        median_l2,
    })
}

pub(super) fn weight(norm: f64, reference: f64) -> f64 {
    let scale = norm.max(reference);
    let r = norm / scale;
    let r0 = reference / scale;
    0.5 + r * r / (r * r + r0 * r0)
}

pub(super) fn median(values: &mut [f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_unstable_by(f64::total_cmp);
    let middle = values.len() / 2;
    Some(if values.len().is_multiple_of(2) {
        f64::midpoint(values[middle - 1], values[middle])
    } else {
        values[middle]
    })
}

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
pub(super) struct Summary {
    sampled_rows: usize,
    comparable_rows: usize,
    control_undefined_rows: usize,
    weighted_undefined_rows: usize,
    support_loss_rows: usize,
    positive_keys_lost: usize,
    mean_control_l2: Option<f64>,
    mean_weighted_l2: Option<f64>,
    mean_improvement_l2: Option<f64>,
    median_improvement_l2: Option<f64>,
    improved_rows: usize,
    worse_rows: usize,
    tie_rows: usize,
    min_weight: f64,
    max_weight: f64,
    constant_control_max_abs: f64,
    constant_control_max_total_variation: f64,
}

pub(super) fn summarize<'a>(rows: impl Iterator<Item = &'a KeyNormRow>) -> Summary {
    let mut sampled_rows = 0;
    let mut control_undefined_rows = 0;
    let mut weighted_undefined_rows = 0;
    let mut support_loss_rows = 0;
    let mut positive_keys_lost = 0;
    let mut control_l2 = 0.0;
    let mut weighted_l2 = 0.0;
    let mut improvements = Vec::new();
    let mut improved_rows = 0;
    let mut worse_rows = 0;
    let mut min_weight = f64::INFINITY;
    let mut max_weight = 0.0f64;
    let mut constant_control_max_abs = 0.0f64;
    let mut constant_control_max_total_variation = 0.0f64;
    for row in rows {
        sampled_rows += 1;
        control_undefined_rows += usize::from(!row.control_defined);
        weighted_undefined_rows += usize::from(!row.weighted_defined);
        support_loss_rows += usize::from(
            row.positive_keys_lost != 0 || (row.control_defined && !row.weighted_defined),
        );
        positive_keys_lost += row.positive_keys_lost;
        min_weight = min_weight.min(row.min_weight);
        max_weight = max_weight.max(row.max_weight);
        constant_control_max_abs = constant_control_max_abs.max(row.constant_control_max_abs);
        constant_control_max_total_variation =
            constant_control_max_total_variation.max(row.constant_control_total_variation);
        if let (Some(gain), Some(base), Some(weighted)) = (
            row.improvement_l2,
            row.control_l2_to_raw,
            row.weighted_l2_to_raw,
        ) {
            improvements.push(gain);
            improved_rows += usize::from(gain > TIE_TOLERANCE);
            worse_rows += usize::from(gain < -TIE_TOLERANCE);
            control_l2 += base;
            weighted_l2 += weighted;
        }
    }
    let comparable_rows = improvements.len();
    let mean = |sum| (comparable_rows != 0).then(|| sum / comparable_rows as f64);
    let mean_improvement_l2 = mean(improvements.iter().sum());
    Summary {
        sampled_rows,
        comparable_rows,
        control_undefined_rows,
        weighted_undefined_rows,
        support_loss_rows,
        positive_keys_lost,
        mean_control_l2: mean(control_l2),
        mean_weighted_l2: mean(weighted_l2),
        mean_improvement_l2,
        median_improvement_l2: median(&mut improvements),
        improved_rows,
        worse_rows,
        tie_rows: comparable_rows - improved_rows - worse_rows,
        min_weight,
        max_weight,
        constant_control_max_abs,
        constant_control_max_total_variation,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn median_requires_valid_positive_development_mass() {
        assert_eq!(fit_layer(0, vec![3.0, 0.0, 1.0]).unwrap().median_l2, 1.0);
        assert_eq!(fit_layer(1, vec![5.0, 3.0]).unwrap().median_l2, 4.0);
        assert!(fit_layer(0, vec![]).is_err());
        assert!(fit_layer(0, vec![0.0, 0.0, 1.0]).is_err());
        assert!(fit_layer(0, vec![1.0, f64::NAN]).is_err());
    }

    #[test]
    fn registered_weight_is_positive_and_bounded_at_extremes() {
        assert_eq!(weight(0.0, 1.0), 0.5);
        assert_eq!(weight(1.0, 1.0), 1.0);
        assert_eq!(weight(2.0, 1.0), 1.3);
        assert_eq!(weight(f64::MAX, 1.0), 1.5);
        assert_eq!(weight(f64::MAX, f64::MAX), 1.0);
    }
}
