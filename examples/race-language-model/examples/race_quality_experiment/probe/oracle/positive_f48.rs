//! Fixed positive Gaussian features and exact log-domain causal row normalization.

use std::error::Error;

use super::*;

pub(in crate::spec::probe) const FEATURE_COUNT: usize = 48;

pub(in crate::spec::probe) struct FeatureRows<'a> {
    seed: u64,
    bank: &'a [f32],
    key_logs: Vec<[f64; FEATURE_COUNT]>,
}

fn log_features(raw: &[f32], bank: &[f32]) -> [f64; FEATURE_COUNT] {
    let scale = (raw.len() as f64).sqrt().sqrt();
    let scaled: Vec<_> = raw.iter().map(|&value| f64::from(value) / scale).collect();
    let half_norm2 = 0.5 * dot(&scaled, &scaled);
    std::array::from_fn(|i| {
        let start = i * raw.len();
        scaled
            .iter()
            .zip(&bank[start..start + raw.len()])
            .map(|(&x, &g)| f64::from(g) * x)
            .sum::<f64>()
            - half_norm2
    })
}

fn log_affinity(query: &[f64; FEATURE_COUNT], key: &[f64; FEATURE_COUNT]) -> f64 {
    let feature_products: [f64; FEATURE_COUNT] = std::array::from_fn(|i| query[i] + key[i]);
    let max = feature_products
        .into_iter()
        .fold(f64::NEG_INFINITY, f64::max);
    let sum = feature_products
        .into_iter()
        .map(|log_product| (log_product - max).exp())
        .sum::<f64>();
    max + sum.ln() - (FEATURE_COUNT as f64).ln()
}

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
struct ArmMetrics {
    context: Vec<f64>,
    l2_to_raw: f64,
    positive_keys: usize,
    max_key_probability: f64,
    effective_keys: f64,
    log_partition: Option<f64>,
    mass: Option<f64>,
}

impl ArmMetrics {
    fn checked(
        distribution: Distribution,
        raw: Option<&[f64]>,
        visible: usize,
    ) -> Result<Self, Box<dyn Error>> {
        let context = distribution
            .context
            .ok_or("positive feature comparison has undefined context")?;
        let probability = distribution.probabilities;
        if probability.len() != visible || probability.iter().any(|&p| !p.is_finite() || p <= 0.0) {
            return Err(
                "positive feature comparison requires identical positive causal support".into(),
            );
        }
        let l2_to_raw = raw.map_or(0.0, |reference| context_error(&context, reference).l2);
        let effective_keys = 1.0 / dot(&probability, &probability);
        if !l2_to_raw.is_finite()
            || !effective_keys.is_finite()
            || context.iter().any(|x| !x.is_finite())
            || distribution
                .log_partition
                .is_some_and(|log_partition| !log_partition.is_finite())
            || distribution
                .mass
                .is_some_and(|mass| !mass.is_finite() || mass <= 0.0)
        {
            return Err(
                "positive feature comparison contains nonfinite context, mass or concentration"
                    .into(),
            );
        }
        Ok(Self {
            context,
            l2_to_raw,
            positive_keys: probability.len(),
            max_key_probability: probability.into_iter().fold(0.0, f64::max),
            effective_keys,
            log_partition: distribution.log_partition,
            mass: distribution.mass,
        })
    }
}

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
struct FeatureArm {
    seed: u64,
    #[serde(flatten)]
    metrics: ArmMetrics,
}

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
pub(in crate::spec::probe) struct PositiveRow {
    query_row: usize,
    visible_keys: usize,
    pub(in crate::spec::probe) source_context_abs_error: f64,
    pub(in crate::spec::probe) source_context_bound_ratio: f64,
    same_positive_support: bool,
    first_visible_context_max_abs: Option<f64>,
    raw: ArmMetrics,
    l3: ArmMetrics,
    positive_draws: Vec<FeatureArm>,
}

impl Head<'_> {
    pub(in crate::spec::probe) fn feature_rows<'a>(
        &self,
        seed: u64,
        bank: &'a [f32],
    ) -> Result<FeatureRows<'a>, Box<dyn Error>> {
        if self.width.checked_mul(FEATURE_COUNT) != Some(bank.len()) {
            return Err("positive feature bank has incompatible head width".into());
        }
        let key_logs = self
            .key
            .chunks_exact(self.width)
            .map(|key| log_features(key, bank))
            .collect();
        Ok(FeatureRows {
            seed,
            bank,
            key_logs,
        })
    }

    pub(in crate::spec::probe) fn positive_f48_row(
        &self,
        position: usize,
        directions: &Directions,
        saved_keys: &SketchRows,
        saved_bank: &SketchBank,
        draws: &[FeatureRows<'_>],
    ) -> Result<PositiveRow, Box<dyn Error>> {
        let visible = position + 1;
        let axes = self.axes(position, directions);
        let (probability, partition) = softmax(&axes.raw, 1.0);
        let raw = ArmMetrics::checked(
            self.probability_distribution(probability, partition),
            None,
            visible,
        )?;

        let saved_query = Features::new(&axes.unit_query, saved_bank, self.width);
        let affinities = saved_keys.keys[..visible]
            .iter()
            .map(|key| saved_query.soft_overlap(key))
            .collect();
        let l3 = ArmMetrics::checked(
            self.positive_distribution(affinities),
            Some(&raw.context),
            visible,
        )?;
        let source = self.row(self.source_context, position);
        let (mut source_context_abs_error, mut source_context_bound_ratio) = (0.0f64, 0.0f64);
        for (&reference, &actual) in l3.context.iter().zip(source) {
            let error = (reference - f64::from(actual)).abs();
            source_context_abs_error = source_context_abs_error.max(error);
            source_context_bound_ratio =
                source_context_bound_ratio.max(error / (6e-5 * (1.0 + reference.abs())));
        }
        if source_context_bound_ratio > 1.0 {
            return Err(format!("positive feature comparison saved L3 FP64 differs from ordinary FP32 source; bound ratio {source_context_bound_ratio}").into());
        }

        let query = self.row(self.query, position);
        let mut positive_draws = Vec::with_capacity(draws.len());
        for draw in draws {
            let query_logs = log_features(query, draw.bank);
            let log_affinities: Vec<_> = draw.key_logs[..visible]
                .iter()
                .map(|key_logs| log_affinity(&query_logs, key_logs))
                .collect();
            if log_affinities.iter().any(|x| !x.is_finite()) {
                return Err("positive feature bank has nonfinite log affinities".into());
            }
            let (probability, partition) = softmax(&log_affinities, 1.0);
            let metrics = ArmMetrics::checked(
                self.probability_distribution(probability, partition),
                Some(&raw.context),
                visible,
            )?;
            positive_draws.push(FeatureArm {
                seed: draw.seed,
                metrics,
            });
        }
        let first_visible_context_max_abs = (position == 0).then(|| {
            let first: Vec<_> = self
                .row(self.value, 0)
                .iter()
                .map(|&value| f64::from(value))
                .collect();
            positive_draws
                .iter()
                .map(|arm| arm.metrics.context.as_slice())
                .chain([raw.context.as_slice(), l3.context.as_slice()])
                .map(|context| context_error(context, &first).max_abs)
                .fold(0.0, f64::max)
        });
        if first_visible_context_max_abs.is_some_and(|delta| delta > key_norm::TIE_TOLERANCE) {
            return Err("positive feature comparison first visible context differs from its only visible value".into());
        }
        Ok(PositiveRow {
            query_row: position,
            visible_keys: visible,
            source_context_abs_error,
            source_context_bound_ratio,
            same_positive_support: true,
            first_visible_context_max_abs,
            raw,
            l3,
            positive_draws,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn explicit_affinity(q: [f32; 2], k: [f32; 2], bank: &[f32]) -> f64 {
        let [q, k] = [q, k].map(|raw| raw.map(|x| f64::from(x) * 2.0f64.powf(-0.25)));
        let phi = |x: [f64; 2], [g0, g1]: [f32; 2]| {
            (f64::from(g0) * x[0] + f64::from(g1) * x[1] - (x[0].powi(2) + x[1].powi(2)) / 2.0)
                .exp()
        };
        bank.as_chunks::<2>()
            .0
            .iter()
            .map(|&g| phi(q, g) * phi(k, g))
            .sum::<f64>()
            / 48.0
    }

    #[test]
    fn positive_f48_matches_direct_feature_products_and_keeps_the_causal_prefix() {
        let weights: Vec<_> = (0..48)
            .flat_map(|i| [(i % 7 - 3) as f32 * 0.23, (i % 11 - 5) as f32 * -0.19])
            .collect();
        let q = [2.0, -0.5];
        let k = [[1.0, 0.0], [0.0, -2.0]];
        let [first, second] = k.map(|key| explicit_affinity(q, key, &weights));
        assert!((first - second).abs() > 1e-3);
        for (key, expected) in k.into_iter().zip([first, second]) {
            let log = log_affinity(&log_features(&q, &weights), &log_features(&key, &weights));
            assert!((log.exp() - expected).abs() < 2e-15);
        }
        let saved = SketchBank {
            planes: vec![0.0; 18],
            beta: 0.83,
        };
        let score = |position, future| {
            let layer = ProjectedLayer {
                query: vec![0.0, 0.0, q[0], q[1], future, 0.0],
                key: vec![k[0][0], k[0][1], k[1][0], k[1][1], -future, future],
                value: vec![2.0, -3.0, 3.0, -1.0, future, -future],
                source_context: vec![2.0, -3.0, 2.5, -2.0, 0.0, 0.0],
            };
            let head = Head::new(&layer, [1, 3, 2], 0);
            let directions = head.directions();
            let sketch = SketchRows::new(&directions, &saved, 2);
            let features = head.feature_rows(42, &weights).unwrap();
            head.positive_f48_row(position, &directions, &sketch, &saved, &[features])
                .unwrap()
        };
        let row = score(1, 3.0);
        let p_second = second / (first + second);
        let expected = [2.0 + p_second, -3.0 + 2.0 * p_second];
        let draw = &row.positive_draws[0];
        assert_eq!(draw.seed, 42);
        assert_eq!(draw.metrics.positive_keys, 2);
        assert!(context_error(&draw.metrics.context, &expected).max_abs < 2e-15);
        let p_first = 1.0 - p_second;
        assert!((draw.metrics.max_key_probability - p_first.max(p_second)).abs() < 2e-15);
        assert!(
            (draw.metrics.effective_keys - 1.0 / (p_first.powi(2) + p_second.powi(2))).abs()
                < 2e-15
        );
        assert_eq!(row.l3.context, [2.5, -2.0]);
        assert!(row.same_positive_support);
        assert_eq!(
            serde_json::to_value(row).unwrap(),
            serde_json::to_value(score(1, 1e5)).unwrap()
        );
        let first = score(0, 1e5);
        assert_eq!(first.raw.context, [2.0, -3.0]);
        assert_eq!(first.first_visible_context_max_abs, Some(0.0));
    }

    #[test]
    fn positive_f48_normalizes_large_log_products_without_exponentiating_absolute_scale() {
        let q = [1000.0, 0.0];
        let k = [[1000.0, 0.0], [1000.0, 1.0]];
        let bank = [1000.0f32, 0.5].repeat(48);
        assert!(
            k.iter()
                .all(|&key| explicit_affinity(q, key, &bank).is_infinite())
        );
        let query = log_features(&q, &bank);
        let log_affinities = k.map(|key| log_affinity(&query, &log_features(&key, &bank)));
        assert!(
            log_affinities
                .iter()
                .all(|&log| log.is_finite() && log > 700.0)
        );
        let (probabilities, _) = softmax(&log_affinities, 1.0);
        // The common log coordinates cancel. The second key retains its distinct
        // Gaussian dot and negative squared norm, even though all products overflow.
        let s = 2.0f64.powf(-0.25);
        let log_ratio = 0.5 * s - 0.5 * s * s;
        let expected = 1.0 / (1.0 + (-log_ratio).exp());
        assert!((probabilities[1] - expected).abs() < 5e-11);
        assert!(probabilities.iter().all(|&p| p > 0.0));
    }
}
