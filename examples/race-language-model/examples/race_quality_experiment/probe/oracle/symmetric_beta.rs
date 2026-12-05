//! Frozen half, saved and double beta with shared query and key directions.

use super::*;

pub(in crate::spec::probe) const MULTIPLIERS: [f64; 3] = [1.0, 0.5, 2.0];

struct BetaKeys {
    multiplier: f64,
    beta: f64,
    keys: Vec<Features>,
}

pub(in crate::spec::probe) struct SymmetricSketch<'a> {
    bank: &'a SketchBank,
    arms: [BetaKeys; MULTIPLIERS.len()],
}

impl<'a> SymmetricSketch<'a> {
    pub(in crate::spec::probe) fn new(
        directions: &Directions,
        bank: &'a SketchBank,
        width: usize,
    ) -> Self {
        let arms = MULTIPLIERS.map(|multiplier| {
            let beta = f64::from(bank.beta) * multiplier;
            let keys = directions
                .keys
                .iter()
                .map(|key| Features::at_beta(key, bank, width, beta))
                .collect();
            BetaKeys {
                multiplier,
                beta,
                keys,
            }
        });
        Self { bank, arms }
    }
}

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
struct BetaArm {
    beta: f64,
    beta_multiplier: f64,
    query_entropy_per_table: [f64; TABLES],
    mean_visible_key_entropy_per_table: [f64; TABLES],
    mean_query_entropy: f64,
    mean_visible_key_entropy: f64,
    #[serde(flatten)]
    metrics: ArmMetrics,
}

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
pub(in crate::spec::probe) struct SymmetricRow {
    query_row: usize,
    visible_keys: usize,
    pub(in crate::spec::probe) source_context_abs_error: f64,
    pub(in crate::spec::probe) source_context_bound_ratio: f64,
    same_positive_support: bool,
    first_visible_context_max_abs: Option<f64>,
    raw: ArmMetrics,
    l3: BetaArm,
    half_beta: BetaArm,
    double_beta: BetaArm,
}

impl Head<'_> {
    pub(in crate::spec::probe) fn symmetric_beta_row(
        &self,
        position: usize,
        directions: &Directions,
        sketch: &SymmetricSketch<'_>,
    ) -> Result<SymmetricRow, Box<dyn Error>> {
        let visible = position + 1;
        let axes = self.axes(position, directions);
        let (probability, partition) = softmax(&axes.raw, 1.0);
        let raw = ArmMetrics::checked(
            self.probability_distribution(probability, partition),
            None,
            visible,
        )?;
        let soft_arm = |arm: &BetaKeys| {
            let query = Features::at_beta(&axes.unit_query, sketch.bank, self.width, arm.beta);
            let keys = &arm.keys[..visible];
            let affinities = keys.iter().map(|key| query.soft_overlap(key)).collect();
            let metrics = ArmMetrics::checked(
                self.positive_distribution(affinities),
                Some(&raw.context),
                visible,
            )?;
            let key_entropy: [f64; TABLES] = std::array::from_fn(|table| {
                keys.iter().map(|key| key.entropy[table]).sum::<f64>() / visible as f64
            });
            let mean = |values: [f64; TABLES]| values.into_iter().sum::<f64>() / TABLES as f64;
            let mean_query_entropy = mean(query.entropy);
            let mean_visible_key_entropy = mean(key_entropy);
            if !mean_query_entropy.is_finite() || !mean_visible_key_entropy.is_finite() {
                return Err("symmetric beta assignment entropy is nonfinite".into());
            }
            Ok::<_, Box<dyn Error>>(BetaArm {
                beta: arm.beta,
                beta_multiplier: arm.multiplier,
                query_entropy_per_table: query.entropy,
                mean_visible_key_entropy_per_table: key_entropy,
                mean_query_entropy,
                mean_visible_key_entropy,
                metrics,
            })
        };

        let [saved, half, double] = &sketch.arms;
        let l3 = soft_arm(saved)?;
        let half_beta = soft_arm(half)?;
        let double_beta = soft_arm(double)?;
        let mut source_context_abs_error = 0.0f64;
        let mut source_context_bound_ratio = 0.0f64;
        for (&reference, &actual) in l3
            .metrics
            .context
            .iter()
            .zip(self.row(self.source_context, position))
        {
            let error = (reference - f64::from(actual)).abs();
            source_context_abs_error = source_context_abs_error.max(error);
            source_context_bound_ratio =
                source_context_bound_ratio.max(error / (6e-5 * (1.0 + reference.abs())));
        }
        if source_context_bound_ratio > 1.0 {
            return Err(format!("symmetric beta saved L3 FP64 differs from ordinary FP32 source; bound ratio {source_context_bound_ratio}").into());
        }
        let first_visible_context_max_abs = (position == 0).then(|| {
            let first: Vec<_> = self
                .row(self.value, 0)
                .iter()
                .map(|&value| f64::from(value))
                .collect();
            [&raw, &l3.metrics, &half_beta.metrics, &double_beta.metrics]
                .into_iter()
                .map(|arm| context_error(&arm.context, &first).max_abs)
                .fold(0.0, f64::max)
        });
        if first_visible_context_max_abs.is_some_and(|delta| delta > key_norm::TIE_TOLERANCE) {
            return Err(
                "symmetric beta first visible context differs from its only visible value".into(),
            );
        }
        Ok(SymmetricRow {
            query_row: position,
            visible_keys: visible,
            source_context_abs_error,
            source_context_bound_ratio,
            same_positive_support: true,
            first_visible_context_max_abs,
            raw,
            l3,
            half_beta,
            double_beta,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn explicit_assignment(direction: [f64; 2], bank: &[f32], beta: f64) -> [[f64; 8]; TABLES] {
        std::array::from_fn(|table| {
            let corners: [f64; 8] = std::array::from_fn(|slot| {
                let mut score = 0.0;
                for bit in 0..3 {
                    let plane = 2 * (3 * table + bit);
                    let dot = direction[0] * f64::from(bank[plane])
                        + direction[1] * f64::from(bank[plane + 1]);
                    let sign = if slot & (4 >> bit) == 0 { -1.0 } else { 1.0 };
                    score += sign * dot.tanh();
                }
                (score * beta).exp()
            });
            let normalizer = corners.iter().sum::<f64>();
            corners.map(|x| x / normalizer)
        })
    }

    fn explicit_entropy(true_table: [f64; 8]) -> f64 {
        -true_table.into_iter().map(|p| p * p.ln()).sum::<f64>() / 8f64.ln()
    }

    fn explicit_row(
        bank: &SketchBank,
        query_beta: f64,
        key_beta: f64,
    ) -> ([f64; 2], f64, [f64; TABLES], [f64; TABLES]) {
        let query = explicit_assignment([1.0, 0.0], &bank.planes, query_beta);
        let keys =
            [[1.0, 0.0], [0.0, -1.0]].map(|key| explicit_assignment(key, &bank.planes, key_beta));
        let affinities = keys.map(|key| {
            query
                .into_iter()
                .flatten()
                .zip(key.into_iter().flatten())
                .map(|(q, k)| q * k)
                .sum::<f64>()
        });
        let mass = affinities.into_iter().sum::<f64>();
        let second_probability = affinities[1] / mass;
        let query_entropy = query.map(explicit_entropy);
        let key_entropy = std::array::from_fn(|table| {
            (explicit_entropy(keys[0][table]) + explicit_entropy(keys[1][table])) / 2.0
        });
        (
            [2.0 + second_probability, -3.0 + 2.0 * second_probability],
            mass,
            query_entropy,
            key_entropy,
        )
    }

    #[test]
    fn symmetric_beta_matches_independent_eight_way_query_and_key_softmax() {
        let bank = SketchBank {
            planes: [
                [0.3, 0.9],
                [-0.7, 0.1],
                [0.5, -1.2],
                [1.2, 0.3],
                [-0.1, 0.3],
                [0.6, 1.0],
                [-0.9, 0.5],
                [0.3, -1.5],
                [1.3, -0.2],
            ]
            .concat(),
            beta: 0.83,
        };
        let saved = f64::from(bank.beta);
        let (expected_l3, _, _, _) = explicit_row(&bank, saved, saved);
        let evaluate = |position, future| {
            let layer = ProjectedLayer {
                query: vec![0.0, 0.0, 2.0, 0.0, future, 0.0],
                key: vec![1.0, 0.0, 0.0, -2.0, -future, future],
                value: vec![2.0, -3.0, 3.0, -1.0, future, -future],
                source_context: vec![
                    2.0,
                    -3.0,
                    expected_l3[0] as f32,
                    expected_l3[1] as f32,
                    0.0,
                    0.0,
                ],
            };
            let head = Head::new(&layer, [1, 3, 2], 0);
            let directions = head.directions();
            let sketch = SymmetricSketch::new(&directions, &bank, 2);
            let sym = head
                .symmetric_beta_row(position, &directions, &sketch)
                .unwrap();
            let previous = head.measure(
                position,
                &directions,
                &SketchRows::new(&directions, &bank, 2),
                &bank,
                Settings {
                    gain: 1.0,
                    source_exact: false,
                    median_key_norm: None,
                },
            );
            assert_eq!(sym.raw.context, *previous.arms[0].context.as_ref().unwrap());
            assert_eq!(
                sym.l3.metrics.context,
                *previous.arms[4].context.as_ref().unwrap()
            );
            assert_eq!(sym.l3.metrics.mass, previous.arms[4].mass);
            sym
        };
        let row = evaluate(1, 3.0);
        assert!(row.same_positive_support);
        let distance = |actual: &[f64], expected: &[f64]| context_error(actual, expected).max_abs;
        for (multiplier, arm) in [
            (1.0, &row.l3),
            (0.5, &row.half_beta),
            (2.0, &row.double_beta),
        ] {
            let beta = saved * multiplier;
            let (context, mass, query_entropy, key_entropy) = explicit_row(&bank, beta, beta);
            assert_eq!(arm.beta, beta);
            assert_eq!(arm.beta_multiplier, multiplier);
            assert_eq!(arm.metrics.positive_keys, 2);
            assert!(distance(&arm.metrics.context, &context) < 3e-15);
            assert!((arm.metrics.mass.unwrap() - mass).abs() < 3e-15);
            assert!(distance(&arm.query_entropy_per_table, &query_entropy) < 3e-15);
            assert!(distance(&arm.mean_visible_key_entropy_per_table, &key_entropy) < 3e-15);
            let second = context[0] - 2.0;
            let first = 1.0 - second;
            assert!((arm.metrics.max_key_probability - first.max(second)).abs() < 3e-15);
            assert!(
                (arm.metrics.effective_keys - 1.0 / (first.powi(2) + second.powi(2))).abs() < 3e-15
            );
            if multiplier != 1.0 {
                let (query_only, _, _, _) = explicit_row(&bank, beta, saved);
                assert!(distance(&arm.metrics.context, &query_only) > 1e-3);
            }
        }
        assert!(row.half_beta.mean_query_entropy > row.l3.mean_query_entropy);
        assert!(row.l3.mean_query_entropy > row.double_beta.mean_query_entropy);
        assert!(row.half_beta.mean_visible_key_entropy > row.l3.mean_visible_key_entropy);
        assert!(row.l3.mean_visible_key_entropy > row.double_beta.mean_visible_key_entropy);
        assert_eq!(
            serde_json::to_value(row).unwrap(),
            serde_json::to_value(evaluate(1, 1e5)).unwrap()
        );
        let first = evaluate(0, 1e5);
        assert_eq!(first.raw.context, [2.0, -3.0]);
        assert_eq!(first.first_visible_context_max_abs, Some(0.0));
    }
}
