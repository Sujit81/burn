//! FP64 query-only rescaling over one shared causal key sketch.

use std::error::Error;

use super::*;

pub(in crate::spec::probe) struct QueryTemperature {
    pub(in crate::spec::probe) norm: f64,
    corner: [u8; TABLES],
    base_logits: [f64; PLANES],
}

impl QueryTemperature {
    fn new(direction: &[f64], norm: f64, bank: &SketchBank, width: usize) -> Self {
        let projections = Features::project_planes(direction, bank, width);
        Self {
            norm,
            corner: Features::hard_corner(projections),
            base_logits: projections.map(|dot| f64::from(bank.beta) * dot.tanh()),
        }
    }

    fn features(&self, multiplier: f64) -> Features {
        Features::from_logits(
            self.corner,
            self.base_logits.map(|logit| logit * multiplier),
        )
    }

    pub(in crate::spec::probe) fn mean_entropy(&self, multiplier: f64) -> f64 {
        self.features(multiplier).entropy.into_iter().sum::<f64>() / TABLES as f64
    }
}

pub(in crate::spec::probe) struct QuerySettings {
    pub(in crate::spec::probe) median: f64,
    pub(in crate::spec::probe) constant_multiplier: f64,
}

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
pub(in crate::spec::probe) struct QueryArm {
    l2_to_raw: f64,
    positive_keys: usize,
    mass: Option<f64>,
    context: Vec<f64>,
    query_entropy_per_table: Option<[f64; TABLES]>,
}

impl QueryArm {
    fn from_distribution(
        distribution: Distribution,
        raw: Option<&[f64]>,
        query_entropy_per_table: Option<[f64; TABLES]>,
    ) -> Result<Self, Box<dyn Error>> {
        let context = distribution
            .context
            .ok_or("query-norm arm has undefined context")?;
        let l2_to_raw = raw.map_or(0.0, |raw| context_error(&context, raw).l2);
        if !l2_to_raw.is_finite()
            || context.iter().any(|x| !x.is_finite())
            || distribution
                .probabilities
                .iter()
                .any(|&p| !p.is_finite() || p < 0.0)
            || distribution
                .mass
                .is_some_and(|mass| !mass.is_finite() || mass <= 0.0)
            || query_entropy_per_table.is_some_and(|entropy| entropy.iter().any(|x| !x.is_finite()))
        {
            return Err(
                "query-norm arm contains nonfinite context, mass, probabilities or entropy".into(),
            );
        }
        Ok(Self {
            l2_to_raw,
            positive_keys: distribution
                .probabilities
                .iter()
                .filter(|&&p| p > 0.0)
                .count(),
            mass: distribution.mass,
            context,
            query_entropy_per_table,
        })
    }
}

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
pub(in crate::spec::probe) struct QueryNormRow {
    query_row: usize,
    visible_keys: usize,
    query_norm: f64,
    median_query_norm: f64,
    saved_beta: f32,
    query_multiplier: f64,
    constant_multiplier: f64,
    pub(in crate::spec::probe) source_context_abs_error: f64,
    pub(in crate::spec::probe) source_context_bound_ratio: f64,
    same_positive_support: bool,
    first_visible_context_max_abs: Option<f64>,
    raw: QueryArm,
    unweighted: QueryArm,
    entropy_matched: QueryArm,
    query_norm_sharpness: QueryArm,
}

impl Head<'_> {
    pub(in crate::spec::probe) fn query_temperatures(
        &self,
        bank: &SketchBank,
    ) -> impl Iterator<Item = QueryTemperature> {
        self.query.chunks_exact(self.width).map(move |row| {
            let (direction, norm) = unit(row);
            QueryTemperature::new(&direction, norm, bank, self.width)
        })
    }

    pub(in crate::spec::probe) fn query_norm_row(
        &self,
        position: usize,
        directions: &Directions,
        sketch: &SketchRows,
        bank: &SketchBank,
        settings: QuerySettings,
    ) -> Result<QueryNormRow, Box<dyn Error>> {
        let axes = self.axes(position, directions);
        let query = QueryTemperature::new(&axes.unit_query, axes.query_norm, bank, self.width);
        let query_multiplier = key_norm::weight(query.norm, settings.median);
        let (probabilities, partition) = softmax(&axes.raw, 1.0);
        let exact = self.probability_distribution(probabilities, partition);
        let exact_context = exact.context.as_ref().expect("raw softmax defines context");
        let keys = &sketch.keys[..=position];
        let soft_arm = |multiplier| {
            let features = query.features(multiplier);
            let affinities = keys.iter().map(|key| features.soft_overlap(key)).collect();
            QueryArm::from_distribution(
                self.positive_distribution(affinities),
                Some(exact_context),
                Some(features.entropy),
            )
        };
        let unweighted = soft_arm(1.0)?;
        let entropy_matched = soft_arm(settings.constant_multiplier)?;
        let query_norm_sharpness = soft_arm(query_multiplier)?;
        let raw = QueryArm::from_distribution(exact, None, None)?;
        let same_positive_support = [&unweighted, &entropy_matched, &query_norm_sharpness]
            .iter()
            .all(|arm| arm.positive_keys == keys.len());
        if !same_positive_support {
            return Err(
                "query-norm arms did not preserve positive support on all visible keys".into(),
            );
        }

        let mut source_context_abs_error = 0.0f64;
        let mut source_context_bound_ratio = 0.0f64;
        for (&expected, &actual) in unweighted
            .context
            .iter()
            .zip(self.row(self.source_context, position))
        {
            let error = (expected - f64::from(actual)).abs();
            source_context_abs_error = source_context_abs_error.max(error);
            source_context_bound_ratio =
                source_context_bound_ratio.max(error / (6e-5 * (1.0 + expected.abs())));
        }
        if source_context_bound_ratio > 1.0 {
            return Err(format!("query-norm unweighted FP64 context differs from ordinary FP32 source; bound ratio {source_context_bound_ratio}").into());
        }

        let first_visible_context_max_abs = (position == 0).then(|| {
            let first: Vec<_> = self
                .row(self.value, 0)
                .iter()
                .map(|&x| f64::from(x))
                .collect();
            [&raw, &unweighted, &entropy_matched, &query_norm_sharpness]
                .iter()
                .map(|arm| context_error(&arm.context, &first).max_abs)
                .fold(0.0, f64::max)
        });
        if first_visible_context_max_abs.is_some_and(|delta| delta > key_norm::TIE_TOLERANCE) {
            return Err(
                "query-norm first visible context differs from its only visible value".into(),
            );
        }
        Ok(QueryNormRow {
            query_row: position,
            visible_keys: keys.len(),
            query_norm: query.norm,
            median_query_norm: settings.median,
            saved_beta: bank.beta,
            query_multiplier,
            constant_multiplier: settings.constant_multiplier,
            source_context_abs_error,
            source_context_bound_ratio,
            same_positive_support,
            first_visible_context_max_abs,
            raw,
            unweighted,
            entropy_matched,
            query_norm_sharpness,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dense_assignment(
        direction: [f64; 2],
        bank: &SketchBank,
        multiplier: f64,
    ) -> [[f64; 8]; TABLES] {
        std::array::from_fn(|table| {
            let logits: [f64; 8] = std::array::from_fn(|slot| {
                let mut score = 0.0;
                for bit in 0..3 {
                    let start = 2 * (table * 3 + bit);
                    let projection = direction[0] * f64::from(bank.planes[start])
                        + direction[1] * f64::from(bank.planes[start + 1]);
                    let sign = if slot & (4 >> bit) == 0 { -1.0 } else { 1.0 };
                    score += sign * projection.tanh();
                }
                score * (f64::from(bank.beta) * multiplier)
            });
            let max = logits.into_iter().fold(f64::NEG_INFINITY, f64::max);
            let weights = logits.map(|logit| (logit - max).exp());
            let sum = weights.into_iter().sum::<f64>();
            weights.map(|weight| weight / sum)
        })
    }

    fn expected_tail(bank: &SketchBank, multiplier: f64) -> (f64, [f64; TABLES]) {
        let query = dense_assignment([1.0, 0.0], bank, multiplier);
        let affinities = [[1.0, 0.0], [0.0, -1.0]].map(|key| {
            let key = dense_assignment(key, bank, 1.0);
            query
                .iter()
                .zip(&key)
                .map(|(q, k)| q.iter().zip(k).map(|(q, k)| q * k).sum::<f64>())
                .sum::<f64>()
        });
        let entropies =
            query.map(|table| -table.iter().map(|&p| p * p.ln()).sum::<f64>() / 8f64.ln());
        (
            affinities[1] / affinities.into_iter().sum::<f64>(),
            entropies,
        )
    }

    #[test]
    fn query_norm_matches_independent_eight_way_softmax_with_unmodified_keys_and_prefix() {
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
        let (base, _) = expected_tail(&bank, 1.0);
        let settings = || QuerySettings {
            median: 1.0,
            constant_multiplier: 0.7,
        };
        let evaluate = |position, suffix| {
            let layer = ProjectedLayer {
                query: vec![0.0, 0.0, 2.0, 0.0, suffix, 0.0],
                key: vec![1.0, 0.0, 0.0, -2.0, -suffix, suffix],
                value: vec![2.0, -3.0, 3.0, -1.0, suffix, -suffix],
                source_context: vec![
                    2.0,
                    -3.0,
                    (2.0 + base) as f32,
                    (-3.0 + 2.0 * base) as f32,
                    0.0,
                    0.0,
                ],
            };
            let head = Head::new(&layer, [1, 3, 2], 0);
            let directions = head.directions();
            let sketch = SketchRows::new(&directions, &bank, 2);
            let key_features = || {
                sketch
                    .keys
                    .iter()
                    .map(|key| key.bit_probabilities)
                    .collect::<Vec<_>>()
            };
            let before = key_features();
            let row = head
                .query_norm_row(position, &directions, &sketch, &bank, settings())
                .unwrap();
            assert_eq!(key_features(), before);
            row
        };
        let row = evaluate(1, 3.0);
        assert_eq!(row.query_norm, 2.0);
        assert_eq!(row.query_multiplier, 1.3);
        assert!(row.same_positive_support);
        assert!((expected_tail(&bank, 1.3).0 - base).abs() > 1e-4);
        for (arm, multiplier) in [
            (&row.unweighted, 1.0),
            (&row.entropy_matched, 0.7),
            (&row.query_norm_sharpness, 1.3),
        ] {
            let (expected, entropy) = expected_tail(&bank, multiplier);
            assert_eq!(arm.positive_keys, 2);
            assert!((arm.context[0] - (2.0 + expected)).abs() < 2e-15);
            assert!((arm.context[1] - (-3.0 + 2.0 * expected)).abs() < 4e-15);
            for (actual, expected) in arm
                .query_entropy_per_table
                .unwrap()
                .into_iter()
                .zip(entropy)
            {
                assert!((actual - expected).abs() < 2e-15);
            }
        }
        assert_eq!(
            serde_json::to_value(row).unwrap(),
            serde_json::to_value(evaluate(1, 1e5)).unwrap()
        );
        let first = evaluate(0, 1e5);
        assert_eq!(first.raw.context, [2.0, -3.0]);
        assert_eq!(first.first_visible_context_max_abs, Some(0.0));
    }
}
