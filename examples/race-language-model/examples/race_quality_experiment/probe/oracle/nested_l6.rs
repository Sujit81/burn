//! FP64 six-table readout formed by adding two three-table affinity blocks.

use std::error::Error;

use super::*;

pub(in crate::spec::probe) const PREFIX_TABLES: usize = TABLES;
pub(in crate::spec::probe) const BITS_PER_TABLE: usize = BITS;
pub(in crate::spec::probe) const TOTAL_TABLES: usize = TABLES * 2;

pub(in crate::spec::probe) struct NestedSketch<'a> {
    prefix: (&'a SketchBank, SketchRows),
    tails: Vec<(u64, &'a SketchBank, SketchRows)>,
}

impl<'a> NestedSketch<'a> {
    pub(in crate::spec::probe) fn new(
        directions: &Directions,
        width: usize,
        prefix: &'a SketchBank,
        tails: &'a [(u64, SketchBank)],
    ) -> Self {
        Self {
            prefix: (prefix, SketchRows::new(directions, prefix, width)),
            tails: tails
                .iter()
                .map(|(seed, bank)| (*seed, bank, SketchRows::new(directions, bank, width)))
                .collect(),
        }
    }
}

struct Block {
    affinities: Vec<f64>,
    table_masses: [f64; TABLES],
}

impl Block {
    fn new(query: &Features, sketch: &SketchRows, visible: usize) -> Self {
        let mut table_masses = [0.0; TABLES];
        let affinities = sketch.keys[..visible]
            .iter()
            .map(|key| {
                query
                    .table_overlaps(key)
                    .zip(&mut table_masses)
                    .map(|(overlap, mass)| {
                        *mass += overlap;
                        overlap
                    })
                    .sum()
            })
            .collect();
        Self {
            affinities,
            table_masses,
        }
    }

    fn combined_affinities(&self, tail: &Self) -> Vec<f64> {
        self.affinities
            .iter()
            .zip(&tail.affinities)
            .map(|(prefix, tail)| prefix + tail)
            .collect()
    }
}

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
struct RawArm {
    context: Vec<f64>,
    positive_keys: usize,
    log_partition: f64,
}

#[derive(Serialize)]
#[serde(crate = "burn::serde", bound(serialize = "[f64; L]: Serialize"))]
struct SketchArm<const L: usize> {
    l2_to_raw: f64,
    positive_keys: usize,
    mass: f64,
    table_masses: [f64; L],
    mean_mass_per_table: f64,
    context: Vec<f64>,
}

impl<const L: usize> SketchArm<L> {
    fn checked(
        distribution: Distribution,
        raw: &RawArm,
        table_masses: [f64; L],
        visible: usize,
    ) -> Result<Self, Box<dyn Error>> {
        let positive_keys = distribution
            .probabilities
            .iter()
            .filter(|&&p| p > 0.0)
            .count();
        let context = distribution
            .context
            .ok_or("nested sketch has undefined soft context")?;
        let mass = distribution
            .mass
            .filter(|&mass| mass.is_finite() && mass > 0.0)
            .ok_or("nested sketch requires finite positive soft mass")?;
        let l2_to_raw = context_error(&context, &raw.context).l2;
        if positive_keys != visible
            || distribution.probabilities.len() != visible
            || distribution.probabilities.iter().any(|p| !p.is_finite())
        {
            return Err("nested sketch changed positive soft support".into());
        }
        if !l2_to_raw.is_finite()
            || table_masses
                .iter()
                .any(|&mass| !mass.is_finite() || mass <= 0.0)
            || context.iter().any(|x| !x.is_finite())
        {
            return Err("nested sketch has nonfinite context or invalid table mass".into());
        }
        Ok(Self {
            l2_to_raw,
            positive_keys,
            mass,
            table_masses,
            mean_mass_per_table: mass / L as f64,
            context,
        })
    }
}

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
struct NestedArm {
    seed: u64,
    #[serde(flatten)]
    sketch: SketchArm<TOTAL_TABLES>,
    delta_mean_mass_per_table: f64,
}

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
pub(in crate::spec::probe) struct NestedRow {
    query_row: usize,
    visible_keys: usize,
    pub(in crate::spec::probe) source_context_abs_error: f64,
    pub(in crate::spec::probe) source_context_bound_ratio: f64,
    same_positive_support: bool,
    duplicate_tail_max_context_abs: f64,
    duplicate_tail_max_probability_abs: f64,
    first_visible_context_max_abs: Option<f64>,
    raw: RawArm,
    l3: SketchArm<PREFIX_TABLES>,
    l6_draws: Vec<NestedArm>,
}

impl Head<'_> {
    pub(in crate::spec::probe) fn nested_l6_row(
        &self,
        position: usize,
        directions: &Directions,
        sketch: &NestedSketch<'_>,
    ) -> Result<NestedRow, Box<dyn Error>> {
        let visible = position + 1;
        let axes = self.axes(position, directions);
        let (raw_probability, log_partition) = softmax(&axes.raw, 1.0);
        if raw_probability.iter().any(|&p| !p.is_finite() || p < 0.0) {
            return Err("nested sketch raw softmax weights are nonfinite or negative".into());
        }
        let raw = self.probability_distribution(raw_probability, log_partition);
        let raw = RawArm {
            context: raw.context.expect("raw softmax defines context"),
            positive_keys: raw.probabilities.iter().filter(|&&p| p > 0.0).count(),
            log_partition,
        };
        if !log_partition.is_finite() || raw.context.iter().any(|x| !x.is_finite()) {
            return Err("nested sketch raw softmax reference is nonfinite".into());
        }

        let (prefix_bank, prefix_keys) = &sketch.prefix;
        let query = Features::new(&axes.unit_query, prefix_bank, self.width);
        let prefix = Block::new(&query, prefix_keys, visible);
        let duplicate = self.positive_distribution(prefix.combined_affinities(&prefix));
        let baseline = self.positive_distribution(prefix.affinities.clone());
        let duplicate_context = duplicate
            .context
            .as_ref()
            .ok_or("duplicate tail has undefined context")?;
        let baseline_context = baseline
            .context
            .as_ref()
            .ok_or("saved L3 has undefined context")?;
        let duplicate_tail_max_context_abs =
            context_error(duplicate_context, baseline_context).max_abs;
        let duplicate_tail_max_probability_abs = duplicate
            .probabilities
            .iter()
            .zip(&baseline.probabilities)
            .map(|(&duplicated, &base)| (duplicated - base).abs())
            .fold(0.0, f64::max);
        if duplicate_tail_max_context_abs > key_norm::TIE_TOLERANCE
            || duplicate_tail_max_probability_abs > key_norm::TIE_TOLERANCE
            || duplicate_context.iter().any(|x| !x.is_finite())
            || duplicate.probabilities.iter().any(|p| !p.is_finite())
            || duplicate
                .probabilities
                .iter()
                .map(|&p| p > 0.0)
                .ne(baseline.probabilities.iter().map(|&p| p > 0.0))
        {
            return Err(
                "duplicate nested tail changed the normalized L3 readout or support".into(),
            );
        }
        let l3 = SketchArm::checked(baseline, &raw, prefix.table_masses, visible)?;

        let mut source_context_abs_error = 0.0f64;
        let mut source_context_bound_ratio = 0.0f64;
        for (&reference, &actual) in l3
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
            return Err(format!("nested sketch saved L3 FP64 context differs from ordinary FP32 source; bound ratio {source_context_bound_ratio}").into());
        }

        let mut l6_draws = Vec::with_capacity(sketch.tails.len());
        for &(seed, bank, ref keys) in &sketch.tails {
            let query = Features::new(&axes.unit_query, bank, self.width);
            let tail = Block::new(&query, keys, visible);
            let nested = self.positive_distribution(prefix.combined_affinities(&tail));
            let table_masses = std::array::from_fn(|table| {
                if table < TABLES {
                    prefix.table_masses[table]
                } else {
                    tail.table_masses[table - TABLES]
                }
            });
            let sketch = SketchArm::checked(nested, &raw, table_masses, visible)?;
            let delta_mean_mass_per_table = sketch.mean_mass_per_table - l3.mean_mass_per_table;
            l6_draws.push(NestedArm {
                seed,
                sketch,
                delta_mean_mass_per_table,
            });
        }
        let first_visible_context_max_abs = (position == 0).then(|| {
            let expected = self
                .row(self.value, 0)
                .iter()
                .map(|&value| f64::from(value))
                .collect::<Vec<_>>();
            l6_draws
                .iter()
                .map(|draw| draw.sketch.context.as_slice())
                .chain([
                    raw.context.as_slice(),
                    l3.context.as_slice(),
                    duplicate_context.as_slice(),
                ])
                .map(|context| context_error(context, &expected).max_abs)
                .fold(0.0, f64::max)
        });
        if first_visible_context_max_abs.is_some_and(|delta| delta > key_norm::TIE_TOLERANCE) {
            return Err(
                "nested sketch first visible context differs from its only visible value".into(),
            );
        }
        Ok(NestedRow {
            query_row: position,
            visible_keys: visible,
            source_context_abs_error,
            source_context_bound_ratio,
            same_positive_support: true,
            duplicate_tail_max_context_abs,
            duplicate_tail_max_probability_abs,
            first_visible_context_max_abs,
            raw,
            l3,
            l6_draws,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dense_assignment(direction: [f64; 2], plane_table: &[f32; 6], beta: f64) -> [f64; 8] {
        let corner_scores: [f64; 8] = std::array::from_fn(|slot| {
            let mut sum = 0.0;
            for bit in 0..3 {
                let projection = direction[0] * f64::from(plane_table[2 * bit])
                    + direction[1] * f64::from(plane_table[2 * bit + 1]);
                let sign = if slot & (4 >> bit) == 0 { -1.0 } else { 1.0 };
                sum += sign * projection.tanh();
            }
            sum * beta
        });
        let biggest = corner_scores.into_iter().fold(f64::NEG_INFINITY, f64::max);
        let exp = corner_scores.map(|value| (value - biggest).exp());
        let normalizer = exp.into_iter().sum::<f64>();
        exp.map(|weight| weight / normalizer)
    }

    #[test]
    fn nested_l6_matches_independent_six_table_oracle_with_causal_invariance() {
        let prefix = SketchBank {
            planes: [
                [0.4, 1.7, -0.8, 0.2, 0.4, -1.1],
                [1.2, 0.1, -0.4, 0.2, 0.5, 1.0],
                [-1.1, 0.6, 0.5, -1.9, 1.3, -0.2],
            ]
            .concat(),
            beta: 0.87,
        };
        let tail = SketchBank {
            planes: [
                [1.1, -0.5, -0.1, -0.9, 0.5, -0.2],
                [-1.2, 0.3, 0.4, 0.2, -0.5, 1.5],
                [1.3, -0.5, -0.3, -1.2, 1.2, 0.2],
            ]
            .concat(),
            beta: prefix.beta,
        };
        let all_planes = [prefix.planes.as_slice(), tail.planes.as_slice()].concat();
        let masses: [[f64; 2]; TOTAL_TABLES] = std::array::from_fn(|table| {
            let plane_table = &all_planes.as_chunks::<6>().0[table];
            let beta = f64::from(prefix.beta);
            let query = dense_assignment([1.0, 0.0], plane_table, beta);
            [[1.0, 0.0], [0.0, -1.0]].map(|key| {
                let key = dense_assignment(key, plane_table, beta);
                query.into_iter().zip(key).map(|(q, k)| q * k).sum::<f64>()
            })
        });
        let expected_context = |tables: &[[f64; 2]]| {
            let all = tables.iter().flatten().sum::<f64>();
            let second = tables.iter().map(|mass| mass[1]).sum::<f64>() / all;
            [2.0 + second, -3.0 + 2.0 * second]
        };
        let expected_l3 = expected_context(&masses[..3]);
        let expected_l6 = expected_context(&masses);
        assert!((expected_l3[0] - expected_l6[0]).abs() > 1e-4);
        let tails = [(42, tail)];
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
            let sketch = NestedSketch::new(&directions, 2, &prefix, &tails);
            head.nested_l6_row(position, &directions, &sketch).unwrap()
        };
        let row = evaluate(1, 3.0);
        assert!(row.same_positive_support);
        assert_eq!(row.duplicate_tail_max_context_abs, 0.0);
        assert_eq!(row.duplicate_tail_max_probability_abs, 0.0);
        let draw = &row.l6_draws[0];
        assert_eq!(draw.seed, 42);
        assert_eq!(draw.sketch.positive_keys, 2);
        let difference = |actual: &[f64], expected: &[f64]| context_error(actual, expected).max_abs;
        assert!(difference(&row.l3.context, &expected_l3) < 3e-15);
        assert!(difference(&draw.sketch.context, &expected_l6) < 3e-15);
        let expected_table_masses = masses.map(|[first, second]| first + second);
        assert!(difference(&draw.sketch.table_masses, &expected_table_masses) < 4e-15);
        assert_eq!(&draw.sketch.table_masses[..3], &row.l3.table_masses);
        assert_eq!(
            serde_json::to_value(row).unwrap(),
            serde_json::to_value(evaluate(1, 1e5)).unwrap()
        );
        let first = evaluate(0, 1e5);
        assert_eq!(first.raw.context, [2.0, -3.0]);
        assert_eq!(first.first_visible_context_max_abs, Some(0.0));
    }
}
