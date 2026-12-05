//! FP64 common rotation of post-RoPE projections with frozen values and sketch planes.

use super::*;

pub(in crate::spec::probe) const RAW_BOUND: f64 = 1e-10;
pub(in crate::spec::probe) const NATIVE_BOUND: f64 = 6e-5;

pub(in crate::spec::probe) struct PairRotation {
    coefficients: Vec<(f64, f64)>,
}

impl PairRotation {
    pub(in crate::spec::probe) fn new(
        rotary_dim: usize,
        base: f32,
        shift: usize,
    ) -> Result<Self, Box<dyn Error>> {
        if rotary_dim == 0 || !rotary_dim.is_multiple_of(2) || !base.is_finite() || base <= 0.0 {
            return Err(
                "RoPE shift requires a full even rotary dimension and positive base".into(),
            );
        }
        let coefficients: Vec<_> = (0..rotary_dim / 2)
            .map(|pair| {
                let exponent = -((2 * pair) as f64) / rotary_dim as f64;
                (shift as f64 * f64::from(base).powf(exponent)).sin_cos()
            })
            .collect();
        if coefficients
            .iter()
            .any(|&(sin, cos)| !sin.is_finite() || !cos.is_finite())
        {
            return Err("RoPE shift produced nonfinite pair coefficients".into());
        }
        Ok(Self { coefficients })
    }

    pub(super) fn apply(&self, row: &[impl Copy + Into<f64>]) -> Vec<f64> {
        let (pairs, tail) = row.as_chunks::<2>();
        assert!(tail.is_empty());
        assert_eq!(pairs.len(), self.coefficients.len());
        pairs
            .iter()
            .zip(&self.coefficients)
            .flat_map(|(&[even, odd], &(sin, cos))| {
                let (even, odd) = (even.into(), odd.into());
                [even * cos - odd * sin, even * sin + odd * cos]
            })
            .collect()
    }
}

pub(super) fn unit_direction(row: &[f64]) -> Vec<f64> {
    let norm = dot(row, row).sqrt();
    if norm == 0.0 {
        row.to_vec()
    } else {
        row.iter().map(|&value| value / norm).collect()
    }
}

pub(in crate::spec::probe) struct ShiftedKeys<'a> {
    rotation: &'a PairRotation,
    keys: Vec<Vec<f64>>,
    sketch: SketchRows,
}

impl<'a> ShiftedKeys<'a> {
    pub(in crate::spec::probe) fn new(
        head: &Head<'_>,
        rotation: &'a PairRotation,
        bank: &SketchBank,
    ) -> Self {
        let keys: Vec<_> = head
            .key
            .chunks_exact(head.width)
            .map(|key| rotation.apply(key))
            .collect();
        let sketch = SketchRows {
            keys: keys
                .iter()
                .map(|key| Features::new(&unit_direction(key), bank, head.width))
                .collect(),
        };
        Self {
            rotation,
            keys,
            sketch,
        }
    }
}

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
pub(in crate::spec::probe) struct HeadEvidence {
    head: usize,
    raw_dot_bound_ratio_256: f64,
    raw_dot_bound_ratio_1024: f64,
    raw_context_bound_ratio_256: f64,
    raw_context_bound_ratio_1024: f64,
    native_context_bound_ratio: f64,
    sketch_context_l2_256: f64,
    sketch_context_l2_1024: f64,
}

pub(in crate::spec::probe) struct HeadReplay {
    pub(in crate::spec::probe) evidence: HeadEvidence,
    pub(in crate::spec::probe) replacement: [Vec<f32>; 4],
}

pub(super) fn bound_ratio(candidate: &[f64], reference: &[f64]) -> f64 {
    candidate
        .iter()
        .zip(reference)
        .map(|(&actual, &reference)| (actual - reference).abs() / (1.0 + reference.abs()))
        .fold(0.0, f64::max)
}

impl Head<'_> {
    pub(super) fn raw_context(&self, dots: &[f64]) -> Result<Vec<f64>, Box<dyn Error>> {
        let (probabilities, log_partition) = softmax(dots, (self.width as f64).sqrt().recip());
        if !log_partition.is_finite() {
            return Err("RoPE-shift raw scores require a finite log-partition".into());
        }
        finite_context(self.probability_distribution(probabilities, log_partition))
    }

    fn sketch_context(
        &self,
        query: &[f64],
        keys: &[Features],
        bank: &SketchBank,
    ) -> Result<Vec<f64>, Box<dyn Error>> {
        let query = Features::new(query, bank, self.width);
        self.positive_sketch_context(keys.iter().map(|key| query.soft_overlap(key)).collect())
    }

    pub(super) fn positive_sketch_context(
        &self,
        affinity: Vec<f64>,
    ) -> Result<Vec<f64>, Box<dyn Error>> {
        if affinity
            .iter()
            .any(|&weight| !weight.is_finite() || weight <= 0.0)
        {
            return Err(
                "RoPE-shift sketch requires finite positive overlap on every visible key".into(),
            );
        }
        finite_context(self.positive_distribution(affinity))
    }

    pub(in crate::spec::probe) fn rope_shift(
        &self,
        head: usize,
        position: usize,
        sketch: &SketchRows,
        shifted: &[ShiftedKeys<'_>; 2],
        bank: &SketchBank,
    ) -> Result<HeadReplay, Box<dyn Error>> {
        let query = self.row(self.query, position);
        let raw_dots: Vec<_> = self
            .key
            .chunks_exact(self.width)
            .take(position + 1)
            .map(|key| dot_f32(query, key))
            .collect();
        let raw_unshifted = self.raw_context(&raw_dots)?;
        let reference = self.sketch_context(&unit(query).0, &sketch.keys[..=position], bank)?;
        let native = self.row(self.source_context, position);
        if native.iter().any(|value| !value.is_finite()) {
            return Err("RoPE-shift source context was nonfinite".into());
        }
        let native_f64: Vec<_> = native.iter().map(|&value| f64::from(value)).collect();
        let native_context_bound_ratio = bound_ratio(&native_f64, &reference);
        if native_context_bound_ratio > NATIVE_BOUND {
            return Err(format!("RoPE-shift unshifted sketch disagrees with source context: {native_context_bound_ratio}").into());
        }

        let measure_shift = |shift: &ShiftedKeys<'_>| {
            let query = shift.rotation.apply(query);
            let dots: Vec<_> = shift.keys[..=position]
                .iter()
                .map(|key| dot(&query, key))
                .collect();
            let raw = self.raw_context(&dots)?;
            let sketch = self.sketch_context(
                &unit_direction(&query),
                &shift.sketch.keys[..=position],
                bank,
            )?;
            let dot_ratio = bound_ratio(&dots, &raw_dots);
            let context_ratio = bound_ratio(&raw, &raw_unshifted);
            if dot_ratio > RAW_BOUND || context_ratio > RAW_BOUND {
                return Err(format!("common RoPE shift failed raw invariance: dot {dot_ratio}, context {context_ratio}").into());
            }
            Ok::<_, Box<dyn Error>>((raw, sketch, dot_ratio, context_ratio))
        };
        let (raw_256, sketch_256, raw_dot_bound_ratio_256, raw_context_bound_ratio_256) =
            measure_shift(&shifted[0])?;
        let (raw_1024, sketch_1024, raw_dot_bound_ratio_1024, raw_context_bound_ratio_1024) =
            measure_shift(&shifted[1])?;
        let sketch_context_l2_256 = context_error(&sketch_256, &reference).l2;
        let sketch_context_l2_1024 = context_error(&sketch_1024, &reference).l2;

        let replacement = if position == 0 {
            let first_value: Vec<_> = self
                .row(self.value, 0)
                .iter()
                .map(|&value| f64::from(value))
                .collect();
            if [
                &reference,
                &raw_unshifted,
                &raw_256,
                &raw_1024,
                &sketch_256,
                &sketch_1024,
            ]
            .into_iter()
            .any(|context| context != &first_value)
            {
                return Err("RoPE shift changed a single-key normalized context".into());
            }
            // All interventions are identity at one key. Replay the same saved FP32
            // rounding as ordinary attention so the downstream control is exact.
            std::array::from_fn(|_| native.to_vec())
        } else {
            let round = |context: Vec<f64>| context.into_iter().map(|value| value as f32).collect();
            let replace_sketch = |context: Vec<f64>| {
                round(
                    context
                        .into_iter()
                        .zip(&reference)
                        .zip(&native_f64)
                        .map(|((candidate, reference), native)| native + (candidate - reference))
                        .collect(),
                )
            };
            [
                round(raw_unshifted),
                round(raw_1024),
                replace_sketch(sketch_1024),
                replace_sketch(sketch_256),
            ]
        };
        if replacement.iter().flatten().any(|value| !value.is_finite()) {
            return Err("RoPE-shift replay context must remain finite in FP32".into());
        }
        Ok(HeadReplay {
            evidence: HeadEvidence {
                head,
                raw_dot_bound_ratio_256,
                raw_dot_bound_ratio_1024,
                raw_context_bound_ratio_256,
                raw_context_bound_ratio_1024,
                native_context_bound_ratio,
                sketch_context_l2_256,
                sketch_context_l2_1024,
            },
            replacement,
        })
    }
}

fn finite_context(distribution: Distribution) -> Result<Vec<f64>, Box<dyn Error>> {
    let probabilities = &distribution.probabilities;
    distribution
        .context
        .filter(|context| context.iter().all(|x| x.is_finite()))
        .filter(|_| probabilities.iter().all(|&p| p.is_finite() && p >= 0.0))
        .filter(|_| probabilities.iter().any(|&p| p > 0.0))
        .ok_or_else(|| "RoPE-shift context must be finite with positive normalization".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotates_adjacent_full_head_pairs_with_the_verified_frequency_and_orientation() {
        let offset = 2;
        let rotation = PairRotation::new(4, 10_000.0, offset).unwrap();
        let (sin0, cos0) = (offset as f64).sin_cos();
        let (sin1, cos1) = (offset as f64 / 100.0).sin_cos();
        let actual = rotation.apply(&[1.0, 0.0, 0.0, 1.0]);
        assert!(bound_ratio(&actual, &[cos0, sin0, -sin1, cos1]) < 1e-15);
        assert!(PairRotation::new(3, 10_000.0, offset).is_err());
        assert!(PairRotation::new(4, 0.0, offset).is_err());

        let q = [2.0, -3.0, 4.0, 8.0];
        let k = [-1.0, 5.0, 6.0, -4.0];
        let rotated_q = rotation.apply(&q);
        let rotated_k = rotation.apply(&k);
        let reference = dot_f32(&q, &k);
        assert!((dot(&rotated_q, &rotated_k) - reference).abs() < 1e-14);
        assert!((dot(&rotated_q, &k.map(f64::from)) - reference).abs() > 1.0);
    }

    #[test]
    fn common_rotation_preserves_raw_causal_context_and_can_change_the_frozen_sketch() {
        let dimension = 2;
        let bank = SketchBank {
            beta: 1.3,
            planes: [
                [1.0, 0.0],
                [0.0, 1.0],
                [1.0, 0.3],
                [1.0, -0.2],
                [-0.8, 1.0],
                [0.1, -0.6],
                [0.7, 0.8],
                [-0.9, -0.8],
                [1.0, 0.5],
            ]
            .concat(),
        };
        let rotations = [
            PairRotation::new(dimension, 10_000.0, 256).unwrap(),
            PairRotation::new(dimension, 10_000.0, 1024).unwrap(),
        ];
        let q = [3.0, 1.0];
        let k = [[1.0, 0.0], [0.0, 2.0]];
        let v = [[2.0, -1.0], [-3.0, 4.0]];
        let explicit_sketch = |q: [f64; 2], k: [[f64; 2]; 2]| {
            // Enumerate all eight signed corner scores, independently of the bit-product overlap.
            let slots = |row: [f64; 2], planes: &[f32]| {
                let norm = row[0].hypot(row[1]);
                let (planes, tail) = planes.as_chunks::<2>();
                assert!(tail.is_empty());
                let probabilities: [f64; 8] = std::array::from_fn(|slot| {
                    let score: f64 = planes
                        .iter()
                        .enumerate()
                        .map(|(bit, plane)| {
                            let direction = if slot & (1 << bit) == 0 { -1.0 } else { 1.0 };
                            let dot = row[0] * f64::from(plane[0]) + row[1] * f64::from(plane[1]);
                            direction * f64::from(bank.beta) * (dot / norm).tanh()
                        })
                        .sum();
                    score.exp()
                });
                let total: f64 = probabilities.iter().sum();
                probabilities.map(|p| p / total)
            };
            let (tables, tail) = bank.planes.as_chunks::<6>();
            assert!(tail.is_empty());
            let affinity = k.map(|key| {
                tables
                    .iter()
                    .map(|table| dot(&slots(q, table), &slots(key, table)))
                    .sum::<f64>()
            });
            std::array::from_fn::<_, 2, _>(|d| {
                (affinity[0] * f64::from(v[0][d]) + affinity[1] * f64::from(v[1][d]))
                    / (affinity[0] + affinity[1])
            })
        };
        let reference = explicit_sketch(q.map(f64::from), k.map(|key| key.map(f64::from)));
        let run = |query, suffix| {
            let layer = ProjectedLayer {
                query: [[1.0, 0.0], q, [suffix, suffix]].concat(),
                key: [k[0], k[1], [suffix, -suffix]].concat(),
                value: [v[0], v[1], [-suffix, suffix]].concat(),
                source_context: [
                    2.0f32.next_up(),
                    -1.0,
                    reference[0] as f32,
                    reference[1] as f32,
                    0.0,
                    0.0,
                ]
                .to_vec(),
            };
            let head = Head::new(&layer, [1, 3, dimension], 0);
            let sketch = SketchRows::new(&head.directions(), &bank, dimension);
            let shifted = rotations
                .each_ref()
                .map(|rotation| ShiftedKeys::new(&head, rotation, &bank));
            head.rope_shift(0, query, &sketch, &shifted, &bank).unwrap()
        };
        let row = run(1, 0.5);
        let changed_suffix = run(1, f32::MAX / 2.0);
        assert_eq!(row.replacement, changed_suffix.replacement);
        assert_eq!(row.replacement[0], row.replacement[1]);
        assert!(row.evidence.raw_context_bound_ratio_1024 < 1e-14);
        assert!(row.evidence.raw_context_bound_ratio_256 < 1e-14);
        assert!(row.evidence.sketch_context_l2_1024 > 0.01);
        assert!(row.evidence.sketch_context_l2_256 > 0.01);
        for (offset, arm) in [(1024.0_f64, 2), (256.0_f64, 3)] {
            let (sin, cos) = offset.sin_cos();
            let rotate = |[x, y]: [f32; 2]| {
                let (x, y) = (f64::from(x), f64::from(y));
                [cos * x - sin * y, sin * x + cos * y]
            };
            let rotated = explicit_sketch(rotate(q), k.map(rotate));
            let expected = std::array::from_fn::<_, 2, _>(|i| {
                (f64::from(reference[i] as f32) + (rotated[i] - reference[i])) as f32
            });
            assert_eq!(row.replacement[arm], expected);
        }

        let first = run(0, f32::MAX / 2.0);
        let saved = [2.0f32.next_up(), -1.0];
        assert!(first.replacement.iter().all(|arm| arm == &saved));
        assert_eq!(first.evidence.sketch_context_l2_1024, 0.0);
        assert_eq!(first.evidence.sketch_context_l2_256, 0.0);
    }
}
