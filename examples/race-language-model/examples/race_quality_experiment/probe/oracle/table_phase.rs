//! Rotate a fixed three-table bank and compare it with the native bank on the same prefix.

use super::*;
use crate::spec::{ROPE_AUXILIARY_SHIFT, ROPE_PRIMARY_SHIFT};
use rope_shift::{NATIVE_BOUND, PairRotation, RAW_BOUND, bound_ratio, unit_direction};

pub(in crate::spec::probe) const TABLE_PHASES: [usize; TABLES] =
    [0, ROPE_AUXILIARY_SHIFT, ROPE_PRIMARY_SHIFT];

pub(in crate::spec::probe) struct PhaseBank {
    pub(in crate::spec::probe) candidate_planes: Vec<f64>,
    pub(in crate::spec::probe) plane_norm_scaled_error: f64,
    co_rotated_planes: Vec<f64>,
    common: PairRotation,
}

impl PhaseBank {
    pub(in crate::spec::probe) fn new(
        native: &SketchBank,
        width: usize,
        base: f32,
    ) -> Result<Self, Box<dyn Error>> {
        if PLANES.checked_mul(width) != Some(native.planes.len())
            || native.planes.iter().any(|x| !x.is_finite())
        {
            return Err("table phase requires a finite native P3/L3 plane bank".into());
        }

        let common = PairRotation::new(width, base, TABLE_PHASES[2])?;
        let auxiliary = PairRotation::new(width, base, TABLE_PHASES[1])?;
        let mut tables = native.planes.chunks_exact(BITS * width);
        let mut candidate_planes: Vec<_> = tables
            .next()
            .unwrap()
            .iter()
            .map(|&x| f64::from(x))
            .collect();
        for (table, rotation) in tables.zip([&auxiliary, &common]) {
            candidate_planes.extend(
                table
                    .chunks_exact(width)
                    .flat_map(|plane| rotation.apply(plane)),
            );
        }
        let co_rotated_planes: Vec<_> = candidate_planes
            .chunks_exact(width)
            .flat_map(|plane| common.apply(plane))
            .collect();

        let norms = |planes: &[f64]| {
            planes
                .chunks_exact(width)
                .map(|plane| dot(plane, plane).sqrt())
                .collect::<Vec<_>>()
        };
        let native_norms: Vec<_> = native
            .planes
            .chunks_exact(width)
            .map(|plane| dot_f32(plane, plane).sqrt())
            .collect();
        let plane_norm_scaled_error = bound_ratio(&norms(&candidate_planes), &native_norms)
            .max(bound_ratio(&norms(&co_rotated_planes), &native_norms));
        if plane_norm_scaled_error > RAW_BOUND {
            return Err(format!(
                "table phase changed native plane norms: {plane_norm_scaled_error}"
            )
            .into());
        }
        Ok(Self {
            candidate_planes,
            plane_norm_scaled_error,
            co_rotated_planes,
            common,
        })
    }

    fn features(direction: &[f64], planes: &[f64], beta: f32) -> Features {
        let width = direction.len();
        let projections =
            std::array::from_fn(|i| dot(direction, &planes[i * width..(i + 1) * width]));
        Features::from_logits(
            Features::hard_corner(projections),
            projections.map(|x| f64::from(beta) * x.tanh()),
        )
    }

    fn row(&self, row: &[f32], native: &SketchBank, width: usize) -> PhaseRow {
        let original_direction = unit(row).0;
        let shifted = self.common.apply(row);
        let shifted_direction = unit_direction(&shifted);
        let use_bank = |direction, planes| Self::features(direction, planes, native.beta);
        PhaseRow {
            shifted,
            assignment: [
                Features::new(&original_direction, native, width),
                use_bank(&original_direction, &self.candidate_planes),
                Features::new(&shifted_direction, native, width),
                use_bank(&shifted_direction, &self.candidate_planes),
                use_bank(&shifted_direction, &self.co_rotated_planes),
            ],
        }
    }
}

pub(in crate::spec::probe) struct PhaseRow {
    shifted: Vec<f64>,
    // Native zero, candidate zero, native shifted, candidate shifted, co-rotation control.
    assignment: [Features; 5],
}

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
pub(in crate::spec::probe) struct HeadEvidence {
    head: usize,
    raw_dot_scaled_error: f64,
    raw_context_scaled_error: f64,
    co_rotation_affinity_scaled_error: f64,
    co_rotation_context_scaled_error: f64,
    native_context_scaled_error: f64,
    candidate_zero_context_l2: f64,
    native_shift_context_l2: f64,
    candidate_shift_context_l2: f64,
}

pub(in crate::spec::probe) struct HeadReplay {
    pub(in crate::spec::probe) evidence: HeadEvidence,
    pub(in crate::spec::probe) replacement: [Vec<f32>; 4],
}

impl Head<'_> {
    pub(in crate::spec::probe) fn phase_keys(
        &self,
        phase_bank: &PhaseBank,
        native: &SketchBank,
    ) -> Vec<PhaseRow> {
        self.key
            .chunks_exact(self.width)
            .map(|key| phase_bank.row(key, native, self.width))
            .collect()
    }

    pub(in crate::spec::probe) fn table_phase(
        &self,
        head: usize,
        position: usize,
        phase_bank: &PhaseBank,
        native: &SketchBank,
        keys: &[PhaseRow],
    ) -> Result<HeadReplay, Box<dyn Error>> {
        let original_query = self.row(self.query, position);
        let query = phase_bank.row(original_query, native, self.width);
        let mut affinities: [_; 5] = std::array::from_fn(|_| Vec::with_capacity(position + 1));
        let mut native_dots = Vec::with_capacity(position + 1);
        let mut shifted_dots = Vec::with_capacity(position + 1);
        for (original_key, key) in self.key.chunks_exact(self.width).zip(&keys[..=position]) {
            native_dots.push(dot_f32(original_query, original_key));
            shifted_dots.push(dot(&query.shifted, &key.shifted));
            for (out, (query, key)) in affinities
                .iter_mut()
                .zip(query.assignment.iter().zip(&key.assignment))
            {
                out.push(query.soft_overlap(key));
            }
        }

        let [
            native_zero,
            candidate_zero,
            native_shift,
            candidate_shift,
            co_rotated,
        ] = affinities;
        let co_rotation_affinity_scaled_error = bound_ratio(&co_rotated, &candidate_zero);
        let native_zero = self.positive_sketch_context(native_zero)?;
        let candidate_zero = self.positive_sketch_context(candidate_zero)?;
        let native_shift = self.positive_sketch_context(native_shift)?;
        let candidate_shift = self.positive_sketch_context(candidate_shift)?;
        let co_rotated = self.positive_sketch_context(co_rotated)?;
        let raw_zero = self.raw_context(&native_dots)?;
        let raw_shift = self.raw_context(&shifted_dots)?;

        let raw_dot_scaled_error = bound_ratio(&shifted_dots, &native_dots);
        let raw_context_scaled_error = bound_ratio(&raw_shift, &raw_zero);
        if raw_dot_scaled_error.max(raw_context_scaled_error) > RAW_BOUND {
            return Err(format!("table phase raw invariance failed: dots {raw_dot_scaled_error}, context {raw_context_scaled_error}").into());
        }
        let co_rotation_context_scaled_error = bound_ratio(&co_rotated, &candidate_zero);
        if co_rotation_affinity_scaled_error.max(co_rotation_context_scaled_error) > RAW_BOUND {
            return Err(format!("table phase co-rotation failed: affinity {co_rotation_affinity_scaled_error}, context {co_rotation_context_scaled_error}").into());
        }

        let saved = self.row(self.source_context, position);
        if saved.iter().any(|x| !x.is_finite()) {
            return Err("table phase saved source context was nonfinite".into());
        }
        let saved_f64: Vec<_> = saved.iter().map(|&x| f64::from(x)).collect();
        let native_context_scaled_error = bound_ratio(&saved_f64, &native_zero);
        if native_context_scaled_error > NATIVE_BOUND {
            return Err(format!("table phase native FP64 reference disagrees with saved context: {native_context_scaled_error}").into());
        }

        let evidence = HeadEvidence {
            head,
            raw_dot_scaled_error,
            raw_context_scaled_error,
            co_rotation_affinity_scaled_error,
            co_rotation_context_scaled_error,
            native_context_scaled_error,
            candidate_zero_context_l2: context_error(&candidate_zero, &native_zero).l2,
            native_shift_context_l2: context_error(&native_shift, &native_zero).l2,
            candidate_shift_context_l2: context_error(&candidate_shift, &candidate_zero).l2,
        };
        let replacement = if position == 0 {
            let value = self.row(self.value, 0);
            if [
                &native_zero,
                &candidate_zero,
                &native_shift,
                &candidate_shift,
                &co_rotated,
                &raw_zero,
                &raw_shift,
            ]
            .into_iter()
            .any(|context| context.iter().zip(value).any(|(&a, &v)| a != f64::from(v)))
            {
                return Err("table phase changed a single-key normalized context".into());
            }
            std::array::from_fn(|_| saved.to_vec())
        } else {
            let anchored = |context: Vec<f64>| {
                context
                    .into_iter()
                    .zip(&native_zero)
                    .zip(&saved_f64)
                    .map(|((candidate, reference), saved)| (saved + (candidate - reference)) as f32)
                    .collect()
            };
            [
                anchored(candidate_zero),
                anchored(native_shift),
                anchored(candidate_shift),
                raw_zero.into_iter().map(|x| x as f32).collect(),
            ]
        };
        if replacement.iter().flatten().any(|x| !x.is_finite()) {
            return Err("table phase replay context must remain finite in FP32".into());
        }
        Ok(HeadReplay {
            evidence,
            replacement,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phase_bank_rotates_only_the_intended_tables_in_the_positive_rope_orientation() {
        let native = SketchBank {
            beta: 1.1,
            planes: (1..=36).map(|x| x as f32 / 10.0).collect(),
        };
        let bank = PhaseBank::new(&native, 4, 10_000.0).unwrap();
        for (table, phase) in [0.0f64, 256.0, 1024.0].into_iter().enumerate() {
            for plane in 0..3 {
                let start = (table * 3 + plane) * 4;
                let row = &native.planes[start..start + 4];
                let (sin0, cos0) = phase.sin_cos();
                let (sin1, cos1) = (phase / 100.0).sin_cos();
                let [a, b, c, d] = std::array::from_fn(|i| f64::from(row[i]));
                let expected = [
                    a * cos0 - b * sin0,
                    a * sin0 + b * cos0,
                    c * cos1 - d * sin1,
                    c * sin1 + d * cos1,
                ];
                assert!(bound_ratio(&bank.candidate_planes[start..start + 4], &expected) < 1e-14);
                if table == 0 {
                    assert_eq!(&bank.candidate_planes[start..start + 4], &expected);
                }
            }
        }
        assert!(bank.plane_norm_scaled_error < 1e-14);
        assert!(PhaseBank::new(&native, 2, 10_000.0).is_err());
    }

    #[test]
    fn phase_context_uses_one_shared_prefix_denominator_and_requires_co_rotation() {
        let native = SketchBank {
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
        let q = [3.0f32, 1.0];
        let k = [[1.0f32, 0.0], [0.0, 2.0]];
        let v = [[2.0f32, -1.0], [-3.0, 4.0]];
        let explicit = |q: [f64; 2], k: [[f64; 2]; 2], phases: [f64; 3]| {
            let (tables, tail) = native.planes.as_chunks::<6>();
            assert!(tail.is_empty());
            let mut weights = [0.0; 2];
            for (table, angle) in tables.iter().zip(phases) {
                let (sin, cos) = angle.sin_cos();
                let corner = |row: [f64; 2]| {
                    let r = row[0].hypot(row[1]);
                    let [a, b, c, d, e, f] = table.map(f64::from);
                    let planes = [[a, b], [c, d], [e, f]];
                    let scores: [f64; 8] = std::array::from_fn(|slot| {
                        planes
                            .into_iter()
                            .enumerate()
                            .map(|(bit, [x, y])| {
                                let sign = if slot & (1 << bit) == 0 { -1.0 } else { 1.0 };
                                let plane = [x * cos - y * sin, x * sin + y * cos];
                                sign * f64::from(native.beta) * (dot(&row, &plane) / r).tanh()
                            })
                            .sum::<f64>()
                            .exp()
                    });
                    let total: f64 = scores.iter().sum();
                    scores.map(|score| score / total)
                };
                let query = corner(q);
                for (weight, key) in weights.iter_mut().zip(k) {
                    *weight += dot(&query, &corner(key));
                }
            }
            std::array::from_fn::<_, 2, _>(|i| {
                (weights[0] * f64::from(v[0][i]) + weights[1] * f64::from(v[1][i]))
                    / (weights[0] + weights[1])
            })
        };
        let q64 = q.map(f64::from);
        let k64 = k.map(|row| row.map(f64::from));
        let reference = explicit(q64, k64, [0.0; 3]);
        let saved = reference.map(|x| (x as f32).next_up());
        let mut phase_bank = PhaseBank::new(&native, 2, 10_000.0).unwrap();
        let run = |phase_bank: &PhaseBank, suffix, position| {
            let layer = ProjectedLayer {
                query: [[1.0, 0.0], q, [suffix, suffix]].concat(),
                key: [k[0], k[1], [suffix, -suffix]].concat(),
                value: [v[0], v[1], [-suffix, suffix]].concat(),
                source_context: [[2.0f32.next_up(), -1.0], saved, [0.0, 0.0]].concat(),
            };
            let head = Head::new(&layer, [1, 3, 2], 0);
            let keys = head.phase_keys(phase_bank, &native);
            head.table_phase(0, position, phase_bank, &native, &keys)
        };

        let row = run(&phase_bank, 0.5, 1).unwrap();
        let changed_suffix = run(&phase_bank, f32::MAX / 2.0, 1).unwrap();
        assert_eq!(row.replacement, changed_suffix.replacement);
        assert_eq!(
            serde_json::to_value(&row.evidence).unwrap(),
            serde_json::to_value(&changed_suffix.evidence).unwrap()
        );
        let (sin, cos) = 1024.0_f64.sin_cos();
        let rotate = |[x, y]: [f64; 2]| [x * cos - y * sin, x * sin + y * cos];
        let phases = [0.0, 256.0, 1024.0];
        for (arm, context) in [
            explicit(q64, k64, phases),
            explicit(rotate(q64), k64.map(rotate), [0.0; 3]),
            explicit(rotate(q64), k64.map(rotate), phases),
        ]
        .into_iter()
        .enumerate()
        {
            let expected = std::array::from_fn::<_, 2, _>(|i| {
                (f64::from(saved[i]) + (context[i] - reference[i])) as f32
            });
            assert_eq!(row.replacement[arm], expected);
        }
        assert!(row.evidence.candidate_zero_context_l2 > 1e-3);
        assert!(row.evidence.candidate_shift_context_l2 > 1e-3);
        assert!(row.evidence.raw_dot_scaled_error < 1e-14);
        assert!(row.evidence.raw_context_scaled_error < 1e-14);
        assert!(row.evidence.co_rotation_affinity_scaled_error < 1e-14);
        assert!(row.evidence.co_rotation_context_scaled_error < 1e-14);

        let first = run(&phase_bank, f32::MAX / 2.0, 0).unwrap();
        let first_saved = [2.0f32.next_up(), -1.0];
        assert!(first.replacement.iter().all(|arm| arm == &first_saved));

        phase_bank.co_rotated_planes = phase_bank.candidate_planes.clone();
        assert!(
            run(&phase_bank, 0.5, 1)
                .err()
                .unwrap()
                .to_string()
                .contains("co-rotation failed")
        );
    }
}
