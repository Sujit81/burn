//! FP64 last-layer causal mass and conditional-content attribution.

use super::*;

pub(in crate::spec::probe) const RECENT_WINDOW: usize = 64;
const CONTEXT_TOLERANCE: f64 = 6e-5;

#[derive(Clone, Copy, Serialize)]
#[serde(crate = "burn::serde")]
struct ContextMetric {
    l2_to_raw: f64,
    max_abs_to_native: f64,
}

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
pub(in crate::spec::probe) struct HeadEvidence {
    head: usize,
    native_recent_mass: f64,
    native_older_mass: f64,
    exact_recent_mass: f64,
    exact_older_mass: f64,
    source_context_bound_ratio: f64,
    recombined_context_bound_ratio: f64,
    native_context_error: ContextMetric,
    recombined_context_error: ContextMetric,
    raw_softmax_context_error: ContextMetric,
    recent_mass_only_context_error: ContextMetric,
    recent_content_only_context_error: ContextMetric,
}

pub(in crate::spec::probe) struct HeadAttribution {
    pub(in crate::spec::probe) evidence: HeadEvidence,
    pub(in crate::spec::probe) replacement: [Vec<f64>; 4],
}

impl HeadEvidence {
    pub(in crate::spec::probe) fn max_bound_ratio(&self) -> f64 {
        self.source_context_bound_ratio
            .max(self.recombined_context_bound_ratio)
    }
}

fn normalized_native(weights: &[f64]) -> Result<(f64, Vec<f64>), Box<dyn Error>> {
    let mass = weights.iter().sum::<f64>();
    if !mass.is_finite() || mass <= 0.0 || weights.iter().any(|&x| !x.is_finite() || x <= 0.0) {
        return Err(
            "recency attribution requires finite positive native affinity on visible keys".into(),
        );
    }
    Ok((mass, weights.iter().map(|weight| weight / mass).collect()))
}

fn checked_softmax(scores: &[f64]) -> Result<(Vec<f64>, f64), Box<dyn Error>> {
    let (weights, log_partition) = softmax(scores, 1.0);
    if !log_partition.is_finite()
        || weights.iter().any(|&x| !x.is_finite() || x < 0.0)
        || weights.iter().all(|&x| x == 0.0)
    {
        return Err(
            "recency attribution requires a finite Exact branch with positive normalization".into(),
        );
    }
    Ok((weights, log_partition))
}

fn combine(older: Option<&[f64]>, recent: &[f64], recent_mass: f64) -> Vec<f64> {
    older.map_or_else(
        || recent.to_vec(),
        |older| {
            older
                .iter()
                .zip(recent)
                .map(|(&past, &local)| (1.0 - recent_mass) * past + recent_mass * local)
                .collect()
        },
    )
}

fn bound_ratio(actual: &[f64], reference: &[f64]) -> f64 {
    actual
        .iter()
        .zip(reference)
        .map(|(&a, &r)| (a - r).abs() / (CONTEXT_TOLERANCE * (1.0 + r.abs())))
        .fold(0.0, f64::max)
}

impl Head<'_> {
    pub(in crate::spec::probe) fn recency_attribution(
        &self,
        head: usize,
        position: usize,
        directions: &Directions,
        sketch: &SketchRows,
        bank: &SketchBank,
    ) -> Result<HeadAttribution, Box<dyn Error>> {
        let axes = self.axes(position, directions);
        let visible = position + 1;
        let first_recent = visible.saturating_sub(RECENT_WINDOW);
        let query = Features::new(&axes.unit_query, bank, self.width);
        let affinities: Vec<_> = sketch.keys[..visible]
            .iter()
            .map(|key| query.soft_overlap(key))
            .collect();
        let context = |probability: Vec<f64>, start: usize| {
            Distribution::new(
                probability,
                None,
                None,
                &self.value[start * self.width..],
                self.width,
            )
            .context
            .expect("normalized visible keys define context")
        };

        let (native_mass, native_weights) = normalized_native(&affinities)?;
        let native_direct = context(native_weights, 0);
        let (raw_full, _) = checked_softmax(&axes.raw)?;
        let raw_context = context(raw_full, 0);
        let (native_recent_sum, native_recent_weights) =
            normalized_native(&affinities[first_recent..])?;
        let (raw_recent_weights, raw_recent_partition) =
            checked_softmax(&axes.raw[first_recent..])?;
        let native_recent = context(native_recent_weights, first_recent);
        let exact_recent = context(raw_recent_weights, first_recent);
        let (
            native_older,
            [native_older_mass, native_recent_mass],
            [exact_older_mass, exact_recent_mass],
        ) = if first_recent == 0 {
            (None, [0.0, 1.0], [0.0, 1.0])
        } else {
            let (native_older_sum, native_older_weights) =
                normalized_native(&affinities[..first_recent])?;
            let (_, raw_older_partition) = checked_softmax(&axes.raw[..first_recent])?;
            let (exact_masses, _) = checked_softmax(&[raw_older_partition, raw_recent_partition])?;
            (
                Some(context(native_older_weights, 0)),
                [
                    native_older_sum / native_mass,
                    native_recent_sum / native_mass,
                ],
                [exact_masses[0], exact_masses[1]],
            )
        };

        let recombined = combine(native_older.as_deref(), &native_recent, native_recent_mass);
        let recent_mass_only = combine(native_older.as_deref(), &native_recent, exact_recent_mass);
        let recent_content_only =
            combine(native_older.as_deref(), &exact_recent, native_recent_mass);
        if first_recent == 0
            && (recent_mass_only != recombined || recent_content_only != raw_context)
        {
            return Err(
                "recency attribution empty older branch did not reduce to its counterpart".into(),
            );
        }
        let ordinary: Vec<_> = self
            .row(self.source_context, position)
            .iter()
            .map(|&value| f64::from(value))
            .collect();
        if [
            &ordinary,
            &native_direct,
            &raw_context,
            &recombined,
            &recent_mass_only,
            &recent_content_only,
        ]
        .into_iter()
        .flatten()
        .any(|x| !x.is_finite())
        {
            return Err("recency attribution produced nonfinite context".into());
        }
        let source_context_bound_ratio = bound_ratio(&ordinary, &native_direct);
        let recombined_context_bound_ratio =
            bound_ratio(&recombined, &native_direct).max(bound_ratio(&ordinary, &recombined));
        if source_context_bound_ratio.max(recombined_context_bound_ratio) > 1.0 {
            return Err(format!("recency source or branch recombination exceeds FP32/FP64 context bounds: {source_context_bound_ratio} / {recombined_context_bound_ratio}").into());
        }
        let metric = |values: &[f64]| ContextMetric {
            l2_to_raw: context_error(values, &raw_context).l2,
            max_abs_to_native: context_error(values, &ordinary).max_abs,
        };
        Ok(HeadAttribution {
            evidence: HeadEvidence {
                head,
                native_recent_mass,
                native_older_mass,
                exact_recent_mass,
                exact_older_mass,
                source_context_bound_ratio,
                recombined_context_bound_ratio,
                native_context_error: metric(&ordinary),
                recombined_context_error: metric(&recombined),
                raw_softmax_context_error: metric(&raw_context),
                recent_mass_only_context_error: metric(&recent_mass_only),
                recent_content_only_context_error: metric(&recent_content_only),
            },
            replacement: [
                recombined,
                raw_context,
                recent_mass_only,
                recent_content_only,
            ],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(actual: f64, expected: f64) {
        assert!((actual - expected).abs() < 2e-14, "{actual} != {expected}");
    }

    #[test]
    fn recency_conditions_preserve_independent_mass_and_content_and_ignore_extreme_future() {
        let mass_low = 0.3_f64;
        let mass_high = 1.5_f64;
        let key_old = 3.0_f64;
        let head_dim = 2;
        let width = RECENT_WINDOW + 2;
        let beta = 1.0;
        let bank = SketchBank {
            planes: [[1.0, 0.4]; PLANES].concat(),
            beta,
        };
        let run = |future: f32, row: usize| {
            let mut query = Vec::new();
            let mut key = Vec::new();
            let mut value = Vec::new();
            let mut source_context = Vec::new();
            let mut native_sum = 0.0_f64;
            for i in 0..width {
                let (magnitude, v) = match i {
                    0 => (key_old as f32, -4.0),
                    i if i <= RECENT_WINDOW / 2 => (mass_low as f32, 0.0),
                    i if i <= RECENT_WINDOW => (mass_high as f32, 2.0),
                    _ => (future, future),
                };
                query.extend([1.5, 0.0]);
                key.extend([magnitude, 0.0]);
                value.extend([v, -v]);
                native_sum += f64::from(v);
                let context = (native_sum / (i + 1) as f64) as f32;
                source_context.extend([context, -context]);
            }
            let layer = ProjectedLayer {
                query,
                key,
                value,
                source_context,
            };
            let head = Head::new(&layer, [1, width, head_dim], 0);
            let directions = head.directions();
            let sketch = SketchRows::new(&directions, &bank, head_dim);
            head.recency_attribution(0, row, &directions, &sketch, &bank)
                .unwrap()
        };

        let row = run(5.0, RECENT_WINDOW);
        let altered = run(f32::MAX / 2.0, RECENT_WINDOW);
        assert_eq!(row.replacement, altered.replacement);
        assert_eq!(
            serde_json::to_value(&row.evidence).unwrap(),
            serde_json::to_value(&altered.evidence).unwrap()
        );

        let raw_weight = |norm| (1.5 * f64::from(norm) / 2.0f64.sqrt()).exp();
        let half = (RECENT_WINDOW / 2) as f64;
        let older = raw_weight(key_old as f32);
        let local_low = half * raw_weight(mass_low as f32);
        let local_high = half * raw_weight(mass_high as f32);
        let exact_mass = (local_low + local_high) / (older + local_low + local_high);
        let exact_content = 2.0 * local_high / (local_low + local_high);
        let p_mass = RECENT_WINDOW as f64 / (RECENT_WINDOW + 1) as f64;
        let expected = |mass: f64, content: f64| -4.0 * (1.0 - mass) + content * mass;
        close(row.evidence.native_recent_mass, p_mass);
        close(
            row.evidence.native_older_mass,
            1.0 / (RECENT_WINDOW + 1) as f64,
        );
        close(row.evidence.exact_recent_mass, exact_mass);
        close(
            row.evidence.exact_older_mass,
            older / (older + local_low + local_high),
        );
        close(row.replacement[0][0], expected(p_mass, 1.0));
        close(row.replacement[1][0], expected(exact_mass, exact_content));
        close(row.replacement[2][0], expected(exact_mass, 1.0));
        close(row.replacement[3][0], expected(p_mass, exact_content));
        assert_ne!(row.replacement[2], row.replacement[3]);

        let empty_older = run(f32::MAX / 2.0, RECENT_WINDOW - 1);
        assert_eq!(empty_older.evidence.native_recent_mass, 1.0);
        assert_eq!(empty_older.evidence.native_older_mass, 0.0);
        assert_eq!(empty_older.evidence.exact_recent_mass, 1.0);
        assert_eq!(empty_older.evidence.exact_older_mass, 0.0);
        assert_eq!(empty_older.replacement[0], empty_older.replacement[2]);
        assert_eq!(empty_older.replacement[1], empty_older.replacement[3]);
    }

    #[test]
    fn recency_reports_positive_older_mass_when_exact_recent_rounds_to_one() {
        let positions = RECENT_WINDOW + 1;
        let layer = ProjectedLayer {
            query: vec![1.0; positions],
            key: std::iter::once(1.0)
                .chain(std::iter::repeat_n(100.0, RECENT_WINDOW))
                .collect(),
            value: std::iter::once(0.0)
                .chain(std::iter::repeat_n(1.0, RECENT_WINDOW))
                .collect(),
            source_context: (0..positions).map(|i| i as f32 / (i + 1) as f32).collect(),
        };
        let bank = SketchBank {
            planes: vec![1.0; PLANES],
            beta: 1.0,
        };
        let head = Head::new(&layer, [1, positions, 1], 0);
        let directions = head.directions();
        let sketch = SketchRows::new(&directions, &bank, 1);
        let row = head
            .recency_attribution(0, RECENT_WINDOW, &directions, &sketch, &bank)
            .unwrap();
        let evidence = serde_json::to_value(row.evidence).unwrap();
        assert_eq!(evidence["exact_recent_mass"], 1.0);
        let older = evidence["exact_older_mass"].as_f64().unwrap();
        let expected = (-99.0f64).exp() / RECENT_WINDOW as f64;
        assert!(older.is_finite() && older > 0.0);
        assert!((older / expected - 1.0).abs() < 1e-13);
        assert!(evidence["native_older_mass"].as_f64().unwrap() > 0.0);
    }
}
