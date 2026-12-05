//! Independent FP64 row oracles over captured FP32 projections.

use std::error::Error;

use burn::serde::Serialize;
use race_language_model::model::quality_probe::{ProjectedLayer, SketchBank};

use super::super::Arm;
use super::key_norm;

pub(super) mod nested_l6;
pub(super) mod positive_f48;
pub(super) mod query_norm;
pub(super) mod recency;
pub(super) mod rope_shift;
pub(super) mod symmetric_beta;
pub(super) mod table_phase;

const TABLES: usize = 3;
const BITS: usize = 3;
const PLANES: usize = TABLES * BITS;

pub(super) const GAIN_MIN: f64 = 0.01;
pub(super) const GAIN_MAX: f64 = 128.0;
pub(super) const FIT_STEPS: usize = 48;

pub(super) struct Settings {
    pub(super) gain: f64,
    pub(super) source_exact: bool,
    pub(super) median_key_norm: Option<f64>,
}

pub(super) struct Head<'a> {
    query: &'a [f32],
    key: &'a [f32],
    value: &'a [f32],
    source_context: &'a [f32],
    width: usize,
}

impl<'a> Head<'a> {
    pub(super) fn new(layer: &'a ProjectedLayer, shape: [usize; 3], head: usize) -> Self {
        let [_, positions, width] = shape;
        let start = head * positions * width;
        let end = start + positions * width;
        Self {
            query: &layer.query[start..end],
            key: &layer.key[start..end],
            value: &layer.value[start..end],
            source_context: &layer.source_context[start..end],
            width,
        }
    }

    pub(super) fn directions(&self) -> Directions {
        let (keys, key_norms) = self.key.chunks_exact(self.width).map(unit).unzip();
        Directions { keys, key_norms }
    }

    pub(super) fn fit_row(&self, query: usize, directions: &Directions) -> FitRow {
        let axes = self.axes(query, directions);
        FitRow::new(&axes.raw, axes.cosine)
    }

    fn axes(&self, position: usize, directions: &Directions) -> Axes {
        let q = self.row(self.query, position);
        let (unit_query, query_norm) = unit(q);
        let raw = self
            .key
            .chunks_exact(self.width)
            .take(position + 1)
            .map(|key| dot_f32(q, key) / (self.width as f64).sqrt())
            .collect();
        let cosine = directions.keys[..=position]
            .iter()
            .map(|key| dot(&unit_query, key).clamp(-1.0, 1.0))
            .collect();
        Axes {
            raw,
            cosine,
            unit_query,
            query_norm,
        }
    }

    fn row(&self, data: &'a [f32], position: usize) -> &'a [f32] {
        &data[position * self.width..(position + 1) * self.width]
    }

    pub(super) fn measure(
        &self,
        position: usize,
        directions: &Directions,
        sketch: &SketchRows,
        bank: &SketchBank,
        settings: Settings,
    ) -> Row {
        let axes = self.axes(position, directions);
        let (raw, raw_partition) = softmax(&axes.raw, 1.0);
        let (cosine, cosine_partition) = softmax(&axes.cosine, settings.gain);
        let zero_key_count = directions.key_norms[..=position]
            .iter()
            .filter(|&&x| x == 0.0)
            .count();
        let angular = if axes.query_norm == 0.0 || zero_key_count > 0 {
            None
        } else {
            Some(
                axes.cosine
                    .iter()
                    .map(|&cos| (1.0 - cos.acos() / std::f64::consts::PI).powi(3))
                    .collect(),
            )
        };

        let q = Features::new(&axes.unit_query, bank, self.width);
        let keys = &sketch.keys[..=position];
        let hard: Vec<f64> = keys.iter().map(|key| q.hard_matches(key) as f64).collect();
        let soft: Vec<f64> = keys.iter().map(|key| q.soft_overlap(key)).collect();
        let weighted = settings.median_key_norm.map(|reference| {
            let key_weights: Vec<_> = directions.key_norms[..=position]
                .iter()
                .map(|&norm| key_norm::weight(norm, reference))
                .collect();
            let candidate = self.reweight(&soft, key_weights.iter().copied());
            let constant = self.reweight(&soft, std::iter::repeat(key_norm::CONSTANT_WEIGHT));
            (reference, key_weights, candidate, constant)
        });
        let mut occupancy = [0u8; TABLES];
        for key in keys {
            for (table, &slot) in key.corner.iter().enumerate() {
                occupancy[table] |= 1 << slot;
            }
        }
        let raw = self.probability_distribution(raw, raw_partition);
        let cosine = self.probability_distribution(cosine, cosine_partition);
        let angular = angular.map_or_else(
            || Distribution::unavailable("zero-direction", None),
            |weights| self.positive_distribution(weights),
        );
        let hard = self.positive_distribution(hard);
        let soft = self.positive_distribution(soft);
        let source = if settings.source_exact { &raw } else { &soft };
        let source_context = self
            .row(self.source_context, position)
            .iter()
            .map(|&x| f64::from(x))
            .collect::<Vec<_>>();
        let source_delta = source
            .context
            .as_ref()
            .map(|context| context_error(context, &source_context));
        let source_max_bound_ratio = source.context.as_ref().map(|context| {
            context
                .iter()
                .zip(&source_context)
                .map(|(reference, actual)| {
                    (reference - actual).abs() / (6e-5 * (1.0 + reference.abs()))
                })
                .fold(0.0, f64::max)
        });
        let edges = [
            Edge::new(
                Arm::RawDotSoftmax,
                &raw,
                Arm::CalibratedCosineSoftmax,
                &cosine,
            ),
            Edge::new(
                Arm::CalibratedCosineSoftmax,
                &cosine,
                Arm::PoweredAngular,
                &angular,
            ),
            Edge::new(Arm::PoweredAngular, &angular, Arm::FiniteHard, &hard),
            Edge::new(Arm::FiniteHard, &hard, Arm::FiniteSoft, &soft),
        ];
        let arms = [
            (Arm::RawDotSoftmax, &raw),
            (Arm::CalibratedCosineSoftmax, &cosine),
            (Arm::PoweredAngular, &angular),
            (Arm::FiniteHard, &hard),
            (Arm::FiniteSoft, &soft),
        ]
        .map(|(arm, distribution)| ArmRow::new(arm, distribution, &raw));
        let key_norm_weight = weighted.map(|(reference, key_weights, candidate, constant)| {
            KeyNormRow::new(reference, &key_weights, &soft, &candidate, &constant, &raw)
        });

        Row {
            query_row: position,
            visible_keys: position + 1,
            query_norm: axes.query_norm,
            mean_key_norm: directions.key_norms[..=position].iter().sum::<f64>()
                / (position + 1) as f64,
            zero_key_count,
            beta: bank.beta,
            hard_occupied_slots_per_table: occupancy.map(u8::count_ones),
            hard_total_collisions: hard.mass.unwrap_or_default() as usize,
            soft_query_entropy_per_table: q.entropy,
            soft_mean_key_entropy_per_table: std::array::from_fn(|table| {
                keys.iter().map(|key| key.entropy[table]).sum::<f64>() / keys.len() as f64
            }),
            source_context,
            source_reference_arm: if settings.source_exact {
                Arm::RawDotSoftmax
            } else {
                Arm::FiniteSoft
            },
            source_context_error: source_delta,
            source_max_bound_ratio,
            arms,
            adjacent: edges,
            key_norm_weight,
        }
    }

    fn reweight(&self, soft: &[f64], key_weights: impl Iterator<Item = f64>) -> Distribution {
        self.positive_distribution(
            soft.iter()
                .zip(key_weights)
                .map(|(&affinity, weight)| affinity * weight)
                .collect(),
        )
    }

    fn probability_distribution(
        &self,
        probabilities: Vec<f64>,
        log_partition: f64,
    ) -> Distribution {
        Distribution::new(
            probabilities,
            None,
            Some(log_partition),
            self.value,
            self.width,
        )
    }

    fn positive_distribution(&self, mut weights: Vec<f64>) -> Distribution {
        let mass: f64 = weights.iter().sum();
        if mass == 0.0 {
            return Distribution::unavailable("zero-mass", Some(mass));
        }
        for w in &mut weights {
            *w /= mass;
        }
        Distribution::new(weights, Some(mass), None, self.value, self.width)
    }
}

pub(super) struct Directions {
    keys: Vec<Vec<f64>>,
    key_norms: Vec<f64>,
}

impl Directions {
    pub(super) fn key_norms(&self) -> &[f64] {
        &self.key_norms
    }
}

struct Axes {
    raw: Vec<f64>,
    cosine: Vec<f64>,
    unit_query: Vec<f64>,
    query_norm: f64,
}

fn unit(row: &[f32]) -> (Vec<f64>, f64) {
    let data: Vec<_> = row.iter().map(|&value| f64::from(value)).collect();
    let norm = dot(&data, &data).sqrt();
    if norm == 0.0 {
        return (data, norm);
    }
    (data.into_iter().map(|x| x / norm).collect(), norm)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(&a, &b)| a * b).sum()
}

fn dot_f32(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&a, &b)| f64::from(a) * f64::from(b))
        .sum()
}

fn softmax(scores: &[f64], gain: f64) -> (Vec<f64>, f64) {
    let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max) * gain;
    let mut probs: Vec<_> = scores.iter().map(|&x| (x * gain - max).exp()).collect();
    let sum: f64 = probs.iter().sum();
    probs.iter_mut().for_each(|x| *x /= sum);
    (probs, max + sum.ln())
}

pub(super) struct FitRow {
    raw_cosine_mean: f64,
    raw_entropy: f64,
    cosine: Vec<f64>,
}

impl FitRow {
    fn new(raw: &[f64], cosine: Vec<f64>) -> Self {
        let (raw_weights, _) = softmax(raw, 1.0);
        let raw_cosine_mean = dot(&raw_weights, &cosine);
        let raw_entropy = raw_weights.iter().map(|&p| entropy(p)).sum();
        Self {
            raw_cosine_mean,
            raw_entropy,
            cosine,
        }
    }

    fn at(&self, gain: f64) -> (f64, f64) {
        let (cos_weights, log_partition) = softmax(&self.cosine, gain);
        let kl = log_partition - gain * self.raw_cosine_mean - self.raw_entropy;
        (
            kl.max(0.0),
            dot(&cos_weights, &self.cosine) - self.raw_cosine_mean,
        )
    }
}

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
pub(super) struct Calibration {
    pub(super) gain: f64,
    mean_raw_to_cosine_kl: f64,
    at_bound: bool,
    row_count: usize,
}

pub(super) fn calibrate(rows: &[FitRow]) -> Calibration {
    assert!(!rows.is_empty());
    let objective = |gain| {
        let (kl, derivative) = rows.iter().fold((0.0, 0.0), |(kl, d), row| {
            let (row_kl, row_d) = row.at(gain);
            (kl + row_kl, d + row_d)
        });
        (kl / rows.len() as f64, derivative)
    };
    let gain = if objective(GAIN_MIN).1 >= 0.0 {
        GAIN_MIN
    } else if objective(GAIN_MAX).1 <= 0.0 {
        GAIN_MAX
    } else {
        let (mut low, mut high) = (GAIN_MIN, GAIN_MAX);
        for _ in 0..FIT_STEPS {
            let mid = f64::midpoint(low, high);
            if objective(mid).1 < 0.0 {
                low = mid;
            } else {
                high = mid;
            }
        }
        f64::midpoint(low, high)
    };
    Calibration {
        gain,
        mean_raw_to_cosine_kl: objective(gain).0,
        at_bound: gain == GAIN_MIN || gain == GAIN_MAX,
        row_count: rows.len(),
    }
}

fn entropy(p: f64) -> f64 {
    if p == 0.0 { 0.0 } else { -p * p.ln() }
}

fn sign_probabilities(z: f64) -> [f64; 2] {
    // Corner softmax factors into a Bernoulli per bit. Keep both probabilities representable
    // independently of cancellation from 1-p on a very sharp negative or positive bit.
    let small = (-2.0 * z.abs()).exp();
    let probabilities = [small / (1.0 + small), 1.0 / (1.0 + small)];
    if z >= 0.0 {
        probabilities
    } else {
        [probabilities[1], probabilities[0]]
    }
}

struct Features {
    corner: [u8; TABLES],
    bit_probabilities: [[f64; 2]; PLANES],
    entropy: [f64; TABLES],
}

impl Features {
    fn new(direction: &[f64], bank: &SketchBank, width: usize) -> Self {
        Self::at_beta(direction, bank, width, f64::from(bank.beta))
    }

    fn at_beta(direction: &[f64], bank: &SketchBank, width: usize, beta: f64) -> Self {
        let projections = Self::project_planes(direction, bank, width);
        Self::from_logits(
            Self::hard_corner(projections),
            projections.map(|x| beta * x.tanh()),
        )
    }

    fn project_planes(direction: &[f64], bank: &SketchBank, width: usize) -> [f64; PLANES] {
        std::array::from_fn(|i| {
            let plane = &bank.planes[i * width..(i + 1) * width];
            direction
                .iter()
                .zip(plane)
                .map(|(&x, &w)| x * f64::from(w))
                .sum()
        })
    }

    fn hard_corner(projections: [f64; PLANES]) -> [u8; TABLES] {
        std::array::from_fn(|table| {
            projections[table * BITS..(table + 1) * BITS]
                .iter()
                .fold(0u8, |slot, &x| (slot << 1) | u8::from(x >= 0.0))
        })
    }

    fn from_logits(corner: [u8; TABLES], beta_logits: [f64; PLANES]) -> Self {
        let bit_probabilities = beta_logits.map(sign_probabilities);
        let entropy = std::array::from_fn(|table| {
            bit_probabilities[table * BITS..(table + 1) * BITS]
                .iter()
                .flatten()
                .map(|&p| entropy(p))
                .sum::<f64>()
                / (BITS as f64 * std::f64::consts::LN_2)
        });
        Self {
            corner,
            bit_probabilities,
            entropy,
        }
    }

    fn hard_matches(&self, key: &Self) -> usize {
        self.corner
            .iter()
            .zip(key.corner)
            .filter(|(q, k)| **q == *k)
            .count()
    }

    fn soft_overlap(&self, key: &Self) -> f64 {
        self.table_overlaps(key).sum()
    }

    fn table_overlaps<'a>(&'a self, key: &'a Self) -> impl Iterator<Item = f64> + 'a {
        self.bit_probabilities
            .as_chunks::<BITS>()
            .0
            .iter()
            .zip(key.bit_probabilities.as_chunks::<BITS>().0)
            .map(|(q, k)| q.iter().zip(k).map(|(q, k)| dot(q, k)).product::<f64>())
    }
}

pub(super) struct SketchRows {
    keys: Vec<Features>,
}

impl SketchRows {
    pub(super) fn new(directions: &Directions, bank: &SketchBank, width: usize) -> Self {
        Self {
            keys: directions
                .keys
                .iter()
                .map(|key| Features::new(key, bank, width))
                .collect(),
        }
    }
}

struct Distribution {
    probabilities: Vec<f64>,
    context: Option<Vec<f64>>,
    unavailable_reason: Option<&'static str>,
    mass: Option<f64>,
    log_partition: Option<f64>,
}

impl Distribution {
    fn unavailable(reason: &'static str, mass: Option<f64>) -> Self {
        Self {
            probabilities: Vec::new(),
            context: None,
            unavailable_reason: Some(reason),
            mass,
            log_partition: None,
        }
    }

    fn new(
        probabilities: Vec<f64>,
        mass: Option<f64>,
        log_partition: Option<f64>,
        values: &[f32],
        width: usize,
    ) -> Self {
        let mut context = vec![0.0; width];
        for (&weight, row) in probabilities.iter().zip(values.chunks_exact(width)) {
            for (sum, &value) in context.iter_mut().zip(row) {
                *sum += weight * f64::from(value);
            }
        }
        Self {
            probabilities,
            context: Some(context),
            unavailable_reason: None,
            mass,
            log_partition,
        }
    }

    fn difference(&self, reference: &Self) -> Option<Difference> {
        let ctx = context_error(self.context.as_ref()?, reference.context.as_ref()?);
        let mut variation = 0.0;
        let mut shared = 0;
        for (&a, &b) in self.probabilities.iter().zip(&reference.probabilities) {
            variation += (a - b).abs();
            shared += usize::from(a > 0.0 && b > 0.0);
        }
        Some(Difference {
            context: ctx,
            total_variation: variation / 2.0,
            shared_positive_keys: shared,
        })
    }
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
            .ok_or("frozen comparison has undefined context")?;
        let probability = distribution.probabilities;
        if probability.len() != visible || probability.iter().any(|&p| !p.is_finite() || p <= 0.0) {
            return Err("frozen comparison requires identical positive causal support".into());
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
                "frozen comparison contains nonfinite context, mass or concentration".into(),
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
pub(super) struct ContextError {
    pub(super) max_abs: f64,
    pub(super) l2: f64,
    relative_l2: Option<f64>,
}

fn context_error(actual: &[f64], expected: &[f64]) -> ContextError {
    let (mut max_abs, mut squares) = (0.0f64, 0.0);
    for (&a, &b) in actual.iter().zip(expected) {
        let delta = (a - b).abs();
        max_abs = max_abs.max(delta);
        squares += delta * delta;
    }
    let l2 = squares.sqrt();
    let norm = dot(expected, expected).sqrt();
    ContextError {
        max_abs,
        l2,
        relative_l2: (norm > 0.0).then(|| l2 / norm),
    }
}

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
pub(super) struct Difference {
    pub(super) context: ContextError,
    pub(super) total_variation: f64,
    shared_positive_keys: usize,
}

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
pub(super) struct ArmRow {
    pub(super) arm: Arm,
    pub(super) unavailable_reason: Option<&'static str>,
    mass: Option<f64>,
    log_partition: Option<f64>,
    pub(super) positive_keys: usize,
    pub(super) effective_keys: Option<f64>,
    context: Option<Vec<f64>>,
    pub(super) vs_raw: Option<Difference>,
}

impl ArmRow {
    fn new(arm: Arm, distribution: &Distribution, raw: &Distribution) -> Self {
        let probs = &distribution.probabilities;
        let effective_keys = distribution
            .context
            .as_ref()
            .map(|_| 1.0 / dot(probs, probs));
        Self {
            arm,
            unavailable_reason: distribution.unavailable_reason,
            mass: distribution.mass,
            log_partition: distribution.log_partition,
            positive_keys: probs.iter().filter(|&&p| p > 0.0).count(),
            effective_keys,
            context: distribution.context.clone(),
            vs_raw: distribution.difference(raw),
        }
    }
}

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
pub(super) struct Edge {
    pub(super) from: Arm,
    pub(super) to: Arm,
    pub(super) difference: Option<Difference>,
}

impl Edge {
    fn new(from: Arm, source: &Distribution, to: Arm, changed: &Distribution) -> Self {
        Self {
            from,
            to,
            difference: changed.difference(source),
        }
    }
}

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
pub(super) struct KeyNormRow {
    median_key_norm: f64,
    pub(super) min_weight: f64,
    pub(super) max_weight: f64,
    pub(super) control_defined: bool,
    pub(super) weighted_defined: bool,
    control_mass: Option<f64>,
    weighted_mass: Option<f64>,
    control_positive_keys: usize,
    weighted_positive_keys: usize,
    pub(super) positive_keys_lost: usize,
    pub(super) control_l2_to_raw: Option<f64>,
    pub(super) weighted_l2_to_raw: Option<f64>,
    pub(super) improvement_l2: Option<f64>,
    weighted_context: Option<Vec<f64>>,
    weighted_vs_raw: Option<Difference>,
    weighted_vs_control: Option<Difference>,
    pub(super) constant_control_max_abs: f64,
    pub(super) constant_control_total_variation: f64,
    pub(super) constant_control_same_support: bool,
}

impl KeyNormRow {
    fn new(
        reference: f64,
        weights: &[f64],
        control: &Distribution,
        candidate: &Distribution,
        constant: &Distribution,
        raw: &Distribution,
    ) -> Self {
        let base_vs_raw = control.difference(raw);
        let weighted_vs_raw = candidate.difference(raw);
        let control_l2_to_raw = base_vs_raw.as_ref().map(|error| error.context.l2);
        let weighted_l2_to_raw = weighted_vs_raw.as_ref().map(|error| error.context.l2);
        let constant_delta = constant.difference(control);
        let positive_keys = |distribution: &Distribution| {
            distribution
                .probabilities
                .iter()
                .filter(|&&p| p > 0.0)
                .count()
        };
        let control_positive_keys = positive_keys(control);
        let weighted_positive_keys = positive_keys(candidate);
        let positive_keys_lost = if candidate.context.is_some() {
            control
                .probabilities
                .iter()
                .zip(&candidate.probabilities)
                .filter(|&(base, changed)| *base > 0.0 && *changed == 0.0)
                .count()
        } else {
            control_positive_keys
        };
        Self {
            median_key_norm: reference,
            min_weight: weights.iter().copied().fold(f64::INFINITY, f64::min),
            max_weight: weights.iter().copied().fold(0.0, f64::max),
            control_defined: control.context.is_some(),
            weighted_defined: candidate.context.is_some(),
            control_mass: control.mass,
            weighted_mass: candidate.mass,
            control_positive_keys,
            weighted_positive_keys,
            positive_keys_lost,
            control_l2_to_raw,
            weighted_l2_to_raw,
            improvement_l2: control_l2_to_raw
                .zip(weighted_l2_to_raw)
                .map(|(base, changed)| base - changed),
            weighted_context: candidate.context.clone(),
            weighted_vs_raw,
            weighted_vs_control: candidate.difference(control),
            constant_control_max_abs: constant_delta
                .as_ref()
                .map_or(0.0, |delta| delta.context.max_abs),
            constant_control_total_variation: constant_delta
                .as_ref()
                .map_or(0.0, |delta| delta.total_variation),
            constant_control_same_support: constant.context.is_some() == control.context.is_some()
                && constant
                    .probabilities
                    .iter()
                    .map(|&p| p > 0.0)
                    .eq(control.probabilities.iter().map(|&p| p > 0.0)),
        }
    }
}

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
pub(super) struct Row {
    query_row: usize,
    visible_keys: usize,
    query_norm: f64,
    mean_key_norm: f64,
    zero_key_count: usize,
    beta: f32,
    hard_occupied_slots_per_table: [u32; TABLES],
    hard_total_collisions: usize,
    soft_query_entropy_per_table: [f64; TABLES],
    soft_mean_key_entropy_per_table: [f64; TABLES],
    source_context: Vec<f64>,
    source_reference_arm: Arm,
    pub(super) source_context_error: Option<ContextError>,
    pub(super) source_max_bound_ratio: Option<f64>,
    pub(super) arms: [ArmRow; 5],
    pub(super) adjacent: [Edge; 4],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) key_norm_weight: Option<KeyNormRow>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture_with_norm(query: [f32; 2], position: usize, median_key_norm: Option<f64>) -> Row {
        let layer = ProjectedLayer {
            query: [query, query].concat(),
            key: vec![1.0, 0.0, 2.0, 0.0],
            value: vec![0.0, 0.0, 1.0, 1.0],
            source_context: vec![0.0; 4],
        };
        let bank = SketchBank {
            planes: [[1.0, 0.0]; PLANES].concat(),
            beta: 1.0,
        };
        let head = Head::new(&layer, [1, 2, 2], 0);
        let directions = head.directions();
        let sketch = SketchRows::new(&directions, &bank, 2);
        head.measure(
            position,
            &directions,
            &sketch,
            &bank,
            Settings {
                gain: 1.0,
                source_exact: false,
                median_key_norm,
            },
        )
    }

    fn fixture(query: [f32; 2]) -> Row {
        fixture_with_norm(query, 1, None)
    }

    #[test]
    fn parallel_keys_have_equal_angular_and_sketch_weights_but_distinct_raw_weights() {
        let row = fixture([1.0, 0.0]);
        let raw = row.arms[0].context.as_ref().unwrap()[0];
        assert!((raw - 1.0 / (1.0 + (-1.0f64 / 2.0f64.sqrt()).exp())).abs() < 1e-14);
        for arm in &row.arms[1..] {
            assert_eq!(arm.context, Some(vec![0.5, 0.5]));
            assert_eq!(arm.effective_keys, Some(2.0));
        }
    }

    #[test]
    fn hard_zero_hits_are_unavailable_while_soft_stays_defined() {
        let row = fixture([-1.0, 0.0]);
        assert_eq!(row.hard_total_collisions, 0);
        assert_eq!(row.arms[2].unavailable_reason, Some("zero-mass"));
        assert_eq!(row.arms[3].unavailable_reason, Some("zero-mass"));
        assert_eq!(row.arms[4].context, Some(vec![0.5, 0.5]));
        assert!(row.adjacent[3].difference.is_none());
    }

    #[test]
    fn zero_query_is_uniform_in_raw_and_soft_and_angular_is_undefined() {
        let row = fixture([0.0, 0.0]);
        assert_eq!(row.arms[0].context, Some(vec![0.5, 0.5]));
        assert_eq!(row.arms[2].unavailable_reason, Some("zero-direction"));
        assert_eq!(row.arms[4].context, Some(vec![0.5, 0.5]));
        assert!(
            row.soft_query_entropy_per_table
                .iter()
                .all(|&entropy| (entropy - 1.0).abs() < 1e-14)
        );
    }

    #[test]
    fn convex_cosine_fit_recovers_a_fixed_analytic_gain() {
        let row = FitRow::new(&[-2.0, 0.0, 2.0], vec![-1.0, 0.0, 1.0]);
        let fitted = calibrate(&[row]);
        assert!((fitted.gain - 2.0).abs() < 1e-12);
        assert!(fitted.mean_raw_to_cosine_kl < 1e-15);
        assert!(!fitted.at_bound);
    }

    #[test]
    fn key_norm_treatment_reweights_the_same_positive_visible_affinities() {
        let row = fixture_with_norm([1.0, 0.0], 1, Some(1.0));
        let pair = row.key_norm_weight.unwrap();
        let expected = 13.0 / 23.0;
        assert_eq!(row.arms[4].context, Some(vec![0.5, 0.5]));
        for value in pair.weighted_context.unwrap() {
            assert!((value - expected).abs() < 1e-14);
        }
        assert_eq!(pair.positive_keys_lost, 0);
        assert_eq!(pair.constant_control_max_abs, 0.0);
        assert_eq!(pair.constant_control_total_variation, 0.0);
        assert!(pair.constant_control_same_support);
        assert!(pair.improvement_l2.unwrap() > 0.0);

        let prefix = fixture_with_norm([1.0, 0.0], 0, Some(1.0))
            .key_norm_weight
            .unwrap();
        assert_eq!(prefix.weighted_context, Some(vec![0.0, 0.0]));
        assert_eq!((prefix.min_weight, prefix.max_weight), (1.0, 1.0));
        assert!(
            !serde_json::to_value(fixture([1.0, 0.0]))
                .unwrap()
                .as_object()
                .unwrap()
                .contains_key("key_norm_weight")
        );
    }

    #[test]
    fn key_norm_summary_retains_ties_and_unavailable_rows() {
        let mut row = fixture_with_norm([1.0, 0.0], 1, Some(1.0))
            .key_norm_weight
            .unwrap();
        row.control_l2_to_raw = Some(0.25);
        row.weighted_l2_to_raw = Some(0.25 - key_norm::TIE_TOLERANCE / 2.0);
        row.improvement_l2 = row
            .control_l2_to_raw
            .zip(row.weighted_l2_to_raw)
            .map(|(base, weighted)| base - weighted);
        let summary = serde_json::to_value(key_norm::summarize(std::iter::once(&row))).unwrap();
        assert_eq!(summary["tie_rows"], 1);
        assert_eq!(summary["improved_rows"], 0);
        assert_eq!(summary["comparable_rows"], 1);

        row.weighted_defined = false;
        row.weighted_l2_to_raw = None;
        row.improvement_l2 = None;
        row.positive_keys_lost = 2;
        let summary = serde_json::to_value(key_norm::summarize(std::iter::once(&row))).unwrap();
        assert_eq!(summary["support_loss_rows"], 1);
        assert_eq!(summary["positive_keys_lost"], 2);
        assert_eq!(summary["weighted_undefined_rows"], 1);
        assert_eq!(summary["comparable_rows"], 0);
        assert!(summary["mean_improvement_l2"].is_null());
    }
}
