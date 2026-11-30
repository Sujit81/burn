//! Aggregating repeated runs and comparing a candidate with a baseline.

use crate::{
    run::{RunSummary, StepRecord},
    stats::median,
};
use std::{error::Error, fs, path::Path};

type BoxError = Box<dyn Error + Send + Sync>;

/// A metric aggregated over repeated runs: the median of the per-run values and their range.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aggregate {
    pub median: f64,
    pub min: f64,
    pub max: f64,
}

impl Aggregate {
    fn of(values: &[f64]) -> Self {
        Self {
            median: median(values),
            min: values.iter().copied().fold(f64::INFINITY, f64::min),
            max: values.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        }
    }

    /// Relative spread `(max - min) / median`, a rough measure of run-to-run noise.
    pub fn spread(&self) -> f64 {
        if self.median == 0.0 {
            0.0
        } else {
            (self.max - self.min) / self.median
        }
    }
}

/// Reads `summary.json` from each run directory.
pub fn load_runs(dirs: &[impl AsRef<Path>]) -> Result<Vec<RunSummary>, BoxError> {
    dirs.iter()
        .map(|dir| {
            let path = dir.as_ref().join("summary.json");
            serde_json::from_str(&fs::read_to_string(&path)?)
                .map_err(|e| format!("{}: {e}", path.display()).into())
        })
        .collect()
}

/// Reads the per-step records of one run directory.
pub fn load_steps(dir: impl AsRef<Path>) -> Result<Vec<StepRecord>, BoxError> {
    let path = dir.as_ref().join("steps.jsonl");
    fs::read_to_string(&path)?
        .lines()
        .map(|line| {
            serde_json::from_str(line).map_err(|e| format!("{}: {e}", path.display()).into())
        })
        .collect()
}

/// How far two training-loss curves are apart, step for step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LossDiff {
    pub steps: usize,
    /// Largest `|candidate - base|` over the steps.
    pub max_abs: f32,
    /// Step of the first difference, if any.
    pub first_difference: Option<usize>,
}

impl LossDiff {
    /// Compares the curves over the steps both runs have.
    pub fn of(base: &[StepRecord], candidate: &[StepRecord]) -> Self {
        let mut diff = Self {
            steps: base.len().min(candidate.len()),
            max_abs: 0.0,
            first_difference: None,
        };
        for (b, c) in base.iter().zip(candidate) {
            if b.loss.to_bits() != c.loss.to_bits() {
                diff.first_difference.get_or_insert(b.step);
                let delta = (c.loss - b.loss).abs();
                // `f32::max` ignores NaN, so keep a NaN once one has been seen.
                diff.max_abs = if delta.is_nan() || diff.max_abs.is_nan() {
                    f32::NAN
                } else {
                    diff.max_abs.max(delta)
                };
            }
        }
        diff
    }

    /// One line for the comparison report.
    pub fn describe(&self) -> String {
        match self.first_difference {
            None => format!("training loss: bit-identical over {} steps", self.steps),
            Some(step) => format!(
                "training loss: differs from step {step}, max |delta| {:.3e} over {} steps",
                self.max_abs, self.steps
            ),
        }
    }
}

/// Checks that every run is frozen and that all runs used the same config and data.
pub fn check_comparable(runs: &[RunSummary]) -> Result<(), String> {
    let first = runs.first().ok_or("no runs given")?;
    for run in runs {
        if !run.frozen {
            return Err(format!(
                "run `{}` overrode the step count and is not comparable",
                run.label
            ));
        }
        if run.config_sha256 != first.config_sha256 {
            return Err(format!("run `{}` used a different config", run.label));
        }
        if run.data.train_file_sha256 != first.data.train_file_sha256
            || run.data.eval_file_sha256 != first.data.eval_file_sha256
        {
            return Err(format!("run `{}` used different prepared data", run.label));
        }
    }
    Ok(())
}

/// Per-metric aggregates over a set of runs.
#[derive(Debug, Clone)]
pub struct Aggregated {
    pub runs: usize,
    pub rows: Vec<(&'static str, &'static str, Aggregate)>,
}

/// Aggregates the timing and loss metrics. Units: milliseconds, tokens/s, MB, nats.
pub fn aggregate(runs: &[RunSummary]) -> Aggregated {
    let col = |f: fn(&RunSummary) -> f64| -> Aggregate {
        Aggregate::of(&runs.iter().map(f).collect::<Vec<_>>())
    };
    let rows = vec![
        ("step total", "ms", col(|r| r.phases.total.median)),
        ("  data", "ms", col(|r| r.phases.data.median)),
        ("  forward", "ms", col(|r| r.phases.forward.median)),
        ("  backward", "ms", col(|r| r.phases.backward.median)),
        ("  grads", "ms", col(|r| r.phases.grads.median)),
        ("  optimizer", "ms", col(|r| r.phases.optim.median)),
        ("throughput", "tok/s", col(|r| r.tokens_per_second)),
        ("peak RSS", "MB", col(|r| r.peak_rss_mb)),
        (
            "train loss (last 10)",
            "nats",
            col(|r| f64::from(r.last10_mean_loss)),
        ),
        (
            "eval loss (final)",
            "nats",
            col(|r| f64::from(r.eval.last().map_or(f32::NAN, |e| e.loss))),
        ),
    ];
    Aggregated {
        runs: runs.len(),
        rows,
    }
}

/// Markdown table of one aggregated set.
pub fn table(aggregated: &Aggregated) -> String {
    let mut out = format!(
        "runs: {}\n\n| metric | unit | median | min | max | spread |\n|---|---|---|---|---|---|\n",
        aggregated.runs
    );
    for (name, unit, a) in &aggregated.rows {
        out.push_str(&format!(
            "| {name} | {unit} | {:.4} | {:.4} | {:.4} | {:.1}% |\n",
            a.median,
            a.min,
            a.max,
            a.spread() * 100.0
        ));
    }
    out
}

/// Markdown table comparing a candidate with a baseline. `change` is `(candidate - base) / base`.
///
/// `within noise` is set when the candidate's range overlaps the baseline's range.
pub fn compare(base: &Aggregated, candidate: &Aggregated) -> String {
    let mut out = format!(
        "baseline runs: {}, candidate runs: {}\n\n| metric | unit | baseline | candidate | change | within noise |\n|---|---|---|---|---|---|\n",
        base.runs, candidate.runs
    );
    for ((name, unit, b), (_, _, c)) in base.rows.iter().zip(&candidate.rows) {
        let change = if b.median == 0.0 {
            f64::NAN
        } else {
            (c.median - b.median) / b.median * 100.0
        };
        let overlap = c.min <= b.max && b.min <= c.max;
        out.push_str(&format!(
            "| {name} | {unit} | {:.4} | {:.4} | {change:+.1}% | {} |\n",
            b.median,
            c.median,
            if overlap { "yes" } else { "no" }
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aggregate_reports_median_range_and_spread() {
        let a = Aggregate::of(&[10.0, 12.0, 11.0]);
        assert_eq!((a.median, a.min, a.max), (11.0, 10.0, 12.0));
        assert!((a.spread() - 2.0 / 11.0).abs() < 1e-12);
    }

    fn step(step: usize, loss: f32) -> StepRecord {
        StepRecord {
            step,
            lr: 0.0,
            loss,
            data_ms: 0.0,
            forward_ms: 0.0,
            backward_ms: 0.0,
            grads_ms: 0.0,
            optim_ms: 0.0,
            total_ms: 0.0,
            rss_kb: 0,
        }
    }

    #[test]
    fn loss_diff_separates_identical_from_different_curves() {
        let base = [step(0, 6.0), step(1, 5.5), step(2, 5.0)];
        assert_eq!(LossDiff::of(&base, &base).first_difference, None);

        let mut other = base.clone();
        other[1].loss = 5.5 + 2f32.powi(-20);
        other[2].loss = 5.0 - 2f32.powi(-18);
        let diff = LossDiff::of(&base, &other);
        assert_eq!(diff.first_difference, Some(1));
        assert_eq!(diff.max_abs, 2f32.powi(-18));
    }

    #[test]
    fn loss_diff_reports_nan() {
        let base = [step(0, 6.0), step(1, 5.5)];
        let mut other = base.clone();
        other[0].loss = f32::NAN;
        other[1].loss = 5.6;
        assert!(LossDiff::of(&base, &other).max_abs.is_nan());
    }

    #[test]
    fn zero_median_has_zero_spread() {
        assert_eq!(Aggregate::of(&[0.0, 0.0]).spread(), 0.0);
    }
}
