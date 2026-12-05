//! Frozen reciprocal attention substitution across verified EXP02 archives.

use std::{
    collections::BTreeMap,
    error::Error,
    io::{self, Write},
    path::PathBuf,
    time::{Duration, Instant},
};

use burn::{serde::Serialize, tensor::Tensor};
use clap::{Parser, Subcommand};
use race_language_model::{
    batch::{InputMode, TokenBatcher},
    model::quality_probe::{FrozenTransfer, TransferSchedule, TransferTrunk},
};
use serde_json::{Value, json};

#[path = "race_frozen_transfer/inputs.rs"]
mod inputs;
#[path = "race_frozen_transfer/spec.rs"]
mod spec;

use inputs::{Models, verify_stories, verify_trials};
use spec::*;

#[derive(Parser)]
#[command(about = "Verify or run the registered frozen reciprocal attention transfer probe")]
struct Args {
    /// Registered version-one JSON probe specification.
    #[arg(long)]
    spec: PathBuf,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Verify all bound models and validation inputs without executing a decoder.
    Preflight,
    /// Run the registered frozen diagnostic and emit JSONL.
    Probe,
}

fn emit(out: &mut impl Write, value: Value) -> Result<(), Box<dyn Error>> {
    serde_json::to_writer(&mut *out, &value)?;
    writeln!(out)?;
    out.flush()?;
    Ok(())
}

fn check_time(spec: &Spec, start: Instant) -> Result<(), Box<dyn Error>> {
    if start.elapsed() >= Duration::from_secs(spec.budget.wall_seconds) {
        return Err("frozen transfer reached its registered wall deadline".into());
    }
    Ok(())
}

fn probe_workers(spec: &Spec) -> Result<(), Box<dyn Error>> {
    for (variable, workers) in [
        ("RAYON_NUM_THREADS", spec.budget.rayon_workers),
        ("OMP_NUM_THREADS", spec.budget.omp_workers),
    ] {
        let actual = std::env::var(variable)
            .ok()
            .and_then(|value| value.parse().ok());
        if actual != Some(workers) {
            return Err(
                format!("{variable} must be set to the registered worker count {workers}").into(),
            );
        }
    }
    Ok(())
}

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
struct Score {
    nll_sum: f64,
    mean_nll: f64,
    correct: usize,
}

fn score(logits: &[f32], targets: &[u32], vocab: usize) -> Result<Score, Box<dyn Error>> {
    if targets.is_empty() || targets.len().checked_mul(vocab) != Some(logits.len()) || vocab == 0 {
        return Err("frozen transfer requires one vocabulary row per verified target".into());
    }
    let mut nll_sum = 0.0;
    let mut correct = 0;
    for (row, &target) in logits.chunks_exact(vocab).zip(targets) {
        let target = usize::try_from(target)?;
        if target >= row.len() || row.iter().any(|logit| !logit.is_finite()) {
            return Err(
                "frozen transfer scores require finite FP32 logits and in-vocabulary targets"
                    .into(),
            );
        }
        let greedy = (1..row.len()).fold(
            0,
            |best, next| if row[next] > row[best] { next } else { best },
        );
        correct += usize::from(greedy == target);
        let max = f64::from(row[greedy]);
        let partition = row
            .iter()
            .map(|&value| (f64::from(value) - max).exp())
            .sum::<f64>();
        nll_sum += partition.ln() + (max - f64::from(row[target]));
    }
    if !nll_sum.is_finite() {
        return Err("frozen transfer produced nonfinite NLL".into());
    }
    Ok(Score {
        nll_sum,
        mean_nll: nll_sum / targets.len() as f64,
        correct,
    })
}

fn values(logits: Tensor<3>, expected: [usize; 3]) -> Result<Vec<f32>, Box<dyn Error>> {
    if logits.dims() != expected {
        return Err("frozen transfer returned unexpected logits shape".into());
    }
    Ok(logits.try_into_data()?.try_to_vec::<f32>()?)
}

fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits())
}

type ScoreMap = BTreeMap<&'static str, Score>;

fn story_scores(
    models: &Models,
    transfer: &FrozenTransfer<'_>,
    tokens: &[u32],
    story: &Story,
    initial: bool,
    schedules: [TransferSchedule; 4],
) -> Result<[ScoreMap; 2], Box<dyn Error>> {
    let width = story.width;
    let vocab = models.exact.manifest.model.vocab_size;
    let batch = TokenBatcher {
        width,
        vocab_size: vocab,
        pad_id: models.exact.manifest.tokenizer.special_ids.pad,
        input_mode: InputMode::Paired,
    }
    .collate(&[tokens], &models.exact.decoder.device())?;
    if batch.supervised_count != width || batch.input_count != width {
        return Err("frozen transfer requires complete unpadded paired story targets".into());
    }
    let inputs = batch.inputs;
    let mask = &batch.input_validity;
    let target = &tokens[1..];
    let shape = [1, width, vocab];
    let mut scores = [BTreeMap::new(), BTreeMap::new()];
    for schedule in schedules {
        let exact = values(
            transfer.logits(
                TransferTrunk::Exact,
                schedule,
                inputs.clone(),
                mask,
                story.start,
            )?,
            shape,
        )?;
        if schedule == TransferSchedule::EE {
            let native = values(
                models
                    .exact
                    .decoder
                    .forward(inputs.clone(), Some(mask), story.start)?,
                shape,
            )?;
            if !same_bits(&exact, &native) {
                return Err("transferred EE logits differ bitwise from ordinary Exact".into());
            }
        }
        let paper = values(
            transfer.logits(
                TransferTrunk::Paper,
                schedule,
                inputs.clone(),
                mask,
                story.start,
            )?,
            shape,
        )?;
        if schedule == TransferSchedule::PP {
            let native = values(
                models
                    .paper
                    .decoder
                    .forward(inputs.clone(), Some(mask), story.start)?,
                shape,
            )?;
            if !same_bits(&paper, &native) {
                return Err("transferred PP logits differ bitwise from ordinary PaperRatio".into());
            }
        }
        if initial && !same_bits(&exact, &paper) {
            return Err(format!(
                "step-zero recipient logits differ for fixed schedule {}",
                schedule.name()
            )
            .into());
        }
        for (target_scores, logits) in scores.iter_mut().zip([exact, paper]) {
            target_scores.insert(schedule.name(), score(&logits, target, vocab)?);
        }
    }
    Ok(scores)
}

fn run(
    spec: &Spec,
    resolved: &str,
    enable_probe: bool,
    out: &mut impl Write,
) -> Result<(), Box<dyn Error>> {
    let start = Instant::now();
    if enable_probe {
        probe_workers(spec)?;
        emit(
            out,
            json!({
                "event": "probe_start",
                "schema_version": 1,
                "run_id": spec.run_id,
                "resolved_spec": spec,
                "resolved_spec_sha256": resolved,
                "spec_file_sha256": SPEC_FILE_SHA,
                "transfer_protocol": {
                    "recipients": ["exact", "paper"],
                    "schedules": spec.schedules,
                    "exact_operator": "ordinary composed Exact",
                    "paper_operator": "ordinary composed learned P3/L3 with paired archived planes and theta",
                    "targets_per_cell": TARGETS_PER_CELL,
                    "fit_or_training": false,
                },
            }),
        )?;
    }
    let trials = verify_trials(spec)?;
    let stories = verify_stories(&spec.dataset)?;
    let mut verified_pairs = Vec::new();
    let (mut captures, mut native_checks, mut step_zero_checks, mut total_targets) = (0, 0, 0, 0);
    for (pair_index, pair) in spec.pairs.iter().enumerate() {
        check_time(spec, start)?;
        let seed = SEEDS
            .iter()
            .position(|(seed, _)| *seed == pair.seed)
            .ok_or("unregistered transfer seed")?;
        let models = Models::load(pair, &trials[seed], &spec.dataset)?;
        verified_pairs.push(models.receipt(pair));
        if !enable_probe {
            continue;
        }
        let transfer = FrozenTransfer::new(&models.exact.decoder, &models.paper.decoder)?;
        for (story_index, (story, tokens)) in spec.dataset.stories.iter().zip(&stories).enumerate()
        {
            check_time(spec, start)?;
            let initial = pair.step == 0;
            let [exact, paper] =
                story_scores(&models, &transfer, tokens, story, initial, spec.schedules).map_err(
                    |error| {
                        format!(
                            "{} step {} story {}: {error}",
                            pair.seed, pair.step, story.document_id
                        )
                    },
                )?;
            emit(
                out,
                json!({
                    "event": "capture",
                    "run_id": spec.run_id,
                    "resolved_spec_sha256": resolved,
                    "pair_index": pair_index,
                    "seed": pair.seed,
                    "step": pair.step,
                    "story_index": story_index,
                    "story": story,
                    "exact_manifest_sha256": models.exact.manifest_sha256,
                    "paper_manifest_sha256": models.paper.manifest_sha256,
                    "targets": story.width,
                    "native_logits_bitwise": true,
                    "step_zero_logits_bitwise": initial.then_some(true),
                    "recipients": {"exact": exact, "paper": paper},
                }),
            )?;
            captures += 1;
            native_checks += 2;
            step_zero_checks += usize::from(initial) * spec.schedules.len();
            total_targets += story.width * 2 * spec.schedules.len();
        }
    }
    check_time(spec, start)?;
    if enable_probe {
        emit(
            out,
            json!({
                "event": "probe_complete",
                "run_id": spec.run_id,
                "resolved_spec_sha256": resolved,
                "pairs": verified_pairs.len(),
                "stories": stories.len(),
                "captures": captures,
                "total_scored_targets": total_targets,
                "native_logits_checks": native_checks,
                "step_zero_schedule_checks": step_zero_checks,
                "verified_pairs": verified_pairs,
            }),
        )
    } else {
        emit(
            out,
            json!({
                "schema_version": 1,
                "admission": "models-and-validation-verified",
                "run_id": spec.run_id,
                "resolved_spec_sha256": resolved,
                "spec_file_sha256": SPEC_FILE_SHA,
                "probe_executed": false,
                "pairs": verified_pairs.len(),
                "models": 2 * verified_pairs.len(),
                "stories": stories.len(),
                "targets_per_cell": TARGETS_PER_CELL,
                "validation_shard_sha256": spec.dataset.validation_shard_sha256,
                "verified_pairs": verified_pairs,
            }),
        )
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = Args::parse();
    let spec = Spec::load(&args.spec)?;
    let resolved = spec.resolved_sha()?;
    run(
        &spec,
        &resolved,
        matches!(args.command, Command::Probe),
        &mut io::stdout().lock(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_requires_explicit_spec_and_a_frozen_command() {
        assert!(Args::try_parse_from(["race-frozen-transfer", "probe"]).is_err());
        assert!(
            Args::try_parse_from(["race-frozen-transfer", "--spec", "registered.json", "train"])
                .is_err()
        );
        assert!(
            Args::try_parse_from([
                "race-frozen-transfer",
                "--spec",
                "registered.json",
                "preflight"
            ])
            .is_ok()
        );
    }

    #[test]
    fn stable_frozen_scoring_counts_every_target_and_uses_lowest_greedy_tie() {
        let logits = [1000.0, 1000.0, -1000.0, -1000.0, 0.0, 1000.0];
        let scored = score(&logits, &[0, 2], 3).unwrap();
        assert_eq!(scored.correct, 2);
        assert_eq!(scored.nll_sum, std::f64::consts::LN_2);
        assert_eq!(scored.mean_nll, std::f64::consts::LN_2 / 2.0);
        assert!(score(&logits, &[0], 3).is_err());
        assert!(score(&logits, &[0, 3], 3).is_err());
        assert!(score(&[f32::NAN, 0.0], &[0], 2).is_err());
    }
}
