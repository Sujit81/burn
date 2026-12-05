//! Run one explicitly selected, bounded TinyStories CPU trial.

use std::{
    error::Error,
    num::{NonZeroU64, NonZeroUsize},
    path::PathBuf,
    time::Instant,
};

use burn::config::Config;
use clap::Parser;
use race_language_model::{
    config::RunConfig,
    training::{TrialOptimizer, TrialOptions, TrialRoute, WorkerWait, run_tinystories_trial},
};

#[derive(Parser)]
#[command(about = "Run one selected TinyStories CPU training route with durable step snapshots")]
struct Args {
    #[arg(long, value_enum)]
    route: TrialRoute,
    #[arg(long)]
    config: PathBuf,
    #[arg(long)]
    data: PathBuf,
    #[arg(long)]
    output: PathBuf,
    /// Wall budget from process setup through admission of the last update.
    #[arg(long, default_value = "900")]
    seconds: NonZeroU64,
    /// Maximum absolute committed update number, including any restored updates.
    #[arg(long, alias = "maximum-updates")]
    max_updates: Option<NonZeroUsize>,
    /// Publish a snapshot at step 1, this cadence, and the final committed step.
    #[arg(long, default_value = "256")]
    snapshot_every: NonZeroUsize,
    /// Extra cooperative time allowed for final snapshot publication.
    #[arg(long, default_value = "60")]
    final_save_seconds: NonZeroU64,
    /// Continue a previously verified snapshot with the same trial route.
    #[arg(long)]
    resume_snapshot: Option<PathBuf>,
    /// Idle Rayon policy. Spin polls during training and its CPU time includes polling.
    #[arg(long, value_enum, default_value_t)]
    worker_wait: WorkerWait,
    /// Muon updates hidden matrices on the experimental route. Its snapshots are model-only.
    #[arg(long, value_enum, default_value_t)]
    optimizer: TrialOptimizer,
}

fn main() -> Result<(), Box<dyn Error>> {
    let started = Instant::now();
    let args = Args::parse();
    let config = RunConfig::load(&args.config)?;
    let report = run_tinystories_trial(
        &config,
        &args.data,
        &args.output,
        TrialOptions {
            route: args.route,
            seconds: args.seconds,
            max_updates: args.max_updates,
            snapshot_every: args.snapshot_every,
            final_save_seconds: args.final_save_seconds,
            resume_snapshot: args.resume_snapshot.as_deref(),
            worker_wait: args.worker_wait,
            optimizer: args.optimizer,
        },
        started,
    )?;
    println!("{}", serde_json::to_string(&report)?);
    Ok(())
}
