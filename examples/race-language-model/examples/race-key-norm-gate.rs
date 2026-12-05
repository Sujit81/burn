//! Calibrate or score a standalone EXP05 key-norm-gated model.

use std::{error::Error, num::NonZeroUsize, path::PathBuf};

use clap::{Parser, Subcommand, ValueEnum};
use race_language_model::{
    data::DatasetSplit,
    key_norm_gate::{Seeds, calibrate, evaluate},
};

#[derive(Parser)]
struct Args {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Fit per-layer scales on the registered development row of the packed training split.
    Calibrate {
        #[arg(long)]
        source_model: PathBuf,
        #[arg(long)]
        source_manifest_sha256: String,
        #[arg(long)]
        data: PathBuf,
        #[arg(long)]
        data_seed: u64,
        #[arg(long)]
        weight_seed: u64,
        #[arg(long)]
        plane_seed: u64,
        #[arg(long)]
        output: PathBuf,
    },
    /// Score one held-out partition with a verified key-norm-gated model.
    Evaluate {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        data: PathBuf,
        #[arg(long, value_enum)]
        split: HeldOutSplit,
        #[arg(long, default_value = "8")]
        batch_size: NonZeroUsize,
        #[arg(long)]
        length_aware: bool,
    },
}

#[derive(Clone, Copy, ValueEnum)]
enum HeldOutSplit {
    Validation,
    Test,
}

fn main() -> Result<(), Box<dyn Error>> {
    let report = match Args::parse().command {
        Command::Calibrate {
            source_model,
            source_manifest_sha256,
            data,
            data_seed,
            weight_seed,
            plane_seed,
            output,
        } => serde_json::to_value(calibrate(
            &source_model,
            &source_manifest_sha256,
            &data,
            Seeds {
                data: data_seed,
                weights: weight_seed,
                planes: plane_seed,
            },
            &output,
        )?)?,
        Command::Evaluate {
            model,
            data,
            split,
            batch_size,
            length_aware,
        } => {
            let split = match split {
                HeldOutSplit::Validation => DatasetSplit::Validation,
                HeldOutSplit::Test => DatasetSplit::Test,
            };
            evaluate(&model, &data, split, batch_size.get(), length_aware)?
        }
    };
    println!("{}", serde_json::to_string(&report)?);
    Ok(())
}
