//! Score a held-out partition with an explicitly bound double-beta model.

use std::{error::Error, num::NonZeroUsize, path::PathBuf};

use clap::{Parser, ValueEnum};
use race_language_model::{data::DatasetSplit, double_beta::evaluate};

#[derive(Parser)]
struct Args {
    /// Verified double-beta-v1 model-only export directory.
    #[arg(long)]
    model: PathBuf,
    /// Prepared dataset manifest.
    #[arg(long)]
    data: PathBuf,
    #[arg(long, value_enum)]
    split: HeldOutSplit,
    #[arg(long, default_value = "8")]
    batch_size: NonZeroUsize,
    #[arg(long)]
    length_aware: bool,
}

#[derive(Clone, Copy, ValueEnum)]
enum HeldOutSplit {
    Validation,
    Test,
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = Args::parse();
    let split = match args.split {
        HeldOutSplit::Validation => DatasetSplit::Validation,
        HeldOutSplit::Test => DatasetSplit::Test,
    };
    let report = evaluate(
        &args.model,
        &args.data,
        split,
        args.batch_size.get(),
        args.length_aware,
    )?;
    println!("{}", serde_json::to_string(&report)?);
    Ok(())
}
