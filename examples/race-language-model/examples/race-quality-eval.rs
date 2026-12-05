//! Score held-out partitions of a prepared dataset with one verified model export.

use std::{error::Error, path::PathBuf};

use clap::{Parser, ValueEnum};
use race_language_model::{
    artifact::load_model_bundle,
    batch::{InputMode, TokenBatcher},
    data::{DatasetSplit, load_prepared_split},
    evaluation::{evaluate_split, evaluate_split_length_aware},
};
use serde_json::json;

#[derive(Parser)]
struct Args {
    /// Verified model-only export directory.
    #[arg(long)]
    model: PathBuf,
    /// Prepared dataset manifest for the requested held-out partition or partitions.
    #[arg(long)]
    data: PathBuf,
    /// Maximum number of windows in a scoring batch.
    #[arg(long, default_value_t = 8)]
    batch_size: usize,
    /// Score one held-out partition. Omit this option to score both.
    #[arg(long, value_enum)]
    split: Option<HeldOutSplit>,
    /// Pad each scoring batch to its longest target-bearing window.
    #[arg(long)]
    length_aware: bool,
}

#[derive(Clone, Copy, ValueEnum)]
enum HeldOutSplit {
    Validation,
    Test,
}

impl HeldOutSplit {
    fn identity(self) -> (DatasetSplit, &'static str) {
        match self {
            Self::Validation => (DatasetSplit::Validation, "validation"),
            Self::Test => (DatasetSplit::Test, "test"),
        }
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = Args::parse();
    let bundle = load_model_bundle(&args.model)?;
    let requested = args.split.as_ref().map_or(
        &[HeldOutSplit::Validation, HeldOutSplit::Test][..],
        std::slice::from_ref,
    );
    let splits = requested
        .iter()
        .map(|choice| {
            let (split, key) = choice.identity();
            load_prepared_split(&args.data, split).map(|data| (key, data))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let dataset_manifest_sha256 = &splits[0].1.manifest_sha256;
    let tokenizer = &bundle.manifest.tokenizer;
    if splits.iter().any(|(_, split)| {
        split.tokenizer_sha256 != tokenizer.artifact.sha256
            || split.vocab_size != tokenizer.vocab_size
            || split.special_ids != tokenizer.special_ids
    }) {
        return Err("held-out dataset tokenizer differs from the model bundle tokenizer".into());
    }
    if splits
        .iter()
        .any(|(_, split)| split.manifest_sha256 != *dataset_manifest_sha256)
    {
        return Err("prepared dataset identity changed between held-out partitions".into());
    }

    let mut metrics = json!({
        "model_manifest_sha256": bundle.manifest_sha256,
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "tokenizer_sha256": tokenizer.artifact.sha256,
        "config": bundle.decoder.run_config(),
    });
    let evaluate = if args.length_aware {
        evaluate_split_length_aware
    } else {
        evaluate_split
    };
    for (key, split) in splits {
        let batcher = TokenBatcher {
            width: split.max_targets,
            vocab_size: tokenizer.vocab_size,
            pad_id: tokenizer.special_ids.pad,
            input_mode: InputMode::Paired,
        };
        metrics[key] = serde_json::to_value(evaluate(
            &bundle.decoder,
            &split,
            &batcher,
            args.batch_size,
        )?)?;
    }
    println!("{}", serde_json::to_string(&metrics)?);
    Ok(())
}
