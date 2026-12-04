//! Score both held-out partitions of a prepared dataset with one verified model export.

use std::{error::Error, path::PathBuf};

use clap::Parser;
use race_language_model::{
    artifact::load_model_bundle,
    batch::{InputMode, TokenBatcher},
    data::{DatasetSplit, load_prepared_split},
    evaluation::evaluate_split,
};
use serde_json::json;

#[derive(Parser)]
struct Args {
    /// Verified model-only export directory.
    #[arg(long)]
    model: PathBuf,
    /// Prepared dataset manifest for nonempty validation and test partitions.
    #[arg(long)]
    data: PathBuf,
    /// Maximum number of windows in a scoring batch.
    #[arg(long, default_value_t = 8)]
    batch_size: usize,
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = Args::parse();
    let bundle = load_model_bundle(&args.model)?;
    let validation = load_prepared_split(&args.data, DatasetSplit::Validation)?;
    let test = load_prepared_split(&args.data, DatasetSplit::Test)?;
    let tokenizer = &bundle.manifest.tokenizer;
    if [&validation, &test].into_iter().any(|split| {
        split.tokenizer_sha256 != tokenizer.artifact.sha256
            || split.vocab_size != tokenizer.vocab_size
            || split.special_ids != tokenizer.special_ids
    }) {
        return Err("held-out dataset tokenizer differs from the model bundle tokenizer".into());
    }
    if validation.manifest_sha256 != test.manifest_sha256 {
        return Err("prepared dataset identity changed between held-out partitions".into());
    }

    let batcher = TokenBatcher {
        width: validation.max_targets,
        vocab_size: tokenizer.vocab_size,
        pad_id: tokenizer.special_ids.pad,
        input_mode: InputMode::Paired,
    };
    let metrics = json!({
        "model_manifest_sha256": bundle.manifest_sha256,
        "dataset_manifest_sha256": validation.manifest_sha256,
        "tokenizer_sha256": tokenizer.artifact.sha256,
        "config": bundle.decoder.run_config(),
        "validation": evaluate_split(&bundle.decoder, &validation, &batcher, args.batch_size)?,
        "test": evaluate_split(&bundle.decoder, &test, &batcher, args.batch_size)?,
    });
    println!("{}", serde_json::to_string(&metrics)?);
    Ok(())
}
