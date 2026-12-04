use burn::config::{Config, config_to_json};
use burn_pack::{AtomicFile, Error as PackError};
use clap::{Parser, Subcommand};
use race_language_model::config::RunConfig;
use race_language_model::data::{DEFAULT_SEED, DEFAULT_WINDOW, PrepareOptions, prepare_data};
use std::{error::Error, fs, io::Write, path::PathBuf, process::ExitCode};

#[derive(Parser)]
#[command(
    version,
    about = "Prepare local data and validate RACE language model configurations",
    args_conflicts_with_subcommands = true,
    subcommand_negates_reqs = true
)]
struct Args {
    /// Runtime JSON config. Omit to use the smoke configuration.
    #[arg(long, value_name = "JSON")]
    config: Option<PathBuf>,
    /// Directory for the resolved run configuration.
    #[arg(long, value_name = "DIR", required = true)]
    run_dir: Option<PathBuf>,
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// Prepare a deterministic local token dataset.
    PrepareData {
        /// UTF-8 JSONL documents with an ID and text on each line.
        #[arg(long, value_name = "JSONL")]
        input: PathBuf,
        /// Local fixed-vocabulary tokenizer JSON.
        #[arg(long, value_name = "JSON")]
        tokenizer: PathBuf,
        /// New directory for the dataset artifacts.
        #[arg(long, value_name = "DIR")]
        output: PathBuf,
        /// Seed for the document split.
        #[arg(long, default_value_t = DEFAULT_SEED)]
        seed: u64,
        /// Maximum number of input-target pairs in a window.
        #[arg(long, default_value_t = DEFAULT_WINDOW)]
        window: usize,
        /// Optional declared revision of the local source.
        #[arg(long)]
        source_revision: Option<String>,
        /// Optional declared license of the local source.
        #[arg(long)]
        source_license: Option<String>,
    },
}

fn resolve_run(config: Option<PathBuf>, run_dir: PathBuf) -> Result<PathBuf, Box<dyn Error>> {
    let config = match config {
        Some(path) => RunConfig::load(&path)
            .map_err(|error| format!("cannot load '{}': {error}", path.display()))?,
        None => RunConfig::default(),
    };
    config.validate()?;

    fs::create_dir_all(&run_dir)
        .map_err(|error| format!("cannot create '{}': {error}", run_dir.display()))?;
    let output = run_dir.join("resolved-config.json");
    let json = config_to_json(&config);
    let (scratch, mut file) = AtomicFile::create(&output)?;
    file.write_all(json.as_bytes())
        .and_then(|()| file.sync_all())
        .map_err(|error| format!("cannot write '{}': {error}", output.display()))?;
    drop(file);

    match scratch.commit_new() {
        Ok(()) => Ok(output),
        Err(PackError::AlreadyExists(_)) => {
            let existing = fs::read(&output)
                .map_err(|error| format!("cannot read '{}': {error}", output.display()))?;
            if existing == json.as_bytes() {
                Ok(output)
            } else {
                Err(format!(
                    "'{}' already contains a different resolved config",
                    output.display()
                )
                .into())
            }
        }
        Err(error) => Err(error.into()),
    }
}

fn main() -> ExitCode {
    let args = Args::parse();
    let (label, result) = match args.command {
        Some(Command::PrepareData {
            input,
            tokenizer,
            output,
            seed,
            window,
            source_revision,
            source_license,
        }) => (
            "Prepared dataset manifest",
            prepare_data(
                &input,
                &tokenizer,
                &output,
                &PrepareOptions {
                    seed,
                    window,
                    source_revision: source_revision.as_deref(),
                    source_license: source_license.as_deref(),
                },
            ),
        ),
        None => (
            "Resolved configuration",
            args.run_dir
                .ok_or_else(|| "--run-dir is required".into())
                .and_then(|run_dir| resolve_run(args.config, run_dir)),
        ),
    };
    match result {
        Ok(path) => {
            println!("{label} at {}", path.display());
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
