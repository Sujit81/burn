use burn::config::{Config, config_to_json};
use burn_pack::{AtomicFile, Error as PackError};
use clap::Parser;
use race_language_model::config::RunConfig;
use std::{error::Error, fs, io::Write, path::PathBuf, process::ExitCode};

#[derive(Parser)]
#[command(
    version,
    about = "Validate a RACE language model configuration for Flex"
)]
struct Args {
    /// Runtime JSON config. Omit to use the smoke configuration.
    #[arg(long, value_name = "JSON")]
    config: Option<PathBuf>,
    /// Directory for the resolved run configuration.
    #[arg(long, value_name = "DIR")]
    run_dir: PathBuf,
}

fn resolve_run(args: Args) -> Result<PathBuf, Box<dyn Error>> {
    let config = match args.config {
        Some(path) => RunConfig::load(&path)
            .map_err(|error| format!("cannot load '{}': {error}", path.display()))?,
        None => RunConfig::default(),
    };
    config.validate()?;

    fs::create_dir_all(&args.run_dir)
        .map_err(|error| format!("cannot create '{}': {error}", args.run_dir.display()))?;
    let output = args.run_dir.join("resolved-config.json");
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
    match resolve_run(Args::parse()) {
        Ok(path) => {
            println!("Resolved configuration at {}", path.display());
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
