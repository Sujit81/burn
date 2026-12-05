//! Opt-in admission and frozen operator diagnostics for the RACE quality campaign.

use std::{error::Error, path::PathBuf};

use clap::{Parser, Subcommand};
use serde_json::json;

#[path = "race_quality_experiment/spec.rs"]
mod spec;

use spec::ProbeSpec;

#[derive(Parser)]
#[command(about = "Inspect, preflight or run a frozen RACE quality probe")]
struct Args {
    /// Explicit version-one JSON probe specification.
    #[arg(long)]
    spec: PathBuf,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Validate the spec and print its resolved identity without opening inputs.
    Inspect,
    /// Also open and verify the named model exports. Dataset rows are not loaded.
    Preflight,
    /// Execute the registered frozen operator comparisons and emit JSONL.
    Probe,
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = Args::parse();
    let spec = ProbeSpec::load(&args.spec)?;
    let spec_sha256 = spec.digest()?;
    let (admission, verified_models) = match args.command {
        Command::Inspect => ("spec-only", None),
        Command::Preflight => ("models-verified", Some(spec.verify_models()?)),
        Command::Probe => return spec::probe::run(&spec, &spec_sha256),
    };
    let receipt = json!({
        "schema_version": 1,
        "admission": admission,
        "execution_available": spec::probe::available(&spec),
        "probe_executed": false,
        "dataset_verified": false,
        "resolved_spec_sha256": spec_sha256,
        "resolved_spec": spec,
        "verified_models": verified_models,
    });
    println!("{}", serde_json::to_string(&receipt)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_requires_explicit_spec_and_refuses_unimplemented_stages() {
        assert!(Args::try_parse_from(["example", "inspect"]).is_err());
        assert!(Args::try_parse_from(["example", "probe"]).is_err());
        assert!(Args::try_parse_from(["example", "--spec", "example.json", "train"]).is_err());
        assert!(Args::try_parse_from(["example", "--spec", "example.json", "evaluate"]).is_err());
        let args = Args::try_parse_from(["example", "--spec", "example.json", "inspect"]).unwrap();
        assert_eq!(args.spec, PathBuf::from("example.json"));
        assert!(matches!(args.command, Command::Inspect));
    }
}
