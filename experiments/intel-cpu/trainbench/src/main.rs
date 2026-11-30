use std::{error::Error, path::PathBuf, process::ExitCode};
use trainbench::{
    config::{FrozenConfig, sha256_file},
    data::{self, DataDir},
    opbench, profile, report, run,
};

const USAGE: &str = "\
usage:
  trainbench train-tokenizer --config C --data-file F --out TOKENIZER.json
  trainbench prepare  --config C --data-file F --tokenizer T --out DIR
  trainbench train    --config C --data DIR --out RUN_DIR [--label L] [--steps N]
  trainbench compare  --base RUN_DIR... --candidate RUN_DIR...
  trainbench summary  RUN_DIR...
  trainbench profile  --config C [--repeats N]
  trainbench ops      --config C [--repeats N] [--filter TEXT]";

fn main() -> ExitCode {
    match real_main() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

/// Splits `--flag value...` arguments. A flag takes every following value up to the next flag.
fn flag(args: &[String], name: &str) -> Vec<String> {
    match args.iter().position(|a| a == name) {
        Some(i) => args[i + 1..]
            .iter()
            .take_while(|a| !a.starts_with("--"))
            .cloned()
            .collect(),
        None => Vec::new(),
    }
}

fn one(args: &[String], name: &str) -> Result<String, String> {
    let values = flag(args, name);
    match values.as_slice() {
        [value] => Ok(value.clone()),
        _ => Err(format!("{name} needs exactly one value\n{USAGE}")),
    }
}

fn real_main() -> Result<(), Box<dyn Error + Send + Sync>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(command) = args.first() else {
        return Err(USAGE.into());
    };
    let rest = &args[1..];
    match command.as_str() {
        "train-tokenizer" => {
            let (config, _) = FrozenConfig::load(&PathBuf::from(one(rest, "--config")?))?;
            let out = PathBuf::from(one(rest, "--out")?);
            let scratch = std::env::temp_dir().join("trainbench-tokenizer");
            data::train_tokenizer(
                &config,
                &PathBuf::from(one(rest, "--data-file")?),
                &out,
                &scratch,
            )?;
            println!("{}  {}", sha256_file(&out)?, out.display());
        }
        "prepare" => {
            let (config, _) = FrozenConfig::load(&PathBuf::from(one(rest, "--config")?))?;
            let manifest = data::prepare(
                &config,
                &PathBuf::from(one(rest, "--data-file")?),
                &PathBuf::from(one(rest, "--tokenizer")?),
                &DataDir(PathBuf::from(one(rest, "--out")?)),
            )?;
            println!("{}", serde_json::to_string_pretty(&manifest)?);
        }
        "train" => {
            let config_path = PathBuf::from(one(rest, "--config")?);
            let (config, config_sha) = FrozenConfig::load(&config_path)?;
            let steps = match flag(rest, "--steps").as_slice() {
                [] => None,
                [n] => Some(n.parse::<usize>()?),
                _ => return Err("--steps needs one value".into()),
            };
            let label = flag(rest, "--label")
                .first()
                .cloned()
                .unwrap_or_else(|| "run".into());
            let summary = run::run(
                &config,
                &config_sha,
                &DataDir(PathBuf::from(one(rest, "--data")?)),
                &PathBuf::from(one(rest, "--out")?),
                &label,
                steps,
            )?;
            println!("{}", report::table(&report::aggregate(&[summary])));
        }
        "profile" => {
            let (config, _) = FrozenConfig::load(&PathBuf::from(one(rest, "--config")?))?;
            let repeats = match flag(rest, "--repeats").as_slice() {
                [] => 5,
                [n] => n.parse::<usize>()?,
                _ => return Err("--repeats needs one value".into()),
            };
            println!("{}", profile::table(&profile::profile(&config, repeats)));
        }
        "ops" => {
            let (config, _) = FrozenConfig::load(&PathBuf::from(one(rest, "--config")?))?;
            let repeats = match flag(rest, "--repeats").as_slice() {
                [] => 9,
                [n] => n.parse::<usize>()?,
                _ => return Err("--repeats needs one value".into()),
            };
            let filter = flag(rest, "--filter");
            let filter = match filter.as_slice() {
                [] => None,
                [text] => Some(text.as_str()),
                _ => return Err("--filter needs one value".into()),
            };
            println!(
                "{}",
                opbench::table(&opbench::run(&config, repeats, filter))
            );
        }
        "summary" => {
            let dirs: Vec<PathBuf> = rest.iter().map(PathBuf::from).collect();
            let runs = report::load_runs(&dirs)?;
            report::check_comparable(&runs)?;
            println!("{}", report::table(&report::aggregate(&runs)));
        }
        "compare" => {
            let load = |name: &str| -> Result<_, Box<dyn Error + Send + Sync>> {
                let dirs: Vec<PathBuf> = flag(rest, name).iter().map(PathBuf::from).collect();
                if dirs.is_empty() {
                    return Err(format!("{name} needs at least one run directory").into());
                }
                report::load_runs(&dirs)
            };
            let (base, candidate) = (load("--base")?, load("--candidate")?);
            let first_dir = |name: &str| PathBuf::from(&flag(rest, name)[0]);
            let loss_diff = report::LossDiff::of(
                &report::load_steps(first_dir("--base"))?,
                &report::load_steps(first_dir("--candidate"))?,
            );
            let all: Vec<_> = base.iter().chain(&candidate).cloned().collect();
            report::check_comparable(&all)?;
            println!(
                "{}",
                report::compare(&report::aggregate(&base), &report::aggregate(&candidate))
            );
            println!("{} (first run of each side)", loss_diff.describe());
        }
        other => return Err(format!("unknown command `{other}`\n{USAGE}").into()),
    }
    Ok(())
}
