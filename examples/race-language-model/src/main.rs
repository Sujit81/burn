use burn::config::{Config, config_to_json};
use burn_pack::{AtomicFile, Error as PackError};
use clap::{Parser, Subcommand};
use race_language_model::cache::CacheReadoutPreference;
#[cfg(feature = "autodiff")]
use race_language_model::checkpoint::EpochOptions;
use race_language_model::config::RunConfig;
use race_language_model::data::{DEFAULT_SEED, DEFAULT_WINDOW, PrepareOptions, prepare_data};
#[cfg(feature = "autodiff")]
use race_language_model::inference::export_checkpoint;
use race_language_model::inference::{
    BosPolicy, GenerationPrompt, InferenceMode, SamplingPolicy, generate_model_bundle_cuda,
    generate_model_bundle_with_readout, score_model_bundle,
};
#[cfg(feature = "autodiff")]
use race_language_model::training::{
    EpochExecutionOptions, PreparedMeasurementOptions, PreparedSmokeOptions, PreparedStepOptions,
    RestartCadence, RestartOptions, resume_prepared_epochs_with_execution,
    train_prepared_epochs_with_execution, train_prepared_measured, train_prepared_smoke,
    train_prepared_step,
};
use race_language_model::transfer::init_from_exact;
use std::{error::Error, fs, io::Write, path::PathBuf, process::ExitCode};

#[derive(Parser)]
#[command(
    version,
    about = "Prepare local data and run the RACE language model example",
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

#[derive(Clone, Copy, clap::ValueEnum)]
enum ReadoutArg {
    /// Use the composed readout.
    Composed,
    /// Use the native Flex readout. Requires the native-flex feature.
    NativeFlex,
    /// Use native Flex when available, with the composed readout as fallback.
    Auto,
}

impl From<ReadoutArg> for CacheReadoutPreference {
    fn from(arg: ReadoutArg) -> Self {
        match arg {
            ReadoutArg::Composed => Self::Composed,
            ReadoutArg::NativeFlex => Self::NativeFlex,
            ReadoutArg::Auto => Self::Auto,
        }
    }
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
    /// Run one AdamW update with training windows from a verified local dataset.
    #[cfg(feature = "autodiff")]
    TrainStep(TrainingArgs),
    /// Run a fixed number of AdamW updates and score held-out validation before and after.
    #[cfg(feature = "autodiff")]
    TrainSmoke {
        #[command(flatten)]
        training: TrainingArgs,
        /// Number of optimizer updates to run.
        #[arg(long, default_value_t = 20)]
        updates: usize,
        /// Maximum number of windows per held-out batch.
        #[arg(long, default_value_t = 4)]
        eval_batch_size: usize,
        #[command(flatten)]
        schedule: ScheduleArgs,
    },
    /// Train for complete epochs and publish a new training checkpoint.
    #[cfg(feature = "autodiff")]
    TrainEpochs {
        #[command(flatten)]
        training: TrainingArgs,
        #[command(flatten)]
        schedule: ScheduleArgs,
        /// Number of complete epochs to train.
        #[arg(long)]
        epochs: usize,
        /// New directory for the completed checkpoint.
        #[arg(long, value_name = "DIR")]
        save: PathBuf,
        #[command(flatten)]
        execution: EpochExecutionArgs,
    },
    /// Measure complete AdamW updates and preserve exact cutoff and equal-work artifacts.
    #[cfg(feature = "autodiff")]
    TrainMeasured {
        #[command(flatten)]
        training: TrainingArgs,
        #[command(flatten)]
        schedule: ScheduleArgs,
        /// Minimum seconds of successful measured update groups.
        #[arg(long)]
        measure_seconds: f64,
        /// Successful warm-up groups retained in model state and excluded from the timer.
        #[arg(long, default_value_t = 2)]
        measurement_warmup_groups: usize,
        /// Predeclared completed epoch for the equal-work checkpoint.
        #[arg(long)]
        equal_work_epoch: usize,
        /// New directory for the trace and evaluation artifacts.
        #[arg(long, value_name = "DIR")]
        output_dir: PathBuf,
    },
    /// Continue from a completed checkpoint or an update restart.
    #[cfg(feature = "autodiff")]
    Resume {
        /// Directory containing a completed checkpoint or a committed update restart.
        #[arg(long, value_name = "DIR")]
        checkpoint: PathBuf,
        /// Prepared dataset manifest matching the checkpoint.
        #[arg(long, value_name = "MANIFEST")]
        data: PathBuf,
        /// Number of epoch boundaries to reach, including the end of an in-progress epoch.
        #[arg(long)]
        epochs: usize,
        /// New directory for the advanced checkpoint, if requested.
        #[arg(long, value_name = "DIR")]
        save: Option<PathBuf>,
        #[command(flatten)]
        execution: EpochExecutionArgs,
    },
    /// Export a complete training checkpoint as an immutable model-only bundle.
    #[cfg(feature = "autodiff")]
    ExportModel {
        /// Directory containing a complete epoch checkpoint.
        #[arg(long, value_name = "DIR")]
        checkpoint: PathBuf,
        /// New directory for the model export.
        #[arg(long, value_name = "DIR")]
        output: PathBuf,
        /// Optional comma-separated token IDs to score on the source checkpoint.
        #[arg(long, value_delimiter = ',', value_name = "ID,ID,...")]
        probe_tokens: Option<Vec<u32>>,
        /// Absolute start position for the source probe. Defaults to 0.
        #[arg(long, requires = "probe_tokens")]
        start_position: Option<usize>,
    },
    /// Score the final prompt position from a verified model-only bundle.
    Logits {
        /// Directory containing a complete model export.
        #[arg(long, value_name = "DIR")]
        model: PathBuf,
        /// Comma-separated prompt token IDs.
        #[arg(long, value_delimiter = ',', value_name = "ID,ID,...", required = true)]
        tokens: Vec<u32>,
        /// Absolute start position. The supplied prompt starts with empty attention history.
        #[arg(long, default_value_t = 0)]
        start_position: usize,
        /// Require this attention profile in the export.
        #[arg(long, value_enum)]
        expect_mode: Option<InferenceMode>,
        /// Require the bundle tokenizer to match this exact local file.
        #[arg(long, value_name = "JSON")]
        tokenizer: Option<PathBuf>,
    },
    /// Generate a completion from a verified local RACE model bundle.
    Generate {
        /// Directory containing a complete RACE model export.
        #[arg(long, value_name = "DIR")]
        model: PathBuf,
        /// Cache readout for the model.
        #[arg(long, value_enum, default_value_t = ReadoutArg::Composed)]
        readout: ReadoutArg,
        /// CUDA hardware index for this request. Requires the native-cubecl-cuda feature.
        #[arg(long, value_name = "INDEX", conflicts_with = "readout")]
        cuda_device: Option<usize>,
        /// Comma-separated prompt token IDs.
        #[arg(
            long,
            value_delimiter = ',',
            value_name = "ID,ID,...",
            required_unless_present = "prompt",
            conflicts_with = "prompt"
        )]
        tokens: Option<Vec<u32>>,
        /// Completion text to tokenize with the bundle's vocabulary and leading BOS.
        #[arg(long, value_name = "TEXT")]
        prompt: Option<String>,
        /// Maximum number of emitted tokens including EOS.
        #[arg(long)]
        max_new_tokens: usize,
        /// Select the highest-scoring eligible token. This is the default.
        #[arg(long, conflicts_with = "temperature")]
        greedy: bool,
        /// Use stochastic sampling at this positive temperature.
        #[arg(long, requires = "seed")]
        temperature: Option<f64>,
        /// Limit sampling to the highest-scoring K eligible tokens.
        #[arg(long, requires = "temperature")]
        top_k: Option<usize>,
        /// Keep the highest-scoring tokens whose cumulative probability reaches P.
        #[arg(long, requires = "temperature")]
        top_p: Option<f64>,
        /// Seed for this request's sampling stream.
        #[arg(long, requires = "temperature")]
        seed: Option<u64>,
        /// Insert the verified BOS if supplied token IDs do not start with it.
        #[arg(long)]
        prepend_bos: bool,
    },
    /// Serve scheduled RACE generation on loopback.
    #[cfg(feature = "service")]
    Serve {
        /// Directory containing a complete RACE model export.
        #[arg(long, value_name = "DIR")]
        model: PathBuf,
        /// Cache readout for all requests.
        #[arg(long, value_enum, default_value_t = ReadoutArg::Composed)]
        readout: ReadoutArg,
        /// Loopback address. Use port zero to select an unused port.
        #[arg(long, default_value = "127.0.0.1:3000")]
        listen: std::net::SocketAddr,
        /// Maximum number of admitted requests.
        #[arg(long, default_value_t = 8)]
        max_sessions: usize,
        /// Number of HTTP requests waiting for slot admission.
        #[arg(long, default_value_t = 8)]
        queue_capacity: usize,
        /// Number of buffered SSE events per request.
        #[arg(long, default_value_t = 4)]
        stream_capacity: usize,
    },
    /// Initialize a compatible RACE bundle from the shared weights of an Exact export.
    InitFromExact {
        /// Directory containing a verified model-only Exact export.
        #[arg(long, value_name = "DIR")]
        source: PathBuf,
        /// Target RACE runtime configuration JSON.
        #[arg(long, value_name = "JSON")]
        config: PathBuf,
        /// New directory for the initialized model bundle.
        #[arg(long, value_name = "DIR")]
        output: PathBuf,
        /// Seed for fresh frozen RACE planes.
        #[arg(long)]
        plane_seed: u64,
    },
}

#[cfg(feature = "autodiff")]
#[derive(clap::Args)]
struct ScheduleArgs {
    /// Maximum number of microbatches in one optimizer update.
    #[arg(long, default_value_t = 1)]
    accumulation_steps: usize,
    /// Number of committed updates in linear warmup.
    #[arg(long, default_value_t = 0)]
    warmup_updates: usize,
}

#[cfg(feature = "autodiff")]
#[derive(clap::Args)]
struct EpochExecutionArgs {
    /// New JSONL file for step records. The JSON report then has an empty steps array.
    #[arg(long, value_name = "FILE")]
    step_log: Option<PathBuf>,
    /// Pad to each batch's largest window. Use the same setting on training and resume.
    #[arg(long)]
    length_aware: bool,
    /// Sort seeded pools of this many windows by length before shuffling full microbatches.
    #[arg(long, value_name = "N", requires = "length_aware")]
    length_bucket_size: Option<std::num::NonZeroUsize>,
    /// Number of collated microbatches that can wait in the ordered queue. Zero collates inline.
    #[arg(long, default_value_t = 0)]
    prefetch_batches: usize,
    /// Parent directory for the step-numbered restart bundles.
    #[arg(long, value_name = "DIR", requires = "restart_cadence")]
    restart_dir: Option<PathBuf>,
    #[command(flatten)]
    restart_cadence: RestartCadenceArgs,
}

#[cfg(feature = "autodiff")]
#[derive(clap::Args)]
#[group(id = "restart_cadence", multiple = false)]
struct RestartCadenceArgs {
    /// Publish a restart bundle at every N committed optimizer updates.
    #[arg(long, value_name = "N", requires = "restart_dir")]
    restart_every: Option<std::num::NonZeroUsize>,
    /// Publish a restart at the first committed group after N seconds since the last save.
    #[arg(long, value_name = "N", requires = "restart_dir")]
    restart_every_seconds: Option<std::num::NonZeroU64>,
}

#[cfg(feature = "autodiff")]
impl EpochExecutionArgs {
    fn options(&self) -> EpochExecutionOptions<'_> {
        let cadence = self
            .restart_cadence
            .restart_every
            .map(RestartCadence::Updates)
            .or_else(|| {
                self.restart_cadence
                    .restart_every_seconds
                    .map(RestartCadence::Seconds)
            });
        EpochExecutionOptions {
            step_log: self.step_log.as_deref(),
            length_aware: self.length_aware,
            length_bucket_size: self.length_bucket_size,
            prefetch_batches: self.prefetch_batches,
            restart: cadence
                .zip(self.restart_dir.as_deref())
                .map(|(cadence, directory)| RestartOptions { directory, cadence }),
        }
    }
}

#[cfg(feature = "autodiff")]
#[derive(clap::Args)]
struct TrainingArgs {
    /// Prepared dataset manifest JSON.
    #[arg(long, value_name = "MANIFEST")]
    data: PathBuf,
    /// Runtime JSON config. Omit to use the smoke configuration.
    #[arg(long, value_name = "JSON")]
    config: Option<PathBuf>,
    /// Maximum train windows per microbatch. Defaults to 1 for train-step and 4 otherwise.
    #[arg(long)]
    batch_size: Option<usize>,
    /// Base learning rate for each update after any warmup.
    #[arg(long, default_value_t = 0.001)]
    learning_rate: f64,
    /// Seed used to shuffle the training split.
    #[arg(long, default_value_t = 0)]
    data_seed: u64,
    /// Seed for the decoder's shared trainable weights.
    #[arg(long, default_value_t = 0)]
    weight_seed: u64,
    /// Seed for frozen RACE planes.
    #[arg(long, default_value_t = 1)]
    plane_seed: u64,
}

#[cfg(feature = "autodiff")]
impl TrainingArgs {
    fn resolve(
        self,
        default_batch_size: usize,
    ) -> Result<(RunConfig, PathBuf, PreparedStepOptions), Box<dyn Error>> {
        let config = load_config(self.config)?;
        let options = PreparedStepOptions {
            batch_size: self.batch_size.unwrap_or(default_batch_size),
            learning_rate: self.learning_rate,
            data_seed: self.data_seed,
            weight_seed: self.weight_seed,
            plane_seed: self.plane_seed,
        };
        Ok((config, self.data, options))
    }
}

fn load_config(config: Option<PathBuf>) -> Result<RunConfig, Box<dyn Error>> {
    match config {
        Some(path) => RunConfig::load(&path)
            .map_err(|error| format!("cannot load '{}': {error}", path.display()).into()),
        None => Ok(RunConfig::default()),
    }
}

fn resolve_run(config: Option<PathBuf>, run_dir: PathBuf) -> Result<PathBuf, Box<dyn Error>> {
    let config = load_config(config)?;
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

fn run(args: Args) -> Result<String, Box<dyn Error>> {
    match args.command {
        Some(Command::PrepareData {
            input,
            tokenizer,
            output,
            seed,
            window,
            source_revision,
            source_license,
        }) => {
            let path = prepare_data(
                &input,
                &tokenizer,
                &output,
                &PrepareOptions {
                    seed,
                    window,
                    source_revision: source_revision.as_deref(),
                    source_license: source_license.as_deref(),
                },
            )?;
            Ok(format!("Prepared dataset manifest at {}", path.display()))
        }
        #[cfg(feature = "autodiff")]
        Some(Command::TrainStep(training)) => {
            let (config, data, options) = training.resolve(1)?;
            let report = train_prepared_step(&config, &data, options)?;
            Ok(serde_json::to_string(&report)?)
        }
        #[cfg(feature = "autodiff")]
        Some(Command::TrainSmoke {
            training,
            updates,
            eval_batch_size,
            schedule,
        }) => {
            let (config, data, step) = training.resolve(4)?;
            let options = PreparedSmokeOptions {
                step,
                updates,
                eval_batch_size,
                accumulation_steps: schedule.accumulation_steps,
                warmup_updates: schedule.warmup_updates,
            };
            let report = train_prepared_smoke(&config, &data, options)?;
            Ok(serde_json::to_string(&report)?)
        }
        #[cfg(feature = "autodiff")]
        Some(Command::TrainEpochs {
            training,
            schedule,
            epochs,
            save,
            execution,
        }) => {
            let (config, data, step) = training.resolve(4)?;
            let options = EpochOptions {
                step,
                accumulation_steps: schedule.accumulation_steps,
                warmup_updates: schedule.warmup_updates,
            };
            let report = train_prepared_epochs_with_execution(
                &config,
                &data,
                epochs,
                &save,
                options,
                execution.options(),
            )?;
            Ok(serde_json::to_string(&report)?)
        }
        #[cfg(feature = "autodiff")]
        Some(Command::TrainMeasured {
            training,
            schedule,
            measure_seconds,
            measurement_warmup_groups,
            equal_work_epoch,
            output_dir,
        }) => {
            let (config, data, step) = training.resolve(4)?;
            let options = PreparedMeasurementOptions {
                epoch: EpochOptions {
                    step,
                    accumulation_steps: schedule.accumulation_steps,
                    warmup_updates: schedule.warmup_updates,
                },
                measure_seconds,
                measurement_warmup_groups,
                equal_work_epoch,
            };
            let report = train_prepared_measured(&config, &data, &output_dir, options)?;
            Ok(serde_json::to_string(&report)?)
        }
        #[cfg(feature = "autodiff")]
        Some(Command::Resume {
            checkpoint,
            data,
            epochs,
            save,
            execution,
        }) => {
            let report = resume_prepared_epochs_with_execution(
                &checkpoint,
                &data,
                epochs,
                save.as_deref(),
                execution.options(),
            )?;
            Ok(serde_json::to_string(&report)?)
        }
        #[cfg(feature = "autodiff")]
        Some(Command::ExportModel {
            checkpoint,
            output,
            probe_tokens,
            start_position,
        }) => {
            let probe = probe_tokens
                .as_deref()
                .map(|tokens| (tokens, start_position.unwrap_or_default()));
            let report = export_checkpoint(&checkpoint, &output, probe)?;
            Ok(serde_json::to_string(&report)?)
        }
        Some(Command::Logits {
            model,
            tokens,
            start_position,
            expect_mode,
            tokenizer,
        }) => {
            let report = score_model_bundle(
                &model,
                &tokens,
                start_position,
                expect_mode,
                tokenizer.as_deref(),
            )?;
            Ok(serde_json::to_string(&report)?)
        }
        Some(Command::Generate {
            model,
            readout,
            cuda_device,
            tokens,
            prompt,
            max_new_tokens,
            greedy,
            temperature,
            top_k,
            top_p,
            seed,
            prepend_bos,
        }) => {
            let prompt = match prompt.as_deref() {
                Some(text) => GenerationPrompt::Text(text),
                None => GenerationPrompt::Tokens {
                    ids: tokens
                        .as_deref()
                        .ok_or("prompt text or token IDs are required")?,
                    bos: if prepend_bos {
                        BosPolicy::PrependIfMissing
                    } else {
                        BosPolicy::AsProvided
                    },
                },
            };
            let policy = match (greedy, temperature) {
                (false, Some(temperature)) => SamplingPolicy::Temperature {
                    temperature,
                    top_k,
                    top_p,
                    seed: seed.ok_or("temperature sampling requires a seed")?,
                },
                _ => SamplingPolicy::Greedy,
            };
            let report = match cuda_device {
                Some(index) => {
                    generate_model_bundle_cuda(&model, index, prompt, max_new_tokens, policy)?
                }
                None => generate_model_bundle_with_readout(
                    &model,
                    prompt,
                    max_new_tokens,
                    policy,
                    readout.into(),
                )?,
            };
            Ok(serde_json::to_string(&report)?)
        }
        #[cfg(feature = "service")]
        Some(Command::Serve {
            model,
            readout,
            listen,
            max_sessions,
            queue_capacity,
            stream_capacity,
        }) => {
            use race_language_model::service::{ServiceLimits, serve_with_readout};
            serve_with_readout(
                &model,
                listen,
                ServiceLimits {
                    max_sessions,
                    queue_capacity,
                    stream_capacity,
                },
                readout.into(),
            )?;
            Ok(String::new())
        }
        Some(Command::InitFromExact {
            source,
            config,
            output,
            plane_seed,
        }) => {
            let config = load_config(Some(config))?;
            let report = init_from_exact(&source, &config, &output, plane_seed)?;
            Ok(serde_json::to_string(&report)?)
        }
        None => {
            let run_dir = args.run_dir.ok_or("--run-dir is required")?;
            let path = resolve_run(args.config, run_dir)?;
            Ok(format!("Resolved configuration at {}", path.display()))
        }
    }
}

fn main() -> ExitCode {
    match run(Args::parse()) {
        Ok(output) => {
            if !output.is_empty() {
                println!("{output}");
            }
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use clap::error::ErrorKind;

    use super::*;

    const GENERATE: [&str; 8] = [
        "race-language-model",
        "generate",
        "--model",
        "missing-generation-bundle",
        "--tokens",
        "1",
        "--max-new-tokens",
        "1",
    ];

    #[test]
    fn generate_cuda_accepts_the_default_and_conflicts_with_each_explicit_cpu_readout() {
        let default = Args::try_parse_from(GENERATE).unwrap();
        assert!(matches!(
            default.command,
            Some(Command::Generate {
                cuda_device: None,
                readout: ReadoutArg::Composed,
                ..
            })
        ));
        let cuda =
            Args::try_parse_from(GENERATE.into_iter().chain(["--cuda-device", "2"])).unwrap();
        assert!(matches!(
            cuda.command,
            Some(Command::Generate {
                cuda_device: Some(2),
                readout: ReadoutArg::Composed,
                ..
            })
        ));
        for readout in ["composed", "native-flex", "auto"] {
            let Err(error) = Args::try_parse_from(GENERATE.into_iter().chain([
                "--cuda-device",
                "2",
                "--readout",
                readout,
            ])) else {
                panic!("accepted CUDA with an explicit {readout} readout");
            };
            assert_eq!(error.kind(), ErrorKind::ArgumentConflict);
        }
    }

    #[cfg(not(feature = "native-cubecl-cuda"))]
    #[test]
    fn generate_cuda_with_no_feature_fails_before_opening_the_model() {
        let parsed =
            Args::try_parse_from(GENERATE.into_iter().chain(["--cuda-device", "0"])).unwrap();
        let error = run(parsed).unwrap_err();
        assert_eq!(
            error.to_string(),
            "CUDA generation requires the native-cubecl-cuda feature"
        );
    }

    #[cfg(feature = "service")]
    #[test]
    fn serve_rejects_the_generate_cuda_selector() {
        let Err(error) = Args::try_parse_from([
            "race-language-model",
            "serve",
            "--model",
            "missing-generation-bundle",
            "--cuda-device",
            "0",
        ]) else {
            panic!("accepted the CUDA generation selector on serve");
        };
        assert_eq!(error.kind(), ErrorKind::UnknownArgument);
    }
}
