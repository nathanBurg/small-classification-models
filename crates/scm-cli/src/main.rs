//! SCM CLI - Command-line interface for Small Classification Models

mod cache;
mod doctor;
mod embed;
pub(crate) use embed::image as embed_image;
mod encoders;
mod evaluate;
mod export;
mod hub;
mod init;
mod jobs;
mod leaderboard_cmd;
mod learning_curve;
mod models;
mod predict;
mod progress;
mod registry;
mod retrain;
mod serve;
mod sweep_cmd;
mod sweep_embed;
mod sweep_segmentation;
mod train_cmd;

use clap::{Parser, Subcommand, builder::TypedValueParser};
use scm_core::{CliError, redact::Redactor};
use serde_json::Value;
use std::path::{PathBuf, is_separator};
use std::sync::LazyLock;

static REDACTOR: LazyLock<Redactor> = LazyLock::new(Redactor::from_env);
const VERSION: &str = env!("CARGO_PKG_VERSION");

// Strip only leading current-directory components. Path::components would also
// hide interior and trailing dots from segmentation's lexical safety check.
fn strip_out_prefix(mut path: &str) -> &str {
    while let Some(rest) = path
        .strip_prefix('.')
        .and_then(|s| s.strip_prefix(is_separator))
    {
        path = rest.trim_start_matches(is_separator);
        if path.is_empty() {
            return ".";
        }
    }
    path
}

fn out_string() -> impl TypedValueParser<Value = String> {
    clap::builder::StringValueParser::new().map(|s| strip_out_prefix(&s).to_owned())
}

fn out_path() -> impl TypedValueParser<Value = PathBuf> {
    clap::builder::PathBufValueParser::new().map(|path| {
        path.to_str()
            .map(|s| PathBuf::from(strip_out_prefix(s)))
            .unwrap_or(path)
    })
}

#[derive(Parser)]
#[command(name = "scm")]
#[command(author = "Nathan Burg")]
#[command(version = VERSION)]
#[command(
    about = "Small Classification Models - Train lightweight ML models with pretrained encoders"
)]
#[command(long_about = None)]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,

    /// Output results as JSON
    #[arg(long, global = true)]
    json: bool,

    /// Start a long-running command as a background job
    #[arg(long, global = true)]
    detach: bool,
}

#[derive(Subcommand)]
enum Commands {
    /// Serve one saved model over local HTTP
    Serve {
        model: std::path::PathBuf,
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// Permit binding a non-loopback address without auth or TLS
        #[arg(long)]
        allow_remote: bool,
        #[arg(long, default_value_t = 8000)]
        port: u16,
        #[arg(long, default_value_t = 16 * 1024 * 1024)]
        max_body_bytes: usize,
    },

    /// Initialize a new SCM project
    Init {
        /// Project directory
        #[arg(default_value = ".")]
        path: String,
    },

    /// Dataset operations
    Dataset {
        #[command(subcommand)]
        command: DatasetCommands,
    },

    /// Generate embeddings for a dataset
    Embed {
        /// Dataset directory (`dataset.json` and `items.parquet`)
        dataset: String,

        /// Encoder to use
        #[arg(long, default_value = "minilm-l6")]
        encoder: String,

        /// Device (`auto` or `cpu`; `auto` runs on CPU)
        #[arg(long, default_value = "auto")]
        device: String,

        /// Cache root. With no directory, use `SCM_CACHE_DIR` or `~/.cache/scm/embeddings`.
        #[arg(long, num_args = 0..=1, default_missing_value = "")]
        cache: Option<String>,

        /// Rows encoded together
        #[arg(long, default_value_t = 32, value_parser = clap::value_parser!(u32).range(1..))]
        batch_size: u32,

        /// Intra-op threads for bulk text embedding. Defaults to the available CPU count.
        #[arg(long, value_parser = embed::parse_threads)]
        threads: Option<u32>,

        /// Use local encoder files in place of the default download cache
        #[arg(long)]
        model_dir: Option<std::path::PathBuf>,

        /// Override the default encoder registry (also settable with `SCM_ENCODERS_JSON`).
        #[arg(long)]
        registry: Option<std::path::PathBuf>,
    },

    /// Import a dataset, embed it, and train a model
    Train(train_cmd::Train),

    /// Run an automated model sweep
    Sweep {
        /// Dataset directory with `data.csv` (last column is the target)
        dataset: String,
        #[arg(long, default_value = "app_baseline")]
        preset: String,
        #[arg(long, default_value = "./scm-models", value_parser = out_string())]
        out: String,
        #[arg(long)]
        stub_encoder: bool,
        #[arg(long, default_value_t = 5)]
        folds: u32,
        #[arg(long, default_value = "auto")]
        task: String,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value_t = 16)]
        batch_size: u32,
        #[arg(long, default_value = "auto")]
        device: String,
        #[arg(long)]
        modality: Option<String>,
        #[arg(long, default_value = "5m")]
        time_budget: String,
        #[arg(long)]
        max_trials: Option<String>,
        /// Try MLP depths 1, 2, and 3 whenever the preset includes MLP
        #[arg(long)]
        deep_mlp: bool,
        /// Stop launching trials after this many minutes
        #[arg(long)]
        max_minutes: Option<String>,
        #[arg(long)]
        max_threads: Option<String>,
        #[arg(long)]
        max_memory: Option<String>,
        /// Precomputed embedding matrix (`.npy` or safetensors), aligned with the dataset
        #[arg(long)]
        embeddings: Option<String>,
        /// Right-hand matrix for similarity; --embeddings supplies the left-hand matrix
        #[arg(long, requires = "embeddings")]
        right_embeddings: Option<String>,
        /// Use a named cross-validation split from the dataset manifest
        #[arg(long)]
        split: Option<String>,
        /// JSON array of feature ops, fitted separately on each training fold
        #[arg(long)]
        feature_ops: Option<String>,
        /// Objective preset or JSON mapping of signed weights
        #[arg(long)]
        optimize_for: Option<String>,
        /// Tune out-of-fold thresholds for binary classification or multilabel (`fpr<=0.02` or `precision>=0.9`)
        #[arg(long)]
        threshold_target: Option<String>,
        /// Segmentation features (default `patch`). `auto` compares all three by image-grouped CV.
        #[arg(long, value_parser = ["patch", "filters", "filters+dinov2", "auto"])]
        pixel_features: Option<String>,
    },

    /// Show the leaderboard from a sweep
    Leaderboard {
        /// Sweep directory, or a sweep.json path
        sweep: String,
    },

    /// Evaluate a model
    Evaluate {
        /// Model directory, train output, or sweep directory
        model: String,

        /// Embeddings directory, raw CSV/Parquet, or imported dataset
        data: String,

        /// Cap BLAS/OpenMP threads (1 to 1024)
        #[arg(long)]
        max_threads: Option<String>,

        /// Measure batch-one encoder and head latency
        #[arg(long)]
        latency: bool,

        /// Use local encoder files in place of the default download cache
        #[arg(long)]
        model_dir: Option<std::path::PathBuf>,

        /// Embedding cache root for imported non-tabular data. Defaults to `SCM_CACHE_DIR` or `~/.cache/scm/embeddings`.
        #[arg(long, num_args = 0..=1, default_missing_value = "")]
        cache: Option<String>,

        /// Override the default encoder registry (also settable with `SCM_ENCODERS_JSON`).
        #[arg(long)]
        registry: Option<std::path::PathBuf>,
    },

    /// List, inspect, and remove registered models
    Models {
        #[command(subcommand)]
        command: models::Command,
    },

    /// Measure holdout accuracy at several training counts per class
    LearningCurve(learning_curve::Args),
    /// Refit a saved model on a folder-per-class dataset
    Retrain(retrain::Args),

    /// Score a portable model on text, tabular files, or embeddings
    Predict {
        /// Artifact directory (`manifest.json`, features, and head)
        #[arg(long)]
        model: std::path::PathBuf,

        /// Embeddings matrix (`.npy` f32/f64 or safetensors)
        #[arg(long, required_unless_present_any = ["cache", "left", "right", "inputs"])]
        embeddings: Option<std::path::PathBuf>,

        /// Left embedding matrix for a pair model (`.npy` or safetensors)
        #[arg(long)]
        left: Option<std::path::PathBuf>,

        /// Right embedding matrix for a pair model (`.npy` or safetensors)
        #[arg(long)]
        right: Option<std::path::PathBuf>,

        /// Cache root. Use `--cache -- INPUT...` for the default root with positional items.
        #[arg(long, num_args = 0..=1, default_missing_value = "")]
        cache: Option<String>,

        /// One content_sha256 per line. `-` reads stdin.
        #[arg(long)]
        keys: Option<String>,

        /// Text strings, CSV/Parquet files for a fitted tabular model, or items to hash with --cache.
        #[arg(value_name = "INPUT")]
        inputs: Vec<String>,

        /// Also write predictions to this path. For segmentation, supply a mask directory.
        #[arg(long, visible_alias = "out", value_parser = out_path())]
        output: Option<std::path::PathBuf>,
    },

    /// Export a model
    Export {
        /// Model directory, train output, or sweep directory
        model: String,

        /// Bundle directory
        #[arg(long, value_parser = out_string())]
        out: String,

        /// Replace an empty directory or a previous SCM export
        #[arg(long)]
        force: bool,
    },

    /// Publish and pull models on the Hugging Face Hub
    Hub {
        #[command(subcommand)]
        command: HubCommands,
    },

    /// Manage background jobs
    Jobs {
        #[command(subcommand)]
        command: Option<JobsCommands>,
    },

    /// Check system configuration
    Doctor {
        /// Path to the encoder registry JSON
        #[arg(long)]
        registry: Option<std::path::PathBuf>,
    },

    /// Encoder operations
    Encoders {
        #[command(subcommand)]
        command: EncodersCommands,
    },

    /// Cache operations
    Cache {
        #[command(subcommand)]
        command: CacheCommands,
    },
}

mod dataset_cmd;

#[derive(Subcommand)]
enum DatasetCommands {
    /// Import a class folder, CSV, JSONL, or Parquet source into a dataset directory
    Import {
        /// Class folder, segmentation folder, or CSV, JSONL, or Parquet file
        source: String,

        /// Dataset directory (default: ./scm-dataset)
        #[arg(long, default_value = "scm-dataset", value_parser = out_string())]
        out: String,

        /// auto, classification, multilabel, regression, similarity, quality-scoring, or segmentation
        #[arg(long, default_value = "auto")]
        task: String,

        #[command(flatten)]
        columns: dataset_cmd::ImportColumns,
    },

    /// Write cross-validation folds or a train/test holdout
    Split(dataset_cmd::SplitArgs),

    /// Summarize an imported dataset
    Inspect {
        /// Dataset directory (`dataset.json`)
        dataset_dir: String,
    },
}

#[derive(Subcommand)]
enum JobsCommands {
    /// List running jobs
    List,

    /// Get status of a job
    Status {
        /// Job ID
        job_id: String,
    },

    /// Cancel a job
    Cancel {
        /// Job ID
        job_id: String,
    },
}

#[derive(Subcommand)]
enum EncodersCommands {
    /// List available encoders
    List {
        /// Filter by modality
        #[arg(long)]
        modality: Option<String>,

        /// Override the default encoder registry (also settable with `SCM_ENCODERS_JSON`).
        #[arg(long)]
        registry: Option<std::path::PathBuf>,
    },

    /// Show an encoder's registry entry
    Show {
        /// Encoder name
        name: String,

        /// Override the default encoder registry (also settable with `SCM_ENCODERS_JSON`).
        #[arg(long)]
        registry: Option<std::path::PathBuf>,
    },

    /// Pre-fetch encoder weights
    Pull {
        /// Encoder name
        name: String,

        /// Override the default encoder registry (also settable with `SCM_ENCODERS_JSON`).
        #[arg(long)]
        registry: Option<std::path::PathBuf>,

        /// Directory for pulled files. Default: `SCM_ENCODERS_DIR/<name>` or `~/.cache/scm/encoders/<name>`.
        #[arg(long, value_parser = out_path())]
        out: Option<std::path::PathBuf>,
    },

    /// Resolve a Hugging Face encoder into the user registry
    Add {
        /// `hf:<repo_id>` or `hf:<repo_id>@<revision>`
        spec: String,

        /// User registry JSON. Default: `$SCM_HOME/encoders.json`.
        #[arg(long)]
        registry: Option<std::path::PathBuf>,
    },
}

#[derive(Subcommand)]
enum CacheCommands {
    /// Show cache statistics
    Stats,

    /// Remove old cache entries
    Prune {
        /// Remove entries last accessed before `30d`, `12h`, `5m`, or `45s`
        #[arg(long)]
        older_than: Option<String>,

        /// Remove oldest entries until the cache fits, for example `1GiB`
        #[arg(long)]
        max_size: Option<String>,

        /// Only this encoder name (`spec.json` name)
        #[arg(long)]
        encoder: Option<String>,

        /// Only this encoder fingerprint (64 hex digits)
        #[arg(long)]
        fingerprint: Option<String>,

        /// Delete matching cache entries
        #[arg(long)]
        yes: bool,

        /// Report matches without deleting them
        #[arg(long)]
        dry_run: bool,
    },
}

#[derive(clap::Subcommand)]
enum HubCommands {
    /// Publish a model to Hugging Face Hub
    Publish {
        model_dir: String,
        #[arg(long)]
        repo: String,
        /// Publish to a private repo (the default)
        #[arg(long)]
        private: bool,
        /// Publish to a public repo
        #[arg(long, conflicts_with = "private")]
        public: bool,
        #[arg(long)]
        leaderboard: Option<std::path::PathBuf>,
        /// Benchmark result for the model card
        #[arg(long)]
        benchmark: Option<std::path::PathBuf>,
        /// Print the card and file list without calling the Hub
        #[arg(long)]
        dry_run: bool,
    },

    /// Pull a model from Hugging Face Hub
    Pull {
        repo_id: String,
        #[arg(long, value_parser = out_string())]
        out: String,
        #[arg(long)]
        revision: Option<String>,
    },
}

fn main() {
    let cli = Cli::parse();

    let result = match &cli.command {
        Some(cmd) => dispatch(cmd, cli.json, cli.detach),
        None => {
            // No subcommand: show help
            use clap::CommandFactory;
            let mut cmd = Cli::command();
            cmd.print_help().ok();
            println!();
            Ok(())
        }
    };

    if let Err(err) = result {
        std::process::exit(report(err, cli.json));
    }
}

fn report(mut err: CliError, json: bool) -> i32 {
    let code = match err.code.as_str() {
        "INTERRUPTED" => return 130,
        "USAGE" => 2,
        "UNKNOWN_COMMAND" => 3,
        "NOT_FOUND" => 4,
        "INVALID_INPUT" => 5,
        "NOT_IMPLEMENTED" => 6,
        "TRAIN_FAILED" => 7,
        "INTERNAL" => 1,
        _ => {
            err.code = "INTERNAL".into();
            1
        }
    };
    redact_error(&mut err);
    if json {
        let payload = serde_json::json!({"success": false, "error": err});
        let fallback =
            r#"{"success": false, "error": {"code": "INTERNAL", "message": "internal error"}}"#;
        println!(
            "{}",
            serde_json::to_string_pretty(&payload).unwrap_or_else(|_| fallback.into())
        );
    } else {
        eprintln!("scm: {}", err.message);
        if let Some(hint) = err.hint.filter(|hint| !hint_is_suffix(&err.message, hint)) {
            eprintln!("hint: {hint}");
        }
        if let Some(details) = &err.details {
            if let Ok(text) = serde_json::to_string(details) {
                eprintln!("details: {text}");
            }
        }
    }
    code
}

fn redact_error(err: &mut CliError) {
    err.message = REDACTOR.text(&err.message, true);
    let hint = err.hint.take().filter(|hint| !hint.is_empty());
    err.hint = hint.map(|hint| REDACTOR.text(&hint, true));
    let details = err.details.take().filter(|map| !map.is_empty());
    if let Some(Value::Object(map)) = details.map(|map| REDACTOR.details(Value::Object(map))) {
        err.details = Some(map);
    }
}

fn hint_is_suffix(message: &str, hint: &str) -> bool {
    let trailing = |c: char| c.is_whitespace() || r#".,;:!?"'`)]}"#.contains(c);
    hint.chars().any(|c| !trailing(c))
        && (message.ends_with(hint) || message.trim_end_matches(trailing).ends_with(hint))
}

fn dispatch(cmd: &Commands, json: bool, detach: bool) -> Result<(), CliError> {
    let name = match cmd {
        Commands::Train(_) => "train",
        Commands::Sweep { .. } => "sweep",
        Commands::Embed { .. } => "embed",
        Commands::Evaluate { .. } => "evaluate",
        Commands::Retrain(_) => "retrain",
        Commands::LearningCurve(_) => "learning-curve",
        _ if detach => {
            return Err(CliError::new(
                "USAGE",
                "--detach requires a long-running command",
            ));
        }
        _ => return run_command(cmd, json, |_| {}),
    };
    if detach {
        return jobs::detach(name, json);
    }
    sweep_cmd::install_interrupt_handler()
        .map_err(|err| CliError::new("INTERNAL", format!("interrupt handler: {err}")))?;
    let worker = jobs::begin()?;
    let mut data = None;
    let result = sweep_cmd::checkpoint()
        .and_then(|()| run_command(cmd, json, |value| data = Some(value)))
        .or_else(|err| sweep_cmd::checkpoint().and(Err(err)));
    if let Some(id) = worker {
        let outcome = result.as_ref().map(|()| data.expect("long command result"));
        let exit = result.as_ref().err().map(|err| report(err.clone(), json));
        jobs::finish(&id, outcome)?;
        if let Some(code) = exit {
            std::process::exit(code);
        }
    }
    result
}

fn run_command(cmd: &Commands, json: bool, save: impl FnOnce(Value)) -> Result<(), CliError> {
    if let Commands::Predict {
        model,
        embeddings,
        left,
        right,
        cache,
        keys,
        inputs,
        output,
    } = cmd
    {
        return predict::run(
            model,
            embeddings.as_deref(),
            left.as_deref(),
            right.as_deref(),
            predict::CacheInput {
                root: cache.as_deref(),
                keys: keys.as_deref(),
                items: inputs,
            },
            output.as_deref(),
            json,
        );
    }
    if let Commands::Embed {
        dataset,
        encoder,
        device,
        cache,
        batch_size,
        threads,
        model_dir,
        registry,
    } = cmd
    {
        return embed::run(embed::Args {
            dataset,
            encoder,
            device,
            cache: cache.as_deref(),
            batch_size: *batch_size,
            threads: *threads,
            model_dir: model_dir.as_deref(),
            registry: registry.as_deref(),
            json_mode: json,
        })
        .map(save);
    }
    if let Commands::Doctor { registry } = cmd {
        return doctor::run(registry.as_deref(), json);
    }
    if let Commands::Encoders {
        command: EncodersCommands::List { modality, registry },
    } = cmd
    {
        return encoders::list(modality.as_deref(), registry.as_deref(), json);
    }
    if let Commands::Encoders {
        command: EncodersCommands::Show { name, registry },
    } = cmd
    {
        return encoders::show(name, registry.as_deref(), json);
    }
    if let Commands::Init { path } = cmd {
        return init::run(path, json);
    }
    if let Commands::Encoders {
        command:
            EncodersCommands::Pull {
                name,
                registry,
                out,
            },
    } = cmd
    {
        return encoders::pull(name, registry.as_deref(), out.as_deref(), json);
    }
    if let Commands::Encoders {
        command: EncodersCommands::Add { spec, registry },
    } = cmd
    {
        return encoders::add(spec, registry.as_deref(), json);
    }
    if let Commands::Cache { command } = cmd {
        return match command {
            CacheCommands::Stats => cache::stats(json),
            CacheCommands::Prune {
                older_than,
                max_size,
                encoder,
                fingerprint,
                yes,
                dry_run,
            } => cache::prune(
                older_than.as_deref(),
                max_size.as_deref(),
                encoder.as_deref(),
                fingerprint.as_deref(),
                *yes,
                *dry_run,
                json,
            ),
        };
    }
    if let Commands::Dataset { command } = cmd {
        return match command {
            DatasetCommands::Import {
                source,
                out,
                task,
                columns,
            } => dataset_cmd::import(source, out, task, columns, json),
            DatasetCommands::Split(args) => dataset_cmd::split(args, json),
            DatasetCommands::Inspect { dataset_dir } => dataset_cmd::inspect(dataset_dir, json),
        };
    }
    if let Commands::Jobs { command } = cmd {
        return match command {
            Some(JobsCommands::Status { job_id }) => jobs::status(job_id, json),
            Some(JobsCommands::Cancel { job_id }) => jobs::cancel(job_id, json),
            Some(JobsCommands::List) | None => jobs::list(json),
        };
    }
    let feature = match cmd {
        Commands::Models { command } => return command.run(json),
        Commands::Init { .. } => "init",
        Commands::Dataset { command } => match command {
            DatasetCommands::Import { .. } => "dataset import",
            DatasetCommands::Split(_) => "dataset split",
            DatasetCommands::Inspect { .. } => "dataset inspect",
        },
        Commands::Embed { .. } => "embed",
        Commands::Train(args) => return args.run(json).map(save),
        Commands::Sweep {
            dataset,
            preset,
            out,
            stub_encoder,
            folds,
            task,
            seed,
            batch_size,
            device,
            modality,
            time_budget,
            max_trials,
            deep_mlp,
            max_minutes,
            max_threads,
            max_memory,
            embeddings,
            right_embeddings,
            split,
            feature_ops,
            optimize_for,
            threshold_target,
            pixel_features,
        } => {
            let job_id = format!("sweep-{preset}");
            let progress = |done, total| progress::emit(json, &job_id, "sweep", done, total, None);
            return sweep_cmd::run(
                scm_sweep::SweepArgs {
                    dataset,
                    preset,
                    out,
                    stub_encoder: *stub_encoder,
                    folds: *folds,
                    task,
                    seed: *seed,
                    batch_size: *batch_size,
                    device,
                    modality: modality.as_deref(),
                    time_budget,
                    max_trials: max_trials.as_deref(),
                    deep_mlp: *deep_mlp,
                    max_minutes: max_minutes.as_deref(),
                    cancelled: crate::sweep_cmd::cancelled,
                    progress: &progress,
                    max_threads: max_threads.as_deref(),
                    max_memory: max_memory.as_deref(),
                    feature_ops: feature_ops.as_deref(),
                    objectives: optimize_for
                        .as_deref()
                        .map(leaderboard_cmd::parse_objectives)
                        .transpose()?,
                    threshold_target: threshold_target.as_deref(),
                },
                embeddings.as_deref(),
                right_embeddings.as_deref(),
                split.as_deref(),
                json,
                pixel_features.as_deref(),
            )
            .map(save);
        }
        Commands::Leaderboard { sweep } => return leaderboard_cmd::run(sweep, json),
        Commands::Evaluate {
            model,
            data,
            max_threads,
            latency,
            model_dir,
            cache,
            registry,
        } => {
            return evaluate::run(
                model,
                data,
                evaluate::Run {
                    threads: max_threads.as_deref(),
                    latency: *latency,
                    model_dir: model_dir.as_deref(),
                    cache: cache.as_deref(),
                    registry: registry.as_deref(),
                    json_mode: json,
                },
            )
            .map(save);
        }
        Commands::LearningCurve(args) => return learning_curve::run(args, json).map(save),
        Commands::Retrain(args) => return retrain::run(args, json).map(save),
        Commands::Serve {
            model,
            host,
            allow_remote,
            port,
            max_body_bytes,
        } => {
            return serve::run(model, host, *port, *allow_remote, *max_body_bytes, json);
        }
        Commands::Predict { .. } => "predict",
        Commands::Export { model, out, force } => return export::run(model, out, *force, json),
        Commands::Hub { command } => {
            return match command {
                HubCommands::Publish {
                    model_dir,
                    repo,
                    private: _,
                    public,
                    leaderboard,
                    benchmark,
                    dry_run,
                } => hub::publish(
                    model_dir,
                    repo,
                    leaderboard.as_deref(),
                    benchmark.as_deref(),
                    !public,
                    *dry_run,
                    json,
                ),
                HubCommands::Pull {
                    repo_id,
                    out,
                    revision,
                } => hub::pull(repo_id, out, revision.as_deref(), json),
            };
        }
        Commands::Jobs { command } => match command {
            Some(JobsCommands::List) | None => "jobs list",
            Some(JobsCommands::Status { .. }) => "jobs status",
            Some(JobsCommands::Cancel { .. }) => "jobs cancel",
        },
        Commands::Doctor { .. } => "doctor",
        Commands::Encoders { command } => match command {
            EncodersCommands::List { .. } => "encoders list",
            EncodersCommands::Show { .. } => "encoders show",
            EncodersCommands::Pull { .. } => "encoders pull",
            EncodersCommands::Add { .. } => "encoders add",
        },
        Commands::Cache { command } => match command {
            CacheCommands::Stats => "cache stats",
            CacheCommands::Prune { .. } => "cache prune",
        },
    };
    not_implemented(feature, json)
}

fn not_implemented(feature: &str, _json: bool) -> Result<(), CliError> {
    Err(CliError::not_implemented(feature))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cli_version() {
        use clap::CommandFactory;
        let cmd = Cli::command();
        assert!(cmd.get_version().is_some());
    }

    #[test]
    fn test_cli_help() {
        use clap::CommandFactory;
        let mut cmd = Cli::command();
        let help = cmd.render_help();
        assert!(help.to_string().contains("Small Classification Models"));
    }

    #[test]
    fn test_stub_exits_as_error_without_json() {
        let err = run_command(
            &Commands::Export {
                model: "model".into(),
                out: "out".into(),
                force: false,
            },
            false,
            |_| {},
        );
        assert!(err.is_err());
    }

    #[test]
    fn default_cache_separator_preserves_first_input() {
        let cli = Cli::try_parse_from([
            "scm", "predict", "--model", "model", "--cache", "--", "a", "b",
        ])
        .unwrap();
        let Some(Commands::Predict { cache, inputs, .. }) = cli.command else {
            panic!()
        };
        assert_eq!(cache.as_deref(), Some(""));
        assert_eq!(inputs, ["a", "b"]);
    }

    #[test]
    fn hub_publish_requires_repo_and_exclusive_visibility() {
        let base = ["scm", "hub", "publish", "model"];
        assert!(Cli::try_parse_from(base).is_err());
        let args = base.into_iter().chain(["--repo", "ns/demo"]);
        assert!(Cli::try_parse_from(args.clone()).is_ok());
        assert!(Cli::try_parse_from(args.clone().chain(["--private"])).is_ok());
        assert!(Cli::try_parse_from(args.clone().chain(["--public"])).is_ok());
        assert!(Cli::try_parse_from(args.chain(["--private", "--public"])).is_err());
        for command in ["publish", "pull"] {
            assert!(Cli::try_parse_from(["scm", command]).is_err());
        }
    }
}
