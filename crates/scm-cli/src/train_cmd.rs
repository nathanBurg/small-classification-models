//! Import and train a portable model from a raw tabular dataset.

pub(crate) mod destination;
pub(crate) mod encoding;

use std::fs;
use std::path::{Path, PathBuf};

use scm_core::{
    CliError, TaskType,
    types::SplitStrategy::{Random, Stratified},
};
use scm_data::{dataset, split};
use scm_sweep::{NamedCv, SweepArgs, TrainInput, TrainPlan};

const NEW_OUT: &str = "Pass a new --out directory";

#[derive(clap::Args)]
pub struct Train {
    dataset: String,
    #[arg(long, default_value = "app_baseline")]
    preset: String,
    #[arg(long, value_parser = crate::out_path())]
    out: Option<PathBuf>,
    #[arg(long)]
    stub_encoder: bool,
    #[arg(long, default_value_t = 5, allow_negative_numbers = true)]
    folds: i64,
    #[arg(long, default_value_t = 42, allow_negative_numbers = true)]
    seed: i64,
    #[arg(long, default_value_t = 16, allow_negative_numbers = true)]
    batch_size: i64,
    #[arg(long, default_value = "auto")]
    device: String,
    #[arg(long)]
    modality: Option<String>,
    #[arg(long)]
    time_budget: Option<String>,
    #[arg(long)]
    max_trials: Option<String>,
    /// Try MLP depths 1, 2, and 3 whenever the preset includes MLP
    #[arg(long)]
    deep_mlp: bool,
    #[arg(long, default_value = "auto")]
    task: String,
    /// Tune out-of-fold thresholds for binary classification or multilabel (`fpr<=0.02` or `precision>=0.9`)
    #[arg(long)]
    threshold_target: Option<String>,
    #[arg(long)]
    max_threads: Option<String>,
    #[arg(long)]
    max_memory: Option<String>,
}

impl Train {
    pub fn run(&self, json_mode: bool) -> Result<serde_json::Value, CliError> {
        let folds = u32::try_from(self.folds)
            .ok()
            .filter(|&n| n >= 2)
            .ok_or_else(|| usage("--folds must be an integer >= 2"))?;
        let seed = u32::try_from(self.seed).map_err(|_| {
            if self.seed < 0 {
                usage("--seed must be >= 0")
            } else {
                invalid("split seed must fit in 32 bits")
            }
        })?;
        let batch_size = u32::try_from(self.batch_size)
            .ok()
            .filter(|&n| n >= 1)
            .ok_or_else(|| usage("--batch-size must be an integer >= 1"))?;
        if self.device.trim().is_empty() {
            return Err(usage("--device must be a non-empty string"));
        }
        scm_sweep::validate_train_limits(
            self.time_budget.as_deref(),
            self.max_trials.as_deref(),
            self.max_threads.as_deref(),
            self.max_memory.as_deref(),
        )?;
        let task = task(self.task.trim())?;
        let out = self
            .out
            .clone()
            .unwrap_or_else(|| Path::new("sweeps").join(&self.preset));
        let out = std::path::absolute(out).map_err(failed)?;
        let out = out.canonicalize().unwrap_or(out);
        if out.exists() && !out.is_dir() {
            return Err(failed("--out exists and is not a directory"));
        }
        destination::model(&out, self.stub_encoder)?;
        let source = Path::new(&self.dataset);
        if !source.exists() {
            return Err(
                CliError::new("NOT_FOUND", format!("Dataset not found: {}", self.dataset))
                    .with_hint("Check that the path exists and is readable"),
            );
        }
        refuse_out(&out, source)?;
        let table = source.is_file()
            && source.extension().is_some_and(|ext| {
                ext.eq_ignore_ascii_case("csv") || ext.eq_ignore_ascii_case("parquet")
            });
        if !table && !source.is_dir() {
            return Err(invalid(format!(
                "Dataset is not a directory: {}",
                self.dataset
            )));
        }
        let modality = match self.modality.as_deref() {
            Some(name @ ("image" | "text" | "audio" | "tabular")) => name,
            Some(name) => {
                return Err(invalid(format!("unknown modality '{name}'"))
                    .with_hint("Modality must be image, text, audio, or tabular"));
            }
            None if table => "tabular",
            None => dataset::folder_modality(source)?,
        };
        if task == "similarity" || modality != "tabular" {
            let marker = destination::mode(&out, &out, self.stub_encoder)?;
            let strategy = if matches!(task, "auto" | "classification") {
                Stratified
            } else {
                Random
            };
            destination::splits(
                &out,
                &out,
                marker.as_ref(),
                (self.folds, self.seed, strategy),
            )?;
            let pair = task == "similarity";
            let modality = if pair { "text pair" } else { modality };
            let stub = if self.stub_encoder { "stub " } else { "" };
            return Err(CliError::not_implemented(&format!(
                "{modality} {stub}encoder integration for scm train"
            )));
        }
        if self.stub_encoder {
            return Err(invalid("tabular train does not use --stub-encoder")
                .with_hint("Drop --stub-encoder"));
        }
        if !table {
            return Err(CliError::not_implemented(
                "training from a tabular directory",
            ));
        }
        let out_str = out.to_str().ok_or_else(|| invalid("--out must be UTF-8"))?;
        let job_id = format!("train-{}", self.preset);
        let progress =
            |done, total| crate::progress::emit(json_mode, &job_id, "sweep", done, total, None);
        let args = SweepArgs {
            dataset: &self.dataset,
            preset: &self.preset,
            out: out_str,
            stub_encoder: false,
            folds,
            task,
            seed: seed.into(),
            batch_size,
            device: &self.device,
            modality: Some("tabular"),
            time_budget: self.time_budget.as_deref().unwrap_or_default(),
            max_trials: self.max_trials.as_deref(),
            deep_mlp: self.deep_mlp,
            max_minutes: None,
            cancelled: crate::sweep_cmd::cancelled,
            progress: &progress,
            max_threads: self.max_threads.as_deref(),
            max_memory: self.max_memory.as_deref(),
            feature_ops: None,
            objectives: None,
            threshold_target: self.threshold_target.as_deref(),
        };
        scm_sweep::run_train(
            args,
            json_mode,
            |stage, stamp, args| self.prepare(stage, stamp, args, json_mode, &job_id),
            |path| crate::registry::register(path, &crate::registry::home(), None),
            |summary, weights, trials| {
                let board = crate::leaderboard_cmd::rank(summary, weights, trials)?;
                Ok((board.best, board.rows))
            },
        )
    }

    fn prepare(
        &self,
        stage: &Path,
        stamp: &str,
        args: &SweepArgs<'_>,
        json_mode: bool,
        job_id: &str,
    ) -> Result<TrainInput, CliError> {
        let out = Path::new(args.out);
        destination::model(out, self.stub_encoder)?;
        let marker = destination::mode(out, stage, self.stub_encoder)?;
        let dir = stage.join("dataset");
        let dir_str = dir.to_str().ok_or_else(|| invalid("--out must be UTF-8"))?;
        let report = dataset::import_train_table(Path::new(&self.dataset), &dir, args.task, stamp)?;
        if report.data["modality"] != "tabular" {
            return Err(CliError::not_implemented(
                "fusion encoder integration for scm train",
            ));
        }
        let spec = dataset::read_spec(&dir)?;
        let classification = spec.task.task_type == TaskType::Classification;
        let strategy = if classification { Stratified } else { Random };
        destination::splits(
            out,
            stage,
            marker.as_ref(),
            (self.folds, self.seed, strategy),
        )?;
        destination::dataset(out, stage)?;
        if classification && spec.task.classes.as_deref().unwrap_or_default().len() < 2 {
            return Err(
                invalid(format!("{} needs at least two labels", self.dataset))
                    .with_hint("Add rows of a second class"),
            );
        }
        split::write(
            dir_str,
            split::Partition::Folds {
                strategy,
                k: self.folds as u32,
            },
            self.seed as u32,
        )
        .map_err(|error| {
            error.with_hint(if classification {
                "Lower --folds or add images so each class has at least that many"
            } else {
                "Lower --folds or add rows"
            })
        })?;
        let recorded = split::read_cv(&dir, "cv")?;
        let cv = NamedCv {
            name: "cv",
            dataset_name: recorded.dataset_name,
            version: recorded.version,
            strategy: recorded.strategy,
            folds: recorded.folds,
            refit_rows: recorded.holdout_train,
            holdout_test: recorded.holdout_test,
        };
        let n = report.data["n_rows"].as_u64().expect("import row count") as usize;
        let n_train = cv.refit_rows.as_ref().map_or(n, Vec::len);
        let plan = TrainPlan::resolve(args, stage, &spec, n_train)?;
        crate::sweep_cmd::checkpoint()?;
        crate::progress::embed(json_mode, job_id, 0, n, "start")?;
        let (features, state, state_files) = encoding::prepare(stage, spec.task, stamp, self)?;
        crate::progress::embed(json_mode, job_id, n, n, "done")?;
        Ok(TrainInput {
            features,
            cv,
            state,
            state_files,
            warnings: report.warnings,
            plan,
        })
    }
}

fn task(name: &str) -> Result<&str, CliError> {
    let hint = match name {
        "auto" | "classification" | "multilabel" | "regression" | "similarity"
        | "quality-scoring" => {
            return Ok(name);
        }
        "anomaly" | "anomaly-detection" => {
            "anomaly import is not implemented, so train cannot embed it"
        }
        "ranking" => "ranking needs query ids, which train does not feed",
        "reranking" => "reranking needs one query id per row, which train does not feed",
        "relevance" | "relevance-scoring" => {
            "relevance scoring needs query ids, which train does not feed"
        }
        _ => "Pass auto, classification, multilabel, regression, similarity, or quality-scoring",
    };
    Err(invalid(format!("unknown task '{name}'")).with_hint(hint))
}

/// Refuse an `--out` holding the working directory, the dataset, or files that are not a train run.
fn refuse_out(out: &Path, source: &Path) -> Result<(), CliError> {
    let refuse = |why: &str| {
        Err(invalid(format!("refusing to write {}: {why}", out.display())).with_hint(NEW_OUT))
    };
    if std::env::current_dir()
        .and_then(fs::canonicalize)
        .is_ok_and(|cwd| cwd.starts_with(out))
    {
        return refuse("it contains the current directory");
    }
    if fs::canonicalize(source).is_ok_and(|source| source.starts_with(out)) {
        return refuse("it contains the dataset");
    }
    let known = [
        "dataset",
        "embeddings",
        "model",
        "model-stub",
        "sweep",
        "train.json",
    ];
    let mut entries = fs::read_dir(out).into_iter().flatten().peekable();
    if entries.peek().is_some() && !known.iter().any(|name| out.join(name).exists()) {
        return refuse("it is not empty and is not an scm train output");
    }
    Ok(())
}

fn usage(message: &str) -> CliError {
    CliError::new("USAGE", message)
}

fn invalid(message: impl ToString) -> CliError {
    CliError::new("INVALID_INPUT", message.to_string())
}

fn failed(message: impl ToString) -> CliError {
    CliError::new("TRAIN_FAILED", message.to_string())
}
