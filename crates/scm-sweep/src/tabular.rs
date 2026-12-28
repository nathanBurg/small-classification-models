//! `scm sweep` for a `data.csv` table, a cached `scm embed` dataset, or `--embeddings`.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Duration;

use scm_core::{CliError, CvInfo, DatasetRef, EncoderFeatureRef, Pooling, TrialLimits, TrialResult};
use serde_json::{Value, json};

use scm_models::{ArtifactStamp, Pipeline};

use crate::train_plan::{Resume, TrainPlan};
use crate::{Dataset, Family, FitOutcome, Head, Labels, SweepConfig, SweepSummary, Sweeper, Task};

pub struct Args<'a> {
    pub dataset: &'a str,
    pub preset: &'a str,
    pub out: &'a str,
    pub stub_encoder: bool,
    pub folds: u32,
    pub task: &'a str,
    pub seed: u64,
    pub batch_size: u32,
    pub device: &'a str,
    pub modality: Option<&'a str>,
    pub time_budget: &'a str,
    pub max_trials: Option<&'a str>,
    /// Include two- and three-hidden-layer candidates whenever the preset includes MLP.
    pub deep_mlp: bool,
    pub max_minutes: Option<&'a str>,
    /// Cooperative cancellation checked between trials.
    pub cancelled: fn() -> bool,
    /// Called after each completed or resumed trial.
    pub progress: &'a dyn Fn(usize, usize) -> std::io::Result<()>,
    pub max_threads: Option<&'a str>,
    pub max_memory: Option<&'a str>,
    pub feature_ops: Option<&'a str>,
    /// When omitted, keep the historical single-axis CLI ranking.
    pub objectives: Option<crate::ObjectiveSpec>,
    /// `fpr<=NUMBER` or `precision>=NUMBER` for binary classification or each multilabel class.
    pub threshold_target: Option<&'a str>,
}

pub(crate) fn err(code: &str, message: impl Into<String>) -> CliError {
    CliError::new(code, message.into())
}

/// Features already aligned with `labels`. `None` reads `data.csv` inside `run`.
pub struct FeatureTable {
    pub x: Vec<f64>,
    pub width: usize,
    pub labels: Vec<String>,
    pub encoder: Option<scm_core::EncoderSpec>,
    pub fingerprint: String,
    pub modality: String,
    pub task: Option<scm_core::TaskSpec>,
    pub queries: Option<Vec<String>>,
    pub pair_width: Option<usize>,
}

/// A named split and its dataset version, already aligned with the feature rows.
pub struct NamedCv<'a> {
    pub name: &'a str,
    pub dataset_name: String,
    pub strategy: scm_core::types::SplitStrategy,
    pub version: String,
    pub folds: Vec<(Vec<usize>, Vec<usize>)>,
    pub refit_rows: Option<Vec<usize>>,
    pub holdout_test: Option<Vec<usize>>,
}

impl NamedCv<'_> {
    /// Check that the feature table and fold provider refer to the same dataset version.
    pub fn check_table_version(&self, table_version: &str) -> Result<(), CliError> {
        if self.version != table_version {
            return Err(err("INVALID_INPUT", format!("fold dataset version '{}' does not match table '{table_version}'", self.version)));
        }
        Ok(())
    }
}

pub fn run(
    args: Args<'_>,
    features: Option<FeatureTable>,
    json_mode: bool,
    rank: impl FnOnce(&SweepSummary, &[(String, f64)], &[TrialResult]) -> Result<(String, Vec<Vec<(String, Value)>>), CliError>,
) -> Result<(), CliError> {
    run_with_cv(args, features, None, json_mode, rank).map(|_| ())
}

/// Run a sweep with optional manifest folds and a holdout-aware refit.
pub fn run_with_cv(
    args: Args<'_>,
    features: Option<FeatureTable>,
    cv: Option<NamedCv<'_>>,
    json_mode: bool,
    rank: impl FnOnce(&SweepSummary, &[(String, f64)], &[TrialResult]) -> Result<(String, Vec<Vec<(String, Value)>>), CliError>,
) -> Result<Value, CliError> {
    run_pipeline(args, features, cv, None, json_mode, rank, |_| Ok(()))
}

/// Imported features and metadata prepared inside the output transaction.
pub struct TrainInput {
    pub features: FeatureTable,
    pub cv: NamedCv<'static>,
    pub state: scm_core::EncoderState,
    pub state_files: Vec<(String, Vec<u8>)>,
    pub warnings: Vec<String>,
    pub plan: TrainPlan,
}

type PrepareTrain<'a> = dyn FnOnce(&Path, &str, &Args<'_>) -> Result<TrainInput, CliError> + 'a;

/// Run tabular training, preparing the dataset and encoder in the staged output.
pub fn run_train(
    args: Args<'_>,
    json_mode: bool,
    prepare: impl FnOnce(&Path, &str, &Args<'_>) -> Result<TrainInput, CliError>,
    register: impl FnOnce(&Path) -> Result<(), &'static str>,
    rank: impl FnOnce(&SweepSummary, &[(String, f64)], &[TrialResult]) -> Result<(String, Vec<Vec<(String, Value)>>), CliError>,
) -> Result<Value, CliError> {
    run_pipeline(args, None, None, Some(Box::new(prepare)), json_mode, rank, register)
}

/// Validate the shared budget and resource flags in Python train order.
pub fn validate_train_limits(duration: Option<&str>, trials: Option<&str>, threads: Option<&str>, memory: Option<&str>) -> Result<(), CliError> {
    duration.map(seconds).transpose()?;
    count(trials, "--max-trials must be an integer from 1 to 1000000", 1_000_000)?;
    count(threads, "--max-threads must be an integer from 1 to 1024", 1024)?;
    memory.map(memory_mib).transpose()?;
    Ok(())
}

fn run_pipeline(
    args: Args<'_>,
    mut features: Option<FeatureTable>,
    mut cv: Option<NamedCv<'_>>,
    prepare: Option<Box<PrepareTrain<'_>>>,
    json_mode: bool,
    rank: impl FnOnce(&SweepSummary, &[(String, f64)], &[TrialResult]) -> Result<(String, Vec<Vec<(String, Value)>>), CliError>,
    register: impl FnOnce(&Path) -> Result<(), &'static str>,
) -> Result<Value, CliError> {
    if cv.is_none() && args.folds < 2 {
        return Err(err("USAGE", "--folds must be an integer >= 2"));
    }
    if args.batch_size < 1 {
        return Err(err("USAGE", "--batch-size must be an integer >= 1"));
    }
    if args.device.trim().is_empty() {
        return Err(err("USAGE", "--device must be a non-empty string"));
    }
    let preset = Preset::resolve(args.preset)?;
    if args.stub_encoder {
        return Err(err("INVALID_INPUT", "tabular train does not use --stub-encoder").with_hint("Drop --stub-encoder"));
    }
    if let Some(modality) = args.modality {
        if features.is_some() {
            known_modality(modality)?;
        } else {
            check_modality(modality)?;
        }
    }
    let seconds = if prepare.is_some() && args.time_budget.is_empty() {
        None
    } else {
        Some(seconds(args.time_budget)?)
    };
    let max_trials = count(args.max_trials, "--max-trials must be an integer from 1 to 1000000", 1_000_000)?;
    let max_minutes = args.max_minutes.map(minutes).transpose()?;
    let threads = count(args.max_threads, "--max-threads must be an integer from 1 to 1024", 1024)?;
    let memory = args.max_memory.map(memory_mib).transpose()?;
    let source = Path::new(args.dataset);
    if !source.exists() {
        return Err(err("NOT_FOUND", format!("Dataset not found: {}", source.display())).with_hint("Check that the path exists and is readable"));
    }
    if prepare.is_none() && !source.is_dir() {
        return Err(err("INVALID_INPUT", format!("Dataset is not a directory: {}", source.display())));
    }
    if cv.is_some() && features.is_none() {
        return Err(err("NOT_IMPLEMENTED", "manifest CV requires dataset embeddings").with_hint("Run scm embed first"));
    }
    let threshold_target = args.threshold_target.map(crate::threshold::parse).transpose().map_err(|message| err("INVALID_INPUT", message))?;
    let _memory_limit = crate::resources::MemoryLimit::apply(memory)?;
    let out = PathBuf::from(args.out);
    if out.exists() && !out.is_dir() {
        return Err(err("TRAIN_FAILED", "--out exists and is not a directory"));
    }
    let started = stamp();
    let command = if prepare.is_some() { "train" } else { "sweep" };
    let (staged, state, files, mut warnings, plan) = if let Some(prepare) = prepare {
        let run = Staged::new(&out, false, &["dataset", "model"])?;
        let input = prepare(&run.dir, &started, &args)?;
        features = Some(input.features);
        cv = Some(input.cv);
        (Some(run), Some(input.state), input.state_files, input.warnings, Some(input.plan))
    } else {
        (None, None, Vec::new(), Vec::new(), None)
    };
    let csv = source.join("data.csv");
    let asked = task_name(args.task)?;
    let (table, encoder_spec, fingerprint, modality) = if let Some(mut features) = features {
        let encoder = features.encoder.take();
        let fingerprint = features.fingerprint.clone();
        let modality = features.modality.clone();
        (table_from(features)?, encoder, fingerprint, modality)
    } else if csv.is_file() {
        (read_table(&csv)?, None, "precomputed".into(), "tabular".into())
    } else {
        return Err(err("NOT_IMPLEMENTED", "Rust scm sweep reads a tabular data.csv, not a raw modality").with_hint("Run scm embed first"));
    };
    let encoder = encoder_spec.as_ref().map_or("precomputed", |spec| spec.name.as_str()).to_owned();
    let folds = cv.as_mut().map(|cv| std::mem::take(&mut cv.folds));
    let refit_rows = cv.as_ref().and_then(|cv| cv.refit_rows.as_deref());
    let holdout_test = cv.as_ref().and_then(|cv| cv.holdout_test.as_deref());
    let (task, names, targets) = resolve_task(asked, &table, source, refit_rows, holdout_test)?;
    if threshold_target.is_some() && task != Task::Multilabel && (task != Task::Classification || names.len() != 2) {
        return Err(err("INVALID_INPUT", "threshold target requires binary classification or multilabel"));
    }
    let pair_width = table.pair_width;
    let strategy = crate::split_name(task);
    let metric = if task == Task::Classification { "accuracy" } else { crate::primary(task).map_err(lift)? };
    let primary = if args.objectives.is_some() {
        table
            .task
            .as_ref()
            .filter(|spec| spec.task_type == task)
            .and_then(|spec| spec.primary_metric.as_deref())
            .filter(|name| !name.is_empty())
            .map_or_else(|| crate::primary(task).map_err(lift), Ok)?
    } else {
        metric
    }
    .to_owned();
    let mut weights = match &args.objectives {
        Some(spec) => crate::objectives::resolve(spec, &primary).map_err(lift)?,
        None => vec![(primary.clone(), crate::metric_weight(metric))],
    };
    let task_name = if task == Task::QualityScoring { "quality-scoring" } else { task.name() };
    let ops: Vec<scm_core::FeatureOp> = args
        .feature_ops
        .map(serde_json::from_str)
        .transpose()
        .map_err(|error| err("INVALID_INPUT", format!("invalid --feature-ops: {error}")))?
        .unwrap_or_else(|| {
            if task == Task::Multilabel && command == "train" {
                crate::multilabel::train_ops()
            } else {
                preset.feature_ops(&modality)
            }
        });
    if ops.iter().any(|op| op.op == "pair_abs_diff_product_cosine") {
        return Err(err("INVALID_INPUT", "feature op 'pair_abs_diff_product_cosine' is reserved"));
    }
    let n_train = refit_rows.map_or(table.rows, <[usize]>::len);
    let families = preset.families(task, n_train, args.deep_mlp)?;
    let data = Dataset {
        x: table.x,
        width: table.width,
        labels: match task {
            Task::Multilabel => Labels::Multilabel {
                y: targets.indicators,
                names: names.clone(),
            },
            Task::Classification => Labels::Class {
                y: targets.class_index,
                names: names.clone(),
            },
            task if task.is_ranking() => Labels::Ranking {
                y: targets.values,
                queries: table.queries.ok_or_else(|| err("INVALID_INPUT", "ranking task requires one query id per row"))?,
            },
            _ => Labels::Value(targets.values),
        },
    };
    let n_splits = folds.as_ref().map_or(args.folds as usize, Vec::len);
    let mut sweeper = Sweeper::new(SweepConfig {
        task,
        families,
        n_splits,
        max_trials,
        time_budget: seconds.map(Duration::from_secs),
        max_minutes,
        seed: args.seed,
        folds,
        metric: Some(metric),
    })
    .with_feature_ops(ops);
    sweeper.encoder = EncoderFeatureRef {
        encoder_id: preset.encoder(&encoder, &modality).into(),
        pooling: encoder_spec.as_ref().map_or(Pooling::Mean, |spec| spec.pooling.clone()),
    };
    sweeper.max_memory_mb = memory;
    sweeper.threshold_target = threshold_target;
    sweeper.measure_objectives = args.objectives.is_some();
    let cv_info = cv.as_ref().map(|cv| CvInfo {
        splits: cv.name.into(),
        version: Some(cv.version.clone()),
    });
    let limits = TrialLimits {
        max_threads: threads,
        max_memory_mb: memory,
        time_limit_seconds: seconds,
    };
    // Python `scm train`: the run goes to a sibling temp dir that replaces
    // `--out` only on success. Errors and interrupts leave `--out` as it was.
    let staged = staged.map_or_else(|| Staged::new(&out, true, &[]), Ok)?;
    let sweep_dir = staged.dir.join("sweep");
    let sweep_json = sweep_dir.join("sweep.json");
    let marker_path = staged.dir.join("train.json");
    std::fs::create_dir_all(&sweep_dir).map_err(|error| lift(error.into()))?;
    let trials_path = sweep_dir.join("trials.jsonl");
    let (mut log, resume, mut repair) = if let Some(plan) = plan {
        let version = &cv.as_ref().expect("train CV").version;
        let (log, logged, repair) = plan.open_log(&sweep_dir, version)?;
        (log, Some(Resume { plan, logged }), Some(repair))
    } else {
        let log = std::fs::File::create(&trials_path).map_err(|error| err("TRAIN_FAILED", format!("{}: {error}", trials_path.display())))?;
        (log, None, None)
    };
    // Test-only synchronization for the signal driver in sweep_objectives.rs.
    #[cfg(all(unix, feature = "test-hooks"))]
    let stop_after_trial = std::env::var("SCM_TEST_STOP_AFTER_TRIAL").ok().and_then(|value| value.parse::<std::num::NonZeroUsize>().ok());
    let prior = apply_threads(threads);
    let fitted = sweeper.fit_refitting(&data, (refit_rows, holdout_test), resume, std::time::Instant::now, args.cancelled, |trial, done, total| {
        let Some(trial) = trial else {
            return Ok((args.progress)(done, total)?);
        };
        if command == "sweep" || threads.is_some() || memory.is_some() || seconds.is_some() {
            trial.limits = Some(limits.clone());
        }
        if encoder_spec.is_some() {
            trial.encoder_fingerprints = Some(vec![fingerprint.clone()]);
        }
        if let Some(info) = &cv_info {
            trial.cv = Some(info.clone());
        }
        if let Some(repair) = repair.take() {
            repair.apply(&mut log)?;
        }
        append_trial(&mut log, trial)?;
        (args.progress)(done, total)?;
        #[cfg(all(unix, feature = "test-hooks"))]
        if stop_after_trial.is_some_and(|trial| trial.get() == done) {
            // SAFETY: SIGSTOP is a valid signal. raise only signals this process.
            unsafe { libc::raise(libc::SIGSTOP) };
        }
        Ok(())
    });
    restore_threads(&prior);
    drop(log);
    let mut marker = json!({
        "stub_encoder": false,
        "folds": n_splits,
        "seed": args.seed,
        "strategy": strategy,
        "task": task_name,
        "task_auto": asked == "auto",
    });
    if let Some(cv) = &cv {
        if command == "sweep" {
            marker["split"] = json!(cv.name);
        }
        marker["strategy"] = json!(cv.strategy);
    }
    let cancelled = (args.cancelled)();
    let interrupted = || err("INTERRUPTED", "cancelled");
    let fitted = match fitted {
        Ok(FitOutcome::Complete(result)) => *result,
        // Python discards a cancelled run with its temp dir.
        Ok(FitOutcome::Cancelled) => return Err(interrupted()),
        Err(_) if cancelled => return Err(interrupted()),
        Err(error) => return Err(lift(error)),
    };
    let crate::SweepResult {
        summary: Some(mut summary),
        best: Some(head),
        trials,
        features,
        leaderboard,
        stop_reason: stop,
        trial_specs,
        folds,
        ..
    } = fitted
    else {
        return Err(if cancelled { interrupted() } else { no_rankable_trials() });
    };
    let finished_at = stamp();
    if command == "train" {
        summary.n_trials.pruned = trials.iter().filter(|trial| trial.status == scm_core::TrialStatus::Pruned).count() as u32;
        summary.n_trials.failed = trials.len() as u32 - summary.n_trials.ok - summary.n_trials.pruned;
    }
    summary.sweep_id = "sweep".into();
    summary.started_at = started;
    summary.finished_at = finished_at;
    summary.dataset = DatasetRef {
        name: source.file_name().and_then(|name| name.to_str()).unwrap_or("dataset").into(),
        version: "0".into(),
        n_train: u32::try_from(n_train).map_err(|_| err("INVALID_INPUT", "too many rows"))?,
        n_val: None,
        split: Some(strategy.into()),
    };
    if let Some(cv) = &cv {
        summary.dataset.name.clone_from(&cv.dataset_name);
        summary.dataset.version.clone_from(&cv.version);
        summary.dataset.split = Some(cv.name.into());
        if let Some(mut info) = cv_info {
            if command == "train" {
                info.version = None;
            }
            summary.search.cv = info;
        }
    }
    if let Some(spec) = table.task.filter(|spec| spec.task_type == task) {
        summary.task.target = spec.target;
        summary.task.query_column = spec.query_column;
        summary.task.relevance_column = spec.relevance_column;
        summary.task.left_column = spec.left_column;
        summary.task.right_column = spec.right_column;
    }
    summary.task.primary_metric = Some(primary.clone());
    let unfilled = if matches!(args.objectives, Some(crate::ObjectiveSpec::Preset(_))) {
        drop_unfilled_axes(&mut weights, |name| {
            trials
                .iter()
                .any(|trial| trial.status == scm_core::TrialStatus::Ok && crate::objectives::metric_value(trial, name).is_some())
        })
    } else {
        Ok(())
    };
    summary.objectives = weights.iter().cloned().collect();
    unfilled.map_err(|error| if cancelled { interrupted() } else { error })?;
    let (best, rows) = rank(&summary, &weights, &trials).map_err(|error| {
        if cancelled {
            interrupted()
        } else if error.message == "no ok trial has a finite value for every objective" {
            no_rankable_trials()
        } else {
            error
        }
    })?;
    summary.best_trial_id = best.clone();
    summary.pareto_trial_ids = rows.iter().filter(|row| flag(row, "pareto")).filter_map(|row| owned(row, "trial_id")).collect();
    let winner = trials.iter().find(|trial| trial.trial_id == best).ok_or_else(|| err("TRAIN_FAILED", "best trial is missing"))?;
    if let (Some(target), Labels::Multilabel { .. }) = (&sweeper.threshold_target, &data.labels) {
        if !winner.unmet_labels.is_empty() {
            summary.unmet_labels.clone_from(&winner.unmet_labels);
            warnings.push(format!(
                "no threshold meets {} on out-of-fold probabilities for multilabel classes [{}]. Using 0.5 for these labels",
                target.text,
                winner.unmet_labels.join(", ")
            ));
        }
    } else if let (Some(target), Labels::Class { names, .. }) = (&sweeper.threshold_target, &data.labels) {
        let scored = crate::out_of_fold_positive(&data, &trials, &trial_specs, &folds, &best).map_err(lift)?;
        let selected = crate::threshold::select(&scored, target).map_err(|message| err("TRAIN_FAILED", message))?;
        summary.decision_threshold = Some(scm_core::DecisionThreshold {
            target: target.text.clone(),
            positive_class: names.get(1).cloned().ok_or_else(|| err("INVALID_INPUT", "threshold target requires binary classification"))?,
            met: selected.met,
            threshold: selected.threshold,
            precision: selected.precision,
            recall: selected.recall,
            fpr: selected.fpr,
            note: (!selected.met).then(|| format!("no threshold meets {} on the winner's out-of-fold probabilities", target.text)),
        });
    }
    scm_core::durable::atomic_replace_text(&sweep_json, &crate::objectives::summary_json(&summary, &weights).map_err(lift)?).map_err(|error| err("TRAIN_FAILED", error.to_string()))?;
    if cancelled {
        return Err(interrupted());
    }
    let rows_json = Value::Array(rows.iter().map(|row| Value::Object(row.iter().cloned().collect())).collect());
    let model_dir = staged.dir.join("model");
    let (head, features) = if leaderboard.first().is_some_and(|row| row.trial_id == best) {
        (head, features)
    } else {
        refit(&data, &trials, &trial_specs, &best, refit_rows)?
    };
    let stamp = ArtifactStamp {
        created_at: summary.started_at.clone(),
        fingerprint: artifact_fingerprint(&fingerprint, &csv, &data.x),
        dataset: summary.dataset.name.clone(),
        version: summary.dataset.version.clone(),
    };
    let features = features.as_ref().map(|pipeline| (pipeline, data.width));
    let task_spec = Some(&summary.task);
    let decision_threshold = summary.decision_threshold.clone();
    let patch = |manifest: &mut scm_core::ModelManifest| {
        if task == Task::Multilabel {
            manifest.metrics.val = winner.cv_metrics.clone().unwrap_or_default();
        }
        let encoder_ref = encoder_spec.map(|spec| {
            let mut reference = spec.into_reference(stamp.fingerprint.clone());
            reference.state = state;
            reference
        });
        patch_manifest(manifest, &modality, &best, encoder_ref);
        manifest.head.decision_threshold.clone_from(&decision_threshold);
    };
    scm_models::write_artifact_with(&model_dir, &files, patch, |dir| write_head(dir, &head, &stamp, features, task_spec, pair_width)).map_err(|error| err("TRAIN_FAILED", error.to_string()))?;
    if let Some(stop) = stop {
        marker["stop_reason"] = json!(stop);
    }
    write(&marker_path, &format!("{}\n", serde_json::to_string_pretty(&marker).map_err(internal)?))?;
    if (args.cancelled)() {
        return Err(interrupted());
    }
    staged.publish()?;
    let (sweep_dir, model_dir) = (out.join("sweep"), out.join("model"));
    let sweep_json = sweep_dir.join("sweep.json");
    let redactor = scm_core::redact::Redactor::from_env();
    for note in &mut warnings {
        *note = redactor.text(note, !json_mode);
    }
    let registered = command == "train"
        && match register(&model_dir) {
            Ok(()) => true,
            Err(error) => {
                let warning = redactor.text(&format!("model not registered: {error}"), !json_mode);
                if json_mode {
                    eprintln!("warning: {warning}");
                }
                warnings.push(warning);
                false
            }
        };
    let mut data = json!({
        "command": command,
        "preset": args.preset,
        "source_dir": args.dataset,
        "dataset_dir": if command == "train" { abs(&out.join("dataset")) } else { abs(source) },
        "sweep_dir": abs(&sweep_dir),
        "sweep_json": abs(&sweep_json),
        "encoder": encoder,
        "modality": modality,
        "encoder_fingerprint": fingerprint,
        "stub_encoder": false,
        "n_items": table.rows,
        "n_classes": names.len(),
        "task": task_name,
        "task_auto": asked == "auto",
        "best_trial_id": best,
        "primary_metric": primary,
        "objectives": summary.objectives,
        "rows": rows_json,
        "model_dir": abs(&model_dir),
        "registered": registered,
    });
    if let Some(stop) = stop {
        data["stop_reason"] = json!(stop);
    }
    if let Some(cut) = &summary.decision_threshold {
        data["decision_threshold"] = serde_json::to_value(cut).map_err(internal)?;
    }
    if !summary.unmet_labels.is_empty() {
        data["unmet_labels"] = json!(summary.unmet_labels);
    }
    if json_mode {
        let mut envelope = json!({"success": true, "data": redactor.data(data.clone(), true)});
        if !warnings.is_empty() {
            envelope["warnings"] = json!(warnings);
        }
        println!("{}", serde_json::to_string_pretty(&envelope).map_err(internal)?);
    } else {
        println!("rank\ttrial_id\tscore\tprimary\tfamily");
        for row in &rows {
            let cells = ["rank", "trial_id", "score", "primary", "family"].map(|key| redactor.text(&show(row, key), true));
            println!("{}", cells.join("\t"));
        }
        println!("sweep.json: {}", redactor.text(&sweep_json.to_string_lossy(), true));
        println!("model: {}", redactor.text(&model_dir.to_string_lossy(), true));
        if let Some(cut) = &summary.decision_threshold {
            match &cut.note {
                Some(note) => println!("{note}"),
                None => println!(
                    "threshold {} meets {} (precision {}, recall {}, fpr {})",
                    show_metric(cut.threshold),
                    cut.target,
                    show_metric(cut.precision),
                    show_metric(cut.recall),
                    show_metric(cut.fpr),
                ),
            }
        }
        for warning in warnings {
            eprintln!("warning: {warning}");
        }
    }
    Ok(data)
}

struct Table {
    x: Vec<f64>,
    width: usize,
    rows: usize,
    labels: Vec<String>,
    queries: Option<Vec<String>>,
    pair_width: Option<usize>,
    task: Option<scm_core::TaskSpec>,
}

#[derive(Default)]
struct Targets {
    indicators: Vec<Vec<bool>>,
    class_index: Vec<usize>,
    values: Vec<f64>,
}

fn read_table(path: &Path) -> Result<Table, CliError> {
    let text = std::fs::read_to_string(path).map_err(|e| err("INVALID_INPUT", e.to_string()))?;
    let mut lines = text.lines().filter(|line| !line.trim().is_empty());
    let header = lines.next().ok_or_else(|| err("INVALID_INPUT", format!("{} has no rows", path.display())))?;
    let width = split(header).len();
    if width < 2 {
        return Err(err("INVALID_INPUT", format!("{} needs a feature column and a target", path.display())));
    }
    let mut x = Vec::new();
    let mut labels = Vec::new();
    for line in lines {
        let cells = split(line);
        if cells.len() != width {
            return Err(err("INVALID_INPUT", format!("{} has a short row", path.display())));
        }
        for cell in &cells[..width - 1] {
            x.push(parse_f64(cell).map_err(|_| err("INVALID_INPUT", format!("{} features must be finite", path.display())))?);
        }
        labels.push(cells[width - 1].to_string());
    }
    if labels.is_empty() {
        return Err(err("INVALID_INPUT", format!("{} has no rows", path.display())));
    }
    Ok(Table {
        width: width - 1,
        rows: labels.len(),
        x,
        labels,
        queries: None,
        pair_width: None,
        task: None,
    })
}

fn resolve_task(asked: &str, table: &Table, source: &Path, refit: Option<&[usize]>, test: Option<&[usize]>) -> Result<(Task, Vec<String>, Targets), CliError> {
    let labels = &table.labels;
    let numbers: Vec<Option<f64>> = labels.iter().map(|label| parse_f64(label).ok()).collect();
    let all_finite = numbers.iter().all(Option::is_some);
    let fractional = all_finite && numbers.iter().flatten().any(|n| n.fract() != 0.0);
    let task = if asked != "auto" {
        task_value(asked)
    } else if table.pair_width.is_some() {
        Task::Similarity
    } else if let Some(spec) = &table.task {
        spec.task_type
    } else if fractional {
        Task::Regression
    } else {
        Task::Classification
    };
    if task == Task::Multilabel {
        // The import vocabulary may include excluded and test-only labels.
        let test: std::collections::HashSet<_> = test.unwrap_or_default().iter().copied().collect();
        let sets = labels
            .iter()
            .enumerate()
            .map(|(i, text)| if test.contains(&i) { Ok(Vec::new()) } else { scm_data::dataset::multilabel(text) })
            .collect::<Result<Vec<_>, _>>()?;
        let names: std::collections::BTreeSet<_> = match refit {
            Some(rows) => rows.iter().filter_map(|&i| sets.get(i)).flatten().cloned().collect(),
            None => sets.iter().flatten().cloned().collect(),
        };
        let names: Vec<_> = names.into_iter().collect();
        let indicators = sets.iter().map(|set| scm_data::dataset::label_indicators(&names, set)).collect::<Result<_, _>>()?;
        return Ok((task, names, Targets { indicators, ..Default::default() }));
    }
    if task == Task::Segmentation {
        return Err(err("NOT_IMPLEMENTED", "segmentation is not implemented yet"));
    }
    if task != Task::Classification {
        if task == Task::Similarity && (!all_finite || table.pair_width.is_none()) {
            return Err(err(
                "INVALID_INPUT",
                format!("--task similarity needs left and right columns and a numeric label; {} does not", source.display()),
            )
            .with_hint("Add left, right, and a numeric label column"));
        }
        if !all_finite {
            let message = match task {
                Task::QualityScoring => format!("--task quality-scoring needs finite numeric labels; {} has non-numeric labels", source.display()),
                Task::AnomalyDetection => "anomaly labels must be finite numbers".into(),
                _ => "regression needs numeric targets".into(),
            };
            return Err(err("INVALID_INPUT", message));
        }
        return Ok((
            task,
            Vec::new(),
            Targets {
                values: numbers.into_iter().flatten().collect(),
                ..Default::default()
            },
        ));
    }
    if asked == "classification" && fractional {
        return Err(err("INVALID_INPUT", "classification does not match fractional labels").with_hint("These labels are regression; omit --task or pass --task regression"));
    }
    // As Python: a dataset's recorded (sorted) classes fix the head's class order.
    let mut names: Vec<String> = table.task.as_ref().and_then(|spec| spec.classes.clone()).unwrap_or_default();
    let mut class_index = Vec::new();
    for (row, label) in labels.iter().enumerate() {
        if label.is_empty() {
            return Err(err("INVALID_INPUT", format!("row {row} classification label is empty")));
        }
        let index = names.iter().position(|name: &String| name == label).unwrap_or_else(|| {
            names.push(label.clone());
            names.len() - 1
        });
        class_index.push(index);
    }
    Ok((Task::Classification, names, Targets { class_index, ..Default::default() }))
}

enum Preset {
    AppBaseline,
}

impl Preset {
    fn resolve(name: &str) -> Result<Self, CliError> {
        match name {
            "app_baseline" => Ok(Self::AppBaseline),
            "" => Err(err("INVALID_INPUT", "preset name must be a non-empty string")),
            _ => Err(err("INVALID_INPUT", format!("unknown sweep preset '{name}'; expected one of app_baseline"))),
        }
    }

    fn feature_ops(&self, modality: &str) -> Vec<scm_core::FeatureOp> {
        if matches!(modality, "tabular" | "fusion") {
            return Vec::new();
        }
        vec![scm_core::FeatureOp {
            op: "l2_normalize".into(),
            n_components: None,
            whiten: None,
            tensors: None,
        }]
    }

    fn encoder<'a>(&self, encoder: &'a str, modality: &str) -> &'a str {
        if encoder != "precomputed" {
            return encoder;
        }
        match modality {
            "tabular" => "tabular-passthrough",
            "image" => "dinov2-small",
            "text" => "minilm-l6",
            "audio" => "clap-htsat",
            "fusion" => "fusion",
            _ => encoder,
        }
    }

    fn families(&self, task: Task, n_rows: usize, deep_mlp: bool) -> Result<Vec<Family>, CliError> {
        if task == Task::Multilabel {
            return Ok(vec![Family::Logreg { c: crate::multilabel::GRID.to_vec() }]);
        }
        installed_families(app_baseline_names(task, n_rows)?, task, n_rows, deep_mlp)
    }
}

const SMALL_N_GUARD_MIN_ROWS: usize = 50;

// Shared with the train plan so the fingerprint describes the candidates actually fitted.
pub(crate) fn app_baseline_names(task: Task, n_rows: usize) -> Result<&'static [&'static str], CliError> {
    let small = n_rows < SMALL_N_GUARD_MIN_ROWS;
    Ok(match task {
        Task::Classification if small => &["logreg", "ridge", "knn", "prototype", "svc"],
        Task::Classification => &["logreg", "ridge", "knn", "prototype", "rf", "mlp", "svc", "lightgbm", "xgboost"],
        Task::Regression | Task::Similarity | Task::QualityScoring | Task::AnomalyDetection => {
            if small {
                &["ridge"]
            } else {
                &["ridge", "knn", "rf", "mlp", "lightgbm", "xgboost"]
            }
        }
        _ => return Err(err("INVALID_INPUT", format!("preset family zoo has no families for task '{}'", task.name()))),
    })
}

// Rust kNN is classification-only.
pub(crate) fn installed(name: &str, task: Task) -> bool {
    name != "knn" || task == Task::Classification
}

pub(crate) fn preset_family(name: &str, n_rows: usize, deep_mlp: bool) -> Result<Family, CliError> {
    if name == "svc" {
        return Ok(Family::AppBaselineSvc);
    }
    let mut family = Family::default_grid(name).ok_or_else(|| err("INTERNAL", format!("missing preset grid for {name}")))?;
    if let Family::Mlp { hidden_layers, .. } = &mut family {
        if deep_mlp || n_rows >= 2_000 {
            hidden_layers.extend([2, 3]);
        }
    }
    Ok(family)
}

fn installed_families(names: &[&str], task: Task, n_rows: usize, deep_mlp: bool) -> Result<Vec<Family>, CliError> {
    let families = names
        .iter()
        .filter(|name| installed(name, task))
        .map(|name| preset_family(name, n_rows, deep_mlp))
        .collect::<Result<Vec<_>, _>>()?;
    if families.is_empty() {
        return Err(err("INVALID_INPUT", "preset family zoo has no installed trainer"));
    }
    Ok(families)
}

fn task_value(text: &str) -> Task {
    match text {
        "multilabel" => Task::Multilabel,
        "regression" => Task::Regression,
        "quality-scoring" | "quality_scoring" => Task::QualityScoring,
        "anomaly" | "anomaly-detection" | "anomaly_detection" => Task::AnomalyDetection,
        "similarity" => Task::Similarity,
        "reranking" => Task::Reranking,
        "relevance-scoring" | "relevance_scoring" => Task::RelevanceScoring,
        _ => Task::Classification,
    }
}

fn task_name(raw: &str) -> Result<&str, CliError> {
    let text = raw.trim();
    if matches!(text, "auto" | "classification") || task_value(text) != Task::Classification {
        return Ok(text);
    }
    Err(err("INVALID_INPUT", format!("unknown task {text:?}")))
}

fn known_modality(value: &str) -> Result<(), CliError> {
    if matches!(value, "audio" | "fusion" | "image" | "tabular" | "text") {
        Ok(())
    } else {
        Err(err("INVALID_INPUT", format!("unknown modality {value:?}")).with_hint("Modality must be image, text, audio, tabular, or fusion"))
    }
}

fn check_modality(value: &str) -> Result<(), CliError> {
    known_modality(value)?;
    if value != "tabular" {
        return Err(err("NOT_IMPLEMENTED", format!("Rust scm sweep reads a tabular data.csv, not {value}")).with_hint("Run scm embed first"));
    }
    Ok(())
}

fn table_from(features: FeatureTable) -> Result<Table, CliError> {
    if features.width == 0 || features.x.len() % features.width != 0 {
        return Err(err("INVALID_INPUT", "embeddings must be a 2-d matrix"));
    }
    let rows = features.x.len() / features.width;
    if rows != features.labels.len() || features.labels.is_empty() {
        return Err(err("INVALID_INPUT", "embeddings row count does not match the dataset"));
    }
    Ok(Table {
        x: features.x,
        width: features.width,
        rows,
        labels: features.labels,
        queries: features.queries,
        pair_width: features.pair_width,
        task: features.task,
    })
}

const THREAD_KEYS: [&str; 5] = ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"];

fn apply_threads(threads: Option<u32>) -> Vec<Option<String>> {
    let Some(threads) = threads else {
        return Vec::new();
    };
    THREAD_KEYS
        .iter()
        .map(|key| {
            let prior = std::env::var(key).ok();
            // SAFETY: set before the fit starts, and restored before this command returns.
            unsafe { std::env::set_var(key, threads.to_string()) };
            prior
        })
        .collect()
}

fn restore_threads(prior: &[Option<String>]) {
    for (key, value) in THREAD_KEYS.iter().zip(prior) {
        match value {
            // SAFETY: restores the environment captured before the fit.
            Some(value) => unsafe { std::env::set_var(key, value) },
            None => unsafe { std::env::remove_var(key) },
        }
    }
}

fn seconds(raw: &str) -> Result<u64, CliError> {
    let (amount, unit) = split_unit(raw);
    let factor: u64 = match unit.as_str() {
        "" | "s" => 1,
        "m" => 60,
        "h" => 3600,
        _ => {
            return Err(err("INVALID_INPUT", format!("time_budget '{raw}' is not a duration")));
        }
    };
    let Some(seconds) = amount.and_then(|amount| amount.checked_mul(factor)) else {
        return Err(err("INVALID_INPUT", format!("time_budget '{raw}' is not a duration")));
    };
    if !(1..=30 * 24 * 60 * 60).contains(&seconds) {
        let msg = if seconds < 1 {
            "time_budget must be at least 1 second"
        } else {
            "time_budget must be at most 30 days"
        };
        return Err(err("INVALID_INPUT", msg));
    }
    Ok(seconds)
}

pub(crate) fn memory_mib(raw: &str) -> Result<u64, CliError> {
    let (amount, unit) = split_unit(raw);
    let Some(amount) = amount else {
        return Err(err("INVALID_INPUT", format!("max_memory '{raw}' is not a size")));
    };
    let mib = match unit.as_str() {
        "" | "mb" | "mib" => amount,
        "gb" => amount.saturating_mul(1000),
        "gib" => amount.saturating_mul(1024),
        "kb" | "kib" => amount / 1024,
        "b" => amount / (1024 * 1024),
        _ => {
            return Err(err("INVALID_INPUT", format!("max_memory '{raw}' is not a size")));
        }
    };
    if mib < 1 {
        return Err(err("INVALID_INPUT", "max_memory must be at least 1 MiB"));
    }
    if mib >= 1 << 43 {
        return Err(err("INVALID_INPUT", "--max-memory must be below 2**63 bytes"));
    }
    Ok(mib)
}

fn split_unit(raw: &str) -> (Option<u64>, String) {
    let text = raw.trim().replace(' ', "");
    let split_at = text.find(|ch: char| !ch.is_ascii_digit()).unwrap_or(text.len());
    let amount = if split_at == 0 { None } else { text[..split_at].parse().ok() };
    (amount, text[split_at..].to_ascii_lowercase())
}

fn minutes(raw: &str) -> Result<u32, CliError> {
    let value: i64 = raw.trim().parse().map_err(|_| err("INVALID_INPUT", "max_minutes must be an int"))?;
    if value < 1 {
        return Err(err("INVALID_INPUT", "max_minutes must be >= 1"));
    }
    u32::try_from(value).map_err(|_| err("INVALID_INPUT", "max_minutes must be at most 4294967295"))
}

fn count(raw: Option<&str>, message: &str, max: u32) -> Result<Option<u32>, CliError> {
    let Some(raw) = raw else {
        return Ok(None);
    };
    let text = raw.trim();
    if text.is_empty() || text.len() > max.to_string().len() || !text.chars().all(|ch| ch.is_ascii_digit()) {
        return Err(err("INVALID_INPUT", message));
    }
    let value: u32 = text.parse().map_err(|_| err("INVALID_INPUT", message))?;
    if value < 1 || value > max {
        return Err(err("INVALID_INPUT", message));
    }
    Ok(Some(value))
}

fn parse_f64(text: &str) -> Result<f64, ()> {
    let value: f64 = text.parse().map_err(|_| ())?;
    if value.is_finite() { Ok(value) } else { Err(()) }
}

fn split(line: &str) -> Vec<&str> {
    line.trim().trim_end_matches('\r').split(',').map(str::trim).collect()
}

fn write(path: &Path, text: &str) -> Result<(), CliError> {
    std::fs::write(path, text).map_err(|e| err("TRAIN_FAILED", format!("{}: {e}", path.display())))
}

fn abs(path: &Path) -> String {
    let joined = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().unwrap_or_default().join(path)
    };
    std::fs::canonicalize(&joined).unwrap_or(joined).display().to_string()
}

fn no_rankable_trials() -> CliError {
    CliError::new("TRAIN_FAILED", "sweep has no rankable trials").with_hint("See trials.jsonl for the trial error")
}

/// Drop preset axes no ok trial measured, as Python's `_drop_unfilled_axes`; none left is unrankable.
fn drop_unfilled_axes(weights: &mut Vec<(String, f64)>, filled: impl Fn(&str) -> bool) -> Result<(), CliError> {
    weights.retain(|(name, _)| filled(name));
    if weights.is_empty() { Err(no_rankable_trials()) } else { Ok(()) }
}

pub(crate) fn lift(err: scm_core::Error) -> CliError {
    match err {
        scm_core::Error::InvalidInput(msg) => CliError::new("INVALID_INPUT", msg),
        other => CliError::new("TRAIN_FAILED", other.to_string()),
    }
}

fn internal(error: serde_json::Error) -> CliError {
    CliError::new("INTERNAL", error.to_string())
}

// Remove only directories this operation actually created, and only while empty.
#[derive(Default)]
struct CreatedParents(Vec<PathBuf>);

impl CreatedParents {
    fn create(&mut self, parent: &Path) -> std::io::Result<()> {
        if parent.is_dir() {
            return Ok(());
        }
        if let Some(ancestor) = parent.parent() {
            self.create(ancestor)?;
        }
        match std::fs::create_dir(parent) {
            Ok(()) => self.0.push(parent.to_owned()),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists && parent.is_dir() => {}
            Err(error) => return Err(error),
        }
        Ok(())
    }
}

impl Drop for CreatedParents {
    fn drop(&mut self) {
        for path in self.0.iter().rev() {
            let _ = std::fs::remove_dir(path);
        }
    }
}

/// A run staged next to `--out`. Dropping it unpublished removes the temp dir.
pub struct Staged {
    out: PathBuf,
    dir: PathBuf,
    published: bool,
    // Held until the process exits so one run at a time owns `--out`.
    _lock: std::fs::File,
    // A lock file this run created, removed again if the run does not publish.
    new_lock: Option<PathBuf>,
    parents: CreatedParents,
}

impl Staged {
    /// Stage a copy of the output tree, skipping entries that will be rebuilt.
    pub fn new(out: &Path, clean: bool, skip: &[&str]) -> Result<Self, CliError> {
        let out = std::path::absolute(out).map_err(|error| lift(error.into()))?;
        let (Some(parent), Some(name)) = (out.parent(), out.file_name().and_then(|name| name.to_str())) else {
            return Err(err("INVALID_INPUT", "--out must name a directory"));
        };
        let mut parents = CreatedParents::default();
        parents.create(parent).map_err(|error| lift(error.into()))?;
        let lock_path = parent.join(format!(".{name}.lock"));
        let new_lock = (!lock_path.exists()).then(|| lock_path.clone());
        let lock = open_lock(&lock_path)?;
        let dir = parent.join(format!(".{name}.sweep-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let staged = Self {
            out: out.clone(),
            dir,
            published: false,
            _lock: lock,
            new_lock,
            parents,
        };
        // As Python: copy an existing `--out` so the replacement keeps its other files.
        if out.is_dir() {
            copy_tree(&out, &staged.dir, skip)?;
        }
        std::fs::create_dir_all(&staged.dir).map_err(|error| lift(error.into()))?;
        if !clean {
            return Ok(staged);
        }
        for stale in ["sweep", "model"] {
            match std::fs::remove_dir_all(staged.dir.join(stale)) {
                Err(error) if error.kind() != std::io::ErrorKind::NotFound => return Err(lift(error.into())),
                _ => {}
            }
        }
        match std::fs::remove_file(staged.dir.join("train.json")) {
            Err(error) if error.kind() != std::io::ErrorKind::NotFound => return Err(lift(error.into())),
            _ => {}
        }
        Ok(staged)
    }

    /// Path where the caller prepares the replacement.
    pub fn path(&self) -> &Path {
        &self.dir
    }

    /// Swap the staged run into `--out`, restoring the previous `--out` if the swap fails.
    pub fn publish(self) -> Result<(), CliError> {
        self.publish_with(|| Ok(()))
    }

    /// Keep the previous output until a related update (such as a registry write) succeeds.
    pub fn publish_with<T>(mut self, finish: impl FnOnce() -> Result<T, CliError>) -> Result<T, CliError> {
        let failed = |error: std::io::Error| err("TRAIN_FAILED", format!("could not replace {}: {error}", self.out.display()));
        let backup = if self.out.try_exists().map_err(failed)? {
            let name = self.out.file_name().and_then(|name| name.to_str()).unwrap_or("out");
            let backup = self.out.with_file_name(format!(".{name}.replacing-{}", std::process::id()));
            std::fs::rename(&self.out, &backup).map_err(failed)?;
            Some(backup)
        } else {
            None
        };
        let result = std::fs::rename(&self.dir, &self.out).map_err(failed).and_then(|()| {
            let result = finish();
            if result.is_err() {
                std::fs::rename(&self.out, &self.dir).map_err(failed)?;
            }
            result
        });
        if let Some(backup) = backup {
            if result.is_err() {
                std::fs::rename(backup, &self.out).map_err(failed)?;
            } else {
                let _ = std::fs::remove_dir_all(backup);
            }
        }
        self.published = result.is_ok();
        if self.published {
            self.parents.0.clear();
        }
        result
    }
}

impl Drop for Staged {
    fn drop(&mut self) {
        if !self.published {
            let _ = std::fs::remove_dir_all(&self.dir);
            if let Some(lock) = &self.new_lock {
                let _ = std::fs::remove_file(lock);
            }
        }
    }
}

fn copy_tree(from: &Path, to: &Path, skip: &[&str]) -> Result<(), CliError> {
    std::fs::create_dir_all(to).map_err(|error| lift(error.into()))?;
    for entry in std::fs::read_dir(from).map_err(|error| lift(error.into()))? {
        let entry = entry.map_err(|error| lift(error.into()))?;
        let name = entry.file_name();
        if name.to_str().is_some_and(|name| skip.contains(&name)) {
            continue;
        }
        let (kind, target) = (entry.file_type().map_err(|error| lift(error.into()))?, to.join(&name));
        let children: Vec<_> = skip
            .iter()
            .filter_map(|path| {
                let (parent, rest) = path.split_once('/')?;
                (Some(parent) == name.to_str()).then_some(rest)
            })
            .collect();
        // Keep links as links: following one could copy, or loop over, whatever it points at.
        #[cfg(unix)]
        if kind.is_symlink() {
            if !children.is_empty() {
                return Err(err("INVALID_INPUT", format!("refusing to stage files through {}", entry.path().display())));
            }
            let link = std::fs::read_link(entry.path()).map_err(|error| lift(error.into()))?;
            std::os::unix::fs::symlink(link, &target).map_err(|error| lift(error.into()))?;
            continue;
        }
        if kind.is_dir() {
            copy_tree(&entry.path(), &target, &children)?;
        } else if kind.is_file() {
            std::fs::copy(entry.path(), &target).map_err(|error| lift(error.into()))?;
        } else {
            // A FIFO or device would block or stream forever.
            return Err(err("INVALID_INPUT", format!("refusing to copy {}: not a regular file or directory", entry.path().display())));
        }
    }
    Ok(())
}

fn open_lock(path: &Path) -> Result<std::fs::File, CliError> {
    let mut options = std::fs::OpenOptions::new();
    options.create(true).write(true).truncate(false);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        // Allow cleanup while the handle is live. A second writer still cannot open the lock.
        options.share_mode(4); // FILE_SHARE_DELETE
    }
    let lock = options.open(path).map_err(|error| err("TRAIN_FAILED", format!("could not lock {}: {error}", path.display())))?;
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd;
        unsafe extern "C" {
            fn flock(fd: std::ffi::c_int, operation: std::ffi::c_int) -> std::ffi::c_int;
        }
        // SAFETY: the descriptor is live and LOCK_EX | LOCK_NB acquires an
        // exclusive lock without blocking. Closing the file releases the lock.
        if unsafe { flock(lock.as_raw_fd(), 2 | 4) } != 0 {
            let error = std::io::Error::last_os_error();
            return Err(err("TRAIN_FAILED", format!("could not lock {}: {error}", path.display())));
        }
    }
    Ok(lock)
}

fn append_trial(log: &mut std::fs::File, trial: &TrialResult) -> scm_core::Result<()> {
    let mut line = serde_json::to_vec(trial)?;
    line.push(b'\n');
    let start = log.metadata()?.len();
    if let Err(error) = log.write_all(&line) {
        log.set_len(start)?;
        return Err(error.into());
    }
    log.sync_data()?;
    Ok(())
}

fn refit(data: &Dataset, trials: &[TrialResult], specs: &[crate::Spec], best: &str, rows: Option<&[usize]>) -> Result<(Head, Option<Pipeline>), CliError> {
    let (trial, spec) = trials
        .iter()
        .zip(specs)
        .find(|(trial, _)| trial.trial_id == best)
        .ok_or_else(|| err("TRAIN_FAILED", "best trial is missing"))?;
    let all_rows;
    let selected_rows = match rows {
        Some(rows) => rows,
        None => {
            all_rows = (0..data.x.len() / data.width).collect::<Vec<_>>();
            &all_rows
        }
    };
    let features = crate::fit_features(&trial.config.features.ops, data, selected_rows).map_err(|message| err("TRAIN_FAILED", message))?;
    let head = crate::fit_winner(spec, data, selected_rows, features.as_ref(), trial).map_err(lift)?;
    Ok((head, features))
}

fn artifact_fingerprint(fingerprint: &str, csv: &Path, rows: &[f64]) -> String {
    let hex = fingerprint.len() == 64 && fingerprint.bytes().all(|byte| byte.is_ascii_hexdigit());
    if hex {
        return fingerprint.to_string();
    }
    let bytes = std::fs::read(csv).unwrap_or_else(|_| rows.iter().flat_map(|value| value.to_le_bytes()).collect());
    scm_core::content_hash_bytes(&bytes)
}

/// Serialize a fitted sweep head and its feature pipeline into a model artifact.
pub fn write_head(
    model_dir: &Path,
    head: &Head,
    stamp: &ArtifactStamp,
    features: Option<(&Pipeline, usize)>,
    task_spec: Option<&scm_core::TaskSpec>,
    pair_width: Option<usize>,
) -> Result<(), scm_models::Error> {
    match head {
        Head::Linear(head) => scm_models::write_sweep_artifact(model_dir, head, stamp, features, task_spec, pair_width),
        Head::Svc(head) => scm_models::write_svc_sweep_artifact(model_dir, head, stamp, features, task_spec, pair_width),
        Head::Svr(head) => scm_models::write_svr_sweep_artifact(model_dir, head, stamp, features, task_spec, pair_width),
        Head::Knn(head) => scm_models::write_knn_sweep_artifact(model_dir, head, stamp, features, task_spec, pair_width),
        Head::Gbdt(head, _) => scm_models::write_gbdt_sweep_artifact(model_dir, head, stamp, features, task_spec, pair_width),
        Head::Mlp(head) => scm_models::write_mlp_sweep_artifact(model_dir, head, stamp, features, task_spec, pair_width),
        Head::Rf(head) => scm_models::write_rf_sweep_artifact(model_dir, head, stamp, features, task_spec, pair_width),
        Head::Prototype(head) => scm_models::write_prototype_sweep_artifact(model_dir, head, stamp, features, task_spec, pair_width),
    }
}

fn patch_manifest(value: &mut scm_core::ModelManifest, modality: &str, trial: &str, encoder: Option<scm_core::types::EncoderRef>) {
    let Some(reference) = value.encoders.first_mut() else { return };
    if let Some(encoder) = encoder {
        *reference = encoder;
    } else {
        reference.name = "precomputed".into();
        reference.model_id = "precomputed".into();
        reference.revision = "unspecified".into();
    }
    value.inference.input_modality = modality.into();
    value.sweep = Some(scm_core::SweepRef {
        sweep_id: "sweep".into(),
        trial_id: trial.into(),
    });
}

fn stamp() -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    format!("2026-11-12T{:02}:{:02}:{:02}Z", (secs / 3600) % 24, (secs / 60) % 60, secs % 60)
}

fn slot<'a>(row: &'a [(String, Value)], key: &str) -> Option<&'a Value> {
    row.iter().find(|(name, _)| name == key).map(|(_, value)| value)
}

fn flag(row: &[(String, Value)], key: &str) -> bool {
    slot(row, key).and_then(Value::as_bool) == Some(true)
}

fn owned(row: &[(String, Value)], key: &str) -> Option<String> {
    slot(row, key).and_then(Value::as_str).map(str::to_string)
}

fn show_metric(value: Option<f64>) -> String {
    value.map_or_else(|| "undefined".into(), |value| value.to_string())
}

fn show(row: &[(String, Value)], key: &str) -> String {
    match slot(row, key) {
        None | Some(Value::Null) => "None".into(),
        Some(Value::String(text)) => text.clone(),
        Some(other) => other.to_string(),
    }
}

#[cfg(test)]
mod unfilled_axes_tests {
    use super::drop_unfilled_axes;

    #[test]
    fn empty_after_dropping_unfilled_axes_is_unrankable() {
        let mut weights = vec![("macro_f1".to_string(), 1.0), ("peak_rss_mb".to_string(), -1.0)];
        drop_unfilled_axes(&mut weights, |name| name == "macro_f1").map_err(|e| e.message).unwrap();
        assert_eq!(weights, vec![("macro_f1".to_string(), 1.0)]);
        let mut weights = vec![("peak_rss_mb".to_string(), -1.0)];
        let error = drop_unfilled_axes(&mut weights, |_| false).unwrap_err();
        assert_eq!((error.code.as_str(), error.message.as_str()), ("TRAIN_FAILED", "sweep has no rankable trials"));
    }
}

#[cfg(test)]
#[test]
fn preset_with_no_installed_trainer_is_invalid_input() {
    let error = installed_families(&["knn"], Task::Regression, 50, false).unwrap_err();
    assert_eq!(error.code, "INVALID_INPUT");
    assert_eq!(error.message, "preset family zoo has no installed trainer");
}

#[cfg(test)]
#[test]
fn small_n_guard_applies_only_below_fifty_training_rows() {
    let preset = Preset::AppBaseline;
    for (task, small, full) in [
        (
            Task::Classification,
            &["logreg", "ridge", "knn", "prototype", "svc"][..],
            &["logreg", "ridge", "knn", "prototype", "rf", "mlp", "svc", "lightgbm", "xgboost"][..],
        ),
        (Task::Regression, &["ridge"], &["ridge", "rf", "mlp", "lightgbm", "xgboost"]),
        (Task::Similarity, &["ridge"], &["ridge", "rf", "mlp", "lightgbm", "xgboost"]),
        (Task::QualityScoring, &["ridge"], &["ridge", "rf", "mlp", "lightgbm", "xgboost"]),
        (Task::AnomalyDetection, &["ridge"], &["ridge", "rf", "mlp", "lightgbm", "xgboost"]),
    ] {
        assert_eq!(preset.families(task, 49, false).unwrap(), installed_families(small, task, 49, false).unwrap());
        assert_eq!(preset.families(task, 50, false).unwrap(), installed_families(full, task, 50, false).unwrap());
    }
    let multilabel = vec![Family::Logreg { c: crate::multilabel::GRID.to_vec() }];
    for n_rows in [49, 50] {
        assert_eq!(preset.families(Task::Multilabel, n_rows, false).unwrap(), multilabel);
    }
}

#[cfg(test)]
#[test]
fn mlp_depth_grid_uses_training_row_count_or_opt_in() {
    for (rows, opt_in, expected) in [(1_999, false, &[1][..]), (2_000, false, &[1, 2, 3]), (50, true, &[1, 2, 3])] {
        let families = Preset::AppBaseline.families(Task::Classification, rows, opt_in).unwrap();
        assert!(families.iter().any(|f| matches!(f, Family::Mlp { hidden_layers, .. } if hidden_layers == expected)));
    }
}
