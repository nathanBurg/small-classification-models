//! In-memory sweep over logistic regression, ridge, SVMs, kNN, nearest-centroid prototypes, random forests, MLPs, and LightGBM.
//!
//! Classification folds follow `stratified_folds` in `python/scm/sweep/cv.py`,
//! including the NumPy `Generator` shuffle (`default_rng`, PCG64 XSL-RR).
//! Regression folds follow `k_folds` in that module. kNN and prototypes are
//! classification-only. Their hyperparameter keys match the Python grids:
//! `n_neighbors` and `metric`.
//!
//! The trial score is the mean of the sweeper primary metric:
//! `macro_f1` for classification and `rmse` for regression. Those names are
//! `default_primary` in `contracts/metrics.json`. `Ws4Metrics.primary`
//! (`python/scm/sweep/adapters.py`) and `primary_metric`
//! (`python/scm/sweep/objectives.py`) use them when the task leaves the
//! primary unset. RMSE is minimized, so the leaderboard ranks regression by
//! negative RMSE. Ties keep the earlier grid trial.
//!
//! A trainer error becomes a trial with `status=failed` and the error text.
//! The sweep continues. A failed trial is never best. If every started trial
//! fails, [`Sweeper::fit`] returns an error.

pub mod batched;
pub mod learning_curve;
pub mod parquet;
pub mod segmentation;

use scm_core::{CvInfo, EncoderFeatureRef, Error, FeatureConfig, FeatureOp, FusionMethod, ModelFamily, Pooling, Result, SweepSummary, TrainerBackend, TrialConfig, TrialResult, TrialStatus};
use scm_models::{
    GbdtHead, GbdtTrainer, KnnHead, KnnTrainer, LinearHead, LinearSvcTrainer, LinearSvrTrainer, LogregTrainer, MlpHead, MlpTrainer, Pipeline, PrototypeHead, PrototypeTrainer, RandomForestHead,
    RandomForestTrainer, RidgeTrainer, Sample, SvcHead, SvcTrainer, SvrHead, SvrTrainer, Trainer, XgbTrainer,
};
use std::collections::{BTreeMap, HashMap};
use std::time::{Duration, Instant};

mod multilabel;
mod objectives;
pub use objectives::{ObjectiveSpec, metric_value};
mod resources;
pub mod retrain;
mod run;
mod tabular;
mod threshold;
mod train_plan;
pub use run::run_dir;
pub use tabular::{Args as SweepArgs, FeatureTable, NamedCv, Staged, TrainInput, run as run_tabular, run_train, run_with_cv as run_tabular_with_cv, validate_train_limits, write_head};
pub use train_plan::TrainPlan;

const PCG_MUL: u128 = 0x2360ed051fc65da44385df649fccf645;
const INIT_A: u32 = 0x43b0d7e5;
const MULT_A: u32 = 0x931e8875;
const INIT_B: u32 = 0x8b51f9dd;
const MULT_B: u32 = 0x58f38ded;
const MIX_L: u32 = 0xca01f9dd;
const MIX_R: u32 = 0x4973f715;

pub use scm_core::TaskType as Task;

fn primary(task: Task) -> Result<&'static str> {
    Ok(match task {
        Task::Classification => "macro_f1",
        Task::Multilabel => "micro_f1",
        Task::Regression | Task::QualityScoring => "rmse",
        Task::AnomalyDetection => "auroc",
        Task::Similarity => "spearman",
        Task::Reranking | Task::RelevanceScoring => "ndcg@10",
        Task::Segmentation => return Err(Error::NotImplemented("segmentation is not implemented yet".into())),
    })
}

fn metric_weight(metric: &str) -> f64 {
    match metric {
        "rmse" | "mse" | "mae" | "mape" | "median_ae" => -1.0,
        _ => 1.0,
    }
}

pub use scm_models::SvcKernel;

/// One family and its hyperparameter lists, expanded in Python ParameterGrid order.
/// `AppBaselineSvc` selects the preset’s single pinned SVC point.
#[derive(Debug, Clone, PartialEq)]
pub enum Family {
    Logreg {
        c: Vec<f64>,
    },
    LinearSvc {
        c: Vec<f64>,
    },
    LinearSvr {
        c: Vec<f64>,
    },
    Svc {
        c: Vec<f64>,
        kernel: Vec<SvcKernel>,
    },
    AppBaselineSvc,
    Svr {
        c: Vec<f64>,
        kernel: Vec<SvcKernel>,
    },
    Ridge {
        alpha: Vec<f64>,
    },
    Knn {
        n_neighbors: Vec<usize>,
    },
    Prototype {
        metric: Vec<String>,
    },
    Lightgbm {
        n_estimators: Vec<usize>,
        num_leaves: Vec<usize>,
        min_child_samples: Vec<usize>,
    },
    Mlp {
        hidden: Vec<usize>,
        hidden_layers: Vec<usize>,
        epochs: Vec<usize>,
    },
    Rf {
        n_estimators: Vec<usize>,
        max_depth: Vec<usize>,
    },
    Xgboost {
        n_estimators: Vec<usize>,
        max_depth: Vec<usize>,
    },
}

impl Family {
    // Python Sweeper._DEFAULT_GRIDS for the supported Rust trainers.
    fn default_grid(name: &str) -> Option<Self> {
        Some(match name {
            "lightgbm" => Self::Lightgbm {
                n_estimators: vec![4],
                num_leaves: vec![4],
                min_child_samples: vec![1],
            },
            "mlp" => Self::Mlp {
                hidden: vec![4],
                hidden_layers: vec![1],
                epochs: vec![20],
            },
            "rf" => Self::Rf {
                n_estimators: vec![4],
                max_depth: vec![3],
            },
            "xgboost" => Self::Xgboost {
                n_estimators: vec![4],
                max_depth: vec![3],
            },
            "logreg" => Self::Logreg { c: vec![1.0] },
            "ridge" => Self::Ridge { alpha: vec![1.0] },
            "knn" => Self::Knn { n_neighbors: vec![3] },
            "prototype" => Self::Prototype { metric: vec!["euclidean".into()] },
            "linear_svc" => Self::LinearSvc { c: vec![1.0] },
            "linear_svr" => Self::LinearSvr { c: vec![1.0] },
            "svc" => Self::Svc {
                c: vec![1.0],
                kernel: vec![crate::SvcKernel::Linear],
            },
            "svr" => Self::Svr {
                c: vec![1.0],
                kernel: vec![crate::SvcKernel::Linear],
            },
            _ => return None,
        })
    }

    fn check_task(&self, task: Task) -> Result<()> {
        if task == Task::Multilabel {
            return match self {
                Self::Logreg { .. } => Ok(()),
                _ => Err(invalid("multilabel requires logreg")),
            };
        }
        let (name, classification) = match self {
            Self::Logreg { .. } => ("logreg", true),
            Self::LinearSvc { .. } => ("linear_svc", true),
            Self::LinearSvr { .. } => ("linear_svr", false),
            Self::Svc { .. } | Self::AppBaselineSvc => ("svc", true),
            Self::Svr { .. } => ("svr", false),
            // Rust has only a classification kNN trainer.
            Self::Knn { .. } => ("knn", true),
            Self::Prototype { .. } => ("prototype", true),
            Self::Ridge { .. } => return Ok(()),
            Self::Lightgbm { .. } if !task.is_ranking() => return Ok(()),
            Self::Lightgbm { .. } => return Err(invalid(&format!("unknown family: lightgbm does not support {}", task.name()))),
            Self::Xgboost { .. } if !task.is_ranking() => return Ok(()),
            Self::Xgboost { .. } => return Err(invalid(&format!("unknown family: xgboost does not support {}", task.name()))),
            Self::Mlp { .. } if !task.is_ranking() => return Ok(()),
            Self::Mlp { .. } => return Err(invalid(&format!("unknown family: mlp does not support {}", task.name()))),
            Self::Rf { .. } if !task.is_ranking() => return Ok(()),
            Self::Rf { .. } => return Err(invalid(&format!("unknown family: rf does not support {}", task.name()))),
        };
        if (classification && task == Task::Classification) || (!classification && task == Task::Regression) {
            return Ok(());
        }
        if task != Task::Regression && matches!(self, Self::Logreg { .. } | Self::Prototype { .. }) {
            return Err(invalid(&format!("{name} does not support task 'regression'")));
        }
        Err(invalid(&format!("unknown family: {name} does not support {}", task.name())))
    }
}

/// Refit of the winning trial on the selected training rows.
pub enum Head {
    Linear(LinearHead),
    Svc(SvcHead),
    Svr(SvrHead),
    Knn(KnnHead),
    Prototype(PrototypeHead),
    Rf(RandomForestHead),
    Gbdt(GbdtHead, &'static str),
    Mlp(MlpHead),
}

pub struct SweepConfig {
    pub task: Task,
    pub families: Vec<Family>,
    pub n_splits: usize,
    pub max_trials: Option<u32>,
    pub time_budget: Option<Duration>,
    pub max_minutes: Option<u32>,
    pub seed: u64,
    /// Precomputed `(train, val)` indexes. `None` builds folds from `seed`.
    pub folds: Option<Vec<(Vec<usize>, Vec<usize>)>>,
    /// Classification fold metric. `None` keeps `macro_f1`.
    pub metric: Option<&'static str>,
}

/// Row-major features with class indexes, multilabel indicator rows, or continuous targets.
pub struct Dataset {
    pub x: Vec<f64>,
    pub width: usize,
    pub labels: Labels,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Labels {
    Class { y: Vec<usize>, names: Vec<String> },
    Multilabel { y: Vec<Vec<bool>>, names: Vec<String> },
    Value(Vec<f64>),
    Ranking { y: Vec<f64>, queries: Vec<String> },
}

impl Labels {
    fn values(&self) -> Option<&[f64]> {
        match self {
            Self::Value(y) | Self::Ranking { y, .. } => Some(y),
            Self::Class { .. } | Self::Multilabel { .. } => None,
        }
    }

    fn queries(&self) -> Option<&[String]> {
        match self {
            Self::Ranking { queries, .. } => Some(queries),
            _ => None,
        }
    }
}

/// `score` is mean `macro_f1` or mean `rmse`. Sort key is `macro_f1` or `-rmse`.
#[derive(Debug, Clone, PartialEq)]
pub struct LeaderboardRow {
    pub trial_index: usize,
    pub trial_id: String,
    pub score: f64,
    pub fold_scores: Vec<f64>,
    /// Hyperparameters recorded in the ranked trial configuration.
    pub params: HashMap<String, serde_json::Value>,
}

pub struct SweepResult {
    /// Summary for a sweep with a rankable trial.
    pub summary: Option<SweepSummary>,
    pub trials: Vec<TrialResult>,
    pub leaderboard: Vec<LeaderboardRow>,
    /// Refit head for the winning trial, when one exists.
    pub best: Option<Head>,
    trial_specs: Vec<Spec>,
    features: Option<Pipeline>,
    /// `(train, val)` indexes. Fold 0 is first. Shared by every trial.
    pub folds: Vec<(Vec<usize>, Vec<usize>)>,
    /// A trial or time budget cut the grid short.
    pub stopped_by_budget: bool,
    /// Budget that stopped the search, if any.
    pub stop_reason: Option<&'static str>,
}

impl SweepResult {
    /// Class indexes from the refit best head. `x` is row-major.
    pub fn predict(&self, x: &[f64], width: usize) -> Result<Vec<i32>> {
        if width == 0 || x.is_empty() || x.len() % width != 0 {
            return Err(invalid("features must be non-empty row-major [n, width]"));
        }
        let transformed;
        let (x, width) = if let Some(features) = &self.features {
            transformed = features.apply(x, width).map_err(model)?;
            (transformed.0.as_slice(), transformed.1)
        } else {
            (x, width)
        };
        let best = self.best.as_ref().ok_or_else(|| invalid("sweep has no rankable trials"))?;
        predict_head(best, x, x.len() / width, width)
    }
}

impl std::fmt::Debug for SweepResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let family = self.best.as_ref().map(|head| match head {
            Head::Linear(head) => head.family.as_str(),
            Head::Svc(_) => "svc",
            Head::Svr(_) => "svr",
            Head::Knn(_) => "knn",
            Head::Prototype(_) => "prototype",
            Head::Rf(_) => "rf",
            Head::Gbdt(_, family) => *family,
            Head::Mlp(_) => "mlp",
        });
        f.debug_struct("SweepResult")
            .field("leaderboard", &self.leaderboard)
            .field("stopped_by_budget", &self.stopped_by_budget)
            .field("best_family", &family)
            .finish_non_exhaustive()
    }
}

enum FitOutcome {
    Complete(Box<SweepResult>),
    Cancelled,
}

struct SegmentationMode {
    class_indices: Vec<u32>,
    refit_rows: Vec<usize>,
}

pub struct Sweeper {
    config: SweepConfig,
    threshold_target: Option<threshold::Target>,
    segmentation: Option<SegmentationMode>,
    ops: Vec<FeatureOp>,
    encoder: EncoderFeatureRef,
    measure_objectives: bool,
    max_memory_mb: Option<u64>,
}

impl Sweeper {
    pub fn new(config: SweepConfig) -> Self {
        Self {
            config,
            threshold_target: None,
            segmentation: None,
            ops: Vec::new(),
            encoder: EncoderFeatureRef {
                encoder_id: "precomputed".into(),
                pooling: Pooling::Mean,
            },
            measure_objectives: false,
            max_memory_mb: None,
        }
    }

    /// Record every task metric and the head probes, as the measured CLI path does.
    pub fn with_full_metrics(mut self) -> Self {
        self.measure_objectives = true;
        self
    }

    /// Use the same configured feature chain for each trial in this grid.
    pub fn with_feature_ops(mut self, ops: Vec<FeatureOp>) -> Self {
        self.ops = ops;
        self
    }

    /// Enable patch classification for a segmentation task with image-grouped
    /// folds. Dense labels index `class_indices`, and `refit_rows` select the
    /// training data for the final head and objective probes.
    pub fn with_segmentation(mut self, class_indices: Vec<u32>, refit_rows: Vec<usize>) -> Self {
        self.segmentation = Some(SegmentationMode { class_indices, refit_rows });
        self
    }

    pub fn fit(&self, data: &Dataset) -> Result<SweepResult> {
        match self.fit_refitting(data, (None, None), None, Instant::now, || false, |_, _, _| Ok(()))? {
            FitOutcome::Complete(result) => Ok(*result),
            FitOutcome::Cancelled => Err(invalid("sweep cancelled")),
        }
    }

    fn fit_refitting(
        &self,
        data: &Dataset,
        (refit, holdout_test): (Option<&[usize]>, Option<&[usize]>),
        resume: Option<train_plan::Resume>,
        clock: impl Fn() -> Instant,
        cancelled: impl Fn() -> bool,
        mut completed: impl FnMut(Option<&mut TrialResult>, usize, usize) -> Result<()>,
    ) -> Result<FitOutcome> {
        let task = self.config.task;
        let (segmentation, model_task) = if task == Task::Segmentation {
            let mode = self.segmentation.as_ref().ok_or_else(|| Error::NotImplemented("segmentation is not implemented yet".into()))?;
            if self.config.folds.is_none() {
                return Err(invalid("segmentation sweep needs image-grouped folds"));
            }
            (Some(mode), Task::Classification)
        } else {
            (None, task)
        };
        if self.config.max_minutes == Some(0) {
            return Err(invalid("max_minutes must be >= 1"));
        }
        let portable = resume.is_some();
        let (grid, logged) = match resume {
            Some(resume) => (resume.plan.grid, resume.logged),
            None => (expand_for_task(&self.config, model_task, self.max_memory_mb)?, Vec::new()),
        };
        let mut next_id = logged.iter().filter_map(|trial| train_plan::trial_number(&trial.trial_id)).max().map_or(0, |id| id.saturating_add(1));
        let mut logged = logged.into_iter().fold(HashMap::<_, Vec<_>>::new(), |mut by_hash, trial| {
            by_hash.entry(trial.config_hash.clone()).or_default().push(trial);
            by_hash
        });
        let n = check_data(model_task, data)?;
        let class_indices = segmentation.map(|mode| check_segmentation(mode, data, n)).transpose()?;
        let folds = match &self.config.folds {
            Some(folds) => provided_folds(folds, n, task == Task::Multilabel && refit.is_some())?,
            None => folds_for(&self.config, data, n)?,
        };
        if refit.is_some_and(|rows| rows.is_empty() || rows.iter().any(|&row| row >= n)) {
            return Err(invalid("training index is empty or out of bounds"));
        }
        let holdout = if segmentation.is_some() { None } else { refit.zip(holdout_test) };
        if holdout.is_some_and(|(train, test)| {
            let train: std::collections::HashSet<_> = train.iter().collect();
            test.iter().any(|row| *row >= n || train.contains(row))
        }) {
            return Err(invalid("holdout test index is out of bounds or overlaps training"));
        }
        if let Some(queries) = data.labels.queries().filter(|_| self.config.task.is_ranking()) {
            for (train, val) in folds.iter().map(|(train, val)| (train.as_slice(), val.as_slice())).chain(holdout) {
                let train_queries: std::collections::HashSet<_> = train.iter().filter_map(|&row| queries.get(row)).collect();
                if val.iter().filter_map(|&row| queries.get(row)).any(|id| train_queries.contains(id)) {
                    return Err(invalid("query appears on both sides of a fold"));
                }
            }
        }
        let all_rows;
        let refit = match segmentation.map(|mode| mode.refit_rows.as_slice()).or(refit) {
            Some(rows) => rows,
            None => {
                all_rows = (0..n).collect::<Vec<_>>();
                &all_rows
            }
        };
        if task == Task::Multilabel {
            let train: std::collections::HashSet<_> = refit.iter().copied().collect();
            let test: std::collections::HashSet<_> = holdout_test.unwrap_or_default().iter().copied().collect();
            let fit_rows: std::collections::HashSet<_> = folds.iter().flat_map(|(fit, _)| fit.iter().copied()).collect();
            if fit_rows != train || !train.is_disjoint(&test) || folds.iter().any(|(_, val)| val.iter().any(|row| test.contains(row))) {
                return Err(invalid("multilabel folds must exclude holdout test rows"));
            }
        }
        let refit_split = (refit, holdout.map(|(_, test)| test));
        let budget = [
            self.config.time_budget.map(|limit| (limit, "time_budget")),
            self.config.max_minutes.map(|minutes| (Duration::from_secs(u64::from(minutes) * 60), "max_minutes")),
        ]
        .into_iter()
        .flatten()
        .min_by_key(|(limit, _)| *limit);
        let deadline = budget.map(|(limit, reason)| (clock(), limit, reason));
        let (metric, splits) = if segmentation.is_some() {
            let metric = match self.config.metric {
                Some(name @ ("pixel_accuracy" | "mean_class_accuracy")) => name,
                _ => "miou",
            };
            (metric, "image_grouped")
        } else {
            (metric_name(&self.config)?, split_name(task))
        };
        let mut ran = Vec::new();
        let mut trials = Vec::new();
        let scoring = Scoring {
            task,
            metric,
            class_indices: class_indices.as_deref(),
            threshold_target: self.threshold_target.as_ref(),
        };
        let token = scm_models::ops_cache_token(&self.ops).map_err(model)?;
        // This cache lives for one embedding table, so the dataset and encoder are implicit.
        let mut cache = FeatureCache {
            ops: &self.ops,
            token,
            fitted: HashMap::new(),
            full_metrics: self.measure_objectives,
        };
        let cap = self.config.max_trials.map_or(grid.len(), |max| (max as usize).min(grid.len()));
        let mut stop_reason = (cap < grid.len()).then_some("max_trials");
        let mut seen = std::collections::HashSet::new();
        let mut budget_expired = false;
        let mut done = 0;
        for (index, spec) in grid.iter().take(cap).enumerate() {
            if cancelled() {
                return Ok(FitOutcome::Cancelled);
            }
            let mut trial_config = trial_config(spec, &self.ops, &self.encoder);
            if portable && task != Task::Multilabel {
                // The config identifies the Python plan slot. TrialResult.runtime
                // records the implementation that actually ran it.
                trial_config.backend = TrainerBackend::Sklearn;
            }
            let digest = trial_digest(&trial_config)?;
            // Python applies the trial cap before deduplicating candidates.
            if !seen.insert(digest.clone()) {
                continue;
            }
            if let Some(finished) = logged.remove(&digest) {
                if !budget_expired {
                    done += 1;
                    completed(None, done, cap)?;
                }
                for trial in finished {
                    let mut run = failed(index, spec, "logged trial has no rankable score".into());
                    if let Some(score) = trial.cv_metrics.as_ref().and_then(|scores| scores.get(metric)).filter(|_| trial.status == TrialStatus::Ok) {
                        run.error = None;
                        run.score = *score;
                        run.utility = metric_weight(metric) * score;
                    }
                    trials.push(trial);
                    ran.push(run);
                }
                continue;
            }
            if budget_expired {
                continue;
            }
            if let Some((start, limit, reason)) = deadline {
                if clock().duration_since(start) >= limit {
                    stop_reason = Some(reason);
                    if !portable {
                        break;
                    }
                    // Python still ranks all logged planned results after a budget stop.
                    budget_expired = true;
                    continue;
                }
            }
            let seed = trial_seed(self.config.seed, if portable { index } else { ran.len() })?;
            let mut run = run_trial(data, spec, (next_id, seed), &folds, scoring, &mut cache, refit_split);
            next_id += 1;
            let mut trial = trial_result(splits, &run, trial_config, digest, seed)?;
            if let Some(thresholds) = run.label_thresholds.take() {
                trial.label_thresholds = Some(thresholds.cuts);
                trial.unmet_labels = thresholds.unmet;
            }
            if self.measure_objectives && trial.status == TrialStatus::Ok {
                let measured = (|| {
                    let row = refit.first().copied().ok_or_else(|| invalid("head probe needs a training row"))?;
                    let features = fit_features(&self.ops, data, refit).map_err(Error::InvalidInput)?;
                    let head = fit_rows(spec, data, refit, features.as_ref(), seed)?;
                    objectives::probe(&mut trial, &head, data, row, features.as_ref(), model_task)
                })();
                if let Err(error) = measured {
                    let message = format!("refit failed: {error}");
                    run.error = Some((TrialStatus::Failed, message.clone()));
                    trial.status = TrialStatus::Failed;
                    trial.error = Some(message);
                }
            }
            done += 1;
            completed(Some(&mut trial), done, cap)?;
            ran.push(run);
            trials.push(trial);
        }
        if cancelled() {
            return Ok(FitOutcome::Cancelled);
        }
        let stopped_by_budget = stop_reason.is_some();
        let mut order: Vec<usize> = ran.iter().enumerate().filter(|(_, trial)| trial.error.is_none()).map(|(slot, _)| slot).collect();
        order.sort_by(|&a, &b| {
            ran[b]
                .utility
                .total_cmp(&ran[a].utility)
                .then_with(|| if portable { trials[a].trial_id.cmp(&trials[b].trial_id) } else { ran[a].index.cmp(&ran[b].index) })
        });
        let leaderboard: Vec<LeaderboardRow> = order
            .iter()
            .map(|&slot| LeaderboardRow {
                trial_index: ran[slot].index,
                trial_id: trials[slot].trial_id.clone(),
                score: ran[slot].score,
                fold_scores: ran[slot].folds.clone(),
                params: trials[slot].config.params.clone(),
            })
            .collect();
        let (summary, best, features) = if let Some(&slot) = order.first() {
            let winner = &ran[slot];
            let features = fit_features(&self.ops, data, refit).map_err(Error::InvalidInput)?;
            let best = fit_winner(&winner.spec, data, refit, features.as_ref(), &trials[slot])?;
            let summary = summary(&self.config, data, n, &trials, &leaderboard[0].trial_id, (metric, splits))?;
            (Some(summary), Some(best), features)
        } else {
            (None, None, None)
        };
        Ok(FitOutcome::Complete(Box::new(SweepResult {
            summary,
            trials,
            leaderboard,
            best,
            trial_specs: ran.into_iter().map(|trial| trial.spec).collect(),
            features,
            folds,
            stopped_by_budget,
            stop_reason,
        })))
    }
}

#[derive(Clone)]
enum Spec {
    Logreg(f64),
    LinearSvc(f64),
    LinearSvr(f64),
    Svc(f64, SvcKernel),
    AppBaselineSvc,
    Svr(f64, SvcKernel),
    Ridge(f64),
    Knn(usize),
    Prototype(String),
    Rf(usize, usize, Option<usize>),
    Xgboost(usize, usize, Option<usize>),
    Lightgbm(usize, usize, usize, Option<usize>),
    Mlp(usize, usize, usize, Option<usize>),
}

const APP_BASELINE_SVC_C: u32 = 10;

/// Largest class-pair training set that fits the SVC trainer's 200 MiB f32 kernel cache.
pub const SVC_KERNEL_MAX_ROWS: usize = 7_240;

fn svc_exclusion_reason(usage: std::fmt::Arguments<'_>) -> String {
    format!("svc excluded: {usage}, above the {SVC_KERNEL_MAX_ROWS} rows that fit the 200 MiB SVC kernel cache")
}

fn oversized_svc_pair<'a>(labels: &Labels, training_sets: impl Iterator<Item = &'a [usize]>) -> Option<usize> {
    let Labels::Class { y, names } = labels else { return None };
    training_sets
        .filter(|rows| rows.len() > SVC_KERNEL_MAX_ROWS)
        .map(|rows| {
            if names.len() == 2 {
                return rows.len();
            }
            let mut counts = vec![0; names.len()];
            for &row in rows {
                counts[y[row]] += 1;
            }
            counts.sort_unstable_by(|a, b| b.cmp(a));
            counts[0] + counts[1]
        })
        .max()
        .filter(|&pair| pair > SVC_KERNEL_MAX_ROWS)
}

/// Python `derive_trial_seed`: the first 32 bits of SHA-256 of `"{seed}:{index}"`.
fn trial_seed(sweep_seed: u64, index: usize) -> Result<u64> {
    let digest = scm_core::content_hash_text(&format!("{sweep_seed}:{index}"));
    digest
        .get(..8)
        .and_then(|prefix| u32::from_str_radix(prefix, 16).ok())
        .map(u64::from)
        .ok_or_else(|| invalid("invalid SHA-256 trial seed digest"))
}

struct Ran {
    index: usize,
    spec: Spec,
    score: f64,
    utility: f64,
    folds: Vec<f64>,
    metrics: BTreeMap<String, Vec<f64>>,
    label_thresholds: Option<multilabel::Thresholds>,
    error: Option<(TrialStatus, String)>,
    holdout_metrics: Option<std::collections::BTreeMap<String, f64>>,
    fit_seconds: Option<f64>,
}

fn expand(config: &SweepConfig, max_memory_mb: Option<u64>) -> Result<Vec<Spec>> {
    expand_for_task(config, config.task, max_memory_mb)
}

fn expand_for_task(config: &SweepConfig, task: Task, max_memory_mb: Option<u64>) -> Result<Vec<Spec>> {
    if config.families.is_empty() {
        return Err(invalid("no families for the task"));
    }
    let max_bytes = max_memory_mb.map(|mb| usize::try_from(mb.saturating_mul(1 << 20)).unwrap_or(usize::MAX));
    let mut grid = Vec::new();
    for family in &config.families {
        family.check_task(task)?;
        match family {
            Family::AppBaselineSvc => grid.push(Spec::AppBaselineSvc),
            Family::Lightgbm {
                n_estimators,
                num_leaves,
                min_child_samples,
            } => {
                // Python ParameterGrid sorts the parameter names and varies the last fastest.
                for &minimum in min_child_samples {
                    for &trees in n_estimators {
                        grid.extend(num_leaves.iter().map(|&leaves| Spec::Lightgbm(trees, leaves, minimum, max_bytes)));
                    }
                }
            }
            Family::Mlp { hidden, hidden_layers, epochs } => {
                for &epochs in epochs {
                    for &width in hidden {
                        grid.extend(hidden_layers.iter().map(|&depth| Spec::Mlp(width, depth, epochs, max_bytes)));
                    }
                }
            }
            Family::Rf { n_estimators, max_depth } | Family::Xgboost { n_estimators, max_depth } => {
                let spec = if matches!(family, Family::Rf { .. }) { Spec::Rf } else { Spec::Xgboost };
                grid.extend(max_depth.iter().flat_map(|&depth| n_estimators.iter().map(move |&trees| spec(trees, depth, max_bytes))));
            }
            Family::Logreg { c } => grid.extend(c.iter().copied().map(Spec::Logreg)),
            Family::LinearSvc { c } => grid.extend(c.iter().copied().map(Spec::LinearSvc)),
            Family::LinearSvr { c } => grid.extend(c.iter().copied().map(Spec::LinearSvr)),
            Family::Svc { c, kernel } | Family::Svr { c, kernel } => {
                let spec = if matches!(family, Family::Svc { .. }) { Spec::Svc } else { Spec::Svr };
                grid.extend(c.iter().flat_map(|&c| kernel.iter().map(move |&kernel| spec(c, kernel))));
            }
            Family::Knn { n_neighbors } => grid.extend(n_neighbors.iter().copied().map(Spec::Knn)),
            Family::Prototype { metric } => grid.extend(metric.iter().cloned().map(Spec::Prototype)),
            Family::Ridge { alpha } => grid.extend(alpha.iter().copied().map(Spec::Ridge)),
        }
    }
    if grid.is_empty() {
        return Err(invalid("empty hyperparameter grid"));
    }
    Ok(grid)
}

fn check_data(task: Task, data: &Dataset) -> Result<usize> {
    if data.width == 0 || data.x.is_empty() || data.x.len() % data.width != 0 {
        return Err(invalid("features must be non-empty row-major [n, width]"));
    }
    if data.x.iter().any(|value| !value.is_finite()) {
        return Err(invalid("features must be finite"));
    }
    let n = data.x.len() / data.width;
    if task.is_ranking() && data.labels.queries().is_none_or(|ids| ids.len() != n) {
        return Err(invalid("ranking task requires one query id per row"));
    }
    match (task, &data.labels) {
        (Task::Multilabel, Labels::Multilabel { y, names }) => {
            if names.is_empty() || names.windows(2).any(|w| w[0] >= w[1]) || y.len() != n || y.iter().any(|row| row.len() != names.len()) {
                return Err(invalid("multilabel requires aligned rows and at least one training label"));
            }
        }
        (Task::Multilabel, _) | (_, Labels::Multilabel { .. }) => return Err(invalid("multilabel task and labels must match")),
        (Task::Classification, Labels::Class { y, names }) => {
            if y.len() != n || names.len() < 2 || y.iter().any(|label| *label >= names.len()) {
                return Err(invalid("classification labels must index the class list"));
            }
        }
        (Task::Classification, _) => return Err(invalid("classification needs class labels")),
        (_, Labels::Value(y) | Labels::Ranking { y, .. }) => {
            if y.len() != n || y.iter().any(|value| !value.is_finite()) {
                return Err(invalid("regression targets must be finite and aligned with x"));
            }
        }
        (_, Labels::Class { .. }) => return Err(invalid("regression needs numeric targets")),
    }
    Ok(n)
}

fn check_segmentation(mode: &SegmentationMode, data: &Dataset, n: usize) -> Result<Vec<i32>> {
    let Labels::Class { names, .. } = &data.labels else {
        return Err(invalid("segmentation needs class labels"));
    };
    let indices = &mode.class_indices;
    if indices.len() != names.len() || indices.windows(2).any(|pair| pair[0] >= pair[1]) || indices.contains(&255) {
        return Err(invalid("segmentation class indices must match the class list, be strictly ascending, and exclude 255"));
    }
    let mut seen = std::collections::HashSet::new();
    if mode.refit_rows.is_empty() || mode.refit_rows.iter().any(|&row| row >= n || !seen.insert(row)) {
        return Err(invalid("segmentation refit rows must be nonempty, in bounds, and unique"));
    }
    indices.iter().map(|&index| i32::try_from(index).map_err(|_| invalid("segmentation class index exceeds i32"))).collect()
}

fn provided_folds(folds: &[(Vec<usize>, Vec<usize>)], n: usize, allow_single: bool) -> Result<Vec<(Vec<usize>, Vec<usize>)>> {
    if folds.is_empty() || (!allow_single && folds.len() < 2) {
        return Err(invalid("shape mismatch: need at least two folds"));
    }
    for (train, val) in folds {
        if train.is_empty() || val.is_empty() {
            return Err(invalid("shape mismatch: empty fold"));
        }
        for (name, rows) in [("train", train), ("validation", val)] {
            if rows.iter().any(|&index| index >= n) {
                return Err(invalid(&format!("{name} fold index is out of bounds")));
            }
        }
        let train: std::collections::HashSet<_> = train.iter().collect();
        if val.iter().any(|index| train.contains(index)) {
            return Err(invalid("fold train and validation indices overlap"));
        }
    }
    Ok(folds.to_vec())
}

fn folds_for(config: &SweepConfig, data: &Dataset, n: usize) -> Result<Vec<(Vec<usize>, Vec<usize>)>> {
    match config.task {
        Task::Classification => {
            let Labels::Class { y, .. } = &data.labels else {
                return Err(invalid("classification needs class labels"));
            };
            stratified_folds(&y.iter().map(|&label| label as i32).collect::<Vec<_>>(), config.n_splits, config.seed)
        }
        Task::AnomalyDetection => {
            let y = data.labels.values().ok_or_else(|| invalid("regression needs numeric targets"))?;
            let binary: Vec<_> = y.iter().map(|&label| i32::from(label > 0.0)).collect();
            stratified_folds(&binary, config.n_splits, config.seed)
        }
        task if task.is_ranking() => {
            let queries = data.labels.queries().ok_or_else(|| invalid("ranking task requires one query id per row"))?;
            query_grouped_folds(queries, config.n_splits)
        }
        _ => k_folds(n, config.n_splits),
    }
}

struct FeatureCache<'a> {
    full_metrics: bool,
    ops: &'a [FeatureOp],
    token: String,
    fitted: HashMap<(String, usize), Option<Pipeline>>,
}

fn fit_features(ops: &[FeatureOp], data: &Dataset, rows: &[usize]) -> std::result::Result<Option<Pipeline>, String> {
    if ops.is_empty() {
        return Ok(None);
    }
    Pipeline::fit(ops, &gather(&data.x, data.width, rows), data.width).map(Some).map_err(|err| err.to_string())
}

fn query_grouped_folds(queries: &[String], n_splits: usize) -> Result<Vec<(Vec<usize>, Vec<usize>)>> {
    if n_splits < 2 {
        return Err(invalid("n_splits must be an int >= 2"));
    }
    if queries.is_empty() {
        return Err(invalid("query ids must be a non-empty 1-d sequence"));
    }
    let mut by_query = std::collections::BTreeMap::<_, Vec<_>>::new();
    for (row, query) in queries.iter().enumerate() {
        by_query.entry(query).or_default().push(row);
    }
    if by_query.len() < n_splits {
        return Err(invalid("ranking CV needs at least one query per fold"));
    }
    let mut buckets = vec![Vec::new(); n_splits];
    for (index, rows) in by_query.into_values().enumerate() {
        buckets[index % n_splits].extend(rows);
    }
    buckets.iter_mut().for_each(|rows| rows.sort_unstable());
    Ok(folds_from_buckets(&buckets))
}

#[derive(Clone, Copy)]
struct Scoring<'a> {
    task: Task,
    metric: &'a str,
    class_indices: Option<&'a [i32]>,
    threshold_target: Option<&'a threshold::Target>,
}

fn run_trial(
    data: &Dataset,
    spec: &Spec,
    (index, seed): (usize, u64),
    folds: &[(Vec<usize>, Vec<usize>)],
    scoring: Scoring<'_>,
    cache: &mut FeatureCache<'_>,
    (refit, holdout_test): (&[usize], Option<&[usize]>),
) -> Ran {
    let Scoring {
        task,
        metric,
        class_indices,
        threshold_target,
    } = scoring;
    let mut metrics = BTreeMap::<String, Vec<f64>>::new();
    let mut holdout_metrics = None;
    let mut fit_seconds = 0.0;
    if task == Task::Classification && matches!(spec, Spec::Svc(..) | Spec::AppBaselineSvc) {
        if let Some(rows) = oversized_svc_pair(&data.labels, folds.iter().map(|(train, _)| train.as_slice())) {
            let reason = svc_exclusion_reason(format_args!("a training fold uses {rows} rows for one class pair"));
            return unranked(index, spec, TrialStatus::Pruned, reason);
        }
        if let Some(rows) = oversized_svc_pair(&data.labels, std::iter::once(refit)) {
            let reason = svc_exclusion_reason(format_args!("the refit uses {rows} rows for one class pair"));
            return unranked(index, spec, TrialStatus::Pruned, reason);
        }
    }
    // Thresholds and ranking use only validation predictions. Never probe the test split here.
    let mut validation = Vec::new();
    let holdout = holdout_test.filter(|_| task != Task::Multilabel).map(|test| (refit, test));
    let splits = folds.iter().map(|(train, val)| (train.as_slice(), val.as_slice())).chain(holdout);
    for (fold, (train, val)) in splits.enumerate() {
        let key = (cache.token.clone(), fold);
        let features = match cache.fitted.entry(key) {
            std::collections::hash_map::Entry::Occupied(found) => found.into_mut(),
            std::collections::hash_map::Entry::Vacant(slot) => match fit_features(cache.ops, data, train) {
                Ok(features) => slot.insert(features),
                Err(error) => return failed(index, spec, error),
            },
        };
        let started = cache.full_metrics.then(Instant::now);
        let head = match fit_rows(spec, data, train, features.as_ref(), seed) {
            Ok(head) => head,
            Err(err) => return failed(index, spec, err.to_string()),
        };
        fit_seconds += started.map_or(0.0, |tick| tick.elapsed().as_secs_f64());
        if task == Task::Multilabel {
            let scored = transform_rows(data, val, features.as_ref()).and_then(|(x, width)| multilabel::probabilities(&head, &x, width));
            match scored {
                Ok(probs) => validation.push(probs),
                Err(err) => return failed(index, spec, err.to_string()),
            }
        } else if fold == folds.len() {
            match score_holdout(&head, data, val, features.as_ref(), task) {
                Ok(metrics) => holdout_metrics = Some(metrics),
                Err(err) => return failed(index, spec, err.to_string()),
            }
        } else {
            let scored = if let Some(indices) = class_indices {
                score_segmentation(&head, data, val, features.as_ref(), indices)
            } else if (task == Task::Classification && (cache.full_metrics || matches!(&head, Head::Rf(_))))
                || matches!(&head, Head::Mlp(_) | Head::Gbdt(..))
                || matches!(&head, Head::Svc(svc) if svc.prob_a.is_some())
            {
                score_holdout(&head, data, val, features.as_ref(), task)
            } else {
                score_fold(&head, data, val, (task, metric), features.as_ref())
            };
            match scored {
                Ok(values) => {
                    for (key, value) in values {
                        if !value.is_finite() {
                            return failed(index, spec, format!("metric {key} is not finite"));
                        }
                        metrics.entry(key).or_default().push(value);
                    }
                }
                Err(err) => return failed(index, spec, err.to_string()),
            }
        }
    }
    let label_thresholds = if let Labels::Multilabel { y, names } = &data.labels {
        match multilabel::validate(y, names, folds, &validation, threshold_target, &mut metrics) {
            Ok(cuts) => Some(cuts),
            Err(err) => return failed(index, spec, err.to_string()),
        }
    } else {
        None
    };
    let Some(scores) = metrics.get(metric) else {
        return failed(index, spec, format!("{metric} missing from fold metrics"));
    };
    let score = mean(scores);
    Ran {
        index,
        spec: spec.clone(),
        score,
        utility: metric_weight(metric) * score,
        folds: scores.clone(),
        metrics,
        label_thresholds,
        error: None,
        holdout_metrics,
        fit_seconds: cache.full_metrics.then_some(fit_seconds),
    }
}

fn failed(index: usize, spec: &Spec, error: String) -> Ran {
    unranked(index, spec, TrialStatus::Failed, error)
}

fn unranked(index: usize, spec: &Spec, status: TrialStatus, error: String) -> Ran {
    Ran {
        index,
        spec: spec.clone(),
        score: 0.0,
        utility: f64::NEG_INFINITY,
        folds: Vec::new(),
        metrics: BTreeMap::new(),
        label_thresholds: None,
        error: Some((status, error)),
        holdout_metrics: None,
        fit_seconds: None,
    }
}

fn transform_rows(data: &Dataset, rows: &[usize], features: Option<&Pipeline>) -> Result<(Vec<f64>, usize)> {
    let x = gather(&data.x, data.width, rows);
    match features {
        Some(features) => features.apply(&x, data.width).map_err(model),
        None => Ok((x, data.width)),
    }
}

fn fit_winner(spec: &Spec, data: &Dataset, rows: &[usize], features: Option<&Pipeline>, trial: &TrialResult) -> Result<Head> {
    let mut head = fit_rows(spec, data, rows, features, trial.seed)?;
    if let Head::Linear(linear) = &mut head {
        if let Some(cuts) = &mut linear.label_thresholds {
            cuts.clone_from(trial.label_thresholds.as_ref().ok_or_else(|| invalid("winning trial lacks validation thresholds"))?);
        }
    }
    Ok(head)
}

fn fit_rows(spec: &Spec, data: &Dataset, rows: &[usize], features: Option<&Pipeline>, seed: u64) -> Result<Head> {
    let (x, width) = transform_rows(data, rows, features)?;
    if let (Spec::Logreg(c), Labels::Multilabel { y, names }) = (spec, &data.labels) {
        let targets: Vec<_> = rows.iter().map(|&i| y[i].as_slice()).collect();
        return LogregTrainer { c: *c }.fit_multilabel(&x, width, &targets, names).map(Head::Linear).map_err(model);
    }
    match spec {
        Spec::Lightgbm(n_estimators, num_leaves, min_child_samples, max_bytes) => {
            let trainer = GbdtTrainer {
                n_estimators: *n_estimators,
                num_leaves: *num_leaves,
                min_child_samples: *min_child_samples,
                max_bytes: *max_bytes,
                ..GbdtTrainer::default()
            };
            if matches!(data.labels, Labels::Class { .. }) {
                trainer.fit(&class_sample(data, rows, x, width)?, seed as i64)
            } else {
                trainer.fit_reg(&x, &regression_targets(data, rows)?, width, seed as i64)
            }
            .map(|head| Head::Gbdt(head, "lightgbm"))
            .map_err(model)
        }
        Spec::Xgboost(n_estimators, max_depth, max_bytes) => {
            let trainer = XgbTrainer {
                n_estimators: *n_estimators,
                max_depth: *max_depth,
                max_bytes: *max_bytes,
                ..XgbTrainer::default()
            };
            if matches!(data.labels, Labels::Class { .. }) {
                trainer.fit(&class_sample(data, rows, x, width)?, seed as i64)
            } else {
                trainer.fit_reg(&x, &regression_targets(data, rows)?, width, seed as i64)
            }
            .map(|head| Head::Gbdt(head, "xgboost"))
            .map_err(model)
        }
        Spec::Mlp(hidden, hidden_layers, epochs, max_bytes) => {
            let trainer = MlpTrainer {
                hidden: *hidden,
                hidden_layers: *hidden_layers,
                epochs: *epochs,
                max_bytes: *max_bytes,
                ..MlpTrainer::default()
            };
            if matches!(data.labels, Labels::Class { .. }) {
                trainer.fit(&class_sample(data, rows, x, width)?, seed as i64)
            } else {
                trainer.fit_reg(&x, &regression_targets(data, rows)?, width, seed as i64)
            }
            .map(Head::Mlp)
            .map_err(model)
        }
        Spec::Rf(n_estimators, max_depth, max_bytes) => {
            let classification = matches!(data.labels, Labels::Class { .. });
            let trainer = RandomForestTrainer {
                n_estimators: *n_estimators,
                max_depth: Some(*max_depth),
                max_bytes: *max_bytes,
                ..if classification { RandomForestTrainer::default() } else { RandomForestTrainer::regression() }
            };
            if classification {
                trainer.fit(&class_sample(data, rows, x, width)?, seed as i64)
            } else {
                trainer.fit_reg(&x, &regression_targets(data, rows)?, width, seed as i64)
            }
            .map(Head::Rf)
            .map_err(model)
        }
        Spec::Logreg(c) => LogregTrainer { c: *c }.fit(&class_sample(data, rows, x, width)?, 0).map(Head::Linear).map_err(model),
        Spec::LinearSvc(c) => LinearSvcTrainer { c: *c }.fit(&class_sample(data, rows, x, width)?, seed as i64).map(Head::Linear).map_err(model),
        Spec::Svc(..) | Spec::AppBaselineSvc => {
            let (c, kernel) = match spec {
                Spec::Svc(c, kernel) => (*c, *kernel),
                _ => (f64::from(APP_BASELINE_SVC_C), SvcKernel::Rbf),
            };
            SvcTrainer {
                c,
                kernel,
                probability: matches!(spec, Spec::AppBaselineSvc),
                max_iter: scm_models::LIBSVM_MAX_ITER,
                ..SvcTrainer::default()
            }
            .fit(&class_sample(data, rows, x, width)?, seed as i64)
            .map(Head::Svc)
            .map_err(model)
        }
        Spec::Ridge(alpha) if matches!(data.labels, Labels::Class { .. }) => RidgeTrainer { alpha: *alpha }.fit(&class_sample(data, rows, x, width)?, seed as i64).map(Head::Linear).map_err(model),
        Spec::Ridge(alpha) => RidgeTrainer { alpha: *alpha }.fit_reg(&x, &regression_targets(data, rows)?, width).map(Head::Linear).map_err(model),
        Spec::LinearSvr(c) => LinearSvrTrainer { c: *c }.fit_reg(&x, &regression_targets(data, rows)?, width).map(Head::Linear).map_err(model),
        Spec::Svr(c, kernel) => SvrTrainer {
            c: *c,
            kernel: *kernel,
            max_iter: scm_models::LIBSVM_MAX_ITER,
            ..SvrTrainer::default()
        }
        .fit_reg(&x, &regression_targets(data, rows)?, width)
        .map(Head::Svr)
        .map_err(model),
        Spec::Knn(k) => KnnTrainer {
            n_neighbors: *k,
            weights: "uniform".into(),
            metric: "minkowski".into(),
            p: 2.0,
        }
        .fit(&class_sample(data, rows, x, width)?, 0)
        .map(Head::Knn)
        .map_err(model),
        Spec::Prototype(metric) => PrototypeTrainer { metric: metric.clone() }
            .fit(&class_sample(data, rows, x, width)?, 0)
            .map(Head::Prototype)
            .map_err(model),
    }
}

fn regression_targets(data: &Dataset, rows: &[usize]) -> Result<Vec<f64>> {
    let y = data.labels.values().ok_or_else(|| invalid("regression needs numeric targets"))?;
    rows.iter().map(|&row| y.get(row).copied().ok_or_else(|| invalid("target index is out of bounds"))).collect()
}

fn class_sample(data: &Dataset, rows: &[usize], x: Vec<f64>, width: usize) -> Result<Sample> {
    let Labels::Class { y, names } = &data.labels else {
        return Err(invalid("classification needs class labels"));
    };
    Ok(Sample {
        x,
        y: rows.iter().map(|&row| y[row]).collect(),
        width,
        classes: names.clone(),
        val_x: Vec::new(),
        val_y: Vec::new(),
    })
}

fn model(err: scm_models::Error) -> Error {
    Error::Model(err.to_string())
}

fn score_segmentation(head: &Head, data: &Dataset, rows: &[usize], features: Option<&Pipeline>, class_indices: &[i32]) -> Result<BTreeMap<String, f64>> {
    let Labels::Class { y, .. } = &data.labels else {
        return Err(invalid("segmentation needs class labels"));
    };
    let (x, width) = transform_rows(data, rows, features)?;
    let truth: Vec<_> = rows.iter().map(|&row| class_indices[y[row]]).collect();
    let predictions = predict_head(head, &x, rows.len(), width)?
        .into_iter()
        .map(|id| {
            class_indices
                .get(id as usize)
                .copied()
                .ok_or_else(|| invalid(&format!("segmentation prediction {id} is out of bounds")))
        })
        .collect::<Result<Vec<_>>>()?;
    scm_eval::segmentation_metrics(&truth, &predictions, class_indices)
}

fn score_fold(head: &Head, data: &Dataset, rows: &[usize], (task, metric): (Task, &str), features: Option<&Pipeline>) -> Result<BTreeMap<String, f64>> {
    let (x, width) = transform_rows(data, rows, features)?;
    match &data.labels {
        Labels::Class { y, names } => {
            let truth: Vec<i32> = rows.iter().map(|&row| y[row] as i32).collect();
            let pred = predict_head(head, &x, rows.len(), width)?;
            let score = if metric == "accuracy" {
                scm_eval::accuracy(&truth, &pred)
            } else {
                let classes: Vec<i32> = (0..names.len()).map(|class| class as i32).collect();
                scm_eval::macro_f1_labels(&truth, &pred, &classes)
            }?;
            Ok(BTreeMap::from([(metric.into(), score)]))
        }
        _ => continuous_metrics(head, data, rows, &x, width, task),
    }
}

fn score_holdout(head: &Head, data: &Dataset, rows: &[usize], features: Option<&Pipeline>, task: Task) -> Result<std::collections::BTreeMap<String, f64>> {
    let (x, width) = transform_rows(data, rows, features)?;
    match &data.labels {
        Labels::Class { y, names } => {
            let truth: Vec<_> = rows.iter().map(|&row| y[row] as i32).collect();
            let (pred, proba) = class_prediction(head, &x, rows.len(), width)?;
            let flat = proba.map(|values| values.into_iter().flatten().collect::<Vec<_>>());
            let classes: Vec<_> = (0..names.len() as i32).collect();
            scm_eval::classification_metrics(&truth, &pred, &classes, flat.as_deref())
        }
        _ => continuous_metrics(head, data, rows, &x, width, task),
    }
}

type ClassPrediction = (Vec<i32>, Option<Vec<Vec<f64>>>);

/// Positive-class probability for every row, from the winner's out-of-fold fits.
pub(crate) fn out_of_fold_positive(data: &Dataset, trials: &[TrialResult], specs: &[Spec], folds: &[(Vec<usize>, Vec<usize>)], best: &str) -> Result<Vec<(bool, f64)>> {
    let (trial, spec) = trials.iter().zip(specs).find(|(trial, _)| trial.trial_id == best).ok_or_else(|| invalid("best trial is missing"))?;
    let Labels::Class { y, names } = &data.labels else {
        return Err(invalid("threshold selection requires binary classification"));
    };
    if names.len() != 2 || data.width == 0 || data.x.len() % data.width != 0 {
        return Err(invalid("threshold selection requires binary classification"));
    }
    let n = data.x.len() / data.width;
    if folds.is_empty() || y.len() != n {
        return Err(invalid("threshold selection needs out-of-fold predictions"));
    }
    let mut slots = vec![None; n];
    for (train, val) in folds {
        let features = fit_features(&trial.config.features.ops, data, train).map_err(Error::InvalidInput)?;
        let head = fit_rows(spec, data, train, features.as_ref(), trial.seed)?;
        let (x, width) = transform_rows(data, val, features.as_ref())?;
        let proba = class_prediction(&head, &x, val.len(), width)?
            .1
            .ok_or_else(|| invalid("winner has no class probabilities for threshold selection"))?;
        if proba.len() != val.len() {
            return Err(invalid("winner has no class probabilities for threshold selection"));
        }
        for (offset, &row) in val.iter().enumerate() {
            let Some(probability) = proba[offset].get(1).copied().filter(|value| value.is_finite()) else {
                return Err(invalid("out-of-fold predictions must cover each row once with a finite probability"));
            };
            if row >= n || slots[row].is_some() {
                return Err(invalid("out-of-fold predictions must cover each row once with a finite probability"));
            }
            slots[row] = Some((y[row] == 1, probability));
        }
    }
    slots.into_iter().collect::<Option<Vec<_>>>().ok_or_else(|| invalid("out-of-fold predictions must cover each row once"))
}

fn class_prediction(head: &Head, x: &[f64], n: usize, width: usize) -> Result<ClassPrediction> {
    match head {
        Head::Linear(head) if head.family == "logreg" => Ok((predict_labels(head, x, n, width), Some(logreg_probabilities(head, x, n, width)))),
        // Same margin mapping segmentation uses when a ridge head has no stored probabilities.
        Head::Linear(head) if !head.regression && matches!(head.family.as_str(), "ridge" | "linear_svc") => {
            let scores = linear_scores(head, x, n, width);
            Ok((predict_labels(head, x, n, width), Some(scm_models::probs(&scores, head.intercept.len() == 1))))
        }
        Head::Svc(head) => head.predict_with_probabilities(x, width).map_err(model),
        Head::Gbdt(head, _) => {
            let proba = gbdt_probabilities(head, x, width)?;
            Ok((probability_labels(&proba), Some(proba)))
        }
        Head::Mlp(head) => {
            let proba = mlp_probabilities(head, x, width)?;
            Ok((probability_labels(&proba), Some(proba)))
        }
        Head::Rf(head) => {
            let proba = rf_probabilities(head, x)?;
            Ok((probability_labels(&proba), Some(proba)))
        }
        Head::Knn(head) => {
            let (pred, proba) = knn_prediction(head, x, n, width)?;
            Ok((pred, Some(proba)))
        }
        Head::Prototype(head) => Ok((predict_prototype(head, x, n, width)?, Some(prototype_probabilities(head, x, n, width)?))),
        _ => Ok((predict_head(head, x, n, width)?, None)),
    }
}

fn logreg_probabilities(head: &LinearHead, x: &[f64], n: usize, width: usize) -> Vec<Vec<f64>> {
    (0..n)
        .map(|row| {
            let mut logits: Vec<_> = head.intercept.iter().enumerate().map(|(c, &bias)| dot(x, row, width, &head.coef, c, bias)).collect();
            if logits.len() == 1 {
                logits.insert(0, 0.0);
            }
            scm_models::softmax(&logits)
        })
        .collect()
}

fn linear_scores(head: &LinearHead, x: &[f64], n: usize, width: usize) -> Vec<Vec<f64>> {
    (0..n)
        .map(|row| head.intercept.iter().enumerate().map(|(class, &bias)| dot(x, row, width, &head.coef, class, bias)).collect())
        .collect()
}

fn continuous_metrics(head: &Head, data: &Dataset, rows: &[usize], x: &[f64], width: usize, task: Task) -> Result<std::collections::BTreeMap<String, f64>> {
    let Some(y) = data.labels.values() else {
        return Err(invalid("regression needs numeric targets"));
    };
    let truth: Vec<_> = rows.iter().map(|&row| y[row]).collect();
    let pred = predict_continuous(head, x, rows.len(), width)?;
    match task {
        Task::AnomalyDetection => scm_eval::anomaly_metrics(&pred, &truth, 0.5, 10),
        Task::Similarity => scm_eval::similarity_metrics(&pred, &truth),
        task if task.is_ranking() => {
            let queries = data.labels.queries().ok_or_else(|| invalid("ranking task requires one query id per row"))?;
            let ids: Vec<_> = rows.iter().map(|&row| queries[row].as_str()).collect();
            scm_eval::ranking_metrics(&pred, &truth, &ids, 10)
        }
        _ => scm_eval::regression_metrics(&truth, &pred, task == Task::Regression),
    }
}

fn rf_probabilities(head: &RandomForestHead, x: &[f64]) -> Result<Vec<Vec<f64>>> {
    head.predict(x).map_err(model)?.probabilities.ok_or_else(|| invalid("classification needs a classification head"))
}

fn gbdt_probabilities(head: &GbdtHead, x: &[f64], width: usize) -> Result<Vec<Vec<f64>>> {
    head.predict(x, width)
        .map_err(model)?
        .probabilities
        .ok_or_else(|| invalid("classification needs a classification head"))
}

fn mlp_probabilities(head: &MlpHead, x: &[f64], width: usize) -> Result<Vec<Vec<f64>>> {
    head.predict(x, width)
        .map_err(model)?
        .probabilities
        .ok_or_else(|| invalid("classification needs a classification head"))
}

fn probability_labels(probabilities: &[Vec<f64>]) -> Vec<i32> {
    probabilities.iter().map(|row| argmax(row) as i32).collect()
}

fn predict_head(head: &Head, x: &[f64], n: usize, width: usize) -> Result<Vec<i32>> {
    match head {
        Head::Linear(head) if head.label_thresholds.is_some() => Err(invalid("single class prediction is undefined for multilabel heads")),
        Head::Linear(head) => Ok(predict_labels(head, x, n, width)),
        Head::Svc(head) => head.predict(x, width).map_err(model),
        Head::Svr(_) => Err(invalid("classification needs a classification head")),
        Head::Knn(head) => predict_knn(head, x, n, width),
        Head::Gbdt(head, _) => Ok(probability_labels(&gbdt_probabilities(head, x, width)?)),
        Head::Mlp(head) => Ok(probability_labels(&mlp_probabilities(head, x, width)?)),
        Head::Rf(head) => Ok(probability_labels(&rf_probabilities(head, x)?)),
        Head::Prototype(head) => predict_prototype(head, x, n, width),
    }
}

fn predict_continuous(head: &Head, x: &[f64], n: usize, width: usize) -> Result<Vec<f64>> {
    match head {
        Head::Linear(head) if head.regression => Ok(predict_values(head, x, n, width)),
        Head::Svr(head) => head.predict(x, width).map_err(model),
        Head::Gbdt(head, _) => Ok(head.predict(x, width).map_err(model)?.scores.into_iter().flatten().collect()),
        Head::Mlp(head) => Ok(head.predict(x, width).map_err(model)?.scores.into_iter().flatten().collect()),
        Head::Rf(head) => Ok(head.predict(x).map_err(model)?.scores.into_iter().flatten().collect()),
        _ => Err(invalid("regression needs a regression head")),
    }
}

fn predict_labels(head: &LinearHead, x: &[f64], n: usize, width: usize) -> Vec<i32> {
    (0..n)
        .map(|row| {
            let n_class = head.intercept.len();
            if n_class == 1 {
                return i32::from(dot(x, row, width, &head.coef, 0, head.intercept[0]) > 0.0);
            }
            let mut best_at = 0usize;
            let mut best = f64::NEG_INFINITY;
            for class in 0..n_class {
                let score = dot(x, row, width, &head.coef, class, head.intercept[class]);
                if class == 0 || score > best {
                    best = score;
                    best_at = class;
                }
            }
            best_at as i32
        })
        .collect()
}

fn predict_values(head: &LinearHead, x: &[f64], n: usize, width: usize) -> Vec<f64> {
    (0..n).map(|row| dot(x, row, width, &head.coef, 0, head.intercept[0])).collect()
}

/// Brute-force kNN. Ties keep the lower reference index, then the lower class index.
fn predict_knn(head: &KnnHead, x: &[f64], n: usize, width: usize) -> Result<Vec<i32>> {
    Ok(knn_prediction(head, x, n, width)?.0)
}

/// Labels plus neighbor vote fractions. Fractions sum to 1 and follow class order.
fn knn_prediction(head: &KnnHead, x: &[f64], n: usize, width: usize) -> Result<(Vec<i32>, Vec<Vec<f64>>)> {
    if width != head.width || head.n_train == 0 || head.reference.len() != head.n_train * width || head.targets.len() != head.n_train {
        return Err(invalid("knn head shape mismatch"));
    }
    let manhattan = manhattan(&head.metric, head.p)?;
    let k = head.n_neighbors.min(head.n_train);
    if k == 0 {
        return Err(invalid("n_neighbors must be at least 1"));
    }
    let mut labels = Vec::with_capacity(n);
    let mut probabilities = Vec::with_capacity(n);
    for row in 0..n {
        let features = &x[row * width..(row + 1) * width];
        let dist = knn_distances(features, &head.reference, width, manhattan);
        let mut order: Vec<usize> = (0..dist.len()).collect();
        order.sort_by(|&a, &b| dist[a].total_cmp(&dist[b]).then(a.cmp(&b)));
        order.truncate(k);
        let picked: Vec<f64> = order.iter().map(|&index| dist[index]).collect();
        let weights = neighbor_weights(&picked, &head.weights)?;
        let mut totals = vec![0.0; head.classes.len()];
        for (slot, weight) in order.iter().zip(&weights) {
            let class = head.targets[*slot];
            if class < 0 || class as usize >= totals.len() {
                return Err(invalid("knn target is outside the class list"));
            }
            totals[class as usize] += weight;
        }
        let sum = totals.iter().sum::<f64>();
        if sum == 0.0 {
            return Err(invalid("knn weights sum to zero"));
        }
        labels.push(argmax(&totals) as i32);
        probabilities.push(totals.iter().map(|value| value / sum).collect());
    }
    Ok((labels, probabilities))
}

fn manhattan(metric: &str, power: f64) -> Result<bool> {
    if metric == "euclidean" || (metric == "minkowski" && power == 2.0) {
        Ok(false)
    } else if metric == "manhattan" || (metric == "minkowski" && power == 1.0) {
        Ok(true)
    } else {
        Err(invalid(&format!("unsupported knn metric {metric:?}")))
    }
}

fn knn_distances(row: &[f64], reference: &[f64], width: usize, manhattan: bool) -> Vec<f64> {
    reference
        .chunks(width)
        .map(|other| {
            if manhattan {
                row.iter().zip(other).map(|(a, b)| (a - b).abs()).sum()
            } else {
                row.iter().zip(other).map(|(a, b)| (a - b) * (a - b)).sum::<f64>().sqrt()
            }
        })
        .collect()
}

fn neighbor_weights(dist: &[f64], kind: &str) -> Result<Vec<f64>> {
    if kind == "uniform" {
        return Ok(vec![1.0; dist.len()]);
    }
    if kind != "distance" {
        return Err(invalid(&format!("unsupported knn weights {kind:?}")));
    }
    if dist.iter().any(|value| *value == 0.0) {
        return Ok(dist.iter().map(|value| if *value == 0.0 { 1.0 } else { 0.0 }).collect());
    }
    Ok(dist.iter().map(|value| 1.0 / value).collect())
}

fn argmax(row: &[f64]) -> usize {
    (1..row.len()).fold(0, |best, index| if row[index] > row[best] { index } else { best })
}

/// Uniform priors use raw squared Euclidean distance. Other priors add `2 ln prior`.
fn predict_prototype(head: &PrototypeHead, x: &[f64], n: usize, width: usize) -> Result<Vec<i32>> {
    if width != head.width || head.centroids.len() != head.classes.len() * width || head.present.len() != head.classes.len() || !head.present.iter().any(|flag| *flag == 1) {
        return Err(invalid("prototype head shape mismatch"));
    }
    let active: Vec<usize> = head.present.iter().enumerate().filter(|(_, flag)| **flag == 1).map(|(index, _)| index).collect();
    let scale = 1.0 / active.len() as f64;
    let uniform = active.iter().all(|&class| isclose(f64::from(head.class_prior[class]), scale));
    Ok((0..n)
        .map(|row| {
            let features = &x[row * width..(row + 1) * width];
            if uniform {
                let mut best = active[0];
                let mut best_d = raw_sq(features, head, best);
                for class in active.iter().skip(1).copied() {
                    let distance = raw_sq(features, head, class);
                    if distance < best_d {
                        best = class;
                        best_d = distance;
                    }
                }
                best as i32
            } else {
                argmax_finite(&proto_scores(head, features)) as i32
            }
        })
        .collect())
}

fn raw_sq(row: &[f64], head: &PrototypeHead, class: usize) -> f64 {
    let start = class * head.width;
    row.iter().zip(&head.centroids[start..start + head.width]).map(|(a, b)| (a - f64::from(*b)) * (a - f64::from(*b))).sum()
}

fn prototype_probabilities(head: &PrototypeHead, x: &[f64], n: usize, width: usize) -> Result<Vec<Vec<f64>>> {
    let _ = predict_prototype(head, x, n, width)?;
    Ok((0..n).map(|row| scm_models::softmax(&proto_scores(head, &x[row * width..(row + 1) * width]))).collect())
}

fn proto_scores(head: &PrototypeHead, row: &[f64]) -> Vec<f64> {
    (0..head.classes.len())
        .map(|class| {
            if head.present[class] != 1 {
                return f64::NEG_INFINITY;
            }
            let mut distance = 0.0;
            for (j, value) in row.iter().enumerate() {
                let std = f64::from(head.std[j]);
                let denom = if std == 0.0 { 1.0 } else { std };
                let delta = value / denom - f64::from(head.centroids[class * head.width + j]) / denom;
                distance += delta * delta;
            }
            let prior = f64::from(head.class_prior[class]);
            -distance + if prior > 0.0 { 2.0 * prior.ln() } else { 0.0 }
        })
        .collect()
}

fn argmax_finite(row: &[f64]) -> usize {
    let at = |index: usize| if row[index].is_finite() { row[index] } else { -1.0e300 };
    (1..row.len()).fold(0, |best, index| if at(index) > at(best) { index } else { best })
}

fn isclose(left: f64, right: f64) -> bool {
    (left - right).abs() <= 1e-8 + 1e-5 * right.abs()
}

fn dot(x: &[f64], row: usize, width: usize, coef: &[f32], coef_row: usize, intercept: f32) -> f64 {
    let mut score = f64::from(intercept);
    for j in 0..width {
        score += x[row * width + j] * f64::from(coef[coef_row * width + j]);
    }
    score
}

fn gather(x: &[f64], width: usize, rows: &[usize]) -> Vec<f64> {
    rows.iter().flat_map(|&row| x[row * width..(row + 1) * width].iter().copied()).collect()
}

fn trial_id(index: usize) -> String {
    format!("t-{index:04}")
}

fn trial_config(spec: &Spec, ops: &[FeatureOp], encoder: &EncoderFeatureRef) -> TrialConfig {
    let (family, params) = match spec {
        Spec::LinearSvc(c) => (ModelFamily::LinearSvc, one_param("C", serde_json::json!(c))),
        Spec::LinearSvr(c) => (ModelFamily::LinearSvr, one_param("C", serde_json::json!(c))),
        Spec::Svc(c, kernel) | Spec::Svr(c, kernel) => (
            if matches!(spec, Spec::Svc(..)) { ModelFamily::Svc } else { ModelFamily::Svr },
            std::collections::HashMap::from([("C".into(), serde_json::json!(c)), ("kernel".into(), serde_json::json!(kernel.name()))]),
        ),
        Spec::AppBaselineSvc => (
            ModelFamily::Svc,
            std::collections::HashMap::from([("C".into(), serde_json::json!(APP_BASELINE_SVC_C)), ("probability".into(), serde_json::json!(true))]),
        ),
        Spec::Lightgbm(trees, leaves, minimum, _) => (
            ModelFamily::Lightgbm,
            HashMap::from([
                ("n_estimators".into(), serde_json::json!(trees)),
                ("num_leaves".into(), serde_json::json!(leaves)),
                ("min_child_samples".into(), serde_json::json!(minimum)),
            ]),
        ),
        Spec::Mlp(hidden, depth, epochs, _) => {
            let mut params = HashMap::from([("hidden".into(), serde_json::json!(hidden)), ("epochs".into(), serde_json::json!(epochs))]);
            if *depth != 1 {
                params.insert("hidden_layers".into(), serde_json::json!(depth));
            }
            (ModelFamily::Mlp, params)
        }
        Spec::Rf(trees, depth, _) | Spec::Xgboost(trees, depth, _) => (
            if matches!(spec, Spec::Rf(..)) { ModelFamily::Rf } else { ModelFamily::Xgboost },
            std::collections::HashMap::from([("n_estimators".into(), serde_json::json!(trees)), ("max_depth".into(), serde_json::json!(depth))]),
        ),
        Spec::Logreg(c) => (ModelFamily::Logreg, one_param("C", serde_json::json!(c))),
        Spec::Ridge(alpha) => (ModelFamily::Ridge, one_param("alpha", serde_json::json!(alpha))),
        Spec::Knn(k) => (ModelFamily::Knn, one_param("n_neighbors", serde_json::json!(k))),
        Spec::Prototype(metric) => (ModelFamily::Prototype, one_param("metric", serde_json::json!(metric))),
    };
    TrialConfig {
        features: FeatureConfig {
            encoders: vec![encoder.clone()],
            fusion: FusionMethod::None,
            ops: ops.to_vec(),
        },
        family,
        backend: TrainerBackend::Rust,
        params,
    }
}

fn trial_digest(config: &TrialConfig) -> Result<String> {
    scm_core::config_hash(&serde_json::to_value(config)?).map_err(|err| invalid(&err.to_string()))
}

fn trial_result(splits: &str, trial: &Ran, trial_config: TrialConfig, digest: String, seed: u64) -> Result<TrialResult> {
    let mut parsed = serde_json::json!({
        "schema_version": 1,
        "trial_id": trial_id(trial.index),
        "status": trial.error.as_ref().map_or(&TrialStatus::Ok, |(status, _)| status),
        "config": trial_config,
        "config_hash": digest,
        "seed": seed,
        "cv": CvInfo { splits: splits.to_string(), version: None },
        "runtime": "rust",
    });
    if let Some(seconds) = trial.fit_seconds {
        parsed["fit_seconds"] = serde_json::json!(seconds);
    }
    if let Some((_, error)) = &trial.error {
        parsed["error"] = serde_json::Value::String(error.clone());
    } else {
        if let Some(metrics) = &trial.holdout_metrics {
            parsed["holdout_metrics"] = serde_json::to_value(metrics)?;
        }
        let mut means = BTreeMap::new();
        let mut stds = BTreeMap::new();
        let mut counts = BTreeMap::new();
        for (key, values) in &trial.metrics {
            let average = mean(values);
            let variance = values.iter().map(|value| (value - average).powi(2)).sum::<f64>() / values.len() as f64;
            means.insert(key, average);
            stds.insert(key, variance.sqrt());
            counts.insert(key, values.len());
        }
        parsed["cv_metrics"] = serde_json::to_value(means)?;
        parsed["cv_metrics_std"] = serde_json::to_value(stds)?;
        parsed["cv_metrics_n_folds"] = serde_json::to_value(counts)?;
    }
    Ok(serde_json::from_value(parsed)?)
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

fn one_param(key: &str, value: serde_json::Value) -> HashMap<String, serde_json::Value> {
    HashMap::from([(key.to_string(), value)])
}

fn summary(config: &SweepConfig, data: &Dataset, n: usize, trials: &[TrialResult], best_id: &str, (metric, splits): (&str, &str)) -> Result<SweepSummary> {
    let weight = metric_weight(metric);
    let task_type = config.task.name();
    let target = if config.task == Task::Segmentation { "mask" } else { "label" };
    let classes = match &data.labels {
        Labels::Class { names, .. } | Labels::Multilabel { names, .. } => format!(",\"classes\":{}", serde_json::to_string(names)?),
        _ => String::new(),
    };
    let max_trials = config.max_trials.map(|max| max.to_string()).unwrap_or_else(|| "null".into());
    let max_minutes = config.max_minutes.map(|max| max.to_string()).unwrap_or_else(|| "null".into());
    let n_train = u32::try_from(n).map_err(|_| invalid("too many rows"))?;
    let ok = trials.iter().filter(|trial| trial.status == TrialStatus::Ok).count();
    let failed = trials.iter().filter(|trial| trial.status == TrialStatus::Failed).count();
    let pruned = trials.iter().filter(|trial| trial.status == TrialStatus::Pruned).count();
    let text = format!(
        r#"{{"schema_version":1,"sweep_id":"sweep","started_at":"1970-01-01T00:00:00Z","finished_at":"1970-01-01T00:00:00Z","dataset":{{"name":"memory","version":"0","n_train":{n_train},"n_val":null,"split":null}},"task":{{"type":"{task_type}","target":"{target}"{classes},"query_column":null,"relevance_column":null,"left_column":null,"right_column":null,"primary_metric":"{metric}"}},"search":{{"backend":"grid","seed":{seed},"cv":{{"splits":"{splits}","version":null}},"budget":{{"max_trials":{max_trials},"max_minutes":{max_minutes}}}}},"objectives":{{"{metric}":{weight}}},"hardware":{{"profile":"local","executor":"local"}},"n_trials":{{"ok":{ok},"failed":{failed},"pruned":{pruned}}},"best_trial_id":"{best_id}","pareto_trial_ids":["{best_id}"],"trials_file":"trials.jsonl"}}"#,
        seed = config.seed,
    );
    Ok(serde_json::from_str(&text)?)
}

fn metric_name(config: &SweepConfig) -> Result<&'static str> {
    config.metric.map_or_else(|| primary(config.task), Ok)
}

fn split_name(task: Task) -> &'static str {
    match task {
        Task::Classification | Task::AnomalyDetection => "stratified",
        Task::Reranking | Task::RelevanceScoring => "query_grouped",
        _ => "kfold",
    }
}

fn invalid(message: &str) -> Error {
    Error::InvalidInput(message.to_string())
}

/// NumPy 2 `Generator`: SeedSequence into PCG64, then masked `random_interval`.
struct NumpyRng {
    state: u128,
    inc: u128,
    has32: bool,
    buf32: u32,
}

impl NumpyRng {
    fn new(seed: u64) -> Self {
        let (state, inc) = pcg_seed(seed);
        Self { state, inc, has32: false, buf32: 0 }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_mul(PCG_MUL).wrapping_add(self.inc);
        let high = (self.state >> 64) as u64;
        (high ^ self.state as u64).rotate_right((high >> 58) as u32)
    }

    fn next_u32(&mut self) -> u32 {
        if self.has32 {
            self.has32 = false;
            return self.buf32;
        }
        let bits = self.next_u64();
        self.has32 = true;
        self.buf32 = (bits >> 32) as u32;
        bits as u32
    }

    fn interval(&mut self, max: u64) -> u64 {
        if max == 0 {
            return 0;
        }
        let mut mask = max;
        mask |= mask >> 1;
        mask |= mask >> 2;
        mask |= mask >> 4;
        mask |= mask >> 8;
        mask |= mask >> 16;
        mask |= mask >> 32;
        loop {
            let value = if max <= 0xffff_ffff { u64::from(self.next_u32()) & mask } else { self.next_u64() & mask };
            if value <= max {
                return value;
            }
        }
    }

    fn shuffle(&mut self, items: &mut [usize]) {
        for i in (1..items.len()).rev() {
            items.swap(i, self.interval(i as u64) as usize);
        }
    }
}

fn hashmix(mut value: u32, hash: &mut u32) -> u32 {
    value ^= *hash;
    *hash = hash.wrapping_mul(MULT_A);
    value = value.wrapping_mul(*hash);
    value ^ (value >> 16)
}

fn mix(x: u32, y: u32) -> u32 {
    let result = MIX_L.wrapping_mul(x).wrapping_sub(MIX_R.wrapping_mul(y));
    result ^ (result >> 16)
}

fn mix_pool(entropy: &[u32]) -> [u32; 4] {
    let mut mixer = [0u32; 4];
    let mut hash = INIT_A;
    for (i, slot) in mixer.iter_mut().enumerate() {
        *slot = hashmix(entropy.get(i).copied().unwrap_or(0), &mut hash);
    }
    for src in 0..4 {
        for dst in 0..4 {
            if src != dst {
                let mixed = hashmix(mixer[src], &mut hash);
                mixer[dst] = mix(mixer[dst], mixed);
            }
        }
    }
    for &word in entropy.iter().skip(4) {
        for slot in &mut mixer {
            *slot = mix(*slot, hashmix(word, &mut hash));
        }
    }
    mixer
}

fn pcg_seed(seed: u64) -> (u128, u128) {
    let mut rest = seed;
    let mut entropy = Vec::new();
    if seed == 0 {
        entropy.push(0);
    }
    while rest > 0 {
        entropy.push(rest as u32);
        rest >>= 32;
    }
    let pool = mix_pool(&entropy);
    let mut hash = INIT_B;
    let mut words = [0u32; 8];
    for (i, slot) in words.iter_mut().enumerate() {
        let mut data = pool[i % 4] ^ hash;
        hash = hash.wrapping_mul(MULT_B);
        data = data.wrapping_mul(hash);
        *slot = data ^ (data >> 16);
    }
    let pack = |lo, hi| u128::from(u64::from(lo) | (u64::from(hi) << 32));
    let init = (pack(words[0], words[1]) << 64) | pack(words[2], words[3]);
    let seq = (pack(words[4], words[5]) << 64) | pack(words[6], words[7]);
    let inc = (seq << 1) | 1;
    let mut state = inc;
    state = state.wrapping_add(init).wrapping_mul(PCG_MUL).wrapping_add(inc);
    (state, inc)
}

fn stratified_folds(labels: &[i32], n_splits: usize, seed: u64) -> Result<Vec<(Vec<usize>, Vec<usize>)>> {
    if n_splits < 2 {
        return Err(invalid("n_splits must be an int >= 2"));
    }
    if labels.is_empty() {
        return Err(invalid("labels must be a non-empty 1-d sequence"));
    }
    if n_splits > labels.len() {
        return Err(invalid("stratified CV needs at least one row of each class per fold"));
    }
    let mut order: Vec<usize> = (0..labels.len()).collect();
    order.sort_by(|&left, &right| labels[left].cmp(&labels[right]));
    let mut rng = NumpyRng::new(seed);
    let mut buckets = vec![Vec::new(); n_splits];
    let mut start = 0;
    while start < order.len() {
        let mut stop = start + 1;
        while stop < order.len() && labels[order[stop]] == labels[order[start]] {
            stop += 1;
        }
        let mut rows = order[start..stop].to_vec();
        if rows.len() < n_splits {
            return Err(invalid("stratified CV needs at least one row of each class per fold"));
        }
        rng.shuffle(&mut rows);
        for (offset, row) in rows.iter().enumerate() {
            buckets[offset % n_splits].push(*row);
        }
        start = stop;
    }
    Ok(folds_from_buckets(&buckets))
}

fn k_folds(n_rows: usize, n_splits: usize) -> Result<Vec<(Vec<usize>, Vec<usize>)>> {
    if n_splits < 2 {
        return Err(invalid("n_splits must be an int >= 2"));
    }
    if n_rows < n_splits {
        return Err(invalid("k-fold needs at least one row per fold"));
    }
    let mut buckets = vec![Vec::new(); n_splits];
    for row in 0..n_rows {
        buckets[row % n_splits].push(row);
    }
    Ok(folds_from_buckets(&buckets))
}

fn folds_from_buckets(buckets: &[Vec<usize>]) -> Vec<(Vec<usize>, Vec<usize>)> {
    (0..buckets.len())
        .map(|held| {
            let train = buckets.iter().enumerate().filter(|(fold, _)| *fold != held).flat_map(|(_, rows)| rows.clone()).collect();
            (train, buckets[held].clone())
        })
        .collect()
}

#[cfg(test)]
mod budget_tests {
    use super::*;

    #[test]
    fn svc_kernel_limit_uses_the_largest_class_pair_across_folds() {
        let labels = Labels::Class {
            y: [vec![2; 3621], vec![0; 3620], vec![1; 3000]].concat(),
            names: vec!["a".into(), "b".into(), "c".into()],
        };
        // The longer fold fits exactly. The shorter one has an extra row in class 2.
        let fits: Vec<_> = (1..10_241).collect();
        let oversized: Vec<_> = (0..7242).collect();
        assert_eq!(oversized_svc_pair(&labels, [fits.as_slice()].into_iter()), None);
        assert_eq!(oversized_svc_pair(&labels, [fits.as_slice(), &oversized].into_iter()), Some(7241));
    }

    #[test]
    fn rf_trial_uses_sweep_memory_cap() {
        let data = Dataset {
            x: vec![0., 1., 2., 3.],
            width: 1,
            labels: Labels::Value(vec![0., 1., 2., 3.]),
        };
        let config = SweepConfig {
            task: Task::Regression,
            families: vec![
                Family::Rf {
                    n_estimators: vec![100_000],
                    max_depth: vec![3],
                },
                Family::Ridge { alpha: vec![1.] },
            ],
            n_splits: 2,
            max_trials: None,
            time_budget: None,
            max_minutes: None,
            seed: 42,
            folds: None,
            metric: None,
        };
        let mut sweeper = Sweeper::new(config);
        sweeper.max_memory_mb = Some(1);
        let result = sweeper.fit(&data).unwrap();
        assert_eq!(result.trials[0].status, TrialStatus::Failed);
        assert!(result.trials[0].error.as_deref().unwrap().contains("exceeds cap 1048576 bytes"));
        assert_eq!(result.summary.as_ref().unwrap().best_trial_id, "t-0001");
    }

    #[test]
    fn mlp_and_boosting_single_class_fold_is_a_trial_error() {
        // Python's sweep raises SINGLE_CLASS_FOLD before any trainer runs; run_trial
        // turns this error into a Failed trial instead of aborting the sweep.
        let data = Dataset {
            x: vec![0., 1., 2., 3.],
            width: 1,
            labels: Labels::Class {
                y: vec![0, 0, 1, 1],
                names: vec!["a".into(), "b".into()],
            },
        };
        let folds = [(vec![0, 1], vec![2, 3])];
        let mut cache = FeatureCache {
            full_metrics: false,
            ops: &[],
            token: String::new(),
            fitted: HashMap::new(),
        };
        for spec in [Spec::Mlp(4, 1, 20, None), Spec::Lightgbm(4, 4, 1, None), Spec::Xgboost(4, 3, None)] {
            let scoring = Scoring {
                task: Task::Classification,
                metric: "accuracy",
                class_indices: None,
                threshold_target: None,
            };
            let trial = run_trial(&data, &spec, (0, 0), &folds, scoring, &mut cache, (&[0, 1, 2, 3], None));
            let (_, error) = trial.error.unwrap();
            assert!(error.contains("single-class training fold"), "{error}");
            assert!(fit_rows(&spec, &data, &[0, 1, 2, 3], None, 0).is_ok());
        }
    }

    #[test]
    fn mlp_depth_grid_ranks_sizes_and_refits_the_winner() {
        let rows = [[-1., -1.], [1., -1.], [-1., 1.], [1., 1.]];
        let data = Dataset {
            x: rows.as_flattened().repeat(4),
            width: 2,
            labels: Labels::Class {
                y: [0, 1, 1, 0].repeat(4),
                names: vec!["a".into(), "b".into()],
            },
        };
        let config = SweepConfig {
            families: vec![Family::Mlp {
                hidden: vec![8],
                hidden_layers: vec![1, 2, 3],
                epochs: vec![20],
            }],
            seed: 1,
            ..probability_config(Some("accuracy"))
        };
        let result = Sweeper::new(config).with_full_metrics().fit(&data).unwrap();
        assert_eq!(result.leaderboard.len(), 3);
        assert!(result.leaderboard.windows(2).all(|rows| rows[0].score >= rows[1].score));
        for row in &result.leaderboard {
            let trial = &result.trials[row.trial_index];
            assert_eq!(row.params, trial.config.params);
            assert_eq!(row.params.get("hidden_layers").and_then(|v| v.as_u64()), [None, Some(2), Some(3)][row.trial_index]);
            assert_eq!(trial.head_bytes, Some([872, 1704, 2544][row.trial_index]));
        }

        let winner = &result.leaderboard[0];
        assert!(winner.trial_index > 0, "{:?}", result.leaderboard);
        let best = result.best.as_ref().unwrap();
        let dir = std::env::temp_dir().join(format!("scm-depth-winner-{}", std::process::id()));
        let stamp = scm_models::ArtifactStamp {
            created_at: "2026-01-15T12:00:00Z".into(),
            fingerprint: "ab".repeat(32),
            dataset: "depth".into(),
            version: format!("sha256:{}", "cd".repeat(32)),
        };
        write_head(&dir, best, &stamp, None, None, None).unwrap();
        let model = scm_models::Model::load(&dir).unwrap();
        let saved = model.predict((&rows).into()).unwrap();
        let Head::Mlp(best) = best else { unreachable!() };
        assert_eq!(saved, best.predict(rows.as_flattened(), 2).unwrap());
        let mut config = model.manifest.head;
        assert_eq!(config.params["hidden_layers"], winner.params["hidden_layers"]);
        let sample = class_sample(&data, &(0..16).collect::<Vec<_>>(), data.x.clone(), 2).unwrap();
        let seed = result.trials[winner.trial_index].seed;
        let Head::Mlp(refit) = learning_curve::Refit::new(&config).unwrap().fit(&sample, seed, 0).unwrap() else {
            unreachable!()
        };
        assert_eq!(saved, refit.predict(rows.as_flattened(), 2).unwrap());
        for (key, bad) in [
            ("hidden_layers", serde_json::json!(0)),
            ("hidden_layers", serde_json::json!(1.5)),
            ("activations", serde_json::json!(["relu"])),
        ] {
            let original = config.params.insert(key.into(), bad).unwrap();
            assert!(learning_curve::Refit::new(&config).is_err());
            config.params.insert(key.into(), original);
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn mlp_trial_and_refit_use_sweep_memory_cap() {
        let data = Dataset {
            x: vec![0., 1., 2., 3.],
            width: 1,
            labels: Labels::Value(vec![0., 1., 2., 3.]),
        };
        let config = SweepConfig {
            task: Task::Regression,
            families: vec![
                Family::Mlp {
                    hidden: vec![100_000],
                    hidden_layers: vec![1],
                    epochs: vec![20],
                },
                Family::Ridge { alpha: vec![1.] },
            ],
            n_splits: 2,
            max_trials: None,
            time_budget: None,
            max_minutes: None,
            seed: 42,
            folds: None,
            metric: None,
        };
        let mut sweeper = Sweeper::new(config);
        sweeper.max_memory_mb = Some(1);
        let folds = sweeper.fit(&data).unwrap();
        assert_eq!(folds.trials[0].status, TrialStatus::Failed);
        assert!(folds.trials[0].error.as_deref().unwrap().contains("exceeds cap 1048576 bytes"));
        assert_eq!(folds.summary.as_ref().unwrap().best_trial_id, "t-0001");

        // This grid point fits within 1 MiB on each fold but exceeds it at refit.
        sweeper.config.families[0] = Family::Mlp {
            hidden: vec![12_000],
            hidden_layers: vec![1],
            epochs: vec![1],
        };
        let mut sweeper = sweeper.with_full_metrics();
        let refit = sweeper.fit(&data).unwrap();
        assert_eq!(refit.trials[0].status, TrialStatus::Failed);
        let error = refit.trials[0].error.as_deref().unwrap();
        assert!(error.starts_with("refit failed:") && error.contains("exceeds cap 1048576 bytes"), "{error}");
        assert_eq!(refit.summary.as_ref().unwrap().best_trial_id, "t-0001");

        sweeper.config.families = vec![Family::Mlp {
            hidden: vec![512],
            hidden_layers: vec![1, 2],
            epochs: vec![1],
        }];
        let capped = sweeper.fit(&data).unwrap();
        assert_eq!(capped.trials[0].status, TrialStatus::Ok);
        assert_eq!(capped.trials[1].status, TrialStatus::Failed);
        assert!(capped.trials[1].error.as_deref().unwrap().contains("exceeds cap 1048576 bytes"));
    }

    #[test]
    fn lightgbm_trial_and_refit_use_sweep_memory_cap() {
        let x: Vec<_> = (0..10_000).map(f64::from).collect();
        let data = Dataset {
            labels: Labels::Value(x.clone()),
            x,
            width: 1,
        };
        let config = SweepConfig {
            task: Task::Regression,
            families: vec![
                Family::Lightgbm {
                    n_estimators: vec![4],
                    num_leaves: vec![100],
                    min_child_samples: vec![1],
                },
                Family::Ridge { alpha: vec![1.] },
            ],
            n_splits: 2,
            max_trials: None,
            time_budget: None,
            max_minutes: None,
            seed: 42,
            folds: None,
            metric: None,
        };
        let mut sweeper = Sweeper::new(config);
        sweeper.max_memory_mb = Some(1);
        let folds = sweeper.fit(&data).unwrap();
        assert_eq!(folds.trials[0].status, TrialStatus::Failed);
        let error = folds.trials[0].error.as_deref().unwrap();
        assert!(error.contains("gbdt training memory estimate") && error.contains("exceeds cap 1048576 bytes"), "{error}");
        assert_eq!(folds.summary.as_ref().unwrap().best_trial_id, "t-0001");

        // The default grid point fits each fold but exceeds the cap at refit.
        sweeper.config.families[0] = Family::default_grid("lightgbm").unwrap();
        let refit = sweeper.with_full_metrics().fit(&data).unwrap();
        assert_eq!(refit.trials[0].status, TrialStatus::Failed);
        let error = refit.trials[0].error.as_deref().unwrap();
        assert!(
            error.contains("refit failed:") && error.contains("gbdt training memory estimate") && error.contains("exceeds cap 1048576 bytes"),
            "{error}"
        );
        assert_eq!(refit.summary.as_ref().unwrap().best_trial_id, "t-0001");
    }

    #[test]
    fn xgboost_trial_and_refit_use_sweep_memory_cap() {
        let x: Vec<_> = (0..10_000).map(f64::from).collect();
        let data = Dataset {
            labels: Labels::Value(x.clone()),
            x,
            width: 1,
        };
        let config = SweepConfig {
            task: Task::Regression,
            families: vec![
                Family::Xgboost {
                    n_estimators: vec![4],
                    max_depth: vec![12],
                },
                Family::Ridge { alpha: vec![1.] },
            ],
            n_splits: 2,
            max_trials: None,
            time_budget: None,
            max_minutes: None,
            seed: 42,
            folds: None,
            metric: None,
        };
        let mut sweeper = Sweeper::new(config);
        sweeper.max_memory_mb = Some(1);
        let folds = sweeper.fit(&data).unwrap();
        assert_eq!(folds.trials[0].status, TrialStatus::Failed);
        let error = folds.trials[0].error.as_deref().unwrap();
        assert!(error.contains("xgboost training memory estimate") && error.contains("exceeds cap 1048576 bytes"), "{error}");
        assert_eq!(folds.summary.as_ref().unwrap().best_trial_id, "t-0001");

        // The default grid point fits each fold but exceeds the cap at refit.
        sweeper.config.families[0] = Family::default_grid("xgboost").unwrap();
        let refit = sweeper.with_full_metrics().fit(&data).unwrap();
        assert_eq!(refit.trials[0].status, TrialStatus::Failed);
        let error = refit.trials[0].error.as_deref().unwrap();
        assert!(
            error.contains("refit failed:") && error.contains("xgboost training memory estimate") && error.contains("exceeds cap 1048576 bytes"),
            "{error}"
        );
        assert_eq!(refit.summary.as_ref().unwrap().best_trial_id, "t-0001");
    }

    #[test]
    fn deadline_is_checked_only_before_planned_trials() {
        let data = Dataset {
            x: vec![0., 1., 2., 3., 4., 5.],
            width: 1,
            labels: Labels::Value(vec![0., 1., 2., 3., 4., 5.]),
        };
        let start = Instant::now();
        for (cap, seconds, minutes, elapsed, reason, calls) in [
            (1, Some(1), None, 1, "max_trials", 2),
            (2, Some(1), None, 1, "time_budget", 3),
            (2, None, Some(1), 60, "max_minutes", 3),
            (2, Some(90), Some(1), 90, "max_minutes", 3),
            (2, Some(60), Some(1), 60, "time_budget", 3),
            (2, Some(5), Some(1), 60, "time_budget", 3),
        ] {
            let sweeper = Sweeper::new(SweepConfig {
                task: Task::Regression,
                families: vec![Family::Ridge { alpha: vec![1., 10., 100.] }],
                n_splits: 2,
                max_trials: Some(cap),
                time_budget: seconds.map(Duration::from_secs),
                max_minutes: minutes,
                seed: 42,
                folds: None,
                metric: None,
            });
            let ticks = std::cell::Cell::new(0);
            let result = sweeper
                .fit_refitting(
                    &data,
                    (None, None),
                    None,
                    || {
                        let tick = ticks.get();
                        ticks.set(tick + 1);
                        start + Duration::from_secs(if tick >= 2 { elapsed } else { 0 })
                    },
                    || false,
                    |_, _, _| Ok(()),
                )
                .unwrap();
            let FitOutcome::Complete(result) = result else { panic!("unexpected cancellation") };
            assert_eq!(result.trials.len(), 1);
            assert_eq!(result.stop_reason, Some(reason));
            assert_eq!(result.summary.as_ref().unwrap().search.budget.max_minutes, minutes);
            assert_eq!(ticks.get(), calls);
        }
    }

    fn probability_config(metric: Option<&'static str>) -> SweepConfig {
        SweepConfig {
            task: Task::Classification,
            families: vec![
                Family::Ridge { alpha: vec![1.0] },
                Family::Knn { n_neighbors: vec![1] },
                Family::Prototype { metric: vec!["euclidean".into()] },
                Family::LinearSvc { c: vec![1.0] },
            ],
            n_splits: 2,
            max_trials: None,
            time_budget: None,
            max_minutes: None,
            seed: 0,
            folds: None,
            metric,
        }
    }

    #[test]
    fn probability_heads_record_log_loss_only_when_metrics_are_full() {
        let data = Dataset {
            x: vec![-2.0, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0],
            width: 1,
            labels: Labels::Class {
                y: vec![0, 0, 0, 0, 1, 1, 1, 1],
                names: vec!["a".into(), "b".into()],
            },
        };
        let full = Sweeper::new(probability_config(Some("accuracy"))).with_full_metrics().fit(&data).unwrap();
        assert_eq!(full.trials.len(), 4);
        for trial in &full.trials {
            assert_eq!(trial.status, TrialStatus::Ok, "{:?}", trial.error);
            let metrics = trial.cv_metrics.as_ref().unwrap();
            for name in ["log_loss", "ece", "roc_auc"] {
                assert!(metrics[name].is_finite(), "{name}");
            }
        }
        let plain = Sweeper::new(probability_config(Some("accuracy"))).fit(&data).unwrap();
        for trial in &plain.trials {
            let metrics = trial.cv_metrics.as_ref().unwrap();
            assert!(metrics.contains_key("accuracy"));
            assert!(!metrics.contains_key("log_loss"));
        }
    }
}
