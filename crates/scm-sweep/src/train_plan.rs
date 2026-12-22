//! Python train's resolved preset and on-disk resume identity.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::Write;
use std::path::Path;

use scm_core::{CliError, DatasetSpec, TrainerBackend, TrialResult, content_hash_text};
use serde_json::json;

use crate::tabular::{Args, err, lift};
use crate::{Family, Spec, SweepConfig, Task, expand, trial_config, trial_digest};

const MISMATCH: &str = "sweep plan does not match the recorded plan; refusing to resume";

/// Resolved train grid and the stable identity of its candidates.
pub struct TrainPlan {
    pub(crate) grid: Vec<Spec>,
    digest: String,
}

impl TrainPlan {
    /// Check the saved plan against the source's newly imported version.
    pub fn resolve(args: &Args<'_>, stage: &Path, dataset: &DatasetSpec) -> Result<Self, CliError> {
        let path = stage.join("sweep/plan.txt");
        let recorded = if path.is_file() {
            Some(fs::read_to_string(path).map_err(|error| lift(error.into()))?)
        } else {
            None
        };
        // Python's zoo depends on its installed extras. Accept any of those
        // grids on resume. A new Rust run uses the base Python sweep extra.
        for extras in [&[][..], &["lightgbm"], &["xgboost"], &["lightgbm", "xgboost"]] {
            let plan = Self::build(args, dataset, extras)?;
            if recorded.as_ref().is_none_or(|text| text.trim() == plan.digest) {
                return Ok(plan);
            }
        }
        Err(err("INVALID_INPUT", MISMATCH).with_hint("Pass a new --out directory"))
    }

    fn build(args: &Args<'_>, dataset: &DatasetSpec, extras: &[&str]) -> Result<Self, CliError> {
        if dataset.task.task_type == Task::Multilabel {
            let grid: Vec<_> = crate::multilabel::GRID.into_iter().map(Spec::Logreg).collect();
            let ops = crate::multilabel::train_ops();
            let configs: Vec<_> = grid.iter().map(|spec| trial_config(spec, &ops, Some("tabular-passthrough"))).collect();
            let digest = content_hash_text(&json!([dataset.task, dataset.version, args.folds, args.seed, args.max_trials, configs]).to_string());
            return Ok(Self { grid, digest });
        }
        let classification = dataset.task.task_type == Task::Classification;
        let families = if classification {
            &["logreg", "ridge", "knn", "prototype", "rf", "mlp", "svc"][..]
        } else {
            &["ridge", "knn", "rf", "mlp"][..]
        };
        let names: Vec<_> = families.iter().chain(extras).copied().collect();
        let config = SweepConfig {
            // Expand the portable specs, including the regression kNN candidate.
            task: Task::Classification,
            families: names
                .iter()
                .map(|name| {
                    if *name == "svc" {
                        Family::AppBaselineSvc
                    } else {
                        Family::default_grid(name).expect("preset family has a grid")
                    }
                })
                .collect(),
            n_splits: args.folds as usize,
            max_trials: None,
            max_minutes: None,
            time_budget: None,
            seed: args.seed,
            folds: None,
            metric: None,
        };
        let memory = args.max_memory.map(crate::tabular::memory_mib).transpose()?;
        let grid = expand(&config, memory).map_err(lift)?;
        let encoder = "tabular-passthrough";
        let mut grids = BTreeMap::new();
        let mut hashes = Vec::new();
        // These strings and grids are ASCII. serde_json preserves the .0
        // in Python's floats and sorts object keys via its default Value map.
        let cap = args.max_trials.map(|value| value.trim().parse::<usize>().expect("validated trial cap"));
        for (name, spec) in names.iter().zip(&grid) {
            let mut candidate = trial_config(spec, &[], Some(encoder));
            candidate.backend = TrainerBackend::Sklearn;
            if cap.is_none_or(|cap| hashes.len() < cap) {
                hashes.push(trial_digest(&candidate).map_err(lift)?);
            }
            let space: BTreeMap<_, _> = candidate.params.into_iter().map(|(key, value)| (key, [value])).collect();
            grids.insert(name, space);
        }
        let objectives = if classification { json!({"accuracy": 1.0}) } else { json!({"rmse": -1.0}) };
        let document = json!({
            "backends": {},
            "cv": "cv",
            "dataset_version": dataset.version,
            "encoders": [{"fingerprint": null, "id": encoder, "pooling": "mean"}],
            "families": names,
            "features": [[]],
            "grids": grids,
            "hashes": hashes,
            "max_minutes": null,
            "max_trials": cap,
            "optimize_for": objectives,
            "search": "grid",
            "seed": args.seed,
        });
        Ok(Self {
            grid,
            digest: content_hash_text(&document.to_string()),
        })
    }

    pub(crate) fn open_log(&self, directory: &Path, version: &str) -> Result<(fs::File, Vec<TrialResult>, LogRepair), CliError> {
        let path = directory.join("trials.jsonl");
        let plan = directory.join("plan.txt");
        let bytes = if path.is_file() { fs::read(&path).map_err(|error| lift(error.into()))? } else { Vec::new() };
        if plan.is_symlink() || !plan.is_file() {
            if !bytes.is_empty() {
                return Err(err("TRAIN_FAILED", "SweepPlanError: sweep log has no plan fingerprint; refusing to resume"));
            }
            scm_core::durable::atomic_replace_text(&plan, &format!("{}\n", self.digest)).map_err(|error| err("TRAIN_FAILED", error.to_string()))?;
        }
        let mut logged = Vec::new();
        let mut ids = HashMap::new();
        let mut valid_len = bytes.len();
        for (index, raw) in bytes.split_inclusive(|byte| *byte == b'\n').enumerate() {
            let line = raw.strip_suffix(b"\n").unwrap_or(raw);
            let line = line.strip_suffix(b"\r").unwrap_or(line);
            if line.is_empty() {
                continue;
            }
            let trial: TrialResult = match serde_json::from_slice(line) {
                Ok(trial) => trial,
                Err(_) if !raw.ends_with(b"\n") => {
                    valid_len -= raw.len();
                    break;
                }
                Err(_) => return Err(err("TRAIN_FAILED", format!("TrialLogError: invalid trial JSONL at line {}", index + 1))),
            };
            let index = index + 1;
            if let Some(previous) = ids.insert(trial.trial_id.clone(), index) {
                return Err(err(
                    "TRAIN_FAILED",
                    format!(
                        "TrialLogError: duplicate trial_id '{}' at line {index} (first seen at line {previous}); the sweeper skips ids already in the log and never rewrites them. Pass on_corrupt=\"skip\" to keep the first record and continue",
                        trial.trial_id
                    ),
                ));
            }
            if trial.cv.as_ref().and_then(|cv| cv.version.as_deref()).is_some_and(|old| old != version) {
                return Err(err("TRAIN_FAILED", "SweepPlanError: logged trial cv.version does not match the dataset version; refusing to resume"));
            }
            logged.push(trial);
        }
        let log = fs::OpenOptions::new().create(true).append(true).open(path).map_err(|error| lift(error.into()))?;
        let repair = LogRepair {
            truncate_to: (valid_len != bytes.len()).then_some(valid_len as u64),
            needs_newline: valid_len > 0 && bytes[valid_len - 1] != b'\n',
        };
        Ok((log, logged, repair))
    }
}

pub(crate) struct LogRepair {
    truncate_to: Option<u64>,
    needs_newline: bool,
}

impl LogRepair {
    pub(crate) fn apply(self, log: &mut fs::File) -> std::io::Result<()> {
        if let Some(len) = self.truncate_to {
            log.set_len(len)?;
        }
        if self.needs_newline {
            log.write_all(b"\n")?;
        }
        Ok(())
    }
}

pub(crate) struct Resume {
    pub(crate) plan: TrainPlan,
    pub(crate) logged: Vec<TrialResult>,
}

pub(crate) fn trial_number(id: &str) -> Option<usize> {
    let digits = id.strip_prefix("t-")?;
    if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    digits.parse().ok()
}
