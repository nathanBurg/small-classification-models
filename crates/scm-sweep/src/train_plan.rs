//! Python train's resolved preset and on-disk resume identity.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::Write;
use std::path::Path;

use scm_core::{CliError, DatasetSpec, TrainerBackend, TrialResult, content_hash_text};
use serde_json::json;

use crate::tabular::{Args, app_baseline_names, err, installed, lift, preset_family};
use crate::{Spec, SweepConfig, Task, expand, trial_config, trial_digest};

const MISMATCH: &str = "sweep plan does not match the recorded plan; refusing to resume";

/// Resolved train grid and the stable identity of its candidates.
pub struct TrainPlan {
    pub(crate) grid: Vec<Spec>,
    digest: String,
}

impl TrainPlan {
    /// Check the saved plan against the source's newly imported version.
    pub fn resolve(args: &Args<'_>, stage: &Path, dataset: &DatasetSpec, n_rows: usize) -> Result<Self, CliError> {
        let path = stage.join("sweep/plan.txt");
        let recorded = if path.is_file() {
            Some(fs::read_to_string(path).map_err(|error| lift(error.into()))?)
        } else {
            None
        };
        // Fresh runs use all installed Rust trainers. Older portable plans may
        // also contain regression kNN and a subset of the optional boosters.
        for extras in [None, Some(&[][..]), Some(&["lightgbm"]), Some(&["xgboost"]), Some(&["lightgbm", "xgboost"])] {
            let plan = Self::build(args, dataset, n_rows, extras)?;
            if recorded.as_ref().is_none_or(|text| text.trim() == plan.digest) {
                return Ok(plan);
            }
        }
        Err(err("INVALID_INPUT", MISMATCH).with_hint("Pass a new --out directory"))
    }

    fn build(args: &Args<'_>, dataset: &DatasetSpec, n_rows: usize, legacy_extras: Option<&[&str]>) -> Result<Self, CliError> {
        let encoder = scm_core::EncoderFeatureRef {
            encoder_id: "tabular-passthrough".into(),
            pooling: scm_core::Pooling::Mean,
        };
        if dataset.task.task_type == Task::Multilabel {
            let grid: Vec<_> = crate::multilabel::GRID.into_iter().map(Spec::Logreg).collect();
            let ops = crate::multilabel::train_ops();
            let configs: Vec<_> = grid.iter().map(|spec| trial_config(spec, &ops, &encoder)).collect();
            // Multilabel targets affect logged cuts and CV scores. Keep untargeted plans resumable.
            let identity = json!([dataset.task, dataset.version, args.folds, args.seed, args.max_trials, configs]);
            let identity = match args.threshold_target {
                Some(target) => json!([identity, target.trim()]),
                None => identity,
            };
            let digest = content_hash_text(&identity.to_string());
            return Ok(Self { grid, digest });
        }
        let task = dataset.task.task_type;
        let names: Vec<_> = app_baseline_names(task, n_rows)?
            .iter()
            .copied()
            .filter(|&name| match legacy_extras {
                None => installed(name, task),
                Some(extras) => !matches!(name, "lightgbm" | "xgboost") || extras.contains(&name),
            })
            .collect();
        let memory = args.max_memory.map(crate::tabular::memory_mib).transpose()?;
        let cap = args.max_trials.map(|value| value.trim().parse::<usize>().expect("validated trial cap"));
        let mut grid = Vec::new();
        let mut grids = BTreeMap::new();
        let mut hashes = Vec::new();
        for name in &names {
            let family = preset_family(name, n_rows, args.deep_mlp)?;
            let config = SweepConfig {
                // Expand the portable specs, including the regression kNN candidate.
                task: Task::Classification,
                families: vec![family],
                n_splits: args.folds as usize,
                max_trials: None,
                max_minutes: None,
                time_budget: None,
                seed: args.seed,
                folds: None,
                metric: None,
            };
            let candidates = expand(&config, memory).map_err(lift)?;
            let mut space = BTreeMap::<String, Vec<serde_json::Value>>::new();
            for spec in &candidates {
                let mut candidate = trial_config(spec, &[], &encoder);
                candidate.backend = TrainerBackend::Sklearn;
                if cap.is_none_or(|cap| hashes.len() < cap) {
                    hashes.push(trial_digest(&candidate).map_err(lift)?);
                }
                // Depth one is implicit in the portable trial config. Include it
                // in the search axis when the plan explores multiple depths.
                if let Spec::Mlp(_, depth, _, _) = spec {
                    if candidates.len() > 1 {
                        candidate.params.insert("hidden_layers".into(), json!(depth));
                    }
                }
                for (key, value) in candidate.params {
                    let axis = space.entry(key).or_default();
                    if !axis.contains(&value) {
                        axis.push(value);
                    }
                }
            }
            grids.insert(name, space);
            grid.extend(candidates);
        }
        let objectives = if task == Task::Classification { json!({"accuracy": 1.0}) } else { json!({"rmse": -1.0}) };
        let document = json!({
            "backends": {},
            "cv": "cv",
            "dataset_version": dataset.version,
            "encoders": [{"fingerprint": null, "id": encoder.encoder_id, "pooling": encoder.pooling}],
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
