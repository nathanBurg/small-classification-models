//! Sweep patch classifiers on cached image grids.

use std::fs;
use std::path::Path;

use crate::embed::{absolute, utc_now};
use scm_core::{CliError, DatasetSpec, EncoderSpec, SegmentationInference, SweepRef};
use scm_models::ArtifactStamp;
use scm_sweep::segmentation::{find_grid_cache, load_patch_table};
use scm_sweep::{ObjectiveSpec, Staged, SweepArgs, SweepResult};
use serde_json::{Value, json};

#[derive(serde::Deserialize)]
struct Grid {
    inference: SegmentationInference,
}

pub fn run(args: SweepArgs<'_>, spec: DatasetSpec, json_mode: bool) -> Result<Value, CliError> {
    if !matches!(args.task.trim(), "auto" | "segmentation") {
        return Err(invalid("the dataset task is segmentation"));
    }
    match &args.objectives {
        None => {}
        Some(ObjectiveSpec::Preset(name)) if name == "miou" => {}
        _ => return Err(invalid("segmentation requires --optimize-for miou")),
    }
    if args.stub_encoder || args.modality.is_some_and(|modality| modality != "image") {
        return Err(invalid("segmentation requires cached image embeddings"));
    }
    let source = Path::new(args.dataset);
    let grid_dir = find_grid_cache(&scm_cache::cache_root(""), source).map_err(cache_error)?;
    let table = load_patch_table(&grid_dir, source).map_err(cache_error)?;
    let Grid { inference } = read_json(&grid_dir.join("segmentation.json"))?;
    let encoder: EncoderSpec = read_json(&grid_dir.join("spec.json"))?;
    // The cache checks the fingerprint, which excludes the name and modality.
    if encoder.name != table.encoder || encoder.modality != scm_core::Modality::Image {
        return Err(invalid("encoder spec does not match the cached grid"));
    }
    crate::sweep_cmd::checkpoint()?;
    let out = Path::new(args.out);
    if out.exists() && !out.is_dir() {
        return Err(train_failed("--out exists and is not a directory"));
    }
    let staged = Staged::new(out, true, &["sweep", "model", "train.json"])?;
    let started = utc_now();
    let (result, features) = with_thread_limits(args.max_threads, || {
        scm_sweep::segmentation::fit(&args, &table)
    })?;
    let SweepResult {
        summary: Some(mut summary),
        best: Some(head),
        mut trials,
        stop_reason,
        ..
    } = result
    else {
        return Err(train_failed("no rankable segmentation trials"));
    };
    summary.started_at = started;
    summary.finished_at = utc_now();
    summary.dataset.name = spec.name;
    summary.dataset.version = spec.version;
    summary.dataset.split = Some(summary.search.cv.splits.clone());
    summary.task.segmentation = spec.task.segmentation;
    summary.search.cv.version = Some(summary.dataset.version.clone());
    let sweep = staged.path().join("sweep");
    fs::create_dir_all(&sweep).map_err(train_failed)?;
    let mut log = Vec::new();
    for trial in &mut trials {
        trial.cv = Some(summary.search.cv.clone());
        serde_json::to_writer(&mut log, trial).map_err(train_failed)?;
        log.push(b'\n');
    }
    scm_core::durable::atomic_replace_bytes(sweep.join(&summary.trials_file), &log)
        .map_err(train_failed)?;

    let weights = [("miou".to_owned(), 1.0)];
    let mut board = crate::leaderboard_cmd::rank(&summary, &weights, &trials)?;
    let rows: Vec<Value> = board
        .rows
        .iter()
        .map(|row| Value::Object(row.iter().cloned().collect()))
        .collect();
    summary.pareto_trial_ids = rows
        .iter()
        .filter(|row| row["pareto"] == true)
        .filter_map(|row| row["trial_id"].as_str().map(str::to_owned))
        .collect();
    let metrics = trials
        .iter()
        .find(|trial| trial.trial_id == summary.best_trial_id)
        .and_then(|trial| trial.cv_metrics.as_ref())
        .ok_or_else(|| train_failed("missing metrics for the winning trial"))?;

    write_json(&sweep.join("sweep.json"), &summary)?;

    let stamp = ArtifactStamp {
        created_at: summary.started_at.clone(),
        fingerprint: table.fingerprint.clone(),
        dataset: summary.dataset.name.clone(),
        version: summary.dataset.version.clone(),
    };
    let features = features.as_ref().map(|pipeline| (pipeline, table.width));
    scm_models::write_artifact_with(
        &staged.path().join("model"),
        &[],
        |manifest| {
            // write_head already binds the patch width and grid fingerprint.
            let reference = &mut manifest.encoders[0];
            reference.name = encoder.name;
            reference.model_id = encoder.model_id;
            reference.revision = encoder.revision;
            reference.pooling = encoder.pooling;
            reference.license = encoder.license;
            reference.gated = encoder.gated;
            manifest.metrics.val.clone_from(metrics);
            manifest.inference.input_modality = "image".into();
            manifest.inference.segmentation = Some(inference);
            manifest
                .head
                .params
                .insert("class_indices".into(), json!(table.class_indices));
            manifest.sweep = Some(SweepRef {
                sweep_id: summary.sweep_id.clone(),
                trial_id: summary.best_trial_id.clone(),
            });
        },
        |dir| scm_sweep::write_head(dir, &head, &stamp, features, Some(&summary.task), None),
    )
    .map_err(train_failed)?;
    let task_auto = args.task.trim() == "auto";
    let mut marker = json!({
        "stub_encoder": false, "folds": args.folds, "seed": args.seed,
        "strategy": "image_grouped", "task": "segmentation", "task_auto": task_auto,
    });
    if let Some(stop) = stop_reason {
        marker["stop_reason"] = json!(stop);
    }
    write_json(&staged.path().join("train.json"), &marker)?;
    crate::sweep_cmd::checkpoint()?;
    staged.publish()?;

    let sweep = out.join("sweep");
    let sweep_json = absolute(&sweep.join("sweep.json"));
    let sweep_dir = absolute(&sweep);
    let model_dir = absolute(&out.join("model"));
    let mut data = json!({
        "command": "sweep", "preset": args.preset, "registered": false,
        "source_dir": args.dataset, "dataset_dir": absolute(source),
        "sweep_dir": sweep_dir, "sweep_json": sweep_json, "model_dir": model_dir,
        "encoder": table.encoder, "encoder_fingerprint": table.fingerprint,
        "modality": "image", "stub_encoder": false,
        "n_items": table.item_ids.len(), "n_classes": table.class_names.len(),
        "task": "segmentation", "task_auto": task_auto,
        "best_trial_id": board.best, "primary_metric": board.primary,
        "objectives": summary.objectives, "rows": rows,
    });
    if let Some(stop) = stop_reason {
        data["stop_reason"] = json!(stop);
    }
    if json_mode {
        let envelope = json!({"success": true, "data": crate::REDACTOR.data(data.clone(), true)});
        println!(
            "{}",
            serde_json::to_string_pretty(&envelope).map_err(train_failed)?
        );
    } else {
        crate::leaderboard_cmd::finish(&sweep_dir, &sweep_json, &weights, &mut board, None, false)?;
        println!("model: {}", crate::REDACTOR.text(&model_dir, true));
    }
    Ok(data)
}

fn with_thread_limits<T>(raw: Option<&str>, fit: impl FnOnce() -> T) -> T {
    let Some(threads) = raw.and_then(|s| s.trim().parse::<u32>().ok()) else {
        return fit();
    };
    const THREAD_KEYS: [&str; 5] = [
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ];
    let prior = THREAD_KEYS.map(|key| {
        let prior = std::env::var_os(key);
        // SAFETY: the CLI sets thread limits before starting the fit.
        unsafe { std::env::set_var(key, threads.to_string()) };
        prior
    });
    let outcome = fit();
    for (key, value) in THREAD_KEYS.into_iter().zip(prior) {
        // SAFETY: the fit has returned and the CLI is restoring its environment.
        match value {
            Some(value) => unsafe { std::env::set_var(key, value) },
            None => unsafe { std::env::remove_var(key) },
        }
    }
    outcome
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, CliError> {
    let bytes = fs::read(path).map_err(|error| invalid(format!("{}: {error}", path.display())))?;
    serde_json::from_slice(&bytes).map_err(|error| invalid(format!("{}: {error}", path.display())))
}

fn write_json(path: &Path, value: &impl serde::Serialize) -> Result<(), CliError> {
    let text = serde_json::to_string_pretty(value).map_err(train_failed)? + "\n";
    scm_core::durable::atomic_replace_text(path, &text).map_err(train_failed)
}

fn cache_error(error: scm_core::Error) -> CliError {
    let err = crate::embed::core_err(error);
    if err.message.contains("cache miss") {
        err.with_hint("Run scm embed first")
    } else {
        err
    }
}

fn invalid(message: impl Into<String>) -> CliError {
    CliError::new("INVALID_INPUT", message)
}

fn train_failed(error: impl std::fmt::Display) -> CliError {
    CliError::new("TRAIN_FAILED", error.to_string())
}
