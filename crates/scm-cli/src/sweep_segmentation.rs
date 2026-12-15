//! Compare segmentation heads on image-grouped patch and pixel features.

use std::fs;
use std::path::Path;

use crate::embed::{absolute, utc_now};
use scm_core::{
    CliError, DatasetSpec, EncoderSpec, PixelFeatures, SegmentationInference, SweepRef, TrialStatus,
};
use scm_models::{ArtifactStamp, Pipeline, segment::PixelGrid};
use scm_sweep::segmentation::{
    self, PatchTable, PixelSource, find_grid_cache, load_grid_tables, pixel_table,
};
use scm_sweep::{Staged, SweepArgs, SweepResult};
use serde_json::{Value, json};

#[derive(serde::Deserialize)]
struct Grid {
    inference: SegmentationInference,
}

pub fn run(
    args: SweepArgs<'_>,
    spec: DatasetSpec,
    json_mode: bool,
    pixel_features: &str,
) -> Result<Value, CliError> {
    if args.threshold_target.is_some() {
        return Err(invalid("threshold target requires binary classification"));
    }
    if !matches!(args.task.trim(), "auto" | "segmentation") {
        return Err(invalid("the dataset task is segmentation"));
    }
    let metric = segmentation::metric(&args)?;
    let auto = pixel_features == "auto";
    let combined = auto || pixel_features == "filters+dinov2";
    if args.stub_encoder || args.modality.is_some_and(|modality| modality != "image") {
        return Err(invalid("segmentation requires cached image embeddings"));
    }
    let source = Path::new(args.dataset);
    let mut tables = Vec::new();
    let mut images = Vec::new();
    let mut grids = Vec::new();
    let mut geometry = None;
    let mut encoder = None;
    if pixel_features != "filters" {
        let grid_dir = find_grid_cache(&scm_cache::cache_root(""), source).map_err(cache_error)?;
        let (table, rows) = load_grid_tables(&grid_dir, source, combined).map_err(cache_error)?;
        let Grid { inference } = read_json(&grid_dir.join("segmentation.json"))?;
        let spec: EncoderSpec = read_json(&grid_dir.join("spec.json"))?;
        // The cache checks the fingerprint, which excludes the name and modality.
        if spec.name != table.encoder || spec.modality != scm_core::Modality::Image {
            return Err(invalid("encoder spec does not match the cached grid"));
        }
        if combined
            && !matches!(
                spec.name.as_str(),
                "dinov2-small" | "dinov2-base" | "dinov2-small-reg"
            )
        {
            return Err(invalid(
                "filters+dinov2 and auto require a DINOv2 grid cache",
            ));
        }
        geometry = Some(inference);
        encoder = Some(spec);
        grids = rows;
        tables.push(table);
    }
    if pixel_features != "patch" {
        let (filters, decoded) = load_filters(source, &spec, args.seed)?;
        images = decoded;
        if combined {
            let joined = combine(&filters, &tables[0], &images, &grids)?;
            if auto {
                tables.push(filters);
            } else {
                tables.clear();
            }
            tables.push(joined);
        } else {
            tables.push(filters);
        }
    }
    crate::sweep_cmd::checkpoint()?;
    let out = Path::new(args.out);
    if out.exists() && !out.is_dir() {
        return Err(train_failed("--out exists and is not a directory"));
    }
    let staged = Staged::new(out, true, &["sweep", "model", "train.json"])?;
    let started = utc_now();
    let (winner, mut result, features) =
        with_thread_limits(args.max_threads, || select(&args, &tables))?;
    let table = tables.swap_remove(winner);
    drop(tables);
    let pixel_features = table.pixel_features;
    if pixel_features == PixelFeatures::Filters {
        encoder = None;
    }
    if result.summary.is_some() && result.best.is_some() {
        let score = boundary_score(&result, features.as_ref(), &table, &images, &grids)?;
        let id = result.summary.as_ref().unwrap().best_trial_id.clone();
        if let Some(metrics) = result
            .trials
            .iter_mut()
            .find(|trial| trial.trial_id == id)
            .and_then(|trial| trial.cv_metrics.as_mut())
        {
            metrics.insert("boundary_f1".into(), score);
        }
    }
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
    if auto || pixel_features != PixelFeatures::Patch {
        summary.pixel_features = Some(pixel_features);
    }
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

    let weights = [(metric.to_owned(), 1.0)];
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
            // write_head binds the full input width and the cache fingerprint.
            let reference = &mut manifest.encoders[0];
            if let Some(encoder) = &encoder {
                reference.name.clone_from(&encoder.name);
                reference.model_id.clone_from(&encoder.model_id);
                reference.revision.clone_from(&encoder.revision);
                reference.pooling = encoder.pooling.clone();
                reference.license.clone_from(&encoder.license);
                reference.gated = encoder.gated;
                manifest.inference.segmentation.clone_from(&geometry);
            } else {
                reference.name = scm_models::filters::ENCODER.into();
                reference.model_id = "scm/pixel-filters".into();
                reference.revision = "v1".into();
                reference.pooling = scm_core::Pooling::Mean;
                reference.license = "apache-2.0".into();
                reference.gated = false;
            }
            manifest.metrics.val.clone_from(metrics);
            manifest.inference.input_modality = "image".into();
            manifest
                .head
                .params
                .insert("pixel_features".into(), json!(pixel_features));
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
        "pixel_features": pixel_features,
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
        "task": "segmentation", "task_auto": task_auto, "pixel_features": pixel_features,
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

// Each feature set uses the same image assignment and trial budget. Keep all
// trials visible, including failed candidates, and break ties in search order.
fn select(
    args: &SweepArgs<'_>,
    tables: &[PatchTable],
) -> Result<(usize, SweepResult, Option<Pipeline>), CliError> {
    if tables.len() == 1 {
        let (result, features) = segmentation::fit(args, &tables[0])?;
        return Ok((0, result, features));
    }
    let mut trials = Vec::new();
    let mut best = None;
    let mut score = f64::NEG_INFINITY;
    for (index, table) in tables.iter().enumerate() {
        crate::sweep_cmd::checkpoint()?;
        let (mut result, features) = segmentation::fit_grouped(args, table, &tables[0])?;
        let name = match table.pixel_features {
            PixelFeatures::Patch => "patch",
            PixelFeatures::Filters => "filters",
            PixelFeatures::FiltersDinov2 => "filters+dinov2",
        };
        for mut trial in result.trials.drain(..) {
            trial.trial_id = format!("{name}-{}", trial.trial_id);
            trials.push(trial);
        }
        if let Some(row) = result.leaderboard.first().filter(|row| row.score > score) {
            score = row.score;
            if let Some(summary) = &mut result.summary {
                summary.best_trial_id = format!("{name}-{}", row.trial_id);
            }
            best = Some((index, result, features));
        }
    }
    let (index, mut result, features) =
        best.ok_or_else(|| train_failed("no rankable segmentation trials"))?;
    if let Some(summary) = &mut result.summary {
        let count = |status| trials.iter().filter(|t| t.status == status).count() as u32;
        summary.n_trials.ok = count(TrialStatus::Ok);
        summary.n_trials.failed = count(TrialStatus::Failed);
        summary.n_trials.pruned = count(TrialStatus::Pruned);
    }
    result.trials = trials;
    Ok((index, result, features))
}

// Join only after both sampling caps. Pixel rows are sorted by image then cell.
fn combine(
    filters: &PatchTable,
    patches: &PatchTable,
    images: &[GrayImage],
    grids: &[Vec<f32>],
) -> Result<PatchTable, CliError> {
    if filters.item_ids != patches.item_ids || grids.len() != images.len() {
        return Err(invalid("pixel and patch item ids differ"));
    }
    let mut table = filters.clone();
    table.pixel_features = PixelFeatures::FiltersDinov2;
    table.grid = patches.grid;
    table.patch_dim = patches.patch_dim;
    table.width += patches.patch_dim;
    table.encoder.clone_from(&patches.encoder);
    table.fingerprint.clone_from(&patches.fingerprint);
    table.x = Vec::with_capacity(table.width * table.y.len());
    let mut row = 0;
    for (i, image) in images.iter().enumerate() {
        let grid = PixelGrid::new(&grids[i], patches.grid, (image.width, image.height))
            .map_err(train_failed)?;
        while filters.image.get(row) == Some(&i) {
            let bank = &filters.x[row * filters.width..][..filters.width];
            grid.append(&mut table.x, filters.cell[row], bank);
            row += 1;
        }
    }
    Ok(table)
}

struct GrayImage {
    id: String,
    gray: Vec<f64>,
    mask: Vec<u8>,
    width: usize,
    height: usize,
}

#[rustfmt::skip]
fn load_filters(dataset_dir: &Path, spec: &DatasetSpec, seed: u64) -> Result<(scm_sweep::segmentation::PatchTable, Vec<GrayImage>), CliError> {
    let segmentation = spec.task.segmentation.clone().filter(|target| !target.class_map.is_empty() && target.ignore_index.unwrap_or(255) == 255).ok_or_else(|| invalid("segmentation embed requires a class_map and ignore_index 255"))?;
    let root = crate::embed_image::content_root(spec)?;
    let items = scm_data::dataset::read_items_table(dataset_dir).map_err(|err| invalid(err.message.clone()))?;
    let excluded = scm_data::dataset::read_excluded(dataset_dir).map_err(|err| invalid(err.message.clone()))?;
    let column = |name: &str| items.text_column(name).ok_or_else(|| invalid(format!("items.parquet is missing column {name}"))).map(|v| v.to_vec());
    let mut rows: Vec<_> = column("item_id")?.into_iter().zip(column("image")?).zip(column("mask")?).zip(column("content_sha256")?).zip(column("label")?).map(|((((id, image), mask), hash), mask_hash)| (id, image, mask, hash, mask_hash)).filter(|(id, ..)| excluded.binary_search(id).is_err()).collect();
    rows.sort_by(|a, b| a.0.cmp(&b.0));
    let (indices, names) = segmentation.class_map.into_iter().unzip();
    let mut images = Vec::with_capacity(rows.len());
    for (id, image, mask, hash, mask_hash) in &rows {
        let decoded = scm_encoders::image::decode_rgb(&crate::embed_image::content_bytes(&root, image, hash, id, "image").map_err(invalid)?).map_err(|err| invalid(err.to_string()))?;
        let (width, height) = decoded.dimensions();
        let (mask_w, mask_h, pixels) = scm_models::segment::read_mask(&crate::embed_image::content_bytes(&root, mask, mask_hash, id, "mask").map_err(invalid)?).map_err(|err| invalid(err.to_string()))?;
        if (mask_w as usize, mask_h as usize) != (width, height) {
            return Err(invalid(format!("item {id} mask size does not match the image")));
        }
        images.push(GrayImage { id: id.clone(), gray: scm_models::filters::luminance(decoded.pixels()), mask: pixels, width, height });
    }
    let sources: Vec<_> = images.iter().map(|image| PixelSource { id: &image.id, gray: &image.gray, mask: &image.mask, width: image.width, height: image.height }).collect();
    Ok((pixel_table(&sources, indices, names, seed).map_err(|err| invalid(err.to_string()))?, images))
}

#[rustfmt::skip]
fn clear_ignored(truth: &[u8], pred: &mut [u8]) {
    for (pixel, &label) in pred.iter_mut().zip(truth) { if label == 255 { *pixel = 255; } }
}

fn boundary_score(
    result: &SweepResult,
    pipeline: Option<&Pipeline>,
    table: &PatchTable,
    images: &[GrayImage],
    grids: &[Vec<f32>],
) -> Result<f64, CliError> {
    let predict = |rows: &[f64]| {
        let transformed;
        let (rows, width) = if let Some(pipeline) = pipeline {
            transformed = pipeline.apply(rows, table.width).map_err(train_failed)?;
            (transformed.0.as_slice(), transformed.1)
        } else {
            (rows, table.width)
        };
        result.predict(rows, width).map_err(train_failed)
    };
    if table.pixel_features == PixelFeatures::Patch {
        return segmentation::refit_boundary_f1(table, &predict(&table.x)?).map_err(train_failed);
    }
    let classes: Vec<i32> = table.class_indices.iter().map(|&id| id as i32).collect();
    if images.is_empty() {
        return Err(train_failed("no images for boundary F1"));
    }
    let mut sum = 0.0;
    for (i, image) in images.iter().enumerate() {
        let feats = scm_models::filters::bank(&image.gray, image.width, image.height)
            .map_err(train_failed)?;
        let mut pred = if table.pixel_features == PixelFeatures::FiltersDinov2 {
            let grid = PixelGrid::new(&grids[i], table.grid, (image.width, image.height))
                .map_err(train_failed)?;
            let mut mask = Vec::with_capacity(image.mask.len());
            for batch in grid.batches(&feats) {
                mask.extend(mask_of(&predict(&batch)?, &table.class_indices)?);
            }
            mask
        } else {
            mask_of(&predict(&feats)?, &table.class_indices)?
        };
        clear_ignored(&image.mask, &mut pred);
        sum += scm_eval::boundary_f1(&image.mask, &pred, image.width, &classes)
            .map_err(train_failed)?;
    }
    Ok(sum / images.len() as f64)
}

#[rustfmt::skip]
fn mask_of(dense: &[i32], classes: &[u32]) -> Result<Vec<u8>, CliError> {
    dense.iter().map(|id| {
        let index = usize::try_from(*id).map_err(|_| train_failed("negative class id"))?;
        let class = classes.get(index).copied().ok_or_else(|| train_failed("prediction index out of range"))?;
        u8::try_from(class).map_err(|_| train_failed("class index exceeds 255"))
    }).collect()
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

#[cfg(test)]
mod tests {
    #[test]
    #[rustfmt::skip]
    fn filters_clear_ignore_before_boundary_f1() {
        let truth = [1u8, 0, 0, 0, 0, 0, 0, 255];
        let mut pred = [1u8, 0, 0, 0, 0, 0, 0, 1];
        let raw = scm_eval::boundary_f1(&truth, &pred, 8, &[1]).unwrap();
        super::clear_ignored(&truth, &mut pred);
        assert!(pred[7] == 255 && scm_eval::boundary_f1(&truth, &pred, 8, &[1]).unwrap() > raw);
    }
}
