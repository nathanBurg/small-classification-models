//! Load and partition cached semantic segmentation patches.

use crate::{Dataset, Labels, Task};
use scm_cache::EmbeddingCache;
use scm_core::{DatasetSpec, Error, PixelFeatures, Result, content_hash_text, fingerprint, random::SplitMix64};
use scm_data::dataset::{read_excluded, read_items_table, read_spec};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fmt::Display,
    fs,
    path::{Path, PathBuf},
};

const GRID_FORMAT: &str = "scm-seg-grid-v1";
const LABEL_FORMAT: &str = "scm-seg-labels-v1";
const IGNORE: u8 = 255;
/// Maximum training patches per image.
pub const MAX_PATCHES_PER_IMAGE: usize = 64;
/// Maximum training patches across all images.
pub const MAX_TRAIN_PATCHES: usize = 200_000;

/// Non-ignore patches in sidecar item order, then grid row-major order.
#[derive(Debug, Clone)]
pub struct PatchTable {
    /// Determines the sampling cap and trial feature identity.
    pub pixel_features: PixelFeatures,
    pub x: Vec<f64>,
    pub width: usize,
    pub y: Vec<usize>,
    pub class_indices: Vec<u32>,
    pub class_names: Vec<String>,
    /// Sidecar item index for each row.
    pub image: Vec<usize>,
    /// Patch-grid offset (`image * grid_h * grid_w + patch`) for patch rows.
    pub cell: Vec<usize>,
    pub item_ids: Vec<String>,
    pub share: Vec<f32>,
    pub grid: (usize, usize),
    pub patch_size: usize,
    pub patch_dim: usize,
    pub fingerprint: String,
    pub encoder: String,
}

impl PatchTable {
    /// Copy the features and dense labels into the existing trainer input.
    pub fn to_dataset(&self) -> Dataset {
        Dataset {
            x: self.x.clone(),
            width: self.width,
            labels: Labels::Class {
                y: self.y.clone(),
                names: self.class_names.clone(),
            },
        }
    }
}

fn invalid(path: &Path, message: impl Display) -> Error {
    Error::InvalidInput(format!("{}: {message}", path.display()))
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    let bytes = fs::read(path).map_err(|e| invalid(path, e))?;
    serde_json::from_slice(&bytes).map_err(|e| invalid(path, e))
}

fn is_hex_id(id: &str) -> bool {
    id.len() == 64 && id.bytes().all(|byte| byte.is_ascii_hexdigit())
}

fn dataset_version(dir: &Path) -> Result<(DatasetSpec, PathBuf)> {
    let path = dir.join("dataset.json");
    let spec = read_spec(dir).map_err(|e| invalid(&path, e.message))?;
    let hex = spec
        .version
        .strip_prefix("sha256:")
        .filter(|hex| is_hex_id(hex))
        .ok_or_else(|| invalid(&path, "invalid dataset version"))?;
    let relative = Path::new("segmentation").join(hex);
    Ok((spec, relative))
}

/// Find the unique grid cache with a complete sidecar for this dataset version.
pub fn find_grid_cache(root: &Path, dataset_dir: &Path) -> Result<PathBuf> {
    let (_, relative) = dataset_version(dataset_dir)?;
    let mut matches = Vec::new();
    match fs::read_dir(root) {
        Ok(entries) => {
            for entry in entries {
                let entry = entry.map_err(|e| invalid(root, e))?;
                let path = entry.path();
                let sidecar = path.join(&relative);
                if entry.file_name().to_str().is_some_and(is_hex_id)
                    && path.is_dir()
                    && path.join("segmentation.json").is_file()
                    && sidecar.join("labels.safetensors").is_file()
                    && sidecar.join("items.json").is_file()
                {
                    matches.push(path);
                }
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(invalid(root, e)),
    }
    match matches.len() {
        0 => Err(invalid(root, "segmentation cache miss: no segmentation embeddings for this dataset; run scm embed first")),
        1 => Ok(matches.remove(0)),
        _ => {
            matches.sort_unstable();
            let ids: Vec<_> = matches.iter().filter_map(|path| path.file_name()?.to_str()).collect();
            Err(invalid(
                root,
                format!(
                    "more than one segmentation encoder cache matches this dataset: {}. Set SCM_CACHE_DIR to a root with only the desired encoder",
                    ids.join(", ")
                ),
            ))
        }
    }
}

#[derive(Deserialize)]
struct Grid {
    format: String,
    encoder: String,
    patch_dim: usize,
    row_layout: String,
    ignore_index: u8,
    inference: Geometry,
}

#[derive(Deserialize)]
struct Geometry {
    grid_h: usize,
    grid_w: usize,
    patch_size: usize,
}

#[derive(Deserialize)]
struct Item {
    item_id: String,
    content_sha256: String,
    mask_sha256: String,
}

fn validate_items(dataset: &Path, sidecar: &Path, items: &[Item]) -> Result<()> {
    let table = read_items_table(dataset).map_err(|e| invalid(&dataset.join("items.parquet"), e.message))?;
    let excluded = read_excluded(dataset).map_err(|e| invalid(&dataset.join("excluded.txt"), e.message))?;
    let column = |name| table.text_column(name).ok_or_else(|| invalid(&dataset.join("items.parquet"), format!("missing {name}")));
    let mut expected: BTreeMap<_, _> = column("item_id")?
        .iter()
        .zip(column("content_sha256")?.iter().zip(column("label")?))
        .filter(|(id, _)| excluded.binary_search(id).is_err())
        .collect();
    for item in items {
        if expected.remove(&item.item_id) != Some((&item.content_sha256, &item.mask_sha256)) {
            return Err(invalid(sidecar, format!("dataset binding mismatch for item {}", item.item_id)));
        }
    }
    if let Some((id, _)) = expected.first_key_value() {
        return Err(invalid(sidecar, format!("missing dataset item {id}")));
    }
    Ok(())
}

fn label_payload(path: &Path, shape: [usize; 2], metadata: &Value) -> Result<(Vec<u8>, usize)> {
    let bytes = fs::read(path).map_err(|e| invalid(path, e))?;
    let bad = || invalid(path, "invalid or truncated safetensors header or payload");
    let length = bytes.first_chunk::<8>().ok_or_else(bad)?;
    let start = usize::try_from(u64::from_le_bytes(*length)).ok().and_then(|n| n.checked_add(8)).ok_or_else(bad)?;
    let header: Value = serde_json::from_slice(bytes.get(8..start).ok_or_else(bad)?).map_err(|e| invalid(path, e))?;
    let n = shape[0].checked_mul(shape[1]).ok_or_else(bad)?;
    let end = n.checked_mul(5).ok_or_else(bad)?;
    if bytes.len() - start != end
        || header["labels"] != json!({"dtype":"U8", "shape":shape, "data_offsets":[0,n]})
        || header["majority_share"] != json!({"dtype":"F32", "shape":shape, "data_offsets":[n,end]})
    {
        return Err(bad());
    }
    for (key, expected) in metadata.as_object().unwrap() {
        if header["__metadata__"][key] != *expected {
            return Err(invalid(path, format!("metadata mismatch for {key}")));
        }
    }
    Ok((bytes, start))
}

/// Load an S4 grid cache directory and validate its sidecar against the dataset.
pub fn load_patch_table(grid_dir: &Path, dataset_dir: &Path) -> Result<PatchTable> {
    Ok(load_grid_tables(grid_dir, dataset_dir, false)?.0)
}

/// Optionally retain complete image grids for pixel interpolation. Even patches
/// with ignored majority labels can contribute to a neighboring pixel.
pub fn load_grid_tables(grid_dir: &Path, dataset_dir: &Path, keep_grids: bool) -> Result<(PatchTable, Vec<Vec<f32>>)> {
    let mut grids = Vec::new();
    let (dataset, relative) = dataset_version(dataset_dir)?;
    let classes = dataset
        .task
        .segmentation
        .filter(|_| dataset.task.task_type == Task::Segmentation)
        .ok_or_else(|| invalid(&dataset_dir.join("dataset.json"), "expected segmentation task"))?
        .class_map;
    let grid_path = grid_dir.join("segmentation.json");
    let grid: Grid = read_json(&grid_path)?;
    let Geometry { grid_h, grid_w, patch_size } = grid.inference;
    let patches = grid_h.checked_mul(grid_w).ok_or_else(|| invalid(&grid_path, "grid size overflow"))?;
    let dim = patches.checked_mul(grid.patch_dim).ok_or_else(|| invalid(&grid_path, "row size overflow"))?;
    if grid.format != GRID_FORMAT || grid.ignore_index != IGNORE || grid.row_layout != "flat_patch_row_major" || dim == 0 || patch_size == 0 {
        return Err(invalid(&grid_path, "invalid segmentation grid layout"));
    }
    let spec_path = grid_dir.join("spec.json");
    let spec: Value = read_json(&spec_path)?;
    if spec["pooling"] != "patch_grid" || spec["dim"] != json!(dim) {
        return Err(invalid(&spec_path, "expected patch_grid pooling and dim = grid_h * grid_w * patch_dim"));
    }
    let id = grid_dir
        .file_name()
        .and_then(|name| name.to_str())
        .filter(|id| is_hex_id(id))
        .ok_or_else(|| invalid(grid_dir, "expected a 64-hex encoder fingerprint"))?;
    let sidecar = grid_dir.join(relative);
    let items_path = sidecar.join("items.json");
    let index: Value = read_json(&items_path)?;
    if index["format"] != LABEL_FORMAT || index["dataset_version"] != dataset.version || index["encoder_fingerprint"] != id {
        return Err(invalid(&items_path, "format, dataset_version, or encoder_fingerprint mismatch"));
    }
    let item_hash = fingerprint(&index["items"]).map_err(|e| invalid(&items_path, e))?;
    let items: Vec<Item> = serde_json::from_value(index["items"].clone()).map_err(|e| invalid(&items_path, e))?;
    if items.windows(2).any(|pair| pair[0].item_id >= pair[1].item_id) {
        return Err(invalid(&items_path, "item ids must be sorted and unique"));
    }
    let labels_path = sidecar.join("labels.safetensors");
    let (bytes, start) = label_payload(
        &labels_path,
        [items.len(), patches],
        &json!({
            "format": LABEL_FORMAT, "dataset_version": dataset.version, "encoder_fingerprint": id,
            "n_items": items.len().to_string(), "grid_h": grid_h.to_string(), "grid_w": grid_w.to_string(),
            "patch_dim": grid.patch_dim.to_string(), "ignore_index": IGNORE.to_string(), "items_sha256": item_hash,
        }),
    )?;
    validate_items(dataset_dir, &items_path, &items)?;
    let (labels, shares) = bytes[start..].split_at(items.len() * patches);
    let cache = EmbeddingCache::open(grid_dir.parent().unwrap_or(Path::new("")), id).map_err(|e| invalid(grid_dir, e))?;
    let (class_indices, class_names) = classes.into_iter().unzip();
    let mut table = PatchTable {
        pixel_features: PixelFeatures::Patch,
        x: Vec::new(),
        width: grid.patch_dim,
        y: Vec::new(),
        class_indices,
        class_names,
        image: Vec::new(),
        cell: Vec::new(),
        item_ids: Vec::new(),
        share: Vec::new(),
        grid: (grid_h, grid_w),
        patch_size,
        patch_dim: grid.patch_dim,
        fingerprint: id.into(),
        encoder: grid.encoder,
    };
    for batch in items.chunks(64) {
        let keys: Vec<_> = batch.iter().map(|item| item.content_sha256.as_str()).collect();
        let rows = cache.get_many(&keys).map_err(|e| invalid(grid_dir, e))?;
        for (item, row) in batch.iter().zip(rows) {
            let row = row.ok_or_else(|| invalid(grid_dir, format!("cache miss for item {}", item.item_id)))?;
            if row.len() != dim {
                return Err(invalid(grid_dir, format!("wrong row length for item {}", item.item_id)));
            }
            let image = table.item_ids.len();
            table.item_ids.push(item.item_id.clone());
            for (p, features) in row.chunks_exact(grid.patch_dim).enumerate() {
                let offset = image * patches + p;
                let label = labels[offset];
                if label == IGNORE {
                    continue;
                }
                let dense = table
                    .class_indices
                    .binary_search(&u32::from(label))
                    .map_err(|_| invalid(&labels_path, format!("unknown label {label} for item {}", item.item_id)))?;
                table.x.extend(features.iter().copied().map(f64::from));
                table.y.push(dense);
                table.image.push(image);
                table.cell.push(offset);
                table.share.push(f32::from_le_bytes(shares[offset * 4..][..4].try_into().unwrap()));
            }
            if keep_grids {
                grids.push(row);
            }
        }
    }
    Ok((table, grids))
}

/// Make patch-row folds with balanced validation loads and disjoint images.
pub fn grouped_folds(table: &PatchTable, n_splits: usize, seed: u64) -> Result<Vec<(Vec<usize>, Vec<usize>)>> {
    folds_like(table, table, n_splits, seed)
}

fn folds_like(table: &PatchTable, groups: &PatchTable, n_splits: usize, seed: u64) -> Result<Vec<(Vec<usize>, Vec<usize>)>> {
    if table.item_ids != groups.item_ids {
        return Err(Error::InvalidInput("pixel and patch item ids differ".into()));
    }
    let mut counts = BTreeMap::new();
    for &image in &groups.image {
        *counts.entry(image).or_insert(0usize) += 1;
    }
    if n_splits < 2 || counts.len() < n_splits {
        return Err(Error::InvalidInput(format!("need at least {n_splits} nonempty images and at least two folds")));
    }
    let mut images: Vec<_> = counts.into_iter().collect();
    images.sort_unstable_by_key(|&(image, _)| &table.item_ids[image]);
    SplitMix64::new(seed).shuffle(&mut images);
    images.sort_by_key(|&(_, count)| std::cmp::Reverse(count));
    let mut loads = vec![0; n_splits];
    let mut assignment = vec![0; table.item_ids.len()];
    for (image, count) in images {
        let fold = (0..n_splits).min_by_key(|&k| loads[k]).unwrap();
        assignment[image] = fold;
        loads[fold] += count;
    }
    Ok((0..n_splits)
        .map(|fold| {
            let (val, train): (Vec<_>, Vec<_>) = (0..table.image.len()).partition(|&row| assignment[table.image[row]] == fold);
            (subsample_train(table, &train, seed, fold), val)
        })
        .collect())
}

fn round_robin(labels: &[usize], rows: Vec<usize>, cap: usize, seed: &str) -> Vec<usize> {
    if rows.len() <= cap {
        return rows;
    }
    let mut classes = BTreeMap::<_, Vec<_>>::new();
    for row in rows {
        classes.entry(labels[row]).or_default().push(row);
    }
    let hash = content_hash_text(seed);
    let mut rng = SplitMix64::new(u64::from_str_radix(&hash[..16], 16).unwrap());
    let mut classes: Vec<_> = classes
        .into_values()
        .map(|mut rows| {
            rng.shuffle(&mut rows);
            rows.into_iter()
        })
        .collect();
    let mut selected = Vec::with_capacity(cap);
    while selected.len() < cap {
        classes.retain_mut(|rows| {
            if selected.len() == cap {
                return false;
            }
            if let Some(row) = rows.next() {
                selected.push(row);
            }
            rows.len() > 0
        });
    }
    selected
}

/// Cap training rows per image and globally, preserving stable row order.
pub fn subsample_train(table: &PatchTable, train_rows: &[usize], seed: u64, fold: usize) -> Vec<usize> {
    let mut images = BTreeMap::<_, Vec<_>>::new();
    for &row in train_rows {
        images.entry(table.image[row]).or_default().push(row);
    }
    let cap = if table.pixel_features != PixelFeatures::Patch {
        MAX_PIXELS_PER_IMAGE
    } else {
        MAX_PATCHES_PER_IMAGE
    };
    let selected = images
        .into_iter()
        .flat_map(|(image, rows)| round_robin(&table.y, rows, cap, &format!("{seed}:{fold}:{}", table.item_ids[image])))
        .collect();
    let mut selected = round_robin(&table.y, selected, MAX_TRAIN_PATCHES, &format!("{seed}:{fold}"));
    selected.sort_unstable();
    selected
}

/// Largest SVC training row count whose kernel cache fits the 200 MiB cap in `scm_models`.
pub const SVC_KERNEL_MAX_ROWS: usize = 7_240;

/// A pruned `svc` entry for the sweep log when SVC is left out of the candidates.
fn svc_excluded_trial(rows: usize, index: usize) -> scm_core::TrialResult {
    use scm_core::{ModelFamily, TrainerBackend, TrialConfig, TrialResult, TrialStatus};
    let mut trial = TrialResult {
        schema_version: 1,
        trial_id: format!("t-{index:04}"),
        status: TrialStatus::Pruned,
        config: TrialConfig {
            features: scm_core::FeatureConfig {
                encoders: Vec::new(),
                fusion: Default::default(),
                ops: Vec::new(),
            },
            family: ModelFamily::Svc,
            backend: TrainerBackend::Rust,
            params: std::collections::HashMap::from([("C".to_owned(), serde_json::json!(10)), ("probability".to_owned(), serde_json::json!(true))]),
        },
        config_hash: String::new(), // filled below
        seed: 0,
        cv: None,
        limits: None,
        encoder_fingerprints: None,
        cv_metrics: None,
        cv_metrics_std: None,
        cv_metrics_n_folds: None,
        holdout_metrics: None,
        head_bytes: None,
        artifact_bytes: None,
        head_ms_p50: None,
        head_ms_p95: None,
        encoder_ms_p50: None,
        encoder_ms_p95: None,
        hardware_profile: None,
        peak_rss_mb: None,
        fit_seconds: None,
        runtime: "rust".into(),
        error: Some(format!(
            "svc excluded: the refit uses {rows} patch rows, above the {SVC_KERNEL_MAX_ROWS} rows that fit the 200 MiB SVC kernel cache"
        )),
    };
    trial.config_hash = scm_core::config_hash(&serde_json::to_value(&trial.config).expect("trial config serializes")).unwrap_or_default();
    trial
}

pub const MAX_PIXELS_PER_IMAGE: usize = 4_096;
pub const MAX_TRAIN_PIXELS: usize = 20_000;

pub struct PixelSource<'a> {
    pub id: &'a str,
    pub gray: &'a [f64],
    pub mask: &'a [u8],
    pub width: usize,
    pub height: usize,
}

#[rustfmt::skip]
pub fn pixel_table(images: &[PixelSource<'_>], class_indices: Vec<u32>, class_names: Vec<String>, seed: u64) -> Result<PatchTable> {
    let width = scm_models::filters::WIDTH;
    let mut kept: Vec<([f64; scm_models::filters::WIDTH], usize, usize, usize)> = Vec::new();
    let mut item_ids = Vec::new();
    for (image_i, image) in images.iter().enumerate() {
        let n = image.width.checked_mul(image.height).filter(|n| *n > 0 && image.gray.len() == *n && image.mask.len() == *n).ok_or_else(|| Error::InvalidInput(format!("item {} image and mask sizes differ", image.id)))?;
        let feats = scm_models::filters::bank(image.gray, image.width, image.height).map_err(|err| Error::InvalidInput(err.to_string()))?;
        let mut local = Vec::new();
        for pix in 0..n {
            if image.mask[pix] == IGNORE {
                continue;
            }
            let dense = class_indices.binary_search(&u32::from(image.mask[pix])).map_err(|_| Error::InvalidInput(format!("unknown label {} for item {}", image.mask[pix], image.id)))?;
            let mut row = [0.0; scm_models::filters::WIDTH];
            row.copy_from_slice(&feats[pix * width..][..width]);
            local.push((row, dense, pix));
        }
        let labels: Vec<_> = local.iter().map(|row| row.1).collect();
        let order = round_robin(&labels, (0..labels.len()).collect(), MAX_PIXELS_PER_IMAGE, &format!("{seed}:filters:{}", image.id));
        item_ids.push(image.id.to_string());
        for index in order {
            let (row, dense, pix) = local[index];
            kept.push((row, dense, image_i, pix));
        }
    }
    if kept.is_empty() {
        return Err(Error::InvalidInput("filters training found no labeled pixels".into()));
    }
    let labels: Vec<_> = kept.iter().map(|row| row.1).collect();
    let order = round_robin(&labels, (0..labels.len()).collect(), MAX_TRAIN_PIXELS, &format!("{seed}:filters"));
    let mut selected: Vec<_> = order.into_iter().map(|index| kept[index]).collect();
    selected.sort_by_key(|row| (row.2, row.3));
    let mut table = PatchTable {
        pixel_features: PixelFeatures::Filters,
        x: Vec::with_capacity(selected.len() * width),
        width,
        y: Vec::with_capacity(selected.len()),
        class_indices,
        class_names,
        image: Vec::with_capacity(selected.len()),
        cell: Vec::with_capacity(selected.len()),
        item_ids,
        share: vec![1.0; selected.len()],
        grid: (1, 1),
        patch_size: 1,
        patch_dim: width,
        fingerprint: scm_models::filters::fingerprint(),
        encoder: scm_models::filters::ENCODER.into(),
    };
    for (row, dense, image, pix) in selected {
        table.x.extend(row);
        table.y.push(dense);
        table.image.push(image);
        table.cell.push(pix);
    }
    Ok(table)
}

pub fn refit_boundary_f1(table: &PatchTable, dense_pred: &[i32]) -> Result<f64> {
    if dense_pred.len() != table.y.len() || table.cell.len() != table.y.len() || table.item_ids.is_empty() {
        return Err(Error::InvalidInput("boundary score rows do not match the patch table".into()));
    }
    let (h, w) = table.grid;
    let patches = h.checked_mul(w).ok_or_else(|| Error::InvalidInput("grid size overflow".into()))?;
    let mut truth = vec![255u8; table.item_ids.len() * patches];
    let mut pred = vec![255u8; truth.len()];
    for (row, &cell) in table.cell.iter().enumerate() {
        let actual = *table.class_indices.get(table.y[row]).ok_or_else(|| Error::InvalidInput("label index out of range".into()))?;
        let id = usize::try_from(dense_pred[row]).map_err(|_| Error::InvalidInput("negative class id".into()))?;
        let guessed = *table.class_indices.get(id).ok_or_else(|| Error::InvalidInput("prediction index out of range".into()))?;
        if cell >= truth.len() || actual > 255 || guessed > 255 {
            return Err(Error::InvalidInput("patch cell is outside the grid".into()));
        }
        truth[cell] = actual as u8;
        pred[cell] = guessed as u8;
    }
    let classes: Vec<_> = table.class_indices.iter().map(|&id| id as i32).collect();
    let mut sum = 0.0;
    for image in 0..table.item_ids.len() {
        let start = image * patches;
        sum += scm_eval::boundary_f1(&truth[start..start + patches], &pred[start..start + patches], w, &classes)?;
    }
    Ok(sum / table.item_ids.len() as f64)
}

/// Fit an image-grouped patch sweep with the classification app_baseline grid.
pub fn fit(args: &crate::SweepArgs<'_>, table: &PatchTable) -> std::result::Result<(crate::SweepResult, Option<scm_models::Pipeline>), scm_core::CliError> {
    fit_grouped(args, table, table)
}

/// Fit a candidate on the same held-out images as the reference table.
pub fn fit_grouped(args: &crate::SweepArgs<'_>, table: &PatchTable, groups: &PatchTable) -> std::result::Result<(crate::SweepResult, Option<scm_models::Pipeline>), scm_core::CliError> {
    use crate::{Family, FitOutcome, SweepConfig, Sweeper, tabular::lift};
    use scm_core::{CliError, TrialLimits};
    use std::time::{Duration, Instant};

    let invalid = |message| CliError::new("INVALID_INPUT", message);
    for (valid, message) in [
        (args.folds >= 2, "--folds must be an integer >= 2"),
        (args.batch_size >= 1, "--batch-size must be an integer >= 1"),
        (!args.device.trim().is_empty(), "--device must be a non-empty string"),
    ] {
        if !valid {
            return Err(CliError::new("USAGE", message));
        }
    }
    if args.preset != "app_baseline" {
        return Err(invalid(format!("unknown sweep preset '{}'; expected one of app_baseline", args.preset)));
    }
    crate::validate_train_limits(Some(args.time_budget), args.max_trials, args.max_threads, args.max_memory)?;
    let budget = args.time_budget.trim().replace(' ', "").to_ascii_lowercase();
    let factor = match budget.as_bytes().last() {
        Some(b'm') => 60,
        Some(b'h') => 3600,
        _ => 1,
    };
    let seconds = budget.trim_end_matches(['s', 'm', 'h']).parse::<u64>().expect("validated sweep duration") * factor;
    let max_trials = args.max_trials.map(|raw| raw.trim().parse().expect("validated trial count"));
    let max_threads = args.max_threads.map(|raw| raw.trim().parse().expect("validated thread count"));
    let max_minutes = args
        .max_minutes
        .map(|s| s.trim().parse::<std::num::NonZeroU32>().map(std::num::NonZeroU32::get))
        .transpose()
        .map_err(|_| invalid("max_minutes must be a positive integer".into()))?;
    let max_memory_mb = args.max_memory.map(crate::tabular::memory_mib).transpose()?;
    let ops = args
        .feature_ops
        .map(serde_json::from_str::<Vec<scm_core::FeatureOp>>)
        .transpose()
        .map_err(|error| invalid(format!("invalid --feature-ops: {error}")))?
        .unwrap_or_default();
    if ops.iter().any(|op| op.op == "pair_abs_diff_product_cosine") {
        return Err(invalid("feature op 'pair_abs_diff_product_cosine' is reserved".into()));
    }
    let n_splits = args.folds as usize;
    let folds = folds_like(table, groups, n_splits, args.seed).map_err(lift)?;
    let refit_rows = subsample_train(table, &(0..table.y.len()).collect::<Vec<_>>(), args.seed, n_splits);
    let n_train = u32::try_from(refit_rows.len()).map_err(|_| invalid("too many training patches".into()))?;
    // SVC keeps a rows x rows f32 kernel cache capped at 200 MiB (about 7,240 rows). CV folds
    // train on fewer rows than the refit, so SVC can win CV and then fail the refit. Leave SVC
    // out of the candidates whenever the refit rows would not fit, and log why.
    let svc_excluded = refit_rows.len() > SVC_KERNEL_MAX_ROWS;
    let families = ["logreg", "ridge", "knn", "prototype", "rf", "mlp", "svc", "lightgbm", "xgboost"]
        .into_iter()
        .filter(|name| !(svc_excluded && *name == "svc"))
        .map(|name| match name {
            "svc" => Family::AppBaselineSvc,
            _ => Family::default_grid(name).expect("classification grid"),
        })
        .collect();
    let mut sweeper = Sweeper::new(SweepConfig {
        task: Task::Segmentation,
        families,
        n_splits,
        max_trials,
        time_budget: Some(Duration::from_secs(seconds)),
        max_minutes,
        seed: args.seed,
        folds: Some(folds),
        metric: Some(metric(args)?),
    })
    .with_feature_ops(ops)
    .with_segmentation(table.class_indices.clone(), refit_rows);
    sweeper.preset_encoder = Some(if table.pixel_features == PixelFeatures::FiltersDinov2 {
        "filters+dinov2".into()
    } else {
        table.encoder.clone()
    });
    sweeper.max_memory_mb = max_memory_mb;

    let _memory_limit = crate::resources::MemoryLimit::apply(max_memory_mb)?;
    let limits = TrialLimits {
        max_threads,
        max_memory_mb,
        time_limit_seconds: Some(seconds),
    };
    let outcome = sweeper.fit_refitting(&table.to_dataset(), (None, None), None, Instant::now, args.cancelled, |trial, done, total| {
        if let Some(trial) = trial {
            trial.limits = Some(limits.clone());
            trial.encoder_fingerprints = Some(vec![table.fingerprint.clone()]);
        }
        (args.progress)(done, total)?;
        Ok(())
    });
    if (args.cancelled)() {
        return Err(CliError::new("INTERRUPTED", "cancelled"));
    }
    match outcome.map_err(lift)? {
        FitOutcome::Complete(mut result) => {
            if let Some(summary) = &mut result.summary {
                summary.dataset.n_train = n_train;
            }
            if svc_excluded {
                result.trials.push(svc_excluded_trial(n_train as usize, result.trials.len()));
            }
            let features = result.features.take();
            Ok((*result, features))
        }
        FitOutcome::Cancelled => Err(CliError::new("INTERRUPTED", "cancelled")),
    }
}

/// All segmentation metrics available on every held-out fold.
pub fn metric(args: &crate::SweepArgs<'_>) -> std::result::Result<&'static str, scm_core::CliError> {
    match &args.objectives {
        None => Ok("miou"),
        Some(crate::ObjectiveSpec::Preset(name)) if name == "miou" => Ok("miou"),
        Some(crate::ObjectiveSpec::Preset(name)) if name == "pixel_accuracy" => Ok("pixel_accuracy"),
        Some(crate::ObjectiveSpec::Preset(name)) if name == "mean_class_accuracy" => Ok("mean_class_accuracy"),
        _ => Err(scm_core::CliError::new(
            "INVALID_INPUT",
            "segmentation requires --optimize-for miou, pixel_accuracy or mean_class_accuracy",
        )),
    }
}
