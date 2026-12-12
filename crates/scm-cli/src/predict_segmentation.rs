//! Score cached patch grids without loading the image encoder or training labels.

use super::{CacheInput, exclusive_write, invalid, model_err, output_error, read_keys, render};
use scm_cache::EmbeddingCache;
use scm_core::{CliError, EncoderSpec, Modality, ModelManifest, Pooling};
use scm_models::{Model, segment};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Component, Path, PathBuf};

#[derive(Deserialize)]
struct Item {
    item_id: String,
    content_sha256: String,
}

#[derive(Deserialize)]
struct Index {
    format: String,
    dataset_version: String,
    encoder_fingerprint: String,
    items: Vec<Item>,
    #[serde(default)]
    dimensions: HashMap<String, (u32, u32)>,
}

struct Image {
    id: String,
    key: String,
    size: (u32, u32),
}

fn read<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, CliError> {
    let bytes = fs::read(path).map_err(|e| invalid(format!("{}: {e}", path.display())))?;
    serde_json::from_slice(&bytes).map_err(|e| invalid(format!("{}: {e}", path.display())))
}

fn inputs(
    dir: &Path,
    manifest: &ModelManifest,
    input: CacheInput<'_>,
) -> Result<Vec<Image>, CliError> {
    if !input.items.is_empty() {
        if input.keys.is_some() {
            return Err(invalid("pass either --keys or input items"));
        }
        // Also works with caches created before embed recorded original dimensions.
        return input
            .items
            .iter()
            .map(|path| {
                let bytes = fs::read(path).map_err(|e| invalid(format!("{path}: {e}")))?;
                let id = Path::new(path)
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .ok_or_else(|| invalid("invalid image name"))?;
                let (w, h) = scm_encoders::image::decode_rgb(&bytes)
                    .map_err(|e| invalid(e.to_string()))?
                    .dimensions();
                Ok(Image {
                    id: id.into(),
                    key: scm_core::content_hash_bytes(&bytes),
                    size: (w as u32, h as u32),
                })
            })
            .collect();
    }
    let base = dir.join("segmentation");
    let load = |version: &str| {
        let index: Index = read(&base.join(version).join("items.json"))?;
        if index.format != "scm-seg-labels-v1"
            || index.dataset_version != format!("sha256:{version}")
            || index.encoder_fingerprint != manifest.encoders[0].fingerprint
        {
            return Err(invalid("segmentation cache index does not match model"));
        }
        Ok(index)
    };
    let (items, dimensions) = if let Some(path) = input.keys {
        // Explicit keys can refer to images embedded after the model was trained.
        let keys = read_keys(path)?.1;
        let mut missing: HashSet<_> = keys.iter().collect();
        let mut sizes = HashMap::new();
        for entry in fs::read_dir(&base).map_err(|e| invalid(e.to_string()))? {
            let entry = entry.map_err(|e| invalid(e.to_string()))?;
            let Ok(version) = super::normalize_hex(&entry.file_name().to_string_lossy()) else {
                continue;
            };
            if !entry.path().join("items.json").is_file() {
                continue;
            }
            for (key, size) in load(&version)?.dimensions {
                if missing.remove(&key) {
                    sizes.insert(key, size);
                }
            }
            if missing.is_empty() {
                break;
            }
        }
        let items = keys
            .into_iter()
            .map(|key| Item {
                item_id: key.clone(),
                content_sha256: key,
            })
            .collect();
        (items, sizes)
    } else {
        let version = manifest
            .dataset
            .version
            .strip_prefix("sha256:")
            .and_then(|v| super::normalize_hex(v).ok())
            .ok_or_else(|| invalid("invalid dataset version"))?;
        let index = load(&version)?;
        (index.items, index.dimensions)
    };
    items
        .into_iter()
        .map(|item| {
            let key = item.content_sha256;
            let size = *dimensions.get(&key).ok_or_else(|| {
                invalid(format!(
                    "cache miss for image dimensions {key}; rerun scm embed or pass image files"
                ))
            })?;
            Ok(Image {
                id: item.item_id,
                key,
                size,
            })
        })
        .collect()
}

pub(super) fn run(
    model: &Model,
    input: CacheInput<'_>,
    output: Option<&Path>,
    json_mode: bool,
) -> Result<(), CliError> {
    // Lexical check before touching the filesystem, so `new/../occupied` cannot skip the empty check.
    // Path::components drops interior `.`, so split the raw text instead.
    if output.is_some_and(|out| {
        out.as_os_str()
            .to_string_lossy()
            .split(['/', std::path::MAIN_SEPARATOR])
            .any(|part| part == "." || part == "..")
    }) {
        return Err(invalid(
            "--out must not contain '.' or '..' path components",
        ));
    }
    let Some(root) = input.root else {
        if !input.items.is_empty() {
            return Err(super::raw_encoder_unavailable(model));
        }
        return Err(invalid("segmentation predict requires --cache"));
    };
    let out = output.ok_or_else(|| invalid("segmentation predict requires --out DIR"))?;
    // A trailing separator resolves through a symlink, so check the path without it.
    let stripped = out
        .as_os_str()
        .to_string_lossy()
        .trim_end_matches(['/', std::path::MAIN_SEPARATOR])
        .to_owned();
    let out = if stripped.is_empty() {
        out
    } else {
        Path::new(&stripped)
    };
    let manifest = &model.manifest;
    let [encoder] = manifest.encoders.as_slice() else {
        return Err(invalid("segmentation requires one image encoder"));
    };
    let root = scm_cache::cache_root(root);
    let cache =
        EmbeddingCache::open(&root, &encoder.fingerprint).map_err(|e| invalid(e.to_string()))?;
    let dir = root.join(cache.fingerprint());
    let spec: EncoderSpec = read(&dir.join("spec.json"))?;
    let grid: Value = read(&dir.join("segmentation.json"))?;
    let layout = manifest
        .inference
        .segmentation
        .as_ref()
        .ok_or_else(|| invalid("missing segmentation layout"))?;
    if manifest.inference.input_modality != "image"
        || encoder.pooling != Pooling::PatchGrid
        || spec.pooling != encoder.pooling
        || spec.name != encoder.name
        || spec.modality != Modality::Image
        || spec.model_id != encoder.model_id
        || spec.revision != encoder.revision
        || layout
            .grid_h
            .checked_mul(layout.grid_w)
            .and_then(|p| p.checked_mul(encoder.dim))
            != Some(spec.dim)
        || grid["format"] != segment::GRID_FORMAT
        || grid["encoder"] != encoder.name
        || grid["row_layout"] != "flat_patch_row_major"
        || grid["patch_dim"] != encoder.dim
        || grid["inference"] != json!(layout)
    {
        return Err(invalid(
            "cached segmentation grid or encoder does not match model",
        ));
    }
    let classes = &manifest
        .task
        .segmentation
        .as_ref()
        .ok_or_else(|| invalid("missing segmentation class map"))?
        .class_map;
    let images = inputs(&dir, manifest, input)?;
    let mut ids = HashSet::new();
    for image in &images {
        let id = &image.id;
        if id.is_empty()
            || id.contains('\\')
            || !Path::new(id)
                .components()
                .all(|c| matches!(c, Component::Normal(_)))
            || !ids.insert(id)
        {
            return Err(invalid(format!("unsafe or duplicate image id {id:?}")));
        }
    }
    if images.is_empty() {
        return Err(invalid("no images in segmentation cache index"));
    }
    let symlink = fs::symlink_metadata(out).is_ok_and(|meta| meta.file_type().is_symlink());
    if symlink
        || out.is_dir()
            && fs::read_dir(out)
                .map_err(|e| output_error(out, &e))?
                .next()
                .is_some()
    {
        return Err(invalid("use a new or empty --out directory for masks"));
    }
    // Distinct ids can map to clashing output paths, e.g. `a` -> `masks/a.png` and `a.png/b`.
    // Compare case-insensitively so `A` and `a` clash on case-insensitive filesystems too.
    let mut files = HashSet::new();
    let lowered: Vec<Vec<String>> = images
        .iter()
        .map(|image| {
            Path::new(&image.id)
                .iter()
                .map(|part| part.to_string_lossy().to_lowercase())
                .collect()
        })
        .collect();
    for parts in &lowered {
        let mut path = String::from("masks");
        for part in parts {
            path.push('/');
            path.push_str(part);
        }
        path.push_str(".png");
        if !files.insert(path) {
            return Err(invalid("mask paths conflict: two ids differ only by case"));
        }
    }
    for parts in &lowered {
        let mut prefix = String::from("masks");
        for part in &parts[..parts.len() - 1] {
            prefix.push('/');
            prefix.push_str(part);
            if files.contains(&prefix) {
                return Err(invalid(format!(
                    "mask path {prefix}.png conflicts with another output file"
                )));
            }
        }
    }
    // Compute every mask before writing, so a failed run leaves nothing behind.
    let mut rows = Vec::new();
    let mut masks = Vec::new();
    for chunk in images.chunks(64) {
        let keys: Vec<_> = chunk.iter().map(|image| image.key.as_str()).collect();
        let grids = cache.get_many(&keys).map_err(|e| invalid(e.to_string()))?;
        for (image, grid) in chunk.iter().zip(grids) {
            let grid = grid.ok_or_else(|| invalid(format!("cache miss\n{}", image.key)))?;
            let (width, height) = image.size;
            let pixels = segment::predict_mask(model, &grid, width, height).map_err(model_err)?;
            let mut counts = [0usize; 256];
            for &p in &pixels {
                counts[p as usize] += 1;
            }
            let fractions: BTreeMap<_, _> = classes
                .keys()
                .map(|&id| (id, counts[id as usize] as f64 / pixels.len() as f64))
                .collect();
            let mask = format!("masks/{}.png", image.id);
            let png =
                segment::encode_png(width, height, &pixels).map_err(|e| invalid(e.to_string()))?;
            masks.push((mask.clone(), png));
            rows.push(json!({"id": image.id, "width": width, "height": height, "mask": mask, "class_fractions": fractions}));
        }
    }
    let data = json!({"command":"predict", "class_map":classes, "rows":rows});
    let report = data.to_string();
    publish(out, &masks, report.as_bytes())?;
    print!("{}", render(&crate::REDACTOR.data(data, json_mode))?);
    Ok(())
}

/// Stage masks and predictions.json in a fresh sibling directory, then swap it into `--out`.
fn publish(out: &Path, masks: &[(String, Vec<u8>)], report: &[u8]) -> Result<(), CliError> {
    let Some(name) = out.file_name() else {
        return Err(invalid("--out must name a directory"));
    };
    let parent = out
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent).map_err(|e| output_error(parent, &e))?;
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let staging = parent.join(format!(
        ".{}.scm-tmp-{}-{nonce}",
        name.to_string_lossy(),
        std::process::id()
    ));
    fs::create_dir(&staging).map_err(|e| output_error(&staging, &e))?;
    let mut staged = StagedOut {
        dir: staging.clone(),
        published: false,
    };
    let masks_dir = staging.join("masks");
    for (index, (mask, png)) in masks.iter().enumerate() {
        let path = staging.join(mask);
        fs::create_dir_all(path.parent().unwrap_or(&masks_dir))
            .map_err(|e| output_error(&path, &e))?;
        exclusive_write(&path, png)?;
        #[cfg(debug_assertions)]
        if index == 0 && std::env::var_os("SCM_TEST_PREDICT_FAIL_AFTER_FIRST_MASK").is_some() {
            return Err(invalid("injected failure after the first staged mask"));
        }
        #[cfg(not(debug_assertions))]
        let _ = index;
    }
    exclusive_write(&staging.join("predictions.json"), report)?;
    // Re-check at publish time; remove_dir only succeeds on an empty directory.
    match fs::symlink_metadata(out) {
        Ok(meta) if meta.file_type().is_symlink() => {
            return Err(invalid("use a new or empty --out directory for masks"));
        }
        Ok(_) => fs::remove_dir(out).map_err(|e| output_error(out, &e))?,
        Err(_) => {}
    }
    fs::rename(&staging, out).map_err(|e| output_error(out, &e))?;
    staged.published = true;
    Ok(())
}

struct StagedOut {
    dir: PathBuf,
    published: bool,
}

impl Drop for StagedOut {
    fn drop(&mut self) {
        if !self.published {
            let _ = fs::remove_dir_all(&self.dir);
        }
    }
}
