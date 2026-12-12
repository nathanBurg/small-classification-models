//! For item i and patch (r, c), p = r * grid_w + c. Its features are
//! cache[items[i].content_sha256][p * patch_dim .. (p + 1) * patch_dim].
//! Read the target and confidence at labels[i, p] and majority_share[i, p].
//! Use items[i].item_id as the group key for image-grouped folds.

use super::{Args, Item, Report, absolute, core_err, image, train};
use scm_core::durable::atomic_replace_bytes;
use scm_core::{CliError, DatasetSpec, EncoderSpec, Modality, Pooling};
use scm_data::dataset::{read_excluded, read_items_table, segmentation_labels::append_png_labels};
use scm_encoders::{LoadedEncoder, PatchGrid, PatchLayout};
use scm_models::segment::{GRID_FORMAT, INPUT, configure_encoder};
use serde_json::{Value, json};
use std::{collections::HashSet, fs, path::Path};

const LABEL_FORMAT: &str = "scm-seg-labels-v1";
const IGNORE: u32 = 255;

fn invalid(message: impl Into<String>) -> CliError {
    CliError::new("INVALID_INPUT", message)
}

pub(super) fn run(
    args: &Args<'_>,
    dir: &Path,
    dataset: &DatasetSpec,
    device: &str,
) -> Result<Value, CliError> {
    super::require_ort()?;
    let registry =
        scm_encoders::load_registry(&super::registry_path(args.registry)?).map_err(core_err)?;
    let mut spec = scm_encoders::lookup_encoder(&registry, args.encoder)
        .map_err(core_err)?
        .clone();
    let (patch, registers) = match (&spec.modality, spec.name.as_str()) {
        (Modality::Image, "dinov2-small" | "dinov2-base") => (14, 0),
        (Modality::Image, "dinov2-small-reg") => (14, 4),
        (Modality::Image, "dinov3-vits16") => (16, 4),
        _ => {
            return Err(invalid(format!(
                "{}: segmentation embed needs an image encoder with patch grids: dinov2-small, dinov2-base, dinov2-small-reg or dinov3-vits16",
                args.encoder
            )));
        }
    };
    configure_encoder(&mut spec);
    let layout = expected_layout(&spec, patch, registers)?;
    let inference = layout.segmentation_inference().map_err(core_err)?;
    let patches = layout.grid_h * layout.grid_w;
    let fingerprint = spec.fingerprint().map_err(|err| invalid(err.to_string()))?;
    let mut row_spec = spec.clone();
    // Cache rows store P × D floats. Encoder and CLI dim still describe D.
    row_spec.dim = spec
        .dim
        .checked_mul(patches as u32)
        .ok_or_else(|| invalid("grid row width exceeds u32"))?;
    let version = dataset
        .version
        .strip_prefix("sha256:")
        .filter(|version| {
            version.len() == 64
                && version
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        })
        .ok_or_else(|| invalid("invalid segmentation dataset version"))?;
    let target = dataset
        .task
        .segmentation
        .as_ref()
        .filter(|target| {
            !target.class_map.is_empty() && target.ignore_index.unwrap_or(IGNORE) == IGNORE
        })
        .ok_or_else(|| invalid("segmentation embed requires a class_map and ignore_index 255"))?;
    if dataset.modalities.len() != 1
        || dataset.modalities.get("image").map(String::as_str) != Some("image")
    {
        return Err(invalid(
            "segmentation embed requires modalities {\"image\": \"image\"}",
        ));
    }
    let content_root = image::content_root(dataset)?;
    let table = read_items_table(dir)?;
    let excluded = read_excluded(dir)?;
    let column = |name: &str| {
        table
            .text_column(name)
            .ok_or_else(|| invalid(format!("missing column {name}")))
    };
    let (images, keys, masks, mask_keys) = (
        column("image")?,
        column("content_sha256")?,
        column("mask")?,
        column("label")?,
    );
    let ids = table.item_ids();
    let mut rows: Vec<_> = (0..table.len())
        .filter(|&i| excluded.binary_search(&ids[i]).is_err())
        .collect();
    rows.sort_unstable_by(|&a, &b| ids[a].cmp(&ids[b]));
    if rows.is_empty() {
        return Err(train("dataset has no items to embed"));
    }
    let root = scm_cache::cache_root(args.cache.unwrap_or(""));
    let cache = scm_cache::EmbeddingCache::open(&root, &fingerprint).map_err(super::cache_err)?;
    let job = format!("embed-{}", spec.name);
    crate::sweep_cmd::checkpoint()?;
    crate::progress::embed(args.json_mode, &job, 0, rows.len(), "start")?;
    let mut encoder =
        scm_encoders::load_encoder(&spec, super::model_dir(args)?).map_err(super::load_err)?;
    let info = encoder.info();
    let grid_dir = root.join(&fingerprint);
    let metadata_path = grid_dir.join("segmentation.json");
    let metadata = json!({
        "format": GRID_FORMAT, "encoder": spec.name, "patch_dim": layout.dim,
        "row_layout": "flat_patch_row_major", "label_rule": "majority_non_ignore_tie_lowest_index",
        "mask_resize": "nearest", "ignore_index": IGNORE, "inference": inference,
    });
    match fs::read(&metadata_path) {
        Ok(bytes) if serde_json::from_slice::<Value>(&bytes).ok().as_ref() == Some(&metadata) => {}
        Ok(_) => {
            return Err(invalid(
                "embedding cache belongs to a different segmentation layout",
            ));
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            write_json(&metadata_path, &metadata)?
        }
        Err(err) => return Err(train(err)),
    }
    let n_patches = rows.len() * patches;
    let items = json!(
        rows.iter()
            .map(|&i| json!({
                "item_id": ids[i], "content_sha256": keys[i], "mask_sha256": mask_keys[i],
            }))
            .collect::<Vec<_>>()
    );
    let items_sha256 = scm_core::fingerprint(&items).map_err(train)?;
    let mut index = json!({
        "format": LABEL_FORMAT, "dataset_version": dataset.version, "encoder": spec.name,
        "encoder_fingerprint": fingerprint, "items": items, "dimensions": {},
    });
    let header = json!({
        "format": LABEL_FORMAT, "dataset_version": dataset.version, "encoder_fingerprint": fingerprint,
        "n_items": rows.len().to_string(), "grid_h": layout.grid_h.to_string(),
        "grid_w": layout.grid_w.to_string(), "patch_dim": layout.dim.to_string(),
        "ignore_index": IGNORE.to_string(), "items_sha256": items_sha256,
    });
    let mut labels_file = label_container([rows.len(), patches], header)?;
    let payload = labels_file.len() - 5 * n_patches;
    let mut errors = Vec::new();
    let mut n_embedded = 0;
    let batch_size = (args.batch_size as usize).max(1);
    for (batch, chunk) in rows.chunks(batch_size).enumerate() {
        crate::sweep_cmd::checkpoint()?;
        let chunk_keys: Vec<_> = chunk.iter().map(|&i| keys[i].as_str()).collect();
        let hits: Vec<_> = cache
            .get_many(&chunk_keys)
            .map_err(super::cache_err)?
            .into_iter()
            .map(|row| row.is_some())
            .collect();
        let mut ready = Vec::new();
        let mut pending = HashSet::new();
        for (offset, (&i, hit)) in chunk.iter().zip(hits).enumerate() {
            let item = Item {
                id: ids[i].clone(),
                digest: keys[i].clone(),
                cell: images[i].clone(),
            };
            let mut prepare = || -> Result<Vec<u8>, String> {
                let bytes = image::content_bytes(
                    &content_root,
                    &item.cell,
                    &item.digest,
                    &item.id,
                    "image",
                )?;
                let (width, height) = scm_encoders::image::decode_rgb(&bytes)
                    .map_err(|err| err.to_string())?
                    .dimensions();
                let to_u32 = |n: usize| {
                    u32::try_from(n).map_err(|_| "image dimension exceeds u32".to_string())
                };
                let dimensions = (to_u32(width)?, to_u32(height)?);
                index["dimensions"][&item.digest] = json!(dimensions);
                let mask = image::content_bytes(
                    &content_root,
                    &masks[i],
                    &mask_keys[i],
                    &item.id,
                    "mask",
                )?;
                let (mut labels, mut shares) =
                    (Vec::with_capacity(patches), Vec::with_capacity(patches));
                append_png_labels(&mask, dimensions, target, patch, &mut labels, &mut shares)?;
                let start = (batch * batch_size + offset) * patches;
                labels_file[payload + start..payload + start + patches].copy_from_slice(&labels);
                let share_start = payload + n_patches + 4 * start;
                for (out, share) in labels_file[share_start..share_start + 4 * patches]
                    .chunks_exact_mut(4)
                    .zip(shares)
                {
                    out.copy_from_slice(&share.to_le_bytes());
                }
                Ok(bytes)
            };
            match prepare() {
                Ok(bytes) if !hit && pending.insert(keys[i].as_str()) => {
                    ready.push((keys[i].as_str(), bytes))
                }
                Ok(_) => {}
                Err(message) => errors.push(image::ItemError::new(&item, message)),
            }
        }
        let payloads: Vec<_> = ready.iter().map(|(_, bytes)| bytes.as_slice()).collect();
        let grids = encode(&mut encoder, &payloads)?;
        let pairs = checked_rows(&ready, &grids, layout)?;
        n_embedded += super::store(
            &root,
            &row_spec,
            &cache,
            &pairs,
            (&info.backend, &info.backend_version),
        )?;
        crate::progress::embed(
            args.json_mode,
            &job,
            batch * batch_size + chunk.len(),
            rows.len(),
            "batch",
        )?;
    }
    let label_dir = grid_dir.join("segmentation").join(version);
    let labels_path = label_dir.join("labels.safetensors");
    if errors.is_empty() {
        write_json(&label_dir.join("items.json"), &index)?;
        atomic_replace_bytes(&labels_path, &labels_file).map_err(train)?;
    }
    super::finish(
        args,
        dir,
        dataset,
        device,
        Report {
            spec,
            fingerprint,
            root,
            modality: "image",
            n_items: rows.len(),
            n_embedded,
            errors,
        },
        json!({
            "pooling": Pooling::PatchGrid, "grid_h": layout.grid_h, "grid_w": layout.grid_w,
            "patch_dim": layout.dim, "row_dim": row_spec.dim, "n_patches": n_patches,
            "labels_path": absolute(&labels_path), "segmentation_metadata_path": absolute(&metadata_path),
        }),
    )
}

// S3 validates the runtime layout when loading the model. Derive the same
// layout for cache-only runs, which never call embed_image_grids.
fn expected_layout(
    spec: &EncoderSpec,
    patch: usize,
    registers: usize,
) -> Result<PatchLayout, CliError> {
    let registers = spec
        .extra
        .as_ref()
        .and_then(|extra| extra.get("n_register_tokens"))
        .filter(|_| patch == 14)
        .map_or(Ok(registers), |value| {
            value
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| invalid("invalid extra.n_register_tokens"))
        })?;
    let tokens = ((INPUT / patch).pow(2) + 1)
        .checked_add(registers)
        .ok_or_else(|| invalid("patch grid token count overflows usize"))?;
    scm_encoders::patch_layout(spec, INPUT, INPUT, tokens, spec.dim as usize).map_err(core_err)
}

fn encode(encoder: &mut LoadedEncoder, images: &[&[u8]]) -> Result<Vec<PatchGrid>, CliError> {
    if images.is_empty() {
        return Ok(Vec::new());
    }
    match encoder.embed_image_grids(images) {
        Err(_) if images.len() > 1 => {
            let mut grids = Vec::with_capacity(images.len());
            for image in images {
                grids.extend(encoder.embed_image_grids(&[image]).map_err(train)?);
            }
            Ok(grids)
        }
        encoded => encoded.map_err(train),
    }
}

fn checked_rows<'a>(
    ready: &[(&'a str, Vec<u8>)],
    grids: &'a [PatchGrid],
    layout: PatchLayout,
) -> Result<Vec<(&'a str, &'a [f32])>, CliError> {
    if grids.len() != ready.len() {
        return Err(train("encoder returned a different grid count"));
    }
    ready
        .iter()
        .zip(grids)
        .map(|((key, _), grid)| {
            if grid.layout() != layout {
                return Err(invalid("encoder returned a different segmentation layout"));
            }
            let values = grid
                .values()
                .as_slice()
                .ok_or_else(|| train("grid is not row-major"))?;
            Ok((*key, values))
        })
        .collect()
}

fn write_json(path: &Path, value: &Value) -> Result<(), CliError> {
    atomic_replace_bytes(path, &serde_json::to_vec(value).map_err(train)?).map_err(train)
}

fn label_container(shape: [usize; 2], metadata: Value) -> Result<Vec<u8>, CliError> {
    let n = shape[0] * shape[1];
    let end = 5 * n;
    let mut header = serde_json::to_vec(&json!({
        "__metadata__": metadata,
        "labels": {"dtype": "U8", "shape": shape, "data_offsets": [0, n]},
        "majority_share": {"dtype": "F32", "shape": shape, "data_offsets": [n, end]},
    }))
    .map_err(train)?;
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut out = Vec::with_capacity(8 + header.len() + end);
    out.extend((header.len() as u64).to_le_bytes());
    out.extend(header);
    out.resize(out.len() + end, 0);
    Ok(out)
}
