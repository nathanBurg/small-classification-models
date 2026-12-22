use ndarray::Array2;
use scm_cache::EmbeddingCache;
use serde::Deserialize;

use super::{
    Args, Item, Report, cache_err, core_err, encoder_info, load_err, model_dir, store, train,
};
use crate::leaderboard_cmd::Ordered;
use crate::train_cmd::encoding::{cache_key, fit, fit_key};
use scm_core::{CliError, DatasetSpec, EncoderSpec, Modality, fingerprint};
use serde_json::json;
use std::{fs, path::Path};

const PARTS: [(&str, &str, Modality); 4] = [
    ("audio", "clap-htsat", Modality::Audio),
    ("image", "dinov2-small", Modality::Image),
    ("tabular", "tabular-passthrough", Modality::Tabular),
    ("text", "minilm-l6", Modality::Text),
];

pub(super) type Encode = fn(&Args<'_>, &EncoderSpec, &[&Item]) -> Result<Vec<Vec<f32>>, CliError>;

#[derive(Deserialize)]
struct Modalities {
    modalities: Ordered<String>,
}

pub(super) fn run(
    args: &Args<'_>,
    dir: &Path,
    dataset: &DatasetSpec,
    mut spec: EncoderSpec,
    registry: &[EncoderSpec],
    encode: Encode,
) -> Result<Report, CliError> {
    let fusion = spec.modality == Modality::Multimodal;
    let parts: Vec<_> = PARTS
        .iter()
        .filter(|(m, _, _)| dataset.modalities.contains_key(*m))
        .collect();
    if fusion {
        let Modalities {
            modalities: Ordered(ordered),
        } = serde_json::from_slice(&fs::read(dir.join("dataset.json")).map_err(train)?)
            .map_err(train)?;
        let order: Vec<_> = ordered.iter().map(|(name, _)| name.as_str()).collect();
        if parts.len() < 2 || !order.iter().copied().eq(parts.iter().map(|part| part.0)) {
            return Err(train(format!(
                "fusion components do not match dataset modalities {}",
                order.join(", ")
            )));
        }
        if dataset.modalities.contains_key("audio") {
            return Err(CliError::not_implemented("audio encoders"));
        }
    } else if dataset.modalities.len() != 1 || !dataset.modalities.contains_key("tabular") {
        return Err(CliError::new(
            "INVALID_INPUT",
            "tabular encoder embeds tabular datasets",
        ));
    }
    let table = if fusion {
        scm_data::dataset::read_items_table(dir)?
    } else {
        scm_data::read_items(&dir.join("items.parquet")).map_err(train)?
    };
    let excluded = scm_data::dataset::read_excluded(dir)?;
    let rows: Vec<_> = table
        .item_ids()
        .iter()
        .enumerate()
        .filter(|(_, id)| excluded.binary_search(id).is_err())
        .collect();
    if rows.is_empty() {
        return Err(train(format!(
            "dataset {} has no items to embed",
            dir.display()
        )));
    }
    let column = |name: &str| {
        table
            .text_column(name)
            .ok_or_else(|| train(format!("items.parquet is missing column {name:?}")))
    };
    let combined = column("content_sha256")?;
    let base = scm_cache::cache_root(args.cache.unwrap_or(""));
    let job = format!("embed-{}", spec.name);
    crate::sweep_cmd::checkpoint()?;
    crate::progress::embed(args.json_mode, &job, 0, rows.len(), "start")?;

    let mut blocks = Vec::new();
    let mut descriptors = Vec::new();
    let mut width = 0_u32;
    for &(modality, name, ref expected) in parts {
        let mut part = if fusion {
            scm_encoders::lookup_encoder(registry, name).map_err(core_err)?
        } else {
            &spec
        }
        .clone();
        if &part.modality != expected {
            return Err(train(format!(
                "fusion component {name} must have modality {modality}"
            )));
        }
        if modality == "image" {
            return Err(CliError::not_implemented("image components in fusion"));
        }
        let cells = column(&dataset.modalities[modality])?;
        let hashes = if fusion {
            column(&format!("content_sha256__{modality}"))?
        } else {
            combined
        };
        let items: Vec<_> = rows
            .iter()
            .map(|&(index, id)| Item {
                id: id.clone(),
                cell: cells[index].clone(),
                digest: hashes[index].trim().to_ascii_lowercase(),
            })
            .collect();
        let (token, fitted) = if modality == "tabular" {
            let cells = items.iter().map(|item| item.cell.as_str());
            let fitted = fit(cells, dataset.task.task_type, |index, row| {
                let item = &items[index];
                if fingerprint(row).map_err(train)? != item.digest {
                    return Err(train(format!(
                        "content_sha256 does not match tabular row {}",
                        item.id
                    )));
                }
                Ok(())
            })?;
            part.dim = u32::try_from(fitted.vectors[0].len()).map_err(train)?;
            (
                fit_key(&fitted.columns, &fitted.means, &fitted.scales),
                Some(fitted.vectors),
            )
        } else {
            (String::new(), None)
        };

        let root = base.join(&token);
        let fingerprint = part.fingerprint().map_err(train)?;
        let cache = EmbeddingCache::open(&root, &fingerprint).map_err(cache_err)?;
        let keys: Vec<_> = items.iter().map(|item| item.digest.as_str()).collect();
        let mut vectors = cache.get_many(&keys).map_err(cache_err)?;
        let pending: Vec<_> = vectors
            .iter()
            .enumerate()
            .filter_map(|(i, hit)| hit.is_none().then_some(i))
            .collect();
        let info = encoder_info(&part);
        let backend = (info.backend.as_str(), info.backend_version.as_str());
        for item in &items {
            if item.cell.trim().is_empty() {
                return Err(CliError::new(
                    "INVALID_INPUT",
                    format!("row {} column {modality} is empty", item.id),
                ));
            }
            if modality == "text" && scm_core::content_hash_text(&item.cell) != item.digest {
                return Err(train(format!(
                    "content_sha256 does not match text for {}",
                    item.id
                )));
            }
        }
        let encoded = if let Some(fitted) = fitted {
            fitted
                .into_iter()
                .zip(&vectors)
                .filter_map(|(row, hit)| hit.is_none().then_some(row))
                .collect()
        } else {
            let missing: Vec<_> = pending.iter().map(|&index| &items[index]).collect();
            encode(args, &part, &missing)?
        };
        if encoded.len() != pending.len() {
            return Err(train("encoder returned a different row count"));
        }
        let pairs: Vec<_> = pending
            .iter()
            .zip(&encoded)
            .map(|(&index, row)| (keys[index], row.as_slice()))
            .collect();
        let mut n_embedded = 0;
        for chunk in pairs.chunks(args.batch_size as usize) {
            n_embedded += store(&root, &part, &cache, chunk, backend)?;
        }
        if !fusion {
            return Ok(Report {
                spec: part,
                fingerprint,
                root,
                modality: "tabular",
                n_items: rows.len(),
                n_embedded,
                errors: Vec::new(),
            });
        }
        width = width
            .checked_add(part.dim)
            .ok_or_else(|| train("fusion width overflow"))?;
        descriptors.push(
            json!({"name": part.name, "fingerprint": fingerprint, "dim": part.dim, "fit": token}),
        );
        for (index, vector) in pending.into_iter().zip(encoded) {
            vectors[index] = Some(vector);
        }
        let matrix = Array2::from_shape_vec(
            (rows.len(), part.dim as usize),
            vectors.into_iter().flatten().flatten().collect(),
        )
        .map_err(train)?;
        blocks.push(scm_embed::l2_normalize_with_floor(matrix.view(), 1e-12).map_err(train)?);
    }
    spec.dim = width;
    let views: Vec<_> = blocks.iter().map(Array2::view).collect();
    let fused = scm_embed::fuse_concat(&views).map_err(train)?;
    if fused.ncols() != spec.dim as usize {
        return Err(train(format!(
            "fused width {} does not match encoder dim {}",
            fused.ncols(),
            spec.dim
        )));
    }
    let root = base.join(cache_key(&json!({"parts": descriptors})));
    let fingerprint = spec.fingerprint().map_err(train)?;
    let cache = EmbeddingCache::open(&root, &fingerprint).map_err(cache_err)?;
    let keys: Vec<_> = rows
        .iter()
        .map(|(index, _)| combined[*index].as_str())
        .collect();
    let hits = cache.get_many(&keys).map_err(cache_err)?;
    let pairs: Vec<_> = keys
        .iter()
        .zip(hits)
        .zip(fused.axis_iter(ndarray::Axis(0)))
        .filter(|((_, hit), _)| hit.is_none())
        .map(|((&key, _), row)| (key, row.to_slice().expect("contiguous fused row")))
        .collect();
    let n_embedded = store(&root, &spec, &cache, &pairs, ("fusion", "1"))?;
    Ok(Report {
        spec,
        fingerprint,
        root,
        modality: "fusion",
        n_items: rows.len(),
        n_embedded,
        errors: Vec::new(),
    })
}

pub(super) fn encode_onnx(
    args: &Args<'_>,
    spec: &EncoderSpec,
    pending: &[&Item],
) -> Result<Vec<Vec<f32>>, CliError> {
    let dir = model_dir(args, spec)?;
    if pending.is_empty() {
        return Ok(Vec::new());
    }
    let mut encoder = scm_encoders::load_encoder(spec, &dir).map_err(load_err)?;
    Ok(
        super::encode_pending(&mut encoder, pending, args.batch_size as usize)?
            .into_iter()
            .map(|(_, row)| row)
            .collect(),
    )
}
