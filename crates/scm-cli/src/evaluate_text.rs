//! Score an imported text dataset with the model encoder and embedding cache.

use std::collections::HashSet;
use std::path::Path;

use scm_core::{CliError, EncoderSpec, Modality};
use scm_models::Model;
use serde_json::Value;

use super::Table;

struct Item {
    digest: String,
    text: String,
    label: String,
}

pub(super) struct Encoded {
    pub table: Table,
    pub embedded: usize,
    pub skipped: usize,
    pub probe: Option<Probe>,
}

pub(super) struct Probe {
    encoder: scm_encoders::LoadedEncoder,
    text: String,
    row: ndarray::Array2<f64>,
}

impl Probe {
    pub(super) fn measure(
        &mut self,
        model: &Model,
        threads: Option<&str>,
    ) -> Result<Value, CliError> {
        let text = self.text.clone();
        let encoder =
            super::time_calls(|| self.encoder.embed_batch(&[text.as_str()]).map_err(failed))?;
        let head = super::time_calls(|| model.predict(self.row.view()).map_err(super::model_err))?;
        Ok(super::latency_body(threads, encoder, head))
    }
}

pub(super) fn matches(model: &Model, dataset: &Path) -> Result<bool, CliError> {
    if model.manifest.inference.input_modality != "text" || !dataset.join("dataset.json").is_file()
    {
        return Ok(false);
    }
    let spec = scm_data::dataset::read_spec(dataset)?;
    Ok(spec.modalities.len() == 1 && spec.modalities.contains_key("text"))
}

pub(super) fn encode(
    model: &Model,
    dataset: &Path,
    model_dir: Option<&Path>,
    cache: Option<&str>,
    registry: Option<&Path>,
    latency: bool,
    json_mode: bool,
) -> Result<Encoded, CliError> {
    let items = read_items(dataset)?;
    let fingerprint = model.manifest.encoders[0].fingerprint.clone();
    let root = scm_cache::cache_root(cache.unwrap_or(""));
    let cache = scm_cache::EmbeddingCache::open(&root, &fingerprint).map_err(store_err)?;
    crate::sweep_cmd::checkpoint()?;
    crate::progress::embed(json_mode, "evaluate", 0, items.len(), "start")?;
    let keys: Vec<&str> = items.iter().map(|item| item.digest.as_str()).collect();
    let mut found = cache.get_many(&keys).map_err(store_err)?;
    let misses: Vec<&Item> = items
        .iter()
        .zip(&found)
        .filter_map(|(item, row)| row.is_none().then_some(item))
        .collect();
    let mut loaded = None;
    let mut embedded = 0usize;
    if !misses.is_empty() || latency {
        require_ort()?;
        let dir = model_dir.ok_or_else(|| {
            CliError::new(
                "INVALID_INPUT",
                "pass --model-dir with the local ONNX directory",
            )
            .with_hint("Rust evaluate does not download encoder weights")
        })?;
        if !dir.is_dir() {
            return Err(CliError::new(
                "NOT_FOUND",
                format!("model directory not found: {}", dir.display()),
            ));
        }
        let spec = resolve_spec(model, &root, &fingerprint, registry)?;
        let mut encoder = scm_encoders::load_encoder(&spec, dir).map_err(failed)?;
        if !misses.is_empty() {
            embedded = write_cache(&root, &spec, &cache, &embed_misses(&mut encoder, &misses)?)?;
            found = cache.get_many(&keys).map_err(store_err)?;
        }
        if latency {
            loaded = Some(encoder);
        }
    }
    let table = table_from(model, &items, &found)?;
    let probe = loaded
        .map(|encoder| {
            let row =
                ndarray::Array2::from_shape_vec((1, table.width), table.x[..table.width].to_vec())
                    .map_err(|err| super::invalid(err.to_string()))?;
            Ok(Probe {
                encoder,
                text: items[0].text.clone(),
                row,
            })
        })
        .transpose()?;
    crate::progress::embed(json_mode, "evaluate", items.len(), items.len(), "done")?;
    Ok(Encoded {
        embedded,
        skipped: items.len() - embedded,
        table,
        probe,
    })
}

fn read_items(dataset: &Path) -> Result<Vec<Item>, CliError> {
    let spec = scm_data::dataset::read_spec(dataset)?;
    let column = spec
        .modalities
        .get("text")
        .map(String::as_str)
        .unwrap_or("text");
    let table = scm_data::dataset::read_items_table(dataset)?;
    let text = table
        .text_column(column)
        .ok_or_else(|| super::invalid(format!("items.parquet is missing column [{column:?}]")))?;
    let hashes = table
        .text_column("content_sha256")
        .ok_or_else(|| super::invalid("items.parquet is missing column ['content_sha256']"))?;
    let labels = &table
        .column("label")
        .ok_or_else(|| super::invalid("missing label column"))?
        .values;
    let excluded: HashSet<_> = scm_data::dataset::read_excluded(dataset)?
        .into_iter()
        .collect();
    let mut items = Vec::new();
    for (index, (id, (cell, digest))) in table
        .item_ids()
        .iter()
        .zip(text.iter().zip(hashes))
        .enumerate()
    {
        if excluded.contains(id) {
            continue;
        }
        let digest = digest.trim().to_ascii_lowercase();
        if digest.len() != 64
            || !digest.bytes().all(|byte| byte.is_ascii_hexdigit())
            || scm_core::content_hash_text(cell) != digest
        {
            return Err(super::invalid(format!(
                "item {id:?} content_sha256 does not match"
            )));
        }
        items.push(Item {
            digest,
            text: cell.clone(),
            label: label_at(labels, index)?,
        });
    }
    if items.is_empty() {
        return Err(super::invalid(format!(
            "dataset {} has no items to embed",
            dataset.display()
        )));
    }
    Ok(items)
}

fn label_at(column: &scm_data::ColumnValues, index: usize) -> Result<String, CliError> {
    match column {
        scm_data::ColumnValues::Text(values) if !values[index].is_empty() => {
            Ok(values[index].clone())
        }
        scm_data::ColumnValues::Float(values) => serde_json::Number::from_f64(values[index])
            .map(|number| number.to_string())
            .ok_or_else(|| super::invalid("item label must be a string or number")),
        scm_data::ColumnValues::Text(_) => {
            Err(super::invalid("item label must be a string or number"))
        }
    }
}

fn table_from(
    model: &Model,
    items: &[Item],
    found: &[Option<Vec<f32>>],
) -> Result<Table, CliError> {
    if found.iter().any(Option::is_none) {
        return Err(CliError::new(
            "TRAIN_FAILED",
            "cache miss after embedding the dataset",
        ));
    }
    let width = found
        .first()
        .and_then(|row| row.as_ref())
        .map_or(0, Vec::len);
    let expect = model.manifest.encoders[0].dim as usize;
    if width == 0 || width != expect || found.iter().any(|row| row.as_ref().unwrap().len() != width)
    {
        return Err(super::invalid(format!(
            "cached vector dim {width} does not match encoder dim {expect}"
        )));
    }
    let mut x = Vec::with_capacity(items.len() * width);
    for row in found {
        x.extend(row.as_ref().unwrap().iter().copied().map(f64::from));
    }
    Ok(Table {
        rows: items.len(),
        width,
        x,
        labels: items.iter().map(|item| item.label.clone()).collect(),
    })
}

fn resolve_spec(
    model: &Model,
    root: &Path,
    fingerprint: &str,
    registry: Option<&Path>,
) -> Result<EncoderSpec, CliError> {
    let recorded = root.join(fingerprint).join("spec.json");
    let spec = if recorded.is_file() {
        let text = std::fs::read_to_string(&recorded).map_err(|err| {
            super::invalid(format!("could not read {}: {err}", recorded.display()))
        })?;
        serde_json::from_str(&text)
            .map_err(|err| super::invalid(format!("invalid encoder spec: {err}")))?
    } else {
        let path = crate::embed::registry_path(registry)?;
        let specs = scm_encoders::load_registry(&path).map_err(crate::embed::core_err)?;
        scm_encoders::lookup_encoder(&specs, &model.manifest.encoders[0].name)
            .map_err(crate::embed::core_err)?
            .clone()
    };
    let live = spec
        .fingerprint()
        .map_err(|err| super::invalid(err.to_string()))?;
    let encoder = &model.manifest.encoders[0];
    if spec.modality != Modality::Text
        || spec.name != encoder.name
        || live != fingerprint
        || spec.dim != encoder.dim
    {
        return Err(super::invalid(
            "encoder fingerprint does not match the model",
        ));
    }
    Ok(spec)
}

fn embed_misses(
    encoder: &mut scm_encoders::LoadedEncoder,
    pending: &[&Item],
) -> Result<Vec<(String, Vec<f32>)>, CliError> {
    let mut out = Vec::with_capacity(pending.len());
    for chunk in pending.chunks(32) {
        let texts: Vec<&str> = chunk.iter().map(|item| item.text.as_str()).collect();
        crate::sweep_cmd::checkpoint()?;
        let batch = encoder.embed_batch(&texts).map_err(failed)?;
        if batch.nrows() != chunk.len() {
            return Err(CliError::new(
                "INTERNAL",
                "encoder returned a different row count",
            ));
        }
        for (item, row) in chunk.iter().zip(batch.rows()) {
            out.push((item.digest.clone(), row.to_vec()));
        }
    }
    Ok(out)
}

fn write_cache(
    root: &Path,
    spec: &EncoderSpec,
    cache: &scm_cache::EmbeddingCache,
    vectors: &[(String, Vec<f32>)],
) -> Result<usize, CliError> {
    crate::embed::write_spec(&root.join(cache.fingerprint()), spec)?;
    let info = scm_encoders::encoder_info(spec);
    let created = crate::embed::utc_now();
    let pairs: Vec<(&str, &[f32])> = vectors
        .iter()
        .map(|(key, row)| (key.as_str(), row.as_slice()))
        .collect();
    Ok(cache
        .put_many(
            &pairs,
            &scm_cache::Put {
                backend: &info.backend,
                backend_version: &info.backend_version,
                created_at: &created,
                shard_id: None,
            },
        )
        .map_err(store_err)?
        .map_or(0, |_| pairs.len()))
}

fn require_ort() -> Result<(), CliError> {
    if cfg!(all(feature = "ort", not(windows))) {
        Ok(())
    } else {
        Err(CliError::new(
            "NOT_IMPLEMENTED",
            "ONNX Runtime encoders are not built on this target / without the `ort` feature",
        )
        .with_hint("Build on Linux or macOS without --no-default-features"))
    }
}

fn failed(err: scm_core::Error) -> CliError {
    if let scm_core::Error::NotImplemented(message) = err {
        return CliError::new("NOT_IMPLEMENTED", message)
            .with_hint("This feature is planned for a future release");
    }
    CliError::new("TRAIN_FAILED", err.to_string())
}

fn store_err(err: scm_cache::Error) -> CliError {
    CliError::new("TRAIN_FAILED", err.to_string())
}
