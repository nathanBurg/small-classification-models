//! Score imported datasets from the embedding cache, encoding missing text live.

use std::collections::HashSet;
use std::path::Path;

use scm_core::{CliError, DatasetSpec, EncoderSpec, Modality, TaskType};
use scm_models::Model;
use serde_json::Value;

use super::Table;

struct Item {
    digest: String,
    index: usize,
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

pub(super) fn non_tabular_spec(dataset: &Path) -> Result<Option<DatasetSpec>, CliError> {
    if !dataset.join("dataset.json").is_file() {
        return Ok(None);
    }
    let spec = scm_data::dataset::read_spec(dataset)?;
    let tabular = spec.modalities.len() == 1 && spec.modalities.contains_key("tabular");
    Ok((!tabular).then_some(spec))
}

pub(super) fn encode(
    model: &Model,
    dataset: &Path,
    spec: &DatasetSpec,
    opts: &super::Run<'_>,
) -> Result<Encoded, CliError> {
    let super::Run {
        model_dir,
        cache: cache_dir,
        registry,
        latency,
        json_mode,
        ..
    } = *opts;
    let task = spec.task.task_type;
    if task != model.manifest.task.task_type {
        return Err(super::invalid(format!(
            "dataset task {} does not match model task {}",
            task.name(),
            model.manifest.task.task_type.name()
        )));
    }
    if !matches!(
        task,
        TaskType::Classification | TaskType::Regression | TaskType::Multilabel
    ) {
        return Err(super::unsupported(task.name()));
    }
    let table = scm_data::dataset::read_items_table(dataset)?;
    let texts = if model.manifest.inference.input_modality == "text" && spec.modalities.len() == 1 {
        spec.modalities
            .get("text")
            .and_then(|column| table.text_column(column))
    } else {
        None
    };
    let items = read_items(dataset, &table, texts, task)?;
    let fingerprint = &model.manifest.encoders[0].fingerprint;
    let mut root = scm_cache::cache_root(cache_dir.unwrap_or(""));
    if spec.modalities.len() > 1 {
        // Fused vectors from scm embed live under a fit-specific subdirectory.
        root = crate::learning_curve::resolve_fingerprint_root(root, fingerprint)?;
    }
    let cache_error = |err| super::invalid(format!("cache for encoder {fingerprint}: {err}"));
    let cache = scm_cache::EmbeddingCache::open(&root, fingerprint).map_err(cache_error)?;
    crate::sweep_cmd::checkpoint()?;
    crate::progress::embed(json_mode, "evaluate", 0, items.len(), "start")?;
    let keys: Vec<&str> = items.iter().map(|item| item.digest.as_str()).collect();
    let mut found = cache.get_many(&keys).map_err(cache_error)?;
    let misses: Vec<&Item> = items
        .iter()
        .zip(&found)
        .filter_map(|(item, row)| row.is_none().then_some(item))
        .collect();
    if texts.is_none() {
        if let Some(item) = misses.first() {
            let message = format!(
                "cache miss for encoder fingerprint {fingerprint}: missing embedding for {} in {}",
                item.digest,
                root.display()
            );
            if cache_dir.is_some() {
                if !root.join(fingerprint).is_dir() {
                    return Err(super::invalid(format!(
                        "missing encoder fingerprint {fingerprint} in {}",
                        root.display()
                    )));
                }
                return Err(super::invalid(message));
            }
            return Err(CliError::new("NOT_IMPLEMENTED", message)
                .with_hint("Run scm embed with the model's encoder first or pass --cache DIR with the cached embeddings"));
        }
    }
    let mut loaded = None;
    let mut embedded = 0usize;
    if !misses.is_empty() || latency {
        let texts = texts.ok_or_else(|| {
            super::invalid("--latency requires raw tabular data or an imported text dataset")
        })?;
        require_ort()?;
        let local_dir = model_dir
            .map(crate::encoders::local_model_dir)
            .transpose()?;
        let spec = resolve_spec(model, &root, fingerprint, registry, local_dir.is_some())?;
        let dir = match local_dir {
            Some(dir) => dir,
            None => crate::encoders::cached_model_dir(&spec)?,
        };
        let mut encoder = scm_encoders::load_encoder(&spec, &dir).map_err(failed)?;
        if !misses.is_empty() {
            let vectors = embed_misses(&mut encoder, &misses, texts)?;
            embedded = write_cache(&root, &spec, &cache, &vectors)?;
            found = cache.get_many(&keys).map_err(store_err)?;
        }
        if latency {
            loaded = Some((encoder, texts[items[0].index].clone()));
        }
    }
    let table = table_from(model, &items, &found)?;
    let probe = loaded
        .map(|(encoder, text)| {
            let row =
                ndarray::Array2::from_shape_vec((1, table.width), table.x[..table.width].to_vec())
                    .map_err(|err| super::invalid(err.to_string()))?;
            Ok(Probe { encoder, text, row })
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

fn read_items(
    dataset: &Path,
    table: &scm_data::ItemsTable,
    texts: Option<&[String]>,
    task: TaskType,
) -> Result<Vec<Item>, CliError> {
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
    for (index, (id, digest)) in table.item_ids().iter().zip(hashes).enumerate() {
        if excluded.contains(id) {
            continue;
        }
        if texts.is_some_and(|values| scm_core::content_hash_text(&values[index]) != *digest) {
            return Err(super::invalid(format!(
                "item {id:?} content_sha256 does not match"
            )));
        }
        items.push(Item {
            digest: digest.clone(),
            index,
            label: crate::sweep_embed::label_at(labels, index, task)?,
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
    local_weights: bool,
) -> Result<EncoderSpec, CliError> {
    let recorded = root.join(fingerprint).join("spec.json");
    // Download URLs and file pins come from the registry.
    let spec = if local_weights && recorded.is_file() {
        let text = std::fs::read_to_string(&recorded).map_err(|err| {
            super::invalid(format!("could not read {}: {err}", recorded.display()))
        })?;
        serde_json::from_str(&text)
            .map_err(|err| super::invalid(format!("invalid encoder spec: {err}")))?
    } else {
        let specs = crate::encoders::load_merged(registry)?;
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
    texts: &[String],
) -> Result<Vec<(String, Vec<f32>)>, CliError> {
    let mut out = Vec::with_capacity(pending.len());
    for chunk in pending.chunks(32) {
        let texts: Vec<&str> = chunk
            .iter()
            .map(|item| texts[item.index].as_str())
            .collect();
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
