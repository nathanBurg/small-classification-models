use ndarray::Array2;
use safetensors::Dtype;
use scm_core::{CliError, TaskType};
use scm_models::{Model, PredictionBatch};
use serde_json::{Value, json};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};

#[path = "predict_segmentation.rs"]
mod segmentation;

pub struct CacheInput<'a> {
    pub root: Option<&'a str>,
    pub keys: Option<&'a str>,
    pub items: &'a [String],
}

pub fn run(
    model_dir: &Path,
    embeddings: Option<&Path>,
    left: Option<&Path>,
    right: Option<&Path>,
    cache: CacheInput<'_>,
    output: Option<&Path>,
    json_mode: bool,
) -> Result<(), CliError> {
    if cache.root.is_some() && (embeddings.is_some() || left.is_some() || right.is_some()) {
        return Err(invalid(
            "--cache cannot be combined with --embeddings, --left, or --right",
        ));
    }
    let hint = "Pass a directory that contains manifest.json";
    // Loading a missing model can restore a dead writer's backup.
    let recovered = if !model_dir.exists() && !model_dir.is_symlink() {
        Model::load_for_predict(model_dir).ok()
    } else {
        None
    };
    if !model_dir.is_dir() {
        let message = format!("Model not found: {}", model_dir.display());
        return Err(if model_dir.is_file() {
            invalid(format!("Model is not a directory: {}", model_dir.display())).with_hint(hint)
        } else {
            CliError::new("NOT_FOUND", message).with_hint(hint)
        });
    }
    let nested = if model_dir
        .join("manifest.json")
        .symlink_metadata()
        .is_err_and(|err| err.kind() == std::io::ErrorKind::NotFound)
    {
        crate::evaluate::nested_model(model_dir)
    } else {
        None
    };
    let model_dir = nested.as_deref().unwrap_or(model_dir);
    let model = match recovered {
        Some(model) => model,
        None => Model::load_for_predict(model_dir).map_err(model_err)?,
    };
    if model.manifest.task.task_type == TaskType::Segmentation {
        return segmentation::run(&model, cache, output, json_mode);
    }
    let raw = cache.root.is_none() && !cache.items.is_empty();
    let (batch, inputs, hashes) = if let Some(root) = cache.root {
        let (batch, inputs, digests) = score_cache(&model, root, cache.keys, cache.items)?;
        (batch, inputs, Some(digests))
    } else if cache.keys.is_some() {
        return Err(invalid("pass --cache with --keys or input items"));
    } else if raw {
        if embeddings.is_some() || left.is_some() || right.is_some() {
            return Err(invalid("pass either input items or embedding matrices"));
        }
        let (batch, inputs) = score_raw(&model, cache.items, json_mode)?;
        (batch, inputs, None)
    } else {
        let (batch, input) = score(&model, embeddings, left, right)?;
        let n = batch.scores.len();
        (batch, vec![input; n], None)
    };
    let shown = raw.then(|| normalized_path(model_dir));
    let data = json!({
        "command": "predict",
        "model_dir": shown.as_deref().unwrap_or(model_dir).display().to_string(),
        "integrity": integrity(model_dir, &model)?,
        "rows": rows(&inputs, hashes.as_deref(), &model, &batch, raw)?,
    });
    let text = render(&crate::REDACTOR.data(data, json_mode))?;
    if let Some(path) = output {
        exclusive_write(path, text.as_bytes())?;
    }
    print!("{text}");
    Ok(())
}

fn score(
    model: &Model,
    embeddings: Option<&Path>,
    left: Option<&Path>,
    right: Option<&Path>,
) -> Result<(PredictionBatch, String), CliError> {
    match (embeddings, left, right) {
        (Some(path), None, None) => {
            if model.is_pair() {
                return Err(invalid(
                    "pair model: use predict_pairs(left, right) or predict_pair_items",
                )
                .with_hint("pass --left and --right"));
            }
            let batch = score_embeddings(model, &read_embeddings(path)?)?;
            Ok((batch, path.display().to_string()))
        }
        (None, Some(left_path), Some(right_path)) => {
            if !model.is_pair() {
                return Err(invalid("model has no pair feature op"));
            }
            let batch = model
                .predict_pairs(
                    read_embeddings(left_path)?.view(),
                    read_embeddings(right_path)?.view(),
                )
                .map_err(model_err)?;
            Ok((
                batch,
                format!("{} :: {}", left_path.display(), right_path.display()),
            ))
        }
        (Some(_), _, _) => Err(invalid("pass either --embeddings or --left and --right")),
        (None, Some(_), None) | (None, None, Some(_)) => {
            Err(invalid("pair predict expects --left and --right"))
        }
        (None, None, None) => Err(invalid("pass --embeddings or --cache")),
    }
}

pub(crate) fn score_embeddings(
    model: &Model,
    matrix: &Array2<f64>,
) -> Result<PredictionBatch, CliError> {
    model.predict(matrix.view()).map_err(model_err)
}

fn score_cache(
    model: &Model,
    root: &str,
    keys: Option<&str>,
    items: &[String],
) -> Result<(PredictionBatch, Vec<String>, Vec<String>), CliError> {
    if model.is_pair() {
        return Err(
            invalid("pair model: use predict_pairs(left, right) or predict_pair_items")
                .with_hint("pass --left and --right"),
        );
    }
    if model.manifest.encoders.len() != 1 {
        return Err(invalid("cached predict needs exactly one encoder"));
    }
    let (inputs, digests) = match (keys, items.is_empty()) {
        (Some(_), false) => return Err(invalid("pass either --keys or input items")),
        (Some(path), true) => read_keys(path)?,
        (None, false) => hash_items(&model.manifest.inference.input_modality, items)?,
        (None, true) => return Err(invalid("pass --keys or input items")),
    };
    let encoder = &model.manifest.encoders[0];
    let cache = scm_cache::EmbeddingCache::open(&scm_cache::cache_root(root), &encoder.fingerprint)
        .map_err(|err| invalid(err.to_string()))?;
    let borrowed: Vec<&str> = digests.iter().map(String::as_str).collect();
    let found = cache
        .get_many(&borrowed)
        .map_err(|err| invalid(err.to_string()))?;
    let mut missing = Vec::new();
    let mut flat = Vec::new();
    let dim = encoder.dim as usize;
    for (digest, row) in digests.iter().zip(found) {
        match row {
            Some(vector) if vector.len() == dim => {
                flat.extend(vector.iter().map(|v| f64::from(*v)))
            }
            Some(vector) => {
                return Err(invalid(format!(
                    "vector dim {} does not match encoder dim {dim}",
                    vector.len()
                )));
            }
            None => missing.push(digest.clone()),
        }
    }
    if !missing.is_empty() {
        let mut message = String::from("cache miss");
        for key in &missing {
            message.push('\n');
            message.push_str(key);
        }
        return Err(invalid(message));
    }
    let matrix = Array2::from_shape_vec((digests.len(), dim), flat)
        .map_err(|err| invalid(err.to_string()))?;
    let batch = model.predict(matrix.view()).map_err(model_err)?;
    Ok((batch, inputs, digests))
}

fn read_keys(path: &str) -> Result<(Vec<String>, Vec<String>), CliError> {
    let text = if path == "-" {
        let mut buf = String::new();
        std::io::stdin()
            .read_to_string(&mut buf)
            .map_err(|err| invalid(format!("could not read stdin: {err}")))?;
        buf
    } else {
        std::fs::read_to_string(path).map_err(|err| {
            let message = format!("could not read {path}: {err}");
            if err.kind() == std::io::ErrorKind::NotFound {
                CliError::new("NOT_FOUND", message)
            } else {
                invalid(message)
            }
        })?
    };
    let mut keys = Vec::new();
    for (index, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        keys.push(
            normalize_hex(line)
                .map_err(|_| invalid(format!("line {} is not a content_sha256", index + 1)))?,
        );
    }
    if keys.is_empty() {
        return Err(invalid("keys file is empty"));
    }
    Ok((keys.clone(), keys))
}

fn hash_items(modality: &str, items: &[String]) -> Result<(Vec<String>, Vec<String>), CliError> {
    let mut digests = Vec::with_capacity(items.len());
    for item in items {
        digests.push(hash_item(modality, item)?);
    }
    Ok((items.to_vec(), digests))
}

fn hash_item(modality: &str, item: &str) -> Result<String, CliError> {
    match modality {
        "image" | "audio" => {
            let bytes = std::fs::read(item).map_err(|err| {
                let message = format!("could not read {item}: {err}");
                if err.kind() == std::io::ErrorKind::NotFound {
                    CliError::new("NOT_FOUND", message)
                } else {
                    invalid(message)
                }
            })?;
            Ok(scm_core::content_hash_bytes(&bytes))
        }
        "text" => Ok(scm_core::content_hash_text(item)),
        "tabular" => hash_tabular(item),
        other => Err(invalid(format!("unsupported modality: {other}"))),
    }
}

fn hash_tabular(item: &str) -> Result<String, CliError> {
    scm_core::reject_unsafe_integer_literals(item).map_err(|err| invalid(err.to_string()))?;
    let value: Value =
        serde_json::from_str(item).map_err(|_| invalid("tabular content must be a row object"))?;
    if !value.is_object() {
        return Err(invalid("tabular content must be a row object"));
    }
    scm_core::fingerprint(&value).map_err(|err| invalid(err.to_string()))
}

fn normalize_hex(value: &str) -> Result<String, ()> {
    let text = value.trim().to_ascii_lowercase();
    if text.len() == 64 && text.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        Ok(text)
    } else {
        Err(())
    }
}

pub(crate) fn model_err(err: scm_models::Error) -> CliError {
    match err {
        scm_models::Error::Unsupported(message) => CliError::new("NOT_IMPLEMENTED", message),
        other => invalid(other.to_string()),
    }
}

fn normalized_path(path: &Path) -> PathBuf {
    path.components()
        .filter(|c| *c != Component::CurDir)
        .collect()
}

pub(crate) fn raw_encoder_unavailable(model: &Model) -> CliError {
    let modality = model.manifest.inference.input_modality.as_str();
    let message = match modality {
        "audio" => "audio encoders are not implemented".to_string(),
        "image" => "raw image scoring is not implemented yet".to_string(),
        "text" => "raw text scoring needs an imported text dataset".to_string(),
        "tabular" => {
            "this model has no fitted tabular encoder; pass an embeddings directory with data.csv"
                .to_string()
        }
        other => format!("{other} encoders are not implemented"),
    };
    CliError::new("NOT_IMPLEMENTED", message)
}

fn score_raw(
    model: &Model,
    items: &[String],
    json_mode: bool,
) -> Result<(PredictionBatch, Vec<String>), CliError> {
    use scm_data::dataset::{read_csv_rows, read_parquet_rows_with_list_label};

    if model.manifest.inference.input_modality == "text" {
        let [reference] = model.manifest.encoders.as_slice() else {
            return Err(invalid("raw text predict needs exactly one encoder"));
        };
        if model.is_pair() {
            return Err(invalid("pair model: pass --left and --right"));
        }
        let matrix = crate::embed::embed_strings(reference, items, json_mode)?;
        return Ok((score_embeddings(model, &matrix)?, items.to_vec()));
    }
    if !model.has_tabular_state() {
        return Err(raw_encoder_unavailable(model));
    }
    let mut inputs = Vec::new();
    let mut payloads = Vec::new();
    for raw in items {
        let path = normalized_path(Path::new(raw));
        let ext = path
            .extension()
            .and_then(|ext| ext.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let table = match (path.is_file(), ext.as_str()) {
            (true, "csv") => read_csv_rows(&path),
            (true, "parquet") => read_parquet_rows_with_list_label(
                &path,
                (model.manifest.task.task_type == TaskType::Multilabel).then_some("label"),
            ),
            _ => {
                return Err(invalid(format!(
                    "tabular predict expects a CSV or Parquet file: {raw}"
                )));
            }
        }
        .map_err(|err| invalid(err.message.split_whitespace().collect::<Vec<_>>().join(" ")))?;
        inputs.extend((0..table.len()).map(|index| format!("{}:{index}", path.display())));
        payloads.extend(table);
    }
    if payloads.is_empty() {
        return Err(invalid("tabular predict file has no rows"));
    }
    Ok((score_tabular(model, &payloads)?, inputs))
}

pub(crate) fn score_tabular(
    model: &Model,
    payloads: &[serde_json::Map<String, Value>],
) -> Result<PredictionBatch, CliError> {
    model.predict_tabular(payloads).map_err(model_err)
}

pub(crate) fn integrity(dir: &Path, model: &Model) -> Result<&'static str, CliError> {
    let path = dir.join(&model.manifest.head.file);
    let bytes = std::fs::read(&path).map_err(|err| invalid(err.to_string()))?;
    let (_, header) =
        safetensors::SafeTensors::read_metadata(&bytes).map_err(|err| invalid(err.to_string()))?;
    match header
        .metadata()
        .as_ref()
        .and_then(|meta| meta.get("encoder_mode"))
        .map(String::as_str)
    {
        Some("stub" | "real") => Ok("current"),
        None => Ok("legacy"),
        Some(mode) => Err(invalid(format!("head encoder_mode {mode:?} is invalid"))),
    }
}

pub(crate) fn rows(
    inputs: &[String],
    hashes: Option<&[String]>,
    model: &Model,
    batch: &PredictionBatch,
    raw: bool,
) -> Result<Vec<Value>, CliError> {
    let probs = class_probs(model, batch);
    match model.manifest.task.task_type {
        TaskType::Multilabel => {
            let probs = probs.ok_or_else(|| invalid("missing multilabel probabilities"))?;
            if inputs.len() != batch.label_sets.len()
                || inputs.len() != probs.len()
                || hashes.is_some_and(|h| h.len() != inputs.len())
            {
                return Err(invalid("multilabel row counts differ"));
            }
            Ok(batch.label_sets.iter().zip(probs).enumerate().map(|(i, (labels, probabilities))| {
                let mut row = json!({"input": inputs[i], "labels": labels, "probabilities": probabilities});
                stamp(&mut row, i, hashes);
                row
            }).collect())
        }
        TaskType::Classification => {
            if batch.labels.len() != batch.scores.len()
                || inputs.len() != batch.labels.len()
                || hashes.is_some_and(|rows| rows.len() != batch.labels.len())
                || probs
                    .as_ref()
                    .is_some_and(|p| p.len() != batch.labels.len())
            {
                return Err(invalid("label and score row counts differ"));
            }
            Ok(batch
                .labels
                .iter()
                .zip(&batch.scores)
                .enumerate()
                .map(|(index, (label, scores))| {
                    let mut row = json!({"input": inputs[index], "label": label});
                    if !raw {
                        row["scores"] = json!(scores);
                    }
                    if let Some(probs) = &probs {
                        row["probabilities"] = probs[index].clone();
                    }
                    stamp(&mut row, index, hashes);
                    row
                })
                .collect())
        }
        TaskType::Segmentation => Err(invalid("segmentation predictions require mask output")),
        TaskType::Regression if !raw => regression_rows(inputs, hashes, batch),
        TaskType::Regression
        | TaskType::AnomalyDetection
        | TaskType::Reranking
        | TaskType::RelevanceScoring
        | TaskType::Similarity
        | TaskType::QualityScoring => pointwise_rows(inputs, hashes, batch, raw),
    }
}

fn regression_rows(
    inputs: &[String],
    hashes: Option<&[String]>,
    batch: &PredictionBatch,
) -> Result<Vec<Value>, CliError> {
    if inputs.len() != batch.scores.len() {
        return Err(invalid("label and score row counts differ"));
    }
    batch
        .scores
        .iter()
        .enumerate()
        .map(|(index, scores)| {
            let value = score_value(scores)?;
            let mut row = json!({
                "input": inputs[index],
                "label": value.to_string(),
                "scores": scores,
                "value": value,
            });
            stamp(&mut row, index, hashes);
            Ok(row)
        })
        .collect()
}

/// Python `predict` rows for these tasks: `input` and string `label`, no probabilities.
fn pointwise_rows(
    inputs: &[String],
    hashes: Option<&[String]>,
    batch: &PredictionBatch,
    raw: bool,
) -> Result<Vec<Value>, CliError> {
    if inputs.len() != batch.scores.len() {
        return Err(invalid("label and score row counts differ"));
    }
    batch
        .scores
        .iter()
        .enumerate()
        .map(|(index, scores)| {
            let value = score_value(scores)?;
            let label = if raw && value.is_finite() {
                scm_data::dataset::python_float_repr(value)
            } else {
                value.to_string()
            };
            let mut row = json!({"input": inputs[index], "label": label});
            stamp(&mut row, index, hashes);
            Ok(row)
        })
        .collect()
}

fn stamp(row: &mut Value, index: usize, hashes: Option<&[String]>) {
    if let Some(hashes) = hashes {
        row["content_sha256"] = json!(hashes[index]);
    }
}

fn score_value(scores: &[f64]) -> Result<f64, CliError> {
    scores
        .first()
        .copied()
        .ok_or_else(|| invalid("regression row has no value"))
}

fn class_probs(model: &Model, batch: &PredictionBatch) -> Option<Vec<Value>> {
    let probs = batch.probabilities.as_ref()?;
    let classes = model.manifest.head.params.get("classes")?.as_array()?;
    let names: Vec<&str> = classes.iter().filter_map(Value::as_str).collect();
    if names.is_empty()
        || names.len() != classes.len()
        || probs.iter().any(|row| row.len() != names.len())
    {
        return None;
    }
    let mut out = Vec::new();
    for row in probs {
        let mut obj = serde_json::Map::new();
        for (name, value) in names.iter().zip(row) {
            obj.insert((*name).to_string(), json!(*value));
        }
        out.push(Value::Object(obj));
    }
    Some(out)
}

fn render(data: &Value) -> Result<String, CliError> {
    let envelope = json!({"success": true, "data": data});
    let text = serde_json::to_string_pretty(&envelope)
        .map_err(|err| CliError::new("INTERNAL", err.to_string()))?;
    Ok(format!("{text}\n"))
}

fn exclusive_write(path: &Path, bytes: &[u8]) -> Result<(), CliError> {
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|err| output_error(path, &err))?;
    file.write_all(bytes)
        .map_err(|err| output_error(path, &err))
}

fn output_error(path: &Path, err: &std::io::Error) -> CliError {
    let shown = path.display();
    if err.kind() == std::io::ErrorKind::AlreadyExists {
        return invalid(format!("{shown} already exists; use a new --out"))
            .with_hint("use a new --out");
    }
    invalid(format!("could not write {shown}: {err}"))
}

pub(crate) fn read_embeddings(path: &Path) -> Result<Array2<f64>, CliError> {
    let bytes = std::fs::read(path).map_err(|err| {
        let message = format!("could not read {}: {err}", path.display());
        if err.kind() == std::io::ErrorKind::NotFound {
            CliError::new("NOT_FOUND", message)
        } else {
            invalid(message)
        }
    })?;
    if bytes.starts_with(b"\x93NUMPY") {
        read_npy(&bytes)
    } else {
        read_safetensors(&bytes)
    }
}

fn read_npy(bytes: &[u8]) -> Result<Array2<f64>, CliError> {
    let major = *bytes.get(6).ok_or_else(npy_bad)?;
    let (hlen, at) = match major {
        1 => (u16::from_le_bytes(arr(take(bytes, 8, 2)?)?) as usize, 10),
        2 | 3 => (u32::from_le_bytes(arr(take(bytes, 8, 4)?)?) as usize, 12),
        _ => return Err(invalid(format!("unsupported npy version {major}"))),
    };
    let header = std::str::from_utf8(take(bytes, at, hlen)?).map_err(|_| npy_bad())?;
    if structured_descr(header) {
        return Err(invalid("structured npy dtypes are not supported"));
    }
    if header
        .split("fortran_order")
        .nth(1)
        .is_some_and(|rest| rest.contains("True"))
    {
        return Err(invalid("fortran-order npy embeddings are not supported"));
    }
    let (rows, cols) = matrix_shape(header)?;
    let width = if header.contains("<f4") {
        4
    } else if header.contains("<f8") {
        8
    } else {
        return Err(invalid("npy embeddings must be little-endian f32 or f64"));
    };
    let data_at = at.checked_add(hlen).ok_or_else(npy_bad)?;
    let data = bytes.get(data_at..).ok_or_else(npy_bad)?;
    let expected = rows
        .checked_mul(cols)
        .and_then(|n| n.checked_mul(width))
        .ok_or_else(|| invalid("npy shape is too large"))?;
    if data.len() != expected {
        return Err(invalid("npy data length does not match its shape"));
    }
    let values = floats(data, width);
    Array2::from_shape_vec((rows, cols), values).map_err(|err| invalid(err.to_string()))
}

fn npy_bad() -> CliError {
    invalid("truncated npy header")
}

fn take(bytes: &[u8], start: usize, len: usize) -> Result<&[u8], CliError> {
    let end = start.checked_add(len).ok_or_else(npy_bad)?;
    bytes.get(start..end).ok_or_else(npy_bad)
}

fn arr<const N: usize>(bytes: &[u8]) -> Result<[u8; N], CliError> {
    bytes.try_into().map_err(|_| npy_bad())
}

fn structured_descr(header: &str) -> bool {
    let flat = header.replace([' ', '\t', '\n'], "");
    flat.contains("'descr':[") || flat.contains("\"descr\":[")
}

fn floats(data: &[u8], width: usize) -> Vec<f64> {
    if width == 4 {
        data.chunks_exact(4)
            .map(|chunk| f64::from(f32::from_le_bytes(chunk.try_into().unwrap())))
            .collect()
    } else {
        data.chunks_exact(8)
            .map(|chunk| f64::from_le_bytes(chunk.try_into().unwrap()))
            .collect()
    }
}

fn matrix_shape(header: &str) -> Result<(usize, usize), CliError> {
    let err = || invalid("npy shape is not a tuple");
    let rest = header
        .split("'shape'")
        .nth(1)
        .or_else(|| header.split("\"shape\"").nth(1))
        .ok_or_else(|| invalid("npy header has no shape"))?;
    let start = rest.find('(').ok_or_else(err)?;
    let tail = rest.get(start..).ok_or_else(err)?;
    let rel = tail.find(')').ok_or_else(err)?;
    let end = start.checked_add(rel).ok_or_else(err)?;
    if end < start {
        return Err(err());
    }
    let from = start.checked_add(1).ok_or_else(err)?;
    let body = rest.get(from..end).ok_or_else(err)?;
    let mut dims = Vec::new();
    for part in body.split(',') {
        let part = part.trim();
        if !part.is_empty() {
            dims.push(part.parse::<usize>().map_err(|_| err())?);
        }
    }
    match dims.as_slice() {
        [rows, cols] => Ok((*rows, *cols)),
        _ => Err(invalid("embeddings must be a 2-d matrix")),
    }
}

fn read_safetensors(bytes: &[u8]) -> Result<Array2<f64>, CliError> {
    let parsed = safetensors::SafeTensors::deserialize(bytes)
        .map_err(|err| invalid(format!("could not read safetensors embeddings: {err}")))?;
    let names = parsed.names();
    let preferred = names
        .iter()
        .find(|name| matches!(name.as_str(), "embeddings" | "vectors" | "x"));
    let name = match (preferred, names.len()) {
        (Some(name), _) => (*name).clone(),
        (None, 1) => names[0].clone(),
        _ => return Err(invalid(ST_MATRIX)),
    };
    let view = parsed
        .tensor(&name)
        .map_err(|err| invalid(err.to_string()))?;
    let dims = view.shape();
    if dims.len() != 2 {
        return Err(invalid("embeddings must be a 2-d matrix"));
    }
    let width = match view.dtype() {
        Dtype::F32 => 4,
        Dtype::F64 => 8,
        other => {
            return Err(invalid(format!(
                "embeddings dtype {other:?} is not f32 or f64"
            )));
        }
    };
    let values = floats(view.data(), width);
    if values.len() != dims[0] * dims[1] {
        return Err(invalid("embeddings data length does not match its shape"));
    }
    Array2::from_shape_vec((dims[0], dims[1]), values).map_err(|err| invalid(err.to_string()))
}

const ST_MATRIX: &str =
    "safetensors embeddings need one matrix, or a tensor named embeddings, vectors, or x";

fn invalid(message: impl Into<String>) -> CliError {
    CliError::new("INVALID_INPUT", message)
}

#[cfg(test)]
mod hash_tests {
    use super::hash_item;

    #[test]
    fn content_hashes_match_python() {
        assert_eq!(
            hash_item("text", "cafe\u{0301}").unwrap(),
            "850f7dc43910ff890f8879c0ed26fe697c93a067ad93a7d50f466a7028a9bf4e"
        );
        let path = std::env::temp_dir().join(format!("scm-hash-{}", std::process::id()));
        std::fs::write(&path, [0, 1, b'i', b'm', b'g']).unwrap();
        let shown = path.display().to_string();
        let bytes = "71eb11b33e1d67cbc20672c2830e867059cf1f694e2ae5f97d579dd23f3fe4dd";
        assert_eq!(hash_item("image", &shown).unwrap(), bytes);
        assert_eq!(hash_item("audio", &shown).unwrap(), bytes);
        assert_eq!(
            hash_item("tabular", r#"{"b":1,"a":"x"}"#).unwrap(),
            "cdab067e9f3beb32d1252cfd63e492592fecbf591b0d08cadb24bb17f3864246"
        );
        let _ = std::fs::remove_file(path);
    }
}
