use std::fs;
use std::path::{Path, PathBuf};

use scm_core::{CliError, DatasetSpec, EncoderSpec, Modality, TaskType};
use scm_encoders::encoder_info;
use serde_json::json;

#[path = "embed_fusion.rs"]
mod fusion;
#[path = "embed_image.rs"]
pub(crate) mod image;
#[path = "embed_segmentation.rs"]
mod segmentation;

pub struct Args<'a> {
    pub dataset: &'a str,
    pub encoder: &'a str,
    pub device: &'a str,
    pub cache: Option<&'a str>,
    pub batch_size: u32,
    /// Intra-op threads for bulk text embedding. `None` uses the available CPU count.
    pub threads: Option<u32>,
    pub model_dir: Option<&'a Path>,
    pub registry: Option<&'a Path>,
    pub json_mode: bool,
}

const THREADS_MSG: &str = "--threads must be an integer >= 1";

/// Clap parser for `--threads`. Values below 1 are rejected.
pub fn parse_threads(raw: &str) -> Result<u32, String> {
    match raw.parse::<u32>() {
        Ok(value) if value >= 1 => Ok(value),
        _ => Err(THREADS_MSG.to_string()),
    }
}

fn resolve_threads(flag: Option<u32>) -> Result<usize, CliError> {
    match flag {
        Some(value) if value >= 1 => Ok(value as usize),
        Some(_) => Err(CliError::new("INVALID_INPUT", THREADS_MSG)),
        None => Ok(std::thread::available_parallelism()
            .map(|count| count.get())
            .unwrap_or(1)
            .max(1)),
    }
}

fn items_per_second(n_items: usize, elapsed: std::time::Duration) -> serde_json::Value {
    let secs = elapsed.as_secs_f64();
    if n_items == 0 || secs <= 0.0 {
        return serde_json::Value::Null;
    }
    json!({ "items_per_second": n_items as f64 / secs })
}

struct Item {
    id: String,
    digest: String,
    cell: String,
}

pub fn run(args: Args<'_>) -> Result<serde_json::Value, CliError> {
    run_with(args, fusion::encode_onnx)
}

fn run_with(args: Args<'_>, encode: fusion::Encode) -> Result<serde_json::Value, CliError> {
    let threads = resolve_threads(args.threads)?;
    if !matches!(args.encoder, "tabular-passthrough" | "fusion") {
        require_ort()?;
    }
    let device = normalize_device(args.device)?;
    let dataset_dir = dataset_dir(args.dataset)?;
    let dataset = read_spec(&dataset_dir)?;
    if dataset.task.task_type == TaskType::Segmentation {
        return segmentation::run(&args, &dataset_dir, &dataset, device);
    }
    let (spec, hf_model_dir) =
        crate::encoders::resolve_embed_encoder(args.encoder, args.registry, args.model_dir)?;
    let specs = if hf_model_dir.is_some() {
        Vec::new()
    } else {
        crate::encoders::load_merged(args.registry)?
    };
    match spec.modality {
        Modality::Tabular | Modality::Multimodal => {
            let started = std::time::Instant::now();
            let report = fusion::run(&args, &dataset_dir, &dataset, spec, &specs, encode)?;
            let rate = items_per_second(report.n_items, started.elapsed());
            return finish(&args, &dataset_dir, &dataset, device, report, rate);
        }
        Modality::Audio => return Err(CliError::not_implemented("audio encoders")),
        _ => {}
    }
    if is_text_pair(&dataset) {
        return Err(CliError::not_implemented("text similarity pairs"));
    }
    let image = spec.modality == Modality::Image;
    let modality = if image { "image" } else { "text" };
    if !(dataset.modalities.len() == 1 && dataset.modalities.contains_key(modality)) {
        return Err(CliError::not_implemented(if image {
            "non-image datasets with image encoders"
        } else {
            "non-text datasets"
        }));
    }
    let content_root = image.then(|| image::content_root(&dataset)).transpose()?;
    let items = read_items(&dataset_dir, &dataset.modalities[modality], modality)?;
    let model_dir = if let Some(dir) = hf_model_dir {
        dir
    } else {
        model_dir(&args)?.to_path_buf()
    };
    let job_id = format!("embed-{}", spec.name);
    crate::sweep_cmd::checkpoint()?;
    crate::progress::embed(args.json_mode, &job_id, 0, items.len(), "start")?;
    let mut encoder = load_bulk_encoder(&spec, &model_dir, threads).map_err(load_err)?;
    let info = encoder_info(&spec);
    let fingerprint = spec
        .fingerprint()
        .map_err(|err| CliError::new("INVALID_INPUT", err.to_string()))?;
    let root = scm_cache::cache_root(args.cache.unwrap_or(""));
    let cache = scm_cache::EmbeddingCache::open(&root, &fingerprint).map_err(cache_err)?;
    let store = |vectors: &[(String, Vec<f32>)]| {
        let pairs: Vec<_> = vectors
            .iter()
            .map(|(key, row)| (key.as_str(), row.as_slice()))
            .collect();
        store(
            &root,
            &spec,
            &cache,
            &pairs,
            (&info.backend, &info.backend_version),
        )
    };
    let batch_size = (args.batch_size as usize).max(1);
    let mut errors = Vec::new();
    let mut n_embedded = 0;
    let started = std::time::Instant::now();
    if let Some(content_root) = content_root {
        for (index, chunk) in items.chunks(batch_size).enumerate() {
            crate::sweep_cmd::checkpoint()?;
            let pending = cache_misses(&cache, chunk)?;
            let vectors = image::encode(&mut encoder, &content_root, &pending, &mut errors)?;
            n_embedded += store(&vectors)?;
            crate::progress::embed(
                args.json_mode,
                &job_id,
                (index * batch_size) + chunk.len(),
                items.len(),
                "batch",
            )?;
        }
    } else {
        let pending = cache_misses(&cache, &items)?;
        crate::sweep_cmd::checkpoint()?;
        n_embedded = store(&encode_pending(&mut encoder, &pending, batch_size)?)?;
    }
    let rate = items_per_second(items.len(), started.elapsed());
    finish(
        &args,
        &dataset_dir,
        &dataset,
        device,
        Report {
            spec,
            fingerprint,
            root,
            modality,
            n_items: items.len(),
            n_embedded,
            errors,
        },
        rate,
    )
}

pub(crate) fn embed_strings(
    reference: &scm_core::types::EncoderRef,
    items: &[String],
    json_mode: bool,
) -> Result<ndarray::Array2<f64>, CliError> {
    require_ort()?;
    let spec = crate::encoders::predict_encoder(reference, json_mode)?;
    let dir = crate::encoders::encoder_dest(&spec.name, None);
    let mut encoder = load_bulk_encoder(&spec, &dir, resolve_threads(None)?).map_err(load_err)?;
    // Positional inputs have no dataset IDs or cache keys.
    let inputs: Vec<_> = items
        .iter()
        .map(|cell| Item {
            id: String::new(),
            digest: String::new(),
            cell: cell.clone(),
        })
        .collect();
    let pending: Vec<_> = inputs.iter().collect();
    let rows = encode_pending(&mut encoder, &pending, 32)?;
    let values = rows.into_iter().flat_map(|(_, row)| row).map(f64::from);
    ndarray::Array2::from_shape_vec((items.len(), spec.dim as usize), values.collect())
        .map_err(train)
}

fn load_bulk_encoder(
    spec: &EncoderSpec,
    model_dir: &Path,
    threads: usize,
) -> Result<scm_encoders::LoadedEncoder, scm_core::Error> {
    #[cfg(all(feature = "ort", not(windows)))]
    if spec.modality == Modality::Text {
        return scm_encoders::load_text_encoder(spec, model_dir, threads);
    }
    #[cfg(not(all(feature = "ort", not(windows))))]
    let _ = threads;
    scm_encoders::load_encoder(spec, model_dir)
}

struct Report {
    spec: EncoderSpec,
    fingerprint: String,
    root: PathBuf,
    modality: &'static str,
    n_items: usize,
    n_embedded: usize,
    errors: Vec<image::ItemError>,
}

fn finish(
    args: &Args<'_>,
    dataset_dir: &Path,
    dataset: &DatasetSpec,
    device: &str,
    report: Report,
    extra: serde_json::Value,
) -> Result<serde_json::Value, CliError> {
    let Report {
        spec,
        fingerprint,
        root,
        modality,
        n_items,
        n_embedded,
        errors,
    } = report;
    let n_failed = errors.len();
    let n_skipped = n_items - n_embedded - n_failed;
    let job_id = format!("embed-{}", spec.name);
    crate::progress::embed(args.json_mode, &job_id, n_items, n_items, "done")?;
    let mut data = json!({
        "command": "embed",
        "dataset_dir": absolute(dataset_dir),
        "encoder": spec.name,
        "encoder_fingerprint": fingerprint,
        "dataset_version": dataset.version,
        "modality": modality,
        "task": dataset.task.task_type,
        "task_auto": false,
        "dim": spec.dim,
        "device": device,
        "batch_size": args.batch_size,
        "n_items": n_items,
        "n_embedded": n_embedded,
        "n_skipped": n_skipped,
        "n_failed": n_failed,
        "errors": errors,
        "cache_root": absolute(&root),
    });
    if let serde_json::Value::Object(extra) = extra {
        data.as_object_mut().unwrap().extend(extra);
    }
    if let Some(first) = errors.first() {
        let mut err = train(format!(
            "embed failed for {n_failed} items ({}: {})",
            first.item_id, first.message
        ));
        err.details = data.as_object().cloned();
        return Err(err);
    }
    let data = scm_core::redact::Redactor::from_env().data(data, true);
    let text = serde_json::to_string_pretty(&json!({"success": true, "data": data}))
        .map_err(|err| CliError::new("INTERNAL", err.to_string()))?;
    println!("{text}");
    Ok(data)
}

fn normalize_device(device: &str) -> Result<&str, CliError> {
    if device.trim().is_empty() {
        return Err(CliError::new(
            "INVALID_INPUT",
            "device must be a non-empty string",
        ));
    }
    match device {
        "cpu" | "auto" => Ok(device),
        other => Err(CliError::new(
            "NOT_IMPLEMENTED",
            format!("{other} device is not yet implemented"),
        )
        .with_hint("This feature is planned for a future release")),
    }
}

fn dataset_dir(dataset: &str) -> Result<PathBuf, CliError> {
    let path = PathBuf::from(dataset);
    if path.is_dir() {
        Ok(path)
    } else if path.exists() {
        Err(CliError::new(
            "INVALID_INPUT",
            format!("dataset is not a directory: {dataset}"),
        ))
    } else {
        Err(
            CliError::new("NOT_FOUND", format!("Dataset not found: {dataset}"))
                .with_hint("Check that the path exists and is readable"),
        )
    }
}

fn read_spec(dir: &Path) -> Result<DatasetSpec, CliError> {
    let path = dir.join("dataset.json");
    let text = fs::read_to_string(&path).map_err(|err| {
        let message = format!("could not read {}: {err}", path.display());
        if err.kind() == std::io::ErrorKind::NotFound {
            CliError::new("NOT_FOUND", message)
        } else {
            CliError::new("INVALID_INPUT", message)
        }
    })?;
    serde_json::from_str(&text)
        .map_err(|err| CliError::new("INVALID_INPUT", format!("invalid dataset spec: {err}")))
}

pub(crate) fn registry_path(flag: Option<&Path>) -> Result<PathBuf, CliError> {
    if let Some(path) = flag {
        return existing_registry(path);
    }
    if let Ok(value) = std::env::var("SCM_ENCODERS_JSON") {
        if !value.is_empty() {
            return existing_registry(Path::new(&value));
        }
    }
    let mut dir =
        std::env::current_dir().map_err(|err| CliError::new("INTERNAL", err.to_string()))?;
    loop {
        let candidate = dir.join("contracts/encoders.json");
        if candidate.is_file() {
            return Ok(candidate);
        }
        if !dir.pop() {
            break;
        }
    }
    Err(CliError::new(
        "NOT_FOUND",
        "encoder registry not found; set SCM_ENCODERS_JSON or pass --registry",
    ))
}

fn existing_registry(path: &Path) -> Result<PathBuf, CliError> {
    if path.is_file() {
        Ok(path.to_path_buf())
    } else {
        Err(CliError::new(
            "NOT_FOUND",
            format!("encoder registry not found: {}", path.display()),
        ))
    }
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

fn model_dir<'a>(args: &Args<'a>) -> Result<&'a Path, CliError> {
    require_ort()?;
    let model_dir = args.model_dir.ok_or_else(|| {
        CliError::new(
            "INVALID_INPUT",
            "pass --model-dir with the local ONNX directory",
        )
        .with_hint("Rust embed does not download encoder weights")
    })?;
    if !model_dir.is_dir() {
        return Err(CliError::new(
            "NOT_FOUND",
            format!("model directory not found: {}", model_dir.display()),
        ));
    }
    Ok(model_dir)
}

fn store(
    root: &Path,
    spec: &EncoderSpec,
    cache: &scm_cache::EmbeddingCache,
    pairs: &[(&str, &[f32])],
    (backend, backend_version): (&str, &str),
) -> Result<usize, CliError> {
    if pairs.is_empty() {
        return Ok(0);
    }
    crate::sweep_cmd::checkpoint()?;
    write_spec(&root.join(cache.fingerprint()), spec)?;
    let put = scm_cache::Put {
        backend,
        backend_version,
        created_at: &utc_now(),
        shard_id: None,
    };
    Ok(cache
        .put_many(pairs, &put)
        .map_err(cache_err)?
        .map_or(0, |_| pairs.len()))
}

fn is_text_pair(spec: &DatasetSpec) -> bool {
    spec.task.task_type == TaskType::Similarity
        && spec.task.left_column.is_some()
        && spec.task.right_column.is_some()
}

fn read_items(dir: &Path, column: &str, modality: &str) -> Result<Vec<Item>, CliError> {
    if !dir.join("items.parquet").is_file() && !dir.join("items.json").is_file() {
        return Err(CliError::new(
            "INVALID_INPUT",
            format!("dataset {} has no items.parquet", dir.display()),
        ));
    }
    let image = modality == "image";
    let (table, excluded) = if image {
        let path = dir.join("items.parquet");
        // Unlike read_items_table, the raw reader allows normalizing legacy image digests.
        let table = scm_data::read_items(&path).map_err(core_err)?;
        (table, scm_data::dataset::read_excluded(dir)?)
    } else {
        (scm_data::dataset::read_items_table(dir)?, Vec::new())
    };
    let text = table
        .text_column(column)
        .ok_or_else(|| train(format!("items.parquet is missing column(s) [{column:?}]")))?;
    let hashes = table
        .text_column("content_sha256")
        .ok_or_else(|| train("items.parquet is missing column(s) ['content_sha256']"))?;
    let mut items = Vec::with_capacity(table.len());
    for ((id, text), digest) in table.item_ids().iter().zip(text).zip(hashes) {
        if excluded.binary_search(id).is_ok() {
            continue;
        }
        let digest = digest.trim().to_ascii_lowercase();
        if digest.len() != 64 || !digest.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return Err(CliError::new(
                "INVALID_INPUT",
                format!("item {id:?} content_sha256 must be 64 hex characters"),
            ));
        }
        if !image && scm_core::content_hash_text(text) != digest {
            return Err(CliError::new(
                "INVALID_INPUT",
                format!("item {id:?} content_sha256 does not match"),
            ));
        }
        items.push(Item {
            id: id.to_string(),
            digest,
            cell: text.to_string(),
        });
    }
    if items.is_empty() {
        let message = format!("dataset {} has no items to embed", dir.display());
        return Err(if image {
            train(message)
        } else {
            CliError::new("INVALID_INPUT", message)
        });
    }
    Ok(items)
}

fn cache_misses<'a>(
    cache: &scm_cache::EmbeddingCache,
    items: &'a [Item],
) -> Result<Vec<&'a Item>, CliError> {
    let keys: Vec<_> = items.iter().map(|item| item.digest.as_str()).collect();
    let found = cache.get_many(&keys).map_err(cache_err)?;
    Ok(items
        .iter()
        .zip(found)
        .filter_map(|(item, hit)| hit.is_none().then_some(item))
        .collect())
}

/// Order pending rows from shortest token length to longest. Ties keep input order.
///
/// ONNX text embedding uses this to form batches. Stub builds reach it from tests.
#[cfg_attr(not(all(feature = "ort", not(windows))), allow(dead_code))]
fn indexes_by_token_length(lengths: &[usize]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..lengths.len()).collect();
    order.sort_by_key(|&index| (lengths[index], index));
    order
}

#[cfg(all(feature = "ort", not(windows)))]
fn encode_pending(
    encoder: &mut scm_encoders::LoadedEncoder,
    pending: &[&Item],
    batch_size: usize,
) -> Result<Vec<(String, Vec<f32>)>, CliError> {
    if pending.is_empty() {
        return Ok(Vec::new());
    }
    let batch_size = batch_size.max(1);
    let texts: Vec<&str> = pending.iter().map(|item| item.cell.as_str()).collect();
    let lengths = encoder.token_lengths(&texts).map_err(train)?;
    if lengths.len() != pending.len() {
        return Err(CliError::new(
            "INTERNAL",
            "tokenizer returned a different row count",
        ));
    }
    let order = indexes_by_token_length(&lengths);
    let mut rows = vec![Vec::new(); pending.len()];
    for chunk in order.chunks(batch_size) {
        let chunk_texts: Vec<&str> = chunk
            .iter()
            .map(|&index| pending[index].cell.as_str())
            .collect();
        crate::sweep_cmd::checkpoint()?;
        let batch = encoder.embed_batch(&chunk_texts).map_err(train)?;
        if batch.nrows() != chunk.len() {
            return Err(CliError::new(
                "INTERNAL",
                "encoder returned a different row count",
            ));
        }
        for (&index, row) in chunk.iter().zip(batch.rows()) {
            rows[index] = row.to_vec();
        }
    }
    Ok(pending
        .iter()
        .zip(rows)
        .map(|(item, row)| (item.digest.clone(), row))
        .collect())
}

#[cfg(not(all(feature = "ort", not(windows))))]
fn encode_pending(
    encoder: &mut scm_encoders::LoadedEncoder,
    pending: &[&Item],
    batch_size: usize,
) -> Result<Vec<(String, Vec<f32>)>, CliError> {
    let mut out = Vec::with_capacity(pending.len());
    for chunk in pending.chunks(batch_size.max(1)) {
        let texts: Vec<&str> = chunk.iter().map(|item| item.cell.as_str()).collect();
        crate::sweep_cmd::checkpoint()?;
        let batch = encoder.embed_batch(&texts).map_err(train)?;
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

pub(crate) fn write_spec(dir: &Path, spec: &EncoderSpec) -> Result<(), CliError> {
    let path = dir.join("spec.json");
    if path.is_file() {
        return Ok(());
    }
    let mut body = serde_json::to_vec_pretty(spec).map_err(train)?;
    body.push(b'\n');
    scm_core::durable::atomic_replace_bytes(&path, &body).map_err(train)
}

pub(crate) fn core_err(err: scm_core::Error) -> CliError {
    match err {
        scm_core::Error::NotImplemented(message) => CliError::new("NOT_IMPLEMENTED", message)
            .with_hint("This feature is planned for a future release"),
        scm_core::Error::InvalidInput(message) => CliError::new("INVALID_INPUT", message),
        scm_core::Error::Io(err) if err.kind() == std::io::ErrorKind::NotFound => {
            CliError::new("NOT_FOUND", err.to_string())
        }
        scm_core::Error::Io(err) => CliError::new("INVALID_INPUT", err.to_string()),
        scm_core::Error::Json(err) => CliError::new("INVALID_INPUT", err.to_string()),
        other => CliError::new("INTERNAL", other.to_string()),
    }
}

fn cache_err(err: scm_cache::Error) -> CliError {
    train(err)
}

fn load_err(err: scm_core::Error) -> CliError {
    if let scm_core::Error::NotImplemented(message) = err {
        return CliError::new("NOT_IMPLEMENTED", message)
            .with_hint("This feature is planned for a future release");
    }
    train(err)
}

fn train(err: impl std::fmt::Display) -> CliError {
    CliError::new("TRAIN_FAILED", err.to_string())
}

pub(crate) fn absolute(path: &Path) -> String {
    fs::canonicalize(path)
        .or_else(|_| std::path::absolute(path))
        .unwrap_or_else(|_| path.to_path_buf())
        .display()
        .to_string()
}

pub(crate) fn utc_now() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format_utc(secs)
}

fn format_utc(secs: u64) -> String {
    let z = secs / 86_400 + 719_468;
    let era = z / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if month <= 2 { y + 1 } else { y };
    let clock = secs % 86_400;
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        clock / 3600,
        (clock % 3600) / 60,
        clock % 60
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utc_stamp_matches_known_days() {
        assert_eq!(format_utc(0), "1970-01-01T00:00:00Z");
        assert_eq!(format_utc(1_762_128_000), "2025-11-03T00:00:00Z");
    }

    #[test]
    fn threads_parser_rejects_zero_and_blank() {
        assert_eq!(parse_threads("1").unwrap(), 1);
        assert_eq!(parse_threads("4").unwrap(), 4);
        assert!(parse_threads("0").unwrap_err().contains(">="));
        assert!(parse_threads("-1").is_err());
        assert!(parse_threads("").is_err());
        assert!(resolve_threads(Some(0)).is_err());
        assert_eq!(resolve_threads(Some(4)).unwrap(), 4);
        assert!(resolve_threads(None).unwrap() >= 1);
    }

    #[test]
    fn length_order_groups_short_texts_and_keeps_ties() {
        let lengths = [8, 2, 8, 40, 2];
        assert_eq!(indexes_by_token_length(&lengths), vec![1, 4, 0, 2, 3]);
        assert!(indexes_by_token_length(&[]).is_empty());
    }
}

#[cfg(test)]
#[path = "../tests/support/embed_fake.rs"]
mod embed_fake;

#[cfg(test)]
#[path = "../tests/support/embed_golden.rs"]
mod embed_golden;
