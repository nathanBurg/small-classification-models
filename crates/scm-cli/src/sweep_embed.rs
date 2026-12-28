//! Cached `scm embed` vectors and a caller-supplied `--embeddings` matrix.

use std::collections::HashSet;
use std::path::Path;

use scm_core::{CliError, TaskSpec, TaskType};
use scm_data::ColumnValues;
use scm_sweep::FeatureTable;
use serde_json::Value;

pub fn prepare(
    dataset: &str,
    embeddings: Option<&str>,
    right_embeddings: Option<&str>,
    recorded: bool,
    task: Option<TaskSpec>,
) -> Result<Option<FeatureTable>, CliError> {
    let source = Path::new(dataset);
    if !source.is_dir() {
        return Ok(None);
    }
    if let Some(path) = embeddings {
        let paths = (Path::new(path), right_embeddings.map(Path::new));
        return from_file(source, paths, recorded, task).map(Some);
    }
    if !recorded && source.join("data.csv").is_file() {
        return Ok(None);
    }
    from_cache(source, task)
}

fn from_file(
    dataset: &Path,
    paths: (&Path, Option<&Path>),
    recorded: bool,
    task: Option<TaskSpec>,
) -> Result<FeatureTable, CliError> {
    let (path, right) = paths;
    let matrix = crate::predict::read_embeddings(path)?;
    let rows = matrix.nrows();
    let mut width = matrix.ncols();
    let mut x = matrix.iter().copied().collect::<Vec<_>>();
    let pair_width = right.map(|_| width);
    if let Some(right) = right {
        let other = crate::predict::read_embeddings(right)?;
        if matrix.dim() != other.dim() {
            return Err(invalid(
                "pair embeddings must be non-empty and the same shape",
            ));
        }
        let right = other.iter().copied().collect::<Vec<_>>();
        (x, width) = pair_features(&x, &right, width)?;
    }
    if width == 0 || rows == 0 {
        return Err(invalid("embeddings must be a 2-d matrix"));
    }
    let csv = !recorded && dataset.join("data.csv").is_file();
    let (labels, queries) = if csv {
        csv_labels(&dataset.join("data.csv"))?
    } else if dataset.join("items.parquet").is_file() {
        let items = items(dataset, task.as_ref(), false)?;
        targets(items)
    } else {
        return Err(invalid(
            "embeddings need data.csv or items.parquet to align rows",
        ));
    };
    if labels.len() != rows {
        return Err(invalid(format!(
            "embeddings has {rows} rows but the dataset has {} rows",
            labels.len()
        )));
    }
    Ok(FeatureTable {
        fingerprint: scm_core::content_hash_bytes(
            &std::fs::read(path)
                .map_err(|err| invalid(format!("could not read {}: {err}", path.display())))?,
        ),
        x,
        width,
        labels,
        queries,
        pair_width,
        task,
        encoder: None,
        modality: if csv {
            "tabular".into()
        } else {
            modality_of(dataset)
        },
    })
}

fn pair_features(left: &[f64], right: &[f64], width: usize) -> Result<(Vec<f64>, usize), CliError> {
    scm_models::pair_features(left, right, width).map_err(|error| invalid(error.to_string()))
}

fn from_cache(dataset: &Path, task: Option<TaskSpec>) -> Result<Option<FeatureTable>, CliError> {
    if !dataset.join("items.parquet").is_file() {
        return Ok(None);
    }
    let paired = task.as_ref().is_some_and(|spec| {
        spec.task_type == TaskType::Similarity
            && spec.left_column.is_some()
            && spec.right_column.is_some()
    });
    let rows = items(dataset, task.as_ref(), paired)?;
    if rows.is_empty() {
        return Err(invalid("dataset has no items to embed"));
    }
    let root = scm_cache::cache_root("");
    if !root.is_dir() {
        return Ok(None);
    }
    let keys = cache_keys(&rows);
    let names = fingerprint_dirs(&root)?;
    let mut hits = Vec::new();
    let mut missed: Option<Vec<String>> = None;
    for name in &names {
        let cache = scm_cache::EmbeddingCache::open(&root, name).map_err(cache_err)?;
        let found = cache.get_many(&keys).map_err(cache_err)?;
        if found.iter().all(Option::is_some) {
            hits.push((cache, found));
        } else if missed.is_none() {
            missed = Some(missing_keys(&keys, &found));
        }
    }
    if hits.len() > 1 {
        return Err(invalid(
            "more than one encoder fingerprint matches this dataset",
        ));
    }
    let Some((cache, found)) = hits.pop() else {
        if names.is_empty() {
            return Ok(None);
        }
        let mut message = String::from("cache miss");
        for key in missed.unwrap_or_default() {
            message.push('\n');
            message.push_str(&key);
        }
        return Err(invalid(message));
    };
    cached_table(rows, found, paired, task, dataset, &cache, true).map(Some)
}

/// Load the cache selected by a model instead of inferring it from the dataset.
pub fn for_fingerprint(
    dataset: &Path,
    root: &Path,
    fingerprint: &str,
    retrain: bool,
) -> Result<FeatureTable, CliError> {
    let task = scm_data::dataset::read_spec(dataset)?.task;
    let paired = task.task_type == TaskType::Similarity
        && task.left_column.is_some()
        && task.right_column.is_some();
    let rows = items(dataset, Some(&task), paired)?;
    if rows.is_empty() {
        return Err(invalid(format!(
            "dataset {} has no items to embed",
            dataset.display()
        )));
    }
    let keys = cache_keys(&rows);
    let cache = scm_cache::EmbeddingCache::open(root, fingerprint).map_err(cache_err)?;
    let found = cache.get_many(&keys).map_err(|error| match error {
        scm_cache::Error::Invalid(message)
            if message == "spec.json fingerprint does not match this cache" =>
        {
            invalid("encoder fingerprint does not match the model")
        }
        other => cache_err(other),
    })?;
    if let Some(index) = found.iter().position(Option::is_none) {
        if retrain {
            let n = found.iter().filter(|row| row.is_none()).count();
            let total = rows.len();
            return Err(CliError::new("NOT_IMPLEMENTED", format!(
                "encoding new items is not supported in Rust: {n} of {total} items are not in the cache {}",
                root.display()
            )).with_hint("Embed the dataset with Python first"));
        }
        return Err(invalid(format!(
            "cache miss for encoder fingerprint {fingerprint}: missing embedding for {} in {}",
            keys[index],
            root.display()
        )));
    }
    cached_table(rows, found, paired, Some(task), dataset, &cache, false)
}

fn cache_keys(rows: &[Item]) -> Vec<&str> {
    let mut keys: Vec<_> = rows
        .iter()
        .map(|row| {
            row.sides
                .as_ref()
                .map_or(row.digest.as_str(), |sides| sides.0.as_str())
        })
        .collect();
    keys.extend(
        rows.iter()
            .filter_map(|row| row.sides.as_ref().map(|sides| sides.1.as_str())),
    );
    keys
}

fn cached_table(
    rows: Vec<Item>,
    found: Vec<Option<Vec<f32>>>,
    paired: bool,
    task: Option<TaskSpec>,
    dataset: &Path,
    cache: &scm_cache::EmbeddingCache,
    require_spec: bool,
) -> Result<FeatureTable, CliError> {
    let mut encoder = cache.spec().map_err(cache_err)?;
    // A sweep needs the cache's encoder. Retrain and learning-curve have it in the source model.
    if require_spec && encoder.is_none() {
        return Err(invalid("missing cache: spec.json"));
    }
    let vectors: Vec<Vec<f32>> = found.into_iter().flatten().collect();
    let mut width = vectors.first().map(Vec::len).unwrap_or(0);
    if width == 0 || vectors.iter().any(|row| row.len() != width) {
        return Err(invalid("cached vector dim does not match"));
    }
    let mut x = Vec::with_capacity(vectors.len() * width);
    for row in &vectors {
        x.extend(row.iter().map(|value| f64::from(*value)));
    }
    let pair_width = paired.then_some(width);
    if paired {
        let (left, right) = x.split_at(x.len() / 2);
        (x, width) = pair_features(left, right, width)?;
    }
    let (labels, queries) = targets(rows);
    // A cache supplies vectors only, without a raw tabular transform.
    if encoder
        .as_ref()
        .is_some_and(|s| s.name == "tabular-passthrough")
        && task
            .as_ref()
            .is_some_and(|t| t.task_type == TaskType::Multilabel)
    {
        encoder = None;
    }
    Ok(FeatureTable {
        x,
        width,
        labels,
        queries,
        pair_width,
        task,
        encoder,
        fingerprint: cache.fingerprint().into(),
        modality: modality_of(dataset),
    })
}

struct Item {
    digest: String,
    label: String,
    query: Option<String>,
    sides: Option<(String, String)>,
}

fn targets(rows: Vec<Item>) -> (Vec<String>, Option<Vec<String>>) {
    let queries = rows.iter().map(|row| row.query.clone()).collect();
    (rows.into_iter().map(|row| row.label).collect(), queries)
}

pub(crate) fn label_at(
    column: &ColumnValues,
    index: usize,
    task: TaskType,
) -> Result<String, CliError> {
    match column {
        ColumnValues::Text(values) => {
            let label = &values[index];
            if label.is_empty() && task != TaskType::Multilabel {
                return Err(invalid(format!(
                    "row {index} {} label is empty",
                    task.name()
                )));
            }
            Ok(label.clone())
        }
        ColumnValues::Float(values) => serde_json::Number::from_f64(values[index])
            .map(|number| number.to_string())
            .ok_or_else(|| invalid("item label must be a string or number")),
    }
}

fn items(dir: &Path, task: Option<&TaskSpec>, paired: bool) -> Result<Vec<Item>, CliError> {
    let table = scm_data::dataset::read_items_table(dir)?;
    let hashes = table
        .text_column("content_sha256")
        .ok_or_else(|| invalid("missing content_sha256 column"))?;
    let labels = &table
        .column("label")
        .ok_or_else(|| invalid("missing label column"))?
        .values;
    let excluded: HashSet<_> = scm_data::dataset::read_excluded(dir)?.into_iter().collect();
    let queries = table
        .text_column("group_id")
        .or_else(|| table.text_column(task?.query_column.as_deref()?));
    let meta = table.text_column("meta");
    let task_type = task.map_or(TaskType::Classification, |spec| spec.task_type);
    let mut items = Vec::new();
    for (index, (id, digest)) in table.item_ids().iter().zip(hashes).enumerate() {
        if excluded.contains(id) {
            continue;
        }
        let digest = digest.trim().to_ascii_lowercase();
        if digest.len() != 64 || !digest.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return Err(invalid(format!(
                "item {id:?} content_sha256 must be 64 hex characters"
            )));
        }
        let label = label_at(labels, index, task_type)?;
        let sides = if paired {
            let meta: Value = meta
                .and_then(|values| values.get(index))
                .and_then(|value| serde_json::from_str(value).ok())
                .ok_or_else(|| invalid(format!("item '{id}' is missing pair sides")))?;
            let side = |key| {
                meta.get(key)
                    .and_then(Value::as_str)
                    .map(|hash| hash.trim().to_ascii_lowercase())
                    .ok_or_else(|| invalid(format!("item '{id}' is missing {key}")))
            };
            Some((side("left_sha256")?, side("right_sha256")?))
        } else {
            None
        };
        let query = queries.and_then(|values| values.get(index)).cloned();
        items.push(Item {
            digest,
            label,
            query,
            sides,
        });
    }
    Ok(items)
}

fn csv_labels(path: &Path) -> Result<(Vec<String>, Option<Vec<String>>), CliError> {
    let text = std::fs::read_to_string(path)
        .map_err(|err| invalid(format!("could not read {}: {err}", path.display())))?;
    let mut lines = text.lines().filter(|line| !line.trim().is_empty());
    let header = lines
        .next()
        .ok_or_else(|| invalid(format!("{} has no rows", path.display())))?;
    let columns = split(header);
    let width = columns.len();
    let query = columns
        .iter()
        .position(|&name| name == "query_id" || name == "group_id");
    let mut queries = query.map(|_| Vec::new());
    if width < 1 {
        return Err(invalid(format!("{} has no target column", path.display())));
    }
    let mut labels = Vec::new();
    for line in lines {
        let cells = split(line);
        if cells.len() != width {
            return Err(invalid(format!("{} has a short row", path.display())));
        }
        if let Some((ids, id)) = queries
            .as_mut()
            .zip(query.and_then(|index| cells.get(index)))
        {
            ids.push((*id).to_string());
        }
        labels.push(cells[width - 1].to_string());
    }
    if labels.is_empty() {
        return Err(invalid(format!("{} has no rows", path.display())));
    }
    Ok((labels, queries))
}

fn split(line: &str) -> Vec<&str> {
    line.trim()
        .trim_end_matches('\r')
        .split(',')
        .map(str::trim)
        .collect()
}

fn fingerprint_dirs(root: &Path) -> Result<Vec<String>, CliError> {
    let mut names = Vec::new();
    for entry in std::fs::read_dir(root).map_err(|err| invalid(err.to_string()))? {
        let entry = entry.map_err(|err| invalid(err.to_string()))?;
        if !entry.path().is_dir() {
            continue;
        }
        let Some(name) = entry.file_name().to_str().map(str::to_string) else {
            continue;
        };
        if name.len() == 64 && name.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            names.push(name);
        }
    }
    Ok(names)
}

fn missing_keys(keys: &[&str], found: &[Option<Vec<f32>>]) -> Vec<String> {
    keys.iter()
        .zip(found)
        .filter(|(_, row)| row.is_none())
        .map(|(key, _)| (*key).to_string())
        .collect()
}

fn modality_of(dir: &Path) -> String {
    let Ok(text) = std::fs::read_to_string(dir.join("dataset.json")) else {
        return "text".into();
    };
    let Ok(value) = serde_json::from_str::<Value>(&text) else {
        return "text".into();
    };
    value
        .get("modalities")
        .and_then(Value::as_object)
        .and_then(|map| {
            if map.len() > 1 {
                Some("fusion".into())
            } else {
                map.keys().next().cloned()
            }
        })
        .unwrap_or_else(|| "text".into())
}

fn cache_err(err: scm_cache::Error) -> CliError {
    invalid(err.to_string())
}

fn invalid(message: impl Into<String>) -> CliError {
    CliError::new("INVALID_INPUT", message.into())
}

#[test]
fn empty_item_label_is_only_valid_for_multilabel() {
    let labels = ColumnValues::Text(vec![String::new()]);
    assert_eq!(label_at(&labels, 0, TaskType::Multilabel).unwrap(), "");
    let err = label_at(&labels, 0, TaskType::Classification).unwrap_err();
    assert_eq!(err.code, "INVALID_INPUT");
    assert!(err.message.contains("classification label is empty"));
}
