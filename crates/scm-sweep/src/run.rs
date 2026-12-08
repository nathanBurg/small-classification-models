//! `sweep/trials.jsonl` and `sweep/sweep.json`, from `write_dataset`, `_write_splits`,
//! `EmbeddingCache`, `read_trial_results`, and `load_leaderboard`.

use crate::parquet::{self, Cell};
use crate::{Dataset, Family, Labels, SweepConfig, SweepResult, Sweeper, Task};
use scm_cache::EmbeddingCache;
use scm_core::Result;
use serde_json::Value;
use std::fs;
use std::path::Path;

const KNOWN: &[&str] = &["logreg", "ridge", "knn", "prototype", "rf", "mlp", "lightgbm", "xgboost", "linear_svc", "linear_svr", "svc", "svr"];
type Folds = Vec<(Vec<usize>, Vec<usize>)>;

pub fn run_dir(dir: &Path) -> Result<SweepResult> {
    let chosen = families(dir)?;
    let (fingerprint, width_hint) = cache_dir(dir)?;
    let cache = EmbeddingCache::open(&dir.join("embeddings"), &fingerprint).map_err(cache_err)?;
    if cache.usage().map_err(cache_err)?.n_shards == 0 {
        return Err(invalid("missing cache: no shard files"));
    }
    let spec = dataset_spec(dir)?;
    let table = items(dir)?;
    let hashes: Vec<&str> = table.hashes.iter().map(String::as_str).collect();
    let mut flat = Vec::new();
    let mut width = None;
    for (index, row) in cache.get_many(&hashes).map_err(cache_err)?.into_iter().enumerate() {
        let Some(row) = row else {
            return Err(invalid(&format!("shape mismatch: cache is missing content hash at row {index}")));
        };
        if width.is_some_and(|width| width != row.len()) || row.is_empty() {
            return Err(invalid("shape mismatch: embedding rows have different widths"));
        }
        width = Some(row.len());
        flat.extend(row.iter().map(|value| f64::from(*value)));
    }
    let width = width.unwrap_or(0);
    if width_hint.is_some_and(|hint| hint != width) {
        return Err(invalid("shape mismatch: embedding width does not match spec.dim"));
    }
    let (labels, task) = labels_for(&spec, &table)?;
    let (folds, split, seed) = folds(dir, &table.ids)?;
    let result = Sweeper::new(SweepConfig {
        task,
        families: grid(&chosen, task)?,
        n_splits: folds.len(),
        max_trials: None,
        time_budget: None,
        max_minutes: None,
        seed,
        folds: Some(folds),
        metric: None,
    })
    .fit(&Dataset { x: flat, width, labels })?;
    write_outputs(dir, &result, &spec, &split, seed)?;
    if let (Some(summary), Some(head @ (crate::Head::Rf(_) | crate::Head::Mlp(_) | crate::Head::Gbdt(..)))) = (&result.summary, &result.best) {
        let stamp = scm_models::ArtifactStamp {
            created_at: summary.started_at.clone(),
            fingerprint,
            dataset: spec.name,
            version: spec.version,
        };
        let task = Some(&summary.task);
        let model = dir.join("model");
        match head {
            crate::Head::Rf(head) => scm_models::write_rf_sweep_artifact(&model, head, &stamp, None, task, None),
            crate::Head::Gbdt(head, _) => scm_models::write_gbdt_sweep_artifact(&model, head, &stamp, None, task, None),
            crate::Head::Mlp(head) => scm_models::write_mlp_sweep_artifact(&model, head, &stamp, None, task, None),
            _ => Ok(()),
        }
        .map_err(crate::model)?;
    }
    Ok(result)
}

struct Spec {
    name: String,
    version: String,
    task: String,
    classes: Vec<String>,
}
struct Table {
    ids: Vec<String>,
    hashes: Vec<String>,
    labels: Vec<Cell>,
}

fn families(dir: &Path) -> Result<Option<Vec<String>>> {
    let path = if dir.join("scm.yaml").is_file() {
        dir.join("scm.yaml")
    } else if dir.join("project.json").is_file() {
        dir.join("project.json")
    } else {
        return Ok(None);
    };
    let value: Value = serde_json::from_str(&fs::read_to_string(&path).map_err(|err| invalid(&format!("could not read {}: {err}", path.display())))?)
        .map_err(|_| invalid(&format!("{} is not the JSON project document", path.display())))?;
    let Some(list) = value.get("sweep").and_then(|sweep| sweep.get("families")).and_then(Value::as_array) else {
        return Ok(None);
    };
    let names: Vec<String> = list.iter().filter_map(Value::as_str).map(str::to_string).collect();
    if names.len() != list.len() || names.is_empty() {
        return Err(invalid("unknown family: sweep.families must be non-empty strings"));
    }
    for name in &names {
        if !KNOWN.contains(&name.as_str()) {
            return Err(invalid(&format!("unknown family: {name}")));
        }
    }
    Ok(Some(names))
}

fn grid(names: &Option<Vec<String>>, task: Task) -> Result<Vec<Family>> {
    let names = names.clone().unwrap_or_else(|| match task {
        Task::Classification => vec!["logreg".into(), "knn".into(), "prototype".into()],
        _ => vec!["ridge".into()],
    });
    names
        .iter()
        .map(|name| {
            let family = Family::default_grid(name).ok_or_else(|| invalid(&format!("unknown family: {name}")))?;
            family.check_task(task)?;
            Ok(family)
        })
        .collect()
}

fn dataset_spec(dir: &Path) -> Result<Spec> {
    let text = fs::read_to_string(dir.join("dataset/dataset.json")).map_err(|err| invalid(&format!("invalid run dir: missing dataset.json: {err}")))?;
    let value: Value = serde_json::from_str(&text).map_err(|_| invalid("invalid run dir: dataset.json"))?;
    let classes = value["task"]["classes"]
        .as_array()
        .map(|items| items.iter().filter_map(Value::as_str).map(str::to_string).collect())
        .unwrap_or_default();
    Ok(Spec {
        name: value["name"].as_str().unwrap_or("dataset").into(),
        version: value["version"].as_str().unwrap_or("0").into(),
        task: value["task"]["type"].as_str().unwrap_or("").into(),
        classes,
    })
}

fn items(dir: &Path) -> Result<Table> {
    let columns = parquet::read_table(&dir.join("dataset/items.parquet"))?;
    let (ids, hashes, labels) = (column(&columns, "item_id")?, column(&columns, "content_sha256")?, column(&columns, "label")?);
    if ids.len() != hashes.len() || ids.len() != labels.len() || ids.is_empty() {
        return Err(invalid("shape mismatch: items.parquet columns differ in length"));
    }
    Ok(Table {
        ids: texts(ids)?,
        hashes: texts(hashes)?,
        labels: labels.to_vec(),
    })
}

fn column<'a>(columns: &'a [(String, Vec<Cell>)], name: &str) -> Result<&'a [Cell]> {
    columns
        .iter()
        .find(|(key, _)| key == name)
        .map(|(_, values)| values.as_slice())
        .ok_or_else(|| invalid(&format!("shape mismatch: items.parquet is missing {name}")))
}

fn texts(cells: &[Cell]) -> Result<Vec<String>> {
    cells
        .iter()
        .map(|cell| match cell {
            Cell::Text(text) => Ok(text.clone()),
            _ => Err(invalid("shape mismatch: expected a string column")),
        })
        .collect()
}

fn labels_for(spec: &Spec, table: &Table) -> Result<(Labels, Task)> {
    match spec.task.as_str() {
        "classification" => {
            let raw = texts(&table.labels)?;
            let names = if spec.classes.is_empty() { sorted_unique(&raw) } else { spec.classes.clone() };
            if names.len() < 2 {
                return Err(invalid("shape mismatch: classification needs two classes"));
            }
            let y = raw
                .iter()
                .map(|label| names.iter().position(|name| name == label).ok_or_else(|| invalid("shape mismatch: label is outside task.classes")))
                .collect::<Result<Vec<_>>>()?;
            Ok((Labels::Class { y, names }, Task::Classification))
        }
        "regression" => {
            let y = table
                .labels
                .iter()
                .map(|cell| match cell {
                    Cell::Float(value) if value.is_finite() => Ok(*value),
                    Cell::Int(value) => Ok(f64::from(*value)),
                    _ => Err(invalid("shape mismatch: regression label is not a finite number")),
                })
                .collect::<Result<Vec<_>>>()?;
            Ok((Labels::Value(y), Task::Regression))
        }
        other => Err(invalid(&format!("unknown family: task {other} is not classification or regression"))),
    }
}

fn sorted_unique(labels: &[String]) -> Vec<String> {
    let mut names = labels.to_vec();
    names.sort_by(|left, right| left.as_bytes().cmp(right.as_bytes()));
    names.dedup();
    names
}

fn cache_dir(dir: &Path) -> Result<(String, Option<usize>)> {
    let root = dir.join("embeddings");
    if !root.is_dir() {
        return Err(invalid("missing cache: embeddings directory"));
    }
    let mut found = Vec::new();
    for entry in fs::read_dir(&root).map_err(|err| invalid(&format!("missing cache: {err}")))? {
        let entry = entry.map_err(|err| invalid(&format!("missing cache: {err}")))?;
        if entry.path().join("spec.json").is_file() {
            found.push(entry.file_name().to_string_lossy().into_owned());
        }
    }
    if found.is_empty() {
        return Err(invalid("missing cache: no fingerprint directory"));
    }
    if found.len() != 1 {
        return Err(invalid("shape mismatch: expected one encoder cache"));
    }
    let fingerprint = found.remove(0);
    let spec: Value = serde_json::from_str(&fs::read_to_string(root.join(&fingerprint).join("spec.json")).map_err(|err| invalid(&format!("corrupt cache: {err}")))?)
        .map_err(|_| invalid("corrupt cache: spec.json"))?;
    Ok((fingerprint, spec.get("dim").and_then(Value::as_u64).map(|dim| dim as usize)))
}

fn folds(dir: &Path, ids: &[String]) -> Result<(Folds, String, u64)> {
    let manifest: Value = serde_json::from_str(&fs::read_to_string(dir.join("dataset/splits/splits.json")).map_err(|_| invalid("invalid run dir: missing splits.json"))?)
        .map_err(|_| invalid("invalid run dir: splits.json"))?;
    let splits = manifest.get("splits").and_then(Value::as_object).ok_or_else(|| invalid("invalid run dir: splits.json"))?;
    let (name, body) = splits
        .iter()
        .find(|(_, body)| body.get("kind").and_then(Value::as_str) == Some("kfold"))
        .ok_or_else(|| invalid("invalid run dir: no k-fold split"))?;
    // k comes from the manifest, the same way Python's `_read_fold_file` reads it. Never size the split from max(fold).
    let k = body
        .get("k")
        .and_then(Value::as_i64)
        .filter(|k| (2..=i64::from(i32::MAX)).contains(k))
        .ok_or_else(|| invalid(&format!("invalid run dir: split {name} k must be an integer >= 2")))?;
    let k = k as i32;
    let file = format!("{name}.parquet");
    let columns = parquet::read_table(&dir.join("dataset/splits").join(&file))?;
    let fold_ids = texts(column(&columns, "item_id")?)?;
    let fold_of = numbers(column(&columns, "fold")?)?;
    if fold_ids.len() != ids.len() {
        return Err(invalid("shape mismatch: fold file row count"));
    }
    let mut assigned = vec![None; ids.len()];
    for (item, fold) in fold_ids.iter().zip(fold_of) {
        let row = ids.iter().position(|id| id == item).ok_or_else(|| invalid("shape mismatch: fold item is not in the dataset"))?;
        if assigned[row].replace(fold).is_some() {
            return Err(invalid("shape mismatch: duplicate fold item"));
        }
        if fold < 0 || fold >= k {
            return Err(invalid(&format!("split {name} file {file} fold id {fold} is outside 0..{}", k - 1)));
        }
    }
    let mut present: Vec<i32> = assigned.iter().copied().flatten().collect();
    present.sort_unstable();
    present.dedup();
    if present.len() != k as usize {
        let missing = present.iter().enumerate().position(|(index, fold)| *fold != index as i32).unwrap_or(present.len());
        return Err(invalid(&format!("split {name} file {file} fold id {missing} is empty")));
    }
    let mut folds = Vec::with_capacity(k as usize);
    for fold in 0..k {
        let mut val: Vec<usize> = assigned.iter().enumerate().filter(|(_, value)| **value == Some(fold)).map(|(index, _)| index).collect();
        let mut train: Vec<usize> = assigned
            .iter()
            .enumerate()
            .filter(|(_, value)| value.is_some() && **value != Some(fold))
            .map(|(index, _)| index)
            .collect();
        train.sort_unstable();
        val.sort_unstable();
        folds.push((train, val));
    }
    Ok((folds, name.clone(), body.get("seed").and_then(Value::as_u64).unwrap_or(0)))
}

fn numbers(cells: &[Cell]) -> Result<Vec<i32>> {
    cells
        .iter()
        .map(|cell| match cell {
            Cell::Int(value) => Ok(*value),
            Cell::Float(value) if value.fract() == 0.0 => Ok(*value as i32),
            _ => Err(invalid("shape mismatch: fold column is not an integer")),
        })
        .collect()
}

fn write_outputs(dir: &Path, result: &SweepResult, spec: &Spec, split: &str, seed: u64) -> Result<()> {
    let sweep = dir.join("sweep");
    fs::create_dir_all(sweep.join("artifacts")).map_err(|err| invalid(&err.to_string()))?;
    let mut lines = String::new();
    for trial in &result.trials {
        let mut trial = trial.clone();
        if let Some(cv) = trial.cv.as_mut() {
            cv.splits = split.to_string();
            cv.version = Some(spec.version.clone());
        }
        lines.push_str(&serde_json::to_string(&trial)?);
        lines.push('\n');
    }
    fs::write(sweep.join("trials.jsonl"), lines).map_err(|err| invalid(&err.to_string()))?;
    let Some(mut summary) = result.summary.clone() else { return Ok(()) };
    summary.sweep_id = "sweep".into();
    summary.dataset.name = spec.name.clone();
    summary.dataset.version = spec.version.clone();
    summary.dataset.split = Some(split.to_string());
    summary.search.seed = seed;
    summary.search.cv.splits = split.to_string();
    summary.search.cv.version = Some(spec.version.clone());
    summary.trials_file = "trials.jsonl".into();
    scm_core::durable::atomic_replace_text(sweep.join("sweep.json"), &(serde_json::to_string_pretty(&summary)? + "\n")).map_err(|err| invalid(&err.to_string()))?;
    Ok(())
}

fn cache_err(err: scm_cache::Error) -> scm_core::Error {
    let text = err.to_string();
    if text.contains("No such file") || text.contains("not found") {
        invalid(&format!("missing cache: {text}"))
    } else {
        invalid(&format!("corrupt cache: {text}"))
    }
}

fn invalid(message: &str) -> scm_core::Error {
    scm_core::Error::InvalidInput(message.to_string())
}
