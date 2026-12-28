//! `scm evaluate` scores an artifact on embeddings, raw tabular data, or an imported dataset.
#[path = "evaluate_text.rs"]
mod imported;

use scm_core::CliError;
use scm_core::types::TaskType;
use scm_data::dataset::{
    read_csv_rows, read_excluded, read_items_table, read_parquet_rows_with_list_label,
    tabular_label,
};
use scm_models::Model;
use serde_json::{Map, Value, json};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

const MODEL_HINT: &str = "Pass a directory that contains manifest.json";
const LABEL_HINT: &str = "Pass data whose labels are a subset of the model";
const THREADS: &str = "--max-threads must be an integer from 1 to 1024";
const KEYS: [&str; 5] = [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
];
struct Threads(Vec<Option<String>>);

impl Drop for Threads {
    fn drop(&mut self) {
        for (key, prior) in KEYS.iter().zip(self.0.drain(..)) {
            // SAFETY: restores the variables captured before scoring.
            match prior {
                Some(value) => unsafe { std::env::set_var(key, value) },
                None => unsafe { std::env::remove_var(key) },
            }
        }
    }
}

pub struct Run<'a> {
    pub threads: Option<&'a str>,
    pub latency: bool,
    pub model_dir: Option<&'a Path>,
    pub cache: Option<&'a str>,
    pub registry: Option<&'a Path>,
    pub json_mode: bool,
}

pub fn run(model: &str, data: &str, opts: Run<'_>) -> Result<Value, CliError> {
    let Run {
        threads,
        latency,
        json_mode,
        ..
    } = opts;
    let _threads = limit(threads.or(latency.then_some("1")))?;
    let model_dir = resolve(Path::new(model))?;
    let loaded = Model::load_for_evaluate(&model_dir).map_err(model_err)?;
    if loaded.manifest.encoders.len() != 1 {
        return Err(CliError::new(
            "NOT_IMPLEMENTED",
            "evaluate supports exactly one encoder",
        ));
    }
    let dataset = Path::new(data);
    if !dataset.exists() {
        return Err(CliError::new(
            "NOT_FOUND",
            format!("Dataset not found: {}", dataset.display()),
        )
        .with_hint("Check that the path exists and is readable"));
    }
    let csv = if !loaded.has_tabular_state() && dataset.ends_with("data.csv") && dataset.is_file() {
        dataset.to_owned()
    } else {
        dataset.join("data.csv")
    };
    let task = loaded.manifest.task.task_type.name();
    let (table, raw, embedded, skipped, mut probe) = if csv.is_file() {
        if latency {
            return Err(invalid(
                "--latency requires raw tabular data or an imported text dataset",
            ));
        }
        (read_table(&csv)?, Vec::new(), 0, 0, None)
    } else if let Some(spec) = imported::non_tabular_spec(dataset)? {
        let encoded = imported::encode(&loaded, dataset, &spec, &opts)?;
        (
            encoded.table,
            Vec::new(),
            encoded.embedded,
            encoded.skipped,
            encoded.probe,
        )
    } else {
        if !loaded.has_tabular_state() {
            return Err(crate::predict::raw_encoder_unavailable(&loaded));
        }
        let (rows, labels) = raw_table(dataset, loaded.manifest.task.task_type)?;
        if rows.is_empty() {
            return Err(invalid("tabular dataset has no rows to score"));
        }
        crate::sweep_cmd::checkpoint()?;
        crate::progress::embed(json_mode, "evaluate", 0, 1, "start")?;
        let x = loaded.encode_tabular(&rows).map_err(model_err)?;
        crate::progress::embed(json_mode, "evaluate", rows.len(), rows.len(), "done")?;
        let table = Table {
            rows: x.nrows(),
            width: x.ncols(),
            x: x.into_raw_vec_and_offset().0,
            labels,
        };
        let mut seen = BTreeSet::new();
        // Python counts the full batch when it writes at least one new vector.
        let embedded = rows
            .chunks(16)
            .filter(|chunk| {
                let prior = seen.len();
                seen.extend(chunk.iter().map(|row| serde_json::to_string(row).unwrap()));
                seen.len() > prior
            })
            .map(<[_]>::len)
            .sum();
        let skipped = rows.len() - embedded;
        (table, rows, embedded, skipped, None)
    };
    crate::sweep_cmd::checkpoint()?;
    let scored = match loaded.manifest.task.task_type {
        TaskType::Multilabel => multilabel(&loaded, &table)?,
        TaskType::Classification => classify(&loaded, &table)?,
        TaskType::Regression if raw.is_empty() => regress(&loaded, &table)?,
        _ => return Err(unsupported(task)),
    };
    let mut body = json!({
        "command": "evaluate",
        "model_dir": model_dir.display().to_string(),
        "dataset": data,
        "task": task,
        "n_rows": table.rows,
        "n_embedded": embedded,
        "n_skipped": skipped,
        "schema_version": 1,
        "metrics": scored.metrics,
    });
    if let Some(rows) = scored.rows {
        body["rows"] = json!(rows);
        body["per_label"] = scored.per_class;
    } else if scored.per_class.is_object() {
        body["per_class"] = scored.per_class;
        body["confusion_matrix"] = scored.matrix;
    }
    if latency {
        let row = match probe.as_mut() {
            Some(probe) => probe.measure(&loaded, threads)?,
            None => measure_latency(&loaded, &raw[..1], threads)?,
        };
        body["latency"] = json!([row]);
    }
    crate::sweep_cmd::checkpoint()?;
    finish(&body, json_mode)?;
    Ok(body)
}

fn unsupported(task: &str) -> CliError {
    CliError::new(
        "NOT_IMPLEMENTED",
        format!("evaluate does not score {task} yet"),
    )
    .with_hint("Pass a classification model")
}

type Row = Map<String, Value>;

fn raw_table(path: &Path, task: TaskType) -> Result<(Vec<Row>, Vec<String>), CliError> {
    if path.join("dataset.json").is_file() {
        let table = read_items_table(path)?;
        let excluded: BTreeSet<_> = read_excluded(path)?.into_iter().collect();
        let (Some(features), Some(labels)) =
            (table.text_column("features"), table.text_column("label"))
        else {
            return Err(invalid(
                "expected tabular features and classification labels",
            ));
        };
        return table
            .item_ids()
            .iter()
            .zip(features.iter().zip(labels))
            .filter(|(id, _)| !excluded.contains(*id))
            .map(|(_, (cell, label))| Ok((serde_json::from_str(cell)?, label.clone())))
            .collect::<Result<Vec<_>, serde_json::Error>>()
            .map(|pairs| pairs.into_iter().unzip())
            .map_err(|err| invalid(format!("invalid tabular features: {err}")));
    }
    let ext = path.extension().unwrap_or_default().to_ascii_lowercase();
    let mut rows = match ext.to_str() {
        Some("csv") if path.is_file() => read_csv_rows(path)?,
        Some("parquet") if path.is_file() => read_parquet_rows_with_list_label(
            path,
            (task == TaskType::Multilabel).then_some("label"),
        )?,
        _ => {
            return Err(invalid(format!(
                "{} is not a CSV or Parquet table",
                path.display()
            )));
        }
    };
    if rows.is_empty() {
        return Err(invalid(format!("{} has no rows", path.display()))
            .with_hint("Add a header and at least one row"));
    }
    let labels = rows
        .iter_mut()
        .enumerate()
        .map(|(i, row)| {
            let label = row.remove("label").ok_or_else(|| {
                invalid(format!("{} is missing a label column", path.display()))
                    .with_hint("Name the target column label")
            })?;
            if row.is_empty() {
                return Err(invalid(format!("row {i} has no feature columns")));
            }
            if task == TaskType::Multilabel {
                return scm_data::dataset::multilabel_cell(&label, &format!("row {i}"));
            }
            tabular_label(&label, &format!("row {i} item {i}"))
        })
        .collect::<Result<_, _>>()?;
    Ok((rows, labels))
}

fn measure_latency(model: &Model, row: &[Row], threads: Option<&str>) -> Result<Value, CliError> {
    let x = model.encode_tabular(row).map_err(model_err)?;
    let encoder = time_calls(|| model.encode_tabular(row).map_err(model_err))?;
    let head = time_calls(|| model.predict(x.clone().view()).map_err(model_err))?;
    Ok(latency_body(threads, encoder, head))
}

fn latency_body(threads: Option<&str>, encoder: (f64, f64), head: (f64, f64)) -> Value {
    json!({
        "threads": threads.map_or(1, |value| value.trim().parse::<u32>().expect("validated threads")),
        "hardware_profile": "local",
        "encoder_ms_p50": encoder.0, "encoder_ms_p95": encoder.1,
        "head_ms_p50": head.0, "head_ms_p95": head.1,
    })
}

fn time_calls<T>(mut call: impl FnMut() -> Result<T, CliError>) -> Result<(f64, f64), CliError> {
    for _ in 0..20 {
        std::hint::black_box(call()?);
    }
    let mut samples = [0.0; 200];
    for sample in &mut samples {
        let start = std::time::Instant::now();
        std::hint::black_box(call()?);
        *sample = start.elapsed().as_secs_f64() * 1000.0;
    }
    samples.sort_unstable_by(f64::total_cmp);
    let percentile = |p: f64| {
        let index = p * (samples.len() - 1) as f64;
        let lower = index.floor() as usize;
        samples[lower] + (index.fract()) * (samples[lower + 1] - samples[lower])
    };
    Ok((percentile(0.50), percentile(0.95)))
}

struct Score {
    rows: Option<Vec<Value>>,
    metrics: Value,
    per_class: Value,
    matrix: Value,
}

fn multilabel(model: &Model, table: &Table) -> Result<Score, CliError> {
    let names = classes(model);
    let indicators = |labels: &Vec<String>| scm_data::dataset::label_indicators(&names, labels);
    let truth = table
        .labels
        .iter()
        .map(|cell| indicators(&scm_data::dataset::multilabel(cell)?))
        .collect::<Result<Vec<_>, _>>()?;
    let batch = predict(model, table)?;
    let predicted = batch
        .label_sets
        .iter()
        .map(indicators)
        .collect::<Result<Vec<_>, _>>()?;
    let mut metrics = scm_eval::multilabel_metrics(&truth, &predicted, &names)
        .map_err(|err| invalid(err.to_string()))?;
    let mut per_label = json!({});
    for (i, name) in names.iter().enumerate() {
        for key in ["precision", "recall", "f1"] {
            per_label[name][key] = json!(metrics.remove(&format!("{key}/{name}")));
        }
        per_label[name]["support"] = json!(truth.iter().filter(|row| row[i]).count());
    }
    let inputs: Vec<_> = (0..table.rows).map(|i| i.to_string()).collect();
    let rows = crate::predict::rows(&inputs, None, model, &batch, true)?;
    Ok(Score {
        metrics: json!(metrics),
        per_class: per_label,
        matrix: Value::Null,
        rows: Some(rows),
    })
}

fn classify(model: &Model, table: &Table) -> Result<Score, CliError> {
    let names = classes(model);
    let mut unknown = BTreeSet::new();
    let mut y_true = Vec::with_capacity(table.labels.len());
    for (row, label) in table.labels.iter().enumerate() {
        if label.is_empty() {
            return Err(invalid(format!("row {row} classification label is empty")));
        }
        match names.iter().position(|name| name == label) {
            Some(index) => y_true.push(index as i32),
            None => {
                unknown.insert(label.clone());
            }
        }
    }
    if !unknown.is_empty() {
        let listed = unknown.into_iter().collect::<Vec<_>>().join(", ");
        return Err(invalid(format!("labels not in the model: {listed}")).with_hint(LABEL_HINT));
    }
    let batch = predict(model, table)?;
    let mut y_pred = Vec::with_capacity(batch.labels.len());
    for label in &batch.labels {
        let index = names
            .iter()
            .position(|name| name == label)
            .ok_or_else(|| invalid(format!("labels not in the model: {label}")))?;
        y_pred.push(index as i32);
    }
    let ids: Vec<i32> = (0..names.len() as i32).collect();
    let flat = batch
        .probabilities
        .as_ref()
        .map(|rows| rows.iter().flatten().copied().collect::<Vec<_>>());
    let metrics = scm_eval::classification_metrics(&y_true, &y_pred, &ids, flat.as_deref())
        .map_err(|err| invalid(err.to_string()))?;
    let counts = confusion(&y_true, &y_pred, names.len());
    let mut per_class = serde_json::Map::new();
    for (index, name) in names.iter().enumerate() {
        let support: u64 = counts[index].iter().sum();
        let predicted: u64 = counts.iter().map(|row| row[index]).sum();
        let hit = counts[index][index] as f64;
        let precision = div(hit, predicted as f64);
        let recall = div(hit, support as f64);
        per_class.insert(
            name.clone(),
            json!({"precision": precision, "recall": recall, "f1": div(2.0 * hit, predicted as f64 + support as f64), "support": support}),
        );
    }
    Ok(Score {
        rows: None,
        metrics: json!(metrics),
        per_class: Value::Object(per_class),
        matrix: json!({
            "labels": names,
            "counts": counts,
            "normalized_true": normalize(&counts, Norm::True),
            "normalized_pred": normalize(&counts, Norm::Pred),
            "normalized_all": normalize(&counts, Norm::All),
        }),
    })
}

fn regress(model: &Model, table: &Table) -> Result<Score, CliError> {
    let mut y_true = Vec::with_capacity(table.labels.len());
    for label in &table.labels {
        y_true.push(parse_f64(label).map_err(|_| invalid("regression needs numeric targets"))?);
    }
    let batch = predict(model, table)?;
    let y_pred: Vec<f64> = batch
        .scores
        .iter()
        .map(|row| row.first().copied().unwrap_or(f64::NAN))
        .collect();
    let metrics = scm_eval::regression_metrics(&y_true, &y_pred, true)
        .map_err(|err| invalid(err.to_string()))?;
    Ok(Score {
        rows: None,
        metrics: json!(metrics),
        per_class: Value::Null,
        matrix: Value::Null,
    })
}

fn predict(model: &Model, table: &Table) -> Result<scm_models::PredictionBatch, CliError> {
    let shape = (table.rows, table.width);
    let array = ndarray::Array2::from_shape_vec(shape, table.x.clone())
        .map_err(|err| invalid(err.to_string()))?;
    model.predict(array.view()).map_err(model_err)
}

fn classes(model: &Model) -> Vec<String> {
    if let Some(names) = &model.manifest.task.classes {
        return names.clone();
    }
    model
        .manifest
        .head
        .params
        .get("classes")
        .and_then(Value::as_array)
        .map(|rows| {
            rows.iter()
                .filter_map(|value| value.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default()
}

fn confusion(y_true: &[i32], y_pred: &[i32], k: usize) -> Vec<Vec<u64>> {
    let mut counts = vec![vec![0u64; k]; k];
    for (&truth, &guess) in y_true.iter().zip(y_pred) {
        counts[truth as usize][guess as usize] += 1;
    }
    counts
}

enum Norm {
    True,
    Pred,
    All,
}

fn normalize(counts: &[Vec<u64>], mode: Norm) -> Vec<Vec<f64>> {
    let k = counts.len();
    let total: f64 = counts
        .iter()
        .map(|row| row.iter().sum::<u64>())
        .sum::<u64>() as f64;
    let cols: Vec<f64> = (0..k)
        .map(|col| (0..k).map(|row| counts[row][col]).sum::<u64>() as f64)
        .collect();
    counts
        .iter()
        .map(|row| {
            let row_sum: f64 = row.iter().sum::<u64>() as f64;
            row.iter()
                .enumerate()
                .map(|(col, value)| {
                    let denom = match mode {
                        Norm::True => row_sum,
                        Norm::Pred => cols[col],
                        Norm::All => total,
                    };
                    div(*value as f64, denom)
                })
                .collect()
        })
        .collect()
}

fn div(numer: f64, denom: f64) -> f64 {
    if denom == 0.0 { 0.0 } else { numer / denom }
}

struct Table {
    x: Vec<f64>,
    width: usize,
    rows: usize,
    labels: Vec<String>,
}

fn read_table(path: &Path) -> Result<Table, CliError> {
    let text = std::fs::read_to_string(path).map_err(|err| invalid(err.to_string()))?;
    let mut lines = text.lines().filter(|line| !line.trim().is_empty());
    let header = lines
        .next()
        .ok_or_else(|| invalid(format!("{} has no rows", path.display())))?;
    let width = split(header).len();
    if width < 2 {
        return Err(invalid(format!(
            "{} needs a feature column and a target",
            path.display()
        )));
    }
    let mut x = Vec::new();
    let mut labels = Vec::new();
    for line in lines {
        let cells = split(line);
        if cells.len() != width {
            return Err(invalid(format!("{} has a short row", path.display())));
        }
        for cell in &cells[..width - 1] {
            x.push(
                parse_f64(cell)
                    .map_err(|_| invalid(format!("{} features must be finite", path.display())))?,
            );
        }
        labels.push(cells[width - 1].to_string());
    }
    if labels.is_empty() {
        return Err(invalid(format!("{} has no rows", path.display())));
    }
    Ok(Table {
        x,
        width: width - 1,
        rows: labels.len(),
        labels,
    })
}

fn split(line: &str) -> Vec<&str> {
    line.trim()
        .trim_end_matches('\r')
        .split(',')
        .map(str::trim)
        .collect()
}

fn parse_f64(text: &str) -> Result<f64, ()> {
    let value: f64 = text.parse().map_err(|_| ())?;
    if value.is_finite() {
        Ok(value)
    } else {
        Err(())
    }
}

pub(crate) fn resolve(path: &Path) -> Result<PathBuf, CliError> {
    let path = expand(path.to_string_lossy().as_ref());
    if !path.exists() {
        return Err(
            CliError::new("NOT_FOUND", format!("Model not found: {}", path.display()))
                .with_hint(MODEL_HINT),
        );
    }
    if !path.is_dir() {
        return Err(invalid("Model is not a directory").with_hint(MODEL_HINT));
    }
    if path.join("manifest.json").is_file() {
        return canonical(&path);
    }
    if let Some(found) = nested_model(&path) {
        return canonical(&found);
    }
    Err(
        CliError::new("NOT_FOUND", format!("Model not found: {}", path.display()))
            .with_hint(MODEL_HINT),
    )
}

/// Find an artifact under a run directory or beside a sweep directory.
pub(crate) fn nested_model(path: &Path) -> Option<PathBuf> {
    nested(path).or_else(|| {
        if path.join("sweep.json").is_file() {
            nested(path.parent()?)
        } else {
            None
        }
    })
}

fn nested(parent: &Path) -> Option<PathBuf> {
    ["model", "model-stub"]
        .into_iter()
        .map(|name| parent.join(name))
        .find(|path| path.join("manifest.json").is_file())
}

fn canonical(path: &Path) -> Result<PathBuf, CliError> {
    std::fs::canonicalize(path).map_err(|err| invalid(err.to_string()))
}

fn expand(path: &str) -> PathBuf {
    if path == "~" || path.starts_with("~/") {
        if let Some(home) = std::env::var_os("HOME") {
            return PathBuf::from(home).join(path.trim_start_matches('~').trim_start_matches('/'));
        }
    }
    PathBuf::from(path)
}

fn limit(raw: Option<&str>) -> Result<Threads, CliError> {
    let Some(raw) = raw else {
        return Ok(Threads(Vec::new()));
    };
    let text = raw.trim();
    if text.is_empty() || text.len() > 4 || !text.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(invalid(THREADS));
    }
    let value: u32 = text.parse().map_err(|_| invalid(THREADS))?;
    if !(1..=1024).contains(&value) {
        return Err(invalid(THREADS));
    }
    let written = value.to_string();
    let prior = KEYS
        .iter()
        .map(|key| {
            let prior = std::env::var(key).ok();
            // SAFETY: set for this command and restored when `Threads` drops.
            unsafe { std::env::set_var(key, &written) };
            prior
        })
        .collect();
    Ok(Threads(prior))
}

fn finish(data: &Value, json_mode: bool) -> Result<(), CliError> {
    let data = &scm_core::redact::Redactor::from_env().data(data.clone(), json_mode);
    if json_mode {
        let text = serde_json::to_string_pretty(&json!({"success": true, "data": data}))
            .map_err(|err| CliError::new("INTERNAL", err.to_string()))?;
        println!("{text}");
        return Ok(());
    }
    println!("task: {}", data["task"].as_str().unwrap_or(""));
    println!("rows: {}", data["n_rows"]);
    if let Some(latency) = data.get("latency") {
        println!("latency: {latency}");
    }
    if let Some(metrics) = data["metrics"].as_object() {
        for name in ["accuracy", "macro_f1", "rmse", "mae"] {
            if let Some(value) = metrics.get(name) {
                println!("{name}: {value}");
            }
        }
        for (name, value) in metrics {
            if !matches!(name.as_str(), "accuracy" | "macro_f1" | "rmse" | "mae") {
                println!("{name}: {value}");
            }
        }
    }
    if let Some(rows) = data["per_class"]
        .as_object()
        .or_else(|| data["per_label"].as_object())
        .filter(|rows| !rows.is_empty())
    {
        println!("label\tprecision\trecall\tf1\tsupport");
        for (label, row) in rows {
            println!(
                "{label}\t{}\t{}\t{}\t{}",
                row["precision"], row["recall"], row["f1"], row["support"]
            );
        }
    }
    let labels = data["confusion_matrix"]["labels"].as_array();
    let counts = data["confusion_matrix"]["counts"].as_array();
    if let (Some(labels), Some(counts)) = (labels, counts) {
        let head = labels
            .iter()
            .filter_map(Value::as_str)
            .collect::<Vec<_>>()
            .join("\t");
        println!("confusion\t{head}");
        for (label, row) in labels.iter().zip(counts) {
            let cells = row
                .as_array()
                .map(|values| {
                    values
                        .iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>()
                        .join("\t")
                })
                .unwrap_or_default();
            println!("{}\t{cells}", label.as_str().unwrap_or(""));
        }
    }
    Ok(())
}

fn model_err(err: scm_models::Error) -> CliError {
    match err {
        scm_models::Error::Unsupported(message) => CliError::new("NOT_IMPLEMENTED", message),
        other => invalid(other.to_string()),
    }
}

fn invalid(message: impl Into<String>) -> CliError {
    CliError::new("INVALID_INPUT", message)
}
