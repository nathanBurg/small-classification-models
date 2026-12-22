use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use crate::leaderboard_cmd::Ordered;
use scm_core::types::EncoderRef;
use scm_core::{CliError, EncoderSpec, TaskSpec};
use scm_data::ColumnValues;
use scm_models::tabular::{StateFiles, category, missing, number, save_state};
use scm_sweep::FeatureTable;
use serde_json::{Value, json};

use super::{Train, failed};

pub(crate) struct Fitted {
    pub vectors: Vec<Vec<f32>>,
    pub columns: Vec<Value>,
    pub means: Vec<f64>,
    pub scales: Vec<f64>,
}

pub(crate) fn fit<'a>(
    cells: impl IntoIterator<Item = &'a str>,
    task: scm_core::TaskType,
    validate: impl Fn(usize, &Value) -> Result<(), CliError>,
) -> Result<Fitted, CliError> {
    let mut rows = Vec::new();
    let mut names = Vec::new();
    let mut seen = BTreeSet::new();
    for (index, cell) in cells.into_iter().enumerate() {
        let Ordered(fields) = serde_json::from_str::<Ordered<Value>>(cell).map_err(failed)?;
        for (name, _) in &fields {
            if seen.insert(name.clone()) {
                names.push(name.clone());
            }
        }
        let row = Value::Object(fields.into_iter().collect());
        validate(index, &row)?;
        rows.push(row);
    }
    let mut columns = Vec::new();
    let mut means = Vec::new();
    let mut scales = Vec::new();
    let mut vectors = vec![Vec::new(); rows.len()];
    if names.is_empty() {
        return Err(failed("tabular fit needs at least one feature column"));
    }
    for name in names {
        let cells = rows
            .iter()
            .map(|row| {
                row.get(&name)
                    .ok_or_else(|| failed(format!("missing tabular column(s): {name}")))
            })
            .collect::<Result<Vec<_>, _>>()?;
        if task == scm_core::TaskType::Multilabel {
            // The sweep fits zscore on each training fold, so this encoder is stateless.
            columns.push(json!({"name": name, "op": "standardize"}));
            means.push(0.);
            scales.push(1.);
            for (row, cell) in vectors.iter_mut().zip(cells) {
                row.push(number(cell).ok_or_else(|| {
                    super::invalid("multilabel tabular encoding requires numeric features")
                })? as f32);
            }
        } else if cells
            .iter()
            .all(|cell| missing(cell) || number(cell).is_some())
        {
            let values: Vec<_> = cells.iter().filter_map(|v| number(v)).collect();
            let count = values.len().max(1) as f64;
            let mean = if values.is_empty() {
                0.0
            } else {
                pairwise(&values) / count
            };
            let squares: Vec<f64> = values.iter().map(|v| (v - mean).powi(2)).collect();
            let scale = (pairwise(&squares) / count).sqrt();
            let scale = if scale == 0.0 { 1.0 } else { scale };
            means.push(mean);
            scales.push(scale);
            columns.push(json!({"name": name, "op": "standardize"}));
            for (row, value) in vectors.iter_mut().zip(cells) {
                row.push(((number(value).unwrap_or(mean) - mean) / scale) as f32);
            }
        } else {
            let values: Vec<_> = cells
                .iter()
                .map(|v| (!missing(v)).then(|| category(v)))
                .collect();
            let vocab: BTreeSet<_> = values.iter().flatten().cloned().collect();
            for (row, value) in vectors.iter_mut().zip(values) {
                row.extend(
                    vocab
                        .iter()
                        .map(|key| f32::from(value.as_ref() == Some(key))),
                );
            }
            columns.push(json!({"name": name, "op": "onehot", "vocab": vocab}));
        }
    }
    Ok(Fitted {
        vectors,
        columns,
        means,
        scales,
    })
}

pub(super) fn prepare(
    stage: &Path,
    task: TaskSpec,
    stamp: &str,
    args: &Train,
) -> Result<(FeatureTable, EncoderRef, StateFiles), CliError> {
    let table = scm_data::dataset::read_items_table(&stage.join("dataset"))?;
    let cells = table.text_column("features").expect("imported features");
    let labels = match &table.column("label").expect("imported labels").values {
        ColumnValues::Text(labels) => labels.clone(),
        ColumnValues::Float(labels) => labels.iter().map(ToString::to_string).collect(),
    };
    let Fitted {
        mut vectors,
        columns,
        means,
        scales,
    } = fit(cells.iter().map(String::as_str), task.task_type, |_, _| {
        Ok(())
    })?;
    let width = vectors[0].len();
    let mut spec: EncoderSpec = serde_json::from_value(
        serde_json::from_str::<Value>(include_str!("../../../../contracts/encoders.json"))
            .map_err(failed)?["encoders"]
            .as_array()
            .and_then(|items| items.iter().find(|v| v["name"] == "tabular-passthrough"))
            .cloned()
            .ok_or_else(|| failed("missing tabular encoder spec"))?,
    )
    .map_err(failed)?;
    spec.dim = u32::try_from(width).map_err(failed)?;
    let fingerprint = spec.fingerprint().map_err(failed)?;
    let token = fit_key(&columns, &means, &scales);
    let root = stage.join("embeddings").join(token);
    let cache_dir = root.join(&fingerprint);
    crate::embed::write_spec(&cache_dir, &spec)?;
    let cache = scm_cache::EmbeddingCache::open(&root, &fingerprint).map_err(failed)?;
    let hashes = table
        .text_column("content_sha256")
        .expect("validated digest column");
    let keys: Vec<_> = hashes.iter().map(String::as_str).collect();
    let cached = cache.get_many(&keys).map_err(failed)?;
    let mut entries = Vec::new();
    for ((hash, row), found) in keys.into_iter().zip(&mut vectors).zip(cached) {
        if let Some(found) = found {
            *row = found;
        } else {
            entries.push((hash, row.as_slice()));
        }
    }
    let put = scm_cache::Put {
        backend: "tabular",
        backend_version: "1",
        created_at: stamp,
        shard_id: None,
    };
    for chunk in entries.chunks(args.batch_size as usize) {
        if crate::sweep_cmd::cancelled() {
            return Err(CliError::new("INTERRUPTED", "cancelled"));
        }
        cache.put_many(chunk, &put).map_err(failed)?;
    }
    let access = json!({"last_access": stamp}).to_string();
    fs::write(cache_dir.join("access.json"), access).map_err(failed)?;
    let (state, files) = save_state(width, &columns, &means, &scales).map_err(failed)?;
    let encoder = EncoderRef {
        name: spec.name.clone(),
        fingerprint: fingerprint.clone(),
        model_id: spec.model_id,
        revision: spec.revision,
        pooling: spec.pooling,
        dim: spec.dim,
        license: spec.license,
        gated: spec.gated,
        state: Some(state),
    };
    let features = FeatureTable {
        x: vectors.into_iter().flatten().map(f64::from).collect(),
        width,
        labels,
        encoder: spec.name,
        fingerprint,
        modality: "tabular".into(),
        task: Some(task),
        queries: None,
        pair_width: None,
    };
    Ok((features, encoder, files))
}

/// NumPy's pairwise summation (`np.add.reduce`), bit for bit, so fit keys match Python.
fn pairwise(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        return a.iter().fold(-0.0, |sum, x| sum + x);
    }
    if n > 128 {
        let split = n / 2 - n / 2 % 8;
        return pairwise(&a[..split]) + pairwise(&a[split..]);
    }
    let end = n - n % 8;
    let mut r: [f64; 8] = a[..8].try_into().expect("eight lanes");
    for chunk in a[8..end].chunks_exact(8) {
        r.iter_mut().zip(chunk).for_each(|(lane, x)| *lane += x);
    }
    let head = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    a[end..].iter().fold(head, |sum, x| sum + x)
}

pub(crate) fn fit_key(columns: &[Value], means: &[f64], scales: &[f64]) -> String {
    cache_key(&json!({"columns": columns, "mean": means, "scale": scales}))
}

pub(crate) fn cache_key(value: &Value) -> String {
    scm_core::content_hash_bytes(cache_json(value).as_bytes())
}

// Python's transform key uses sorted, ASCII JSON with spaced separators.
fn cache_json(value: &Value) -> String {
    match value {
        Value::Object(map) => {
            let fields: Vec<_> = map
                .iter()
                .map(|(key, value)| format!("{}: {}", cache_json(&json!(key)), cache_json(value)))
                .collect();
            format!("{{{}}}", fields.join(", "))
        }
        Value::Array(values) => {
            let elements: Vec<_> = values.iter().map(cache_json).collect();
            format!("[{}]", elements.join(", "))
        }
        Value::String(_) => {
            let mut output = String::new();
            for unit in value.to_string().encode_utf16() {
                if unit < 127 {
                    output.push(char::from_u32(unit.into()).expect("ASCII"));
                } else {
                    use std::fmt::Write;
                    write!(output, "\\u{unit:04x}").expect("write to String");
                }
            }
            output
        }
        Value::Number(number) if number.is_f64() => {
            let text = format!("{:?}", number.as_f64().expect("finite float"));
            if let Some((base, exponent)) = text.split_once('e') {
                let exponent: i32 = exponent.parse().expect("float exponent");
                format!("{base}e{exponent:+03}")
            } else {
                text
            }
        }
        _ => value.to_string(),
    }
}
