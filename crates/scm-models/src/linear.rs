use crate::PredictionBatch;
use crate::error::{Error, invalid, shape};
use crate::tensors::{self, Tensor};
use serde_json::Value;
use std::collections::HashMap;

pub fn predict(
    x: &[f64],
    d: usize,
    head: &HashMap<String, Tensor>,
    params: &HashMap<String, Value>,
    family: &str,
    task: &str,
) -> Result<PredictionBatch, Error> {
    let coef_t = head.get("coef").ok_or_else(|| Error::missing("coef"))?;
    let bias = tensors::f64_data(head.get("intercept").ok_or_else(|| Error::missing("intercept"))?)?;
    let coef = tensors::f64_data(coef_t)?;
    let (rows, cols) = match coef_t.shape.as_slice() {
        [cols] => (1, *cols),
        [rows, cols] => (*rows, *cols),
        _ => return Err(shape("bad coef rank")),
    };
    if d == 0 || rows == 0 {
        return Err(shape("empty coef"));
    }
    if cols != d || bias.len() != rows || coef.len() != rows * cols {
        return Err(shape("coef width mismatch"));
    }
    let mut scores = Vec::new();
    for row in x.chunks(d) {
        let mut out = Vec::with_capacity(rows);
        for c in 0..rows {
            let mut acc = bias[c];
            for (j, value) in row.iter().enumerate() {
                acc += value * coef[c * cols + j];
            }
            out.push(acc);
        }
        scores.push(out);
    }
    if task == "regression" {
        return Ok(PredictionBatch {
            label_sets: Vec::new(),
            labels: Vec::new(),
            scores,
            probabilities: None,
        });
    }
    if task == "multilabel" {
        let names = classes(params)?;
        if names.len() != rows {
            return Err(shape("one coefficient row required per label"));
        }
        let cuts = thresholds(params, rows)?;
        let probabilities = independent_probabilities(&scores)?;
        let label_sets = probabilities
            .iter()
            .map(|row| {
                names
                    .iter()
                    .zip(row)
                    .zip(&cuts)
                    .filter(|((_, p), cut)| p >= cut)
                    .map(|((name, _), _)| name.clone())
                    .collect()
            })
            .collect();
        return Ok(PredictionBatch {
            labels: Vec::new(),
            label_sets,
            scores,
            probabilities: Some(probabilities),
        });
    }
    if task != "classification" {
        return Err(invalid(format!("unsupported task {task}")));
    }
    let classes = classes(params)?;
    let binary = rows == 1;
    if (binary && classes.len() != 2) || (!binary && classes.len() != rows) {
        return Err(shape("coef rows do not match params.classes"));
    }
    let labels = scores.iter().map(|row| classes[pick(row, binary)].clone()).collect();
    // Ridge and linear SVC margins use the same sigmoid or softmax as logreg.
    let probabilities = matches!(family, "logreg" | "ridge" | "linear_svc").then(|| probs(&scores, binary));
    Ok(PredictionBatch {
        label_sets: Vec::new(),
        labels,
        scores,
        probabilities,
    })
}

/// Independent sigmoid probabilities shared by validation and inference.
pub fn independent_probabilities(scores: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, Error> {
    if scores.iter().flatten().any(|s| !s.is_finite()) {
        return Err(invalid("non-finite multilabel score"));
    }
    Ok(scores.iter().map(|row| row.iter().copied().map(logistic).collect()).collect())
}

pub(crate) fn thresholds(params: &HashMap<String, Value>, width: usize) -> Result<Vec<f64>, Error> {
    params
        .get("thresholds")
        .and_then(Value::as_array)
        .filter(|cuts| cuts.len() == width)
        .and_then(|cuts| cuts.iter().map(|v| v.as_f64().filter(|t| (0.0..=1.0).contains(t))).collect())
        .ok_or_else(|| invalid("expected one threshold in [0, 1] per label"))
}

pub(crate) fn classes(params: &HashMap<String, Value>) -> Result<Vec<String>, Error> {
    let raw = params
        .get("classes")
        .and_then(Value::as_array)
        .filter(|v| !v.is_empty())
        .ok_or_else(|| invalid("missing params.classes"))?;
    raw.iter()
        .map(|v| v.as_str().map(str::to_string).ok_or_else(|| invalid("missing params.classes")))
        .collect()
}

fn pick(row: &[f64], binary: bool) -> usize {
    if binary { usize::from(row[0] > 0.0) } else { argmax(row) }
}

pub(crate) fn argmax(row: &[f64]) -> usize {
    row.iter()
        .enumerate()
        .skip(1)
        .fold(0, |best, (index, value)| if *value > row[best] { index } else { best })
}

/// Class probabilities from decision scores.
///
/// A binary row is one margin. Its probabilities are the logistic sigmoid of
/// that margin and its complement, in class order. A multiclass row is one
/// logit per class and uses [`softmax`].
pub fn probs(scores: &[Vec<f64>], binary: bool) -> Vec<Vec<f64>> {
    scores
        .iter()
        .map(|row| {
            if binary {
                let p = logistic(row[0]);
                vec![1.0 - p, p]
            } else {
                softmax(row)
            }
        })
        .collect()
}

/// Convert a row of logits into class probabilities.
pub fn softmax(row: &[f64]) -> Vec<f64> {
    let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut out = Vec::with_capacity(row.len());
    for value in row {
        let z = if value.is_finite() { value - max } else { f64::NEG_INFINITY };
        let e = z.exp();
        out.push(if e.is_finite() { e } else { 0.0 });
    }
    let total = out.iter().sum::<f64>();
    let denom = if total == 0.0 { 1.0 } else { total };
    for value in &mut out {
        *value /= denom;
    }
    out
}

fn logistic(z: f64) -> f64 {
    let (num, extra) = if z >= 0.0 { (1.0, (-z).exp()) } else { (z.exp(), z.exp()) };
    num / (1.0 + extra)
}
