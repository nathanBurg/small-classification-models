//! Kernel SVC, kNN, nearest-centroid, MLP, random-forest, and boosting heads. Formulas follow `artifact.py`.
//! `kernel_svm` sees a query already rounded to f32. Ill-conditioned poly (a negative base and an odd degree)
//! can then differ from sklearn's f64 decision by about 1e-5 to 2e-4, the same as the Python artifact path.

use crate::PredictionBatch;
use crate::error::{Error, invalid, shape};
use crate::linear;
use crate::tensors::{self, Tensor};
use serde_json::Value;
use std::collections::HashMap;

pub fn predict(
    x: &[f64],
    d: usize,
    head: &HashMap<String, Tensor>,
    params: &HashMap<String, Value>,
    layout: &str,
    task: &str,
) -> Result<PredictionBatch, Error> {
    match layout {
        "kernel_svm" => svc(x, d, head, params, task),
        "knn" => knn(x, d, head, params, task),
        "prototype" => prototype(x, d, head, params, task),
        "mlp" => mlp(x, d, head, params, task),
        "trees" => trees(x, d, head, params, task),
        "lightgbm" => lightgbm(x, d, head, params, task),
        other => Err(invalid(format!("unsupported head layout {other}"))),
    }
}

fn svc(x: &[f64], d: usize, head: &HashMap<String, Tensor>, params: &HashMap<String, Value>, task: &str) -> Result<PredictionBatch, Error> {
    if task == "regression" {
        return kernel_regress(x, d, head, params);
    }
    classification(task)?;
    let n = n_rows(x, d)?;
    let (support, n_sv, width) = matrix(tensor(head, "support_vectors")?)?;
    let (dual, dual_rows, dual_cols) = matrix(tensor(head, "dual_coef")?)?;
    let intercept = tensors::f64_data(tensor(head, "intercept")?)?;
    if n_sv == 0 || width == 0 {
        return Err(shape("empty support vectors"));
    }
    if width != d || dual_cols != n_sv || dual.len() != dual_rows * dual_cols {
        return Err(shape("support vector width mismatch"));
    }
    let classes = linear::classes(params)?;
    let kernel = gram(x, d, &support, n_sv, params)?;
    // Binary public dual is one row. A longer dual is the padded OvO layout.
    if classes.len() == 2 && dual_rows == 1 {
        if intercept.is_empty() {
            return Err(shape("empty intercept"));
        }
        let mut scores = Vec::with_capacity(n);
        for row in kernel.chunks(n_sv) {
            let mut acc = intercept[0];
            for (value, coef) in row.iter().zip(&dual) {
                acc += value * coef;
            }
            scores.push(vec![acc]);
        }
        let labels = scores.iter().map(|row| classes[usize::from(row[0] > 0.0)].clone()).collect();
        let n_support = tensors::i64_data(tensor(head, "n_support")?)?;
        // libsvm Platt fits the negated public decision.
        let negated: Vec<Vec<f64>> = scores.iter().map(|row| vec![-row[0]]).collect();
        let probabilities = svc_proba(head, &negated, &n_support, classes.len())?;
        return pack(labels, scores, probabilities);
    }
    let n_support = tensors::i64_data(tensor(head, "n_support")?)?;
    let decisions = ovo(&kernel, n_sv, &dual, dual_rows, &intercept, &n_support, classes.len())?;
    let labels = decisions.iter().map(|row| classes[votes(row, classes.len())].clone()).collect();
    let probabilities = svc_proba(head, &decisions, &n_support, classes.len())?;
    pack(labels, decisions, probabilities)
}

fn kernel_regress(x: &[f64], d: usize, head: &HashMap<String, Tensor>, params: &HashMap<String, Value>) -> Result<PredictionBatch, Error> {
    let (support, n_sv, width) = matrix(tensor(head, "support_vectors")?)?;
    let (dual, dual_rows, dual_cols) = matrix(tensor(head, "dual_coef")?)?;
    let intercept = tensors::f64_data(tensor(head, "intercept")?)?;
    if n_sv == 0 || width != d || dual_rows != 1 || dual_cols != n_sv || intercept.is_empty() {
        return Err(shape("svr head shape mismatch"));
    }
    let kernel = gram(x, d, &support, n_sv, params)?;
    let scores = kernel
        .chunks(n_sv)
        .map(|row| {
            let mut acc = intercept[0];
            for (value, coef) in row.iter().zip(&dual) {
                acc += value * coef;
            }
            vec![acc]
        })
        .collect();
    pack(Vec::new(), scores, None)
}

fn svc_proba(
    head: &HashMap<String, Tensor>,
    decisions: &[Vec<f64>],
    n_support: &[i64],
    n_classes: usize,
) -> Result<Option<Vec<Vec<f64>>>, Error> {
    let (Some(coeff_a_t), Some(coeff_b_t)) = (head.get("prob_a"), head.get("prob_b")) else {
        return Ok(None);
    };
    let coeff_a = tensors::f64_data(coeff_a_t)?;
    let coeff_b = tensors::f64_data(coeff_b_t)?;
    svc_probabilities(&coeff_a, &coeff_b, decisions, n_support, n_classes).map(Some)
}

pub(crate) fn svc_probabilities(
    coeff_a: &[f64],
    coeff_b: &[f64],
    decisions: &[Vec<f64>],
    n_support: &[i64],
    n_classes: usize,
) -> Result<Vec<Vec<f64>>, Error> {
    if decisions.is_empty() {
        return Ok(Vec::new());
    }
    if n_support.len() != n_classes {
        return Err(shape("n_support length mismatch"));
    }
    let active: Vec<usize> = (0..n_classes).filter(|&index| n_support[index] > 0).collect();
    if active.len() < 2 {
        return Err(invalid("svc probabilities need two classes with support vectors"));
    }
    let width = active.len();
    let n_pairs = width * (width - 1) / 2;
    let slots = decisions.first().map(Vec::len).unwrap_or(0);
    let mut local = vec![vec![0.0; n_pairs]; decisions.len()];
    let mut local_a = vec![0.0; n_pairs];
    let mut local_b = vec![0.0; n_pairs];
    let mut pair = 0;
    for (left_pos, &left) in active.iter().enumerate() {
        for &right in active.iter().skip(left_pos + 1) {
            let slot = if slots == 1 { 0 } else { pair_index(left, right, n_classes) };
            if slot >= slots || slot >= coeff_a.len() || slot >= coeff_b.len() {
                return Err(shape("svc probability coefficient length mismatch"));
            }
            for (row, decision) in decisions.iter().enumerate() {
                local[row][pair] = decision[slot];
            }
            local_a[pair] = coeff_a[slot];
            local_b[pair] = coeff_b[slot];
            pair += 1;
        }
    }
    let mut pairwise = vec![vec![vec![0.0; width]; width]; decisions.len()];
    pair = 0;
    for left in 0..width {
        for right in (left + 1)..width {
            for (row, local_row) in local.iter().enumerate() {
                let chance = platt(local_row[pair], local_a[pair], local_b[pair]).clamp(1e-7, 1.0 - 1e-7);
                pairwise[row][left][right] = chance;
                pairwise[row][right][left] = 1.0 - chance;
            }
            pair += 1;
        }
    }
    let fitted = wu_coupling(&pairwise);
    let mut full = vec![vec![0.0; n_classes]; decisions.len()];
    for (column, &class_index) in active.iter().enumerate() {
        for (row, fitted_row) in fitted.iter().enumerate() {
            full[row][class_index] = fitted_row[column];
        }
    }
    Ok(full)
}

fn pair_index(left: usize, right: usize, n_classes: usize) -> usize {
    left * (2 * n_classes - left - 1) / 2 + (right - left - 1)
}

fn platt(score: f64, coeff_a: f64, coeff_b: f64) -> f64 {
    let raw = score * coeff_a + coeff_b;
    if raw >= 0.0 {
        let neg = (-raw).exp();
        neg / (1.0 + neg)
    } else {
        1.0 / (1.0 + raw.exp())
    }
}

/// Wu, Lin, and Weng. Stop at libsvm's `0.005 / k`, per sample.
fn wu_coupling(pairwise: &[Vec<Vec<f64>>]) -> Vec<Vec<f64>> {
    let n_rows = pairwise.len();
    let k = pairwise.first().map(Vec::len).unwrap_or(0);
    let mut quad = vec![vec![vec![0.0; k]; k]; n_rows];
    for left in 0..k {
        for right in 0..left {
            for row in 0..n_rows {
                let value = pairwise[row][right][left];
                quad[row][left][left] += value * value;
                quad[row][left][right] = quad[row][right][left];
            }
        }
        for right in (left + 1)..k {
            for row in 0..n_rows {
                let right_left = pairwise[row][right][left];
                quad[row][left][left] += right_left * right_left;
                quad[row][left][right] = -right_left * pairwise[row][left][right];
            }
        }
    }
    let mut probs = vec![vec![1.0 / k as f64; k]; n_rows];
    let limit = 0.005 / k as f64;
    for _ in 0..k.max(100) {
        let mut product = vec![vec![0.0; k]; n_rows];
        let mut quad_prob = vec![0.0; n_rows];
        let mut error = vec![0.0; n_rows];
        for row in 0..n_rows {
            for i in 0..k {
                product[row][i] = (0..k).map(|j| quad[row][i][j] * probs[row][j]).sum();
            }
            quad_prob[row] = (0..k).map(|j| probs[row][j] * product[row][j]).sum();
            error[row] = (0..k).map(|j| (product[row][j] - quad_prob[row]).abs()).fold(0.0, f64::max);
        }
        if error.iter().all(|value| *value < limit) {
            break;
        }
        for class_index in 0..k {
            for row in 0..n_rows {
                let live = error[row] >= limit;
                let denom = if live { quad[row][class_index][class_index] } else { 1.0 };
                let diff = if live {
                    (-product[row][class_index] + quad_prob[row]) / denom
                } else {
                    0.0
                };
                probs[row][class_index] += diff;
                let grown = diff * (diff * quad[row][class_index][class_index] + 2.0 * product[row][class_index]);
                quad_prob[row] = (quad_prob[row] + grown) / ((1.0 + diff) * (1.0 + diff));
                let scale = 1.0 + diff;
                for j in 0..k {
                    product[row][j] = (product[row][j] + diff * quad[row][class_index][j]) / scale;
                    probs[row][j] /= scale;
                }
            }
        }
    }
    probs
}

fn mlp(x: &[f64], d: usize, head: &HashMap<String, Tensor>, params: &HashMap<String, Value>, task: &str) -> Result<PredictionBatch, Error> {
    if head.len() < 4 || head.len() % 2 != 0 {
        return Err(shape("mlp requires at least two complete layer pairs"));
    }
    let count = head.len() / 2;
    mlp_links(params, task, count - 1)?;
    let mut layers = Vec::with_capacity(count);
    let mut n_out = d;
    for i in 0..count {
        let weight = tensor(head, &format!("layers.{i}.weight"))?;
        let bias = tensor(head, &format!("layers.{i}.bias"))?;
        let [outputs, inputs] = weight.shape.as_slice() else {
            return Err(shape("mlp weight must be a matrix"));
        };
        if *inputs != n_out || *inputs == 0 || *outputs == 0 || bias.shape != [*outputs] {
            return Err(shape("mlp tensor shape mismatch"));
        }
        layers.push((tensors::f64_data(weight)?, tensors::f64_data(bias)?));
        n_out = *outputs;
    }
    let classes = if task == "regression" {
        if n_out != 1 {
            return Err(shape("mlp regression output width must be 1"));
        }
        Vec::new()
    } else {
        let classes = linear::classes(params)?;
        if n_out != classes.len() {
            return Err(invalid("mlp output width does not match params.classes"));
        }
        classes
    };
    crate::mlp_train::score(x, d, &layers, &classes)
}

/// Average the trees. `float32(x) <= threshold` goes left.
/// Classification averages normalized leaf rows. Regression averages the leaf.
fn trees(
    x: &[f64],
    d: usize,
    head: &HashMap<String, Tensor>,
    params: &HashMap<String, Value>,
    task: &str,
) -> Result<PredictionBatch, Error> {
    let left = tensors::i64_data(tensor(head, "left")?)?;
    let right = tensors::i64_data(tensor(head, "right")?)?;
    let feature = tensors::i64_data(tensor(head, "feature")?)?;
    let threshold = tensors::f64_data(tensor(head, "threshold")?)?;
    let (value, n_nodes, width) = matrix(tensor(head, "value")?)?;
    let offsets = tensors::i64_data(tensor(head, "tree_offsets")?)?;
    if offsets.len() < 2 {
        return Err(invalid("trees layout is missing tree_offsets"));
    }
    if right.len() != left.len() || feature.len() != left.len() || threshold.len() != left.len() || n_nodes != left.len() {
        return Err(shape("tree tensor length mismatch"));
    }
    let nodes = Forest {
        left: &left,
        right: &right,
        feature: &feature,
        threshold: &threshold,
        offsets: &offsets,
        strict: false,
        compare64: false,
        categorical: false,
    };
    score_forest(x, d, nodes, &value, width, params, task)
}

pub(crate) fn score_forest(
    x: &[f64],
    d: usize,
    nodes: Forest<'_>,
    value: &[f64],
    width: usize,
    params: &HashMap<String, Value>,
    task: &str,
) -> Result<PredictionBatch, Error> {
    let n_trees = nodes.offsets.len() - 1;
    if task == "regression" {
        if width != 1 {
            return Err(shape("tree regression value width must be 1"));
        }
        let mut scores = Vec::new();
        for row in x.chunks(d) {
            let mut total = 0.0;
            for tree in 0..n_trees {
                let leaf = tree_leaf(row, &nodes, tree)?;
                total += value[leaf];
            }
            scores.push(vec![total / n_trees as f64]);
        }
        return pack(Vec::new(), scores, None);
    }
    if task != "classification" {
        return Err(invalid(format!("unsupported task {task}")));
    }
    let classes = linear::classes(params)?;
    if width != classes.len() {
        return Err(invalid("tree value width does not match params.classes"));
    }
    let mut scores = Vec::new();
    for row in x.chunks(d) {
        let mut total = vec![0.0; classes.len()];
        for tree in 0..n_trees {
            let leaf = tree_leaf(row, &nodes, tree)?;
            let start = leaf * width;
            let scale: f64 = value[start..start + width].iter().sum();
            let denom = if scale == 0.0 { 1.0 } else { scale };
            for (slot, count) in total.iter_mut().zip(&value[start..start + width]) {
                *slot += count / denom;
            }
        }
        for slot in &mut total {
            *slot /= n_trees as f64;
        }
        scores.push(total);
    }
    let labels = scores.iter().map(|row| classes[linear::argmax(row)].clone()).collect();
    pack(labels, scores.clone(), Some(scores))
}

pub(crate) struct Forest<'a> {
    pub(crate) left: &'a [i64],
    pub(crate) right: &'a [i64],
    pub(crate) feature: &'a [i64],
    pub(crate) threshold: &'a [f64],
    pub(crate) offsets: &'a [i64],
    pub(crate) strict: bool,
    pub(crate) compare64: bool,
    pub(crate) categorical: bool,
}

fn tree_leaf(row: &[f64], nodes: &Forest<'_>, tree: usize) -> Result<usize, Error> {
    let start = nodes.offsets[tree];
    let end = nodes.offsets[tree + 1];
    if start < 0 || end <= start || end as usize > nodes.left.len() {
        return Err(shape("tree_offsets are out of range"));
    }
    let start = start as usize;
    let count = end as usize - start;
    let mut node = 0usize;
    for _ in 0..nodes.left.len() {
        if node >= count {
            return Err(shape("tree node is out of range"));
        }
        let index = start + node;
        let child = nodes.left[index];
        if child < 0 {
            return Ok(index);
        }
        let column = nodes.feature[index];
        if nodes.categorical && column < 0 {
            return Err(invalid("lightgbm categorical splits are not portable"));
        }
        if column < 0 || column as usize >= row.len() {
            return Err(shape("tree feature is out of range"));
        }
        let observed = row[column as usize];
        let sample = if nodes.compare64 { observed } else { (observed as f32) as f64 };
        let go_left = if nodes.strict {
            sample < nodes.threshold[index]
        } else {
            sample <= nodes.threshold[index]
        };
        let next = if go_left { child } else { nodes.right[index] };
        if next < 0 || next as usize >= count {
            return Err(shape("tree child is out of range"));
        }
        node = next as usize;
    }
    if node >= count {
        return Err(shape("tree node is out of range"));
    }
    Ok(start + node)
}

/// Sum portable boosting leaves onto `init`, then apply the task link.
/// `split == "<"` is XGBoost (`float32(x) < threshold`). The default `<=` is LightGBM in f64.
fn lightgbm(
    x: &[f64],
    d: usize,
    head: &HashMap<String, Tensor>,
    params: &HashMap<String, Value>,
    task: &str,
) -> Result<PredictionBatch, Error> {
    let strict = boosting_split(params)?;
    let left = tensors::i64_data(tensor(head, "left")?)?;
    let right = tensors::i64_data(tensor(head, "right")?)?;
    let feature = tensors::i64_data(tensor(head, "feature")?)?;
    let threshold = tensors::f64_data(tensor(head, "threshold")?)?;
    let offsets = tensors::i64_data(tensor(head, "tree_offsets")?)?;
    let (value, n_nodes, width) = matrix(tensor(head, "value")?)?;
    let init = tensors::f64_data(tensor(head, "init")?)?;
    if offsets.len() < 2 {
        return Err(invalid("lightgbm layout is missing tree_offsets"));
    }
    if right.len() != left.len() || feature.len() != left.len() || threshold.len() != left.len() || n_nodes != left.len() {
        return Err(shape("lightgbm tensor length mismatch"));
    }
    if width == 0 || init.len() != width {
        return Err(invalid("lightgbm value width does not match init"));
    }
    let nodes = Forest {
        left: &left,
        right: &right,
        feature: &feature,
        threshold: &threshold,
        offsets: &offsets,
        strict,
        compare64: !strict,
        categorical: true,
    };
    score_boosting(x, d, nodes, &value, &init, params, task)
}

pub(crate) fn score_boosting(
    x: &[f64],
    d: usize,
    nodes: Forest<'_>,
    value: &[f64],
    init: &[f64],
    params: &HashMap<String, Value>,
    task: &str,
) -> Result<PredictionBatch, Error> {
    let width = init.len();
    let n_trees = nodes.offsets.len() - 1;
    let mut totals = Vec::new();
    for row in x.chunks(d) {
        let mut total = init.to_vec();
        for tree in 0..n_trees {
            let leaf = tree_leaf(row, &nodes, tree)?;
            if nodes.left[leaf] >= 0 {
                return Err(shape("lightgbm tree did not reach a leaf"));
            }
            let start = leaf * width;
            for (slot, score) in total.iter_mut().zip(&value[start..start + width]) {
                *slot += score;
            }
        }
        totals.push(total);
    }
    if task == "regression" {
        if width != 1 {
            return Err(invalid("lightgbm regression value must have one column"));
        }
        return pack(Vec::new(), totals, None);
    }
    if task != "classification" {
        return Err(invalid(format!("unsupported task {task}")));
    }
    let classes = linear::classes(params)?;
    if width != classes.len() {
        return Err(invalid("lightgbm value width does not match params.classes"));
    }
    let probabilities: Vec<Vec<f64>> = totals.iter().map(|row| linear::softmax(row)).collect();
    let labels = probabilities.iter().map(|row| classes[linear::argmax(row)].clone()).collect();
    pack(labels, probabilities.clone(), Some(probabilities))
}

fn boosting_split(params: &HashMap<String, Value>) -> Result<bool, Error> {
    if let Some(kind) = params.get("boosting_type").and_then(Value::as_str) {
        if kind == "dart" {
            return Err(invalid("lightgbm boosting_type dart is not portable"));
        }
    }
    if let Some(booster) = params.get("booster").and_then(Value::as_str) {
        if booster != "gbtree" {
            return Err(invalid("xgboost booster must be gbtree"));
        }
    }
    if let Some(raw) = params.get("objective") {
        let Some(name) = raw.as_str() else {
            return Err(invalid("lightgbm objective must be a string"));
        };
        let name = name.split_once(' ').map(|(head, _)| head).unwrap_or(name);
        let ok = matches!(
            name,
            "regression" | "l2" | "binary" | "multiclass" | "reg:squarederror" | "binary:logistic" | "multi:softprob" | "multi:softmax"
        );
        if !ok {
            return Err(invalid(format!("unsupported lightgbm objective {name}")));
        }
    }
    match params.get("split").and_then(Value::as_str) {
        Some("<") => Ok(true),
        None | Some("<=") => Ok(false),
        Some(other) => Err(invalid(format!("unsupported lightgbm split {other}"))),
    }
}

fn mlp_links(params: &HashMap<String, Value>, task: &str, hidden_layers: usize) -> Result<(), Error> {
    let relu = params
        .get("activations")
        .and_then(Value::as_array)
        .is_some_and(|items| items.len() == hidden_layers && items.iter().all(|item| item == "relu"));
    if !relu {
        return Err(invalid("mlp requires one relu activation per hidden layer"));
    }
    let want = if task == "regression" {
        "identity"
    } else if task == "classification" {
        "softmax"
    } else {
        return Err(invalid(format!("unsupported task {task}")));
    };
    if params.get("output_link").and_then(Value::as_str) != Some(want) {
        return Err(invalid(format!("mlp output_link must be {want}")));
    }
    Ok(())
}

pub(crate) fn ovo(
    kernel: &[f64],
    n_sv: usize,
    dual: &[f64],
    dual_rows: usize,
    intercept: &[f64],
    n_support: &[i64],
    n_classes: usize,
) -> Result<Vec<Vec<f64>>, Error> {
    if n_support.len() != n_classes {
        return Err(shape("n_support length mismatch"));
    }
    let n_pairs = n_classes * n_classes.saturating_sub(1) / 2;
    if intercept.len() != n_pairs || dual_rows != n_classes.saturating_sub(1) {
        return Err(shape("dual rows mismatch"));
    }
    let mut starts = vec![0i64; n_classes + 1];
    for (index, count) in n_support.iter().enumerate() {
        if *count < 0 {
            return Err(shape("negative n_support"));
        }
        starts[index + 1] = starts[index].saturating_add(*count);
    }
    if starts[n_classes] != i64::try_from(n_sv).unwrap_or(i64::MAX) {
        return Err(shape("n_support does not cover the support vectors"));
    }
    let mut scores = Vec::new();
    for row in kernel.chunks(n_sv) {
        let mut decision = vec![0.0; n_pairs];
        let mut pair = 0;
        for left in 0..n_classes {
            for right in (left + 1)..n_classes {
                let mut acc = intercept[pair];
                add_span(&mut acc, row, dual_row(dual, n_sv, right - 1), starts[left], starts[left + 1])?;
                add_span(&mut acc, row, dual_row(dual, n_sv, left), starts[right], starts[right + 1])?;
                decision[pair] = acc;
                pair += 1;
            }
        }
        scores.push(decision);
    }
    Ok(scores)
}

pub(crate) fn votes(decisions: &[f64], n_classes: usize) -> usize {
    let mut tally = vec![0i64; n_classes];
    let mut pair = 0;
    for left in 0..n_classes {
        for right in (left + 1)..n_classes {
            if decisions[pair] > 0.0 {
                tally[left] += 1;
            } else {
                tally[right] += 1;
            }
            pair += 1;
        }
    }
    first_max(&tally)
}

fn knn(x: &[f64], d: usize, head: &HashMap<String, Tensor>, params: &HashMap<String, Value>, task: &str) -> Result<PredictionBatch, Error> {
    let n = n_rows(x, d)?;
    let reference_t = tensor(head, "reference")?;
    let (reference, n_ref, width) = matrix(reference_t)?;
    if n_ref == 0 || width == 0 {
        return Err(shape("empty knn reference"));
    }
    if width != d {
        return Err(shape("knn reference width mismatch"));
    }
    let k_all = count(params, "n_neighbors", 5)?;
    let k = k_all.min(n_ref);
    let metric = metric_kind(text(params, "metric", "minkowski")?, number(params, "p", 2.0)?)?;
    let weight = text(params, "weights", "uniform")?;
    let targets = tensor(head, "targets")?;
    if task == "regression" {
        let values = tensors::f64_data(targets)?;
        if values.len() != n_ref {
            return Err(shape("knn targets length mismatch"));
        }
        let mut scores = Vec::with_capacity(n);
        for row in x.chunks(d) {
            let distances = dist_row(row, &reference, d, metric)?;
            let order = nearest(&distances, k);
            let weights = neighbor_weights(&gather(&distances, &order), weight)?;
            let (mut acc, mut sum) = (0.0, 0.0);
            for (slot, w) in order.iter().zip(&weights) {
                acc += values[*slot] * w;
                sum += w;
            }
            if sum == 0.0 {
                return Err(shape("knn weights sum to zero"));
            }
            scores.push(vec![acc / sum]);
        }
        return pack(Vec::new(), scores, None);
    }
    if task != "classification" {
        return Err(invalid(format!("unsupported task {task}")));
    }
    let labels_i = tensors::i64_data(targets)?;
    if labels_i.len() != n_ref {
        return Err(shape("knn targets length mismatch"));
    }
    let classes = linear::classes(params)?;
    let mut scores = Vec::with_capacity(n);
    for row in x.chunks(d) {
        let distances = dist_row(row, &reference, d, metric)?;
        let order = nearest(&distances, k);
        let weights = neighbor_weights(&gather(&distances, &order), weight)?;
        let mut totals = vec![0.0; classes.len()];
        for (slot, w) in order.iter().zip(&weights) {
            let class = labels_i[*slot];
            if class < 0 || class as usize >= classes.len() {
                return Err(shape("knn target is outside params.classes"));
            }
            totals[class as usize] += w;
        }
        let sum = totals.iter().sum::<f64>();
        if sum == 0.0 {
            return Err(shape("knn weights sum to zero"));
        }
        for value in &mut totals {
            *value /= sum;
        }
        scores.push(totals);
    }
    let labels = scores.iter().map(|row| classes[linear::argmax(row)].clone()).collect();
    pack(labels, scores.clone(), Some(scores))
}

fn prototype(
    x: &[f64],
    d: usize,
    head: &HashMap<String, Tensor>,
    params: &HashMap<String, Value>,
    task: &str,
) -> Result<PredictionBatch, Error> {
    classification(task)?;
    let metric = text(params, "metric", "euclidean")?;
    if metric != "euclidean" {
        return Err(invalid(format!("unsupported prototype metric {metric:?}")));
    }
    let n = n_rows(x, d)?;
    let (centroids, n_classes_t, width) = matrix(tensor(head, "centroids")?)?;
    if n_classes_t == 0 || width == 0 {
        return Err(shape("empty centroids"));
    }
    if width != d {
        return Err(shape("centroid width mismatch"));
    }
    let std = tensors::f64_data(tensor(head, "within_class_std_dev")?)?;
    let prior = tensors::f64_data(tensor(head, "class_prior")?)?;
    let present = tensors::u8_data(tensor(head, "present")?)?;
    let classes = linear::classes(params)?;
    if std.len() != d || prior.len() != n_classes_t || present.len() != n_classes_t || classes.len() != n_classes_t {
        return Err(shape("prototype tensor length mismatch"));
    }
    let mut scores = Vec::with_capacity(n);
    for row in x.chunks(d) {
        let mut out = Vec::with_capacity(n_classes_t);
        for class in 0..n_classes_t {
            let mut distance = 0.0;
            for j in 0..d {
                let denom = if std[j] == 0.0 { 1.0 } else { std[j] };
                let delta = row[j] / denom - centroids[class * d + j] / denom;
                distance += delta * delta;
            }
            let bonus = if prior[class] > 0.0 { 2.0 * prior[class].ln() } else { 0.0 };
            out.push(if present[class] == 1 {
                -distance + bonus
            } else {
                f64::NEG_INFINITY
            });
        }
        scores.push(out);
    }
    let active: Vec<usize> = present.iter().enumerate().filter(|(_, flag)| **flag == 1).map(|(i, _)| i).collect();
    let scale = if active.is_empty() { 0.0 } else { 1.0 / active.len() as f64 };
    let uniform = !active.is_empty() && active.iter().all(|class| isclose(prior[*class], scale));
    let labels = if uniform {
        let mut labels = Vec::with_capacity(n);
        for row in x.chunks(d) {
            let mut best = active[0];
            let mut best_d = raw_sq(row, &centroids[best * d..(best + 1) * d]);
            for class in active.iter().skip(1).copied() {
                let distance = raw_sq(row, &centroids[class * d..(class + 1) * d]);
                if distance < best_d {
                    best = class;
                    best_d = distance;
                }
            }
            labels.push(classes[best].clone());
        }
        labels
    } else {
        scores.iter().map(|row| classes[argmax_finite(row)].clone()).collect()
    };
    let probabilities = scores.iter().map(|row| linear::softmax(row)).collect();
    pack(labels, scores, Some(probabilities))
}

fn pack(labels: Vec<String>, scores: Vec<Vec<f64>>, probabilities: Option<Vec<Vec<f64>>>) -> Result<PredictionBatch, Error> {
    Ok(PredictionBatch {
        label_sets: Vec::new(),
        labels,
        scores,
        probabilities,
    })
}

pub(crate) fn gram(x: &[f64], d: usize, support: &[f64], n_sv: usize, params: &HashMap<String, Value>) -> Result<Vec<f64>, Error> {
    let n = x.len() / d;
    let mut dots = vec![0.0; n * n_sv];
    for (i, row) in x.chunks(d).enumerate() {
        for s in 0..n_sv {
            let sv = &support[s * d..(s + 1) * d];
            dots[i * n_sv + s] = row.iter().zip(sv).map(|(a, b)| a * b).sum();
        }
    }
    let name = text(params, "kernel", "rbf")?;
    if name == "linear" {
        return Ok(dots);
    }
    let gamma = params
        .get("gamma")
        .and_then(Value::as_f64)
        .ok_or_else(|| invalid("kernel head is missing a numeric gamma"))?;
    match name {
        "poly" => {
            let degree = number(params, "degree", 3.0)?;
            let coef0 = number(params, "coef0", 0.0)?;
            for value in &mut dots {
                *value = (gamma * *value + coef0).powf(degree);
            }
        }
        "sigmoid" => {
            let coef0 = number(params, "coef0", 0.0)?;
            for value in &mut dots {
                *value = (gamma * *value + coef0).tanh();
            }
        }
        "rbf" => {
            let left: Vec<f64> = x.chunks(d).map(|row| row.iter().map(|v| v * v).sum()).collect();
            let right: Vec<f64> = support.chunks(d).map(|row| row.iter().map(|v| v * v).sum()).collect();
            for i in 0..n {
                for s in 0..n_sv {
                    let raw = left[i] + right[s] - 2.0 * dots[i * n_sv + s];
                    dots[i * n_sv + s] = (-gamma * raw.max(0.0)).exp();
                }
            }
        }
        other => return Err(invalid(format!("unsupported kernel {other:?}"))),
    }
    Ok(dots)
}

#[derive(Clone, Copy)]
enum Metric {
    Euclidean,
    Manhattan,
}

fn dist_row(row: &[f64], reference: &[f64], d: usize, metric: Metric) -> Result<Vec<f64>, Error> {
    let mut out = Vec::with_capacity(reference.len() / d);
    for other in reference.chunks(d) {
        let acc = match metric {
            Metric::Euclidean => row.iter().zip(other).map(|(a, b)| (a - b) * (a - b)).sum::<f64>().sqrt(),
            Metric::Manhattan => row.iter().zip(other).map(|(a, b)| (a - b).abs()).sum(),
        };
        out.push(acc);
    }
    Ok(out)
}

fn metric_kind(metric: &str, power: f64) -> Result<Metric, Error> {
    if metric == "euclidean" || (metric == "minkowski" && power == 2.0) {
        Ok(Metric::Euclidean)
    } else if metric == "manhattan" || (metric == "minkowski" && power == 1.0) {
        Ok(Metric::Manhattan)
    } else {
        Err(invalid(format!("unsupported knn metric {metric:?}")))
    }
}

fn nearest(dist: &[f64], k: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..dist.len()).collect();
    order.sort_by(|&a, &b| dist[a].total_cmp(&dist[b]).then(a.cmp(&b)));
    order.truncate(k);
    order
}

fn neighbor_weights(dist: &[f64], kind: &str) -> Result<Vec<f64>, Error> {
    if kind == "uniform" {
        return Ok(vec![1.0; dist.len()]);
    }
    if kind != "distance" {
        return Err(invalid(format!("unsupported knn weights {kind:?}")));
    }
    if dist.iter().any(|value| *value == 0.0) {
        return Ok(dist.iter().map(|value| if *value == 0.0 { 1.0 } else { 0.0 }).collect());
    }
    Ok(dist.iter().map(|value| 1.0 / value).collect())
}

fn gather(dist: &[f64], order: &[usize]) -> Vec<f64> {
    order.iter().map(|index| dist[*index]).collect()
}

fn add_span(acc: &mut f64, kernel: &[f64], dual: &[f64], start: i64, end: i64) -> Result<(), Error> {
    if start < 0 || end < start {
        return Err(shape("support span is out of range"));
    }
    let (start, end) = (start as usize, end as usize);
    if end > kernel.len() || end > dual.len() {
        return Err(shape("support span is out of range"));
    }
    for j in start..end {
        *acc += kernel[j] * dual[j];
    }
    Ok(())
}

fn dual_row(dual: &[f64], n_sv: usize, row: usize) -> &[f64] {
    let start = row * n_sv;
    &dual[start..start + n_sv]
}

fn raw_sq(row: &[f64], centroid: &[f64]) -> f64 {
    row.iter().zip(centroid).map(|(a, b)| (a - b) * (a - b)).sum()
}

fn argmax_finite(row: &[f64]) -> usize {
    let at = |index: usize| if row[index].is_finite() { row[index] } else { -1.0e300 };
    (1..row.len()).fold(0, |best, index| if at(index) > at(best) { index } else { best })
}

fn first_max(row: &[i64]) -> usize {
    (1..row.len()).fold(0, |best, index| if row[index] > row[best] { index } else { best })
}

fn isclose(left: f64, right: f64) -> bool {
    (left - right).abs() <= 1e-8 + 1e-5 * right.abs()
}

fn classification(task: &str) -> Result<(), Error> {
    if task == "classification" {
        Ok(())
    } else {
        Err(invalid(format!("unsupported task {task}")))
    }
}

fn n_rows(x: &[f64], d: usize) -> Result<usize, Error> {
    if d == 0 || x.is_empty() || x.len() % d != 0 {
        Err(shape("empty input"))
    } else {
        Ok(x.len() / d)
    }
}

fn tensor<'a>(head: &'a HashMap<String, Tensor>, name: &str) -> Result<&'a Tensor, Error> {
    head.get(name).ok_or_else(|| Error::missing(name))
}

fn matrix(tensor: &Tensor) -> Result<(Vec<f64>, usize, usize), Error> {
    let values = tensors::f64_data(tensor)?;
    let (rows, cols) = match tensor.shape.as_slice() {
        [cols] => (1, *cols),
        [rows, cols] => (*rows, *cols),
        _ => return Err(shape("head tensor must be a matrix")),
    };
    if rows.saturating_mul(cols) != values.len() {
        return Err(shape("head tensor shape does not match its data"));
    }
    Ok((values, rows, cols))
}

fn text<'a>(params: &'a HashMap<String, Value>, key: &str, default: &'a str) -> Result<&'a str, Error> {
    match params.get(key) {
        None => Ok(default),
        Some(Value::String(value)) => Ok(value),
        Some(_) => Err(invalid(format!("{key} must be a string"))),
    }
}

fn number(params: &HashMap<String, Value>, key: &str, default: f64) -> Result<f64, Error> {
    match params.get(key) {
        None => Ok(default),
        Some(value) => value.as_f64().ok_or_else(|| invalid(format!("{key} must be numeric"))),
    }
}

fn count(params: &HashMap<String, Value>, key: &str, default: usize) -> Result<usize, Error> {
    let value = match params.get(key) {
        None => default as i64,
        Some(value) => value.as_i64().ok_or_else(|| invalid(format!("{key} must be an integer")))?,
    };
    if value < 1 {
        return Err(shape(format!("{key} must be positive")));
    }
    Ok(value as usize)
}

#[cfg(test)]
mod tests {
    use super::predict;
    use crate::tensors::Tensor;
    use safetensors::Dtype;
    use serde_json::json;
    use std::collections::HashMap;

    fn f64s(shape: &[usize], values: &[f64]) -> Tensor {
        Tensor {
            shape: shape.to_vec(),
            dtype: Dtype::F64,
            data: values.iter().flat_map(|value| value.to_le_bytes()).collect(),
        }
    }

    #[test]
    fn mlp_requires_consecutive_compatible_layers_and_matching_activations() {
        let mut head = HashMap::new();
        // The portable layout can have different widths at successive hidden layers.
        for (i, (inputs, outputs)) in [(2, 3), (3, 2), (2, 1)].into_iter().enumerate() {
            head.insert(format!("layers.{i}.weight"), f64s(&[outputs, inputs], &vec![1.; outputs * inputs]));
            head.insert(format!("layers.{i}.bias"), f64s(&[outputs], &vec![0.; outputs]));
        }
        let mut params = HashMap::from([
            ("activations".into(), json!(["relu", "relu"])),
            ("output_link".into(), json!("identity")),
        ]);
        let score = |head: &_, params: &_| predict(&[1., 2.], 2, head, params, "mlp", "regression");
        assert_eq!(score(&head, &params).unwrap().scores, [[18.]]);
        for (key, value) in [
            ("layers.0.weight", f64s(&[3, 1], &[1.; 3])),
            ("layers.1.weight", f64s(&[3, 2], &[1.; 6])),
            ("layers.2.weight", f64s(&[2], &[1.; 2])),
            ("layers.1.bias", f64s(&[1, 2], &[0.; 2])),
            ("extra", f64s(&[1], &[0.])),
        ] {
            let mut malformed = head.clone();
            malformed.insert(key.into(), value);
            assert!(score(&malformed, &params).is_err(), "{key}");
        }
        let mut gap = head.clone();
        for suffix in ["weight", "bias"] {
            let tensor = gap.remove(&format!("layers.1.{suffix}")).unwrap();
            assert!(score(&gap, &params).is_err());
            gap.insert(format!("layers.3.{suffix}"), tensor);
        }
        assert!(score(&gap, &params).is_err());
        for invalid in [json!(["relu"]), json!(["relu", "tanh"]), json!("relu"), json!(null)] {
            params.insert("activations".into(), invalid);
            assert!(score(&head, &params).is_err());
        }
    }

    #[test]
    fn kernel_svm_still_scores_an_f64_artifact() {
        let mut head = HashMap::new();
        head.insert("support_vectors".into(), f64s(&[1, 1], &[1.0]));
        head.insert("dual_coef".into(), f64s(&[1, 1], &[2.0]));
        head.insert("intercept".into(), f64s(&[1], &[0.5]));
        head.insert(
            "n_support".into(),
            Tensor {
                shape: vec![2],
                dtype: Dtype::I32,
                data: [1i32, 1].into_iter().flat_map(|value| value.to_le_bytes()).collect(),
            },
        );
        let mut params = HashMap::new();
        params.insert("kernel".into(), json!("linear"));
        params.insert("classes".into(), json!(["neg", "pos"]));
        let batch = predict(&[3.0], 1, &head, &params, "kernel_svm", "classification").unwrap();
        assert!((batch.scores[0][0] - 6.5).abs() <= 1e-5);
        assert_eq!(batch.labels[0], "pos");
    }
}
