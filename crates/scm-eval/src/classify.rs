//! Classification metrics. Precision, recall, and F1 use `zero_division = 0`.
//! Accuracy, balanced accuracy, and MCC use observed labels. Kappa and the
//! F1 family use the caller-supplied class list. Probabilities are row-major.
use crate::check::{argmax, invalid, lengths, mean, probability};
use scm_core::Result;
use std::collections::BTreeMap;

pub fn accuracy(y_true: &[i32], y_pred: &[i32]) -> Result<f64> {
    lengths(&[("y_true", y_true.len()), ("y_pred", y_pred.len())])?;
    Ok(y_true.iter().zip(y_pred).filter(|(gold, pred)| gold == pred).count() as f64 / y_true.len() as f64)
}

pub fn macro_f1(y_true: &[i32], y_pred: &[i32]) -> Result<f64> {
    lengths(&[("y_true", y_true.len()), ("y_pred", y_pred.len())])?;
    Ok(f1_mean(y_true, y_pred, &union_sorted(y_true, y_pred)))
}

pub fn macro_f1_labels(y_true: &[i32], y_pred: &[i32], labels: &[i32]) -> Result<f64> {
    prepare(y_true, y_pred, labels, false)?;
    Ok(f1_mean(y_true, y_pred, labels))
}

/// Scores for binary indicator rows in class order. Undefined ratios count as zero.
/// Per-label keys are prefixed so they fit the numeric trial and manifest maps.
pub fn multilabel_metrics(truth: &[Vec<bool>], predicted: &[Vec<bool>], classes: &[String]) -> Result<BTreeMap<String, f64>> {
    let n = lengths(&[("truth", truth.len()), ("predicted", predicted.len())])?;
    let k = classes.len();
    if k == 0
        || truth.iter().chain(predicted).any(|row| row.len() != k)
        || classes.iter().collect::<std::collections::HashSet<_>>().len() != k
    {
        return Err(invalid("multilabel rows must match a nonempty list of unique classes"));
    }
    let (mut hits, mut guesses, mut support) = (vec![0.; k], vec![0.; k], vec![0.; k]);
    let mut exact = 0;
    for (actual, pred) in truth.iter().zip(predicted) {
        exact += usize::from(actual == pred);
        for i in 0..k {
            hits[i] += f64::from(actual[i] && pred[i]);
            guesses[i] += f64::from(pred[i]);
            support[i] += f64::from(actual[i]);
        }
    }
    let (precision, recall, f1) = ratios(&hits, &guesses, &support);
    let mut metrics = BTreeMap::new();
    metrics.insert("subset_accuracy".into(), exact as f64 / n as f64);
    metrics.insert(
        "micro_f1".into(),
        div(2. * hits.iter().sum::<f64>(), guesses.iter().chain(&support).sum()),
    );
    metrics.insert("macro_f1".into(), mean(&f1));
    for (i, name) in classes.iter().enumerate() {
        metrics.insert(format!("precision/{name}"), precision[i]);
        metrics.insert(format!("recall/{name}"), recall[i]);
        metrics.insert(format!("f1/{name}"), f1[i]);
    }
    Ok(metrics)
}

/// Fold dict from `classification_metrics` with `canonical_only` and `zero_division=0`.
/// Undefined kappa and ROC AUC are omitted. `top_k_accuracy` uses k = 2. ECE uses 15 bins.
pub fn classification_metrics(y_true: &[i32], y_pred: &[i32], classes: &[i32], proba: Option<&[f64]>) -> Result<BTreeMap<String, f64>> {
    prepare(y_true, y_pred, classes, proba.is_some())?;
    if let Some(rows) = proba {
        check_rows(y_true, classes, rows)?;
    }
    let mut metrics = BTreeMap::new();
    metrics.insert("accuracy".into(), accuracy(y_true, y_pred)?);
    metrics.insert("balanced_accuracy".into(), balanced(y_true, y_pred));
    metrics.insert("mcc".into(), mcc(y_true, y_pred));
    if let Some(kappa) = cohen(y_true, y_pred, classes) {
        metrics.insert("cohen_kappa".into(), kappa);
    }
    store_prf(&mut metrics, y_true, y_pred, classes);
    if let Some(rows) = proba {
        metrics.insert("log_loss".into(), log_loss(y_true, rows, classes)?);
        metrics.insert("ece".into(), ece_matrix(y_true, rows, classes, 15)?);
        if let Some(auc) = roc(y_true, rows, classes, false)? {
            metrics.insert("roc_auc".into(), auc);
        }
        if classes.len() > 2 {
            if let Some(auc) = roc(y_true, rows, classes, true)? {
                metrics.insert("roc_auc_ovo".into(), auc);
            }
            metrics.insert("top_k_accuracy".into(), top_k(y_true, rows, classes, 2)?);
        }
    }
    Ok(metrics)
}

pub fn ece_matrix(y_true: &[i32], proba: &[f64], classes: &[i32], n_bins: usize) -> Result<f64> {
    if n_bins == 0 {
        return Err(invalid("n_bins must be >= 1"));
    }
    let n = lengths(&[("y_true", y_true.len())])?;
    let width = classes.len();
    if width < 2 {
        return Err(invalid("ece needs at least two classes"));
    }
    if proba.len() != n * width {
        return Err(invalid(format!(
            "length mismatch: proba={} vs y_true={n} * classes={width}",
            proba.len()
        )));
    }
    for &label in y_true {
        if !classes.contains(&label) {
            return Err(invalid("y_true contains labels not in classes"));
        }
    }
    let mut counts = vec![0.0; n_bins];
    let mut correct_sum = vec![0.0; n_bins];
    let mut conf_sum = vec![0.0; n_bins];
    for (row_index, &label) in y_true.iter().enumerate() {
        let row = &proba[row_index * width..(row_index + 1) * width];
        for &value in row {
            probability(value)?;
        }
        let predicted = argmax(row);
        let bin = confidence_bin(row[predicted], n_bins);
        counts[bin] += 1.0;
        conf_sum[bin] += row[predicted];
        if classes[predicted] == label {
            correct_sum[bin] += 1.0;
        }
    }
    let total = n as f64;
    Ok((0..n_bins)
        .filter(|&bin| counts[bin] != 0.0)
        .map(|bin| counts[bin] / total * (correct_sum[bin] / counts[bin] - conf_sum[bin] / counts[bin]).abs())
        .sum())
}

/// 1-d `probas` is P(greater label). Both labels must appear in `y_true`.
pub fn expected_calibration_error(y_true: &[i32], probas: &[f64], n_bins: usize) -> Result<f64> {
    lengths(&[("y_true", y_true.len()), ("probas", probas.len())])?;
    for &value in probas {
        probability(value)?;
    }
    let labels = union_sorted(y_true, &[]);
    if labels.len() != 2 {
        return Err(invalid("ece 1-d probabilities need exactly two classes"));
    }
    let matrix: Vec<f64> = probas.iter().flat_map(|positive| [1.0 - positive, *positive]).collect();
    ece_matrix(y_true, &matrix, &labels, n_bins)
}

fn prepare(y_true: &[i32], y_pred: &[i32], classes: &[i32], probabilities: bool) -> Result<()> {
    lengths(&[("y_true", y_true.len()), ("y_pred", y_pred.len())])?;
    if classes.is_empty() {
        return Err(invalid("classes must contain at least one label"));
    }
    let mut ordered = classes.to_vec();
    ordered.sort_unstable();
    if ordered.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(invalid("classes contains duplicate labels"));
    }
    if y_pred.iter().any(|label| !classes.contains(label)) {
        return Err(invalid("y_pred contains labels not in classes"));
    }
    if !y_true.iter().any(|label| classes.contains(label)) {
        return Err(invalid("at least one label must be in y_true"));
    }
    if probabilities && classes.len() < 2 {
        return Err(invalid("log_loss needs at least two classes"));
    }
    Ok(())
}

fn check_rows(y_true: &[i32], classes: &[i32], rows: &[f64]) -> Result<()> {
    let (n, width) = (y_true.len(), classes.len());
    if rows.len() != n * width {
        return Err(invalid(format!(
            "length mismatch: proba={} vs y_true={n} * classes={width}",
            rows.len()
        )));
    }
    for &value in rows {
        probability(value)?;
    }
    if width > 2 && !rows_sum_to_one(rows, n, width) {
        return Err(invalid("multiclass probabilities must sum to 1"));
    }
    Ok(())
}

fn f1_mean(y_true: &[i32], y_pred: &[i32], labels: &[i32]) -> f64 {
    let (tp, pred_sum, true_sum) = ovr(y_true, y_pred, labels);
    mean(&ratios(&tp, &pred_sum, &true_sum).2)
}

fn store_prf(metrics: &mut BTreeMap<String, f64>, y_true: &[i32], y_pred: &[i32], labels: &[i32]) {
    let (tp, pred_sum, true_sum) = ovr(y_true, y_pred, labels);
    let (precision, recall, f1) = ratios(&tp, &pred_sum, &true_sum);
    let (tp_sum, pred_total, true_total) = (tp.iter().sum(), pred_sum.iter().sum(), true_sum.iter().sum());
    store(metrics, "precision", &precision, &true_sum, tp_sum, pred_total);
    store(metrics, "recall", &recall, &true_sum, tp_sum, true_total);
    store(metrics, "f1", &f1, &true_sum, 2.0 * tp_sum, true_total + pred_total);
}

fn ratios(tp: &[f64], pred_sum: &[f64], true_sum: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let precision: Vec<f64> = tp.iter().zip(pred_sum).map(|(hit, denom)| div(*hit, *denom)).collect();
    let recall: Vec<f64> = tp.iter().zip(true_sum).map(|(hit, denom)| div(*hit, *denom)).collect();
    let f1: Vec<f64> = tp
        .iter()
        .zip(pred_sum.iter().zip(true_sum))
        .map(|(hit, (pred, truth))| div(2.0 * hit, pred + truth))
        .collect();
    (precision, recall, f1)
}

fn store(metrics: &mut BTreeMap<String, f64>, name: &str, values: &[f64], support: &[f64], numer: f64, denom: f64) {
    metrics.insert(format!("macro_{name}"), mean(values));
    metrics.insert(format!("micro_{name}"), div(numer, denom));
    metrics.insert(format!("weighted_{name}"), weighted(values, support));
}

fn ovr(y_true: &[i32], y_pred: &[i32], labels: &[i32]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = labels.len();
    let (mut tp, mut pred_sum, mut true_sum) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for (&truth, &guess) in y_true.iter().zip(y_pred) {
        let ti = pos(labels, truth);
        let pi = pos(labels, guess);
        if let Some(index) = ti {
            true_sum[index] += 1.0;
        }
        if let Some(index) = pi {
            pred_sum[index] += 1.0;
        }
        if let (Some(row), Some(col)) = (ti, pi) {
            if row == col {
                tp[row] += 1.0;
            }
        }
    }
    (tp, pred_sum, true_sum)
}

fn div(numer: f64, denom: f64) -> f64 {
    if denom == 0.0 { 0.0 } else { numer / denom }
}

fn weighted(values: &[f64], weights: &[f64]) -> f64 {
    let total: f64 = weights.iter().sum();
    if total == 0.0 {
        mean(values)
    } else {
        values.iter().zip(weights).map(|(v, w)| v * w).sum::<f64>() / total
    }
}

fn balanced(y_true: &[i32], y_pred: &[i32]) -> f64 {
    let labels = union_sorted(y_true, y_pred);
    let (tp, _, support) = ovr(y_true, y_pred, &labels);
    let recalls: Vec<f64> = tp
        .iter()
        .zip(&support)
        .filter(|(_, n)| **n != 0.0)
        .map(|(hit, n)| hit / n)
        .collect();
    mean(&recalls)
}

fn mcc(y_true: &[i32], y_pred: &[i32]) -> f64 {
    let labels = union_sorted(y_true, y_pred);
    let (true_sum, pred_sum, correct, _off) = margins(y_true, y_pred, &labels);
    let n: f64 = pred_sum.iter().sum();
    let dot: f64 = true_sum.iter().zip(&pred_sum).map(|(t, p)| t * p).sum();
    let pred_sq: f64 = pred_sum.iter().map(|v| v * v).sum();
    let true_sq: f64 = true_sum.iter().map(|v| v * v).sum();
    let denom = (n * n - pred_sq) * (n * n - true_sq);
    if denom == 0.0 { 0.0 } else { (correct * n - dot) / denom.sqrt() }
}

fn cohen(y_true: &[i32], y_pred: &[i32], labels: &[i32]) -> Option<f64> {
    let (sum_true, sum_pred, _, disagreements) = margins(y_true, y_pred, labels);
    let total: f64 = sum_pred.iter().sum();
    if total == 0.0 {
        return None;
    }
    let mut denom = 0.0;
    for (row, pred_mass) in sum_pred.iter().enumerate() {
        for (col, true_mass) in sum_true.iter().enumerate() {
            if row != col {
                denom += pred_mass * true_mass / total;
            }
        }
    }
    if denom == 0.0 { None } else { Some(1.0 - disagreements / denom) }
}

fn margins(y_true: &[i32], y_pred: &[i32], labels: &[i32]) -> (Vec<f64>, Vec<f64>, f64, f64) {
    let width = labels.len();
    let mut counts = vec![0.0; width * width];
    for (&truth, &guess) in y_true.iter().zip(y_pred) {
        let (Some(row), Some(col)) = (pos(labels, truth), pos(labels, guess)) else {
            continue;
        };
        counts[row * width + col] += 1.0;
    }
    let mut sum_true = vec![0.0; width];
    let mut sum_pred = vec![0.0; width];
    let (mut correct, mut off) = (0.0, 0.0);
    for row in 0..width {
        for col in 0..width {
            let count = counts[row * width + col];
            sum_true[row] += count;
            sum_pred[col] += count;
            if row == col {
                correct += count;
            } else {
                off += count;
            }
        }
    }
    (sum_true, sum_pred, correct, off)
}

fn log_loss(y_true: &[i32], proba: &[f64], classes: &[i32]) -> Result<f64> {
    let (eps, width) = (f64::EPSILON, classes.len());
    let mut loss = 0.0;
    for (row, &label) in y_true.iter().enumerate() {
        let column = pos(classes, label).ok_or_else(|| invalid("y_true contains labels not in classes"))?;
        loss -= proba[row * width + column].clamp(eps, 1.0 - eps).ln();
    }
    Ok(loss / y_true.len() as f64)
}

fn roc(y_true: &[i32], proba: &[f64], classes: &[i32], ovo: bool) -> Result<Option<f64>> {
    let encoded = encode(y_true, classes)?;
    let width = classes.len();
    if !ovo && width <= 2 {
        let positive = positive_index(classes);
        return Ok(binary_auc(&mask(&encoded, positive), &column(proba, width, y_true.len(), positive)));
    }
    if ovo {
        return Ok(roc_ovo(&encoded, proba, width));
    }
    let mut aucs = Vec::with_capacity(width);
    for class in 0..width {
        let Some(auc) = binary_auc(&mask(&encoded, class), &column(proba, width, y_true.len(), class)) else {
            return Ok(None);
        };
        aucs.push(auc);
    }
    Ok(Some(mean(&aucs)))
}

fn roc_ovo(encoded: &[usize], proba: &[f64], width: usize) -> Option<f64> {
    let mut present = encoded.to_vec();
    present.sort_unstable();
    present.dedup();
    if present.len() < 2 {
        return None;
    }
    let mut pairs = Vec::new();
    for (index, &class_a) in present.iter().enumerate() {
        for &class_b in &present[index + 1..] {
            let rows: Vec<usize> = encoded
                .iter()
                .enumerate()
                .filter(|&(_, &code)| code == class_a || code == class_b)
                .map(|(row, _)| row)
                .collect();
            let take = |class: usize| {
                let mask: Vec<f64> = rows.iter().map(|&row| if encoded[row] == class { 1.0 } else { 0.0 }).collect();
                let score: Vec<f64> = rows.iter().map(|&row| proba[row * width + class]).collect();
                binary_auc(&mask, &score)
            };
            pairs.push((take(class_a)? + take(class_b)?) / 2.0);
        }
    }
    Some(mean(&pairs))
}

fn binary_auc(y_positive: &[f64], scores: &[f64]) -> Option<f64> {
    let positives = y_positive.iter().filter(|label| **label != 0.0).count();
    if positives == 0 || positives == y_positive.len() {
        return None;
    }
    let n = scores.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| scores[a].partial_cmp(&scores[b]).unwrap().then(a.cmp(&b)));
    order.reverse();
    let mut cum = 0.0;
    let mut cumsum = Vec::with_capacity(n);
    for &index in &order {
        cum += y_positive[index];
        cumsum.push(cum);
    }
    let ranked: Vec<f64> = order.iter().map(|&index| scores[index]).collect();
    let mut ends: Vec<usize> = (0..n - 1).filter(|&index| ranked[index + 1] != ranked[index]).collect();
    ends.push(n - 1);
    let mut tps = vec![0.0];
    let mut fps = vec![0.0];
    for end in ends {
        tps.push(cumsum[end]);
        fps.push((end + 1) as f64 - cumsum[end]);
    }
    let (tp_total, fp_total) = (*tps.last().unwrap(), *fps.last().unwrap());
    let mut area = 0.0;
    for index in 0..tps.len() - 1 {
        area += (fps[index + 1] / fp_total - fps[index] / fp_total) * (tps[index] + tps[index + 1]) / tp_total * 0.5;
    }
    Some(area)
}

fn top_k(y_true: &[i32], proba: &[f64], classes: &[i32], k: usize) -> Result<f64> {
    if k == 0 {
        return Err(invalid("k must be >= 1"));
    }
    let width = classes.len();
    if k >= width {
        return Ok(1.0);
    }
    let encoded = encode(y_true, classes)?;
    let mut hits = 0.0;
    for (row, truth) in encoded.iter().enumerate() {
        let slice = &proba[row * width..(row + 1) * width];
        let mut order: Vec<usize> = (0..width).collect();
        order.sort_by(|&a, &b| slice[a].partial_cmp(&slice[b]).unwrap().then(a.cmp(&b)));
        order.reverse();
        if order[..k].contains(truth) {
            hits += 1.0;
        }
    }
    Ok(hits / y_true.len() as f64)
}

fn encode(y_true: &[i32], classes: &[i32]) -> Result<Vec<usize>> {
    y_true
        .iter()
        .map(|&label| pos(classes, label).ok_or_else(|| invalid("y_true contains labels not in classes")))
        .collect()
}

fn mask(encoded: &[usize], class: usize) -> Vec<f64> {
    encoded.iter().map(|&code| if code == class { 1.0 } else { 0.0 }).collect()
}

fn column(proba: &[f64], width: usize, n: usize, class: usize) -> Vec<f64> {
    (0..n).map(|row| proba[row * width + class]).collect()
}

fn positive_index(classes: &[i32]) -> usize {
    classes
        .iter()
        .enumerate()
        .max_by_key(|(_, label)| *label)
        .map(|(index, _)| index)
        .unwrap_or(0)
}

fn union_sorted(y_true: &[i32], y_pred: &[i32]) -> Vec<i32> {
    let mut labels = y_true.to_vec();
    labels.extend_from_slice(y_pred);
    labels.sort_unstable();
    labels.dedup();
    labels
}

fn pos(labels: &[i32], value: i32) -> Option<usize> {
    labels.iter().position(|&label| label == value)
}

/// First bin is `[0, 1/n]`; later bins are `(lo, hi]`, matching `np.digitize(..., right=True)`.
fn confidence_bin(confidence: f64, n_bins: usize) -> usize {
    if n_bins == 1 {
        return 0;
    }
    let step = 1.0 / n_bins as f64;
    (1..n_bins)
        .find(|&edge| confidence <= edge as f64 * step)
        .map(|edge| edge - 1)
        .unwrap_or(n_bins - 1)
}

fn rows_sum_to_one(proba: &[f64], n: usize, width: usize) -> bool {
    let atol = 1e-8_f64.max(width as f64 * f64::EPSILON);
    (0..n).all(|row| {
        let sum: f64 = proba[row * width..(row + 1) * width].iter().sum();
        (sum - 1.0).abs() <= atol + 1e-5
    })
}

#[test]
fn multilabel_partial_matches_and_empty_sets() {
    let names = ["a".into(), "b".into(), "unused".into()];
    let truth = [vec![true, true, false], vec![true, false, false], vec![false; 3]];
    let guesses = [vec![true, false, false], vec![false, true, false], vec![false; 3]];
    let m = multilabel_metrics(&truth, &guesses, &names).unwrap();
    assert_eq!(m["precision/a"], 1.);
    assert_eq!(m["recall/a"], 0.5);
    assert_eq!(m["f1/unused"], 0.);
    assert_eq!(m["micro_f1"], 2. / 5.);
    assert_eq!(m["macro_f1"], 2. / 9.);
    assert_eq!(m["subset_accuracy"], 1. / 3.);
    assert!(multilabel_metrics(&truth, &guesses, &names[..2]).is_err());
}
