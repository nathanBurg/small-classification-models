//! Anomaly scores. A label above 0 is the anomaly. A higher score ranks first.
//! Ties keep the earlier row, matching a stable sort on the negated score.
use crate::check::{finite, lengths, midranks, positive_k};
use scm_core::Result;
use std::collections::BTreeMap;

/// `auroc`, `auprc`, `f1` at `threshold`, and `precision@k`.
///
/// One class makes AUROC 0.5. No anomaly makes average precision 0. Every row
/// anomalous makes it 1. `k` past the end divides by the list length.
pub fn anomaly_metrics(scores: &[f64], labels: &[f64], threshold: f64, k: usize) -> Result<BTreeMap<String, f64>> {
    positive_k(k)?;
    let positive = prepare(scores, labels)?;
    finite(&[threshold])?;
    let mut metrics = BTreeMap::new();
    metrics.insert("auroc".to_string(), auroc(&positive, scores));
    metrics.insert("auprc".to_string(), average_precision(&positive, scores));
    metrics.insert("f1".to_string(), f1_at_threshold(&positive, scores, threshold));
    metrics.insert(format!("precision@{k}"), precision_at_k(&positive, scores, k));
    Ok(metrics)
}

fn prepare(scores: &[f64], labels: &[f64]) -> Result<Vec<bool>> {
    lengths(&[("scores", scores.len()), ("labels", labels.len())])?;
    finite(scores)?;
    finite(labels)?;
    Ok(labels.iter().map(|label| *label > 0.0).collect())
}

fn auroc(positive: &[bool], scores: &[f64]) -> f64 {
    let n_pos = positive.iter().filter(|label| **label).count();
    let n_neg = positive.len() - n_pos;
    if n_pos == 0 || n_neg == 0 {
        return 0.5;
    }
    let ranks = midranks(scores);
    let sum_ranks: f64 = positive
        .iter()
        .zip(&ranks)
        .filter(|(label, _)| **label)
        .map(|(_, rank)| *rank)
        .sum();
    let positives = n_pos as f64;
    (sum_ranks - positives * (positives + 1.0) / 2.0) / (positives * n_neg as f64)
}

fn average_precision(positive: &[bool], scores: &[f64]) -> f64 {
    let n_pos = positive.iter().filter(|label| **label).count();
    if n_pos == 0 {
        return 0.0;
    }
    if n_pos == positive.len() {
        return 1.0;
    }
    let order = score_order(scores);
    let mut cum = 0.0;
    let mut cumsum = Vec::with_capacity(order.len());
    for index in &order {
        if positive[*index] {
            cum += 1.0;
        }
        cumsum.push(cum);
    }
    let ranked: Vec<f64> = order.iter().map(|index| scores[*index]).collect();
    let mut ends: Vec<usize> = (0..order.len() - 1).filter(|&index| ranked[index + 1] != ranked[index]).collect();
    ends.push(order.len() - 1);
    let mut area = 0.0;
    let mut previous = 0.0;
    let positives = n_pos as f64;
    for end in ends {
        let hits = cumsum[end];
        let recall = hits / positives;
        area += (recall - previous) * hits / (end as f64 + 1.0);
        previous = recall;
    }
    area
}

fn f1_at_threshold(positive: &[bool], scores: &[f64], threshold: f64) -> f64 {
    let mut tp = 0.0;
    let mut fp = 0.0;
    let mut missed = 0.0;
    for (&label, &score) in positive.iter().zip(scores) {
        let predicted = score >= threshold;
        match (label, predicted) {
            (true, true) => tp += 1.0,
            (false, true) => fp += 1.0,
            (true, false) => missed += 1.0,
            (false, false) => {}
        }
    }
    let denom = 2.0 * tp + fp + missed;
    if denom == 0.0 { 0.0 } else { 2.0 * tp / denom }
}

fn precision_at_k(positive: &[bool], scores: &[f64], k: usize) -> f64 {
    let limit = k.min(positive.len());
    let hits = score_order(scores).into_iter().take(limit).filter(|index| positive[*index]).count();
    hits as f64 / limit as f64
}

fn score_order(scores: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&left, &right| scores[right].partial_cmp(&scores[left]).unwrap().then(left.cmp(&right)));
    order
}
