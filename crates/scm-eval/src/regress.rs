//! Regression metrics. Primaries match `scm.sweep.adapters._regression`.
//! Secondaries match `scm.evaluation.regression`.
use crate::check::{finite, lengths, mean, midranks};
use scm_core::Result;
use std::collections::BTreeMap;

pub fn mse(y_true: &[f32], y_pred: &[f32]) -> Result<f64> {
    lengths(&[("y_true", y_true.len()), ("y_pred", y_pred.len())])?;
    crate::check::finite32(y_true)?;
    crate::check::finite32(y_pred)?;
    let truth: Vec<f64> = y_true.iter().copied().map(f64::from).collect();
    let pred: Vec<f64> = y_pred.iter().copied().map(f64::from).collect();
    Ok(mse64(&truth, &pred))
}

/// `include_r2` is regression. Quality scoring leaves `r2` and `spearman` out
/// and keeps Spearman under `srocc` only. `mape` is omitted when every target is 0.
pub fn regression_metrics(y_true: &[f64], y_pred: &[f64], include_r2: bool) -> Result<BTreeMap<String, f64>> {
    let (truth, pred) = pair(y_true, y_pred)?;
    let mut sum_sq = 0.0;
    let mut sum_abs = 0.0;
    let mut ss_tot = 0.0;
    let center = mean(truth);
    for (&gold, &guess) in truth.iter().zip(pred) {
        let residual = gold - guess;
        sum_sq += residual * residual;
        sum_abs += residual.abs();
        let shifted = gold - center;
        ss_tot += shifted * shifted;
    }
    let n = truth.len() as f64;
    let mut metrics = BTreeMap::new();
    metrics.insert("mse".to_string(), sum_sq / n);
    metrics.insert("rmse".to_string(), (sum_sq / n).sqrt());
    metrics.insert("mae".to_string(), sum_abs / n);
    if include_r2 {
        let r2 = if ss_tot == 0.0 {
            if sum_sq == 0.0 { 1.0 } else { 0.0 }
        } else {
            1.0 - sum_sq / ss_tot
        };
        metrics.insert("r2".to_string(), r2);
    }
    metrics.insert("median_ae".to_string(), median_abs(truth, pred));
    metrics.insert("plcc".to_string(), plcc(truth, pred));
    if let Some(value) = mape(truth, pred) {
        metrics.insert("mape".to_string(), value);
    }
    let rank = plcc(&midranks(truth), &midranks(pred));
    if include_r2 {
        metrics.insert("spearman".to_string(), rank);
    }
    metrics.insert("srocc".to_string(), rank);
    Ok(metrics)
}

fn mse64(y_true: &[f64], y_pred: &[f64]) -> f64 {
    let mut sum = 0.0;
    for (&gold, &guess) in y_true.iter().zip(y_pred) {
        let residual = gold - guess;
        sum += residual * residual;
    }
    sum / y_true.len() as f64
}

fn pair<'a>(y_true: &'a [f64], y_pred: &'a [f64]) -> Result<(&'a [f64], &'a [f64])> {
    lengths(&[("y_true", y_true.len()), ("y_pred", y_pred.len())])?;
    finite(y_true)?;
    finite(y_pred)?;
    Ok((y_true, y_pred))
}

fn median_abs(y_true: &[f64], y_pred: &[f64]) -> f64 {
    let mut values: Vec<f64> = y_true.iter().zip(y_pred).map(|(gold, guess)| (gold - guess).abs()).collect();
    values.sort_by(|left, right| left.partial_cmp(right).unwrap());
    let n = values.len();
    if n % 2 == 1 {
        values[n / 2]
    } else {
        (values[n / 2 - 1] + values[n / 2]) * 0.5
    }
}

fn plcc(left: &[f64], right: &[f64]) -> f64 {
    if left.len() < 2 {
        return 0.0;
    }
    let (mean_left, mean_right) = (mean(left), mean(right));
    let (mut dot, mut left_sq, mut right_sq) = (0.0, 0.0, 0.0);
    for (&lhs, &rhs) in left.iter().zip(right) {
        let (a, b) = (lhs - mean_left, rhs - mean_right);
        dot += a * b;
        left_sq += a * a;
        right_sq += b * b;
    }
    let denom = (left_sq * right_sq).sqrt();
    if denom == 0.0 { 0.0 } else { dot / denom }
}

/// `spearman` and `plcc` of predicted scores against gold. Fewer than two rows,
/// or a constant vector, scores 0.
pub fn similarity_metrics(predicted: &[f64], gold: &[f64]) -> Result<BTreeMap<String, f64>> {
    lengths(&[("predicted", predicted.len()), ("gold", gold.len())])?;
    finite(predicted)?;
    finite(gold)?;
    let mut metrics = BTreeMap::new();
    metrics.insert("spearman".to_string(), plcc(&midranks(gold), &midranks(predicted)));
    metrics.insert("plcc".to_string(), plcc(gold, predicted));
    Ok(metrics)
}

fn mape(y_true: &[f64], y_pred: &[f64]) -> Option<f64> {
    let mut sum = 0.0;
    let mut count = 0.0;
    for (&gold, &guess) in y_true.iter().zip(y_pred) {
        if gold != 0.0 {
            sum += (gold - guess).abs() / gold.abs();
            count += 1.0;
        }
    }
    if count == 0.0 { None } else { Some(sum / count) }
}
