//! Shared regularization grid, independent validation thresholds.
use super::{Head, Result, invalid, linear_scores, model};
use std::collections::BTreeMap;

pub(super) const GRID: [f64; 3] = [1., 0.1, 10.];

pub(super) fn train_ops() -> Vec<scm_core::FeatureOp> {
    vec![scm_core::FeatureOp {
        op: "zscore".into(),
        n_components: None,
        whiten: None,
        tensors: None,
    }]
}

pub(super) fn probabilities(head: &Head, x: &[f64], width: usize) -> Result<Vec<Vec<f64>>> {
    let Head::Linear(head) = head else { return Err(invalid("multilabel requires a linear head")) };
    scm_models::independent_probabilities(&linear_scores(head, x, x.len() / width, width)).map_err(model)
}

// Sort once and consider whole ties. Prefer the highest threshold for equal
// F1. A constant-negative fold supplies no evidence for lowering a cut to zero.
fn threshold(mut rows: Vec<(f64, bool)>) -> f64 {
    rows.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let positives = rows.iter().filter(|(_, y)| *y).count();
    let (mut best, mut cut, mut hits) = (0., 0.5, 0);
    for (i, &(p, active)) in rows.iter().enumerate() {
        hits += usize::from(active);
        if p == 0. || rows.get(i + 1).is_some_and(|next| next.0 == p) {
            continue;
        }
        let f1 = 2. * hits as f64 / (positives + i + 1) as f64;
        if f1 > best {
            best = f1;
            cut = p;
        }
    }
    cut
}

pub(super) fn validate(y: &[Vec<bool>], names: &[String], folds: &[(Vec<usize>, Vec<usize>)], probabilities: &[Vec<Vec<f64>>], metrics: &mut BTreeMap<String, Vec<f64>>) -> Result<Vec<f64>> {
    let validation = folds.iter().zip(probabilities).map(|((_, val), probs)| (val, probs));
    let cuts: Vec<_> = (0..names.len())
        .map(|j| {
            let rows = validation.clone().flat_map(|(val, probs)| val.iter().zip(probs)).map(|(&i, p)| (p[j], y[i][j]));
            threshold(rows.collect())
        })
        .collect();
    for (val, probs) in validation {
        let truth: Vec<_> = val.iter().map(|&i| y[i].clone()).collect();
        let predicted: Vec<_> = probs.iter().map(|row| row.iter().zip(&cuts).map(|(p, cut)| p >= cut).collect()).collect();
        for (key, value) in scm_eval::multilabel_metrics(&truth, &predicted, names)? {
            metrics.entry(key).or_default().push(value);
        }
    }
    Ok(cuts)
}

#[test]
fn validation_cut_groups_ties_and_handles_absent_labels() {
    assert_eq!(threshold(vec![(0.9, true), (0.3, true), (0.1, false)]), 0.3);
    assert_eq!(threshold(vec![(0.9, true), (0.3, true), (0.3, false), (0.3, false)]), 0.9);
    assert_eq!(threshold(vec![(0.7, false), (0., true)]), 0.5);
    assert_eq!(threshold(vec![(0.7, false)]), 0.5);
}
