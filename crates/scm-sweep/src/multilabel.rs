//! Shared regularization grid, independent validation thresholds.
use super::{Head, Result, invalid, linear_scores, model};
use crate::threshold::{Target, select_in_range};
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
    // Score the ceiling as one candidate, including every prediction at or above it.
    for (p, _) in &mut rows {
        *p = p.min(0.99);
    }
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

#[derive(Default)]
pub(super) struct Thresholds {
    pub cuts: Vec<f64>,
    pub unmet: Vec<String>,
}

pub(super) fn validate(
    y: &[Vec<bool>],
    names: &[String],
    folds: &[(Vec<usize>, Vec<usize>)],
    probabilities: &[Vec<Vec<f64>>],
    target: Option<&Target>,
    metrics: &mut BTreeMap<String, Vec<f64>>,
) -> Result<Thresholds> {
    let validation = || folds.iter().zip(probabilities).map(|((_, val), probs)| (val, probs));
    let tune = |exclude: Option<usize>| -> Result<Thresholds> {
        let mut result = Thresholds::default();
        for (j, name) in names.iter().enumerate() {
            let rows = validation()
                .enumerate()
                .filter(|(m, _)| Some(*m) != exclude)
                .flat_map(|(_, (val, probs))| val.iter().zip(probs))
                .map(|(&i, p)| (p[j], y[i][j]));
            let cut = if let Some(target) = target {
                let rows: Vec<_> = rows.map(|(p, active)| (active, p)).collect();
                let selected = select_in_range(&rows, target, 0.0..=1.0).map_err(scm_core::Error::InvalidInput)?;
                if selected.met {
                    selected.threshold.unwrap_or(0.5)
                } else {
                    if exclude.is_none() {
                        result.unmet.push(name.clone());
                    }
                    0.5
                }
            } else {
                threshold(rows.collect())
            };
            result.cuts.push(cut);
        }
        Ok(result)
    };
    // Deploy pooled cuts. Each CV fold is scored using only the other folds
    // for tuning, unless the dataset supplies a single validation split.
    let pooled = tune(None)?;
    for (k, (val, probs)) in validation().enumerate() {
        let held_out;
        let fold_cuts = if folds.len() >= 2 {
            held_out = tune(Some(k))?;
            &held_out.cuts
        } else {
            &pooled.cuts
        };
        let truth: Vec<_> = val.iter().map(|&i| y[i].clone()).collect();
        let predicted: Vec<_> = probs.iter().map(|row| row.iter().zip(fold_cuts).map(|(p, cut)| p >= cut).collect()).collect();
        for (key, value) in scm_eval::multilabel_metrics(&truth, &predicted, names)? {
            metrics.entry(key).or_default().push(value);
        }
    }
    Ok(pooled)
}

#[test]
fn validation_cut_groups_ties_and_handles_absent_labels() {
    assert_eq!(threshold(vec![(0.9, true), (0.3, true), (0.1, false)]), 0.3);
    assert_eq!(threshold(vec![(0.9, true), (0.3, true), (0.3, false), (0.3, false)]), 0.9);
    assert_eq!(threshold(vec![(0.7, false), (0., true)]), 0.5);
    assert_eq!(threshold(vec![(0.7, false)]), 0.5);
}

#[test]
fn saturated_multilabel_thresholds_are_capped_before_scoring_ties() {
    assert_eq!(threshold(vec![(1., true), (0.1, false), (0.2, false)]), 0.99);
    // Once 1.0 and 0.995 tie at the ceiling, including the second positive wins.
    assert_eq!(threshold(vec![(1., true), (0.995, false), (0.8, true), (0.8, false)]), 0.8);
}

#[test]
fn cv_excludes_the_scored_fold_but_deploys_the_pooled_cut() {
    let y = [vec![true], vec![false], vec![true], vec![false]];
    let folds = [(vec![2, 3], vec![0, 1]), (vec![0, 1], vec![2, 3])];
    let probs = [vec![vec![0.3], vec![0.1]], vec![vec![0.9], vec![0.2]]];
    let mut metrics = BTreeMap::new();
    let pooled = validate(&y, &["a".into()], &folds, &probs, None, &mut metrics).unwrap();

    // The pooled cut would score both folds perfectly. The other fold's
    // cut of 0.9 misses the first fold's positive, giving mean F1 of 0.5.
    assert_eq!(pooled.cuts, [0.3]);
    assert_eq!(metrics["micro_f1"], [0., 1.]);
    assert_eq!(metrics["recall/a"], [0., 1.]);
}

#[test]
fn a_single_validation_split_scores_with_its_own_cuts() {
    let y = [vec![false], vec![true], vec![false]];
    let folds = [(vec![0], vec![1, 2])];
    let probs = [vec![vec![0.3], vec![0.1]]];
    let mut metrics = BTreeMap::new();
    let pooled = validate(&y, &["a".into()], &folds, &probs, None, &mut metrics).unwrap();
    assert_eq!(pooled.cuts, [0.3]);
    assert_eq!(metrics["micro_f1"], [1.]);
}

#[test]
fn target_applies_to_both_fold_and_deployment_cuts() {
    let y = [true, false, true, true, false, true].map(|active| vec![active]);
    let folds = [(vec![3, 4, 5], vec![0, 1, 2]), (vec![0, 1, 2], vec![3, 4, 5])];
    let probs = [vec![vec![0.88], vec![0.7], vec![0.6]], vec![vec![0.95], vec![0.9], vec![0.85]]];
    for text in ["fpr<=0.0", "precision>=0.9"] {
        let target = crate::threshold::parse(text).unwrap();
        let mut metrics = BTreeMap::new();
        let pooled = validate(&y, &["a".into()], &folds, &probs, Some(&target), &mut metrics).unwrap();
        assert_eq!(pooled.cuts, [0.95]);
        assert!(pooled.unmet.is_empty());
        // Fold 0 uses 0.95 and predicts nothing. Fold 1 uses 0.88 and
        // predicts one true and one false positive, missing one positive.
        assert_eq!(metrics["micro_f1"], [0., 0.5]);
    }
}

#[test]
fn an_unmet_fold_target_does_not_mark_the_pooled_target_unmet() {
    let y = [vec![true], vec![false], vec![true], vec![false]];
    let folds = [(vec![2, 3], vec![0, 1]), (vec![0, 1], vec![2, 3])];
    let probs = [vec![vec![0.7], vec![0.7]], vec![vec![0.9], vec![0.6]]];
    let target = crate::threshold::parse("precision>=1").unwrap();
    let mut metrics = BTreeMap::new();
    let pooled = validate(&y, &["a".into()], &folds, &probs, Some(&target), &mut metrics).unwrap();
    assert_eq!(pooled.cuts, [0.9]);
    assert!(pooled.unmet.is_empty());
    // The tie in fold 0 forces a 0.5 fallback for scoring fold 1.
    assert_eq!(metrics["micro_f1"], [0., 2. / 3.]);
}

#[test]
fn zero_fpr_is_unmet_when_a_negative_ties_a_positive_at_one() {
    let names = ["tied".into(), "pure".into()];
    let y = [vec![false, false], vec![true, true], vec![false, false]];
    let folds = [(vec![0], vec![1, 2])];
    let probs = [vec![vec![1., 1.], vec![1., 0.9]]];
    let target = crate::threshold::parse("fpr<=0").unwrap();
    let mut metrics = BTreeMap::new();
    let pooled = validate(&y, &names, &folds, &probs, Some(&target), &mut metrics).unwrap();
    assert_eq!(pooled.cuts, [0.5, 1.]);
    assert_eq!(pooled.unmet, ["tied"]);
    assert_eq!(metrics["precision/tied"], [0.5]);
}

#[test]
fn targets_keep_uncapped_cuts_and_fall_back_per_label() {
    let names = ["tied".into(), "pure".into()];
    let y = [vec![false, false], vec![true, true], vec![false, false]];
    let folds = [(vec![0], vec![1, 2])];
    let probs = [vec![vec![0.995, 1.], vec![0.995, 0.999]]];
    let mut metrics = BTreeMap::new();
    let target = crate::threshold::parse("fpr<=0").unwrap();
    let pooled = validate(&y, &names, &folds, &probs, Some(&target), &mut metrics).unwrap();
    assert!(pooled.cuts[0] > 0.995);
    assert_eq!(pooled.cuts[1], 1.);
    assert!(pooled.unmet.is_empty());
    assert_eq!(metrics["micro_f1"], [2. / 3.]);

    let mut metrics = BTreeMap::new();
    let target = crate::threshold::parse("precision>=1").unwrap();
    let pooled = validate(&y, &names, &folds, &probs, Some(&target), &mut metrics).unwrap();
    assert_eq!(pooled.cuts, [0.5, 1.]);
    assert_eq!(pooled.unmet, ["tied"]);
    assert_eq!(metrics["micro_f1"], [0.8]);
}
