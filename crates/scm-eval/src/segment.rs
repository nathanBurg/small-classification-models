//! Patch-level semantic segmentation metrics.

use scm_core::{Error, Result};
use std::collections::BTreeMap;

/// Scores patch labels in the supplied class index space. Use original mask
/// indices for both inputs and classes to obtain keys in that space.
pub fn segmentation_metrics(y_true: &[i32], y_pred: &[i32], classes: &[i32]) -> Result<BTreeMap<String, f64>> {
    if y_true.is_empty() || y_true.len() != y_pred.len() {
        return Err(Error::InvalidInput(
            "segmentation labels must be nonempty and have equal lengths".into(),
        ));
    }
    // Counts per class: truth, prediction, and true positives.
    let mut counts: BTreeMap<_, _> = classes.iter().map(|&class| (class, [0usize; 3])).collect();
    if counts.contains_key(&255) || counts.len() != classes.len() {
        return Err(Error::InvalidInput("segmentation classes must be unique and exclude 255".into()));
    }
    let unknown = |class| Error::InvalidInput(format!("invalid segmentation label {class}"));
    let mut correct = 0;
    for (&truth, &pred) in y_true.iter().zip(y_pred) {
        let actual = counts.get_mut(&truth).ok_or_else(|| unknown(truth))?;
        actual[0] += 1;
        if truth == pred {
            actual[2] += 1;
            correct += 1;
        }
        counts.get_mut(&pred).ok_or_else(|| unknown(pred))?[1] += 1;
    }
    let mut metrics = BTreeMap::new();
    let (mut iou_sum, mut accuracy_sum, mut present) = (0.0, 0.0, 0);
    for (class, [truth, pred, tp]) in counts {
        let union = truth + (pred - tp);
        if union > 0 {
            let iou = tp as f64 / union as f64;
            metrics.insert(format!("iou_{class}"), iou);
            iou_sum += iou;
        }
        if truth > 0 {
            accuracy_sum += tp as f64 / truth as f64;
            present += 1;
        }
    }
    metrics.insert("miou".into(), iou_sum / metrics.len().max(1) as f64);
    metrics.insert("pixel_accuracy".into(), correct as f64 / y_true.len() as f64);
    metrics.insert("mean_class_accuracy".into(), accuracy_sum / present.max(1) as f64);
    Ok(metrics)
}
