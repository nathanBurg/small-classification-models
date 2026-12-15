//! Patch-level semantic segmentation metrics.

use scm_core::{Error, Result};
use std::collections::BTreeMap;

/// Chebyshev distance, in pixels, that still counts as a boundary match.
pub const BOUNDARY_TOLERANCE: usize = 2;

/// Macro mean of per-class boundary F1. Tolerance is Chebyshev distance
/// [`BOUNDARY_TOLERANCE`]. See `docs/segmentation.md`.
#[rustfmt::skip]
pub fn boundary_f1(truth: &[u8], pred: &[u8], width: usize, classes: &[i32]) -> Result<f64> {
    if width == 0 || truth.is_empty() || truth.len() != pred.len() || truth.len() % width != 0 {
        return Err(Error::InvalidInput("boundary maps must be nonempty, equal, and divisible by width".into()));
    }
    let mut seen = [false; 255];
    for &class in classes {
        if !(0..255).contains(&class) || std::mem::replace(&mut seen[class as usize], true) {
            return Err(Error::InvalidInput("boundary classes must be unique and in 0..255".into()));
        }
    }
    let (height, tol) = (truth.len() / width, BOUNDARY_TOLERANCE as i32);
    let edge = |map: &[u8], class: u8, x: usize, y: usize| {
        map[y * width + x] == class && [(1i32, 0), (-1, 0), (0, 1), (0, -1)].iter().any(|&(dx, dy)| {
            let (nx, ny) = (x as i32 + dx, y as i32 + dy);
            nx >= 0 && ny >= 0 && (nx as usize) < width && (ny as usize) < height && {
                let other = map[ny as usize * width + nx as usize];
                other != 255 && other != class
            }
        })
    };
    let near = |map: &[u8], class: u8, x: usize, y: usize| {
        (-tol..=tol).any(|dy| (-tol..=tol).any(|dx| {
            let (nx, ny) = (x as i32 + dx, y as i32 + dy);
            nx >= 0 && ny >= 0 && (nx as usize) < width && (ny as usize) < height && edge(map, class, nx as usize, ny as usize)
        }))
    };
    let mut scores = Vec::new();
    for &class in classes {
        let class = class as u8;
        let (mut gt, mut pr, mut hit_gt, mut hit_pr) = (0.0, 0.0, 0.0, 0.0);
        for y in 0..height {
            for x in 0..width {
                if edge(truth, class, x, y) {
                    gt += 1.0;
                    hit_gt += if near(pred, class, x, y) { 1.0 } else { 0.0 };
                }
                if edge(pred, class, x, y) {
                    pr += 1.0;
                    hit_pr += if near(truth, class, x, y) { 1.0 } else { 0.0 };
                }
            }
        }
        if gt == 0.0 {
            continue;
        }
        let recall = hit_gt / gt;
        let precision = if pr == 0.0 { 0.0 } else { hit_pr / pr };
        scores.push(if precision + recall == 0.0 { 0.0 } else { 2.0 * precision * recall / (precision + recall) });
    }
    Ok(if scores.is_empty() { 1.0 } else { scores.iter().sum::<f64>() / scores.len() as f64 })
}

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
