//! Evaluation metrics for classification, regression, ranking, similarity, and anomaly detection.
//!
//! Definitions follow `python/scm/evaluation` and `Ws4Metrics` in
//! `python/scm/sweep/adapters.py`, which is what `python/scm/sweep/cv.py` scores.
//! Empty inputs, length mismatches, non-finite values, `k == 0`, `n_bins == 0`,
//! and probabilities outside `[0, 1]` return [`scm_core::Error::InvalidInput`].
mod anomaly;
mod check;
mod classify;
mod rank;
pub mod registry;
mod regress;
pub mod segment;
pub use anomaly::anomaly_metrics;
pub use classify::classification_metrics;
pub use classify::macro_f1_labels;
pub use classify::multilabel_metrics;
pub use rank::ndcg_scores;
pub use rank::ranking_metrics;
pub use regress::regression_metrics;
pub use regress::similarity_metrics;
use scm_core::Result;
pub use segment::{BOUNDARY_TOLERANCE, boundary_f1, segmentation_metrics};

pub fn accuracy(y_true: &[i32], y_pred: &[i32]) -> Result<f64> {
    classify::accuracy(y_true, y_pred)
}

/// Macro F1 over the sorted union of observed labels. `zero_division` is 0.
pub fn macro_f1(y_true: &[i32], y_pred: &[i32]) -> Result<f64> {
    classify::macro_f1(y_true, y_pred)
}

/// Mean squared error. Inputs are `f32` and the mean is accumulated in `f64`.
pub fn mse(y_true: &[f32], y_pred: &[f32]) -> Result<f64> {
    regress::mse(y_true, y_pred)
}

/// nDCG of one relevance list that is already ranked. `k` past the end uses the list.
///
/// A list with no positive relevance scores 0. Ties are not reordered here;
/// [`ndcg_scores`] breaks them.
pub fn ndcg(relevances: &[f32], k: usize) -> Result<f64> {
    rank::ndcg(relevances, k)
}

/// Binary expected calibration error. `probas` is P(greater label), length `y_true`.
///
/// Needs both labels in `y_true`. Multiclass rows use [`classification_metrics`]
/// (key `ece`, 15 bins) or [`ece`].
pub fn expected_calibration_error(y_true: &[i32], probas: &[f64], n_bins: usize) -> Result<f64> {
    classify::expected_calibration_error(y_true, probas, n_bins)
}

/// Top-label ECE. `proba` is row-major `[n, classes.len()]` in `classes` order.
///
/// The first bin is `[0, 1/n_bins]` and the rest are `(lo, hi]`. An argmax tie
/// keeps the lowest column index.
pub fn ece(y_true: &[i32], proba: &[f64], classes: &[i32], n_bins: usize) -> Result<f64> {
    classify::ece_matrix(y_true, proba, classes, n_bins)
}
