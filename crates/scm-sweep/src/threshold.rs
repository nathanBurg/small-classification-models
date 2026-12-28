//! Binary cut on out-of-fold positive-class probabilities (`p >= t`).
//! Ties: higher recall, then lower FPR, then higher precision, then higher threshold.

use std::cmp::Ordering;

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Target {
    pub text: String,
    kind: Kind,
    value: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Kind {
    Fpr,
    Precision,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Selected {
    pub met: bool,
    pub threshold: Option<f64>,
    pub precision: Option<f64>,
    pub recall: Option<f64>,
    pub fpr: Option<f64>,
}

/// `fpr<=NUMBER` or `precision>=NUMBER`. The number is finite and in `[0, 1]`.
pub(crate) fn parse(text: &str) -> Result<Target, String> {
    let text = text.trim();
    let (kind, rest) = if let Some(rest) = text.strip_prefix("fpr<=") {
        (Kind::Fpr, rest)
    } else if let Some(rest) = text.strip_prefix("precision>=") {
        (Kind::Precision, rest)
    } else {
        return Err("threshold target must be fpr<=NUMBER or precision>=NUMBER".into());
    };
    if rest.is_empty() || rest.bytes().any(|byte| byte.is_ascii_whitespace()) {
        return Err("threshold target must be fpr<=NUMBER or precision>=NUMBER".into());
    }
    let value: f64 = rest.parse().map_err(|_| format!("threshold target '{text}' is not a finite number from 0 to 1"))?;
    if !value.is_finite() || !(0.0..=1.0).contains(&value) {
        return Err(format!("threshold target '{text}' is not a finite number from 0 to 1"));
    }
    Ok(Target { text: text.to_string(), kind, value })
}

/// `(positive, probability)` rows. `positive` is the second class.
pub(crate) fn select(rows: &[(bool, f64)], target: &Target) -> Result<Selected, String> {
    select_in_range(rows, target, ..)
}

/// Score only thresholds that the model can store. Clamping after selection
/// could include additional rows at the upper bound and violate the target.
pub(crate) fn select_in_range(rows: &[(bool, f64)], target: &Target, range: impl std::ops::RangeBounds<f64>) -> Result<Selected, String> {
    if rows.is_empty() || rows.iter().any(|&(_, p)| !p.is_finite()) {
        return Err("threshold selection needs finite out-of-fold probabilities".into());
    }
    let mut best: Option<Counts> = None;
    for threshold in candidates(rows).into_iter().filter(|t| range.contains(t)) {
        let counts = counts(rows, threshold);
        let meets = match target.kind {
            Kind::Fpr => counts.fpr() <= target.value,
            Kind::Precision => counts.precision().is_some_and(|precision| precision >= target.value),
        };
        if meets && best.as_ref().is_none_or(|current| prefer(&counts, current)) {
            best = Some(counts);
        }
    }
    Ok(match best {
        Some(counts) => Selected {
            met: true,
            threshold: Some(counts.threshold),
            precision: counts.precision(),
            recall: Some(counts.recall()),
            fpr: Some(counts.fpr()),
        },
        None => Selected {
            met: false,
            threshold: None,
            precision: None,
            recall: None,
            fpr: None,
        },
    })
}

struct Counts {
    threshold: f64,
    tp: u32,
    fp: u32,
    tn: u32,
    fnn: u32,
}

impl Counts {
    fn recall(&self) -> f64 {
        rate(self.tp, self.tp + self.fnn)
    }

    fn fpr(&self) -> f64 {
        rate(self.fp, self.fp + self.tn)
    }

    fn precision(&self) -> Option<f64> {
        let denom = self.tp + self.fp;
        (denom > 0).then(|| rate(self.tp, denom))
    }
}

fn rate(num: u32, den: u32) -> f64 {
    if den == 0 { 0.0 } else { f64::from(num) / f64::from(den) }
}

/// True when `left` should replace `right`.
fn prefer(left: &Counts, right: &Counts) -> bool {
    let precision = |counts: &Counts| counts.precision().unwrap_or(f64::NEG_INFINITY);
    left.recall()
        .total_cmp(&right.recall())
        .then_with(|| right.fpr().total_cmp(&left.fpr()))
        .then_with(|| precision(left).total_cmp(&precision(right)))
        .then_with(|| left.threshold.total_cmp(&right.threshold))
        == Ordering::Greater
}

fn candidates(rows: &[(bool, f64)]) -> Vec<f64> {
    let mut values: Vec<f64> = rows.iter().map(|&(_, probability)| probability).collect();
    values.sort_by(f64::total_cmp);
    values.dedup_by(|left, right| left.total_cmp(right) == Ordering::Equal);
    if let Some(above) = values.last().copied().and_then(strictly_above) {
        values.push(above);
    }
    values
}

/// One unit in the last place toward +∞. `f64::next_up` is unstable on Rust 1.85.
fn strictly_above(value: f64) -> Option<f64> {
    if !value.is_finite() {
        return None;
    }
    let bits = value.to_bits();
    let next = if value == 0.0 {
        f64::from_bits(1)
    } else if value > 0.0 {
        f64::from_bits(bits.saturating_add(1))
    } else {
        f64::from_bits(bits - 1)
    };
    next.is_finite().then_some(next)
}

fn counts(rows: &[(bool, f64)], threshold: f64) -> Counts {
    let mut counts = Counts {
        threshold,
        tp: 0,
        fp: 0,
        tn: 0,
        fnn: 0,
    };
    for &(positive, probability) in rows {
        match (positive, probability >= threshold) {
            (true, true) => counts.tp += 1,
            (false, true) => counts.fp += 1,
            (false, false) => counts.tn += 1,
            (true, false) => counts.fnn += 1,
        }
    }
    counts
}

#[cfg(test)]
mod tests {
    use super::{Counts, parse, prefer, select};

    fn rows() -> Vec<(bool, f64)> {
        vec![(false, 0.2), (true, 0.4), (false, 0.55), (true, 0.9)]
    }

    #[test]
    fn fpr_target_maximizes_recall_then_minimizes_fpr() {
        let cut = select(&rows(), &parse("fpr<=0.5").unwrap()).unwrap();
        // t=0.4 predicts both positives and the 0.55 negative (fpr 0.5, recall 1).
        // t=0.9 predicts one positive (fpr 0, recall 0.5). Recall wins.
        assert!(cut.met);
        assert_eq!(cut.threshold, Some(0.4));
        assert_eq!(cut.recall, Some(1.0));
        assert_eq!(cut.fpr, Some(0.5));
        assert_eq!(cut.precision, Some(2.0 / 3.0));
    }

    #[test]
    fn stricter_fpr_drops_the_false_positive() {
        let cut = select(&rows(), &parse("fpr<=0.0").unwrap()).unwrap();
        assert_eq!(cut.threshold, Some(0.9));
        assert_eq!((cut.recall, cut.fpr, cut.precision), (Some(0.5), Some(0.0), Some(1.0)));
    }

    #[test]
    fn precision_target_keeps_the_pure_positive_cut() {
        let cut = select(&rows(), &parse("precision>=0.9").unwrap()).unwrap();
        assert_eq!(cut.threshold, Some(0.9));
        assert_eq!(cut.precision, Some(1.0));
        assert_eq!(cut.recall, Some(0.5));
    }

    #[test]
    fn identical_scores_cannot_invent_a_precision() {
        let tied = vec![(false, 0.75), (false, 0.75), (true, 0.75), (true, 0.75), (true, 0.75), (true, 0.75)];
        let missed = select(&tied, &parse("precision>=0.9").unwrap()).unwrap();
        assert!(!missed.met);
        let none = select(&tied, &parse("fpr<=0").unwrap()).unwrap();
        assert!(none.met);
        assert_eq!(none.recall, Some(0.0));
        assert_eq!(none.fpr, Some(0.0));
        assert_eq!(none.precision, None);
        assert!(none.threshold.is_some_and(|threshold| threshold > 0.75));
    }

    #[test]
    fn equal_operating_points_keep_the_higher_threshold() {
        let low = Counts {
            threshold: 0.2,
            tp: 1,
            fp: 0,
            tn: 1,
            fnn: 0,
        };
        let high = Counts {
            threshold: 0.8,
            tp: 1,
            fp: 0,
            tn: 1,
            fnn: 0,
        };
        assert!(prefer(&high, &low));
        assert!(!prefer(&low, &high));
    }

    #[test]
    fn rejects_other_spellings() {
        for text in ["fpr < 0.02", "fpr<0.02", "precision>0.9", "FPR<=0.02", "accuracy>=0.9", "fpr<=2", "fpr<=nan"] {
            assert!(parse(text).is_err(), "{text}");
        }
        assert_eq!(parse("  fpr<=0.02 ").unwrap().text, "fpr<=0.02");
        assert!(parse("fpr<=0").is_ok());
        assert!(parse("precision>=1").is_ok());
    }
}
