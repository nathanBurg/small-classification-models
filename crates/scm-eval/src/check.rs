//! Shared input checks. Empty input, length mismatches, and non-finite values are errors.
use scm_core::{Error, Result};

pub(crate) fn invalid(message: impl Into<String>) -> Error {
    Error::InvalidInput(message.into())
}

pub(crate) fn lengths(pairs: &[(&str, usize)]) -> Result<usize> {
    let n = pairs[0].1;
    for (_name, len) in pairs.iter().skip(1) {
        if *len != n {
            let detail = pairs
                .iter()
                .map(|(label, value)| format!("{label}={value}"))
                .collect::<Vec<_>>()
                .join(", ");
            return Err(invalid(format!("length mismatch: {detail}")));
        }
    }
    if n == 0 {
        return Err(invalid("empty input"));
    }
    Ok(n)
}

pub(crate) fn finite(values: &[f64]) -> Result<()> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(invalid("non-finite input"));
    }
    Ok(())
}

pub(crate) fn finite32(values: &[f32]) -> Result<()> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(invalid("non-finite input"));
    }
    Ok(())
}

pub(crate) fn probability(value: f64) -> Result<()> {
    if !value.is_finite() {
        return Err(invalid("non-finite input"));
    }
    if !(0.0..=1.0).contains(&value) {
        return Err(invalid("probability outside [0, 1]"));
    }
    Ok(())
}

pub(crate) fn positive_k(k: usize) -> Result<()> {
    if k == 0 {
        return Err(invalid("k must be >= 1"));
    }
    Ok(())
}

pub(crate) fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

/// 1-based midranks. Ties share the mean rank. Sort is stable.
pub(crate) fn midranks(values: &[f64]) -> Vec<f64> {
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|&left, &right| values[left].partial_cmp(&values[right]).unwrap().then(left.cmp(&right)));
    let mut ranks = vec![0.0; values.len()];
    let mut start = 0;
    while start < order.len() {
        let mut stop = start + 1;
        while stop < order.len() && values[order[stop]] == values[order[start]] {
            stop += 1;
        }
        let rank = (start + 1 + stop) as f64 / 2.0;
        for slot in &order[start..stop] {
            ranks[*slot] = rank;
        }
        start = stop;
    }
    ranks
}

pub(crate) fn argmax(row: &[f64]) -> usize {
    row.iter()
        .enumerate()
        .skip(1)
        .fold(0, |best, (index, value)| if *value > row[best] { index } else { best })
}
