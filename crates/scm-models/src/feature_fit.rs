use crate::error::{Error, invalid};
use crate::features::Pipeline;
use crate::tensors::Tensor;
use safetensors::Dtype;
use scm_core::FeatureOp;
use std::collections::HashMap;

pub(crate) fn check_matrix(x: &[f64], d: usize) -> Result<(), Error> {
    if d == 0 || x.is_empty() || x.len() % d != 0 {
        return Err(invalid("feature matrix must have shape [n, d] with n and d >= 1"));
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(invalid("feature matrix contains NaN or infinity"));
    }
    Ok(())
}

impl Pipeline {
    /// Fit a feature chain on the training matrix, retaining float64 state.
    pub fn fit(ops: &[FeatureOp], x: &[f64], mut d: usize) -> Result<Self, Error> {
        check_matrix(x, d)?;
        let mut current = x.to_vec();
        let mut fitted = Self::build(&[], HashMap::new());
        for (index, op) in ops.iter().enumerate() {
            let step = fit_step(op, index, &current, d)?;
            (current, d) = step.apply_raw(&current, d)?;
            fitted.ops.extend(step.ops);
            fitted.map.extend(step.map);
        }
        Ok(fitted)
    }
}

fn fit_step(op: &FeatureOp, index: usize, x: &[f64], d: usize) -> Result<Pipeline, Error> {
    let n = x.len() / d;
    let kind = op.op.as_str();
    let mut tensors = HashMap::new();
    let mut names = HashMap::new();
    let mut put = |key, dtype, shape, data| {
        let name = format!("{kind}.{index}.{key}");
        names.insert(key, name.clone());
        tensors.insert(name, Tensor { dtype, shape, data });
    };
    match kind {
        "l2" | "l2_normalize" | "pair_abs_diff_product_cosine" => {}
        "select" | "zscore" | "pca" => {
            let mut mean = vec![0.0; d];
            for row in x.chunks_exact(d) {
                for (sum, value) in mean.iter_mut().zip(row) {
                    *sum += value;
                }
            }
            mean.iter_mut().for_each(|v| *v /= n as f64);
            let centered: Vec<_> = x
                .chunks_exact(d)
                .flat_map(|row| row.iter().zip(&mean).map(|(a, b)| a - b))
                .collect();
            if kind == "select" {
                let k = width(op, d)?;
                let var = variance(&centered, d);
                let mut cols: Vec<_> = (0..d).collect();
                cols.sort_by(|&a, &b| var[b].total_cmp(&var[a]));
                cols.truncate(k);
                cols.sort_unstable();
                let bytes = cols.into_iter().flat_map(|c| (c as i64).to_le_bytes()).collect();
                put("columns".into(), Dtype::I64, vec![k], bytes);
            } else {
                let mut floats = |key: &str, shape, values: &[f64]| {
                    put(key.into(), Dtype::F64, shape, values.iter().flat_map(|v| v.to_le_bytes()).collect());
                };
                floats("mean", vec![d], &mean);
                if kind == "zscore" {
                    let scale: Vec<_> = variance(&centered, d)
                        .into_iter()
                        .map(|v| if v == 0.0 { 1.0 } else { (v / n as f64).sqrt() })
                        .collect();
                    floats("scale", vec![d], &scale);
                } else {
                    let k = width(op, n.min(d))?;
                    let (components, singular_sq) = pca(&centered, d, k)?;
                    floats("components", vec![k, d], &components);
                    if op.whiten == Some(true) {
                        let explained: Vec<_> = singular_sq.iter().map(|v| v / n.saturating_sub(1).max(1) as f64).collect();
                        if explained.iter().any(|&v| v < 1e-8) {
                            return Err(invalid(
                                "whitening rejects explained variance below 1e-8; reduce k to the numerical rank",
                            ));
                        }
                        let scale: Vec<_> = explained.into_iter().map(f64::sqrt).collect();
                        floats("scale", vec![k], &scale);
                    }
                }
            }
        }
        _ => return Err(invalid(format!("unknown feature op {}", python_repr(kind)))),
    }
    let mut packed = op.clone();
    if !names.is_empty() {
        packed.tensors = Some(names);
    }
    Ok(Pipeline::build(&[packed], tensors))
}

fn python_repr(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') { '"' } else { '\'' };
    let mut result = String::from(quote);
    for ch in text.chars() {
        match ch {
            '\n' => result.push_str(r"\n"),
            '\r' => result.push_str(r"\r"),
            '\t' => result.push_str(r"\t"),
            ch if ch == quote || ch == '\\' => {
                result.push('\\');
                result.push(ch);
            }
            ch if ch.is_control() => result.push_str(&format!("\\x{:02x}", ch as u32)),
            ch => result.push(ch),
        }
    }
    result.push(quote);
    result
}

fn width(op: &FeatureOp, limit: usize) -> Result<usize, Error> {
    op.n_components
        .and_then(|k| usize::try_from(k).ok())
        .filter(|&k| (1..=limit).contains(&k))
        .ok_or_else(|| invalid(format!("{} n_components must be an int in 1..{limit}", op.op)))
}

fn variance(x: &[f64], d: usize) -> Vec<f64> {
    let mut squares = vec![0.0; d];
    for row in x.chunks_exact(d) {
        for (sum, v) in squares.iter_mut().zip(row) {
            *sum += v * v;
        }
    }
    squares
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn pca(x: &[f64], d: usize, k: usize) -> Result<(Vec<f64>, Vec<f64>), Error> {
    let n = x.len() / d;
    let m = n.min(d);
    let mut gram = vec![0.0; m * m];
    if n >= d {
        for row in x.chunks_exact(d) {
            for (i, (upper, &left)) in gram.chunks_exact_mut(d).zip(row).enumerate() {
                for (entry, &right) in upper[i..].iter_mut().zip(&row[i..]) {
                    *entry += left * right;
                }
            }
        }
    } else {
        for (i, (upper, row)) in gram.chunks_exact_mut(n).zip(x.chunks_exact(d)).enumerate() {
            for (entry, other) in upper[i..].iter_mut().zip(x.chunks_exact(d).skip(i)) {
                *entry = dot(row, other);
            }
        }
    }
    // Normalize the Gram matrix before taking norms and forming shifts.
    let scale = gram.chunks_exact(m).enumerate().map(|(i, row)| row[i]).fold(0.0, f64::max);
    if !scale.is_finite() || gram.iter().any(|v| !v.is_finite()) {
        return Err(invalid("PCA eigensolver did not converge"));
    }
    if scale > 0.0 {
        gram.iter_mut().for_each(|v| *v /= scale);
    }

    let (mut values, mut off_diagonal) = tridiagonalize(&mut gram, m);
    let mut vectors = vec![0.0; m * m];
    for (i, row) in vectors.chunks_exact_mut(m).enumerate() {
        row[i] = 1.0;
    }
    implicit_ql(&mut values, &mut off_diagonal, &mut vectors)?;
    values.iter_mut().for_each(|v| *v = v.max(0.0));
    let mut order: Vec<_> = (0..m).collect();
    order.sort_unstable_by(|&a, &b| values[b].total_cmp(&values[a]).then(a.cmp(&b)));
    // Below this relative eigenvalue threshold, X^T u / s can amplify
    // roundoff into a spurious direction. Complete the right basis instead.
    let tolerance = values[order[0]] * f64::EPSILON * m as f64;
    let mut components = Vec::with_capacity(k * d);
    let mut kept = Vec::with_capacity(k);
    let mut basis_axis = 0;
    for col in order.into_iter().take(k) {
        let singular_sq = values[col] * scale;
        let vector = &mut vectors[col * m..][..m];
        let mut right;
        let component = if n < d && values[col] <= tolerance {
            right = vec![0.0; d];
            // The right null-space basis is arbitrary. Use coordinate axes
            // in order and reorthogonalize against already selected vectors.
            loop {
                let Some(entry) = right.get_mut(basis_axis) else {
                    return Err(invalid("PCA eigensolver did not converge"));
                };
                *entry = 1.0;
                basis_axis += 1;
                for _ in 0..2 {
                    for previous in components.chunks_exact(d) {
                        let projection = dot(previous, &right);
                        for (r, p) in right.iter_mut().zip(previous) {
                            *r -= projection * p;
                        }
                    }
                }
                let norm = dot(&right, &right).sqrt();
                if norm > 1e-8 {
                    right.iter_mut().for_each(|v| *v /= norm);
                    break;
                }
                right.fill(0.0);
            }
            &mut right[..]
        } else {
            // Reflectors were applied from the outside in during reduction.
            // Apply their product in reverse order to the chosen eigenvector.
            for (i, row) in gram.chunks_exact(m).enumerate().rev() {
                let reflector = &row[i + 1..];
                let tail = &mut vector[i + 1..];
                let projection = 2.0 * dot(reflector, tail);
                for (v, h) in tail.iter_mut().zip(reflector) {
                    *v -= projection * h;
                }
            }
            if n < d {
                right = vec![0.0; d];
                let singular = singular_sq.sqrt();
                for (row, &u) in x.chunks_exact(d).zip(vector.iter()) {
                    let weight = u / singular;
                    for (v, &entry) in right.iter_mut().zip(row) {
                        *v += entry * weight;
                    }
                }
                &mut right[..]
            } else {
                vector
            }
        };
        let peak = component.iter().copied().map(f64::abs).fold(0.0, f64::max);
        let flip = component
            .iter()
            .find(|v| v.abs() >= peak - 1e-8 * peak.max(1.0))
            .is_some_and(|&v| v < 0.0);
        components.extend(component.iter().map(|&v| if flip { -v } else { v }));
        kept.push(singular_sq);
    }
    Ok((components, kept))
}

/// Reduce the upper triangle to tridiagonal form with Householder reflectors.
/// Each finished row stores its reflector for back-transforming eigenvectors.
fn tridiagonalize(gram: &mut [f64], m: usize) -> (Vec<f64>, Vec<f64>) {
    let mut diagonal = vec![0.0; m];
    let mut off_diagonal = vec![0.0; m];
    let mut work = vec![0.0; m];
    for i in 0..m {
        let (row, trailing) = gram[i * m..].split_at_mut(m);
        diagonal[i] = row[i];
        let h = &mut row[i + 1..];
        let Some(&first) = h.first() else { break };
        let norm = dot(h, h).sqrt();
        if norm == 0.0 {
            h.fill(0.0);
            continue;
        }
        let beta = -norm.copysign(first);
        off_diagonal[i] = beta;
        h[0] -= beta;
        let norm = dot(h, h).sqrt();
        h.iter_mut().for_each(|v| *v /= norm);

        // For H = I - 2 h h^T, H A H = A - h w^T - w h^T.
        // Accumulate A h from the stored upper triangle.
        let w = &mut work[..h.len()];
        w.fill(0.0);
        for (j, next) in trailing.chunks_exact(m).enumerate() {
            let upper = &next[i + 1 + j..];
            w[j] += dot(upper, &h[j..]);
            for (entry, &a) in w[j + 1..].iter_mut().zip(&upper[1..]) {
                *entry += a * h[j];
            }
        }
        let correction = dot(h, w);
        for (entry, &v) in w.iter_mut().zip(h.iter()) {
            *entry = 2.0 * (*entry - correction * v);
        }
        for (j, next) in trailing.chunks_exact_mut(m).enumerate() {
            for ((entry, &hv), &wv) in next[i + 1 + j..].iter_mut().zip(&h[j..]).zip(&w[j..]) {
                *entry -= h[j] * wv + w[j] * hv;
            }
        }
    }
    (diagonal, off_diagonal)
}

/// Implicit QL with Wilkinson shifts on a symmetric tridiagonal matrix.
/// Eigenvectors are stored in rows so each Givens rotation streams two slices.
fn implicit_ql(diagonal: &mut [f64], off: &mut [f64], vectors: &mut [f64]) -> Result<(), Error> {
    let m = diagonal.len();
    for l in 0..m {
        let mut converged = false;
        'iterations: for iteration in 0..=60 {
            let mut end = l;
            while end + 1 < m && off[end].abs() > f64::EPSILON * (diagonal[end].abs() + diagonal[end + 1].abs()) {
                end += 1;
            }
            if end == l {
                converged = true;
                break;
            }
            if iteration == 60 {
                break;
            }
            let ratio = (diagonal[l + 1] - diagonal[l]) / (2.0 * off[l]);
            let shift = off[l] / (ratio + ratio.hypot(1.0).copysign(ratio));
            let mut g = diagonal[end] - diagonal[l] + shift;
            let (mut sine, mut cosine, mut correction) = (1.0, 1.0, 0.0);
            for i in (l..end).rev() {
                let f = sine * off[i];
                let b = cosine * off[i];
                let norm = f.hypot(g);
                off[i + 1] = norm;
                if norm == 0.0 {
                    diagonal[i + 1] -= correction;
                    off[end] = 0.0;
                    continue 'iterations;
                }
                (sine, cosine) = (f / norm, g / norm);
                g = diagonal[i + 1] - correction;
                let step = (diagonal[i] - g) * sine + 2.0 * cosine * b;
                correction = sine * step;
                diagonal[i + 1] = g + correction;
                g = cosine * step - b;
                let (left, right) = vectors[i * m..][..2 * m].split_at_mut(m);
                for (a, b) in left.iter_mut().zip(right) {
                    (*a, *b) = (cosine * *a - sine * *b, sine * *a + cosine * *b);
                }
            }
            diagonal[l] -= correction;
            off[l] = g;
            // Keep the boundary of the active block deflated.
            off[end] = 0.0;
        }
        if !converged || !diagonal[l].is_finite() {
            return Err(invalid("PCA eigensolver did not converge"));
        }
    }
    Ok(())
}
