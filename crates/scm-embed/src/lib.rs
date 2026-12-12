//! Embedding geometry for SCM: pooling, scaling, PCA, prototypes, fusion, and cosine search.
//!
//! Reductions accumulate in `f64` and cast back to `f32` once. Pool, L2, z-score, PCA,
//! class means, stratified means, fusion, and cosine reject non-finite input. Token layout
//! follows decision D43.
//!
//! # Token layout
//!
//! Index `0` is the CLS token, `1..1+n_register` are register tokens, and the rest are content
//! tokens (patches or text tokens). Ranks are `[tokens, dim]` or `[batch..., tokens, dim]`.
//! Pass views through [`.into_dyn()`](ndarray::ArrayBase::into_dyn).
//!
//! * [`PoolKind::Cls`] — token 0. Never masked. The register count is ignored.
//! * [`PoolKind::Mean`] — masked mean over CLS plus content, registers excluded. A missing
//!   mask is all ones. A zero total weight yields zeros, including a CLS-only row whose
//!   CLS is masked out.
//! * [`PoolKind::ClsMean`] — `concat(cls, gap)` (`2 * dim`). The second half is the content
//!   mean, not [`PoolKind::Mean`]. Zero content tokens
//!   (`n_tokens - 1 - n_register == 0`) return [`Error::InvalidInput`].
//! * [`PoolKind::Gap`] — masked mean of content tokens only. The same empty-content error
//!   as [`PoolKind::ClsMean`]. A non-empty span whose mask sums to zero is still zeros.
//! * [`PoolKind::Last4Concat`] — concatenation of the final-layernormed CLS from each of
//!   the last four layers (see that variant). Rank 3 is `[4, tokens, dim]`; a higher rank
//!   is `[batch..., 4, tokens, dim]`. The mask is rejected and `n_register` is ignored.
//!   `last4_mean` is not a contract pooling. `pooler` needs learned weights and is not a
//!   token reduction.
//!
//! # PCA
//!
//! [`pca_fit`] centers the rows and eigendecomposes the sample covariance
//! `(X - mean)ᵀ (X - mean) / (n - 1)` (the `n == 1` scatter is left at zero, so the divisor
//! is not applied). That matches scikit-learn's `explained_variance_`. Each retained
//! eigenvector is signed so its maximum-absolute coordinate is positive; the smallest index
//! wins a tie. [`pca_transform`] does not whiten. [`pca_transform_whiten`] rejects a component
//! whose explained variance is below [`WHITEN_MIN_VARIANCE`] (`1e-8`). An absolute floor of
//! `1e-12` would amplify that direction by about `1e6`; callers reduce `k` to the numerical
//! rank instead.
//!
//! # Prototypes and search
//!
//! [`class_means`] is the member average of each label. [`stratified_means`] gives every
//! stratum inside a label equal weight (the mean of that label's per-stratum means). Labels
//! are sorted ascending. [`fuse_concat`] concatenates per-encoder blocks on the feature axis,
//! in the order given. Cosine of a zero vector is 0. [`topk`] sorts by score descending,
//! treats NaN as negative infinity, canonicalizes `-0.0` to `+0.0`, and breaks ties with
//! the smaller column index.

use ndarray::{Array1, Array2, ArrayD, ArrayView, ArrayView1, ArrayView2, IxDyn};
use scm_core::{Error, Result};

/// How [`pool`] collapses a token axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolKind {
    /// First token. Never masked.
    Cls,
    /// Masked mean over CLS plus content, registers excluded.
    Mean,
    /// CLS concatenated with [`PoolKind::Gap`] (`2 * dim`).
    ///
    /// Decision D43: despite the name, the second half is the content-token mean.
    /// CLS and registers are excluded from that mean. Zero content tokens
    /// (`n_tokens - 1 <= n_register`) return [`Error::InvalidInput`] with the message
    /// `gap pooling requires at least one content token`.
    ClsMean,
    /// Masked mean over content tokens only.
    ///
    /// Zero content tokens use the same [`Error::InvalidInput`] as [`PoolKind::ClsMean`].
    /// A non-empty content span with zero mask weight is zeros.
    Gap,
    /// Concatenation of the final-layernormed CLS token from each of the last four layers.
    ///
    /// `last4` expects each layer's hidden state after the model's final layer norm, as in
    /// DINOv2 `get_intermediate_layers(norm=True)`. Raw Hugging Face `hidden_states[-1]` is
    /// not normed. This is the contract name `last4` (decision D43): CLS tokens only,
    /// dimension `4 * dim`. `last4_mean` is not a contract pooling and
    /// [`PoolKind::from_name`] does not accept it. The DINOv2 linear-probe variant that
    /// also appends average-pooled patch tokens is not this op; that would need a new
    /// pooling name.
    Last4Concat,
}

impl TryFrom<scm_core::Pooling> for PoolKind {
    type Error = Error;

    /// Map a contract pooling name onto a token reduction.
    ///
    /// `pooler` has no token-only form and returns [`Error::InvalidInput`].
    fn try_from(pooling: scm_core::Pooling) -> Result<Self> {
        match pooling {
            scm_core::Pooling::Cls => Ok(Self::Cls),
            scm_core::Pooling::Mean => Ok(Self::Mean),
            scm_core::Pooling::ClsMean => Ok(Self::ClsMean),
            scm_core::Pooling::Gap => Ok(Self::Gap),
            scm_core::Pooling::Last4 => Ok(Self::Last4Concat),
            scm_core::Pooling::PatchGrid => Err(Error::NotImplemented(
                "patch_grid pooling is not implemented yet".into(),
            )),
            scm_core::Pooling::Pooler => Err(invalid(
                "pooler needs learned weights and is not a token reduction",
            )),
        }
    }
}

impl PoolKind {
    /// Parse a contract pooling name: `cls`, `mean`, `cls+mean`, `gap`, or `last4`.
    ///
    /// `last4_concat` is accepted as an alias of `last4`. `last4_mean` and `pooler` are
    /// rejected; there is no fallback to mean.
    pub fn from_name(name: &str) -> Result<Self> {
        match name {
            "cls" => Ok(Self::Cls),
            "mean" => Ok(Self::Mean),
            "cls+mean" => Ok(Self::ClsMean),
            "gap" => Ok(Self::Gap),
            "last4" | "last4_concat" => Ok(Self::Last4Concat),
            _ => Err(invalid(format!("unknown pooling kind {name}"))),
        }
    }
}

/// Pool token states. See the crate docs for layout, masks, and `last4`.
pub fn pool(
    tokens: ArrayView<f32, IxDyn>,
    kind: PoolKind,
    n_register: usize,
    mask: Option<ArrayView<f32, IxDyn>>,
) -> Result<ArrayD<f32>> {
    let tokens = tokens.as_standard_layout();
    match mask {
        Some(mask) => {
            let mask = mask.as_standard_layout();
            pool_layout(tokens.view(), Some(mask.view()), kind, n_register)
        }
        None => pool_layout(tokens.view(), None, kind, n_register),
    }
}

fn pool_layout(
    tokens: ArrayView<f32, IxDyn>,
    mask: Option<ArrayView<f32, IxDyn>>,
    kind: PoolKind,
    n_register: usize,
) -> Result<ArrayD<f32>> {
    let shape = tokens.shape().to_vec();
    let data = tokens
        .as_slice()
        .ok_or_else(|| invalid("token array is not contiguous"))?;
    ensure_finite(data, "token values")?;
    let last4 = kind == PoolKind::Last4Concat;
    if last4 {
        if mask.is_some() {
            return Err(invalid("last4 pooling does not take an attention mask"));
        }
        return pool_last4(&shape, data);
    }
    if shape.len() < 2 {
        return Err(invalid(
            "pool expects [tokens, dim] or [batch..., tokens, dim]",
        ));
    }
    let dim = *shape.last().expect("rank checked");
    let n_tokens = shape[shape.len() - 2];
    if n_tokens == 0 || dim == 0 {
        return Err(invalid("token and feature axes must be non-empty"));
    }
    if kind != PoolKind::Cls && n_register >= n_tokens {
        return Err(invalid("n_register must be smaller than the token count"));
    }
    let batch_shape = shape[..shape.len() - 2].to_vec();
    let batch = product(&batch_shape)?;
    let mask_owned = match mask {
        None => None,
        Some(mask) => {
            let mut expect = batch_shape.clone();
            expect.push(n_tokens);
            if mask.shape() != expect.as_slice() {
                return Err(invalid("attention mask shape must match the token axes"));
            }
            let flat: Vec<f32> = mask.iter().copied().collect();
            if flat.iter().any(|w| !w.is_finite() || *w < 0.0) {
                return Err(invalid("attention mask weights must be finite and >= 0"));
            }
            Some(flat)
        }
    };
    let mask_data = mask_owned.as_deref();
    // Same predicate as `python/scm/encoders/pooling.py` `_require_content`.
    // After `n_register < n_tokens`, `n_tokens - 1 <= n_register` is
    // `n_tokens - 1 - n_register == 0`: CLS and registers fill the row.
    // Checked after the mask so a bad mask still wins, matching Python.
    if matches!(kind, PoolKind::Gap | PoolKind::ClsMean) && n_tokens - 1 <= n_register {
        return Err(invalid("gap pooling requires at least one content token"));
    }
    let out_dim = match kind {
        PoolKind::ClsMean => dim * 2,
        _ => dim,
    };
    let mut out = vec![0.0f32; batch * out_dim];
    for b in 0..batch {
        let base = b * n_tokens * dim;
        let seq = &data[base..base + n_tokens * dim];
        let row_mask = mask_data.map(|flat| &flat[b * n_tokens..(b + 1) * n_tokens]);
        let cls = &seq[..dim];
        match kind {
            PoolKind::Cls => out[b * out_dim..b * out_dim + dim].copy_from_slice(cls),
            PoolKind::Mean => {
                // Zero weight (CLS and content both masked, or absent) stays zeros.
                let mean = masked_mean(seq, dim, 0, n_tokens, n_register, row_mask);
                out[b * out_dim..b * out_dim + dim].copy_from_slice(&mean);
            }
            PoolKind::ClsMean => {
                // Empty content span already returned Err. A zero mask on the
                // remaining content tokens is zeros, matching Python `_reduce`.
                let gap = masked_mean(seq, dim, 1 + n_register, n_tokens, 0, row_mask);
                out[b * out_dim..b * out_dim + dim].copy_from_slice(cls);
                out[b * out_dim + dim..(b + 1) * out_dim].copy_from_slice(&gap);
            }
            PoolKind::Gap => {
                let mean = masked_mean(seq, dim, 1 + n_register, n_tokens, 0, row_mask);
                out[b * out_dim..b * out_dim + dim].copy_from_slice(&mean);
            }
            PoolKind::Last4Concat => unreachable!("handled above"),
        }
    }
    finish(&batch_shape, out_dim, out)
}

fn pool_last4(shape: &[usize], data: &[f32]) -> Result<ArrayD<f32>> {
    if shape.len() < 3 {
        return Err(invalid(
            "last4 expects [4, tokens, dim] or [batch..., 4, tokens, dim]",
        ));
    }
    let dim = *shape.last().expect("rank checked");
    let n_tokens = shape[shape.len() - 2];
    let layers = shape[shape.len() - 3];
    if layers != 4 || n_tokens == 0 || dim == 0 {
        return Err(invalid("last4 requires 4 non-empty hidden layers"));
    }
    let batch_shape = shape[..shape.len() - 3].to_vec();
    let batch = product(&batch_shape)?;
    let out_dim = dim * 4;
    let mut out = vec![0.0f32; batch * out_dim];
    for b in 0..batch {
        let base = b * 4 * n_tokens * dim;
        for layer in 0..4 {
            let cls = &data[base + layer * n_tokens * dim..base + layer * n_tokens * dim + dim];
            let dst = b * out_dim + layer * dim;
            out[dst..dst + dim].copy_from_slice(cls);
        }
    }
    finish(&batch_shape, out_dim, out)
}

/// Mask-weighted mean of `seq[start..end]`, skipping register indices `1..1+n_register`.
///
/// A zero total weight returns zeros. That is the whole behavior of this helper:
///
/// * [`PoolKind::Mean`] calls it over CLS plus content. An all-masked row, including a
///   CLS-only row whose single token is masked, is defined to be zeros (sentence-transformers).
///   There is no other caller that should turn that into an error.
/// * [`PoolKind::Gap`] and [`PoolKind::ClsMean`] reject an empty content span
///   (`start >= end`, i.e. `n_tokens - 1 - n_register == 0`) in [`pool_layout`] before
///   calling this. A non-empty span whose mask sums to zero still returns zeros, matching
///   Python `_reduce`. Do not treat that zero as a missing-content error.
fn masked_mean(
    seq: &[f32],
    dim: usize,
    start: usize,
    end: usize,
    n_register: usize,
    mask: Option<&[f32]>,
) -> Vec<f32> {
    let mut acc = vec![0.0f64; dim];
    let mut weight = 0.0f64;
    for token in start..end {
        if (1..1 + n_register).contains(&token) {
            continue;
        }
        let w = mask.map_or(1.0, |row| f64::from(row[token]));
        if w == 0.0 {
            continue;
        }
        weight += w;
        let row = &seq[token * dim..(token + 1) * dim];
        for (slot, &value) in acc.iter_mut().zip(row) {
            *slot += w * f64::from(value);
        }
    }
    if weight == 0.0 {
        return vec![0.0; dim];
    }
    acc.into_iter().map(|slot| (slot / weight) as f32).collect()
}

/// Divide each row by its L2 norm. A zero row stays zero.
pub fn l2_normalize(vectors: ArrayView2<f32>) -> Result<Array2<f32>> {
    l2_normalize_with_floor(vectors, 0.0)
}

/// Divide each row by its L2 norm or the given minimum divisor.
pub fn l2_normalize_with_floor(vectors: ArrayView2<f32>, floor: f64) -> Result<Array2<f32>> {
    ensure_finite_iter(vectors.iter(), "l2 input")?;
    let (n, d) = vectors.dim();
    let mut out = Vec::with_capacity(n * d);
    for row in vectors.rows() {
        let norm = l2(row).max(floor);
        if norm == 0.0 {
            out.extend(std::iter::repeat_n(0.0, d));
        } else {
            out.extend(row.iter().map(|&value| (f64::from(value) / norm) as f32));
        }
    }
    Ok(matrix(n, d, out))
}

/// Population per-feature mean and standard deviation.
///
/// A zero deviation is stored as scale `1` so apply does not divide by zero.
pub fn zscore_fit(vectors: &Array2<f32>) -> Result<(Array1<f32>, Array1<f32>)> {
    let (n, d) = vectors.dim();
    if n == 0 || d == 0 {
        return Err(invalid("zscore_fit requires a non-empty matrix"));
    }
    ensure_finite_iter(vectors.iter(), "z-score input")?;
    let mean64 = column_mean(vectors.view());
    let mut var = vec![0.0f64; d];
    for row in vectors.rows() {
        for (slot, (&value, &center)) in var.iter_mut().zip(row.iter().zip(&mean64)) {
            let diff = f64::from(value) - center;
            *slot += diff * diff;
        }
    }
    let count = n as f64;
    let mean = Array1::from_iter(mean64.iter().map(|&value| value as f32));
    let scale = Array1::from_iter(var.into_iter().map(|value| {
        let std = (value / count).sqrt();
        if std == 0.0 { 1.0 } else { std as f32 }
    }));
    Ok((mean, scale))
}

/// Apply a fitted z-score. Non-positive scales are treated as 1.
pub fn zscore_normalize(
    vectors: &Array2<f32>,
    mean: &Array1<f32>,
    scale: &Array1<f32>,
) -> Result<Array2<f32>> {
    let (n, d) = vectors.dim();
    if mean.len() != d || scale.len() != d {
        return Err(invalid(
            "z-score mean and scale must match the feature count",
        ));
    }
    ensure_finite_iter(vectors.iter(), "z-score input")?;
    ensure_finite_iter(mean.iter(), "z-score mean")?;
    ensure_finite_iter(scale.iter(), "z-score scale")?;
    let mut out = Vec::with_capacity(n * d);
    for row in vectors.rows() {
        for ((&value, &center), &std) in row.iter().zip(mean.iter()).zip(scale.iter()) {
            let denom = if std > 0.0 { f64::from(std) } else { 1.0 };
            out.push(((f64::from(value) - f64::from(center)) / denom) as f32);
        }
    }
    Ok(matrix(n, d, out))
}

/// Smallest explained variance [`pca_transform_whiten`] will divide by.
///
/// `1/sqrt(1e-12)` is about `1e6`, so a near-null component with an absolute `1e-12`
/// floor blows up. Variances below this cutoff are rejected and the caller drops
/// them by reducing `k` to the numerical rank. The parity fixtures sit well above it,
/// so their whitened output still matches `sklearn.decomposition.PCA(whiten=True)`.
pub const WHITEN_MIN_VARIANCE: f64 = 1e-8;

/// Fitted PCA: mean, components `[k, dim]`, and sample explained variance.
#[derive(Debug, Clone)]
pub struct PcaModel {
    /// Feature mean.
    pub mean: Array1<f32>,
    /// Eigenvectors as rows, largest explained variance first, sign-oriented.
    pub components: Array2<f32>,
    /// Sample variance of each component, `S^2 / (n - 1)`, clipped at 0.
    pub explained_variance: Array1<f32>,
}

/// Fit centered PCA. `n_components` is the number of retained eigenvectors.
pub fn pca_fit(vectors: ArrayView2<f32>, n_components: usize) -> Result<PcaModel> {
    let (n, d) = vectors.dim();
    if n == 0 || d == 0 || n_components == 0 || n_components > d {
        return Err(invalid(
            "pca_fit requires samples, features, and 1..=dim components",
        ));
    }
    ensure_finite_iter(vectors.iter(), "pca input")?;
    let mean64 = column_mean(vectors.view());
    let mut cov = vec![0.0f64; d * d];
    for row in vectors.rows() {
        let centered: Vec<f64> = row
            .iter()
            .zip(&mean64)
            .map(|(&value, &center)| f64::from(value) - center)
            .collect();
        for i in 0..d {
            for j in i..d {
                cov[i * d + j] += centered[i] * centered[j];
            }
        }
    }
    // Sample covariance. n == 1 has a zero scatter, so the divisor is unused.
    let denom = if n > 1 { (n - 1) as f64 } else { 1.0 };
    for i in 0..d {
        for j in i..d {
            let value = cov[i * d + j] / denom;
            cov[i * d + j] = value;
            cov[j * d + i] = value;
        }
    }
    let (evals, evecs) = jacobi_eigh(&cov, d);
    let (components, explained) = orient(&evals, &evecs, d, n_components);
    Ok(PcaModel {
        mean: Array1::from_iter(mean64.into_iter().map(|value| value as f32)),
        components: matrix(
            n_components,
            d,
            components.iter().map(|value| *value as f32).collect(),
        ),
        explained_variance: Array1::from_iter(explained.into_iter().map(|value| value as f32)),
    })
}

/// Project centered rows onto components. Does not whiten.
pub fn pca_transform(
    vectors: ArrayView2<f32>,
    mean: ArrayView1<f32>,
    components: ArrayView2<f32>,
) -> Result<Array2<f32>> {
    project(vectors, mean, components, None)
}

/// [`pca_transform`] divided by `sqrt(explained_variance)`.
///
/// Returns [`Error::InvalidInput`] when any retained variance is non-finite or below
/// [`WHITEN_MIN_VARIANCE`].
pub fn pca_transform_whiten(
    vectors: ArrayView2<f32>,
    mean: ArrayView1<f32>,
    components: ArrayView2<f32>,
    explained_variance: ArrayView1<f32>,
) -> Result<Array2<f32>> {
    if explained_variance.len() != components.nrows() {
        return Err(invalid(
            "pca explained variance count must match components",
        ));
    }
    let mut inv = Vec::with_capacity(explained_variance.len());
    for &value in explained_variance {
        let variance = f64::from(value);
        if !value.is_finite() || variance < WHITEN_MIN_VARIANCE {
            return Err(invalid(
                "whitening rejects explained variance below 1e-8; reduce k to the numerical rank",
            ));
        }
        inv.push(1.0 / variance.sqrt());
    }
    project(vectors, mean, components, Some(&inv))
}

/// One prototype per observed label, labels sorted ascending.
#[derive(Debug, Clone)]
pub struct Prototypes {
    /// Sorted unique labels that occurred in the input.
    pub labels: Vec<i32>,
    /// Matching mean vectors, shape `[labels, dim]`.
    pub means: Array2<f32>,
}

/// Mean embedding of each label.
pub fn class_means(vectors: &Array2<f32>, labels: &[i32]) -> Result<Prototypes> {
    if vectors.nrows() != labels.len() {
        return Err(invalid("class_means labels must match the row count"));
    }
    ensure_finite_iter(vectors.iter(), "class means input")?;
    accumulate(vectors, labels, None)
}

/// Equal-weight mean of per-stratum means inside each label.
///
/// A stratum that contains more rows does not outweigh a stratum with one row. Stratum ids
/// are sorted while the per-stratum means are averaged. This is the stratified prototype;
/// [`class_means`] is the ordinary (micro) average.
pub fn stratified_means(
    vectors: &Array2<f32>,
    labels: &[i32],
    strata: &[i32],
) -> Result<Prototypes> {
    if vectors.nrows() != labels.len() || labels.len() != strata.len() {
        return Err(invalid(
            "stratified_means labels and strata must match the row count",
        ));
    }
    ensure_finite_iter(vectors.iter(), "stratified means input")?;
    accumulate(vectors, labels, Some(strata))
}

/// Concatenate encoder blocks on the feature axis, preserving block order.
pub fn fuse_concat(blocks: &[ArrayView2<f32>]) -> Result<Array2<f32>> {
    if blocks.is_empty() {
        return Err(invalid("fuse_concat requires at least one block"));
    }
    let rows = blocks[0].nrows();
    if blocks.iter().any(|block| block.nrows() != rows) {
        return Err(invalid("fuse_concat blocks must share the row count"));
    }
    for block in blocks {
        ensure_finite_iter(block.iter(), "fusion input")?;
    }
    let dim: usize = blocks.iter().map(|block| block.ncols()).sum();
    let mut out = Vec::with_capacity(rows * dim);
    for row_index in 0..rows {
        for block in blocks {
            out.extend(block.row(row_index).iter().copied());
        }
    }
    Ok(matrix(rows, dim, out))
}

/// Pairwise cosine similarity, shape `[a.rows, b.rows]`. A zero vector scores 0.
pub fn cosine_similarity(a: &Array2<f32>, b: &Array2<f32>) -> Result<Array2<f32>> {
    if a.ncols() != b.ncols() {
        return Err(invalid("cosine inputs must share the feature count"));
    }
    ensure_finite_iter(a.iter(), "cosine input")?;
    ensure_finite_iter(b.iter(), "cosine input")?;
    let b_norms: Vec<f64> = b.rows().into_iter().map(l2).collect();
    let mut out = Vec::with_capacity(a.nrows() * b.nrows());
    for left in a.rows() {
        let left_norm = l2(left);
        for (right, &right_norm) in b.rows().into_iter().zip(&b_norms) {
            if left_norm == 0.0 || right_norm == 0.0 {
                out.push(0.0);
            } else {
                out.push((dot(left, right) / (left_norm * right_norm)) as f32);
            }
        }
    }
    Ok(matrix(a.nrows(), b.nrows(), out))
}

/// Per-row top-k. Scores are ordered descending; equal scores keep the smaller index.
///
/// NaN ranks as negative infinity, so it sorts after every finite score, including `-inf`.
/// `-0.0` ranks as `+0.0`, so the two are a tie and the smaller index wins. `k` is clamped
/// to the column count, including `k == 0`. Returns `(indices, scores)`.
pub fn topk(scores: ArrayView2<f32>, k: usize) -> Result<(Array2<usize>, Array2<f32>)> {
    let (n, m) = scores.dim();
    let k = k.min(m);
    let mut indices = Vec::with_capacity(n * k);
    let mut values = Vec::with_capacity(n * k);
    for row in scores.rows() {
        let mut order: Vec<usize> = (0..m).collect();
        order.sort_by(|&i, &j| {
            rank_score(row[j])
                .total_cmp(&rank_score(row[i]))
                .then(i.cmp(&j))
        });
        for &index in order.iter().take(k) {
            indices.push(index);
            values.push(row[index]);
        }
    }
    Ok((matrix(n, k, indices), matrix(n, k, values)))
}

fn rank_score(value: f32) -> f32 {
    if value.is_nan() {
        f32::NEG_INFINITY
    } else if value == 0.0 {
        // total_cmp orders -0.0 before +0.0. Canonicalize so they tie.
        0.0
    } else {
        value
    }
}

fn accumulate(vectors: &Array2<f32>, labels: &[i32], strata: Option<&[i32]>) -> Result<Prototypes> {
    let d = vectors.ncols();
    let mut groups: std::collections::BTreeMap<
        i32,
        std::collections::BTreeMap<i32, (Vec<f64>, u64)>,
    > = std::collections::BTreeMap::new();
    for (row_index, row) in vectors.rows().into_iter().enumerate() {
        let stratum = strata.map_or(0, |ids| ids[row_index]);
        let slot = groups
            .entry(labels[row_index])
            .or_default()
            .entry(stratum)
            .or_insert_with(|| (vec![0.0; d], 0));
        slot.1 += 1;
        for (sum, &value) in slot.0.iter_mut().zip(row.iter()) {
            *sum += f64::from(value);
        }
    }
    let mut out_labels = Vec::with_capacity(groups.len());
    let mut means = Vec::with_capacity(groups.len() * d);
    for (label, strata_map) in groups {
        out_labels.push(label);
        let mut acc = vec![0.0f64; d];
        let strata_count = strata_map.len() as f64;
        for (sum, count) in strata_map.values() {
            let rows = *count as f64;
            for (slot, value) in acc.iter_mut().zip(sum) {
                *slot += value / rows;
            }
        }
        means.extend(acc.into_iter().map(|value| (value / strata_count) as f32));
    }
    let n_labels = out_labels.len();
    Ok(Prototypes {
        labels: out_labels,
        means: matrix(n_labels, d, means),
    })
}

fn project(
    vectors: ArrayView2<f32>,
    mean: ArrayView1<f32>,
    components: ArrayView2<f32>,
    inv_scale: Option<&[f64]>,
) -> Result<Array2<f32>> {
    let (n, d) = vectors.dim();
    if mean.len() != d || components.ncols() != d {
        return Err(invalid(
            "pca mean and components must match the feature count",
        ));
    }
    ensure_finite_iter(vectors.iter(), "pca input")?;
    ensure_finite_iter(mean.iter(), "pca mean")?;
    ensure_finite_iter(components.iter(), "pca components")?;
    let k = components.nrows();
    let mut out = vec![0.0f32; n * k];
    for (i, row) in vectors.rows().into_iter().enumerate() {
        for c in 0..k {
            let mut acc = 0.0f64;
            for (j, &value) in row.iter().enumerate() {
                acc += (f64::from(value) - f64::from(mean[j])) * f64::from(components[[c, j]]);
            }
            if let Some(scale) = inv_scale {
                acc *= scale[c];
            }
            out[i * k + c] = acc as f32;
        }
    }
    Ok(matrix(n, k, out))
}

/// Cyclic Jacobi. `vectors` is row-major; column `c` is eigenvector `c`.
fn jacobi_eigh(matrix_in: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = matrix_in.to_vec();
    let mut vectors = vec![0.0f64; n * n];
    for i in 0..n {
        vectors[i * n + i] = 1.0;
    }
    let tol = 1e-15;
    for _ in 0..64 {
        let mut off = 0.0;
        for p in 0..n {
            for q in (p + 1)..n {
                off += a[p * n + q].abs();
            }
        }
        if off <= tol {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                if apq.abs() <= tol {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;
                for r in 0..n {
                    if r == p || r == q {
                        continue;
                    }
                    let arp = a[r * n + p];
                    let arq = a[r * n + q];
                    let next_p = c * arp - s * arq;
                    let next_q = s * arp + c * arq;
                    a[r * n + p] = next_p;
                    a[p * n + r] = next_p;
                    a[r * n + q] = next_q;
                    a[q * n + r] = next_q;
                }
                for r in 0..n {
                    let vrp = vectors[r * n + p];
                    let vrq = vectors[r * n + q];
                    vectors[r * n + p] = c * vrp - s * vrq;
                    vectors[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
    }
    let evals = (0..n).map(|i| a[i * n + i]).collect();
    (evals, vectors)
}

fn orient(evals: &[f64], vectors: &[f64], n: usize, k: usize) -> (Vec<f64>, Vec<f64>) {
    let mut order: Vec<usize> = (0..n).collect();
    // NumPy `argsort` then reverse: higher eigenvalue first, higher original index on a tie.
    order.sort_by(|&i, &j| evals[j].total_cmp(&evals[i]).then(j.cmp(&i)));
    let mut components = vec![0.0f64; k * n];
    let mut kept = vec![0.0f64; k];
    for (out_i, &src) in order.iter().take(k).enumerate() {
        let mut pivot = 0;
        let mut best = -1.0;
        for row in 0..n {
            let magnitude = vectors[row * n + src].abs();
            if magnitude > best {
                best = magnitude;
                pivot = row;
            }
        }
        let sign = if vectors[pivot * n + src] < 0.0 {
            -1.0
        } else {
            1.0
        };
        for row in 0..n {
            components[out_i * n + row] = sign * vectors[row * n + src];
        }
        kept[out_i] = evals[src].max(0.0);
    }
    (components, kept)
}

fn column_mean(vectors: ArrayView2<f32>) -> Vec<f64> {
    let mut mean = vec![0.0f64; vectors.ncols()];
    for row in vectors.rows() {
        for (slot, &value) in mean.iter_mut().zip(row.iter()) {
            *slot += f64::from(value);
        }
    }
    let count = vectors.nrows() as f64;
    for slot in &mut mean {
        *slot /= count;
    }
    mean
}

fn l2(row: ArrayView1<f32>) -> f64 {
    dot(row, row).sqrt()
}

fn dot(left: ArrayView1<f32>, right: ArrayView1<f32>) -> f64 {
    left.iter()
        .zip(right.iter())
        .map(|(&lhs, &rhs)| f64::from(lhs) * f64::from(rhs))
        .sum()
}

fn finish(batch_shape: &[usize], out_dim: usize, data: Vec<f32>) -> Result<ArrayD<f32>> {
    let mut shape = batch_shape.to_vec();
    shape.push(out_dim);
    ArrayD::from_shape_vec(IxDyn(&shape), data).map_err(|err| invalid(err.to_string()))
}

fn matrix<T>(rows: usize, cols: usize, data: Vec<T>) -> Array2<T> {
    Array2::from_shape_vec((rows, cols), data).expect("row-major length matches shape")
}

fn product(dims: &[usize]) -> Result<usize> {
    dims.iter().try_fold(1usize, |acc, &dim| {
        acc.checked_mul(dim)
            .ok_or_else(|| invalid("shape product overflowed"))
    })
}

fn ensure_finite(data: &[f32], what: &str) -> Result<()> {
    ensure_finite_iter(data.iter(), what)
}

fn ensure_finite_iter<'a>(values: impl IntoIterator<Item = &'a f32>, what: &str) -> Result<()> {
    if values.into_iter().any(|value| !value.is_finite()) {
        return Err(invalid(format!("{what} must be finite")));
    }
    Ok(())
}

fn invalid(message: impl Into<String>) -> Error {
    Error::InvalidInput(message.into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array3, array};
    use scm_core::Pooling;

    fn tokens(rows: usize, cols: usize) -> ArrayD<f32> {
        Array2::ones((rows, cols)).into_dyn()
    }

    #[test]
    fn rejects_empty_inputs() {
        let empty = Array2::<f32>::zeros((0, 3)).into_dyn();
        assert!(pool(empty.view(), PoolKind::Cls, 0, None).is_err());
        assert!(pool(empty.view(), PoolKind::Mean, 0, None).is_err());
        assert!(zscore_fit(&Array2::<f32>::zeros((0, 3))).is_err());
        assert!(pca_fit(Array2::<f32>::zeros((0, 3)).view(), 1).is_err());
        assert!(fuse_concat(&[]).is_err());
    }

    #[test]
    fn rejects_register_count_and_bad_mask() {
        let seq = tokens(3, 2);
        assert!(pool(seq.view(), PoolKind::Mean, 3, None).is_err());
        assert!(pool(seq.view(), PoolKind::Cls, 3, None).is_ok());
        let batched = Array3::<f32>::ones((2, 4, 3)).into_dyn();
        let mask = Array2::<f32>::ones((2, 3)).into_dyn();
        assert!(pool(batched.view(), PoolKind::Mean, 0, Some(mask.view())).is_err());
    }

    #[test]
    fn rejects_non_finite_geometry_inputs() {
        let mut row = array![[1.0f32, 2.0], [3.0, 4.0]];
        row[[0, 1]] = f32::NAN;
        assert!(pool(row.clone().into_dyn().view(), PoolKind::Cls, 0, None).is_err());
        assert!(l2_normalize(row.view()).is_err());
        assert!(zscore_fit(&row).is_err());
        assert!(pca_fit(row.view(), 1).is_err());
        let inf = array![[1.0f32, f32::INFINITY]];
        assert!(pca_fit(inf.view(), 1).is_err());
    }

    #[test]
    fn pca_shape_errors_and_wide_samples() {
        let square = Array2::ones((4, 2));
        assert!(pca_fit(square.view(), 3).is_err());
        assert!(pca_fit(square.view(), 0).is_err());
        let wide = Array2::from_shape_fn((3, 5), |(i, j)| (i * 5 + j) as f32);
        let model = pca_fit(wide.view(), 2).unwrap();
        assert_eq!(model.components.shape(), &[2, 5]);
        assert_eq!(model.explained_variance.len(), 2);
        let single = array![[1.0f32, 2.0, 3.0]];
        let fitted = pca_fit(single.view(), 1).unwrap();
        assert_eq!(fitted.explained_variance[0], 0.0);
        assert!(
            pca_transform_whiten(
                single.view(),
                fitted.mean.view(),
                fitted.components.view(),
                fitted.explained_variance.view(),
            )
            .is_err()
        );
    }

    #[test]
    fn whitening_rejects_variance_that_would_blow_up() {
        let rank1 = array![[1.0f32, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]];
        let model = pca_fit(rank1.view(), 2).unwrap();
        assert!(model.explained_variance[1] < WHITEN_MIN_VARIANCE as f32);
        assert!(
            pca_transform_whiten(
                rank1.view(),
                model.mean.view(),
                model.components.view(),
                model.explained_variance.view(),
            )
            .is_err()
        );
        let eye = Array2::<f32>::eye(2);
        let mean = Array1::zeros(2);
        let blown = Array1::from_vec(vec![1.0f32, 1e-12]);
        assert!(pca_transform_whiten(rank1.view(), mean.view(), eye.view(), blown.view()).is_err());
        let kept = Array1::from_vec(vec![1.0f32, 1e-6]);
        let out = pca_transform_whiten(rank1.view(), mean.view(), eye.view(), kept.view()).unwrap();
        assert!(out.iter().copied().all(f32::is_finite));
        let multiplier = 1.0 / (1e-6f64).sqrt();
        assert!(multiplier < 1.0e4, "multiplier {multiplier}");
    }

    #[test]
    fn topk_is_total_and_clamps_width() {
        let scores = array![[0.2f32, 0.9, 0.1]];
        let (wide, _) = topk(scores.view(), 10).unwrap();
        assert_eq!(wide.shape(), &[1, 3]);
        let (empty, _) = topk(scores.view(), 0).unwrap();
        assert_eq!(empty.shape(), &[1, 0]);
        let nan_row = array![[1.0f32, f32::NAN, 1.0, -3.0]];
        let (indices, picked) = topk(nan_row.view(), 4).unwrap();
        assert_eq!(indices.row(0).to_vec(), vec![0, 2, 3, 1]);
        assert!(picked[[0, 3]].is_nan());
        let mut wide_nan = Array2::from_elem((1, 2000), 0.1f32);
        for column in (0..2000).step_by(5) {
            wide_nan[[0, column]] = f32::NAN;
        }
        let (_, values) = topk(wide_nan.view(), 10).unwrap();
        assert!(values.iter().copied().all(f32::is_finite));
        let neg_zero = array![[-0.0f32, 0.0]];
        let (indices, _) = topk(neg_zero.view(), 1).unwrap();
        assert_eq!(indices.row(0).to_vec(), vec![0]);
        let pos_zero = array![[0.0f32, -0.0]];
        let (indices, _) = topk(pos_zero.view(), 1).unwrap();
        assert_eq!(indices.row(0).to_vec(), vec![0]);
    }

    #[test]
    fn prototypes_fusion_and_cosine_reject_non_finite() {
        let mut rows = array![[1.0f32, 2.0], [3.0, 4.0]];
        rows[[1, 0]] = f32::NAN;
        assert!(class_means(&rows, &[0, 1]).is_err());
        assert!(stratified_means(&rows, &[0, 1], &[0, 0]).is_err());
        let right = array![[1.0f32], [f32::INFINITY]];
        assert!(fuse_concat(&[rows.view(), right.view()]).is_err());
        assert!(cosine_similarity(&rows, &array![[1.0f32, 0.0], [0.0, 1.0]]).is_err());
        let inf = array![[1.0f32, f32::INFINITY], [0.0, 1.0]];
        assert!(class_means(&inf, &[0, 0]).is_err());
        assert!(cosine_similarity(&array![[1.0f32, 0.0]], &inf).is_err());
    }

    #[test]
    fn pooling_names_follow_the_contract() {
        assert_eq!(
            PoolKind::try_from(Pooling::Last4).unwrap(),
            PoolKind::Last4Concat
        );
        assert_eq!(
            PoolKind::try_from(Pooling::ClsMean).unwrap(),
            PoolKind::ClsMean
        );
        assert!(PoolKind::try_from(Pooling::Pooler).is_err());
        assert!(PoolKind::from_name("last4_mean").is_err());
        assert!(PoolKind::from_name("pooler").is_err());
        assert_eq!(PoolKind::from_name("last4").unwrap(), PoolKind::Last4Concat);
        let seq = array![[1.0f32, 10.0], [100.0, 100.0], [3.0, 5.0]].into_dyn();
        let got = pool(seq.view(), PoolKind::ClsMean, 1, None).unwrap();
        assert_eq!(got.as_slice().unwrap(), &[1.0, 10.0, 3.0, 5.0]);
    }

    fn assert_content_error(err: Error) {
        match err {
            Error::InvalidInput(message) => {
                assert_eq!(message, "gap pooling requires at least one content token");
            }
            other => panic!("expected InvalidInput, got {other}"),
        }
    }

    #[test]
    fn gap_and_cls_mean_reject_zero_content_tokens() {
        let cls_only = array![[1.25f32, -0.5]].into_dyn();
        let batch = Array3::from_shape_vec((2, 1, 2), vec![1.25f32, -0.5, 3.5, -1.0])
            .unwrap()
            .into_dyn();
        let registers = Array2::from_shape_vec(
            (5, 2),
            vec![1.0f32, 2.0, 9.0, 9.0, 8.0, 8.0, 7.0, 7.0, 6.0, 5.0],
        )
        .unwrap()
        .into_dyn();
        for kind in [PoolKind::Gap, PoolKind::ClsMean] {
            assert_content_error(pool(cls_only.view(), kind, 0, None).unwrap_err());
            assert_content_error(pool(batch.view(), kind, 0, None).unwrap_err());
            assert_content_error(pool(registers.view(), kind, 4, None).unwrap_err());
        }
        // `n_register >= n_tokens` keeps its own message, even for gap.
        let wide = array![[1.0f32, 2.0], [3.0, 4.0]].into_dyn();
        let err = pool(wide.view(), PoolKind::Gap, 2, None).unwrap_err();
        assert_eq!(
            err.to_string(),
            "Invalid input: n_register must be smaller than the token count"
        );
        // A bad mask is reported before the empty-content error, matching Python.
        let bad_mask = array![-1.0f32].into_dyn();
        let err = pool(cls_only.view(), PoolKind::Gap, 0, Some(bad_mask.view())).unwrap_err();
        assert_eq!(
            err.to_string(),
            "Invalid input: attention mask weights must be finite and >= 0"
        );
        // mean of a CLS-only row is the CLS. Registers and no content is the same.
        let mean = pool(cls_only.view(), PoolKind::Mean, 0, None).unwrap();
        assert_eq!(mean.as_slice().unwrap(), &[1.25, -0.5]);
        let mean = pool(batch.view(), PoolKind::Mean, 0, None).unwrap();
        assert_eq!(mean.as_slice().unwrap(), &[1.25, -0.5, 3.5, -1.0]);
        let mean = pool(registers.view(), PoolKind::Mean, 4, None).unwrap();
        assert_eq!(mean.as_slice().unwrap(), &[1.0, 2.0]);
        // Masked CLS-only mean still succeeds: zero weight is zeros, not an error.
        let zero_mask = array![0.0f32].into_dyn();
        let mean = pool(cls_only.view(), PoolKind::Mean, 0, Some(zero_mask.view())).unwrap();
        assert_eq!(mean.as_slice().unwrap(), &[0.0, 0.0]);
        // gap with a real content token whose mask is zero stays zeros.
        let content = array![[1.0f32, 2.0], [3.0, 4.0]].into_dyn();
        let mask = array![1.0f32, 0.0].into_dyn();
        let gap = pool(content.view(), PoolKind::Gap, 0, Some(mask.view())).unwrap();
        assert_eq!(gap.as_slice().unwrap(), &[0.0, 0.0]);
        let both = pool(content.view(), PoolKind::ClsMean, 0, Some(mask.view())).unwrap();
        assert_eq!(both.as_slice().unwrap(), &[1.0, 2.0, 0.0, 0.0]);
    }
}
