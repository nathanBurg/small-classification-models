//! C-SVC trainer. OvO SMO follows libsvm WSS3 and `rho` with no shrinking.
//! `tol` defaults to `1e-3`. `Err` after [`SMO_ITERS`] steps or past [`KERNEL_CACHE_BYTES`]. Scale gamma is `1 / (n_features * X.var())`.
//! Epsilon-SVR reuses that SMO on libsvm's `2n` variables. `epsilon` defaults to `0.1`.
//! Ill-conditioned poly (a negative base and an odd degree) can move the artifact
//! about 1e-5 to 2e-4 from sklearn's f64 decision. The query is rounded to f32
//! before the kernel, the same cast as Python's artifact path. The f32 column cache stays.

use crate::error::{Error, invalid};
use crate::train::{self, ArtifactStamp, Sample, Trainer};
use scm_core::random::SplitMix64;
use std::collections::HashMap;
use std::path::Path;

/// SMO steps allowed for one binary pair.
pub const SMO_ITERS: usize = 100_000;
/// Select libsvm’s size-dependent iteration cap and return the current solution at the cap.
pub const LIBSVM_MAX_ITER: usize = usize::MAX;
/// f32 column cache for one OvO pair. sklearn's default `cache_size` is 200 MiB.
const KERNEL_CACHE_BYTES: usize = 200 << 20;
const TAU: f64 = 1e-12;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SvcGamma {
    Scale,
    Auto,
    Value(f64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SvcKernel {
    Rbf,
    Linear,
    Poly,
    Sigmoid,
}

impl SvcKernel {
    /// Kernel name in the sklearn grid and portable manifest.
    pub fn name(self) -> &'static str {
        match self {
            Self::Rbf => "rbf",
            Self::Linear => "linear",
            Self::Poly => "poly",
            Self::Sigmoid => "sigmoid",
        }
    }
}

pub struct SvcTrainer {
    pub c: f64,
    pub kernel: SvcKernel,
    pub gamma: SvcGamma,
    pub degree: i32,
    pub coef0: f64,
    pub tol: f64,
    pub max_iter: usize,
    /// Fit pairwise Platt probabilities using internal five-fold cross-validation.
    pub probability: bool,
}

impl Default for SvcTrainer {
    fn default() -> Self {
        Self {
            c: 1.0,
            kernel: SvcKernel::Rbf,
            gamma: SvcGamma::Scale,
            degree: 3,
            coef0: 0.0,
            tol: 1e-3,
            max_iter: SMO_ITERS,
            probability: false,
        }
    }
}

/// Libsvm layout. `support` is `[n_sv, width]`, `dual` is `[n_classes - 1, n_sv]`,
/// and `n_iter` counts SMO steps per pair `(i, j)` with `i < j`.
#[derive(Debug)]
pub struct SvcHead {
    pub support: Vec<f64>,
    pub dual: Vec<f64>,
    pub intercept: Vec<f64>,
    pub n_support: Vec<i32>,
    pub support_index: Vec<usize>,
    pub classes: Vec<String>,
    pub kernel: String,
    pub gamma: f64,
    pub degree: i32,
    pub coef0: f64,
    pub c: f64,
    pub width: usize,
    pub n_train: usize,
    pub train_accuracy: f64,
    pub train_macro_f1: f64,
    pub val_accuracy: Option<f64>,
    pub val_macro_f1: Option<f64>,
    pub n_val: Option<u32>,
    pub peak_bytes: usize,
    pub n_iter: Vec<u32>,
    pub prob_a: Option<Vec<f64>>,
    pub prob_b: Option<Vec<f64>>,
}

impl Trainer for SvcTrainer {
    type Head = SvcHead;

    fn fit(&self, sample: &Sample, seed: i64) -> Result<SvcHead, Error> {
        let (n, d, k) = train::check(sample, self.c)?;
        if !self.tol.is_finite() || self.tol <= 0.0 {
            return Err(invalid("tol must be a positive finite float"));
        }
        if self.degree < 0 || !self.coef0.is_finite() {
            return Err(invalid("degree must be non-negative and coef0 finite"));
        }
        let gamma = resolve_gamma(&sample.x, d, self.gamma)?;
        let mut groups = vec![Vec::new(); k];
        for (row, &label) in sample.y.iter().enumerate() {
            groups[label].push(row);
        }
        if groups.iter().any(Vec::is_empty) {
            return Err(invalid("training fold omits a class"));
        }
        let spec = Spec {
            kernel: self.kernel,
            gamma,
            degree: self.degree,
            coef0: self.coef0,
        };
        let mut fits = Vec::new();
        let mut rng = SplitMix64::new(seed as u64);
        let mut calibration = self.probability.then(|| (Vec::new(), Vec::new()));
        let mut peak_bytes = 0usize;
        for left in 0..k {
            for right in (left + 1)..k {
                let mut index = groups[left].clone();
                let n_pos = index.len();
                index.extend_from_slice(&groups[right]);
                peak_bytes = peak_bytes.max(cache_bytes(index.len(), "svc")?);
                let mut sub = Vec::with_capacity(index.len() * d);
                for &row in &index {
                    sub.extend_from_slice(&sample.x[row * d..(row + 1) * d]);
                }
                let mut signs = vec![1i8; n_pos];
                signs.resize(index.len(), -1);
                let linear = vec![-1.0; index.len()];
                let (alpha, rho, steps) = smo(&sub, d, &signs, &linear, self.c, self.tol, self.max_iter, &spec, "svc")?;
                if let Some((a, b)) = &mut calibration {
                    let (pair_a, pair_b) = self.calibrate_pair(&sub, d, &signs, &spec, &mut rng)?;
                    a.push(pair_a);
                    b.push(pair_b);
                }
                fits.push(Pair {
                    index,
                    alpha,
                    rho,
                    n_pos,
                    steps,
                });
            }
        }
        let mut live = vec![false; n];
        for pair in &fits {
            for (&row, coef) in pair.index.iter().zip(&pair.alpha) {
                if coef.abs() > 0.0 {
                    live[row] = true;
                }
            }
        }
        let mut support_index = Vec::new();
        let mut n_support = Vec::with_capacity(k);
        for group in &groups {
            let before = support_index.len();
            support_index.extend(group.iter().copied().filter(|row| live[*row]));
            n_support.push(i32::try_from(support_index.len() - before).unwrap_or(i32::MAX));
        }
        let n_sv = support_index.len();
        if n_sv == 0 {
            return Err(invalid("svc has no support vectors"));
        }
        let mut place = vec![0usize; n];
        for (pos, &row) in support_index.iter().enumerate() {
            place[row] = pos;
        }
        let mut support = Vec::with_capacity(n_sv * d);
        for &row in &support_index {
            support.extend_from_slice(&sample.x[row * d..(row + 1) * d]);
        }
        let mut dual = vec![0.0; (k - 1) * n_sv];
        let mut intercept = Vec::new();
        let mut n_iter = Vec::new();
        let mut pair_at = 0usize;
        for left in 0..k {
            for right in (left + 1)..k {
                let pair = &fits[pair_at];
                pair_at += 1;
                for (slot, &row) in pair.index.iter().enumerate() {
                    if live[row] {
                        let dest = if slot < pair.n_pos { right - 1 } else { left };
                        dual[dest * n_sv + place[row]] = pair.alpha[slot];
                    }
                }
                intercept.push(-pair.rho);
                n_iter.push(pair.steps);
            }
        }
        if k == 2 {
            for value in &mut dual {
                *value = -*value;
            }
            for value in &mut intercept {
                *value = -*value;
            }
        }
        let (prob_a, prob_b) = calibration.unzip();
        Ok(SvcHead {
            support,
            dual,
            intercept,
            n_support,
            support_index,
            classes: sample.classes.clone(),
            kernel: self.kernel.name().into(),
            gamma,
            degree: self.degree,
            coef0: self.coef0,
            c: self.c,
            width: d,
            n_train: n,
            train_accuracy: 0.0,
            train_macro_f1: 0.0,
            val_accuracy: None,
            val_macro_f1: None,
            n_val: None,
            peak_bytes,
            n_iter,
            prob_a,
            prob_b,
        })
    }
}

impl SvcTrainer {
    fn calibrate_pair(&self, x: &[f64], d: usize, signs: &[i8], spec: &Spec, rng: &mut SplitMix64) -> Result<(f64, f64), Error> {
        const FOLDS: usize = 5;
        let n = signs.len();
        let mut permutation: Vec<_> = (0..n).collect();
        rng.shuffle(&mut permutation);
        let mut decisions = vec![0.0; n];
        for fold in 0..FOLDS {
            let begin = fold * n / FOLDS;
            let end = (fold + 1) * n / FOLDS;
            if begin == end {
                continue;
            }
            let mut train: Vec<_> = permutation[..begin].iter().chain(&permutation[end..]).copied().collect();
            // Binary submodels group by class, keeping the shuffled order within each class.
            train.sort_by_key(|&row| -signs[row]);
            let train_signs: Vec<_> = train.iter().map(|&row| signs[row]).collect();
            if train_signs.first() == train_signs.last() {
                let score = f64::from(train_signs.first().copied().unwrap_or(0));
                for &row in &permutation[begin..end] {
                    decisions[row] = score;
                }
                continue;
            }
            let sub: Vec<_> = train.iter().flat_map(|&row| x[row * d..(row + 1) * d].iter().copied()).collect();
            let linear = vec![-1.0; train.len()];
            let (alpha, rho, _) = smo(&sub, d, &train_signs, &linear, self.c, self.tol, self.max_iter, spec, "svc")?;
            for &row in &permutation[begin..end] {
                let query = &x[row * d..(row + 1) * d];
                let mut score = -rho;
                for (support, &coef) in sub.chunks_exact(d).zip(&alpha).filter(|&(_, &coef)| coef != 0.0) {
                    score += coef * cross_kernel(query, support, spec);
                }
                decisions[row] = score;
            }
        }
        // Positive decisions favor the left class, even for binary SVC whose
        // exported public decision is flipped. probA_/probB_ keep this orientation.
        Ok(sigmoid_train(&decisions, signs))
    }
}

/// Libsvm's Newton fit with diagonal Hessian stabilization and Armijo backtracking.
fn sigmoid_train(decisions: &[f64], signs: &[i8]) -> (f64, f64) {
    let prior1 = signs.iter().filter(|&&sign| sign > 0).count() as f64;
    let prior0 = signs.len() as f64 - prior1;
    let targets: Vec<_> = signs
        .iter()
        .map(|&sign| {
            if sign > 0 {
                (prior1 + 1.0) / (prior1 + 2.0)
            } else {
                1.0 / (prior0 + 2.0)
            }
        })
        .collect();
    let loss = |a: f64, b: f64| {
        decisions
            .iter()
            .zip(&targets)
            .map(|(&decision, &target)| {
                let z = a * decision + b;
                let linear = if z >= 0.0 { target * z } else { (target - 1.0) * z };
                linear + (-z.abs()).exp().ln_1p()
            })
            .sum::<f64>()
    };
    let mut a = 0.0;
    let mut b = ((prior0 + 1.0) / (prior1 + 1.0)).ln();
    let mut value = loss(a, b);
    for _ in 0..100 {
        let (mut h11, mut h22, mut h21) = (1e-12, 1e-12, 0.0);
        let (mut g1, mut g2) = (0.0, 0.0);
        for (&decision, &target) in decisions.iter().zip(&targets) {
            let z = a * decision + b;
            let exp = (-z.abs()).exp();
            let small = exp / (1.0 + exp);
            let large = 1.0 / (1.0 + exp);
            let p = if z >= 0.0 { small } else { large };
            let curvature = small * large;
            h11 += decision * decision * curvature;
            h22 += curvature;
            h21 += decision * curvature;
            g1 += decision * (target - p);
            g2 += target - p;
        }
        if g1.abs() < 1e-5 && g2.abs() < 1e-5 {
            break;
        }
        let det = h11 * h22 - h21 * h21;
        let da = -(h22 * g1 - h21 * g2) / det;
        let db = -(-h21 * g1 + h11 * g2) / det;
        let slope = g1 * da + g2 * db;
        let mut step = 1.0;
        while step >= 1e-10 {
            let next_a = a + step * da;
            let next_b = b + step * db;
            let next_value = loss(next_a, next_b);
            if next_value < value + 1e-4 * step * slope {
                (a, b, value) = (next_a, next_b, next_value);
                break;
            }
            step *= 0.5;
        }
        if step < 1e-10 {
            break;
        }
    }
    (a, b)
}

type SvcPrediction = (Vec<i32>, Option<Vec<Vec<f64>>>);

impl SvcHead {
    /// Predict from the fitted head before rounding tensors for export.
    pub fn predict(&self, x: &[f64], width: usize) -> Result<Vec<i32>, Error> {
        self.classify(x, width, false).map(|(labels, _)| labels)
    }

    /// Predict labels and, when calibrated, class probabilities in class order.
    pub fn predict_with_probabilities(&self, x: &[f64], width: usize) -> Result<SvcPrediction, Error> {
        self.classify(x, width, true)
    }

    fn classify(&self, x: &[f64], width: usize, probabilities: bool) -> Result<SvcPrediction, Error> {
        if width == 0 || width != self.width || x.len() % width != 0 || self.support.len() % width != 0 {
            return Err(invalid("kernel prediction width mismatch"));
        }
        let n_sv = self.support.len() / width;
        let params = HashMap::from([
            ("kernel".into(), serde_json::json!(self.kernel)),
            ("gamma".into(), serde_json::json!(self.gamma)),
            ("degree".into(), serde_json::json!(self.degree)),
            ("coef0".into(), serde_json::json!(self.coef0)),
        ]);
        let kernel = crate::heads::gram(x, width, &self.support, n_sv, &params)?;
        let classes = self.classes.len();
        let n_support: Vec<_> = self.n_support.iter().map(|&n| i64::from(n)).collect();
        let (labels, decisions) = if classes == 2 {
            let scores = kernel_values(&kernel, n_sv, &self.dual, &self.intercept)?;
            let labels = scores.iter().map(|&score| i32::from(score > 0.0)).collect();
            let decisions = if probabilities && self.prob_a.is_some() {
                scores.into_iter().map(|score| vec![-score]).collect()
            } else {
                Vec::new()
            };
            (labels, decisions)
        } else {
            let decisions = crate::heads::ovo(
                &kernel,
                n_sv,
                &self.dual,
                classes.saturating_sub(1),
                &self.intercept,
                &n_support,
                classes,
            )?;
            let labels = decisions.iter().map(|row| crate::heads::votes(row, classes) as i32).collect();
            (labels, decisions)
        };
        let proba = match (&self.prob_a, &self.prob_b) {
            (Some(a), Some(b)) if probabilities => Some(crate::heads::svc_probabilities(a, b, &decisions, &n_support, classes)?),
            _ => None,
        };
        Ok((labels, proba))
    }
}

pub fn write_svc_artifact(dir: &Path, head: &SvcHead, stamp: &ArtifactStamp) -> Result<(), Error> {
    write_svc_sweep_artifact(dir, head, stamp, None, None, None)
}

/// Write a Svc sweep artifact with its fitted feature pipeline and task.
pub fn write_svc_sweep_artifact(
    dir: &Path,
    head: &SvcHead,
    stamp: &ArtifactStamp,
    features: Option<(&crate::Pipeline, usize)>,
    task: Option<&scm_core::TaskSpec>,
    pair_width: Option<usize>,
) -> Result<(), Error> {
    let mut params = HashMap::new();
    params.insert("C".into(), serde_json::json!(head.c));
    params.insert("kernel".into(), serde_json::json!(head.kernel));
    params.insert("gamma".into(), serde_json::json!(head.gamma));
    params.insert("degree".into(), serde_json::json!(head.degree));
    params.insert("coef0".into(), serde_json::json!(head.coef0));
    params.insert("classes".into(), train::class_values(&head.classes));
    let mut val = HashMap::new();
    if let (Some(accuracy), Some(f1)) = (head.val_accuracy, head.val_macro_f1) {
        val.insert("accuracy".into(), accuracy);
        val.insert("macro_f1".into(), f1);
    }
    let n_sv = head.support_index.len();
    let mut manifest = train::manifest(
        stamp,
        head.width,
        head.n_train as u32,
        head.n_val,
        "svc",
        "kernel_svm",
        false,
        &head.classes,
        params,
        val,
        "accuracy",
    );
    let mut tensors = vec![
        ("dual_coef", "F32", vec![head.classes.len() - 1, n_sv], le_f32(&head.dual)),
        ("intercept", "F32", vec![head.intercept.len()], le_f32(&head.intercept)),
        ("n_support", "I32", vec![head.n_support.len()], le_i32(&head.n_support)),
        ("support_vectors", "F32", vec![n_sv, head.width], le_f32(&head.support)),
    ];
    if let (Some(a), Some(b)) = (&head.prob_a, &head.prob_b) {
        tensors.push(("prob_a", "F32", vec![a.len()], le_f32(a)));
        tensors.push(("prob_b", "F32", vec![b.len()], le_f32(b)));
        manifest.head.kernel_svm_tensors = Some(scm_core::KernelSvmTensors {
            support_vectors: "support_vectors".into(),
            dual_coef: "dual_coef".into(),
            intercept: "intercept".into(),
            n_support: "n_support".into(),
            prob_a: Some("prob_a".into()),
            prob_b: Some("prob_b".into()),
        });
    }
    train::commit_sweep(dir, stamp, manifest, &tensors, features, task, pair_width)
}

/// Epsilon-insensitive kernel SVR. The seed is unused; call [`SvrTrainer::fit_reg`].
pub struct SvrTrainer {
    pub c: f64,
    pub epsilon: f64,
    pub kernel: SvcKernel,
    pub gamma: SvcGamma,
    pub degree: i32,
    pub coef0: f64,
    pub tol: f64,
    pub max_iter: usize,
}

impl Default for SvrTrainer {
    fn default() -> Self {
        Self {
            c: 1.0,
            epsilon: 0.1,
            kernel: SvcKernel::Rbf,
            gamma: SvcGamma::Scale,
            degree: 3,
            coef0: 0.0,
            tol: 1e-3,
            max_iter: SMO_ITERS,
        }
    }
}

/// `dual` is sklearn's one-row `dual_coef_`. `n_iter` is the `2n` SMO step count.
#[derive(Debug)]
pub struct SvrHead {
    pub support: Vec<f64>,
    pub dual: Vec<f64>,
    pub intercept: Vec<f64>,
    pub n_support: Vec<i32>,
    pub support_index: Vec<usize>,
    pub kernel: String,
    pub gamma: f64,
    pub degree: i32,
    pub coef0: f64,
    pub c: f64,
    pub epsilon: f64,
    pub width: usize,
    pub n_train: usize,
    pub peak_bytes: usize,
    pub n_iter: u32,
}

impl SvrTrainer {
    pub fn fit_reg(&self, x: &[f64], y: &[f64], width: usize) -> Result<SvrHead, Error> {
        let n = regress_rows(x, y, width)?;
        if !self.c.is_finite() || self.c <= 0.0 {
            return Err(invalid("C must be a positive finite float"));
        }
        if !self.epsilon.is_finite() || self.epsilon < 0.0 {
            return Err(invalid("epsilon must be a non-negative finite float"));
        }
        if !self.tol.is_finite() || self.tol <= 0.0 {
            return Err(invalid("tol must be a positive finite float"));
        }
        if self.degree < 0 || !self.coef0.is_finite() {
            return Err(invalid("degree must be non-negative and coef0 finite"));
        }
        let gamma = resolve_gamma(x, width, self.gamma)?;
        let rows = n.saturating_mul(2);
        let peak_bytes = cache_bytes(rows, "svr")?;
        let mut doubled = Vec::with_capacity(rows * width);
        doubled.extend_from_slice(x);
        doubled.extend_from_slice(x);
        let mut signs = vec![1i8; n];
        signs.resize(rows, -1);
        let mut linear = Vec::with_capacity(rows);
        linear.extend(y.iter().map(|target| self.epsilon - target));
        linear.extend(y.iter().map(|target| self.epsilon + target));
        let spec = Spec {
            kernel: self.kernel,
            gamma,
            degree: self.degree,
            coef0: self.coef0,
        };
        let (signed, rho, steps) = smo(&doubled, width, &signs, &linear, self.c, self.tol, self.max_iter, &spec, "svr")?;
        let coef: Vec<f64> = (0..n).map(|i| signed[i] + signed[i + n]).collect();
        let support_index: Vec<usize> = coef
            .iter()
            .enumerate()
            .filter(|(_, value)| value.abs() > 0.0)
            .map(|(i, _)| i)
            .collect();
        if support_index.is_empty() {
            return Err(invalid("svr has no support vectors"));
        }
        let mut support = Vec::with_capacity(support_index.len() * width);
        let mut dual = Vec::with_capacity(support_index.len());
        for &row in &support_index {
            support.extend_from_slice(&x[row * width..(row + 1) * width]);
            dual.push(coef[row]);
        }
        Ok(SvrHead {
            support,
            dual,
            intercept: vec![-rho],
            n_support: vec![i32::try_from(support_index.len()).unwrap_or(i32::MAX)],
            support_index,
            kernel: self.kernel.name().into(),
            gamma,
            degree: self.degree,
            coef0: self.coef0,
            c: self.c,
            epsilon: self.epsilon,
            width,
            n_train: n,
            peak_bytes,
            n_iter: steps,
        })
    }
}

impl SvrHead {
    /// Predict from the fitted head before rounding tensors for export.
    pub fn predict(&self, x: &[f64], width: usize) -> Result<Vec<f64>, Error> {
        if width == 0 || width != self.width || x.len() % width != 0 || self.support.len() % width != 0 {
            return Err(invalid("kernel prediction width mismatch"));
        }
        let n_sv = self.support.len() / width;
        let params = HashMap::from([
            ("kernel".into(), serde_json::json!(self.kernel)),
            ("gamma".into(), serde_json::json!(self.gamma)),
            ("degree".into(), serde_json::json!(self.degree)),
            ("coef0".into(), serde_json::json!(self.coef0)),
        ]);
        let kernel = crate::heads::gram(x, width, &self.support, n_sv, &params)?;
        kernel_values(&kernel, n_sv, &self.dual, &self.intercept)
    }
}

pub fn write_svr_artifact(dir: &Path, head: &SvrHead, stamp: &ArtifactStamp) -> Result<(), Error> {
    write_svr_sweep_artifact(dir, head, stamp, None, None, None)
}

/// Write a Svr sweep artifact with its fitted feature pipeline and task.
pub fn write_svr_sweep_artifact(
    dir: &Path,
    head: &SvrHead,
    stamp: &ArtifactStamp,
    features: Option<(&crate::Pipeline, usize)>,
    task: Option<&scm_core::TaskSpec>,
    pair_width: Option<usize>,
) -> Result<(), Error> {
    let mut params = HashMap::new();
    params.insert("C".into(), serde_json::json!(head.c));
    params.insert("epsilon".into(), serde_json::json!(head.epsilon));
    params.insert("kernel".into(), serde_json::json!(head.kernel));
    params.insert("gamma".into(), serde_json::json!(head.gamma));
    params.insert("degree".into(), serde_json::json!(head.degree));
    params.insert("coef0".into(), serde_json::json!(head.coef0));
    let n_sv = head.support_index.len();
    let manifest = train::manifest(
        stamp,
        head.width,
        head.n_train as u32,
        None,
        "svr",
        "kernel_svm",
        true,
        &[],
        params,
        HashMap::new(),
        "rmse",
    );
    train::commit_sweep(
        dir,
        stamp,
        manifest,
        &[
            ("dual_coef", "F32", vec![1, n_sv], le_f32(&head.dual)),
            ("intercept", "F32", vec![1], le_f32(&head.intercept)),
            ("n_support", "I32", vec![1], le_i32(&head.n_support)),
            ("support_vectors", "F32", vec![n_sv, head.width], le_f32(&head.support)),
        ],
        features,
        task,
        pair_width,
    )
}

fn kernel_values(kernel: &[f64], n_sv: usize, dual: &[f64], intercept: &[f64]) -> Result<Vec<f64>, Error> {
    let [bias] = intercept else {
        return Err(invalid("invalid kernel intercept shape"));
    };
    if n_sv == 0 || dual.len() != n_sv {
        return Err(invalid("invalid kernel dual shape"));
    }
    Ok(kernel
        .chunks_exact(n_sv)
        .map(|row| row.iter().zip(dual).fold(*bias, |sum, (k, a)| sum + k * a))
        .collect())
}

fn regress_rows(x: &[f64], y: &[f64], width: usize) -> Result<usize, Error> {
    if width == 0 || y.is_empty() || x.len() != y.len() * width {
        return Err(invalid("x must be [n, width] and y [n]"));
    }
    if x.iter().chain(y).any(|value| !value.is_finite()) {
        return Err(Error::NonFinite("non-finite input"));
    }
    Ok(y.len())
}

struct Spec {
    kernel: SvcKernel,
    gamma: f64,
    degree: i32,
    coef0: f64,
}

struct Pair {
    index: Vec<usize>,
    alpha: Vec<f64>,
    rho: f64,
    n_pos: usize,
    steps: u32,
}

fn kahan(values: impl Iterator<Item = f64>) -> f64 {
    let mut sum = 0.0;
    let mut carry = 0.0;
    for value in values {
        let y = value - carry;
        let next = sum + y;
        carry = (next - sum) - y;
        sum = next;
    }
    sum
}

fn resolve_gamma(x: &[f64], d: usize, gamma: SvcGamma) -> Result<f64, Error> {
    let value = match gamma {
        SvcGamma::Value(value) => value,
        SvcGamma::Auto => 1.0 / d as f64,
        SvcGamma::Scale => {
            // Kahan matches NumPy's `X.var()` on these sets, which keeps WSS3 on sklearn's path.
            let n = x.len() as f64;
            let mean = kahan(x.iter().copied()) / n;
            let var = kahan(x.iter().map(|value| (value - mean) * (value - mean))) / n;
            if var == 0.0 { 1.0 } else { 1.0 / (d as f64 * var) }
        }
    };
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(invalid("gamma must be a positive finite float"))
    }
}

fn cache_bytes(rows: usize, family: &str) -> Result<usize, Error> {
    let bytes = rows.saturating_mul(rows).saturating_mul(std::mem::size_of::<f32>());
    if bytes <= KERNEL_CACHE_BYTES {
        Ok(bytes)
    } else {
        Err(invalid(format!(
            "{family} kernel cache for {rows} needs {bytes} bytes, above the {KERNEL_CACHE_BYTES} byte cap"
        )))
    }
}

#[allow(clippy::too_many_arguments)]
fn smo(
    x: &[f64],
    d: usize,
    y: &[i8],
    linear: &[f64],
    c: f64,
    eps: f64,
    max_iter: usize,
    spec: &Spec,
    family: &str,
) -> Result<(Vec<f64>, f64, u32), Error> {
    let n = y.len();
    let mut sq = vec![0.0; n];
    if spec.kernel == SvcKernel::Rbf {
        for i in 0..n {
            sq[i] = x[i * d..(i + 1) * d].iter().map(|value| value * value).sum();
        }
    }
    let qd: Vec<f64> = (0..n).map(|i| dot_kernel(x, d, &sq, spec, i, i)).collect();
    let mut solver = Solver {
        x,
        d,
        y,
        c,
        eps,
        spec,
        sq,
        qd,
        alpha: vec![0.0; n],
        grad: linear.to_vec(),
        columns: vec![None; n],
    };
    let libsvm_default = max_iter == LIBSVM_MAX_ITER;
    let max_iter = if libsvm_default {
        10_000_000.max(n.saturating_mul(100)).min(i32::MAX as usize)
    } else {
        max_iter
    };
    let mut steps = 0usize;
    loop {
        if steps >= max_iter {
            if libsvm_default {
                eprintln!("WARNING: {family} solver reached max_iter");
                break;
            }
            return Err(invalid(format!("{family} did not converge")));
        }
        let Some((i, j)) = solver.select() else { break };
        solver.step(i, j);
        steps += 1;
    }
    let rho = solver.rho();
    let signed: Vec<f64> = solver.alpha.iter().zip(y).map(|(alpha, sign)| alpha * f64::from(*sign)).collect();
    if !rho.is_finite() || signed.iter().any(|value| !value.is_finite()) {
        return Err(Error::NonFinite("non-finite coefficient"));
    }
    Ok((signed, rho, u32::try_from(steps).unwrap_or(u32::MAX)))
}

struct Solver<'a> {
    x: &'a [f64],
    d: usize,
    y: &'a [i8],
    c: f64,
    eps: f64,
    spec: &'a Spec,
    sq: Vec<f64>,
    qd: Vec<f64>,
    alpha: Vec<f64>,
    grad: Vec<f64>,
    columns: Vec<Option<Vec<f32>>>,
}

impl Solver<'_> {
    fn upper(&self, i: usize) -> bool {
        self.alpha[i] >= self.c
    }

    fn lower(&self, i: usize) -> bool {
        self.alpha[i] <= 0.0
    }

    fn column(&mut self, i: usize) -> Vec<f32> {
        if let Some(column) = &self.columns[i] {
            return column.clone();
        }
        let sign_i = f64::from(self.y[i]);
        let mut column = vec![0.0f32; self.y.len()];
        for (j, slot) in column.iter_mut().enumerate() {
            let value = sign_i * f64::from(self.y[j]) * dot_kernel(self.x, self.d, &self.sq, self.spec, i, j);
            *slot = value as f32;
        }
        self.columns[i] = Some(column.clone());
        column
    }

    fn select(&mut self) -> Option<(usize, usize)> {
        let mut gmax = f64::NEG_INFINITY;
        let mut chosen = None;
        for t in 0..self.y.len() {
            let positive = self.y[t] == 1;
            let blocked = if positive { self.upper(t) } else { self.lower(t) };
            let magnitude = if positive { -self.grad[t] } else { self.grad[t] };
            if !blocked && magnitude >= gmax {
                gmax = magnitude;
                chosen = Some(t);
            }
        }
        let i = chosen?;
        let qi = self.column(i);
        let mut gmax2 = f64::NEG_INFINITY;
        let mut partner = None;
        let mut best = f64::INFINITY;
        for (j, q_ij) in qi.iter().enumerate() {
            let sign = f64::from(self.y[j]);
            let blocked = if sign > 0.0 { self.lower(j) } else { self.upper(j) };
            if blocked {
                continue;
            }
            let signed = sign * self.grad[j];
            if signed >= gmax2 {
                gmax2 = signed;
            }
            let gap = gmax + signed;
            if gap <= 0.0 {
                continue;
            }
            let quad = self.qd[i] + self.qd[j] - sign * 2.0 * f64::from(self.y[i]) * f64::from(*q_ij);
            let obj = -(gap * gap) / if quad > 0.0 { quad } else { TAU };
            if obj <= best {
                partner = Some(j);
                best = obj;
            }
        }
        if gmax + gmax2 < self.eps { None } else { partner.map(|j| (i, j)) }
    }

    fn step(&mut self, i: usize, j: usize) {
        let qi = self.column(i);
        let qj = self.column(j);
        let (ai, aj) = (self.alpha[i], self.alpha[j]);
        let (next_i, next_j) = if self.y[i] != self.y[j] {
            take_opposite(
                ai,
                aj,
                self.c,
                quad_coef(self.qd[i], self.qd[j], qi[j], true),
                -self.grad[i] - self.grad[j],
            )
        } else {
            take_same(
                ai,
                aj,
                self.c,
                quad_coef(self.qd[i], self.qd[j], qi[j], false),
                self.grad[i] - self.grad[j],
            )
        };
        self.alpha[i] = next_i;
        self.alpha[j] = next_j;
        let (move_i, move_j) = (next_i - ai, next_j - aj);
        for k in 0..self.grad.len() {
            self.grad[k] += f64::from(qi[k]) * move_i + f64::from(qj[k]) * move_j;
        }
    }

    fn rho(&self) -> f64 {
        let mut upper = f64::INFINITY;
        let mut lower = f64::NEG_INFINITY;
        let mut free = 0.0;
        let mut n_free = 0usize;
        for i in 0..self.y.len() {
            let yg = f64::from(self.y[i]) * self.grad[i];
            if self.upper(i) {
                if self.y[i] == -1 {
                    upper = upper.min(yg);
                } else {
                    lower = lower.max(yg);
                }
            } else if self.lower(i) {
                if self.y[i] == 1 {
                    upper = upper.min(yg);
                } else {
                    lower = lower.max(yg);
                }
            } else {
                n_free += 1;
                free += yg;
            }
        }
        if n_free > 0 { free / n_free as f64 } else { (upper + lower) / 2.0 }
    }
}

fn quad_coef(left: f64, right: f64, cross: f32, opposite: bool) -> f64 {
    let product = f64::from(2.0f32 * cross);
    let mut quad = if opposite { left + right + product } else { left + right - product };
    if quad <= 0.0 {
        quad = TAU;
    }
    quad
}

fn take_opposite(ai: f64, aj: f64, c: f64, quad: f64, numer: f64) -> (f64, f64) {
    let delta = numer / quad;
    let diff = ai - aj;
    let mut next_i = ai + delta;
    let mut next_j = aj + delta;
    if diff > 0.0 {
        if next_j < 0.0 {
            next_j = 0.0;
            next_i = diff;
        }
    } else if next_i < 0.0 {
        next_i = 0.0;
        next_j = -diff;
    }
    if diff > 0.0 {
        if next_i > c {
            next_i = c;
            next_j = c - diff;
        }
    } else if next_j > c {
        next_j = c;
        next_i = c + diff;
    }
    (next_i, next_j)
}

fn take_same(ai: f64, aj: f64, c: f64, quad: f64, gap: f64) -> (f64, f64) {
    let delta = gap / quad;
    let sum = ai + aj;
    let mut next_i = ai - delta;
    let mut next_j = aj + delta;
    if sum > c {
        if next_i > c {
            next_i = c;
            next_j = sum - c;
        }
    } else if next_j < 0.0 {
        next_j = 0.0;
        next_i = sum;
    }
    if sum > c {
        if next_j > c {
            next_j = c;
            next_i = sum - c;
        }
    } else if next_i < 0.0 {
        next_i = 0.0;
        next_j = sum;
    }
    (next_i, next_j)
}

fn dot_kernel(x: &[f64], d: usize, sq: &[f64], spec: &Spec, i: usize, j: usize) -> f64 {
    let dot: f64 = (0..d).map(|t| x[i * d + t] * x[j * d + t]).sum();
    kernel_from_dot(dot, spec, || sq[i] + sq[j] - 2.0 * dot)
}

fn cross_kernel(x: &[f64], y: &[f64], spec: &Spec) -> f64 {
    if spec.kernel == SvcKernel::Rbf {
        // libsvm uses the direct squared distance for prediction.
        let distance = x.iter().zip(y).map(|(a, b)| (a - b) * (a - b)).sum::<f64>();
        return (-spec.gamma * distance).exp();
    }
    kernel_from_dot(x.iter().zip(y).map(|(a, b)| a * b).sum(), spec, || 0.0)
}

fn kernel_from_dot(dot: f64, spec: &Spec, squared_distance: impl FnOnce() -> f64) -> f64 {
    match spec.kernel {
        SvcKernel::Linear => dot,
        SvcKernel::Poly => powi(spec.gamma * dot + spec.coef0, spec.degree),
        SvcKernel::Sigmoid => (spec.gamma * dot + spec.coef0).tanh(),
        SvcKernel::Rbf => (-spec.gamma * squared_distance()).exp(),
    }
}

/// libsvm integer power. `powf` disagrees on a negative base.
fn powi(base: f64, degree: i32) -> f64 {
    let mut acc = 1.0;
    let mut tmp = base;
    let mut times = degree;
    while times > 0 {
        if times % 2 == 1 {
            acc *= tmp;
        }
        tmp *= tmp;
        times /= 2;
    }
    acc
}

/// Float32 on disk, matching Python `kernel_svm_tensors`. `f64_data` still reads an older f64 file.
fn le_f32(values: &[f64]) -> Vec<u8> {
    values.iter().flat_map(|value| (*value as f32).to_le_bytes()).collect()
}

fn le_i32(values: &[i32]) -> Vec<u8> {
    values.iter().flat_map(|value| value.to_le_bytes()).collect()
}

#[cfg(test)]
mod tests {
    use super::{SvcTrainer, SvrTrainer, Trainer, cache_bytes};

    #[test]
    fn calibration_handles_single_class_inner_folds() {
        let trainer = SvcTrainer::default();
        let spec = super::Spec {
            kernel: trainer.kernel,
            gamma: 1.0,
            degree: 3,
            coef0: 0.0,
        };
        let (a, b) = trainer
            .calibrate_pair(&[-1.0, 1.0], 1, &[1, -1], &spec, &mut super::SplitMix64::new(0))
            .unwrap();
        // Each held-out point gets the opposite sign. With one example
        // per class, the targets are 2/3 and 1/3.
        assert!((a - std::f64::consts::LN_2).abs() < 1e-6, "A={a}");
        assert!(b.abs() < 1e-6, "B={b}");
    }

    #[test]
    fn sigmoid_fit_matches_independent_optimum() {
        let scores = [-2.0, -1.0, 0.3, 0.8, 1.7, 2.2, 3.0];
        let signs = [-1, -1, 1, -1, 1, 1, 1];
        let (a, b) = super::sigmoid_train(&scores, &signs);
        // scipy.optimize.root on the gradient of the cross-entropy with
        // targets 1/5 and 5/6. Sigma stabilizes Newton's Hessian only.
        assert!((a - (-0.691_038_21)).abs() < 1e-6, "A={a}");
        assert!((b - 0.199_478_34).abs() < 1e-6, "B={b}");
    }

    use crate::train::Sample;

    #[test]
    fn svc_errors_when_the_iteration_cap_is_too_small() {
        let sample = Sample {
            x: vec![0.0, 0.0, 0.2, 0.1, 1.0, 1.0, 0.8, 1.2],
            y: vec![0, 0, 1, 1],
            width: 2,
            classes: vec!["neg".into(), "pos".into()],
            val_x: Vec::new(),
            val_y: Vec::new(),
        };
        let err = SvcTrainer {
            max_iter: 1,
            tol: 1e-12,
            ..SvcTrainer::default()
        }
        .fit(&sample, 0)
        .unwrap_err();
        assert_eq!(err.to_string(), "svc did not converge");
    }

    #[test]
    fn svr_errors_when_the_iteration_cap_is_too_small() {
        let err = SvrTrainer {
            max_iter: 1,
            tol: 1e-12,
            ..SvrTrainer::default()
        }
        .fit_reg(&[0.0, 1.0], &[0.0, 1.0], 1)
        .unwrap_err();
        assert_eq!(err.to_string(), "svr did not converge");
    }

    #[test]
    fn svr_errors_when_the_kernel_cache_exceeds_the_cap() {
        let err = SvrTrainer::default().fit_reg(&vec![0.0; 4_000], &vec![0.0; 4_000], 1).unwrap_err();
        assert_eq!(
            err.to_string(),
            "svr kernel cache for 8000 needs 256000000 bytes, above the 209715200 byte cap"
        );
    }

    #[test]
    fn svc_errors_when_the_kernel_cache_exceeds_the_cap() {
        let err = cache_bytes(8_000, "svc").unwrap_err();
        assert_eq!(
            err.to_string(),
            "svc kernel cache for 8000 needs 256000000 bytes, above the 209715200 byte cap"
        );
    }
}
