//! Trainers for `logreg`, `ridge`, `linear_svc`, `linear_svr`, `knn`, and nearest centroid.
//! Python's `Trainer` protocol is in `sweep/backends/base.py`.
//!
//! `LinearSvcTrainer` / `LinearSvrTrainer` use scikit-learn 1.9 defaults: `C=1`, L2,
//! `fit_intercept=True`, `intercept_scaling=1`, `class_weight=None`. LinearSVC is squared
//! hinge, one-vs-rest. While the `(d+1)²` Hessian fits in 8 MiB it uses primal Newton,
//! at most 64 steps or a gradient norm of 1e-9. Wider fits keep cyclic dual coordinate
//! descent, at most 8000 passes. LinearSVR is epsilon-insensitive with `epsilon=0` and
//! that same 8000-pass cap. The seed is unused. Scratch is one class at a time.
//!
//! Defaults match scikit-learn 1.9 `LogisticRegression`: `C=1`, `tol=1e-4`,
//! `max_iter=100`, `fit_intercept=True`, `class_weight=None`, L2 (`l1_ratio=0`).
//! Three or more fitted classes use multinomial softmax; two use one positive-class
//! logit. Features are not standardized. The loss is mean log loss plus `‖W‖² / (2 C n)`.
//! The intercept is not penalized. Weights start at 0, so the seed does not move the fit.
//! Dense Newton is used only while the Hessian is at most 8 MiB. Above that, L-BFGS
//! keeps a short vector history and never builds the `(d·k)²` matrix.

use crate::binding;
use crate::error::{Error, invalid};
use ndarray::{ArrayView2, ArrayViewMut2, linalg::general_mat_mul, s};
use scm_core::{
    DatasetRef, EncoderRef, HeadConfig, InferenceConfig, MetricsBlock, ModelManifest, PerformanceBlock, Pooling, ProducerInfo, TaskSpec,
    TaskType,
};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::Path;
use std::thread;

const MAX_ITER: usize = 100;
const TOL: f64 = 1e-4;
const HISTORY: usize = 8;
const BLOCK_ROWS: usize = 256;
const PARALLEL_WORK: usize = 2_000_000;
const NEWTON_BYTES: usize = 8 * 1024 * 1024;
const MAX_BUFFER: usize = 64 * 1024 * 1024;
/// Python `ABSENT_CLASS_DECISION`, stored as float32.
const ABSENT: f32 = -1.0e30;
const CROCKFORD: &[u8] = b"0123456789ABCDEFGHJKMNPQRSTVWXYZ";

pub trait Trainer {
    type Head;

    fn fit(&self, sample: &Sample, seed: i64) -> Result<Self::Head, Error>;
}

/// Rows are `x` in row-major `[n, width]`. `y` indexes `classes`.
/// `val_x` / `val_y` are a real validation split. Leave both empty when there is none.
pub struct Sample {
    pub x: Vec<f64>,
    pub y: Vec<usize>,
    pub width: usize,
    pub classes: Vec<String>,
    pub val_x: Vec<f64>,
    pub val_y: Vec<usize>,
}

pub struct LogregTrainer {
    pub c: f64,
}

impl Default for LogregTrainer {
    fn default() -> Self {
        Self { c: 1.0 }
    }
}

impl LogregTrainer {
    /// Fit one positive logit per label on the same feature matrix.
    /// A fold with only one outcome gets a constant logit for that outcome.
    pub fn fit_multilabel(&self, x: &[f64], width: usize, targets: &[&[bool]], classes: &[String]) -> Result<LinearHead, Error> {
        crate::feature_fit::check_matrix(x, width)?;
        let n = x.len() / width;
        if classes.is_empty()
            || targets.len() != n
            || targets.iter().any(|row| row.len() != classes.len())
            || !self.c.is_finite()
            || self.c <= 0.0
        {
            return Err(invalid("invalid multilabel targets or regularization"));
        }
        let mut coef = Vec::new();
        let mut intercept = Vec::new();
        let mut peak_bytes = 0;
        let mut exact = vec![true; n];
        let mut f1 = 0.;
        for label in 0..classes.len() {
            let y: Vec<_> = targets.iter().map(|row| usize::from(row[label])).collect();
            let (weights, bias, bytes) = if y.iter().all(|&v| v == y[0]) {
                (vec![0.; width], vec![if y[0] == 0 { ABSENT } else { -ABSENT }], 0)
            } else {
                solve(x, &y, n, width, 1, self.c)?
            };
            let pred = predict_index(x, n, width, &weights, &bias);
            let mut hits = 0;
            for (i, &p) in pred.iter().enumerate() {
                exact[i] &= p == y[i];
                hits += p * y[i];
            }
            f1 += 2. * hits as f64 / y.iter().chain(&pred).sum::<usize>().max(1) as f64;
            peak_bytes = peak_bytes.max(bytes);
            coef.extend(weights);
            intercept.extend(bias);
        }
        Ok(LinearHead {
            label_thresholds: Some(vec![0.5; classes.len()]),
            coef,
            intercept,
            classes: classes.to_vec(),
            c: self.c,
            alpha: 0.,
            family: "logreg".into(),
            regression: false,
            n_train: n,
            train_accuracy: exact.iter().filter(|&&v| v).count() as f64 / n as f64,
            train_macro_f1: f1 / classes.len() as f64,
            val_accuracy: None,
            val_macro_f1: None,
            n_val: None,
            peak_bytes,
            n_iter: 0,
        })
    }
}

impl Trainer for LogregTrainer {
    type Head = LinearHead;

    fn fit(&self, sample: &Sample, seed: i64) -> Result<LinearHead, Error> {
        let _ = seed;
        let (n, d, k) = check(sample, self.c)?;
        let present = present_classes(&sample.y, k);
        if present.len() < 2 {
            return Err(invalid("single-class training fold"));
        }
        let y_fit = map_labels(&sample.y, &present);
        let rows = if present.len() == 2 { 1 } else { present.len() };
        let (coef, intercept, peak_bytes) = solve(&sample.x, &y_fit, n, d, rows, self.c)?;
        let (coef, intercept) = pad_linear(coef, intercept, d, k, &present);
        let pred = predict_index(&sample.x, n, d, &coef, &intercept);
        let (val_accuracy, val_macro_f1, n_val) = score_val(sample, d, k, &coef, &intercept)?;
        Ok(LinearHead {
            label_thresholds: None,
            coef,
            intercept,
            classes: sample.classes.clone(),
            c: self.c,
            alpha: 0.0,
            family: "logreg".into(),
            regression: false,
            n_train: n,
            train_accuracy: rate(&sample.y, &pred),
            train_macro_f1: macro_f1(&sample.y, &pred, k),
            val_accuracy,
            val_macro_f1,
            n_val,
            peak_bytes,
            n_iter: 0,
        })
    }
}

/// `coef` is float32 row-major `[n_rows, width]`. Two fitted classes in a two-class
/// task stay one row. Any other task is one row per class, with absent classes at
/// `ABSENT_CLASS_DECISION`. `peak_bytes` is solver scratch, not the caller's matrix.
pub struct LinearHead {
    /// Independent sigmoid thresholds in class order for a multilabel head.
    pub label_thresholds: Option<Vec<f64>>,
    pub coef: Vec<f32>,
    pub intercept: Vec<f32>,
    pub classes: Vec<String>,
    pub c: f64,
    pub alpha: f64,
    pub family: String,
    pub regression: bool,
    pub n_train: usize,
    pub train_accuracy: f64,
    pub train_macro_f1: f64,
    pub val_accuracy: Option<f64>,
    pub val_macro_f1: Option<f64>,
    pub n_val: Option<u32>,
    pub peak_bytes: usize,
    /// Newton steps, or dual passes, taken by the slowest output row. Zero for other families.
    pub n_iter: u32,
}

pub struct ArtifactStamp {
    pub created_at: String,
    pub fingerprint: String,
    pub dataset: String,
    pub version: String,
}

pub fn write_artifact(dir: &Path, head: &LinearHead, stamp: &ArtifactStamp) -> Result<(), Error> {
    write_feature_artifact(dir, head, stamp, None)
}

/// Write a linear head and optionally its fitted feature transform.
pub fn write_feature_artifact(
    dir: &Path,
    head: &LinearHead,
    stamp: &ArtifactStamp,
    features: Option<(&crate::Pipeline, usize)>,
) -> Result<(), Error> {
    write_sweep_artifact(dir, head, stamp, features, None, None)
}

/// Write a sweep head with its task and optional pair input width bound to the artifact.
pub fn write_sweep_artifact(
    dir: &Path,
    head: &LinearHead,
    stamp: &ArtifactStamp,
    features: Option<(&crate::Pipeline, usize)>,
    task: Option<&scm_core::TaskSpec>,
    pair_width: Option<usize>,
) -> Result<(), Error> {
    let width = head.coef.len() / head.intercept.len();
    let mut params = HashMap::new();
    if head.family == "ridge" {
        params.insert("alpha".into(), serde_json::json!(head.alpha));
    } else {
        params.insert("C".into(), serde_json::json!(head.c));
    }
    if !head.classes.is_empty() {
        params.insert("classes".into(), class_values(&head.classes));
    }
    let mut val = HashMap::new();
    if let (Some(accuracy), Some(f1)) = (head.val_accuracy, head.val_macro_f1) {
        val.insert("accuracy".into(), accuracy);
        val.insert("macro_f1".into(), f1);
    }
    let primary = if let Some(cuts) = &head.label_thresholds {
        if cuts.len() != head.classes.len() || cuts.len() != head.intercept.len() || cuts.iter().any(|t| !(0.0..=1.0).contains(t)) {
            return Err(invalid("expected one threshold in [0, 1] per label"));
        }
        params.insert("thresholds".into(), serde_json::json!(cuts));
        "micro_f1"
    } else if head.regression {
        "rmse"
    } else {
        "accuracy"
    };
    let mut manifest = manifest(
        stamp,
        width,
        head.n_train as u32,
        head.n_val,
        &head.family,
        "linear",
        head.regression,
        &head.classes,
        params,
        val,
        primary,
    );
    if head.label_thresholds.is_some() {
        manifest.task.task_type = TaskType::Multilabel;
    }
    let rows = head.intercept.len();
    let coef: Vec<u8> = head.coef.iter().flat_map(|v| v.to_le_bytes()).collect();
    let intercept: Vec<u8> = head.intercept.iter().flat_map(|v| v.to_le_bytes()).collect();
    commit_sweep(
        dir,
        stamp,
        manifest,
        &[
            ("coef", "F32", vec![rows, width], coef),
            ("intercept", "F32", vec![rows], intercept),
        ],
        features,
        task,
        pair_width,
    )
}

pub(crate) fn commit_sweep(
    dir: &Path,
    stamp: &ArtifactStamp,
    mut manifest: ModelManifest,
    tensors: &[(&str, &str, Vec<usize>, Vec<u8>)],
    features: Option<(&crate::Pipeline, usize)>,
    task: Option<&scm_core::TaskSpec>,
    pair_width: Option<usize>,
) -> Result<(), Error> {
    let primary = manifest.metrics.primary.clone();
    let feature_bytes = if let Some((pipeline, input_width)) = features {
        manifest.features.clone_from(&pipeline.ops);
        if let Some(encoder) = manifest.encoders.first_mut() {
            encoder.dim = u32::try_from(input_width).map_err(|_| invalid("feature width exceeds u32"))?;
        }
        let tensors = pipeline
            .map
            .iter()
            .map(|(name, tensor)| {
                let dtype = match tensor.dtype {
                    safetensors::Dtype::F64 => "F64",
                    safetensors::Dtype::I64 => "I64",
                    _ => return Err(invalid("unsupported fitted feature tensor dtype")),
                };
                Ok((name.as_str(), dtype, tensor.shape.clone(), tensor.data.as_slice()))
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let meta = HashMap::from([("format".into(), "scm-features".into()), ("schema_version".into(), "1".into())]);
        safetensors(&meta, &tensors)
    } else {
        features_bytes()
    };
    if let Some(task) = task {
        manifest.task.clone_from(task);
        manifest.metrics.primary = task.primary_metric.clone().unwrap_or(primary);
    }
    if let Some(dim) = pair_width {
        if let Some(encoder) = manifest.encoders.first_mut() {
            encoder.dim = u32::try_from(dim).map_err(|_| invalid("feature width exceeds u32"))?;
        }
        manifest.features.insert(
            0,
            scm_core::FeatureOp {
                op: "pair_abs_diff_product_cosine".into(),
                n_components: None,
                whiten: None,
                tensors: None,
            },
        );
    }
    commit_with_features(dir, stamp, manifest, feature_bytes, tensors)
}

fn commit_with_features(
    dir: &Path,
    stamp: &ArtifactStamp,
    manifest: ModelManifest,
    features: Vec<u8>,
    tensors: &[(&str, &str, Vec<usize>, Vec<u8>)],
) -> Result<(), Error> {
    if stamp.created_at.is_empty() || stamp.fingerprint.len() != 64 || !stamp.fingerprint.chars().all(|c| c.is_ascii_hexdigit()) {
        return Err(invalid("artifact stamp needs a timestamp and a 64-hex fingerprint"));
    }
    crate::publish::write_model(dir, |dir| write_model_files(dir, manifest, features, tensors))
}

thread_local! {
    static STUB_MODE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Run `write` so heads record `encoder_mode` "stub" when `stub` is set, like Python's `writing_model`.
pub fn with_encoder_mode<T>(stub: bool, write: impl FnOnce() -> T) -> T {
    let prior = STUB_MODE.replace(stub);
    let out = write();
    STUB_MODE.set(prior);
    out
}

fn write_model_files(
    dir: &Path,
    mut manifest: ModelManifest,
    features: Vec<u8>,
    tensors: &[(&str, &str, Vec<usize>, Vec<u8>)],
) -> Result<(), Error> {
    crate::publish::write_file(&dir.join("features.safetensors"), &features)?;
    let mut meta = HashMap::new();
    meta.insert("format".into(), "scm-head".into());
    meta.insert("layout".into(), manifest.head.layout.clone());
    if matches!(manifest.head.layout.as_str(), "trees" | "mlp" | "lightgbm") {
        meta.insert("layout_version".into(), "1".into());
    }
    meta.insert("schema_version".into(), "1".into());
    meta.insert("features_sha256".into(), hex::encode(Sha256::digest(&features)));
    meta.insert("binding_sha256".into(), binding::digest(&manifest)?);
    meta.insert("encoder_mode".into(), if STUB_MODE.get() { "stub" } else { "real" }.into());
    let bytes = safetensors(&meta, tensors);
    crate::publish::write_file(&dir.join("head.safetensors"), &bytes)?;
    manifest.head.sha256 = hex::encode(Sha256::digest(&bytes));
    manifest.performance.head_bytes = bytes.len() as u64;
    manifest.artifact_id = artifact_id(&bytes);
    let value = serde_json::to_value(&manifest).map_err(|err| invalid(err.to_string()))?;
    let text = serde_json::to_string_pretty(&value).map_err(|err| invalid(err.to_string()))? + "\n";
    crate::publish::write_file(&dir.join("manifest.json"), text.as_bytes())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn manifest(
    stamp: &ArtifactStamp,
    width: usize,
    n_train: u32,
    n_val: Option<u32>,
    family: &str,
    layout: &str,
    regression: bool,
    classes: &[String],
    params: HashMap<String, serde_json::Value>,
    val: HashMap<String, f64>,
    primary: &str,
) -> ModelManifest {
    let class_list = if classes.is_empty() { None } else { Some(classes.to_vec()) };
    ModelManifest {
        schema_version: 1,
        artifact_id: "scm-model-00000000000000000000000000".into(),
        created_at: stamp.created_at.clone(),
        producer: ProducerInfo {
            name: "scm".into(),
            version: env!("CARGO_PKG_VERSION").into(),
            runtime: "rust".into(),
        },
        portable: true,
        task: TaskSpec {
            task_type: if regression {
                TaskType::Regression
            } else {
                TaskType::Classification
            },
            target: if regression { "target" } else { "label" }.into(),
            classes: class_list,
            query_column: None,
            relevance_column: None,
            left_column: None,
            right_column: None,
            primary_metric: Some(primary.into()),
            segmentation: None,
        },
        encoders: vec![EncoderRef {
            name: "synthetic".into(),
            fingerprint: stamp.fingerprint.clone(),
            model_id: "scm/synthetic".into(),
            revision: "synthetic-0".into(),
            pooling: Pooling::Mean,
            dim: width as u32,
            license: "apache-2.0".into(),
            gated: false,
            state: None,
        }],
        features: Vec::new(),
        head: HeadConfig {
            family: family.into(),
            layout: layout.into(),
            params,
            decision: None,
            output: None,
            calibration: None,
            kernel_svm_tensors: None,
            decision_threshold: None,
            file: "head.safetensors".into(),
            sha256: "0".repeat(64),
        },
        dataset: DatasetRef {
            name: stamp.dataset.clone(),
            version: stamp.version.clone(),
            n_train,
            n_val,
            split: None,
        },
        metrics: MetricsBlock {
            primary: primary.into(),
            val,
        },
        performance: PerformanceBlock {
            head_bytes: 0,
            head_ms_p50: 0.0,
            head_ms_p95: None,
            encoder_ms_p50: None,
            encoder_ms_p95: None,
            runtime: Some("rust".into()),
            hardware_profile: None,
            threads: None,
        },
        inference: InferenceConfig {
            modes: vec!["embedding".into(), "raw".into()],
            input_modality: "tabular".into(),
            devices_tested: Some(vec!["cpu".into()]),
            segmentation: None,
        },
        sweep: None,
        published: None,
    }
}

/// `alpha=1` matches sklearn `Ridge` and `RidgeClassifier`. The seed is unused.
pub struct RidgeTrainer {
    pub alpha: f64,
}

impl Default for RidgeTrainer {
    fn default() -> Self {
        Self { alpha: 1.0 }
    }
}

impl RidgeTrainer {
    /// Single-target ridge regression. `y` is continuous, not class indexes.
    pub fn fit_reg(&self, x: &[f64], y: &[f64], width: usize) -> Result<LinearHead, Error> {
        self.fit_reg_capped(x, y, width, cg_iteration_cap(width))
    }

    fn fit_reg_capped(&self, x: &[f64], y: &[f64], width: usize, cg_iters: usize) -> Result<LinearHead, Error> {
        check_alpha(self.alpha)?;
        let (n, d) = check_reg(x, y, width)?;
        let (coef, intercept, peak_bytes) = ridge_coef(x, y, n, d, self.alpha, cg_iters)?;
        Ok(linear_head(
            coef.iter().map(|v| *v as f32).collect(),
            vec![intercept as f32],
            Vec::new(),
            self.alpha,
            true,
            n,
            0.0,
            0.0,
            None,
            None,
            None,
            peak_bytes,
        ))
    }
}

impl Trainer for RidgeTrainer {
    type Head = LinearHead;

    fn fit(&self, sample: &Sample, seed: i64) -> Result<LinearHead, Error> {
        let _ = seed;
        check_alpha(self.alpha)?;
        let (n, d, k) = check(sample, 1.0)?;
        let present = present_classes(&sample.y, k);
        if present.len() < 2 {
            return Err(invalid("single-class training fold"));
        }
        let targets: Vec<Vec<f64>> = if present.len() == 2 {
            vec![signs(&sample.y, present[1])]
        } else {
            present.iter().copied().map(|class| signs(&sample.y, class)).collect()
        };
        let mut coef = Vec::new();
        let mut intercept = Vec::new();
        let mut peak_bytes = 0usize;
        for target in &targets {
            let (row, bias, bytes) = ridge_coef(&sample.x, target, n, d, self.alpha, cg_iteration_cap(d))?;
            coef.extend(row);
            intercept.push(bias);
            peak_bytes = peak_bytes.max(bytes);
        }
        let coef_f: Vec<f32> = coef.iter().map(|v| *v as f32).collect();
        let intercept_f: Vec<f32> = intercept.iter().map(|v| *v as f32).collect();
        let (coef_f, intercept_f) = pad_linear(coef_f, intercept_f, d, k, &present);
        let pred = predict_index(&sample.x, n, d, &coef_f, &intercept_f);
        let (val_accuracy, val_macro_f1, n_val) = score_val(sample, d, k, &coef_f, &intercept_f)?;
        Ok(linear_head(
            coef_f,
            intercept_f,
            sample.classes.clone(),
            self.alpha,
            false,
            n,
            rate(&sample.y, &pred),
            macro_f1(&sample.y, &pred, k),
            val_accuracy,
            val_macro_f1,
            n_val,
            peak_bytes,
        ))
    }
}

/// Squared-hinge linear SVM. `C=1` matches sklearn `LinearSVC`. The seed is unused.
pub struct LinearSvcTrainer {
    pub c: f64,
}

impl Default for LinearSvcTrainer {
    fn default() -> Self {
        Self { c: 1.0 }
    }
}

impl Trainer for LinearSvcTrainer {
    type Head = LinearHead;

    fn fit(&self, sample: &Sample, seed: i64) -> Result<LinearHead, Error> {
        let _ = seed;
        let (n, d, k) = check(sample, self.c)?;
        let present = present_classes(&sample.y, k);
        if present.len() < 2 {
            return Err(invalid("single-class training fold"));
        }
        let targets: Vec<usize> = if present.len() == 2 { vec![present[1]] } else { present.clone() };
        let mut coef = Vec::new();
        let mut intercept = Vec::new();
        let mut peak_bytes = 0usize;
        let mut n_iter = 0u32;
        for &class in &targets {
            let (row, bias, bytes, iters) = squared_hinge(&sample.x, &signs(&sample.y, class), n, d, self.c)?;
            coef.extend(row.iter().map(|value| *value as f32));
            intercept.push(bias as f32);
            peak_bytes = peak_bytes.max(bytes);
            n_iter = n_iter.max(iters);
        }
        let (coef, intercept) = pad_linear(coef, intercept, d, k, &present);
        let pred = predict_index(&sample.x, n, d, &coef, &intercept);
        let (val_accuracy, val_macro_f1, n_val) = score_val(sample, d, k, &coef, &intercept)?;
        Ok(LinearHead {
            label_thresholds: None,
            coef,
            intercept,
            classes: sample.classes.clone(),
            c: self.c,
            alpha: 0.0,
            family: "linear_svc".into(),
            regression: false,
            n_train: n,
            train_accuracy: rate(&sample.y, &pred),
            train_macro_f1: macro_f1(&sample.y, &pred, k),
            val_accuracy,
            val_macro_f1,
            n_val,
            peak_bytes,
            n_iter,
        })
    }
}

/// Epsilon-insensitive linear SVR at sklearn's default `epsilon=0`. The seed is unused.
pub struct LinearSvrTrainer {
    pub c: f64,
}

impl Default for LinearSvrTrainer {
    fn default() -> Self {
        Self { c: 1.0 }
    }
}

impl LinearSvrTrainer {
    /// Single-target regression. `y` is continuous, not class indexes.
    pub fn fit_reg(&self, x: &[f64], y: &[f64], width: usize) -> Result<LinearHead, Error> {
        if !self.c.is_finite() || self.c <= 0.0 {
            return Err(invalid("C must be a positive finite float"));
        }
        let (n, d) = check_reg(x, y, width)?;
        let (coef, intercept, peak_bytes, n_iter) = epsilon_svr(x, y, n, d, self.c)?;
        Ok(LinearHead {
            label_thresholds: None,
            coef: coef.iter().map(|value| *value as f32).collect(),
            intercept: vec![intercept as f32],
            classes: Vec::new(),
            c: self.c,
            alpha: 0.0,
            family: "linear_svr".into(),
            regression: true,
            n_train: n,
            train_accuracy: 0.0,
            train_macro_f1: 0.0,
            val_accuracy: None,
            val_macro_f1: None,
            n_val: None,
            peak_bytes,
            n_iter,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn linear_head(
    coef: Vec<f32>,
    intercept: Vec<f32>,
    classes: Vec<String>,
    alpha: f64,
    regression: bool,
    n_train: usize,
    train_accuracy: f64,
    train_macro_f1: f64,
    val_accuracy: Option<f64>,
    val_macro_f1: Option<f64>,
    n_val: Option<u32>,
    peak_bytes: usize,
) -> LinearHead {
    LinearHead {
        label_thresholds: None,
        coef,
        intercept,
        classes,
        c: 0.0,
        alpha,
        family: "ridge".into(),
        regression,
        n_train,
        train_accuracy,
        train_macro_f1,
        val_accuracy,
        val_macro_f1,
        n_val,
        peak_bytes,
        n_iter: 0,
    }
}

pub(crate) fn class_values(classes: &[String]) -> serde_json::Value {
    serde_json::Value::Array(classes.iter().cloned().map(serde_json::Value::String).collect())
}

fn check_alpha(alpha: f64) -> Result<(), Error> {
    if alpha.is_finite() && alpha >= 0.0 {
        Ok(())
    } else {
        Err(invalid("alpha must be a non-negative finite float"))
    }
}

fn check_reg(x: &[f64], y: &[f64], width: usize) -> Result<(usize, usize), Error> {
    if width == 0 || y.is_empty() || x.len() != y.len() * width {
        return Err(invalid("x must be [n, width] and y [n]"));
    }
    if x.iter().chain(y).any(|v| !v.is_finite()) {
        return Err(Error::NonFinite("non-finite input"));
    }
    Ok((y.len(), width))
}

fn signs(y: &[usize], class: usize) -> Vec<f64> {
    y.iter().map(|label| if *label == class { 1.0 } else { -1.0 }).collect()
}

const SVM_TOL: f64 = 1e-10;
/// Fixed cap for cyclic dual passes, including epsilon-insensitive SVR at `epsilon = 0`.
const SVM_ITERS: usize = 8_000;
/// Fixed cap for primal Newton on squared hinge.
const NEWTON_ITERS: usize = 64;
const NEWTON_TOL: f64 = 1e-9;

fn svm_scratch(n: usize, d: usize, slots: usize) -> Result<usize, Error> {
    let count = (d + 1).saturating_add(n.saturating_mul(slots));
    let bytes = count.saturating_mul(std::mem::size_of::<f64>());
    if bytes > MAX_BUFFER {
        Err(invalid("solver buffer exceeded the dense-Hessian cap"))
    } else {
        Ok(bytes)
    }
}

fn row_dot(w: &[f64], x: &[f64], start: usize, d: usize) -> f64 {
    let mut acc = w[d];
    for j in 0..d {
        acc += w[j] * x[start + j];
    }
    acc
}

fn row_add(w: &mut [f64], x: &[f64], start: usize, d: usize, scale: f64) {
    for j in 0..d {
        w[j] += scale * x[start + j];
    }
    w[d] += scale;
}

fn row_quad(x: &[f64], start: usize, d: usize) -> f64 {
    let mut acc = 1.0;
    for j in 0..d {
        let value = x[start + j];
        acc += value * value;
    }
    acc
}

fn blocked(alpha: f64, grad: f64, cap: f64) -> bool {
    (alpha <= 0.0 && grad >= 0.0) || (alpha >= cap && grad <= 0.0)
}

fn svm_done(w: &[f64], pg: f64, scratch: usize) -> Result<(Vec<f64>, f64, usize), Error> {
    let d = w.len() - 1;
    if w.iter().any(|value| !value.is_finite()) {
        return Err(Error::NonFinite("non-finite coefficient"));
    }
    if pg <= SVM_TOL {
        Ok((w[..d].to_vec(), w[d], scratch))
    } else {
        Err(invalid("linear svm did not converge"))
    }
}

/// L2-regularized squared hinge. `y` is ±1. Bias is a penalized column of ones.
fn squared_hinge(x: &[f64], y: &[f64], n: usize, d: usize, c: f64) -> Result<(Vec<f64>, f64, usize, u32), Error> {
    let m = d + 1;
    let bytes = m.saturating_mul(m).saturating_mul(std::mem::size_of::<f64>());
    if bytes > NEWTON_BYTES {
        return dual_hinge(x, y, n, d, c);
    }
    newton_hinge(x, y, n, d, c, NEWTON_ITERS, bytes)
}

fn dual_hinge(x: &[f64], y: &[f64], n: usize, d: usize, c: f64) -> Result<(Vec<f64>, f64, usize, u32), Error> {
    let scratch = svm_scratch(n, d, 2)?;
    let mut w = vec![0.0; d + 1];
    let mut alpha = vec![0.0; n];
    let quad: Vec<f64> = (0..n).map(|i| row_quad(x, i * d, d)).collect();
    let inv = 1.0 / (2.0 * c);
    let mut pg = f64::INFINITY;
    let mut taken = 0u32;
    for iter in 1..=SVM_ITERS {
        taken = iter as u32;
        pg = 0.0;
        for i in 0..n {
            let grad = y[i] * row_dot(&w, x, i * d, d) - 1.0 + alpha[i] * inv;
            if blocked(alpha[i], grad, f64::INFINITY) {
                continue;
            }
            pg = pg.max(grad.abs());
            let new = (alpha[i] - grad / (quad[i] + inv)).max(0.0);
            row_add(&mut w, x, i * d, d, (new - alpha[i]) * y[i]);
            alpha[i] = new;
        }
        if pg <= SVM_TOL {
            break;
        }
    }
    let (coef, bias, peak) = svm_done(&w, pg, scratch)?;
    Ok((coef, bias, peak, taken))
}

/// Primal Newton. `max_iter` is [`NEWTON_ITERS`] for a real fit.
fn newton_hinge(
    x: &[f64],
    y: &[f64],
    n: usize,
    d: usize,
    c: f64,
    max_iter: usize,
    scratch: usize,
) -> Result<(Vec<f64>, f64, usize, u32), Error> {
    let m = d + 1;
    let mut w = vec![0.0; m];
    let mut steps = 0u32;
    for _ in 0..max_iter {
        let mut grad = w.clone();
        let mut hess = vec![0.0; m * m];
        for j in 0..m {
            hess[j * m + j] = 1.0;
        }
        let two_c = 2.0 * c;
        for (i, &label) in y.iter().enumerate().take(n) {
            let start = i * d;
            let margin = 1.0 - label * row_dot(&w, x, start, d);
            if margin <= 0.0 {
                continue;
            }
            let coef = two_c * label * margin;
            for j in 0..d {
                let xj = x[start + j];
                grad[j] -= coef * xj;
                for k in 0..d {
                    hess[j * m + k] += two_c * xj * x[start + k];
                }
                hess[j * m + d] += two_c * xj;
                hess[d * m + j] += two_c * xj;
            }
            grad[d] -= coef;
            hess[d * m + d] += two_c;
        }
        let gnorm = grad.iter().map(|value| value * value).sum::<f64>().sqrt();
        if gnorm <= NEWTON_TOL {
            return finish_w(&w, scratch, steps);
        }
        let slope_g = grad.clone();
        eliminate(&mut hess, &mut grad)?;
        let slope: f64 = slope_g.iter().zip(&grad).map(|(left, right)| left * right).sum();
        if !slope.is_finite() || slope <= 0.0 {
            return Err(invalid("linear svm did not converge"));
        }
        let base = hinge_loss(x, y, d, c, &w);
        let mut step = 1.0;
        let mut accepted = false;
        for _ in 0..20 {
            let trial: Vec<f64> = w.iter().zip(&grad).map(|(weight, direction)| weight - step * direction).collect();
            if hinge_loss(x, y, d, c, &trial) <= base - 1e-4 * step * slope {
                w = trial;
                accepted = true;
                break;
            }
            step *= 0.5;
        }
        if !accepted {
            return Err(invalid("linear svm did not converge"));
        }
        steps += 1;
    }
    Err(invalid("linear svm did not converge"))
}

fn hinge_loss(x: &[f64], y: &[f64], d: usize, c: f64, w: &[f64]) -> f64 {
    let mut loss = 0.5 * w.iter().map(|value| value * value).sum::<f64>();
    for (i, &label) in y.iter().enumerate() {
        let margin = 1.0 - label * row_dot(w, x, i * d, d);
        if margin > 0.0 {
            loss += c * margin * margin;
        }
    }
    loss
}

fn finish_w(w: &[f64], scratch: usize, iters: u32) -> Result<(Vec<f64>, f64, usize, u32), Error> {
    if w.iter().any(|value| !value.is_finite()) {
        return Err(Error::NonFinite("non-finite coefficient"));
    }
    let d = w.len() - 1;
    Ok((w[..d].to_vec(), w[d], scratch, iters))
}

/// L2-regularized epsilon-insensitive SVR at `epsilon = 0`, at most [`SVM_ITERS`] passes.
fn epsilon_svr(x: &[f64], y: &[f64], n: usize, d: usize, c: f64) -> Result<(Vec<f64>, f64, usize, u32), Error> {
    let scratch = svm_scratch(n, d, 3)?;
    let mut w = vec![0.0; d + 1];
    let mut upper = vec![0.0; n];
    let mut lower = vec![0.0; n];
    let quad: Vec<f64> = (0..n).map(|i| row_quad(x, i * d, d)).collect();
    let mut pg = f64::INFINITY;
    let mut taken = 0u32;
    for iter in 1..=SVM_ITERS {
        taken = iter as u32;
        pg = 0.0;
        for i in 0..n {
            let start = i * d;
            let mut grad = row_dot(&w, x, start, d) - y[i];
            if !blocked(upper[i], grad, c) {
                pg = pg.max(grad.abs());
                let new = (upper[i] - grad / quad[i]).clamp(0.0, c);
                row_add(&mut w, x, start, d, new - upper[i]);
                upper[i] = new;
            }
            grad = y[i] - row_dot(&w, x, start, d);
            if !blocked(lower[i], grad, c) {
                pg = pg.max(grad.abs());
                let new = (lower[i] - grad / quad[i]).clamp(0.0, c);
                row_add(&mut w, x, start, d, lower[i] - new);
                lower[i] = new;
            }
            let both = upper[i].min(lower[i]);
            upper[i] -= both;
            lower[i] -= both;
        }
        if pg <= SVM_TOL {
            break;
        }
    }
    let (coef, bias, peak) = svm_done(&w, pg, scratch)?;
    Ok((coef, bias, peak, taken))
}

/// Centered normal equations. The dense factor is the primal `d×d` Gram when
/// `d <= n`, and the dual `n×n` Gram when `d > n` (sklearn's cholesky split).
/// Either matrix is formed only while it is at most 8 MiB; otherwise CG
/// applies `Xc' Xc + alpha I` without storing it, stopping at a relative
/// residual of 1e-10. `peak` is that factor, or the CG workspace.
fn ridge_coef(x: &[f64], y: &[f64], n: usize, d: usize, alpha: f64, cg_iters: usize) -> Result<(Vec<f64>, f64, usize), Error> {
    let mean_x = column_means(x, n, d);
    let mean_y = y.iter().sum::<f64>() / n as f64;
    let primal = d.saturating_mul(d).saturating_mul(8);
    let dual = n.saturating_mul(n).saturating_mul(8);
    let (coef, peak) = if d > n && dual <= NEWTON_BYTES {
        (dual_coef(x, y, n, d, alpha, &mean_x, mean_y)?, dual)
    } else if primal <= NEWTON_BYTES {
        (primal_coef(x, y, d, alpha, &mean_x, mean_y)?, primal)
    } else {
        cg_coef(x, y, n, d, alpha, &mean_x, mean_y, cg_iters)?
    };
    let intercept = mean_y - mean_x.iter().zip(&coef).map(|(m, w)| m * w).sum::<f64>();
    Ok((coef, intercept, peak))
}

fn column_means(x: &[f64], n: usize, d: usize) -> Vec<f64> {
    let mut mean = vec![0.0; d];
    for row in x.chunks(d) {
        for (slot, value) in mean.iter_mut().zip(row) {
            *slot += *value;
        }
    }
    let scale = 1.0 / n as f64;
    for slot in &mut mean {
        *slot *= scale;
    }
    mean
}

fn primal_coef(x: &[f64], y: &[f64], d: usize, alpha: f64, mean_x: &[f64], mean_y: f64) -> Result<Vec<f64>, Error> {
    let mut gram = vec![0.0; d * d];
    let mut rhs = vec![0.0; d];
    for (i, row) in x.chunks(d).enumerate() {
        let yc = y[i] - mean_y;
        for j in 0..d {
            let xj = row[j] - mean_x[j];
            rhs[j] += xj * yc;
            for t in 0..d {
                gram[j * d + t] += xj * (row[t] - mean_x[t]);
            }
        }
    }
    for j in 0..d {
        gram[j * d + j] += alpha;
    }
    eliminate(&mut gram, &mut rhs)?;
    Ok(rhs)
}

fn dual_coef(x: &[f64], y: &[f64], n: usize, d: usize, alpha: f64, mean_x: &[f64], mean_y: f64) -> Result<Vec<f64>, Error> {
    let mut kernel = vec![0.0; n * n];
    for i in 0..n {
        let left = &x[i * d..(i + 1) * d];
        for j in i..n {
            let right = &x[j * d..(j + 1) * d];
            let mut acc = 0.0;
            for t in 0..d {
                acc += (left[t] - mean_x[t]) * (right[t] - mean_x[t]);
            }
            kernel[i * n + j] = acc;
            kernel[j * n + i] = acc;
        }
        kernel[i * n + i] += alpha;
    }
    let mut rhs: Vec<f64> = y.iter().map(|value| value - mean_y).collect();
    eliminate(&mut kernel, &mut rhs)?;
    let mut coef = vec![0.0; d];
    for (i, dual) in rhs.iter().copied().enumerate() {
        let row = &x[i * d..(i + 1) * d];
        for (t, value) in row.iter().enumerate() {
            coef[t] += dual * (value - mean_x[t]);
        }
    }
    Ok(coef)
}

fn cg_iteration_cap(dim: usize) -> usize {
    dim.saturating_mul(10).max(1)
}

/// `||r|| / ||b|| <= 1e-10`, or `Err` on breakdown, a non-finite residual, or a
/// residual still above that tolerance after `max_iter` steps. `max_iter` is `10·d`.
#[allow(clippy::too_many_arguments)]
fn cg_coef(
    x: &[f64],
    y: &[f64],
    n: usize,
    d: usize,
    alpha: f64,
    mean_x: &[f64],
    mean_y: f64,
    max_iter: usize,
) -> Result<(Vec<f64>, usize), Error> {
    let mut rhs = vec![0.0; d];
    for (i, row) in x.chunks(d).enumerate() {
        let yc = y[i] - mean_y;
        for (t, value) in row.iter().enumerate() {
            rhs[t] += (value - mean_x[t]) * yc;
        }
    }
    let mut coef = vec![0.0; d];
    let mut residual = rhs.clone();
    let mut direction = residual.clone();
    let mut ap = vec![0.0; d];
    let mut z = vec![0.0; n];
    let mut rr = dot(&residual, &residual);
    if !rr.is_finite() {
        return Err(Error::NonFinite("non-finite input"));
    }
    let tol = 1e-20 * rr;
    let mut steps = 0usize;
    while steps < max_iter && rr > tol {
        apply_gram(x, mean_x, alpha, &direction, &mut z, &mut ap);
        let denom = dot(&direction, &ap);
        if !denom.is_finite() || denom <= 1e-18 {
            return Err(invalid("conjugate gradient broke down"));
        }
        let step = rr / denom;
        for (weight, dir) in coef.iter_mut().zip(&direction) {
            *weight += step * dir;
        }
        for (slot, value) in residual.iter_mut().zip(&ap) {
            *slot -= step * value;
        }
        let next = dot(&residual, &residual);
        if !next.is_finite() {
            return Err(Error::NonFinite("non-finite input"));
        }
        let beta = next / rr;
        for (dir, slot) in direction.iter_mut().zip(&residual) {
            *dir = *slot + beta * *dir;
        }
        rr = next;
        steps += 1;
    }
    if !rr.is_finite() {
        return Err(Error::NonFinite("non-finite input"));
    }
    if rr > tol || coef.iter().any(|value| !value.is_finite()) {
        return Err(invalid("conjugate gradient did not converge"));
    }
    Ok((coef, (5 * d + n) * 8))
}

fn apply_gram(x: &[f64], mean: &[f64], alpha: f64, p: &[f64], z: &mut [f64], ap: &mut [f64]) {
    let d = mean.len();
    for (i, row) in x.chunks(d).enumerate() {
        let mut acc = 0.0;
        for (t, value) in row.iter().enumerate() {
            acc += (value - mean[t]) * p[t];
        }
        z[i] = acc;
    }
    ap.fill(0.0);
    for (i, row) in x.chunks(d).enumerate() {
        let zi = z[i];
        for (t, value) in row.iter().enumerate() {
            ap[t] += (value - mean[t]) * zi;
        }
    }
    for (slot, value) in ap.iter_mut().zip(p) {
        *slot += alpha * value;
    }
}

pub(crate) fn check(sample: &Sample, c: f64) -> Result<(usize, usize, usize), Error> {
    let d = sample.width;
    if d == 0 || sample.y.is_empty() || sample.x.len() != sample.y.len() * d {
        return Err(invalid("x must be [n, width] and y [n]"));
    }
    if !c.is_finite() || c <= 0.0 {
        return Err(invalid("C must be a positive finite float"));
    }
    if sample.x.iter().any(|v| !v.is_finite()) {
        return Err(Error::NonFinite("non-finite input"));
    }
    let k = sample.classes.len();
    if k < 2 || sample.classes.iter().any(|c| c.is_empty()) {
        return Err(invalid("classes must be non-empty strings"));
    }
    for (index, label) in sample.classes.iter().enumerate() {
        if sample.classes[..index].contains(label) {
            return Err(invalid("classes must be unique"));
        }
    }
    for &label in &sample.y {
        if label >= k {
            return Err(invalid("y contains labels not in classes"));
        }
    }
    let val_rows = sample.val_y.len();
    if sample.val_x.is_empty() != sample.val_y.is_empty() || (val_rows > 0 && sample.val_x.len() != val_rows * d) {
        return Err(invalid("val_x must be [n_val, width] and val_y [n_val]"));
    }
    if sample.val_x.iter().any(|v| !v.is_finite()) {
        return Err(Error::NonFinite("non-finite input"));
    }
    if sample.val_y.iter().any(|label| *label >= k) {
        return Err(invalid("y contains labels not in classes"));
    }
    Ok((sample.y.len(), d, k))
}

pub(crate) fn present_classes(y: &[usize], k: usize) -> Vec<usize> {
    let mut seen = vec![false; k];
    for &label in y {
        seen[label] = true;
    }
    seen.iter().enumerate().filter_map(|(index, flag)| flag.then_some(index)).collect()
}

pub(crate) fn map_labels(y: &[usize], present: &[usize]) -> Vec<usize> {
    let width = present.iter().copied().max().unwrap_or(0) + 1;
    let mut index = vec![0; width];
    for (slot, &class) in present.iter().enumerate() {
        index[class] = slot;
    }
    y.iter().map(|label| index[*label]).collect()
}

fn solve(x: &[f64], y: &[usize], n: usize, d: usize, rows: usize, c: f64) -> Result<(Vec<f32>, Vec<f32>, usize), Error> {
    let m = rows * (d + 1);
    let hessian = m.saturating_mul(m).saturating_mul(std::mem::size_of::<f64>());
    if hessian <= NEWTON_BYTES {
        let (coef, intercept) = newton(x, y, n, d, rows, c)?;
        return Ok((coef, intercept, hessian));
    }
    lbfgs(x, y, n, d, rows, c)
}

fn pad_linear(coef: Vec<f32>, intercept: Vec<f32>, d: usize, k: usize, present: &[usize]) -> (Vec<f32>, Vec<f32>) {
    let rows = intercept.len();
    let identity = present.len() == k && present.iter().enumerate().all(|(index, class)| *class == index);
    if (rows == 1 && present.len() == 2 && k == 2) || (rows == k && identity) {
        return (coef, intercept);
    }
    let mut full_coef = vec![0.0f32; k * d];
    let mut full_intercept = vec![ABSENT; k];
    if rows == 1 && present.len() == 2 {
        let negative = present[0];
        let positive = present[1];
        full_intercept[negative] = 0.0;
        full_coef[positive * d..(positive + 1) * d].copy_from_slice(&coef);
        full_intercept[positive] = intercept[0];
    } else {
        for (row, &slot) in present.iter().enumerate() {
            full_coef[slot * d..(slot + 1) * d].copy_from_slice(&coef[row * d..(row + 1) * d]);
            full_intercept[slot] = intercept[row];
        }
    }
    (full_coef, full_intercept)
}

#[allow(clippy::type_complexity)]
fn score_val(
    sample: &Sample,
    d: usize,
    k: usize,
    coef: &[f32],
    intercept: &[f32],
) -> Result<(Option<f64>, Option<f64>, Option<u32>), Error> {
    let n = sample.val_y.len();
    if n == 0 {
        return Ok((None, None, None));
    }
    let pred = predict_index(&sample.val_x, n, d, coef, intercept);
    Ok((
        Some(rate(&sample.val_y, &pred)),
        Some(macro_f1(&sample.val_y, &pred, k)),
        Some(n as u32),
    ))
}

fn lbfgs(x: &[f64], y: &[usize], n: usize, d: usize, rows: usize, c: f64) -> Result<(Vec<f32>, Vec<f32>, usize), Error> {
    let dof = d + 1;
    let m = rows * dof;
    let mut objective = LogregObjective::new(x, y, d, rows, 1.0 / (c * n as f64))?;
    let mut w = vec![0.; m];
    let (mut loss, mut grad) = objective.loss_grad(&w)?;
    let mut steps: Vec<Vec<f64>> = Vec::new();
    let mut deltas: Vec<Vec<f64>> = Vec::new();
    let mut rho = Vec::with_capacity(HISTORY);
    // Count solver-owned numeric buffers. GEMM packing is private to the backend.
    let scratch = objective.scratch_bytes() + rho.capacity() * 8;
    let mut peak = scratch + 2 * m * 8;
    for _ in 0..MAX_ITER {
        if grad.iter().fold(0.0_f64, |best, value| best.max(value.abs())) < TOL {
            break;
        }
        let mut dir = lbfgs_dir(&grad, &steps, &deltas, &rho);
        if dot(&grad, &dir) >= 0.0 {
            for (slot, value) in dir.iter_mut().zip(&grad) {
                *slot = -value;
            }
        }
        let slope = dot(&grad, &dir);
        // At line search: w, grad, direction, trial weights and trial gradient.
        peak = peak.max(scratch + (5 + steps.len() * 2) * m * 8);
        let Some((step, next_loss, next_grad)) = armijo(&mut objective, &w, &dir, loss, slope)? else {
            break;
        };
        for (weight, change) in w.iter_mut().zip(&mut dir) {
            *change *= step;
            *weight += *change;
            if !weight.is_finite() {
                return Err(Error::NonFinite("non-finite input"));
            }
        }
        for (prev, next) in grad.iter_mut().zip(&next_grad) {
            *prev = next - *prev;
        }
        let curvature = dot(&grad, &dir);
        if curvature > 1e-12 {
            if steps.len() == HISTORY {
                steps.remove(0);
                deltas.remove(0);
                rho.remove(0);
            }
            rho.push(1.0 / curvature);
            steps.push(dir);
            deltas.push(grad);
        }
        loss = next_loss;
        grad = next_grad;
    }
    let (coef, intercept) = pack(&w, rows, d);
    Ok((coef, intercept, peak))
}

fn lbfgs_dir(grad: &[f64], steps: &[Vec<f64>], deltas: &[Vec<f64>], rho: &[f64]) -> Vec<f64> {
    let mut q = grad.to_vec();
    let h = steps.len();
    let mut alpha = vec![0.0; h];
    for i in (0..h).rev() {
        alpha[i] = rho[i] * dot(&steps[i], &q);
        axpy(&mut q, -alpha[i], &deltas[i]);
    }
    let gamma = if h == 0 {
        1.0
    } else {
        let yy = dot(&deltas[h - 1], &deltas[h - 1]);
        if yy == 0.0 { 1.0 } else { dot(&steps[h - 1], &deltas[h - 1]) / yy }
    };
    for slot in &mut q {
        *slot *= gamma;
    }
    for i in 0..h {
        let beta = rho[i] * dot(&deltas[i], &q);
        axpy(&mut q, alpha[i] - beta, &steps[i]);
    }
    for slot in &mut q {
        *slot = -*slot;
    }
    q
}

fn armijo(
    objective: &mut LogregObjective<'_>,
    w: &[f64],
    dir: &[f64],
    loss: f64,
    slope: f64,
) -> Result<Option<(f64, f64, Vec<f64>)>, Error> {
    let mut trial = vec![0.; w.len()];
    let mut step = 1.0;
    for _ in 0..24 {
        for (slot, (weight, direction)) in trial.iter_mut().zip(w.iter().zip(dir)) {
            *slot = weight + step * direction;
        }
        let bound = loss + 1e-4 * step * slope;
        let try_gradient = step == 1.0
            || match objective.loss_only(&trial) {
                Ok(value) => value <= bound,
                Err(Error::NonFinite(_)) => false,
                Err(err) => return Err(err),
            };
        if try_gradient {
            match objective.loss_grad(&trial) {
                Ok((value, grad)) if value <= bound => return Ok(Some((step, value, grad))),
                Ok(_) | Err(Error::NonFinite(_)) => {}
                Err(err) => return Err(err),
            }
        }
        step *= 0.5;
    }
    Ok(None)
}

struct LogregObjective<'a> {
    chunks: Vec<LossChunk<'a>>,
    rows: usize,
    d: usize,
    n: f64,
    lam: f64,
}

struct LossChunk<'a> {
    x: &'a [f64],
    y: &'a [usize],
    logits: Vec<f64>,
    grad: Vec<f64>,
}

fn block_rows(rows: usize) -> usize {
    // Keep the logit tile within 256 KiB when a single class-score row fits.
    BLOCK_ROWS.min((256 * 1024 / 8 / rows).max(1))
}

impl<'a> LogregObjective<'a> {
    fn new(x: &'a [f64], y: &'a [usize], d: usize, rows: usize, lam: f64) -> Result<Self, Error> {
        let m = rows.saturating_mul(d + 1);
        if m > MAX_BUFFER / 8 {
            return Err(invalid("solver buffer exceeded the dense-Hessian cap"));
        }
        let n = y.len();
        let block = block_rows(rows).min(n);
        let work = x.len().saturating_mul(rows);
        let workers = if work < PARALLEL_WORK {
            1
        } else {
            thread::available_parallelism()
                .map_or(1, usize::from)
                .min(work.div_ceil(PARALLEL_WORK))
                .min(n.div_ceil(block))
                .min((MAX_BUFFER / 8 / (m + block * rows)).max(1))
        };
        let chunk = n.div_ceil(workers);
        let chunks = x
            .chunks(chunk * d)
            .zip(y.chunks(chunk))
            .map(|(x, y)| LossChunk {
                x,
                y,
                logits: vec![0.; block.min(y.len()) * rows],
                grad: vec![0.; m],
            })
            .collect();
        Ok(Self {
            chunks,
            rows,
            d,
            n: n as f64,
            lam,
        })
    }

    fn scratch_bytes(&self) -> usize {
        self.chunks.iter().map(|c| (c.logits.len() + c.grad.len()) * 8).sum()
    }

    fn loss_only(&mut self, w: &[f64]) -> Result<f64, Error> {
        self.evaluate(w, None)
    }

    fn loss_grad(&mut self, w: &[f64]) -> Result<(f64, Vec<f64>), Error> {
        let mut grad = vec![0.; w.len()];
        let loss = self.evaluate(w, Some(&mut grad))?;
        Ok((loss, grad))
    }

    fn evaluate(&mut self, w: &[f64], mut grad: Option<&mut [f64]>) -> Result<f64, Error> {
        let weights = ArrayView2::from_shape((self.rows, self.d + 1), w).unwrap();
        let with_grad = grad.is_some();
        let n = self.n;
        // Join and reduce in input order, independent of worker completion order.
        let loss = if self.chunks.len() == 1 {
            self.chunks[0].evaluate(weights, n, with_grad)
        } else {
            thread::scope(|scope| {
                let workers: Vec<_> = self
                    .chunks
                    .iter_mut()
                    .map(|chunk| scope.spawn(move || chunk.evaluate(weights, n, with_grad)))
                    .collect();
                workers.into_iter().map(|worker| worker.join().unwrap()).sum()
            })
        };
        if let Some(g) = grad.as_deref_mut() {
            g.copy_from_slice(&self.chunks[0].grad);
            for chunk in &self.chunks[1..] {
                axpy(g, 1., &chunk.grad);
            }
        }
        let mut penalty = 0.;
        for (c, row) in w.chunks_exact(self.d + 1).enumerate() {
            for (j, &value) in row[..self.d].iter().enumerate() {
                penalty += value * value;
                if let Some(g) = grad.as_deref_mut() {
                    g[c * (self.d + 1) + j] += self.lam * value;
                }
            }
        }
        let value = loss / n + 0.5 * self.lam * penalty;
        if !value.is_finite() || grad.is_some_and(|g| g.iter().any(|v| !v.is_finite())) {
            return Err(Error::NonFinite("non-finite input"));
        }
        Ok(value)
    }
}

impl LossChunk<'_> {
    fn evaluate(&mut self, weights: ArrayView2<'_, f64>, n: f64, with_grad: bool) -> f64 {
        let d = weights.ncols() - 1;
        let rows = weights.nrows();
        let block = self.logits.len() / rows;
        let mut loss = 0.;
        if with_grad {
            self.grad.fill(0.);
        }
        let mut gradient = ArrayViewMut2::from_shape(weights.dim(), &mut self.grad).unwrap();
        for (x, labels) in self.x.chunks(block * d).zip(self.y.chunks(block)) {
            let x = ArrayView2::from_shape((labels.len(), d), x).unwrap();
            let scores = &mut self.logits[..labels.len() * rows];
            let mut z = ArrayViewMut2::from_shape((labels.len(), rows), &mut *scores).unwrap();
            general_mat_mul(1., &x, &weights.slice(s![.., ..d]).t(), 0., &mut z);
            for (row, &label) in scores.chunks_exact_mut(rows).zip(labels) {
                if rows == 1 {
                    let z = row[0] + weights[[0, d]];
                    loss += softplus(z) - label as f64 * z;
                    if with_grad {
                        row[0] = (sigmoid(z) - label as f64) / n;
                        gradient[[0, d]] += row[0];
                    }
                } else {
                    for (z, b) in row.iter_mut().zip(weights.column(d)) {
                        *z += b;
                    }
                    let target = row[label];
                    let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let mut sum = 0.;
                    for z in &mut *row {
                        *z = (*z - max).exp();
                        sum += *z;
                    }
                    loss += (max - target) + sum.ln();
                    if with_grad {
                        for (c, z) in row.iter_mut().enumerate() {
                            *z = (*z / sum - usize::from(c == label) as f64) / n;
                            gradient[[c, d]] += *z;
                        }
                    }
                }
            }
            if with_grad {
                let residual = ArrayView2::from_shape((labels.len(), rows), &*scores).unwrap();
                general_mat_mul(1., &residual.t(), &x, 1., &mut gradient.slice_mut(s![.., ..d]));
            }
        }
        loss
    }
}

fn pack(w: &[f64], rows: usize, d: usize) -> (Vec<f32>, Vec<f32>) {
    let dof = d + 1;
    let mut coef = Vec::with_capacity(rows * d);
    let mut intercept = Vec::with_capacity(rows);
    for row in 0..rows {
        for col in 0..d {
            coef.push(w[row * dof + col] as f32);
        }
        intercept.push(w[row * dof + d] as f32);
    }
    (coef, intercept)
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

fn axpy(target: &mut [f64], scale: f64, other: &[f64]) {
    for (slot, value) in target.iter_mut().zip(other) {
        *slot += scale * value;
    }
}

fn softplus(z: f64) -> f64 {
    if z >= 0.0 {
        z + (1.0 + (-z).exp()).ln()
    } else {
        (1.0 + z.exp()).ln()
    }
}

fn newton(x: &[f64], y: &[usize], n: usize, d: usize, rows: usize, c: f64) -> Result<(Vec<f32>, Vec<f32>), Error> {
    let dof = d + 1;
    let mut w = vec![0.0; rows * dof];
    let lam = 1.0 / (c * n as f64);
    for _ in 0..MAX_ITER {
        let (grad, hess) = derivatives(x, y, n, d, rows, &w, lam)?;
        if grad.iter().map(|v| v.abs()).fold(0.0, f64::max) < TOL {
            break;
        }
        let mut h = hess;
        let mut g = grad;
        let m = g.len();
        for i in 0..m {
            h[i * m + i] += 1e-12;
        }
        eliminate(&mut h, &mut g)?;
        for (slot, step) in w.iter_mut().zip(g) {
            *slot -= step;
            if !slot.is_finite() {
                return Err(Error::NonFinite("non-finite input"));
            }
        }
    }
    let mut coef = Vec::with_capacity(rows * d);
    let mut intercept = Vec::with_capacity(rows);
    for row in 0..rows {
        for col in 0..d {
            coef.push(w[row * dof + col] as f32);
        }
        intercept.push(w[row * dof + d] as f32);
    }
    Ok((coef, intercept))
}

fn derivatives(x: &[f64], y: &[usize], n: usize, d: usize, rows: usize, w: &[f64], lam: f64) -> Result<(Vec<f64>, Vec<f64>), Error> {
    let dof = d + 1;
    let m = rows * dof;
    let mut grad = vec![0.0; m];
    let mut hess = vec![0.0; m * m];
    if rows == 1 {
        for i in 0..n {
            let row = &x[i * d..(i + 1) * d];
            let z = logit(row, &w[..dof]);
            let p = sigmoid(z);
            let diff = (p - y[i] as f64) / n as f64;
            let h = p * (1.0 - p) / n as f64;
            for j in 0..d {
                grad[j] += diff * row[j];
                for t in 0..d {
                    hess[j * m + t] += h * row[j] * row[t];
                }
                hess[j * m + d] += h * row[j];
                hess[d * m + j] += h * row[j];
            }
            grad[d] += diff;
            hess[d * m + d] += h;
        }
        for j in 0..d {
            grad[j] += lam * w[j];
            hess[j * m + j] += lam;
        }
        return Ok((grad, hess));
    }
    let mut prob = vec![0.0; n * rows];
    for i in 0..n {
        let row = &x[i * d..(i + 1) * d];
        let mut max = f64::NEG_INFINITY;
        for c in 0..rows {
            let z = logit(row, &w[c * dof..(c + 1) * dof]);
            prob[i * rows + c] = z;
            max = max.max(z);
        }
        let mut sum = 0.0;
        for c in 0..rows {
            let e = (prob[i * rows + c] - max).exp();
            prob[i * rows + c] = e;
            sum += e;
        }
        if sum == 0.0 || !sum.is_finite() {
            return Err(Error::NonFinite("non-finite input"));
        }
        for c in 0..rows {
            prob[i * rows + c] /= sum;
        }
    }
    for i in 0..n {
        let row = &x[i * d..(i + 1) * d];
        for c in 0..rows {
            let p = prob[i * rows + c];
            let diff = (p - usize::from(y[i] == c) as f64) / n as f64;
            let base = c * dof;
            for j in 0..d {
                grad[base + j] += diff * row[j];
            }
            grad[base + d] += diff;
            for e in 0..rows {
                let weight = p * (f64::from(c == e) - prob[i * rows + e]) / n as f64;
                let other = e * dof;
                for j in 0..d {
                    for t in 0..d {
                        hess[(base + j) * m + other + t] += weight * row[j] * row[t];
                    }
                    hess[(base + j) * m + other + d] += weight * row[j];
                    hess[(base + d) * m + other + j] += weight * row[j];
                }
                hess[(base + d) * m + other + d] += weight;
            }
        }
    }
    for c in 0..rows {
        for j in 0..d {
            let slot = c * dof + j;
            grad[slot] += lam * w[slot];
            hess[slot * m + slot] += lam;
        }
    }
    Ok((grad, hess))
}

fn logit(row: &[f64], w: &[f64]) -> f64 {
    let d = row.len();
    let mut z = w[d];
    for (value, weight) in row.iter().zip(w) {
        z += value * weight;
    }
    z
}

fn sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let e = z.exp();
        e / (1.0 + e)
    }
}

fn eliminate(h: &mut [f64], g: &mut [f64]) -> Result<(), Error> {
    let n = g.len();
    for col in 0..n {
        let mut pivot = col;
        let mut best = h[col * n + col].abs();
        for row in col + 1..n {
            let value = h[row * n + col].abs();
            if value > best {
                best = value;
                pivot = row;
            }
        }
        if best < 1e-18 {
            return Err(invalid("linear system is singular"));
        }
        if pivot != col {
            for j in 0..n {
                h.swap(col * n + j, pivot * n + j);
            }
            g.swap(col, pivot);
        }
        let diag = h[col * n + col];
        for row in col + 1..n {
            let factor = h[row * n + col] / diag;
            for j in col + 1..n {
                let update = factor * h[col * n + j];
                h[row * n + j] -= update;
            }
            g[row] -= factor * g[col];
        }
    }
    for col in (0..n).rev() {
        let mut acc = g[col];
        for j in col + 1..n {
            acc -= h[col * n + j] * g[j];
        }
        g[col] = acc / h[col * n + col];
    }
    Ok(())
}

fn predict_index(x: &[f64], n: usize, d: usize, coef: &[f32], intercept: &[f32]) -> Vec<usize> {
    let rows = intercept.len();
    let mut out = Vec::with_capacity(n);
    if x.len().saturating_mul(rows) >= PARALLEL_WORK && coef.len() <= MAX_BUFFER / 8 {
        let weights: Vec<_> = coef.iter().copied().map(f64::from).collect();
        let weights = ArrayView2::from_shape((rows, d), &weights).unwrap();
        let block = block_rows(rows).min(n);
        let mut scores = vec![0.; block * rows];
        for chunk in x.chunks(block * d) {
            let len = chunk.len() / d;
            let x = ArrayView2::from_shape((len, d), chunk).unwrap();
            let mut z = ArrayViewMut2::from_shape((len, rows), &mut scores[..len * rows]).unwrap();
            general_mat_mul(1., &x, &weights.t(), 0., &mut z);
            for row in scores[..len * rows].chunks_exact_mut(rows) {
                for (z, &b) in row.iter_mut().zip(intercept) {
                    *z += f64::from(b);
                }
                out.push(if rows == 1 { usize::from(row[0] > 0.) } else { argmax(row) });
            }
        }
        return out;
    }
    for i in 0..n {
        let mut scores = Vec::with_capacity(rows);
        for c in 0..rows {
            let mut score = f64::from(intercept[c]);
            for j in 0..d {
                score += x[i * d + j] * f64::from(coef[c * d + j]);
            }
            scores.push(score);
        }
        // One row is the positive-class logit. A tie at 0 stays on class 0.
        let class = if rows == 1 { usize::from(scores[0] > 0.0) } else { argmax(&scores) };
        out.push(class);
    }
    out
}

fn argmax(row: &[f64]) -> usize {
    row.iter()
        .enumerate()
        .skip(1)
        .fold(0, |best, (index, value)| if *value > row[best] { index } else { best })
}

pub(crate) fn rate(y: &[usize], pred: &[usize]) -> f64 {
    y.iter().zip(pred).filter(|(gold, got)| gold == got).count() as f64 / y.len() as f64
}

pub(crate) fn macro_f1(y: &[usize], pred: &[usize], k: usize) -> f64 {
    let mut sum = 0.0;
    for class in 0..k {
        let mut tp = 0.0;
        let mut fp = 0.0;
        let mut missed = 0.0;
        for (gold, got) in y.iter().zip(pred) {
            if *got == class && *gold == class {
                tp += 1.0;
            } else if *got == class {
                fp += 1.0;
            } else if *gold == class {
                missed += 1.0;
            }
        }
        if tp > 0.0 {
            sum += 2.0 * tp / (2.0 * tp + fp + missed);
        }
    }
    sum / k as f64
}

fn features_bytes() -> Vec<u8> {
    let mut header = br#"{"__metadata__":{"format":"scm-features","schema_version":"1"}}"#.to_vec();
    while header.len() % 8 != 0 {
        header.push(b' ');
    }
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend(header);
    out
}

fn safetensors(meta: &HashMap<String, String>, tensors: &[(&str, &str, Vec<usize>, impl AsRef<[u8]>)]) -> Vec<u8> {
    let mut stored: Vec<usize> = (0..tensors.len()).collect();
    stored.sort_by(|&left, &right| {
        dtype_size(tensors[right].1)
            .cmp(&dtype_size(tensors[left].1))
            .then(tensors[left].0.cmp(tensors[right].0))
    });
    let mut offset_of = vec![0usize; tensors.len()];
    let mut cursor = 0usize;
    for index in &stored {
        offset_of[*index] = cursor;
        cursor += tensors[*index].3.as_ref().len();
    }
    let mut header = String::from("{\"__metadata__\":{");
    let mut keys: Vec<&String> = meta.keys().collect();
    keys.sort_unstable();
    for (index, key) in keys.iter().enumerate() {
        if index > 0 {
            header.push(',');
        }
        header.push_str(&serde_json::to_string(key).expect("key"));
        header.push(':');
        header.push_str(&serde_json::to_string(&meta[*key]).expect("value"));
    }
    header.push('}');
    let mut names: Vec<usize> = (0..tensors.len()).collect();
    names.sort_by(|&left, &right| tensors[left].0.cmp(tensors[right].0));
    for index in names {
        let (name, dtype, shape, data) = &tensors[index];
        let shape_text = shape.iter().map(usize::to_string).collect::<Vec<_>>().join(",");
        let offset = offset_of[index];
        header.push(',');
        header.push_str(&serde_json::to_string(name).expect("name"));
        header.push_str(&format!(
            ":{{\"dtype\":\"{dtype}\",\"shape\":[{shape_text}],\"data_offsets\":[{offset},{}]}}",
            offset + data.as_ref().len()
        ));
    }
    header.push('}');
    let mut bytes = header.into_bytes();
    while bytes.len() % 8 != 0 {
        bytes.push(b' ');
    }
    let mut out = (bytes.len() as u64).to_le_bytes().to_vec();
    out.extend(bytes);
    for index in stored {
        out.extend(tensors[index].3.as_ref());
    }
    out
}

fn dtype_size(dtype: &str) -> usize {
    match dtype {
        "F64" | "I64" => 8,
        "F32" | "I32" => 4,
        _ => 1,
    }
}

fn artifact_id(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut acc = 0u32;
    let mut bits = 0;
    let mut body = Vec::with_capacity(26);
    for byte in digest {
        acc = (acc << 8) | u32::from(byte);
        bits += 8;
        while bits >= 5 && body.len() < 26 {
            bits -= 5;
            body.push(CROCKFORD[((acc >> bits) & 31) as usize]);
        }
    }
    format!("scm-model-{}", String::from_utf8(body).expect("crockford"))
}

/// Finite fill for a class nearest-centroid never saw (`ABSENT_PROTOTYPE`).
const ABSENT_PROTO: f32 = 1.0e15;

/// Defaults match `KNeighborsClassifier`: k=5, uniform weights, minkowski p=2.
/// `reference` stays f64. `targets` are int32 indexes into the full class list.
pub struct KnnTrainer {
    pub n_neighbors: usize,
    pub weights: String,
    pub metric: String,
    pub p: f64,
}

impl Default for KnnTrainer {
    fn default() -> Self {
        Self {
            n_neighbors: 5,
            weights: "uniform".into(),
            metric: "minkowski".into(),
            p: 2.0,
        }
    }
}

impl Trainer for KnnTrainer {
    type Head = KnnHead;

    fn fit(&self, sample: &Sample, seed: i64) -> Result<KnnHead, Error> {
        let _ = seed;
        let (n, d, k) = check(sample, 1.0)?;
        if self.n_neighbors == 0 {
            return Err(invalid("n_neighbors must be at least 1"));
        }
        match self.weights.as_str() {
            "uniform" | "distance" => {}
            other => return Err(invalid(format!("unsupported knn weights {other:?}"))),
        }
        knn_manhattan(&self.metric, self.p)?;
        if present_classes(&sample.y, k).len() < 2 {
            return Err(invalid("single-class training fold"));
        }
        Ok(KnnHead {
            reference: sample.x.clone(),
            targets: sample.y.iter().map(|&label| label as i32).collect(),
            classes: sample.classes.clone(),
            n_neighbors: self.n_neighbors,
            weights: self.weights.clone(),
            metric: self.metric.clone(),
            p: self.p,
            width: d,
            n_train: n,
            peak_bytes: n * d * std::mem::size_of::<f64>(),
        })
    }
}

/// `peak_bytes` is the stored reference. Scoring does not build an `n·n` matrix.
pub struct KnnHead {
    pub reference: Vec<f64>,
    pub targets: Vec<i32>,
    pub classes: Vec<String>,
    pub n_neighbors: usize,
    pub weights: String,
    pub metric: String,
    pub p: f64,
    pub width: usize,
    pub n_train: usize,
    /// Bytes of the stored reference. No distance matrix is built.
    pub peak_bytes: usize,
}

/// Euclidean means and uniform priors. Absent classes are `present=0`.
pub struct PrototypeTrainer {
    pub metric: String,
}

impl Default for PrototypeTrainer {
    fn default() -> Self {
        Self {
            metric: "euclidean".into(),
        }
    }
}

impl Trainer for PrototypeTrainer {
    type Head = PrototypeHead;

    fn fit(&self, sample: &Sample, seed: i64) -> Result<PrototypeHead, Error> {
        let _ = seed;
        let (n, d, k) = check(sample, 1.0)?;
        if self.metric != "euclidean" {
            return Err(invalid(format!("unsupported prototype metric {:?}", self.metric)));
        }
        let present = present_classes(&sample.y, k);
        let n_fit = present.len();
        if n_fit < 2 {
            return Err(invalid("single-class training fold"));
        }
        if (0..d).all(|j| (1..n).all(|i| sample.x[i * d + j] == sample.x[j])) {
            return Err(invalid("all features have zero variance"));
        }
        let mut slot_of = vec![0usize; k];
        for (slot, &class) in present.iter().enumerate() {
            slot_of[class] = slot;
        }
        let mut acc = vec![0.0f64; n_fit * d];
        let mut count = vec![0u32; n_fit];
        for i in 0..n {
            let slot = slot_of[sample.y[i]];
            count[slot] += 1;
            for (dst, value) in acc[slot * d..(slot + 1) * d].iter_mut().zip(&sample.x[i * d..(i + 1) * d]) {
                *dst += value;
            }
        }
        for slot in 0..n_fit {
            let scale = f64::from(count[slot]);
            for value in &mut acc[slot * d..(slot + 1) * d] {
                *value /= scale;
            }
        }
        let mut var = vec![0.0f64; d];
        for i in 0..n {
            let slot = slot_of[sample.y[i]];
            for (j, value) in sample.x[i * d..(i + 1) * d].iter().enumerate() {
                let delta = value - acc[slot * d + j];
                var[j] += delta * delta;
            }
        }
        let denom = n.saturating_sub(n_fit) as f64;
        let std: Vec<f32> = var
            .into_iter()
            .map(|value| {
                let sigma = if denom == 0.0 { 0.0 } else { (value / denom).sqrt() };
                sigma as f32
            })
            .collect();
        let share = (1.0 / n_fit as f64) as f32;
        let mut centroids = vec![ABSENT_PROTO; k * d];
        let mut prior = vec![0.0f32; k];
        let mut flag = vec![0u8; k];
        for (slot, &class) in present.iter().enumerate() {
            for j in 0..d {
                centroids[class * d + j] = acc[slot * d + j] as f32;
            }
            prior[class] = share;
            flag[class] = 1;
        }
        if centroids.iter().chain(&std).any(|value| !value.is_finite()) {
            return Err(Error::NonFinite("non-finite input"));
        }
        Ok(PrototypeHead {
            centroids,
            class_prior: prior,
            present: flag,
            std,
            classes: sample.classes.clone(),
            metric: self.metric.clone(),
            width: d,
            n_train: n,
            peak_bytes: (n_fit * d + d) * std::mem::size_of::<f64>(),
        })
    }
}

pub struct PrototypeHead {
    pub centroids: Vec<f32>,
    pub class_prior: Vec<f32>,
    pub present: Vec<u8>,
    pub std: Vec<f32>,
    pub classes: Vec<String>,
    pub metric: String,
    pub width: usize,
    pub n_train: usize,
    /// Mean buffer plus one variance column. Not a `(d·k)²` matrix.
    pub peak_bytes: usize,
}

pub fn write_knn_artifact(dir: &Path, head: &KnnHead, stamp: &ArtifactStamp) -> Result<(), Error> {
    write_knn_sweep_artifact(dir, head, stamp, None, None, None)
}

/// Write a Knn sweep artifact with its fitted feature pipeline and task.
pub fn write_knn_sweep_artifact(
    dir: &Path,
    head: &KnnHead,
    stamp: &ArtifactStamp,
    features: Option<(&crate::Pipeline, usize)>,
    task: Option<&scm_core::TaskSpec>,
    pair_width: Option<usize>,
) -> Result<(), Error> {
    let mut params = HashMap::new();
    params.insert("classes".into(), class_values(&head.classes));
    params.insert("metric".into(), head.metric.clone().into());
    params.insert("n_neighbors".into(), serde_json::json!(head.n_neighbors));
    params.insert("p".into(), json_real(head.p));
    params.insert("weights".into(), head.weights.clone().into());
    let n = head.n_train;
    let built = manifest(
        stamp,
        head.width,
        n as u32,
        None,
        "knn",
        "knn",
        false,
        &head.classes,
        params,
        HashMap::new(),
        "accuracy",
    );
    commit_sweep(
        dir,
        stamp,
        built,
        &[
            ("reference", "F64", vec![n, head.width], le_f64(&head.reference)),
            ("targets", "I32", vec![n], le_i32(&head.targets)),
        ],
        features,
        task,
        pair_width,
    )
}

pub fn write_prototype_artifact(dir: &Path, head: &PrototypeHead, stamp: &ArtifactStamp) -> Result<(), Error> {
    write_prototype_sweep_artifact(dir, head, stamp, None, None, None)
}

/// Write a Prototype sweep artifact with its fitted feature pipeline and task.
pub fn write_prototype_sweep_artifact(
    dir: &Path,
    head: &PrototypeHead,
    stamp: &ArtifactStamp,
    features: Option<(&crate::Pipeline, usize)>,
    task: Option<&scm_core::TaskSpec>,
    pair_width: Option<usize>,
) -> Result<(), Error> {
    let mut params = HashMap::new();
    params.insert("classes".into(), class_values(&head.classes));
    params.insert("metric".into(), head.metric.clone().into());
    let k = head.class_prior.len();
    let built = manifest(
        stamp,
        head.width,
        head.n_train as u32,
        None,
        "prototype",
        "prototype",
        false,
        &head.classes,
        params,
        HashMap::new(),
        "accuracy",
    );
    commit_sweep(
        dir,
        stamp,
        built,
        &[
            ("centroids", "F32", vec![k, head.width], le_f32(&head.centroids)),
            ("class_prior", "F32", vec![k], le_f32(&head.class_prior)),
            ("present", "U8", vec![k], head.present.clone()),
            ("within_class_std_dev", "F32", vec![head.width], le_f32(&head.std)),
        ],
        features,
        task,
        pair_width,
    )
}

fn knn_manhattan(metric: &str, power: f64) -> Result<bool, Error> {
    if !power.is_finite() {
        return Err(invalid("knn p must be finite"));
    }
    if metric == "euclidean" || (metric == "minkowski" && power == 2.0) {
        Ok(false)
    } else if metric == "manhattan" || (metric == "minkowski" && power == 1.0) {
        Ok(true)
    } else {
        Err(invalid(format!("unsupported knn metric {metric:?}")))
    }
}

fn json_real(value: f64) -> serde_json::Value {
    if value.fract() == 0.0 && value.abs() < i64::MAX as f64 {
        serde_json::Value::from(value as i64)
    } else {
        serde_json::json!(value)
    }
}

pub(crate) fn le_f64(values: &[f64]) -> Vec<u8> {
    values.iter().flat_map(|value| value.to_le_bytes()).collect()
}

fn le_f32(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|value| value.to_le_bytes()).collect()
}

fn le_i32(values: &[i32]) -> Vec<u8> {
    values.iter().flat_map(|value| value.to_le_bytes()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zeros_are_deterministic_and_one_class_is_refused() {
        let sample = Sample {
            x: vec![0.0, 0.0, 1.0, 1.0, 0.2, 1.2, 1.2, 0.1],
            y: vec![0, 0, 1, 1],
            width: 2,
            classes: vec!["neg".into(), "pos".into()],
            val_x: Vec::new(),
            val_y: Vec::new(),
        };
        let trainer = LogregTrainer::default();
        let left = trainer.fit(&sample, 0).unwrap();
        assert_eq!((left.coef.clone(), left.intercept.clone()), {
            let again = trainer.fit(&sample, 7).unwrap();
            (again.coef, again.intercept)
        });
        assert_eq!(left.coef.len(), 2);
        assert!(
            trainer
                .fit(
                    &Sample {
                        y: vec![0, 0, 0, 0],
                        ..sample
                    },
                    0
                )
                .is_err()
        );
    }

    #[test]
    fn absent_classes_are_padded_and_val_is_not_train() {
        let trainer = LogregTrainer::default();
        let mut sample = Sample {
            x: vec![0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0],
            y: vec![0, 0, 2, 2],
            width: 2,
            classes: vec!["a".into(), "b".into(), "c".into()],
            val_x: vec![0.0, 0.0, 1.0, 1.0],
            val_y: vec![2, 0],
        };
        let head = trainer.fit(&sample, 0).unwrap();
        assert_eq!(head.intercept.len(), 3);
        assert!(head.coef[..2].iter().all(|value| *value == 0.0));
        assert_eq!(head.intercept[0], 0.0);
        assert_eq!(head.intercept[1].to_bits(), ABSENT.to_bits());
        let pred = predict_index(&sample.x, 4, 2, &head.coef, &head.intercept);
        assert!(pred.iter().all(|class| *class != 1));
        let multi = Sample {
            x: vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.2, 0.1, 1.2, 0.2],
            y: vec![0, 1, 3, 0, 1, 3],
            width: 2,
            classes: vec!["a".into(), "b".into(), "c".into(), "d".into()],
            val_x: Vec::new(),
            val_y: Vec::new(),
        };
        let gap = trainer.fit(&multi, 3).unwrap();
        assert_eq!(gap.intercept.len(), 4);
        assert_eq!(gap.intercept[2].to_bits(), ABSENT.to_bits());
        assert!(gap.coef[4..6].iter().all(|value| *value == 0.0));
        assert!(gap.val_accuracy.is_none());
        let stamp = ArtifactStamp {
            created_at: "2026-01-15T12:00:00Z".into(),
            fingerprint: "ab".repeat(32),
            dataset: "synthetic".into(),
            version: format!("sha256:{}", "cd".repeat(32)),
        };
        let dir = std::env::temp_dir().join(format!("scm-logreg-pad-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        write_artifact(&dir, &head, &stamp).unwrap();
        let manifest: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("manifest.json")).unwrap()).unwrap();
        assert!(manifest["metrics"].get("train").is_none());
        assert_eq!(manifest["metrics"]["val"]["accuracy"].as_f64(), head.val_accuracy);
        assert_ne!(head.val_accuracy, Some(head.train_accuracy));
        assert_eq!(manifest["dataset"]["n_val"].as_u64(), Some(2));
        sample.val_x.clear();
        sample.val_y.clear();
        let bare = trainer.fit(&sample, 0).unwrap();
        let empty = dir.join("empty");
        write_artifact(&empty, &bare, &stamp).unwrap();
        let manifest: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(empty.join("manifest.json")).unwrap()).unwrap();
        assert_eq!(manifest["metrics"]["val"], serde_json::json!({}));
        assert!(manifest["dataset"].get("n_val").is_none());
        let matrix = ndarray::Array2::from_shape_vec((1, 2), vec![0.0, 0.0]).unwrap();
        let batch = crate::Model::load(&dir).unwrap().predict(matrix.view()).unwrap();
        assert_ne!(batch.labels[0], "b");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn blocked_objective_matches_scalar_loss_and_gradient() {
        let (n, d) = (8009, 251);
        let x: Vec<_> = (0..n * d).map(|i| ((i * 37 % 101) as f64 - 50.) / 128.).collect();
        for rows in [1usize, 3] {
            let y: Vec<_> = (0..n).map(|i| i % rows.max(2)).collect();
            let w: Vec<_> = (0..rows * (d + 1)).map(|i| ((i * 7 % 53) as f64 - 26.) / 128.).collect();
            let lam = 0.3;
            let mut loss = 0.;
            let mut grad = vec![0.; w.len()];
            let mut predictions = Vec::with_capacity(n);
            for (row, &label) in x.chunks_exact(d).zip(&y) {
                let z: Vec<_> = w.chunks_exact(d + 1).map(|weights| logit(row, weights)).collect();
                predictions.push(if rows == 1 { usize::from(z[0] > 0.) } else { argmax(&z) });
                // Binary softmax has an implicit zero logit for the negative class.
                let denom = z.iter().map(|v| v.exp()).sum::<f64>() + usize::from(rows == 1) as f64;
                loss += denom.ln() - if rows == 1 { label as f64 * z[0] } else { z[label] };
                for (c, g) in grad.chunks_exact_mut(d + 1).enumerate() {
                    let target = if rows == 1 { label } else { usize::from(c == label) };
                    let residual = (z[c].exp() / denom - target as f64) / n as f64;
                    axpy(&mut g[..d], residual, row);
                    g[d] += residual;
                }
            }
            loss /= n as f64;
            for (g, weights) in grad.chunks_exact_mut(d + 1).zip(w.chunks_exact(d + 1)) {
                loss += 0.5 * lam * dot(&weights[..d], &weights[..d]);
                axpy(&mut g[..d], lam, &weights[..d]);
            }
            let (coef, bias) = pack(&w, rows, d);
            assert_eq!(predict_index(&x, n, d, &coef, &bias), predictions);
            let mut objective = LogregObjective::new(&x, &y, d, rows, lam).unwrap();
            let (actual, actual_grad) = objective.loss_grad(&w).unwrap();
            assert!((actual - loss).abs() < 1e-11);
            assert_eq!(actual, objective.loss_only(&w).unwrap());
            for (a, b) in actual_grad.iter().zip(grad) {
                assert!((a - b).abs() < 1e-12, "{a} vs {b}");
            }
        }
    }

    #[test]
    fn threaded_fit_is_bit_identical() {
        let (n, d, k) = (2111, 32, 33);
        let mut sample = Sample {
            x: vec![0.; n * d],
            y: (0..n).map(|i| i % k).collect(),
            width: d,
            classes: (0..k).map(|c| c.to_string()).collect(),
            val_x: vec![],
            val_y: vec![],
        };
        for (row, &class) in sample.x.chunks_exact_mut(d).zip(&sample.y) {
            if class < d {
                row[class] = 4.;
            }
        }
        let trainer = LogregTrainer::default();
        let head = trainer.fit(&sample, 0).unwrap();
        let again = trainer.fit(&sample, 0).unwrap();
        assert!(head.train_accuracy > 0.99);
        let bits = |h: &LinearHead| h.coef.iter().chain(&h.intercept).map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&head), bits(&again));
    }

    #[test]
    fn armijo_backtracks_and_converges_on_scaled_features() {
        let x = [-100., -100., -100., -100., 100., 100., 100., 100.];
        let y = [0, 0, 0, 1, 1, 1, 1, 0];
        let mut objective = LogregObjective::new(&x, &y, 1, 1, 1. / 8.).unwrap();
        let w = [0., 0.];
        let (loss, grad) = objective.loss_grad(&w).unwrap();
        let dir = [-grad[0], -grad[1]];
        let (step, next, _) = armijo(&mut objective, &w, &dir, loss, dot(&grad, &dir)).unwrap().unwrap();
        assert!(step < 1. && next < loss);
        let (coef, bias, _) = lbfgs(&x, &y, 8, 1, 1, 1.).unwrap();
        let (_, grad) = objective.loss_grad(&[coef[0] as f64, bias[0] as f64]).unwrap();
        assert!(grad.iter().all(|g| g.abs() < TOL));
    }

    #[test]
    fn non_finite_objective_is_rejected() {
        for rows in [1, 3] {
            let mut objective = LogregObjective::new(&[f64::MAX], &[0], 1, rows, 1.).unwrap();
            let w = vec![2.; rows * 2];
            assert!(matches!(objective.loss_grad(&w), Err(Error::NonFinite(_))));
            assert!(matches!(objective.loss_only(&w), Err(Error::NonFinite(_))));
        }
    }

    #[test]
    fn wide_embedding_uses_lbfgs_and_stays_bounded() {
        const D: usize = 1536;
        const K: usize = 10;
        const N: usize = 20;
        let mut x = vec![0.0; N * D];
        let mut y = vec![0usize; N];
        for i in 0..N {
            let class = i % K;
            y[i] = class;
            x[i * D + class] = 4.0;
        }
        let classes: Vec<String> = (0..K).map(|class| format!("c{class:02}")).collect();
        let sample = || Sample {
            x: x.clone(),
            y: y.clone(),
            width: D,
            classes: classes.clone(),
            val_x: Vec::new(),
            val_y: Vec::new(),
        };
        let before = rss_kib();
        let trainer = LogregTrainer::default();
        let head = trainer.fit(&sample(), 0).unwrap();
        let again = trainer.fit(&sample(), 0).unwrap();
        let after = rss_kib();
        let m = K * (D + 1);
        let dense = m.saturating_mul(m).saturating_mul(8);
        assert!(head.peak_bytes < 200 * 1024 * 1024, "peak {}", head.peak_bytes);
        assert!(head.peak_bytes < dense / 8, "peak {} dense {}", head.peak_bytes, dense);
        assert!(head.train_accuracy >= 0.9, "accuracy {}", head.train_accuracy);
        assert_eq!(head.intercept.len(), K);
        assert_eq!(head.coef, again.coef);
        assert_eq!(head.intercept, again.intercept);
        assert!(
            after.saturating_sub(before) < 200 * 1024,
            "rss grew {} KiB",
            after.saturating_sub(before)
        );
        let stamp = ArtifactStamp {
            created_at: "2026-01-15T12:00:00Z".into(),
            fingerprint: "ab".repeat(32),
            dataset: "synthetic".into(),
            version: format!("sha256:{}", "cd".repeat(32)),
        };
        let root = std::env::temp_dir().join(format!("scm-logreg-wide-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        write_artifact(&root.join("a"), &head, &stamp).unwrap();
        write_artifact(&root.join("b"), &again, &stamp).unwrap();
        for name in ["manifest.json", "head.safetensors", "features.safetensors"] {
            assert_eq!(
                std::fs::read(root.join("a").join(name)).unwrap(),
                std::fs::read(root.join("b").join(name)).unwrap()
            );
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn wide_ridge_uses_the_dual_and_stays_bounded() {
        const D: usize = 1536;
        const K: usize = 10;
        const N: usize = 20;
        let mut x = vec![0.0; N * D];
        let mut y = vec![0usize; N];
        for i in 0..N {
            let class = i % K;
            y[i] = class;
            x[i * D + class] = 4.0;
        }
        let classes: Vec<String> = (0..K).map(|class| format!("c{class:02}")).collect();
        let sample = Sample {
            x: x.clone(),
            y,
            width: D,
            classes,
            val_x: Vec::new(),
            val_y: Vec::new(),
        };
        let before = rss_kib();
        let trainer = RidgeTrainer::default();
        let head = trainer.fit(&sample, 0).unwrap();
        let again = trainer.fit(&sample, 1).unwrap();
        let reg_y: Vec<f64> = (0..N).map(|i| 2.0 * x[i * D] + 0.5).collect();
        let reg = trainer.fit_reg(&x, &reg_y, D).unwrap();
        let after = rss_kib();
        let dense = D * D * 8;
        assert_eq!(head.peak_bytes, N * N * 8, "peak {}", head.peak_bytes);
        assert!(head.peak_bytes < dense / 8);
        assert!(head.train_accuracy >= 0.9, "accuracy {}", head.train_accuracy);
        assert_eq!(head.coef, again.coef);
        assert_eq!(reg.peak_bytes, N * N * 8);
        assert_eq!(reg.intercept.len(), 1);
        let mut err = 0.0;
        let mut var = 0.0;
        let mean = reg_y.iter().sum::<f64>() / N as f64;
        for (i, row) in x.chunks(D).enumerate() {
            let pred = f64::from(reg.intercept[0]) + row.iter().zip(&reg.coef).map(|(a, b)| a * f64::from(*b)).sum::<f64>();
            err += (pred - reg_y[i]).powi(2);
            var += (reg_y[i] - mean).powi(2);
        }
        assert!(1.0 - err / var > 0.99, "r2 {}", 1.0 - err / var);
        assert!(
            after.saturating_sub(before) < 32 * 1024,
            "rss grew {} KiB",
            after.saturating_sub(before)
        );
        let stamp = ArtifactStamp {
            created_at: "2026-01-15T12:00:00Z".into(),
            fingerprint: "ab".repeat(32),
            dataset: "synthetic".into(),
            version: format!("sha256:{}", "cd".repeat(32)),
        };
        let root = std::env::temp_dir().join(format!("scm-ridge-wide-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        write_artifact(&root.join("a"), &head, &stamp).unwrap();
        write_artifact(&root.join("b"), &again, &stamp).unwrap();
        assert_eq!(
            std::fs::read(root.join("a").join("head.safetensors")).unwrap(),
            std::fs::read(root.join("b").join("head.safetensors")).unwrap()
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn ridge_cg_when_both_grams_exceed_the_cap() {
        const N: usize = 1025;
        let mut x = vec![0.0; N * N];
        let mut y = vec![0.0; N];
        for i in 0..N {
            let v = i as f64 * 0.01;
            x[i * N] = v;
            y[i] = 2.0 * v + 0.5;
        }
        let head = RidgeTrainer::default().fit_reg(&x, &y, N).unwrap();
        let dense = N * N * 8;
        assert!(dense > NEWTON_BYTES);
        assert!(head.peak_bytes < NEWTON_BYTES, "peak {}", head.peak_bytes);
        assert!(head.coef[0] > 1.0, "coef0 {}", head.coef[0]);
        assert!(head.coef[1..].iter().all(|v| v.abs() < 1e-3));
    }

    #[test]
    fn cg_coef_errors_when_the_iteration_cap_is_too_small() {
        const N: usize = 1025;
        let mut x = vec![0.0; N * N];
        let mut y = vec![0.0; N];
        for i in 0..N {
            y[i] = (i % 5) as f64;
            for j in 0..N {
                x[i * N + j] = ((i * 3 + j) % 17) as f64;
            }
        }
        let err = match (RidgeTrainer { alpha: 0.0 }).fit_reg_capped(&x, &y, N, 1) {
            Ok(_) => panic!("expected CG to fail"),
            Err(err) => err,
        };
        assert!(err.to_string().contains("did not converge"), "{err}");
    }

    #[test]
    fn cg_coef_errors_when_the_residual_overflows() {
        const N: usize = 1025;
        let mut x = vec![1.0; N * N];
        let mut y = vec![0.0; N];
        x[0] = 1.0e200;
        y[0] = 1.0e200;
        let err = match RidgeTrainer::default().fit_reg(&x, &y, N) {
            Ok(_) => panic!("expected a non-finite residual"),
            Err(err) => err,
        };
        assert!(err.to_string().contains("non-finite"), "{err}");
    }

    #[test]
    fn neighbors_pad_reload_and_refuse_one_class() {
        let knn_rows = Sample {
            x: vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            y: vec![0, 1, 2, 1],
            width: 2,
            classes: vec!["a".into(), "b".into(), "c".into()],
            val_x: vec![0.0, 0.0, 1.0, 1.0],
            val_y: vec![0, 1],
        };
        let knn = KnnTrainer {
            n_neighbors: 1,
            ..KnnTrainer::default()
        };
        let head = knn.fit(&knn_rows, 0).unwrap();
        let euclid = KnnTrainer {
            n_neighbors: 1,
            metric: "euclidean".into(),
            ..KnnTrainer::default()
        };
        assert_eq!(head.reference, euclid.fit(&knn_rows, 4).unwrap().reference);
        assert!(knn.fit(&one_class(&knn_rows), 0).is_err());
        assert!(
            KnnTrainer {
                weights: "rank".into(),
                ..KnnTrainer::default()
            }
            .fit(&knn_rows, 0)
            .is_err()
        );
        let proto_rows = Sample {
            x: vec![0.0, 0.0, 0.1, 0.0, 1.0, 1.0, 1.2, 0.9],
            y: vec![0, 0, 2, 2],
            width: 2,
            classes: vec!["a".into(), "b".into(), "c".into()],
            val_x: vec![0.0, 0.2],
            val_y: vec![0],
        };
        let proto = PrototypeTrainer::default().fit(&proto_rows, 0).unwrap();
        assert_eq!(proto.present, vec![1, 0, 1]);
        assert_eq!(proto.class_prior[1], 0.0);
        assert!(proto.centroids[2..4].iter().all(|value| value.to_bits() == ABSENT_PROTO.to_bits()));
        assert!(PrototypeTrainer::default().fit(&one_class(&proto_rows), 0).is_err());
        let flat = Sample {
            x: vec![1.0; 4],
            y: vec![0, 1],
            width: 2,
            classes: vec!["a".into(), "b".into()],
            val_x: Vec::new(),
            val_y: Vec::new(),
        };
        assert!(PrototypeTrainer::default().fit(&flat, 0).is_err());
        let dir = std::env::temp_dir().join(format!("scm-neighbors-unit-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        write_knn_artifact(&dir.join("knn"), &head, &stamp()).unwrap();
        write_prototype_artifact(&dir.join("proto"), &proto, &stamp()).unwrap();
        let manifest: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("knn/manifest.json")).unwrap()).unwrap();
        assert_eq!(manifest["metrics"]["val"], serde_json::json!({}));
        let query = ndarray::Array2::from_shape_vec((1, 2), vec![0.0, 0.0]).unwrap();
        let scored = crate::Model::load(&dir.join("proto")).unwrap().predict(query.view()).unwrap();
        assert_eq!(scored.labels, vec!["a".to_string()]);
        assert_eq!(scored.probabilities.unwrap()[0][1], 0.0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn wide_neighbors_do_not_build_a_gram() {
        const D: usize = 1536;
        const K: usize = 10;
        const N: usize = 20;
        let mut x = vec![0.0; N * D];
        let mut y = vec![0usize; N];
        for i in 0..N {
            let class = i % K;
            y[i] = class;
            x[i * D + class] = 4.0;
        }
        let classes: Vec<String> = (0..K).map(|class| format!("c{class:02}")).collect();
        let sample = Sample {
            x,
            y,
            width: D,
            classes,
            val_x: Vec::new(),
            val_y: Vec::new(),
        };
        let before = rss_kib();
        let knn = KnnTrainer::default().fit(&sample, 0).unwrap();
        let proto = PrototypeTrainer::default().fit(&sample, 0).unwrap();
        let after = rss_kib();
        let dense = D.saturating_mul(D).saturating_mul(8);
        assert_eq!(knn.peak_bytes, N * D * std::mem::size_of::<f64>());
        assert_eq!(proto.peak_bytes, (K * D + D) * std::mem::size_of::<f64>());
        assert!(knn.peak_bytes < dense / 8 && proto.peak_bytes < dense / 8);
        let grew = after.saturating_sub(before);
        assert!(grew < 64 * 1024, "rss grew {grew} KiB");
    }

    #[test]
    fn linear_svm_ignores_the_seed_and_rejects_a_bad_fit() {
        let sample = Sample {
            x: vec![0.0, 0.0, 0.2, 0.1, 1.0, 1.0, 1.2, 0.8],
            y: vec![0, 0, 1, 1],
            width: 2,
            classes: vec!["neg".into(), "pos".into()],
            val_x: vec![0.1, 0.0, 1.1, 1.0],
            val_y: vec![0, 1],
        };
        let trainer = LinearSvcTrainer::default();
        let head = trainer.fit(&sample, 0).unwrap();
        assert_eq!(head.family, "linear_svc");
        assert_eq!(head.coef.len(), 2);
        assert_eq!((head.coef.clone(), head.intercept.clone()), {
            let again = trainer.fit(&sample, 9).unwrap();
            (again.coef, again.intercept)
        });
        assert_eq!(head.peak_bytes, 3 * 3 * std::mem::size_of::<f64>());
        assert!(head.val_accuracy.is_some());
        assert!(trainer.fit(&one_class(&sample), 0).is_err());
        assert!(LinearSvcTrainer { c: 0.0 }.fit(&sample, 0).is_err());
        let y = vec![0.0, 1.0, 0.2, 1.3];
        let svr = LinearSvrTrainer::default().fit_reg(&sample.x, &y, 2).unwrap();
        assert_eq!(svr.family, "linear_svr");
        assert!(svr.regression);
        assert_eq!(svr.coef, LinearSvrTrainer::default().fit_reg(&sample.x, &y, 2).unwrap().coef);
        assert_eq!(svr.peak_bytes, (2 + 1 + 3 * 4) * std::mem::size_of::<f64>());
        assert!(LinearSvrTrainer { c: -1.0 }.fit_reg(&sample.x, &y, 2).is_err());
        let dir = std::env::temp_dir().join(format!("scm-svm-unit-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        write_artifact(&dir.join("a"), &head, &stamp()).unwrap();
        write_artifact(&dir.join("b"), &trainer.fit(&sample, 3).unwrap(), &stamp()).unwrap();
        for name in ["manifest.json", "head.safetensors", "features.safetensors"] {
            assert_eq!(
                std::fs::read(dir.join("a").join(name)).unwrap(),
                std::fs::read(dir.join("b").join(name)).unwrap()
            );
        }
        let manifest: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("a/manifest.json")).unwrap()).unwrap();
        assert_eq!(manifest["head"]["family"], "linear_svc");
        assert_eq!(manifest["head"]["layout"], "linear");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn linear_svm_errors_when_the_iteration_cap_is_too_small() {
        let x = vec![0.0, 0.0, 0.2, 0.1, 1.0, 1.0, 1.2, 0.8];
        let y = vec![-1.0, -1.0, 1.0, 1.0];
        let err = newton_hinge(&x, &y, 4, 2, 1.0, 1, 3 * 3 * 8).unwrap_err();
        assert_eq!(err.to_string(), "linear svm did not converge");
    }

    #[test]
    fn wide_linear_svm_does_not_build_a_gram() {
        const D: usize = 1536;
        const K: usize = 10;
        const N: usize = 20;
        let mut x = vec![0.0; N * D];
        let mut y = vec![0usize; N];
        let mut target = vec![0.0; N];
        for i in 0..N {
            let class = i % K;
            y[i] = class;
            x[i * D + class] = 4.0;
            target[i] = class as f64;
        }
        let classes: Vec<String> = (0..K).map(|class| format!("c{class:02}")).collect();
        let sample = Sample {
            x: x.clone(),
            y,
            width: D,
            classes,
            val_x: Vec::new(),
            val_y: Vec::new(),
        };
        let before = rss_kib();
        let svc = LinearSvcTrainer::default().fit(&sample, 0).unwrap();
        let svr = LinearSvrTrainer::default().fit_reg(&x, &target, D).unwrap();
        let grew = rss_kib().saturating_sub(before);
        let dense = D.saturating_mul(D).saturating_mul(8);
        assert_eq!(svc.peak_bytes, (D + 1 + 2 * N) * std::mem::size_of::<f64>());
        assert_eq!(svr.peak_bytes, (D + 1 + 3 * N) * std::mem::size_of::<f64>());
        assert!(svc.peak_bytes < dense / 8 && svr.peak_bytes < dense / 8);
        assert!(grew < 64 * 1024, "rss grew {grew} KiB");
    }

    fn one_class(sample: &Sample) -> Sample {
        Sample {
            y: vec![0; sample.y.len()],
            ..copy_sample(sample)
        }
    }

    fn copy_sample(sample: &Sample) -> Sample {
        Sample {
            x: sample.x.clone(),
            y: sample.y.clone(),
            width: sample.width,
            classes: sample.classes.clone(),
            val_x: sample.val_x.clone(),
            val_y: sample.val_y.clone(),
        }
    }

    fn stamp() -> ArtifactStamp {
        ArtifactStamp {
            created_at: "2026-01-15T12:00:00Z".into(),
            fingerprint: "ab".repeat(32),
            dataset: "synthetic".into(),
            version: format!("sha256:{}", "cd".repeat(32)),
        }
    }

    fn rss_kib() -> usize {
        let text = std::fs::read_to_string("/proc/self/status").unwrap();
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                return rest.split_whitespace().next().unwrap().parse().unwrap();
            }
        }
        panic!("VmRSS missing");
    }
}
