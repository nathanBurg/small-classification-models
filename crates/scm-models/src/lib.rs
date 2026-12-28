//! Portable heads: linear families, kernel `svc`, `prototype`, `knn`, `mlp`, `rf`, `lightgbm`, and fusion concat.

mod binding;
mod error;
mod feature_fit;
mod features;
pub mod filters;
mod forest_train;
mod fusion;
mod gbdt_train;
mod heads;
mod linear;
mod manifest;
mod mlp_train;
mod publish;
mod registry;
pub mod segment;
mod svm_train;
pub mod tabular;
mod tensors;
mod train;
mod xgb_train;

pub use forest_train::{MaxFeatures, RandomForestHead, RandomForestTrainer, write_rf_artifact, write_rf_sweep_artifact};
pub use gbdt_train::{GbdtHead, GbdtTrainer, write_gbdt_artifact, write_gbdt_sweep_artifact};
pub use mlp_train::{MlpHead, MlpInit, MlpTrainer, write_mlp_artifact, write_mlp_sweep_artifact};
pub use svm_train::{
    LIBSVM_MAX_ITER, SvcGamma, SvcHead, SvcKernel, SvcTrainer, SvrHead, SvrTrainer, write_svc_artifact, write_svr_artifact,
};
pub use train::{
    ArtifactStamp, KnnHead, KnnTrainer, LinearHead, LinearSvcTrainer, LinearSvrTrainer, LogregTrainer, PrototypeHead, PrototypeTrainer,
    RidgeTrainer, Sample, Trainer, with_encoder_mode, write_artifact, write_feature_artifact, write_knn_artifact, write_prototype_artifact,
    write_sweep_artifact,
};

pub use xgb_train::XgbTrainer;

pub use binding::ops_cache_token;
pub use error::Error;
pub use features::Pipeline;
pub use linear::{independent_probabilities, probs, softmax};
pub use manifest::load_manifest;
pub use publish::write_artifact_with;
use scm_core::{ModelManifest, TaskType};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::Path;
use tensors::Tensor;

#[derive(Debug, Clone, PartialEq)]
pub struct PredictionBatch {
    pub labels: Vec<String>,
    /// Active labels per input for multilabel classification.
    pub label_sets: Vec<Vec<String>>,
    pub scores: Vec<Vec<f64>>,
    pub probabilities: Option<Vec<Vec<f64>>>,
}

#[derive(Debug)]
pub struct Model {
    pub manifest: ModelManifest,
    pipeline: Pipeline,
    head: HashMap<String, Tensor>,
    tabular: Option<tabular::Tabular>,
}

/// Verify the artifact for refitting without restoring backups or requiring a servable model.
pub fn verify_artifact(dir: &Path) -> Result<ModelManifest, Error> {
    Model::checked(dir, Load::Verify).map(|model| model.manifest)
}

#[derive(PartialEq)]
enum Load {
    Verify,
    Serve,
    Predict,
    Evaluate,
}

impl Model {
    pub fn load(dir: &Path) -> Result<Self, Error> {
        publish::restore_dead_backup(dir)?;
        Self::checked(dir, Load::Serve)
    }

    /// Load a model for evaluation, allowing a single fusion encoder's precomputed vectors.
    pub fn load_for_evaluate(dir: &Path) -> Result<Self, Error> {
        publish::restore_dead_backup(dir)?;
        Self::checked(dir, Load::Evaluate)
    }

    /// Load a portable predictor, including patch classifiers for mask prediction.
    pub fn load_for_predict(dir: &Path) -> Result<Self, Error> {
        publish::restore_dead_backup(dir)?;
        Self::checked(dir, Load::Predict)
    }

    fn checked(dir: &Path, mode: Load) -> Result<Self, Error> {
        let serve = mode != Load::Verify;
        let manifest_path = dir.join("manifest.json");
        publish::refuse_symlink(&manifest_path, "read")?;
        if !manifest_path.is_file() {
            return Err(error::invalid("missing manifest.json"));
        }
        let text = std::fs::read_to_string(manifest_path).map_err(|err| {
            error::invalid(if err.kind() == std::io::ErrorKind::InvalidData {
                "manifest.json is not valid UTF-8"
            } else {
                "could not read manifest.json"
            })
        })?;
        let parsed = manifest::load_manifest(&text)?;
        if matches!(mode, Load::Serve | Load::Evaluate) && parsed.task.task_type == TaskType::Segmentation {
            return Err(Error::Unsupported("segmentation is only supported by predict".into()));
        }
        if parsed.task.task_type == TaskType::Multilabel {
            let classes = linear::classes(&parsed.head.params)?;
            if parsed.head.layout != "linear"
                || parsed.head.family != "logreg"
                || parsed.head.decision_threshold.is_some()
                || parsed.task.classes.as_ref() != Some(&classes)
                || classes.windows(2).any(|pair| pair[0] >= pair[1])
                || classes.iter().any(|name| name.is_empty() || name.contains('|'))
            {
                return Err(error::invalid("expected multilabel logreg with sorted unique classes"));
            }
            linear::thresholds(&parsed.head.params, classes.len())?;
        }
        registry::check_fingerprints(&parsed)?;
        if serve && parsed.portable {
            check_family(&parsed.head.family, &parsed.head.layout)?;
        }
        let tabular = match parsed.encoders.as_slice() {
            [encoder] if encoder.name == "tabular-passthrough" => Some(tabular::Tabular::load(dir, encoder)?),
            encoders => {
                for state in encoders.iter().filter_map(|encoder| encoder.state.as_ref()) {
                    if serve {
                        return Err(Error::Unsupported(
                            "fitted encoder state (tabular) not yet supported in Rust".into(),
                        ));
                    }
                    for name in state.files.keys() {
                        tabular::read_checked(dir, state, name)?;
                    }
                }
                None
            }
        };
        if serve {
            refuse_unservable(&parsed, mode)?;
        }
        let head_name = bare_name(&parsed.head.file)?;
        let head_path = dir.join(head_name);
        let feat_path = dir.join("features.safetensors");
        publish::refuse_symlink(&head_path, "read")?;
        if !head_path.is_file() {
            return Err(error::invalid(format!("missing head file {head_name}")));
        }
        let head_bytes = std::fs::read(&head_path).map_err(|_| error::invalid(format!("could not read {head_name}")))?;
        check_digest(head_name, &head_bytes, &parsed.head.sha256)?;
        if serve && !parsed.portable {
            return Err(error::invalid(
                "model is not portable (pipeline.skops); this loader reads safetensors heads only",
            ));
        }
        publish::refuse_symlink(&feat_path, "read")?;
        if !feat_path.is_file() {
            return Err(error::invalid("missing features.safetensors"));
        }
        let (head, meta) = if parsed.portable {
            tensors::parse(head_name, &head_bytes)?
        } else {
            Default::default()
        };
        if let Some(found) = meta.get("layout").filter(|found| serve && *found != &parsed.head.layout) {
            return Err(error::invalid(format!(
                "{head_name} layout {} does not match manifest layout {}",
                error::python_repr(found),
                error::python_repr(&parsed.head.layout)
            )));
        }
        if serve {
            check_layout_version(&parsed.head.layout, &meta)?;
        }
        for name in if serve { required(&parsed.head.layout)? } else { &[] } {
            if !head.contains_key(*name) {
                return Err(Error::missing(name));
            }
        }
        let feat_bytes = std::fs::read(&feat_path).map_err(|_| error::invalid("could not read features.safetensors"))?;
        if let Some(expected) = meta.get("features_sha256") {
            check_digest("features.safetensors", &feat_bytes, expected)?;
        }
        if let Some(expected) = meta.get("binding_sha256") {
            binding::verify(&parsed, expected)?;
        }
        let (features, _) = tensors::parse("features.safetensors", &feat_bytes)?;
        let pipeline = Pipeline::build(&parsed.features, features);
        Ok(Self {
            manifest: parsed,
            pipeline,
            head,
            tabular,
        })
    }

    /// Whether this model has a fitted single-encoder tabular transform.
    pub fn has_tabular_state(&self) -> bool {
        self.tabular.is_some()
    }

    /// Apply fitted tabular preprocessing and score the resulting embeddings.
    pub fn predict_tabular(&self, rows: &[serde_json::Map<String, serde_json::Value>]) -> Result<PredictionBatch, Error> {
        self.predict(self.encode_tabular(rows)?.view())
    }

    /// Apply the saved tabular transform without running the model head.
    pub fn encode_tabular(&self, rows: &[serde_json::Map<String, serde_json::Value>]) -> Result<ndarray::Array2<f64>, Error> {
        let encoder = self
            .tabular
            .as_ref()
            .ok_or_else(|| error::invalid("tabular encoder state is missing"))?;
        encoder.encode(rows)
    }

    pub fn is_pair(&self) -> bool {
        self.manifest.features.iter().any(|op| op.op == "pair_abs_diff_product_cosine")
    }

    pub fn predict(&self, x: ndarray::ArrayView2<f64>) -> Result<PredictionBatch, Error> {
        if self.is_pair() {
            return Err(error::invalid("pair model: use predict_pairs(left, right) or predict_pair_items"));
        }
        let (n, d) = x.dim();
        if n == 0 || d == 0 {
            return Err(error::shape("empty input"));
        }
        let expect: usize = self.manifest.encoders.iter().map(|e| e.dim as usize).sum();
        if !self.manifest.encoders.is_empty() && expect != d {
            return Err(error::shape(format!("dim {d} != encoder dim {expect}")));
        }
        let mut flat = finite_rows(x)?;
        if self.manifest.encoders.len() > 1 {
            let dims: Vec<u32> = self.manifest.encoders.iter().map(|enc| enc.dim).collect();
            flat = fusion::l2_blocks(&flat, &dims)?;
        }
        self.finish(&flat, d)
    }

    pub fn predict_pairs(&self, left: ndarray::ArrayView2<f64>, right: ndarray::ArrayView2<f64>) -> Result<PredictionBatch, Error> {
        if !self.is_pair() {
            return Err(error::invalid("model has no pair feature op"));
        }
        if self.manifest.encoders.len() != 1 {
            return Err(error::invalid("predict_pairs supports exactly one encoder"));
        }
        let (n, d) = left.dim();
        let (n_right, d_right) = right.dim();
        if n != n_right {
            return Err(error::invalid("pair embeddings have different row counts"));
        }
        if d != d_right {
            return Err(error::invalid("pair embeddings have different widths"));
        }
        let dim = self.manifest.encoders[0].dim as usize;
        if n == 0 || d == 0 || d != dim {
            return Err(error::invalid(format!("pair embeddings must be finite and shaped [n, {dim}]")));
        }
        let (paired, width) = pair_features(&finite_rows(left)?, &finite_rows(right)?, d)?;
        self.finish(&paired, width)
    }

    fn finish(&self, flat: &[f64], d: usize) -> Result<PredictionBatch, Error> {
        let (features, width) = self.pipeline.apply(flat, d)?;
        // Ranking, anomaly, similarity, and quality scoring are pointwise regression
        // in artifact.py (`_AS_REGRESSION`).
        let task = match self.manifest.task.task_type {
            TaskType::Classification | TaskType::Segmentation => "classification",
            TaskType::Multilabel => "multilabel",
            TaskType::Regression
            | TaskType::Reranking
            | TaskType::RelevanceScoring
            | TaskType::AnomalyDetection
            | TaskType::Similarity
            | TaskType::QualityScoring => "regression",
        };
        let spec = &self.manifest.head;
        let mut batch = match spec.layout.as_str() {
            "linear" => linear::predict(&features, width, &self.head, &spec.params, &spec.family, task)?,
            layout => heads::predict(&features, width, &self.head, &spec.params, layout, task)?,
        };
        // A stored cut relabels only. Probabilities and scores stay on the default path.
        if let Some(cut) = spec.decision_threshold.as_ref().filter(|cut| cut.met && cut.threshold.is_some()) {
            apply_decision_threshold(&mut batch, &spec.params, cut)?;
        }
        Ok(batch)
    }
}

fn apply_decision_threshold(
    batch: &mut PredictionBatch,
    params: &HashMap<String, serde_json::Value>,
    cut: &scm_core::DecisionThreshold,
) -> Result<(), Error> {
    let Some(threshold) = cut.threshold else { return Ok(()) };
    let classes = params
        .get("classes")
        .and_then(|value| value.as_array())
        .ok_or_else(|| error::invalid("decision threshold requires binary classification"))?;
    let classes: Vec<&str> = classes
        .iter()
        .map(|value| value.as_str())
        .collect::<Option<_>>()
        .ok_or_else(|| error::invalid("decision threshold requires binary classification"))?;
    if classes.len() != 2 {
        return Err(error::invalid("decision threshold requires binary classification"));
    }
    let positive = classes
        .iter()
        .position(|name| *name == cut.positive_class)
        .ok_or_else(|| error::invalid("decision threshold positive class is not in params.classes"))?;
    let negative = 1 - positive;
    let probabilities = batch
        .probabilities
        .as_ref()
        .ok_or_else(|| error::invalid("stored decision threshold needs class probabilities"))?;
    if probabilities.len() != batch.labels.len() {
        return Err(error::invalid("stored decision threshold needs class probabilities"));
    }
    let mut chosen = Vec::with_capacity(probabilities.len());
    for row in probabilities {
        let probability = row
            .get(positive)
            .copied()
            .filter(|value| value.is_finite())
            .ok_or_else(|| error::invalid("stored decision threshold needs a finite positive-class probability"))?;
        chosen.push(if probability >= threshold { positive } else { negative });
    }
    for (label, class) in batch.labels.iter_mut().zip(chosen) {
        if label != classes[class] {
            *label = classes[class].to_string();
        }
    }
    Ok(())
}

fn finite_rows(x: ndarray::ArrayView2<f64>) -> Result<Vec<f64>, Error> {
    let mut flat = Vec::with_capacity(x.len());
    for value in x.iter() {
        if !value.is_finite() {
            return Err(Error::NonFinite("non-finite input"));
        }
        flat.push(*value);
    }
    Ok(flat)
}

/// `|left-right|`, elementwise product, then cosine. A zero vector has cosine 0.
/// The stack is rounded to float32, matching `pair_features`.
pub fn pair_features(left: &[f64], right: &[f64], width: usize) -> Result<(Vec<f64>, usize), Error> {
    if width == 0 || left.is_empty() || left.len() != right.len() || left.len() % width != 0 {
        return Err(error::invalid("pair embeddings must be non-empty and the same shape"));
    }
    let paired = pair_rows(left, right, width);
    if paired.iter().any(|value| !value.is_finite()) {
        return Err(Error::NonFinite("feature matrix contains NaN or infinity"));
    }
    Ok((paired, width * 2 + 1))
}

/// Transform aligned rows after shape validation.
fn pair_rows(left: &[f64], right: &[f64], d: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(left.len() / d * (d * 2 + 1));
    for (a, b) in left.chunks(d).zip(right.chunks(d)) {
        let mut norm_a = 0.0;
        let mut norm_b = 0.0;
        let mut dot = 0.0;
        for (x, y) in a.iter().zip(b) {
            norm_a += x * x;
            norm_b += y * y;
            dot += x * y;
            out.push((x - y).abs());
        }
        for (x, y) in a.iter().zip(b) {
            out.push(x * y);
        }
        let denom = norm_a.sqrt() * norm_b.sqrt();
        out.push(if denom > 0.0 { dot / denom } else { 0.0 });
    }
    for value in &mut out {
        *value = f64::from(*value as f32);
    }
    out
}

fn required(layout: &str) -> Result<&'static [&'static str], Error> {
    Ok(match layout {
        "linear" => &["coef", "intercept"],
        "kernel_svm" => &["dual_coef", "intercept", "n_support", "support_vectors"],
        "knn" => &["reference", "targets"],
        "prototype" => &["centroids", "class_prior", "present", "within_class_std_dev"],
        "mlp" => &["layers.0.weight", "layers.0.bias", "layers.1.weight", "layers.1.bias"],
        "trees" => &["feature", "threshold", "left", "right", "value", "tree_offsets"],
        "lightgbm" => &["feature", "threshold", "left", "right", "value", "tree_offsets", "init"],
        other => return Err(error::invalid(format!("unsupported head layout {other}"))),
    })
}

fn check_layout_version(layout: &str, meta: &HashMap<String, String>) -> Result<(), Error> {
    if layout != "mlp" && layout != "trees" && layout != "lightgbm" {
        return Ok(());
    }
    match meta.get("layout_version").map(String::as_str).filter(|v| !v.is_empty()) {
        Some("1") => Ok(()),
        Some(found) => Err(error::invalid(format!(
            "{layout} layout_version {} is not supported; expected '1'",
            error::python_repr(found)
        ))),
        None => Err(error::invalid(format!("{layout} layout is missing layout_version"))),
    }
}

fn check_family(family: &str, layout: &str) -> Result<(), Error> {
    match (family, layout) {
        ("logreg" | "ridge" | "linear_svc" | "linear_svr", "linear")
        | ("svc" | "svr", "kernel_svm")
        | ("knn", "knn")
        | ("prototype", "prototype")
        | ("mlp", "mlp")
        | ("rf", "trees")
        | ("lightgbm" | "xgboost", "lightgbm") => Ok(()),
        (family, _) => Err(Error::UnknownFamily(family.to_string())),
    }
}

fn refuse_unservable(manifest: &ModelManifest, mode: Load) -> Result<(), Error> {
    // Evaluate can supply a single fusion encoder's already concatenated vector.
    let prefused = mode == Load::Evaluate && manifest.encoders.len() == 1;
    let shell = !prefused && manifest.encoders.iter().any(|enc| enc.name == "fusion");
    if shell || manifest.features.iter().any(|op| op.op == "fusion") {
        return Err(Error::Unsupported("fusion model is not servable in Rust yet".into()));
    }
    Ok(())
}

fn check_digest(file: &str, bytes: &[u8], expected: &str) -> Result<(), Error> {
    let actual = hex::encode(Sha256::digest(bytes));
    if actual == expected {
        Ok(())
    } else {
        Err(Error::DigestMismatch {
            file: file.into(),
            expected: expected.into(),
            actual,
        })
    }
}

fn bare_name(name: &str) -> Result<&str, Error> {
    let bad = name.is_empty() || name.contains(['/', '\\']) || name == "." || name == "..";
    if bad {
        Err(error::invalid("head.file must be a bare file name"))
    } else {
        Ok(name)
    }
}

pub use svm_train::{write_svc_sweep_artifact, write_svr_sweep_artifact};
pub use train::{write_knn_sweep_artifact, write_prototype_sweep_artifact};
