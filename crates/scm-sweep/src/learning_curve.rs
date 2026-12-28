//! Few-shot holdout accuracy using the source manifest's training configuration.

use super::{Dataset, FeatureTable, Head, Labels, NumpyRng, class_sample, fit_features, model, score_fold, transform_rows};
use scm_core::{CliError, HeadConfig, ModelManifest, TaskType};
use scm_models::{
    GbdtTrainer, KnnTrainer, LinearSvcTrainer, LogregTrainer, MaxFeatures, MlpTrainer, PrototypeTrainer, RandomForestTrainer, RidgeTrainer, Sample, SvcGamma, SvcKernel, SvcTrainer, Trainer,
    XgbTrainer,
};
use serde::{Serialize, de::DeserializeOwned};
use serde_json::Value;
use std::collections::BTreeMap;

/// Holdout accuracy at one training count per class.
#[derive(Debug, Serialize)]
pub struct Point {
    pub n: usize,
    pub metric: f64,
}

/// Fit the saved classifier configuration afresh for each feasible count.
pub fn compute(table: FeatureTable, manifest: &ModelManifest, counts: &[i64], seed: u64) -> Result<Vec<Point>, CliError> {
    let task = table.task.as_ref();
    if task.is_some_and(|task| task.task_type != TaskType::Classification) || manifest.task.task_type != TaskType::Classification {
        return Err(CliError::not_implemented("learning-curve for non-classification tasks"));
    }
    compute_classification(&classification_data(table)?, manifest, counts, seed)
}

pub(crate) fn compute_classification(data: &Dataset, manifest: &ModelManifest, counts: &[i64], seed: u64) -> Result<Vec<Point>, CliError> {
    let refit = Refit::new(&manifest.head)?;
    let Labels::Class { y, .. } = &data.labels else { unreachable!() };
    let mut groups = BTreeMap::<_, Vec<_>>::new();
    for (row, &code) in y.iter().enumerate() {
        groups.entry(code).or_default().push(row);
    }
    let mut points = Vec::new();
    for &count in counts {
        let count = u64::try_from(count).ok().filter(|&n| n > 0).ok_or_else(|| invalid("curve n must be an int >= 1"))?;
        if groups.is_empty() || groups.values().any(|rows| rows.len() as u64 <= count) {
            continue;
        }
        let n = count as usize;
        let mut rng = NumpyRng::new(seed);
        let mut train = Vec::new();
        let mut holdout = Vec::new();
        for rows in groups.values() {
            let mut order = rows.clone();
            rng.shuffle(&mut order);
            train.extend_from_slice(&order[..n]);
            holdout.extend_from_slice(&order[n..]);
        }
        let features = fit_features(&manifest.features, data, &train).map_err(invalid)?;
        let (x, width) = transform_rows(data, &train, features.as_ref()).map_err(input_error)?;
        let sample = class_sample(data, &train, x, width).map_err(input_error)?;
        let head = refit.fit(&sample, seed, holdout.len())?;
        let metrics = score_fold(&head, data, &holdout, (TaskType::Classification, "accuracy"), features.as_ref()).map_err(input_error)?;
        points.push(Point { n, metric: metrics["accuracy"] });
    }
    Ok(points)
}

pub(crate) fn classification_data(table: FeatureTable) -> Result<Dataset, CliError> {
    let task = table.task.as_ref();
    let present: std::collections::BTreeSet<_> = table.labels.iter().collect();
    let classes: Vec<_> = match task.and_then(|task| task.classes.as_ref()).filter(|classes| !classes.is_empty()) {
        Some(classes) => classes.iter().filter(|name| present.contains(name)).cloned().collect(),
        None => present.into_iter().cloned().collect(),
    };
    let codes: BTreeMap<_, _> = classes.iter().enumerate().map(|(code, name)| (name, code)).collect();
    let mut y = Vec::with_capacity(table.labels.len());
    for label in &table.labels {
        let code = *codes.get(label).ok_or_else(|| invalid(format!("label '{label}' is not in task.classes")))?;
        y.push(code);
    }
    Ok(Dataset {
        x: table.x,
        width: table.width,
        labels: Labels::Class { y, names: classes },
    })
}

fn fit_other(config: &HeadConfig, sample: &Sample, seed: u64, holdout_len: usize) -> Result<Head, CliError> {
    if config.params.contains_key("random_state") {
        return Err(invalid("random_state is set from seed"));
    }
    let p = Params(config);
    let seed = seed as i64;
    let head = match config.family.as_str() {
        "logreg" => LogregTrainer { c: p.get("C", 1.0)? }.fit(sample, seed).map(Head::Linear),
        "ridge" => RidgeTrainer { alpha: p.get("alpha", 1.0)? }.fit(sample, seed).map(Head::Linear),
        "linear_svc" => LinearSvcTrainer { c: p.get("C", 1.0)? }.fit(sample, seed).map(Head::Linear),
        "svc" => SvcTrainer {
            c: p.get("C", 1.0)?,
            kernel: match p.get("kernel", "rbf".to_owned())?.as_str() {
                "rbf" => SvcKernel::Rbf,
                "linear" => SvcKernel::Linear,
                "poly" => SvcKernel::Poly,
                "sigmoid" => SvcKernel::Sigmoid,
                other => return Err(invalid(format!("unsupported svc kernel {other:?}"))),
            },
            gamma: match config.params.get("gamma") {
                None => SvcGamma::Scale,
                Some(value) if value == "scale" => SvcGamma::Scale,
                Some(value) if value == "auto" => SvcGamma::Auto,
                Some(_) => SvcGamma::Value(p.get("gamma", 1.0)?),
            },
            degree: p.get("degree", 3)?,
            coef0: p.get("coef0", 0.0)?,
            tol: p.get("tol", 1e-3)?,
            max_iter: match p.get("max_iter", -1_i64)? {
                -1 => scm_models::LIBSVM_MAX_ITER,
                n => usize::try_from(n).map_err(|_| invalid("invalid svc max_iter"))?,
            },
            probability: p.get("probability", config.kernel_svm_tensors.as_ref().is_some_and(|t| t.prob_a.is_some() && t.prob_b.is_some()))?,
        }
        .fit(sample, seed)
        .map(Head::Svc),
        "knn" => {
            let n_neighbors = p.get("n_neighbors", 5_usize)?;
            let n_train = sample.y.len();
            if n_neighbors > n_train {
                return Err(invalid(format!(
                    "Expected n_neighbors <= n_samples_fit, but n_neighbors = {n_neighbors}, n_samples_fit = {n_train}, n_samples = {holdout_len}"
                )));
            }
            KnnTrainer {
                n_neighbors,
                weights: p.get("weights", "uniform".into())?,
                metric: p.get("metric", "minkowski".into())?,
                p: p.get("p", 2.0)?,
            }
            .fit(sample, seed)
            .map(Head::Knn)
        }
        "prototype" => PrototypeTrainer {
            metric: p.get("metric", "euclidean".into())?,
        }
        .fit(sample, seed)
        .map(Head::Prototype),
        "rf" => RandomForestTrainer {
            n_estimators: p.get("n_estimators", 100)?,
            max_depth: p.get("max_depth", None)?,
            max_features: match config.params.get("max_features") {
                None => MaxFeatures::Sqrt,
                Some(Value::Null) => MaxFeatures::All,
                Some(value) if value == "sqrt" => MaxFeatures::Sqrt,
                Some(value) if value == "log2" => MaxFeatures::Log2,
                Some(value) if value.is_u64() => MaxFeatures::Count(p.get("max_features", 1)?),
                Some(_) => MaxFeatures::Fraction(p.get("max_features", 1.0)?),
            },
            min_samples_split: p.get("min_samples_split", 2)?,
            min_samples_leaf: p.get("min_samples_leaf", 1)?,
            bootstrap: p.get("bootstrap", true)?,
            max_bytes: None,
        }
        .fit(sample, seed)
        .map(Head::Rf),
        "lightgbm" => GbdtTrainer {
            n_estimators: p.get("n_estimators", 100)?,
            num_leaves: p.get("num_leaves", 31)?,
            min_child_samples: p.get("min_child_samples", 20)?,
            learning_rate: p.get("learning_rate", 0.1)?,
            max_bin: p.get("max_bin", 255)?,
            min_child_weight: p.get("min_child_weight", 1e-3)?,
            reg_lambda: p.get("reg_lambda", 0.0)?,
            max_bytes: None,
        }
        .fit(sample, seed)
        .map(|head| Head::Gbdt(head, "lightgbm")),
        "xgboost" => XgbTrainer {
            n_estimators: p.get("n_estimators", 100)?,
            max_depth: p.get("max_depth", 6)?,
            learning_rate: p.get("learning_rate", f64::from(0.3_f32))?,
            max_bin: p.get("max_bin", 256)?,
            min_child_weight: p.get("min_child_weight", 1.0)?,
            reg_lambda: p.get("reg_lambda", 1.0)?,
            gamma: p.get("gamma", 0.0)?,
            max_bytes: None,
        }
        .fit(sample, seed)
        .map(|head| Head::Gbdt(head, "xgboost")),
        family => return Err(CliError::not_implemented(&format!("learning-curve training for {family}"))),
    };
    head.map_err(|err| input_error(model(err)))
}

/// Reject malformed saved MLP settings before dataset import or cache lookup.
pub fn validate_refit(manifest: &ModelManifest) -> Result<(), CliError> {
    if manifest.task.task_type == TaskType::Classification {
        Refit::new(&manifest.head)?;
    }
    Ok(())
}

pub(crate) enum Refit<'a> {
    Mlp(MlpTrainer),
    Other(&'a HeadConfig),
}

impl<'a> Refit<'a> {
    pub(crate) fn new(config: &'a HeadConfig) -> Result<Self, CliError> {
        if config.family == "mlp" {
            let p = Params(config);
            let unknown = config
                .params
                .keys()
                .filter(|key| !matches!(key.as_str(), "hidden" | "hidden_layers" | "epochs" | "lr" | "classes" | "task" | "activations" | "output_link"))
                .min();
            if let Some(key) = unknown {
                return Err(invalid(format!("unknown mlp parameter '{key}'")));
            }
            let defaults = MlpTrainer::default();
            let hidden_layers = p.get("hidden_layers", defaults.hidden_layers)?;
            if hidden_layers == 0 {
                return Err(invalid("mlp hidden_layers must be positive"));
            }
            if let Some(activations) = config.params.get("activations") {
                if !activations.as_array().is_some_and(|a| a.len() == hidden_layers && a.iter().all(|v| v == "relu")) {
                    return Err(invalid(if hidden_layers == 1 {
                        "mlp activations must be [relu]"
                    } else {
                        "mlp requires one relu activation per hidden layer"
                    }));
                }
            }
            if config.params.get("output_link").is_some_and(|v| v != "softmax") {
                return Err(invalid("mlp output_link must be softmax for classification"));
            }
            if config.params.get("task").is_some_and(|v| v != "classification") {
                return Err(invalid("mlp task must be classification"));
            }
            if let Some(classes) = config.params.get("classes") {
                if !classes.as_array().is_some_and(|names| !names.is_empty() && names.iter().all(Value::is_string)) {
                    return Err(invalid("mlp classes must be a non-empty array of strings"));
                }
            }
            let trainer = MlpTrainer {
                hidden_layers,
                hidden: p.get("hidden", defaults.hidden)?,
                epochs: p.get("epochs", defaults.epochs)?,
                lr: p.get("lr", defaults.lr)?,
                ..defaults
            };
            if trainer.hidden == 0 {
                return Err(invalid("mlp hidden must be positive"));
            }
            if trainer.epochs == 0 {
                return Err(invalid("mlp epochs must be positive"));
            }
            if trainer.lr <= 0.0 || !trainer.lr.is_finite() {
                return Err(invalid("mlp lr must be finite and positive"));
            }
            Ok(Self::Mlp(trainer))
        } else {
            Ok(Self::Other(config))
        }
    }

    pub(crate) fn fit(&self, sample: &Sample, seed: u64, holdout_len: usize) -> Result<Head, CliError> {
        match self {
            Self::Mlp(trainer) => trainer.fit(sample, seed as i64).map(Head::Mlp).map_err(|err| CliError::new("TRAIN_FAILED", err.to_string())),
            Self::Other(config) => fit_other(config, sample, seed, holdout_len),
        }
    }
}

struct Params<'a>(&'a HeadConfig);

impl Params<'_> {
    fn get<T: DeserializeOwned>(&self, key: &str, default: T) -> Result<T, CliError> {
        match self.0.params.get(key) {
            Some(value) => serde_json::from_value(value.clone()).map_err(|err| invalid(format!("invalid {} parameter {key}: {err}", self.0.family))),
            None => Ok(default),
        }
    }
}

fn input_error(error: scm_core::Error) -> CliError {
    match error {
        scm_core::Error::Model(message) | scm_core::Error::InvalidInput(message) => invalid(message),
        other => invalid(other.to_string()),
    }
}

fn invalid(message: impl Into<String>) -> CliError {
    CliError::new("INVALID_INPUT", message.into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn refit_recognizes_svc_calibration_tensors() {
        let config = serde_json::from_value(json!({
            "family": "svc", "layout": "kernel_svm", "params": {"kernel": "linear"},
            "kernel_svm_tensors": {"prob_a": "prob_a", "prob_b": "prob_b"},
            "file": "head.safetensors", "sha256": "0".repeat(64)
        }))
        .unwrap();
        let sample = Sample {
            x: vec![-2.0, -1.0, 1.0, 2.0],
            width: 1,
            y: vec![0, 0, 1, 1],
            classes: vec!["ash".into(), "oak".into()],
            val_x: vec![],
            val_y: vec![],
        };
        let Head::Svc(head) = Refit::new(&config).unwrap().fit(&sample, 0, 0).unwrap() else {
            unreachable!()
        };
        assert!(head.predict_with_probabilities(&sample.x, 1).unwrap().1.is_some());
    }
}
