//! Holdout accuracy and macro-F1 versus sklearn, within the `bench parity` tolerance.
//! `docs/cli.md` and `tests/parity.rs` (`ATOL`) both use `1e-5`.

use scm_models::{ArtifactStamp, LogregTrainer, Sample, Trainer, write_artifact};
use serde_json::Value;
use std::path::PathBuf;

fn expected() -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/logreg_train/expected.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn nums(value: &Value) -> Vec<f64> {
    value.as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect()
}

fn indexes(value: &Value) -> Vec<usize> {
    value.as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect()
}

fn labels_of(value: &Value) -> Vec<String> {
    value.as_array().unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect()
}

fn metrics(gold: &[usize], pred: &[usize], k: usize) -> (f64, f64) {
    let accuracy = gold.iter().zip(pred).filter(|(g, p)| g == p).count() as f64 / gold.len() as f64;
    let mut f1 = 0.0;
    for class in 0..k {
        let mut tp = 0.0;
        let mut other = 0.0;
        for (g, p) in gold.iter().zip(pred) {
            if *p == class && *g == class {
                tp += 1.0;
            } else if *p == class || *g == class {
                other += 1.0;
            }
        }
        if tp > 0.0 {
            f1 += 2.0 * tp / (2.0 * tp + other);
        }
    }
    (accuracy, f1 / k as f64)
}

#[test]
fn holdout_matches_sklearn_and_the_artifact_reloads() {
    let doc = expected();
    let tol = doc["tolerance"].as_f64().unwrap();
    assert_eq!(tol, 1e-5);
    let root = std::env::temp_dir().join(format!("scm-logreg-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    for case in doc["cases"].as_array().unwrap() {
        let width = case["width"].as_u64().unwrap() as usize;
        let names = labels_of(&case["classes"]);
        let sample = Sample {
            x: nums(&case["train_x"]),
            y: indexes(&case["train_y"]),
            width,
            classes: names.clone(),
            val_x: Vec::new(),
            val_y: Vec::new(),
        };
        let trainer = LogregTrainer::default();
        let head = trainer.fit(&sample, 0).unwrap();
        let again = trainer.fit(&sample, 0).unwrap();
        assert_eq!(head.coef, again.coef);
        let stamp = ArtifactStamp {
            created_at: "2026-01-15T12:00:00Z".into(),
            fingerprint: "ab".repeat(32),
            dataset: "synthetic".into(),
            version: format!("sha256:{}", "cd".repeat(32)),
        };
        let dir = root.join(case["name"].as_str().unwrap());
        let copy = root.join(format!("{}-b", case["name"].as_str().unwrap()));
        write_artifact(&dir, &head, &stamp).unwrap();
        write_artifact(&copy, &again, &stamp).unwrap();
        for name in ["manifest.json", "head.safetensors", "features.safetensors"] {
            assert_eq!(std::fs::read(dir.join(name)).unwrap(), std::fs::read(copy.join(name)).unwrap());
        }
        let eval_x = nums(&case["eval_x"]);
        let n = eval_x.len() / width;
        let matrix = ndarray::Array2::from_shape_vec((n, width), eval_x).unwrap();
        let batch = scm_models::Model::load(&dir).unwrap().predict(matrix.view()).unwrap();
        let want = labels_of(&case["labels"]);
        assert_eq!(batch.labels, want);
        let gold = indexes(&case["eval_y"]);
        let pred: Vec<usize> = batch
            .labels
            .iter()
            .map(|label| names.iter().position(|name| name == label).unwrap())
            .collect();
        let (accuracy, f1) = metrics(&gold, &pred, names.len());
        assert!((accuracy - case["accuracy"].as_f64().unwrap()).abs() <= tol, "{}", case["name"]);
        assert!((f1 - case["macro_f1"].as_f64().unwrap()).abs() <= tol, "{}", case["name"]);
    }
    let _ = std::fs::remove_dir_all(&root);
}
