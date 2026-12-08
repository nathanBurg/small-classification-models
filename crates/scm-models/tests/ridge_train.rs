//! Holdout labels versus sklearn `RidgeClassifier`, and R2/MSE versus `Ridge`.
//! `docs/cli.md` and `tests/parity.rs` (`ATOL`) both use `1e-5`.

use scm_models::{ArtifactStamp, RidgeTrainer, Sample, Trainer, write_artifact};
use serde_json::Value;
use std::path::{Path, PathBuf};

fn expected() -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/ridge_train/expected.json");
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

fn stamp() -> ArtifactStamp {
    ArtifactStamp {
        created_at: "2026-01-15T12:00:00Z".into(),
        fingerprint: "ab".repeat(32),
        dataset: "synthetic".into(),
        version: format!("sha256:{}", "cd".repeat(32)),
    }
}

fn same_bytes(left: &Path, right: &Path) {
    for name in ["manifest.json", "head.safetensors", "features.safetensors"] {
        assert_eq!(std::fs::read(left.join(name)).unwrap(), std::fs::read(right.join(name)).unwrap());
    }
}

fn r2_mse(gold: &[f64], pred: &[f64]) -> (f64, f64) {
    let mean = gold.iter().sum::<f64>() / gold.len() as f64;
    let mut err = 0.0;
    let mut var = 0.0;
    for (g, p) in gold.iter().zip(pred) {
        err += (p - g).powi(2);
        var += (g - mean).powi(2);
    }
    (1.0 - err / var, err / gold.len() as f64)
}

#[test]
fn holdout_matches_sklearn_and_the_artifact_reloads() {
    let doc = expected();
    assert_eq!(doc["tolerance"].as_f64().unwrap(), 1e-5);
    let root = std::env::temp_dir().join(format!("scm-ridge-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let mark = stamp();
    let trainer = RidgeTrainer::default();
    for case in doc["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        if case["generator"] == "cg1025" {
            cg_1025(&root, &mark, &trainer, case);
            continue;
        }
        let width = case["width"].as_u64().unwrap() as usize;
        let dir = root.join(name);
        let copy = root.join(format!("{name}-b"));
        let eval_x = nums(&case["eval_x"]);
        let matrix = ndarray::Array2::from_shape_vec((eval_x.len() / width, width), eval_x).unwrap();
        if case["task"] == "regression" {
            let x = nums(&case["train_x"]);
            let y = nums(&case["train_y"]);
            let head = trainer.fit_reg(&x, &y, width).unwrap();
            let again = trainer.fit_reg(&x, &y, width).unwrap();
            assert_eq!(head.coef, again.coef);
            write_artifact(&dir, &head, &mark).unwrap();
            write_artifact(&copy, &again, &mark).unwrap();
            same_bytes(&dir, &copy);
            let scores = scm_models::Model::load(&dir).unwrap().predict(matrix.view()).unwrap().scores;
            let pred: Vec<f64> = scores.iter().map(|row| row[0]).collect();
            let (r2, mse) = r2_mse(&nums(&case["eval_y"]), &pred);
            let tol = 1e-5;
            assert!((r2 - case["r2"].as_f64().unwrap()).abs() <= tol, "{name} r2 {r2}");
            assert!((mse - case["mse"].as_f64().unwrap()).abs() <= tol, "{name} mse {mse}");
            continue;
        }
        let sample = Sample {
            x: nums(&case["train_x"]),
            y: indexes(&case["train_y"]),
            width,
            classes: labels_of(&case["classes"]),
            val_x: Vec::new(),
            val_y: Vec::new(),
        };
        let head = trainer.fit(&sample, 0).unwrap();
        let again = trainer.fit(&sample, 3).unwrap();
        assert_eq!(head.coef, again.coef);
        write_artifact(&dir, &head, &mark).unwrap();
        write_artifact(&copy, &again, &mark).unwrap();
        same_bytes(&dir, &copy);
        let got = scm_models::Model::load(&dir).unwrap().predict(matrix.view()).unwrap().labels;
        assert_eq!(got, labels_of(&case["labels"]), "{name}");
    }
    let _ = std::fs::remove_dir_all(&root);
}

/// Same mix as `cg_entry` in `ridge_gen.py`.
fn cg1025_entry(i: u32, j: u32) -> f64 {
    let mut mixed = i
        .wrapping_mul(1_000_003)
        .wrapping_add(j.wrapping_mul(1_000_033))
        .wrapping_add(1025u32.wrapping_mul(97));
    mixed ^= mixed >> 16;
    mixed = mixed.wrapping_mul(0x7FEB352D);
    mixed ^= mixed >> 15;
    f64::from(mixed) / 4294967296.0 - 0.5
}

fn cg_1025(root: &Path, mark: &ArtifactStamp, trainer: &RidgeTrainer, case: &Value) {
    let n = case["n"].as_u64().unwrap() as usize;
    let hold = case["holdout"].as_u64().unwrap() as usize;
    let mut x = vec![0.0; n * n];
    let mut y = vec![0.0; n];
    for i in 0..n {
        y[i] = cg1025_entry(i as u32, 7);
        for j in 0..n {
            x[i * n + j] = cg1025_entry(i as u32, j as u32);
        }
    }
    let mut eval_x = vec![0.0; hold * n];
    let mut gold = vec![0.0; hold];
    for i in 0..hold {
        gold[i] = cg1025_entry((n + i) as u32, 7);
        for j in 0..n {
            eval_x[i * n + j] = cg1025_entry((n + i) as u32, j as u32);
        }
    }
    let head = trainer.fit_reg(&x, &y, n).unwrap();
    let dir = root.join("cg_1025");
    write_artifact(&dir, &head, mark).unwrap();
    let matrix = ndarray::Array2::from_shape_vec((hold, n), eval_x).unwrap();
    let scores = scm_models::Model::load(&dir).unwrap().predict(matrix.view()).unwrap().scores;
    let pred: Vec<f64> = scores.iter().map(|row| row[0]).collect();
    let expected = nums(&case["predictions"]);
    let mut max_abs = 0.0f64;
    for (got, want) in pred.iter().zip(&expected) {
        max_abs = max_abs.max((got - want).abs());
    }
    assert!(max_abs <= 1e-5, "cg_1025 pred {max_abs}");
    let (r2, mse) = r2_mse(&gold, &pred);
    assert!((r2 - case["r2"].as_f64().unwrap()).abs() <= 1e-5, "cg_1025 r2 {r2}");
    assert!((mse - case["mse"].as_f64().unwrap()).abs() <= 1e-5, "cg_1025 mse {mse}");
    assert!(head.peak_bytes < 8 * 1024 * 1024, "peak {}", head.peak_bytes);
}
