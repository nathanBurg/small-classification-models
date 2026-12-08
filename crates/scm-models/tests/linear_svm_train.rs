//! LinearSVC / LinearSVR versus a tight sklearn oracle.
//!
//! `tests/linear_svm_gen.py` stores `LinearSVC` and `LinearSVR` fit with
//! scikit-learn 1.9 defaults (`squared_hinge` or `epsilon_insensitive` with
//! `epsilon=0`, L2, `intercept_scaling=1`) and `tol=1e-12`, `max_iter=200000`,
//! `random_state=0`. Squared hinge uses primal Newton, at most 64 steps, while
//! the Hessian fits in 8 MiB. Absent-class biases stay the float32 sentinel.
//! Iris and digits margins sit well above the score gap, so labels match exactly.

use scm_models::{ArtifactStamp, LinearSvcTrainer, LinearSvrTrainer, Model, Sample, Trainer, write_artifact};
use serde_json::Value;

fn column(value: &Value) -> Vec<f64> {
    value.as_array().unwrap().iter().map(|item| item.as_f64().unwrap()).collect()
}

fn indexes(value: &Value) -> Vec<usize> {
    column(value).into_iter().map(|item| item as usize).collect()
}

fn max_abs(got: &[f64], expect: &[f64]) -> f64 {
    got.iter().zip(expect).map(|(got, expect)| (got - expect).abs()).fold(0.0, f64::max)
}

fn fitted_max(got: &[f64], expect: &[f64]) -> f64 {
    let sentinel = f64::from(-1.0e30f32);
    let mut gap = 0.0f64;
    for (got, expect) in got.iter().zip(expect) {
        if *expect < -1e20 {
            assert_eq!(got.to_bits(), sentinel.to_bits());
        } else {
            gap = gap.max((got - expect).abs());
        }
    }
    gap
}

fn r2_mse(gold: &[f64], pred: &[f64]) -> (f64, f64) {
    let mean = gold.iter().sum::<f64>() / gold.len() as f64;
    let mut err = 0.0;
    let mut var = 0.0;
    for (gold, pred) in gold.iter().zip(pred) {
        err += (pred - gold).powi(2);
        var += (gold - mean).powi(2);
    }
    (1.0 - err / var, err / gold.len() as f64)
}

#[test]
fn holdout_matches_the_tight_sklearn_oracle() {
    let path = format!("{}/tests/linear_svm_train/expected.json", env!("CARGO_MANIFEST_DIR"));
    let doc: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    assert_eq!(doc["tolerance"].as_f64().unwrap(), 1e-5);
    let root = std::env::temp_dir().join(format!("scm-linear-svm-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let stamp = ArtifactStamp {
        created_at: "2026-01-15T12:00:00Z".into(),
        fingerprint: "ab".repeat(32),
        dataset: "synthetic".into(),
        version: format!("sha256:{}", "cd".repeat(32)),
    };
    for case in doc["cases"].as_array().unwrap() {
        let name = format!("{}-{}", case["family"].as_str().unwrap(), case["name"].as_str().unwrap());
        let width = case["width"].as_u64().unwrap() as usize;
        let c = case["C"].as_f64().unwrap();
        let train_x = column(&case["train_x"]);
        let (dir, copy) = (root.join(&name), root.join(format!("{name}-b")));
        let head = if case["family"] == "linear_svc" {
            let classes: Vec<String> = case["classes"]
                .as_array()
                .unwrap()
                .iter()
                .map(|item| item.as_str().unwrap().into())
                .collect();
            let sample = Sample {
                x: train_x,
                y: indexes(&case["train_y"]),
                width,
                classes,
                val_x: Vec::new(),
                val_y: Vec::new(),
            };
            let trainer = LinearSvcTrainer { c };
            let head = trainer.fit(&sample, 0).unwrap();
            write_artifact(&dir, &head, &stamp).unwrap();
            write_artifact(&copy, &trainer.fit(&sample, 4).unwrap(), &stamp).unwrap();
            head
        } else {
            let trainer = LinearSvrTrainer { c };
            let train_y = column(&case["train_y"]);
            let head = trainer.fit_reg(&train_x, &train_y, width).unwrap();
            write_artifact(&dir, &head, &stamp).unwrap();
            write_artifact(&copy, &trainer.fit_reg(&train_x, &train_y, width).unwrap(), &stamp).unwrap();
            head
        };
        for file in ["manifest.json", "head.safetensors", "features.safetensors"] {
            assert_eq!(
                std::fs::read(dir.join(file)).unwrap(),
                std::fs::read(copy.join(file)).unwrap(),
                "{name}"
            );
        }
        let eval_x = column(&case["eval_x"]);
        let matrix = ndarray::Array2::from_shape_vec((eval_x.len() / width, width), eval_x).unwrap();
        let batch = Model::load(&dir).unwrap().predict(matrix.view()).unwrap();
        let coef: Vec<f64> = head.coef.iter().map(|value| f64::from(*value)).collect();
        let intercept: Vec<f64> = head.intercept.iter().map(|value| f64::from(*value)).collect();
        let coef_gap = max_abs(&coef, &column(&case["coef"]));
        let intercept_gap = fitted_max(&intercept, &column(&case["intercept"]));
        assert!(
            coef_gap.max(intercept_gap) <= 1e-5,
            "{name} coef {coef_gap} intercept {intercept_gap}"
        );
        if case["family"] == "linear_svc" {
            let scores: Vec<f64> = batch.scores.iter().flatten().copied().collect();
            let decision_gap = fitted_max(&scores, &column(&case["decisions"]));
            let labels: Vec<String> = case["labels"]
                .as_array()
                .unwrap()
                .iter()
                .map(|item| item.as_str().unwrap().into())
                .collect();
            assert_eq!(batch.labels, labels, "{name}");
            assert!(decision_gap <= 1e-5, "{name} decision {decision_gap}");
            eprintln!(
                "parity {name} iters={} coef={coef_gap:.3e} intercept={intercept_gap:.3e} decision={decision_gap:.3e}",
                head.n_iter
            );
        } else {
            let pred: Vec<f64> = batch.scores.iter().map(|row| row[0]).collect();
            let expect = column(&case["predictions"]);
            let pred_gap = max_abs(&pred, &expect);
            let (r2, mse) = r2_mse(&column(&case["eval_y"]), &pred);
            assert!(pred_gap <= 1e-5, "{name} pred {pred_gap}");
            assert!((r2 - case["r2"].as_f64().unwrap()).abs() <= 1e-5, "{name} r2 {r2}");
            assert!((mse - case["mse"].as_f64().unwrap()).abs() <= 1e-5, "{name} mse {mse}");
            eprintln!(
                "parity {name} iters={} coef={coef_gap:.3e} intercept={intercept_gap:.3e} pred={pred_gap:.3e} r2={r2:.8} mse={mse:.8e}",
                head.n_iter
            );
        }
    }
    check_full_digits(&doc, &root, &stamp);
    let _ = std::fs::remove_dir_all(&root);
}

#[rustfmt::skip]
fn check_full_digits(doc: &Value, root: &std::path::Path, stamp: &ArtifactStamp) {
    let raw = include_bytes!("linear_svm_train/digits.u8");
    assert_eq!(raw.len(), 1797 * 65);
    let mut x = Vec::with_capacity(1797 * 64);
    let mut y = Vec::with_capacity(1797);
    for row in raw.chunks_exact(65) {
        x.extend(row[..64].iter().map(|pixel| f64::from(*pixel)));
        y.push(usize::from(row[64]));
    }
    let n = y.len();
    let head = LinearSvcTrainer { c: 1.0 }.fit(&Sample { x: x.clone(), y, width: 64, classes: (0..10).map(|c| c.to_string()).collect(), val_x: vec![], val_y: vec![] }, 0).unwrap();
    let spec = &doc["digits1797"];
    let dir = root.join("digits1797");
    write_artifact(&dir, &head, stamp).unwrap();
    let batch = Model::load(&dir).unwrap().predict(ndarray::Array2::from_shape_vec((n, 64), x).unwrap().view()).unwrap();
    let mut hash = 0u64;
    for label in &batch.labels { hash = hash.wrapping_mul(131).wrapping_add(label.parse::<u64>().unwrap() + 1); }
    assert_eq!(hash, spec["label_hash"].as_u64().unwrap(), "digits1797 labels");
    let rows = indexes(&spec["rows"]);
    let got: Vec<f64> = rows.iter().flat_map(|row| batch.scores[*row].clone()).collect();
    let dec_gap = max_abs(&got, &column(&spec["decisions"]));
    let (norms, sums) = (column(&spec["norm"]), column(&spec["coef_sum"]));
    let mut coef_gap = 0.0f64;
    for c in 0..10 {
        let row = &head.coef[c * 64..(c + 1) * 64];
        coef_gap = coef_gap.max((row.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>().sqrt() - norms[c]).abs());
        coef_gap = coef_gap.max((row.iter().map(|v| f64::from(*v)).sum::<f64>() - sums[c]).abs());
    }
    let bias: Vec<f64> = head.intercept.iter().map(|v| f64::from(*v)).collect();
    let bias_gap = max_abs(&bias, &column(&spec["intercept"]));
    eprintln!("parity digits1797 iters={} coef={coef_gap:.3e} intercept={bias_gap:.3e} decision={dec_gap:.3e}", head.n_iter);
    assert_eq!(rows.iter().map(|row| batch.labels[*row].parse::<usize>().unwrap()).collect::<Vec<_>>(), indexes(&spec["labels"]));
    assert!(dec_gap <= 1e-5 && coef_gap <= 1e-5 && bias_gap <= 1e-5, "dec {dec_gap} coef {coef_gap} bias {bias_gap}");
}
