//! Compare train and held-out probabilities or L2 predictions, labels, accuracy,
//! log-loss, R², and per-tree leaf counts and split thresholds against LightGBM.
use scm_models::{ArtifactStamp, GbdtTrainer, Model, Sample, Trainer, write_gbdt_artifact};
use serde_json::Value;
use std::fs;

// The tolerances cover numerical drift in the portable accumulation and objective.
const PRED_TOL: f64 = 1e-12;
const METRIC_TOL: f64 = 1e-12;

fn metrics(p: &[Vec<f64>], y: &[f64], k: usize) -> Vec<f64> {
    if k == 0 {
        let mean = y.iter().sum::<f64>() / y.len() as f64;
        let rss = p.iter().zip(y).map(|(row, &y)| (row[0] - y).powi(2)).sum::<f64>();
        return vec![1.0 - rss / y.iter().map(|v| (v - mean).powi(2)).sum::<f64>()];
    }
    let correct = p.iter().zip(y).filter(|(row, y)| label(row) == **y as usize).count();
    let loss = p.iter().zip(y).map(|(row, &y)| -row[y as usize].ln()).sum::<f64>();
    vec![correct as f64 / y.len() as f64, loss / y.len() as f64]
}

fn label(row: &[f64]) -> usize {
    row.iter().enumerate().reduce(|a, b| if b.1 > a.1 { b } else { a }).unwrap().0
}

#[test]
fn pinned_lightgbm_parity() {
    let cases: Vec<Value> = serde_json::from_slice(include_bytes!("oracle/gbdt.json")).unwrap();
    let root = std::env::temp_dir().join(format!("scm-gbdt-{}", std::process::id()));
    let stamp = ArtifactStamp {
        created_at: "2026-01-15T12:00:00Z".into(),
        fingerprint: "ab".repeat(32),
        dataset: "synthetic".into(),
        version: format!("sha256:{}", "cd".repeat(32)),
    };
    for (i, case) in cases.iter().enumerate() {
        let size = |name: &str| case[name].as_u64().unwrap() as usize;
        let (n, k, rounds) = (size("n"), size("k"), size("rounds"));
        let x: Vec<f64> = serde_json::from_value(case["x"].clone()).unwrap();
        let y: Vec<f64> = serde_json::from_value(case["y"].clone()).unwrap();
        let expected: Vec<Vec<f64>> = serde_json::from_value(case["p"].clone()).unwrap();
        let trees: Vec<Vec<f64>> = serde_json::from_value(case["trees"].clone()).unwrap();
        let sample = Sample {
            x: x[..4 * n].to_vec(),
            y: y[..n].iter().map(|&v| v as usize).collect(),
            width: 4,
            classes: (0..k).map(|c| c.to_string()).collect(),
            val_x: vec![],
            val_y: vec![],
        };
        let trainer = GbdtTrainer {
            n_estimators: rounds,
            ..GbdtTrainer::default()
        };
        let fit = |seed| {
            if k == 0 {
                trainer.fit_reg(&sample.x, &y[..n], 4, seed)
            } else {
                trainer.fit(&sample, seed)
            }
            .unwrap()
        };
        let head = fit(21);
        let result = head.predict(&x, 4).unwrap();
        for range in [0..n, n..y.len()] {
            let actual = &result.scores[range.clone()];
            let reference = &expected[range.clone()];
            let max = actual
                .iter()
                .flatten()
                .zip(reference.iter().flatten())
                .map(|(a, b)| (a - b).abs())
                .fold(0., f64::max);
            let a = metrics(actual, &y[range.clone()], k);
            let b = metrics(reference, &y[range.clone()], k);
            eprintln!("n={n} k={k} rounds={rounds} rows={range:?} max diff={max:.3e} metrics={a:?} oracle={b:?}");
            assert!(max <= PRED_TOL);
            assert!(a.iter().zip(b).all(|(a, b)| (a - b).abs() <= METRIC_TOL));
            if k != 0 {
                assert!(result.labels[range].iter().zip(reference).all(|(a, b)| *a == label(b).to_string()));
            }
        }
        let (dir, other) = (root.join(format!("{i}a")), root.join(format!("{i}b")));
        write_gbdt_artifact(&dir, &head, &stamp).unwrap();
        write_gbdt_artifact(&other, &fit(99), &stamp).unwrap();
        let blob = fs::read(dir.join("head.safetensors")).unwrap();
        assert_eq!(blob, fs::read(other.join("head.safetensors")).unwrap());
        let tensors = safetensors::SafeTensors::deserialize(&blob).unwrap();
        let tensor = |name| tensors.tensor(name).unwrap();
        let ints = |name| {
            tensor(name)
                .data()
                .chunks_exact(4)
                .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        let offsets = ints("tree_offsets");
        let features = ints("feature");
        let thresholds: Vec<_> = tensor("threshold")
            .data()
            .chunks_exact(8)
            .map(|b| f64::from_le_bytes(b.try_into().unwrap()))
            .collect();
        assert_eq!(offsets.len(), trees.len() + 1);
        for (nodes, expected) in offsets.windows(2).zip(trees) {
            let mut actual: Vec<_> = (nodes[0] as usize..nodes[1] as usize)
                .filter(|&j| features[j] >= 0)
                .map(|j| thresholds[j])
                .collect();
            actual.sort_unstable_by(f64::total_cmp);
            assert_eq!(actual.len(), expected.len());
            assert!(
                actual.iter().zip(&expected).all(|(a, b)| (a - b).abs() <= 1e-14),
                "{actual:?} versus {expected:?}"
            );
        }
        let model = Model::load(&dir).unwrap();
        let matrix = ndarray::ArrayView2::from_shape((y.len(), 4), &x).unwrap();
        assert_eq!(result, model.predict(matrix).unwrap());
        let mut params = serde_json::json!({"n_estimators": rounds, "num_leaves": 4, "min_child_samples": 1, "split": "<="});
        if k != 0 {
            params["classes"] = serde_json::json!(sample.classes);
        }
        assert_eq!(serde_json::to_value(&model.manifest.head.params).unwrap(), params);
    }
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn memory_and_absent_class() {
    let trainer = GbdtTrainer {
        max_bytes: Some(1),
        ..GbdtTrainer::default()
    };
    let error = trainer.fit_reg(&[1., 2.], &[0., 1.], 1, 0).unwrap_err();
    assert_eq!(error.to_string(), "gbdt training memory estimate 28556 bytes exceeds cap 1 bytes");
    let mut sample = Sample {
        x: vec![-1., -1., 0., 1., 1.],
        y: vec![0, 0, 0, 2, 2],
        width: 1,
        classes: vec!["a".into(), "b".into(), "c".into()],
        val_x: vec![],
        val_y: vec![],
    };
    let trainer = GbdtTrainer::default();
    let pred = trainer.fit(&sample, 0).unwrap().predict(&sample.x, 1).unwrap();
    assert!(pred.probabilities.unwrap().iter().all(|row| row[1] == 0.0));
    sample.y.fill(0);
    assert_eq!(trainer.fit(&sample, 0).unwrap_err().to_string(), "single-class training fold");
}
