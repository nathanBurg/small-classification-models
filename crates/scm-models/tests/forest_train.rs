use scm_models::{ArtifactStamp, Model, RandomForestTrainer, Sample, Trainer, write_rf_artifact};
use serde_json::Value;
use std::{fs, path::Path};

fn nums(v: &Value) -> Vec<f64> {
    serde_json::from_value(v.clone()).unwrap()
}

fn sample(x: &[f64], y: &[f64], width: usize, k: usize) -> Sample {
    Sample {
        x: x.to_vec(),
        y: y.iter().map(|&v| v as usize).collect(),
        width,
        classes: (0..k).map(|i| i.to_string()).collect(),
        val_x: vec![],
        val_y: vec![],
    }
}

fn mean(x: &[f64]) -> f64 {
    x.iter().sum::<f64>() / x.len() as f64
}

#[test]
fn sklearn_forest_parity() {
    let oracle: Value = serde_json::from_slice(include_bytes!("oracle/forest.json")).unwrap();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("../../target/rf-test-{}", std::process::id()));
    let stamp = ArtifactStamp {
        created_at: "2026-01-15T12:00:00Z".into(),
        fingerprint: "0".repeat(64),
        dataset: "synthetic".into(),
        version: "test".into(),
    };
    for (i, case) in oracle["exact"].as_array().unwrap().iter().enumerate() {
        let (x, y) = (nums(&case["x"]), nums(&case["y"]));
        let trainer = RandomForestTrainer {
            n_estimators: 1,
            bootstrap: false,
            ..RandomForestTrainer::regression()
        };
        let head = if i == 0 {
            trainer.fit(&sample(&x, &y, 2, 3), 0)
        } else {
            trainer.fit_reg(&x, &y, 2, 0)
        }
        .unwrap();
        let dir = root.join(format!("exact-{i}"));
        write_rf_artifact(&dir, &head, &stamp).unwrap();
        let bytes = fs::read(dir.join("head.safetensors")).unwrap();
        let trees = safetensors::SafeTensors::deserialize(&bytes).unwrap();
        for name in ["left", "right", "feature", "threshold", "value"] {
            let tensor = trees.tensor(name).unwrap();
            let got: Vec<f64> = if matches!(name, "threshold" | "value") {
                tensor
                    .data()
                    .chunks_exact(8)
                    .map(|b| f64::from_le_bytes(b.try_into().unwrap()))
                    .collect()
            } else {
                tensor
                    .data()
                    .chunks_exact(4)
                    .map(|b| f64::from(i32::from_le_bytes(b.try_into().unwrap())))
                    .collect()
            };
            assert_eq!(got, nums(&case[name]), "{name} case {i}");
        }
    }

    for case in oracle["cases"].as_array().unwrap() {
        let k = case["k"].as_u64().unwrap() as usize;
        let (x, y) = (nums(&case["x"]), nums(&case["y"]));
        let (train_x, test_x) = x.split_at(360 * 6);
        let (train_y, test_y) = y.split_at(360);
        let data = sample(train_x, train_y, 6, k);
        for (grid, (n_estimators, max_depth)) in [(4, Some(3)), (50, None)].into_iter().enumerate() {
            let defaults = if k == 0 {
                RandomForestTrainer::regression()
            } else {
                RandomForestTrainer::default()
            };
            let trainer = RandomForestTrainer {
                n_estimators,
                max_depth,
                ..defaults
            };
            let fit = |seed| {
                if k == 0 {
                    trainer.fit_reg(train_x, train_y, 6, seed)
                } else {
                    trainer.fit(&data, seed)
                }
                .unwrap()
            };
            let mut metrics = [Vec::new(), Vec::new()];
            for seed in 0..6 {
                let head = fit(seed);
                let pred = head.predict(test_x).unwrap();
                if seed == 0 {
                    let matrix = ndarray::ArrayView2::from_shape((test_y.len(), 6), test_x).unwrap();
                    let dirs = [root.join("a"), root.join("b"), root.join("c")];
                    for (dir, fitted) in dirs.iter().zip([head, fit(0), fit(1)]) {
                        write_rf_artifact(dir, &fitted, &stamp).unwrap();
                    }
                    assert_eq!(pred, Model::load(&dirs[0]).unwrap().predict(matrix).unwrap());
                    for name in ["head.safetensors", "manifest.json"] {
                        let read = |i: usize| fs::read(dirs[i].join(name)).unwrap();
                        assert_eq!(read(0), read(1), "{name}");
                        assert_ne!(read(0), read(2), "{name}");
                    }
                }
                if let Some(p) = pred.probabilities {
                    assert!(p.iter().all(|r| (r.iter().sum::<f64>() - 1.0).abs() < 1e-12));
                    metrics[0]
                        .push(pred.labels.iter().zip(test_y).filter(|(p, y)| **p == y.to_string()).count() as f64 / test_y.len() as f64);
                    metrics[1].push(-mean(
                        &p.iter()
                            .zip(test_y)
                            .map(|(p, &y)| p[y as usize].max(f64::EPSILON).ln())
                            .collect::<Vec<_>>(),
                    ));
                } else {
                    let rss: f64 = pred.scores.iter().zip(test_y).map(|(p, &y)| (p[0] - y).powi(2)).sum();
                    let avg = mean(test_y);
                    metrics[0].push(1.0 - rss / test_y.iter().map(|v| (v - avg).powi(2)).sum::<f64>());
                }
            }
            for (i, sk) in case["metrics"][grid].as_array().unwrap().iter().enumerate() {
                let sk = nums(sk);
                let (reference, rust) = (mean(&sk), mean(&metrics[i]));
                let std = (sk.iter().map(|v| (v - reference).powi(2)).sum::<f64>() / (sk.len() - 1) as f64).sqrt();
                let floor = if i == 1 { 0.04 } else { 0.015 };
                let bound = 3.0 * std / (sk.len() as f64).sqrt() + floor;
                eprintln!(
                    "classes={k} trees={n_estimators} metric={i} rust={rust:.5} sklearn={reference:.5} std={std:.5} bound={bound:.5}"
                );
                assert!((rust - reference).abs() <= bound);
            }
        }
    }
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn bootstrap_weights_and_forest_mean() {
    let trainer = RandomForestTrainer {
        n_estimators: 4,
        ..RandomForestTrainer::regression()
    };
    let x = [0.0; 3];
    // Seed 0 draws [0,2,2], [2,0,2], [2,1,1], [1,0,1].
    let reg = trainer.fit_reg(&x, &[0., 3., 9.], 1, 0).unwrap();
    assert_eq!(reg.predict(&[0.]).unwrap().scores, vec![vec![(6. + 6. + 5. + 2.) / 4.]]);
    let cls = trainer.fit(&sample(&x, &[0., 1., 2.], 1, 4), 0).unwrap();
    let p = cls.predict(&[0.]).unwrap().probabilities.unwrap();
    for (&actual, expected) in p[0].iter().zip([3. / 12., 4. / 12., 5. / 12., 0.]) {
        assert!((actual - expected).abs() < 1e-15);
    }
    assert!(trainer.fit_reg(&[], &[], 1, 0).is_err());
    assert!(trainer.fit_reg(&[f64::MAX], &[0.], 1, 0).is_err());
    assert!(trainer.fit_reg(&[0.], &[f64::NAN], 1, 0).is_err());
    assert!(
        RandomForestTrainer {
            n_estimators: usize::MAX,
            ..trainer
        }
        .fit_reg(&x, &x, 1, 0)
        .is_err()
    );
}

#[test]
fn forest_memory_guard_accepts_g6_shape_and_reports_caps() {
    let (n, width, classes) = (3680, 384, 37);
    let x = vec![0.; n * width];
    let y: Vec<_> = (0..n).map(|i| (i % classes) as f64).collect();
    let data = sample(&x, &y, width, classes);
    let trainer = RandomForestTrainer {
        n_estimators: 4,
        max_depth: Some(3),
        ..RandomForestTrainer::default()
    };
    assert!(trainer.fit(&data, 0).is_ok());
    let small = RandomForestTrainer {
        max_bytes: Some(1024),
        ..trainer.clone()
    };
    assert!(
        small
            .fit(&data, 0)
            .unwrap_err()
            .to_string()
            .contains("5790992 bytes exceeds cap 1024 bytes")
    );
    let absurd = RandomForestTrainer {
        n_estimators: usize::MAX,
        ..trainer
    };
    assert!(
        absurd
            .fit(&data, 0)
            .unwrap_err()
            .to_string()
            .contains("exceeds cap 1073741824 bytes")
    );
}
