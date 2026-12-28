use scm_models::{
    ArtifactStamp, MlpInit, MlpTrainer, Model, PredictionBatch, Sample, Trainer, write_mlp_artifact, write_mlp_sweep_artifact,
};
use serde_json::Value;
use std::{fs, path::Path};

#[test]
fn numpy_parity() {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let scratch = repo.join(format!("target/mlp-parity-{}", std::process::id()));
    fs::create_dir_all(&scratch).unwrap();
    let cases: Value = serde_json::from_slice(include_bytes!("oracle/mlp.json")).unwrap();
    for case in cases.as_array().unwrap() {
        let kind = integer(&case["kind"]);
        let y = floats(&case["y"]);
        let q = floats(&case["q"]);
        let truth = floats(&case["truth"]);
        let sample = sample(floats(&case["x"]), &y, kind);
        for exact in case["exact"].as_array().unwrap() {
            let epochs = integer(&exact["epochs"]);
            let trainer = MlpTrainer {
                epochs,
                ..MlpTrainer::default()
            };
            let init = MlpInit {
                w1: floats(&exact["init"][0]),
                w2: floats(&exact["init"][1]),
            };
            let head = if kind == 0 {
                trainer.fit_reg_from_init(&sample.x, &y, 4, init)
            } else {
                trainer.fit_from_init(&sample, init)
            }
            .unwrap();
            write_mlp_artifact(&scratch, &head, &stamp()).unwrap();
            let bytes = fs::read(scratch.join("head.safetensors")).unwrap();
            let tensors = safetensors::SafeTensors::deserialize(&bytes).unwrap();
            let mut max_tensor = 0.0_f64;
            for (name, expected) in exact["tensors"].as_object().unwrap() {
                let t = tensors.tensor(name).unwrap();
                assert_eq!(t.dtype(), safetensors::Dtype::F64);
                max_tensor = max_tensor.max(close(
                    t.data().chunks_exact(8).map(|v| f64::from_le_bytes(v.try_into().unwrap())),
                    expected,
                ));
            }
            let model = Model::load(&scratch).unwrap();
            assert_eq!(serde_json::to_value(&model.manifest.head.params).unwrap(), exact["params"]);
            let pred = head.predict(&q, 4).unwrap();
            // Model::predict applies the portable pipeline's float32 boundary.
            let features: Vec<_> = q.iter().map(|x| f64::from(*x as f32)).collect();
            assert_eq!(
                head.predict(&features, 4).unwrap(),
                model
                    .predict(ndarray::ArrayView2::from_shape((truth.len(), 4), &q).unwrap())
                    .unwrap()
            );
            assert_eq!(serde_json::to_value(&pred.labels).unwrap(), exact["labels"]);
            let max_score = close(pred.scores.iter().flatten().copied(), &exact["scores"]);
            eprintln!("exact kind={kind} epochs={epochs} tensors={max_tensor:.3e} scores={max_score:.3e}");
        }
        for grid in case["stats"].as_array().unwrap() {
            let trainer = MlpTrainer {
                hidden: integer(&grid["hidden"]),
                epochs: integer(&grid["epochs"]),
                ..MlpTrainer::default()
            };
            let python: Vec<_> = grid["metrics"].as_array().unwrap().iter().map(floats).collect();
            let rust: Vec<_> = (0..python.len())
                .map(|seed| {
                    let head = if kind == 0 {
                        trainer.fit_reg(&sample.x, &y, 4, seed as i64)
                    } else {
                        trainer.fit(&sample, seed as i64)
                    }
                    .unwrap();
                    metrics(&head.predict(&q, 4).unwrap(), &truth)
                })
                .collect();
            for (i, name) in if kind == 0 { &["R2"][..] } else { &["accuracy", "log-loss"][..] }
                .iter()
                .enumerate()
            {
                let (mp, sp) = summary(&python, i);
                let (mr, sr) = summary(&rust, i);
                let limit = 3.0 * ((sp * sp + sr * sr) / python.len() as f64).sqrt() + 0.005;
                eprintln!(
                    "kind={kind} ({},{}) {name}: Python {mp:.5} ± {sp:.5}, Rust {mr:.5} ± {sr:.5}, limit {limit:.5}",
                    trainer.hidden, trainer.epochs
                );
                assert!((mp - mr).abs() <= limit);
            }
        }
    }
    fs::remove_dir_all(scratch).unwrap();
}

#[test]
fn depth_round_trips_classification_and_regression() {
    let x = [[-2.; 4], [-1.; 4], [1.; 4], [2.; 4]].concat();
    let sample = sample(x, &[0., 0., 2., 2.], 3);
    let rows = ndarray::ArrayView2::from_shape((4, 4), &sample.x).unwrap();
    let dir = std::env::temp_dir().join(format!("scm-mlp-depth-{}", std::process::id()));
    for hidden_layers in 1..=3 {
        let trainer = MlpTrainer {
            hidden_layers,
            ..Default::default()
        };
        let classifier = trainer.fit(&sample, 0).unwrap();
        let regressor = trainer.fit_reg(&sample.x, &[-2., -1., 1., 2.], 4, 0).unwrap();
        for (head, outputs) in [(classifier, 3), (regressor, 1)] {
            assert_eq!(head.tensor_dimensions(), (trainer.hidden, outputs));
            write_mlp_artifact(&dir, &head, &stamp()).unwrap();
            let model = Model::load(&dir).unwrap();
            let verified = scm_models::verify_artifact(&dir).unwrap();
            assert_eq!(verified.artifact_id, model.manifest.artifact_id);
            let params = &verified.head.params;
            assert_eq!(params["activations"], serde_json::json!(vec!["relu"; hidden_layers]));
            assert_eq!(
                params.get("hidden_layers").map(integer),
                (hidden_layers > 1).then_some(hidden_layers)
            );
            let pred = head.predict(&sample.x, 4).unwrap();
            assert_eq!(pred, model.predict(rows).unwrap());
            assert_eq!(pred, Model::load_for_predict(&dir).unwrap().predict(rows).unwrap());
            if outputs == 3 {
                assert_eq!(pred.labels, ["0", "0", "2", "2"]);
                assert!(pred.scores.iter().all(|p| p[1] == 0.0));
            } else {
                assert!(pred.scores[0][0] < -1.0 && pred.scores[3][0] > 1.0);
            }
        }
    }
    fs::remove_dir_all(dir).unwrap();
}

fn close(actual: impl Iterator<Item = f64>, expected: &Value) -> f64 {
    let actual: Vec<_> = actual.collect();
    let expected = floats(expected);
    assert_eq!(actual.len(), expected.len());
    // Plain Rust sums and NumPy/BLAS reductions can round in different orders.
    // A unit scale floor gives near-zero weights an absolute error budget.
    let error = actual
        .iter()
        .zip(expected)
        .map(|(a, b)| (a - b).abs() / b.abs().max(1.0))
        .fold(0.0_f64, f64::max);
    assert!(error <= 1e-12, "scaled error {error:.3e}");
    error
}

fn metrics(pred: &PredictionBatch, truth: &[f64]) -> Vec<f64> {
    let n = truth.len() as f64;
    if let Some(prob) = &pred.probabilities {
        let accuracy = pred
            .labels
            .iter()
            .zip(truth)
            .filter(|(p, y)| p.parse::<f64>().unwrap() == **y)
            .count() as f64
            / n;
        let loss = prob
            .iter()
            .zip(truth)
            .map(|(p, y)| {
                assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-14);
                -p[*y as usize].ln()
            })
            .sum::<f64>()
            / n;
        vec![accuracy, loss]
    } else {
        let mean = truth.iter().sum::<f64>() / n;
        let sse = pred.scores.iter().zip(truth).map(|(p, y)| (p[0] - y).powi(2)).sum::<f64>();
        vec![1.0 - sse / truth.iter().map(|y| (y - mean).powi(2)).sum::<f64>()]
    }
}

fn summary(rows: &[Vec<f64>], i: usize) -> (f64, f64) {
    let mean = rows.iter().map(|m| m[i]).sum::<f64>() / rows.len() as f64;
    let sd = (rows.iter().map(|m| (m[i] - mean).powi(2)).sum::<f64>() / (rows.len() - 1) as f64).sqrt();
    (mean, sd)
}

#[test]
fn deterministic_and_invalid_inputs() {
    let mut sample = sample(vec![0., 1., 2., 3., 4., 5., 6., 7.], &[0., 1.], 2);
    let trainer = MlpTrainer::default();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("../../target/mlp-determinism-{}", std::process::id()));
    let op = scm_core::FeatureOp {
        op: "zscore".into(),
        n_components: None,
        whiten: None,
        tensors: None,
    };
    let pipeline = scm_models::Pipeline::fit(&[op], &sample.x, 4).unwrap();
    let fitted = self::sample(pipeline.apply(&sample.x, 4).unwrap().0, &[0., 1.], 2);
    let grid = MlpTrainer {
        hidden: 4,
        epochs: 20,
        ..trainer
    };
    for (i, seed) in [9, 9, 10].into_iter().enumerate() {
        let head = grid.fit(&fitted, seed).unwrap();
        let dir = root.join(i.to_string());
        write_mlp_sweep_artifact(&dir, &head, &stamp(), Some((&pipeline, 4)), None, None).unwrap();
        let model = Model::load(&dir).unwrap();
        assert_eq!(model.manifest.head.params["hidden"], 4);
        assert_eq!(model.manifest.head.params["epochs"], 20);
        assert_eq!(
            head.predict(&fitted.x, 4).unwrap(),
            model.predict(ndarray::ArrayView2::from_shape((2, 4), &sample.x).unwrap()).unwrap()
        );
    }
    for file in ["manifest.json", "head.safetensors", "features.safetensors"] {
        assert_eq!(
            fs::read(root.join("0").join(file)).unwrap(),
            fs::read(root.join("1").join(file)).unwrap()
        );
    }
    assert_ne!(
        fs::read(root.join("0/head.safetensors")).unwrap(),
        fs::read(root.join("2/head.safetensors")).unwrap()
    );
    fs::remove_dir_all(root).unwrap();
    assert!(trainer.fit_from_init(&sample, MlpInit { w1: vec![], w2: vec![] }).is_err());
    assert!(
        MlpTrainer {
            hidden: usize::MAX,
            ..trainer
        }
        .fit(&sample, 0)
        .is_err()
    );
    for hidden_layers in [0, usize::MAX] {
        assert!(MlpTrainer { hidden_layers, ..trainer }.fit(&sample, 0).is_err());
    }
    let deep = MlpTrainer {
        hidden_layers: 2,
        ..trainer
    };
    let init = MlpInit {
        w1: vec![0.; 32],
        w2: vec![0.; 16],
    };
    assert!(
        deep.fit_from_init(&sample, init)
            .unwrap_err()
            .to_string()
            .contains("one hidden layer")
    );
    assert!(trainer.fit_reg(&sample.x, &[0., f64::INFINITY], 4, 0).is_err());
    let labels = std::mem::replace(&mut sample.y, vec![0; 2]);
    assert!(
        trainer
            .fit(&sample, 0)
            .unwrap_err()
            .to_string()
            .contains("single-class training fold")
    );
    sample.y = labels;
    let error = MlpTrainer {
        max_bytes: Some(8),
        ..trainer
    }
    .fit(&sample, 0)
    .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("mlp training memory estimate 1120 bytes exceeds cap 8 bytes"),
        "{error}"
    );
    sample.width = usize::MAX;
    assert!(trainer.fit(&sample, 0).is_err());
}

fn sample(x: Vec<f64>, y: &[f64], classes: usize) -> Sample {
    Sample {
        x,
        y: y.iter().map(|v| *v as usize).collect(),
        width: 4,
        classes: (0..classes).map(|i| i.to_string()).collect(),
        val_x: vec![],
        val_y: vec![],
    }
}

fn floats(value: &Value) -> Vec<f64> {
    value.as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect()
}

fn integer(value: &Value) -> usize {
    value.as_u64().unwrap() as usize
}

fn stamp() -> ArtifactStamp {
    ArtifactStamp {
        created_at: "2026-01-15T12:00:00Z".into(),
        fingerprint: "ab".repeat(32),
        dataset: "synthetic".into(),
        version: format!("sha256:{}", "cd".repeat(32)),
    }
}
