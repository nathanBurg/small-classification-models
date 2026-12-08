//! Label parity for knn and nearest centroid versus sklearn.

use scm_models::{ArtifactStamp, KnnTrainer, Model, PrototypeTrainer, Sample, Trainer, write_knn_artifact, write_prototype_artifact};
use serde_json::Value;

fn column(value: &Value, map: fn(&Value) -> Option<f64>) -> Vec<f64> {
    value.as_array().unwrap().iter().map(|item| map(item).unwrap()).collect()
}

#[test]
fn holdout_labels_match_sklearn_and_the_artifact_reloads() {
    let path = format!("{}/tests/neighbors_train/expected.json", env!("CARGO_MANIFEST_DIR"));
    let doc: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let root = std::env::temp_dir().join(format!("scm-neighbors-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let stamp = ArtifactStamp {
        created_at: "2026-01-15T12:00:00Z".into(),
        fingerprint: "ab".repeat(32),
        dataset: "synthetic".into(),
        version: format!("sha256:{}", "cd".repeat(32)),
    };
    for case in doc["cases"].as_array().unwrap() {
        let width = case["width"].as_u64().unwrap() as usize;
        let classes: Vec<String> = case["classes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|item| item.as_str().unwrap().into())
            .collect();
        let sample = Sample {
            x: column(&case["train_x"], Value::as_f64),
            y: column(&case["train_y"], |item| item.as_u64().map(|n| n as f64))
                .into_iter()
                .map(|n| n as usize)
                .collect(),
            width,
            classes: classes.clone(),
            val_x: Vec::new(),
            val_y: Vec::new(),
        };
        let name = format!("{}-{}", case["family"].as_str().unwrap(), case["name"].as_str().unwrap());
        let (dir, copy) = (root.join(&name), root.join(format!("{name}-b")));
        if case["family"] == "knn" {
            let trainer = KnnTrainer {
                n_neighbors: case["n_neighbors"].as_u64().unwrap() as usize,
                weights: case["weights"].as_str().unwrap().into(),
                metric: case["metric"].as_str().unwrap().into(),
                p: case["p"].as_f64().unwrap(),
            };
            write_knn_artifact(&dir, &trainer.fit(&sample, 0).unwrap(), &stamp).unwrap();
            write_knn_artifact(&copy, &trainer.fit(&sample, 3).unwrap(), &stamp).unwrap();
        } else {
            let trainer = PrototypeTrainer {
                metric: case["metric"].as_str().unwrap().into(),
            };
            write_prototype_artifact(&dir, &trainer.fit(&sample, 0).unwrap(), &stamp).unwrap();
            write_prototype_artifact(&copy, &trainer.fit(&sample, 3).unwrap(), &stamp).unwrap();
        }
        for file in ["manifest.json", "head.safetensors", "features.safetensors"] {
            assert_eq!(
                std::fs::read(dir.join(file)).unwrap(),
                std::fs::read(copy.join(file)).unwrap(),
                "{name}"
            );
        }
        let eval_x = column(&case["eval_x"], Value::as_f64);
        let matrix = ndarray::Array2::from_shape_vec((eval_x.len() / width, width), eval_x).unwrap();
        let labels = Model::load(&dir).unwrap().predict(matrix.view()).unwrap().labels;
        let expected: Vec<String> = case["labels"]
            .as_array()
            .unwrap()
            .iter()
            .map(|item| item.as_str().unwrap().into())
            .collect();
        assert_eq!(labels, expected, "{name}");
    }
    if std::env::var_os("SCM_KEEP_ARTIFACTS").is_some() {
        eprintln!("kept {}", root.display());
    } else {
        let _ = std::fs::remove_dir_all(&root);
    }
}
