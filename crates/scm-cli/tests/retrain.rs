#[allow(dead_code)] // Only the fixture helpers are used here.
#[path = "fixtures/oracle/tabular.rs"]
mod tabular;

use serde_json::Value;
use std::{collections::BTreeMap, fs, path::Path, process::Command};

fn cli(root: &Path, subcommand: &str, args: &[&str]) -> (i32, Value, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_scm"))
        .current_dir(root)
        .env("SCM_HOME", root.join("registry"))
        .args(["--json", subcommand])
        .args(args)
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    let value =
        serde_json::from_slice(&output.stdout).unwrap_or_else(|error| panic!("{error}: {stderr}"));
    (output.status.code().unwrap(), value, stderr)
}

fn json_file(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

fn snapshot(root: &Path) -> BTreeMap<std::path::PathBuf, Vec<u8>> {
    fs::read_dir(root)
        .unwrap()
        .map(|entry| {
            let path = entry.unwrap().path();
            let bytes = fs::read(&path).unwrap();
            (path, bytes)
        })
        .collect()
}

#[test]
fn python_retrain_parity() {
    let golden: Value =
        serde_json::from_slice(include_bytes!("fixtures/oracle/retrain.json")).unwrap();
    let scratch = tempfile::tempdir().unwrap();
    let root = scratch.path();
    tabular::copy_dir(&tabular::fixture("retrain-inputs"), root);
    for family in ["knn", "logreg"] {
        tabular::copy_dir(
            &tabular::fixture(&format!("retrain-{family}-model")),
            &root.join(family),
        );
    }

    for (family, seed) in [("knn", "0"), ("knn", "17"), ("logreg", "0")] {
        let before = snapshot(&root.join(family));
        let out = format!("rust-{family}-{seed}");
        let args = [family, "images", "--out", &out, "--seed", seed, "--curve"];
        let (code, result, stderr) = cli(root, "retrain", &args);
        assert_eq!(code, 0, "{result}");
        assert!(result.get("warnings").is_none());
        assert!(stderr.is_empty(), "{stderr}");
        let data = &result["data"];
        let oracle = &golden[format!("{family}-{seed}")];
        let expected = &oracle["data"];
        let parent = json_file(&root.join(family).join("manifest.json"));
        assert_eq!(data["parent_id"], parent["artifact_id"]);
        assert_eq!(data["registered"], true);
        let (code, shown, _) = cli(root, "models", &["show", data["id"].as_str().unwrap()]);
        assert_eq!(code, 0, "{shown}");
        assert_eq!(shown["data"]["model"]["parent"], data["parent_id"]);
        let comparable = |value: &Value| {
            let mut fields = value.as_object().unwrap().clone();
            for key in ["registered", "model_dir", "dataset_dir"] {
                assert!(fields.remove(key).is_some(), "missing {key}");
            }
            fields
        };
        let mut actual = comparable(data);
        assert!(actual.remove("id").is_some());
        assert!(actual.remove("parent_id").is_some());
        assert_eq!(actual, comparable(expected), "{out}");
        let models = [data, expected].map(|value| value["model_dir"].as_str().unwrap());
        tabular::copy_dir(
            &tabular::fixture(&format!("retrain-{family}-{seed}-model")),
            &root.join(models[1]),
        );
        let manifests = models.map(|dir| json_file(&root.join(dir).join("manifest.json")));
        assert_eq!(data["id"], manifests[0]["artifact_id"]);
        assert_eq!(manifests[0]["sweep"], oracle["sweep"]);
        assert_eq!(manifests[1]["sweep"], oracle["sweep"]);
        assert_eq!(manifests[0]["dataset"]["n_train"], data["n_items"]);
        assert_eq!(manifests[0]["metrics"]["primary"], "accuracy");
        // The vectors are class-separated, so distinct stratified folds give the same score.
        assert_eq!(manifests[0]["metrics"], oracle["metrics"]);
        assert_eq!(manifests[1]["metrics"], oracle["metrics"]);
        let predictions = models.map(|dir| {
            let args = ["--model", dir, "--embeddings", "vectors.npy"];
            let (code, result, _) = cli(root, "predict", &args);
            assert_eq!(code, 0, "{result}");
            result["data"]["rows"]
                .as_array()
                .unwrap()
                .iter()
                .map(|row| row["label"].clone())
                .collect::<Vec<_>>()
        });
        for labels in predictions {
            assert_eq!(Value::Array(labels), oracle["labels"]);
        }
        assert_eq!(snapshot(&root.join(family)), before);
    }

    fs::create_dir_all(root.join("one/ash")).unwrap();
    fs::copy(root.join("images/ash/0.png"), root.join("one/ash/0.png")).unwrap();
    let check = |args: &[&str], status, error| {
        let (code, result, _) = cli(root, "retrain", args);
        assert_eq!(code, status, "{result}");
        assert_eq!(result["error"]["code"], error);
        result["error"]["message"].as_str().unwrap().to_owned()
    };
    let message = check(&["knn", "images", "--seed", "-1"], 2, "USAGE");
    assert_eq!(message, "--seed must be >= 0");
    check(&["knn", "missing"], 4, "NOT_FOUND");
    check(&["knn", "one"], 5, "INVALID_INPUT");
    check(&["knn", "images", "--out=knn/child"], 5, "INVALID_INPUT");
    let message = check(&["knn", "images", "--cache=missing"], 6, "NOT_IMPLEMENTED");
    assert!(message.contains("10 of 10 items are not in the cache missing"));

    fs::create_dir(root.join("one/oak")).unwrap();
    fs::copy(root.join("images/oak/0.png"), root.join("one/oak/0.png")).unwrap();
    let (code, result, _) = cli(root, "retrain", &["knn", "one"]);
    assert_eq!(code, 0, "{result}");
    let manifest = json_file(&root.join("retrain/model-stub/manifest.json"));
    assert_eq!(
        manifest["metrics"],
        serde_json::json!({"primary": "train_accuracy", "val": {"train_accuracy": 1.0}})
    );

    fs::write(root.join("knn/head.safetensors"), b"tampered").unwrap();
    let before = snapshot(&root.join("knn"));
    check(&["knn", "images"], 5, "INVALID_INPUT");
    assert_eq!(snapshot(&root.join("knn")), before);
}
