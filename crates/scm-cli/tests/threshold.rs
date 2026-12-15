//! Decision thresholds from out-of-fold probabilities.

#[path = "support/schema.rs"]
mod schema;
#[path = "support/sweep_schema.rs"]
mod sweep_schema;

use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        let id = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target")
            .join(format!("threshold-{id}-{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        Self(root)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn cli(args: &[&str]) -> (i32, Value) {
    let output = Command::new(env!("CARGO_BIN_EXE_scm"))
        .arg("--json")
        .args(args)
        .output()
        .unwrap();
    let value = serde_json::from_slice::<Value>(&output.stdout)
        .unwrap_or_else(|err| panic!("{err}: {}", String::from_utf8_lossy(&output.stderr)));
    (output.status.code().unwrap(), value)
}

fn write_csv(dir: &Path, name: &str, body: &str) -> PathBuf {
    let path = dir.join(name);
    fs::create_dir_all(&path).unwrap();
    fs::write(path.join("data.csv"), body).unwrap();
    path
}

fn sweep(data: &Path, out: &Path, target: Option<&str>) -> Value {
    let mut args = vec![
        "sweep",
        data.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
        "--folds",
        "2",
        "--max-trials",
        "1",
        "--task",
        "classification",
    ];
    if let Some(target) = target {
        args.extend(["--threshold-target", target]);
    }
    let (code, value) = cli(&args);
    assert_eq!(code, 0, "{value}");
    value["data"].clone()
}

fn write_f64_npy(path: &Path, values: &[f64]) {
    let n = values.len();
    let prefix = format!("{{'descr': '<f8', 'fortran_order': False, 'shape': ({n}, 1), }}");
    let pad = (64 - ((10 + prefix.len() + 1) % 64)) % 64;
    let header = format!("{prefix}{}\n", " ".repeat(pad));
    let mut out = b"\x93NUMPY\x01\x00".to_vec();
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    for value in values {
        out.extend_from_slice(&value.to_le_bytes());
    }
    fs::write(path, out).unwrap();
}

fn predict(model: &Path, npy: &Path) -> Value {
    let (code, value) = cli(&[
        "predict",
        "--model",
        model.to_str().unwrap(),
        "--embeddings",
        npy.to_str().unwrap(),
    ]);
    assert_eq!(code, 0, "{value}");
    value
}

fn manifest(model: &Path) -> Value {
    let path = model.join("manifest.json");
    let value = sweep_schema::validate_manifest(&path);
    let parsed: scm_core::ModelManifest = serde_json::from_value(value.clone()).unwrap();
    assert_eq!(serde_json::to_value(&parsed).unwrap(), value);
    value
}

#[test]
fn binary_sweep_records_a_met_threshold_and_predict_uses_it() {
    let scratch = Scratch::new();
    let data = write_csv(
        &scratch.0,
        "separable",
        "x,y\n-1,no\n-1,no\n-1,no\n-1,no\n1,yes\n1,yes\n1,yes\n1,yes\n",
    );
    let npy = scratch.0.join("separable.npy");
    write_f64_npy(&npy, &[-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0]);
    let out = scratch.0.join("met");
    let report = sweep(&data, &out, Some("fpr<=0.02"));
    let cut = &report["decision_threshold"];
    assert_eq!(cut["target"], "fpr<=0.02");
    assert_eq!(cut["positive_class"], "yes");
    assert_eq!(cut["met"], true);
    assert!(cut["threshold"].as_f64().unwrap().is_finite());
    assert!(cut["fpr"].as_f64().unwrap() <= 0.02);
    assert!(cut["recall"].as_f64().unwrap() >= 0.5);
    assert!(cut["precision"].as_f64().is_some());
    sweep_schema::validate_artifacts(&out.join("sweep"));
    let model = out.join("model");
    let stored = manifest(&model);
    assert_eq!(stored["head"]["decision_threshold"], *cut);
    let rows = &predict(&model, &npy)["data"]["rows"];
    let threshold = cut["threshold"].as_f64().unwrap();
    for row in rows.as_array().unwrap() {
        let probability = row["probabilities"]["yes"].as_f64().unwrap();
        let label = if probability >= threshold {
            "yes"
        } else {
            "no"
        };
        assert_eq!(row["label"], label);
    }
}

#[test]
fn unreachable_precision_is_recorded_and_does_not_relabel() {
    let scratch = Scratch::new();
    let body = "x,y\n0,no\n0,no\n0,yes\n0,yes\n0,yes\n0,yes\n0,yes\n0,yes\n";
    let data = write_csv(&scratch.0, "tied", body);
    let npy = scratch.0.join("tied.npy");
    write_f64_npy(&npy, &[0.0; 8]);
    let plain = scratch.0.join("plain");
    sweep(&data, &plain, None);
    let plain_manifest = fs::read_to_string(plain.join("model/manifest.json")).unwrap();
    let plain_sweep = fs::read_to_string(plain.join("sweep/sweep.json")).unwrap();
    assert!(!plain_manifest.contains("decision_threshold"));
    assert!(!plain_sweep.contains("decision_threshold"));
    let before = predict(&plain.join("model"), &npy);
    let out = scratch.0.join("miss");
    let report = sweep(&data, &out, Some("precision>=0.9"));
    let cut = &report["decision_threshold"];
    assert_eq!(cut["met"], false);
    assert!(cut["threshold"].is_null());
    assert!(
        cut["note"]
            .as_str()
            .unwrap()
            .contains("no threshold meets precision>=0.9")
    );
    let stored = manifest(&out.join("model"));
    assert_eq!(stored["head"]["decision_threshold"]["met"], false);
    assert!(
        stored["head"]["decision_threshold"]
            .get("threshold")
            .is_none()
    );
    let after = predict(&out.join("model"), &npy);
    assert_eq!(after["data"]["rows"], before["data"]["rows"]);
    let model = plain.join("model");
    let path = model.join("manifest.json");
    let mut raw: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    raw["head"]["decision_threshold"] = json!({
        "target": "fpr<=0", "positive_class": "yes", "met": true, "threshold": 0.99
    });
    fs::write(&path, serde_json::to_string(&raw).unwrap()).unwrap();
    let changed = predict(&model, &npy)["data"]["rows"].clone();
    assert!(
        changed
            .as_array()
            .unwrap()
            .iter()
            .all(|row| row["label"] == "no")
    );
    for (row, prior) in changed
        .as_array()
        .unwrap()
        .iter()
        .zip(before["data"]["rows"].as_array().unwrap())
    {
        assert_eq!(row["probabilities"], prior["probabilities"]);
        assert_ne!(row["label"], prior["label"]);
    }
    raw["head"]
        .as_object_mut()
        .unwrap()
        .remove("decision_threshold");
    fs::write(&path, serde_json::to_string(&raw).unwrap()).unwrap();
    assert_eq!(
        predict(&model, &npy)["data"]["rows"],
        before["data"]["rows"]
    );
}

#[test]
fn multiclass_regression_and_bad_syntax_are_rejected() {
    let scratch = Scratch::new();
    let multi = write_csv(&scratch.0, "multi", "x,y\n0,a\n1,b\n2,c\n0,a\n1,b\n2,c\n");
    let (code, value) = cli(&[
        "sweep",
        multi.to_str().unwrap(),
        "--out",
        scratch.0.join("m").to_str().unwrap(),
        "--threshold-target",
        "fpr<=0.02",
        "--max-trials",
        "1",
    ]);
    assert_eq!(code, 5);
    assert!(
        value["error"]["message"]
            .as_str()
            .unwrap()
            .contains("binary classification")
    );
    let reg = write_csv(&scratch.0, "reg", "x,y\n0,0.5\n1,1.5\n2,2.5\n3,3.5\n");
    let (code, value) = cli(&[
        "sweep",
        reg.to_str().unwrap(),
        "--out",
        scratch.0.join("r").to_str().unwrap(),
        "--task",
        "regression",
        "--threshold-target",
        "precision>=0.9",
        "--max-trials",
        "1",
    ]);
    assert_eq!(code, 5, "{value}");
    assert!(
        value["error"]["message"]
            .as_str()
            .unwrap()
            .contains("binary classification")
    );
    let binary = write_csv(&scratch.0, "bad", "x,y\n0,no\n1,yes\n");
    let (code, value) = cli(&[
        "sweep",
        binary.to_str().unwrap(),
        "--out",
        scratch.0.join("b").to_str().unwrap(),
        "--threshold-target",
        "accuracy>=0.9",
    ]);
    assert_eq!(code, 5, "{value}");
    assert!(
        value["error"]["message"]
            .as_str()
            .unwrap()
            .contains("fpr<=NUMBER")
    );
}
