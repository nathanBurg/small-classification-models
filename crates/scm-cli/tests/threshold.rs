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

fn cli(args: &[&str]) -> (i32, Value) {
    let home = tempfile::tempdir().unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_scm"))
        .env("SCM_HOME", home.path())
        .env("SCM_CACHE_DIR", home.path().join("cache"))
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
    sweep_task(data, out, "classification", target)["data"].take()
}

fn sweep_task(data: &Path, out: &Path, task: &str, target: Option<&str>) -> Value {
    let (code, value) = fit("sweep", data, out, task, target);
    assert_eq!(code, 0, "{value}");
    value
}

fn fit(command: &str, data: &Path, out: &Path, task: &str, target: Option<&str>) -> (i32, Value) {
    let mut args = vec![
        command,
        data.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
        "--folds",
        "2",
        "--max-trials",
        "1",
        "--task",
        task,
    ];
    if let Some(target) = target {
        args.extend(["--threshold-target", target]);
    }
    cli(&args)
}

fn summary(out: &Path) -> Value {
    serde_json::from_slice(&fs::read(out.join("sweep/sweep.json")).unwrap()).unwrap()
}

#[test]
fn train_saves_the_binary_operating_point() {
    let scratch = tempfile::tempdir().unwrap();
    let data = write_csv(
        scratch.path(),
        "binary",
        "x,label\n-4,no\n-3,no\n-2,no\n-1,no\n1,yes\n2,yes\n3,yes\n4,yes\n",
    );
    let out = scratch.path().join("train");
    let (code, report) = fit(
        "train",
        &data.join("data.csv"),
        &out,
        "classification",
        Some("fpr<=0.02"),
    );
    assert_eq!(code, 0, "{report}");
    let cut = &report["data"]["decision_threshold"];
    assert_eq!(cut["target"], "fpr<=0.02");
    assert_eq!(cut["met"], true);
    assert_eq!(cut["positive_class"], "yes");
    assert!(cut["threshold"].is_number());
    assert_eq!(summary(&out)["decision_threshold"], *cut);
    assert_eq!(
        manifest(&out.join("model"))["head"]["decision_threshold"],
        *cut
    );
    assert!(report["data"].get("unmet_labels").is_none());
}

#[test]
fn train_keeps_multilabel_fallbacks_on_resume() {
    let scratch = tempfile::tempdir().unwrap();
    // The fold holding out the lone negative for mixed trains on positives only.
    let data = write_csv(
        scratch.path(),
        "tied",
        "x,label\n0,mixed|pure\n1,mixed|pure\n2,mixed|pure\n3,mixed|pure\n4,mixed|pure\n5,pure\n",
    );
    let out = scratch.path().join("train");
    let train = |target| {
        fit(
            "train",
            &data.join("data.csv"),
            &out,
            "multilabel",
            Some(target),
        )
    };
    for _ in 0..2 {
        let (code, report) = train("precision>=1");
        assert_eq!(code, 0, "{report}");
        assert!(
            report["warnings"]
                .as_array()
                .unwrap()
                .iter()
                .any(|warning| warning.as_str().unwrap().contains("classes [mixed]"))
        );
        assert_eq!(report["data"]["unmet_labels"], json!(["mixed"]));
        assert_eq!(summary(&out)["unmet_labels"], json!(["mixed"]));
        let trial: Value =
            serde_json::from_slice(&fs::read(out.join("sweep/trials.jsonl")).unwrap()).unwrap();
        assert_eq!(trial["unmet_labels"], json!(["mixed"]));
        assert_eq!(trial["label_thresholds"], json!([0.5, 1.0]));
        let stored = manifest(&out.join("model"));
        assert_eq!(stored["task"]["classes"], json!(["mixed", "pure"]));
        assert_eq!(stored["head"]["params"]["thresholds"], json!([0.5, 1.0]));
        sweep_schema::validate_artifacts(&out.join("sweep"));
    }
    let (code, report) = train("precision>=0.5");
    assert_eq!(code, 5, "{report}");
    assert_eq!(report["error"]["code"], "INVALID_INPUT");
}

#[test]
fn invalid_train_targets_leave_no_output() {
    let scratch = tempfile::tempdir().unwrap();
    let out = scratch.path().join("train");
    let binary = "x,label\n-2,no\n-1,no\n1,yes\n2,yes\n";
    let multi = "x,label\n0,a\n1,b\n2,c\n3,a\n4,b\n5,c\n";
    let reg = "x,label\n0,0.5\n1,1.5\n2,2.5\n3,3.5\n";
    for (task, rows, target) in [
        ("classification", binary, "accuracy>=0.9"),
        ("classification", binary, "precision>=NaN"),
        ("classification", binary, "fpr<=1.1"),
        ("classification", binary, "fpr<=-1"),
        ("classification", multi, "fpr<=0.02"),
        ("regression", reg, "precision>=0.9"),
    ] {
        let data = write_csv(scratch.path(), "input", rows).join("data.csv");
        let (code, report) = fit("train", &data, &out, task, Some(target));
        assert_eq!(code, 5, "{report}");
        assert_eq!(report["error"]["code"], "INVALID_INPUT");
        assert!(
            report["error"]["message"]
                .as_str()
                .unwrap()
                .contains("threshold target")
        );
        assert!(!out.exists());
    }
}

#[test]
fn leaderboard_loads_c7720da_multilabel_sweep_without_unmet_labels() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/c7720da");
    sweep_schema::validate_artifacts(Path::new(dir));
    let (code, report) = cli(&["leaderboard", dir]);
    assert_eq!(code, 0, "{report}");
    assert_eq!(report["data"]["best_trial_id"], "t-0000");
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
    let scratch = tempfile::tempdir().unwrap();
    let data = write_csv(
        scratch.path(),
        "separable",
        "x,y\n-1,no\n-1,no\n-1,no\n-1,no\n1,yes\n1,yes\n1,yes\n1,yes\n",
    );
    let npy = scratch.path().join("separable.npy");
    write_f64_npy(&npy, &[-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0]);
    let out = scratch.path().join("met");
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
    let scratch = tempfile::tempdir().unwrap();
    let body = "x,y\n0,no\n0,no\n0,yes\n0,yes\n0,yes\n0,yes\n0,yes\n0,yes\n";
    let data = write_csv(scratch.path(), "tied", body);
    let npy = scratch.path().join("tied.npy");
    write_f64_npy(&npy, &[0.0; 8]);
    let plain = scratch.path().join("plain");
    sweep(&data, &plain, None);
    let plain_manifest = fs::read_to_string(plain.join("model/manifest.json")).unwrap();
    let plain_sweep = fs::read_to_string(plain.join("sweep/sweep.json")).unwrap();
    assert!(!plain_manifest.contains("decision_threshold"));
    assert!(!plain_sweep.contains("decision_threshold"));
    let before = predict(&plain.join("model"), &npy);
    let out = scratch.path().join("miss");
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
fn multilabel_targets_are_saved_and_used_by_predict_and_evaluate() {
    let scratch = tempfile::tempdir().unwrap();
    // Duplicate each row so the two validation folds are identical. For each
    // label, F1 includes the middle negative to recover both positives.
    let data = write_csv(
        scratch.path(),
        "multilabel",
        "x,label\n-3,b\n-3,b\n-2,\n-2,\n-1,b\n-1,b\n1,a\n1,a\n2,\n2,\n3,a\n3,a\n",
    );
    let plain = scratch.path().join("plain");
    sweep_task(&data, &plain, "multilabel", None);
    let baseline = manifest(&plain.join("model"));
    let test = write_csv(scratch.path(), "test", "x,label\n-6,b\n-2,\n2,\n6,a\n");
    let npy = scratch.path().join("test.npy");
    write_f64_npy(&npy, &[-6., -2., 2., 6.]);

    for (dir, target) in [("fpr", "fpr<=0.0"), ("precision", "precision>=0.9")] {
        let out = scratch.path().join(dir);
        let report = sweep_task(&data, &out, "multilabel", Some(target));
        assert!(report.get("warnings").is_none(), "{report}");
        assert!(report["data"].get("decision_threshold").is_none());
        assert!(report["data"].get("unmet_labels").is_none());
        assert!(summary(&out).get("unmet_labels").is_none());
        sweep_schema::validate_artifacts(&out.join("sweep"));
        let trial: Value =
            serde_json::from_slice(&fs::read(out.join("sweep/trials.jsonl")).unwrap()).unwrap();
        let model = out.join("model");
        let stored = manifest(&model);
        assert!(stored["head"].get("decision_threshold").is_none());
        assert_eq!(stored["task"]["classes"], json!(["a", "b"]));
        let cuts = &stored["head"]["params"]["thresholds"];
        assert_eq!(*cuts, trial["label_thresholds"]);
        for (j, label) in ["a", "b"].iter().enumerate() {
            assert_eq!(trial["cv_metrics"][format!("precision/{label}")], 1.);
            assert_eq!(trial["cv_metrics"][format!("recall/{label}")], 0.5);
            assert!(
                cuts[j].as_f64().unwrap()
                    > baseline["head"]["params"]["thresholds"][j]
                        .as_f64()
                        .unwrap()
            );
        }

        let pred = predict(&model, &npy);
        let (code, eval) = cli(&["evaluate", out.to_str().unwrap(), test.to_str().unwrap()]);
        assert_eq!(code, 0, "{eval}");
        assert_eq!(eval["data"]["metrics"]["micro_f1"], 1.);
        let rows = &pred["data"]["rows"];
        for (i, expected) in [json!(["b"]), json!([]), json!([]), json!(["a"])]
            .iter()
            .enumerate()
        {
            assert_eq!(&rows[i]["labels"], expected);
            assert_eq!(&eval["data"]["rows"][i]["labels"], expected);
        }
        // Both middle rows would be positive at the default 0.5 cut.
        for (j, label) in ["a", "b"].iter().enumerate() {
            let p = rows[2 - j]["probabilities"][*label].as_f64().unwrap();
            assert!(p > 0.5 && p < cuts[j].as_f64().unwrap());
        }
    }
}

#[test]
fn zero_fpr_preserves_the_cut_just_above_tied_probabilities() {
    let scratch = tempfile::tempdir().unwrap();
    let data = write_csv(
        scratch.path(),
        "tied",
        "x,label\n0,a\n0,a\n0,b\n0,b\n0,a\n0,a\n0,b\n0,b\n",
    );
    let out = scratch.path().join("zero-fpr");
    let report = sweep_task(&data, &out, "multilabel", Some("fpr<=0.0"));
    assert!(report.get("warnings").is_none(), "{report}");
    let model = out.join("model");
    let stored = manifest(&model);
    let above = f64::from_bits(0.5_f64.to_bits() + 1);
    assert_eq!(
        stored["head"]["params"]["thresholds"],
        json!([above, above])
    );
    let npy = scratch.path().join("tied.npy");
    write_f64_npy(&npy, &[0.]);
    let row = &predict(&model, &npy)["data"]["rows"][0];
    assert_eq!(row["probabilities"], json!({"a": 0.5, "b": 0.5}));
    assert_eq!(row["labels"], json!([]));
}

#[test]
fn zero_fpr_with_a_saturated_negative_saves_a_loadable_multilabel_model() {
    let scratch = tempfile::tempdir().unwrap();
    // Holding out the only negative for mixed leaves an all-positive training
    // fold, so both the negative and positives in validation score exactly 1.
    let data = write_csv(
        scratch.path(),
        "saturated",
        "x,label\n0,mixed|pure\n0,mixed|pure\n0,mixed|pure\n0,mixed|pure\n0,mixed|pure\n0,pure\n",
    );
    let out = scratch.path().join("zero-fpr");
    let report = sweep_task(&data, &out, "multilabel", Some("fpr<=0"));
    let model = out.join("model");
    scm_models::Model::load(&model).unwrap();
    let stored = manifest(&model);
    assert_eq!(stored["head"]["params"]["thresholds"], json!([0.5, 1.0]));
    let warning = report["warnings"][0].as_str().unwrap();
    assert!(warning.contains("no threshold meets fpr<=0"));
    assert!(warning.contains("mixed") && !warning.contains("pure"));
    let npy = scratch.path().join("saturated.npy");
    write_f64_npy(&npy, &[0.]);
    assert_eq!(
        predict(&model, &npy)["data"]["rows"][0]["labels"],
        json!(["mixed", "pure"])
    );
}

#[test]
fn unmet_multilabel_precision_warns_and_only_replaces_the_tied_cut() {
    let scratch = tempfile::tempdir().unwrap();
    let data = write_csv(
        scratch.path(),
        "tied",
        "x,label\n0,mixed|pure\n0,mixed|pure\n0,mixed|pure\n0,mixed|pure\n0,mixed|pure\n0,mixed|pure\n0,pure\n0,pure\n",
    );
    let out = scratch.path().join("fallback");
    let report = sweep_task(&data, &out, "multilabel", Some("precision>=1.0"));
    assert_eq!(report["data"]["unmet_labels"], json!(["mixed"]));
    assert_eq!(summary(&out)["unmet_labels"], json!(["mixed"]));
    sweep_schema::validate_artifacts(&out.join("sweep"));
    let warnings = report["warnings"].as_array().unwrap();
    assert_eq!(warnings.len(), 1);
    let warning = warnings[0].as_str().unwrap();
    assert!(warning.contains("no threshold meets precision>=1.0"));
    assert!(warning.contains("mixed") && !warning.contains("pure"));
    assert!(warning.contains("0.5"));
    let stored = manifest(&out.join("model"));
    assert_eq!(stored["head"]["params"]["thresholds"], json!([0.5, 1.0]));
}

#[test]
fn multiclass_regression_and_bad_syntax_are_rejected() {
    let scratch = tempfile::tempdir().unwrap();
    let multi = write_csv(
        scratch.path(),
        "multi",
        "x,y\n0,a\n1,b\n2,c\n0,a\n1,b\n2,c\n",
    );
    let (code, value) = cli(&[
        "sweep",
        multi.to_str().unwrap(),
        "--out",
        scratch.path().join("m").to_str().unwrap(),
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
    let reg = write_csv(scratch.path(), "reg", "x,y\n0,0.5\n1,1.5\n2,2.5\n3,3.5\n");
    let (code, value) = cli(&[
        "sweep",
        reg.to_str().unwrap(),
        "--out",
        scratch.path().join("r").to_str().unwrap(),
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
    let binary = write_csv(scratch.path(), "bad", "x,y\n0,no\n1,yes\n");
    let (code, value) = cli(&[
        "sweep",
        binary.to_str().unwrap(),
        "--out",
        scratch.path().join("b").to_str().unwrap(),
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
