#[allow(dead_code)] // The shared helper also contains setup for evaluate and predict.
#[path = "fixtures/oracle/tabular.rs"]
mod tabular;

use scm_core::redact::Redactor;
use scm_models::Model;
use serde_json::{Value, json};
use std::fs;
use std::path::{Path, PathBuf};

fn read(path: impl AsRef<Path>) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

fn list(value: &Value) -> &[Value] {
    value.as_array().unwrap()
}

fn text(value: &Value) -> &str {
    value.as_str().unwrap()
}

fn flags_of(value: &Value) -> Vec<&str> {
    list(value).iter().map(text).collect()
}

fn train(root: &Path, source: &str, out: &str, flags: &[&str], status: i32) -> Value {
    let mut args = vec!["train", source, "--out", out];
    args.extend(flags);
    tabular::cli(root, &args, status)
}

fn normalized(value: Value, root: &Path) -> Value {
    let raw_root = root.to_str().unwrap();
    let shown_root = Redactor::from_env().text(raw_root, true);
    let raw_json = json!(raw_root).to_string();
    let shown_json = json!(shown_root).to_string();
    let normalized = value
        .to_string()
        .replace(&raw_json[1..raw_json.len() - 1], "{scratch}")
        .replace(&shown_json[1..shown_json.len() - 1], "{scratch}");
    serde_json::from_str(&normalized).unwrap()
}

fn files(dir: &Path) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            paths.extend(files(&path));
        } else {
            paths.push(path);
        }
    }
    paths
}

fn trials(dir: &Path) -> Vec<Value> {
    fs::read_to_string(dir.join("sweep/trials.jsonl"))
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

fn take(value: &mut Value, key: &str) -> Value {
    value.as_object_mut().unwrap().remove(key).unwrap()
}

fn close(actual: &Value, expected: &Value, atol: f64) {
    if let Some(items) = expected.as_array() {
        assert_eq!(list(actual).len(), items.len());
        for (a, b) in list(actual).iter().zip(items) {
            close(a, b, atol);
        }
    } else {
        let delta = actual.as_f64().unwrap() - expected.as_f64().unwrap();
        assert!(delta.abs() <= atol, "{actual} vs {expected}");
    }
}

fn check_model(dir: &Path, case: &Value) {
    let oracle = &case["python"];
    let path = dir.join("model");
    let classes = &read(path.join("manifest.json"))["task"]["classes"];
    assert!(classes.is_null() || *classes == oracle["summary"]["task"]["classes"]);
    let items: Vec<_> = serde_json::from_value(case["items"].clone()).unwrap();
    let model = Model::load(&path).unwrap();
    let batch = model.predict_tabular(&items).unwrap();
    if case["task"] == "regression" {
        let scores: Vec<_> = batch.scores.iter().map(|row| row[0]).collect();
        close(&json!(scores), &oracle["predictions"], 1e-6);
    } else {
        assert_eq!(json!(batch.labels), oracle["predictions"]);
        let probabilities = json!(batch.probabilities.unwrap());
        close(&probabilities, &oracle["probabilities"], 1e-4);
    }
}

fn check_run(root: &Path, case: &Value, out: &str, switches: &[&str], fixture: &Path) {
    let oracle = &case["python"];
    let dir = root.join(out);
    let mut envelope = train(root, "samples.csv", out, switches, 0);
    let registry = read(root.join("registry/registry.json"));
    let model_path = json!(dir.join("model"));
    assert!(
        list(&registry["models"])
            .iter()
            .any(|row| row["path"] == model_path)
    );
    if case["task"] == "regression" {
        let row = &mut envelope["data"]["rows"][0];
        for key in ["primary", "primary_std", "rmse"] {
            row[key] = json!((row[key].as_f64().unwrap() * 1e6).round() / 1e6);
        }
    }
    let python = out.replace("-False", "-True");
    let expected = oracle["envelope"].to_string().replace(&python, out);
    let expected: Value = serde_json::from_str(&expected).unwrap();
    assert_eq!(normalized(envelope, root), expected);
    let mut summary = read(dir.join("sweep/sweep.json"));
    for key in ["started_at", "finished_at"] {
        take(&mut summary, key);
    }
    assert_eq!(summary, oracle["summary"]);
    let metric = text(&case["metric"]);
    let project = |dir: &Path| {
        trials(dir)
            .iter()
            .map(|trial| {
                let keys = [
                    "schema_version",
                    "trial_id",
                    "status",
                    "seed",
                    "cv",
                    "encoder_fingerprints",
                ];
                let config = ["features", "family", "params"];
                json!((
                    keys.map(|key| &trial[key]),
                    config.map(|key| &trial["config"][key]),
                    &trial["cv_metrics_n_folds"][metric]
                ))
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(project(&dir), project(fixture));
    let mut layout = Vec::new();
    for path in files(&dir) {
        let relative = path.strip_prefix(&dir).unwrap();
        let mut parts: Vec<_> = relative.iter().map(|p| p.to_str().unwrap()).collect();
        if parts[0] == "embeddings" {
            parts[1] = "<transform-cache-key>";
            if parts[3] == "shards" {
                parts[4] = "part-<ULID>.safetensors";
            }
        }
        layout.push(parts.join("/"));
    }
    layout.sort();
    assert_eq!(json!(layout), oracle["layout"]);
    let plan = |path: &Path| fs::read(path.join("sweep/plan.txt")).unwrap();
    assert_eq!(plan(&dir), plan(fixture));
    let marker = read(dir.join("train.json"));
    assert_eq!(marker, read(fixture.join("train.json")));
    check_model(&dir, case);
}

fn check_resume(root: &Path, out: &str, flags: &[&str], expected: &Value, initial: &Value) {
    let dir = root.join(out);
    let snapshot = || {
        let sweep = dir.join("sweep");
        let artifacts =
            ["trials.jsonl", "plan.txt"].map(|name| fs::read(sweep.join(name)).unwrap());
        let mut paths = files(&dir.join("embeddings"));
        paths.retain(|path| path.extension().is_some_and(|ext| ext == "safetensors"));
        paths.sort();
        let shards: Vec<_> = paths.iter().map(|path| fs::read(path).unwrap()).collect();
        (artifacts, paths, shards)
    };
    let before = snapshot();
    let resumed = train(root, "samples.csv", out, flags, 0);
    assert_eq!(before, snapshot());
    assert_eq!(resumed.get("warnings"), initial.get("warnings"));
    assert_eq!(normalized(resumed, root), *expected);
}

fn write(path: &Path, text: &str) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, text).unwrap();
}

fn check_errors(root: &Path, expected: &[Value]) {
    for label in ["a", "b"] {
        let path = root.join(format!("samples-text/{label}/sample.txt"));
        write(&path, label);
    }
    for case in expected {
        let out = text(&case["out"]);
        let source = text(&case["source"]);
        let changed = case["change"].as_array().map(|change| {
            let path = root.join(text(&change[0]));
            let saved = fs::read(&path).unwrap();
            if let Some(text) = change[1].as_str() {
                fs::write(&path, text).unwrap();
            } else {
                fs::remove_file(&path).unwrap();
            }
            (path, saved)
        });
        let dest = root.join(out);
        let sentinel = case["sentinel"]
            .as_str()
            .map(|name| dest.join(name).join("keep.txt"));
        if let Some(path) = &sentinel {
            write(path, "keep");
        }
        if out == "symlink" {
            #[cfg(not(unix))]
            continue;
            #[cfg(unix)]
            {
                fs::create_dir(root.join(out)).unwrap();
                let target = root.join("non-model/model");
                std::os::unix::fs::symlink(target, root.join("symlink/model")).unwrap();
            }
        }
        let status = case["result"][0].as_i64().unwrap().try_into().unwrap();
        let flags = flags_of(&case["flags"]);
        let mut actual = normalized(train(root, source, out, &flags, status), root);
        let message = text(&actual["error"]["message"]);
        let stage = format!("{{scratch}}/.{out}.");
        let mut message = message.to_owned();
        if let Some(start) = message.find(&stage) {
            let suffix = &message[start + stage.len()..];
            let rest =
                suffix.trim_start_matches(|c: char| c.is_ascii_alphanumeric() || "-_".contains(c));
            message.replace_range(start..message.len() - rest.len(), "<stage>");
        }
        if source != "samples.csv" {
            message = message.replace(&format!("{{scratch}}/{out}"), "<stage>");
        }
        actual["error"]["message"] = json!(message);
        assert_eq!(actual, case["result"][1], "{case}");
        if let Some(path) = sentinel {
            assert_eq!(fs::read_to_string(path).unwrap(), "keep");
        }
        if let Some((path, saved)) = changed {
            fs::write(path, saved).unwrap();
        }
    }
}

fn trial_ids(records: &[Value]) -> Vec<&str> {
    records.iter().map(|row| text(&row["trial_id"])).collect()
}

fn check_partial(root: &Path, status: i32) {
    let dir = root.join("partial");
    tabular::copy_dir(&tabular::fixture("train-partial"), &dir);
    let log = dir.join("sweep/trials.jsonl");
    let saved = fs::read_to_string(&log).unwrap();
    let (first, second) = saved.split_once('\n').unwrap();
    let second: Value = serde_json::from_str(second).unwrap();
    let mut stray = second.clone();
    stray["trial_id"] = json!("t-0042");
    stray["config_hash"] = json!("0".repeat(64));
    let prefix = format!("{first}\n{stray}\n");
    fs::write(&log, format!("{prefix}{{torn")).unwrap();
    let flags = ["--folds", "2", "--max-trials", "2"];
    let resumed = train(root, "samples.csv", "partial", &flags, status);
    assert!(fs::read(log).unwrap().starts_with(prefix.as_bytes()));
    let records = trials(&dir);
    assert_eq!(trial_ids(&records), ["t-0000", "t-0042", "t-0043"]);
    assert_eq!(records[2]["config_hash"], second["config_hash"]);
    assert_eq!(records[2]["seed"], second["seed"]);
    let mut rows = trial_ids(list(&resumed["data"]["rows"]));
    rows.sort_unstable();
    assert_eq!(rows, ["t-0000", "t-0043"]);
}

#[test]
fn tabular_train_matches_python() {
    let golden: Value =
        serde_json::from_slice(include_bytes!("fixtures/oracle/train.json")).unwrap();
    let scratch = tempfile::tempdir().unwrap();
    let root = &scratch.path().canonicalize().unwrap();
    for row in list(&golden["invalid"]) {
        // Rust supports multilabel training beyond this Python oracle.
        if row[0][1] == "multilabel" {
            continue;
        }
        let status = row[1][0].as_i64().unwrap().try_into().unwrap();
        let actual = train(root, "samples.csv", "invalid", &flags_of(&row[0]), status);
        assert_eq!(actual, row[1][1]);
    }
    for case in list(&golden["cases"]) {
        fs::write(root.join("samples.csv"), text(&case["csv"])).unwrap();
        let flags = flags_of(&case["flags"]);
        let stem = format!("{}-{}", text(&case["task"]), flags[3]);
        let rust = format!("{stem}-False");
        let python = &format!("{stem}-True");
        let initial = &case["python"]["envelope"];
        let fixture = tabular::fixture(&format!("train-{stem}"));
        check_run(root, case, &rust, &flags, &fixture);
        check_resume(root, &rust, &flags, &case["rust_resume"], initial);
        tabular::copy_dir(&fixture, &root.join(python));
        check_model(&root.join(python), case);
        check_resume(root, python, &flags, &case["python"]["resume"], initial);
        if stem == "classification-1" {
            let limits = &golden["limits"];
            let mut actual = train(root, "samples.csv", &rust, &flags_of(&limits["flags"]), 0);
            take(&mut actual["data"], "registered");
            assert_eq!(normalized(actual, root), limits["envelope"]);
            check_errors(root, list(&golden["errors"]));
            check_partial(root, case["partial_status"].as_i64().unwrap() as i32);
        }
    }
}
