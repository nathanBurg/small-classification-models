//! `scm-sweep` reads a Python run directory. `generate_run.py` writes the cache
//! with `EmbeddingCache.put_many` and the fold file `scm train` writes.

use serde_json::{Value, json};
use std::fs;
use std::path::{Path, PathBuf};

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(name: &str) -> PathBuf {
    let dir = repo().join("target").join(format!("scm-sweep-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn missing_cache_is_distinct() {
    let dir = scratch("missing");
    let text = scm_sweep::run_dir(&dir).unwrap_err().to_string();
    assert!(text.contains("missing cache") && !text.contains("corrupt cache"), "{text}");
}

#[test]
fn corrupt_cache_is_distinct() {
    let dir = scratch("corrupt");
    let fp = "43f778caee308e8f7052d76dec4a96451727f1eb5354b9b89531ae1ef468baeb";
    let cache = dir.join("embeddings").join(fp);
    std::fs::create_dir_all(cache.join("shards")).unwrap();
    std::fs::write(cache.join("spec.json"), r#"{"schema_version":1,"name":"synthetic","modality":"tabular","model_id":"scm/synthetic","revision":"synthetic-0","pooling":"mean","dim":2,"dtype":"float32","backends":["ort"],"license":"apache-2.0"}"#).unwrap();
    std::fs::write(cache.join("shards/part-01KF0RDQG06CSK6CSK6CSK6CSK.safetensors"), b"truncated").unwrap();
    let text = scm_sweep::run_dir(&dir).unwrap_err().to_string();
    assert!(text.contains("corrupt cache") && text.contains("safetensors") && !text.contains("missing cache"), "{text}");
}

#[test]
fn unknown_family_is_distinct() {
    let dir = scratch("family");
    std::fs::write(dir.join("project.json"), r#"{"sweep":{"families":["unknown_model"]}}"#).unwrap();
    let text = scm_sweep::run_dir(&dir).unwrap_err().to_string();
    assert!(text.contains("unknown family: unknown_model"), "{text}");
}

fn oracle() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/oracle")
}

fn copy_tree(source: &Path, dest: &Path) {
    fs::create_dir_all(dest).unwrap();
    for entry in fs::read_dir(source).unwrap() {
        let entry = entry.unwrap();
        let target = dest.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_tree(&entry.path(), &target);
        } else {
            fs::copy(entry.path(), target).unwrap();
        }
    }
}

fn copy_fixture(label: &str, source: &Path) -> PathBuf {
    let dir = scratch(label);
    copy_tree(source, &dir);
    dir
}

fn write_fixture(label: &str) -> PathBuf {
    copy_fixture(label, &oracle().join("base"))
}

fn rewrite_first_fold(dir: &Path, variant: &str) {
    fs::copy(oracle().join(variant), dir.join("dataset/splits/cv.parquet")).unwrap();
}

fn assert_fold_rejected(label: &str, bad: i32) {
    let dir = write_fixture(label);
    rewrite_first_fold(&dir, "fold-neg.parquet");
    let text = scm_sweep::run_dir(&dir).unwrap_err().to_string();
    assert!(text.contains("cv.parquet") && text.contains(&format!("fold id {bad}")) && text.contains("outside"), "{text}");
    assert!(!dir.join("sweep").exists(), "wrote sweep after a bad fold: {text}");
}

#[test]
fn negative_fold_is_rejected() {
    assert_fold_rejected("fold-neg", -1);
}

#[test]
fn fold_id_equal_to_k_is_rejected() {
    let dir = write_fixture("fold-k");
    let manifest: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("dataset/splits/splits.json")).unwrap()).unwrap();
    let k = manifest["splits"]["cv"]["k"].as_i64().expect("manifest k");
    let k = i32::try_from(k).unwrap();
    rewrite_first_fold(&dir, "fold-k.parquet");
    let text = scm_sweep::run_dir(&dir).unwrap_err().to_string();
    assert!(text.contains("cv.parquet") && text.contains(&format!("fold id {k}")) && text.contains("outside"), "{text}");
    assert!(!dir.join("sweep").exists(), "wrote sweep after fold id k: {text}");
}

#[test]
fn python_loads_the_leaderboard() {
    let dir = write_fixture("e2e");
    let result = scm_sweep::run_dir(&dir).unwrap_or_else(|err| panic!("{err}"));
    assert_oracle(&dir, "base", &result);
}

#[test]
fn run_dir_searches_new_families() {
    let dir = write_fixture("svm-families");
    std::fs::write(dir.join("project.json"), r#"{"sweep":{"families":["svc","linear_svc","ridge"]}}"#).unwrap();
    let result = scm_sweep::run_dir(&dir).unwrap();
    let trials: Vec<_> = result
        .trials
        .iter()
        .map(|trial| {
            assert_eq!(trial.status, scm_core::TrialStatus::Ok);
            serde_json::to_value(&trial.config).unwrap()
        })
        .collect();
    assert_eq!(trials.iter().map(|config| config["family"].as_str().unwrap()).collect::<Vec<_>>(), ["svc", "linear_svc", "ridge"]);
    assert_eq!(trials[0]["params"], serde_json::json!({"C": 1.0, "kernel": "linear"}));
    assert_eq!(trials[1]["params"], serde_json::json!({"C": 1.0}));
    assert_eq!(trials[2]["params"], serde_json::json!({"alpha": 1.0}));

    std::fs::write(dir.join("project.json"), r#"{"sweep":{"families":["svr"]}}"#).unwrap();
    assert_eq!(scm_sweep::run_dir(&dir).unwrap_err().to_string(), "Invalid input: unknown family: svr does not support classification");
}

#[test]
fn run_dir_exports_rf_winner() {
    let dir = write_fixture("rf-family");
    std::fs::write(dir.join("project.json"), r#"{"sweep":{"families":["rf"]}}"#).unwrap();
    assert_run_dir_export(&dir, "rf");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn run_dir_exports_mlp_winner() {
    assert_family_export("mlp");
}

#[test]
fn run_dir_exports_lightgbm_winner() {
    assert_family_export("lightgbm");
}

#[test]
fn run_dir_exports_xgboost_winner() {
    assert_family_export("xgboost");
}

fn assert_family_export(family: &str) {
    let dir = copy_fixture(family, &oracle().join(family));
    let result = assert_run_dir_export(&dir, family);
    assert_oracle(&dir, family, &result);
    fs::remove_dir_all(dir).unwrap();
}

#[test]
#[ignore = "writes Rust outputs for oracle regeneration"]
fn dump_oracle_runs() {
    let fixtures = PathBuf::from(std::env::var_os("SCM_ORACLE_FIXTURES").unwrap());
    let output = PathBuf::from(std::env::var_os("SCM_ORACLE_DUMP").unwrap());
    for scenario in ["base", "mlp", "lightgbm", "xgboost"] {
        let dir = copy_fixture(&format!("dump-{scenario}"), &fixtures.join(scenario));
        scm_sweep::run_dir(&dir).unwrap();
        for name in ["sweep", "model"] {
            if dir.join(name).is_dir() {
                copy_tree(&dir.join(name), &output.join(scenario).join(name));
            }
        }
        fs::remove_dir_all(dir).unwrap();
    }
}

fn assert_run_dir_export(dir: &Path, family: &str) -> scm_sweep::SweepResult {
    let result = scm_sweep::run_dir(dir).unwrap();
    assert_eq!(result.trials.len(), 1);
    assert_eq!(result.trials[0].status, scm_core::TrialStatus::Ok);
    assert!(result.trials[0].cv_metrics.as_ref().unwrap().contains_key("log_loss"));
    let model = scm_models::Model::load(&dir.join("model")).unwrap();
    assert_eq!(model.manifest.head.family, family);
    result
}

fn assert_oracle(dir: &Path, scenario: &str, result: &scm_sweep::SweepResult) {
    let goldens: Value = serde_json::from_slice(include_bytes!("oracle/run.json")).unwrap();
    let expected = &goldens[scenario];
    assert_eq!(expected["check_exit"], 0);

    // Python validated these on-disk documents against the contract schemas.
    // Compare the validated snapshots with timestamps and metric values masked.
    let sweep = dir.join("sweep");
    let mut summary: Value = serde_json::from_slice(&fs::read(sweep.join("sweep.json")).unwrap()).unwrap();
    for key in ["started_at", "finished_at"] {
        assert!(summary[key].is_string(), "{key}");
        summary[key] = json!("{timestamp}");
    }
    assert_eq!(summary, expected["summary"]);
    assert_eq!(summary["best_trial_id"], expected["best_trial_id"]);
    assert_eq!(summary["objectives"], expected["objectives"]);
    assert_eq!(summary["task"]["primary_metric"], expected["primary_metric"]);
    assert_eq!(json!(result.leaderboard.iter().map(|row| &row.trial_id).collect::<Vec<_>>()), expected["ranked_ids"]);

    let mut trials = Vec::new();
    let tolerance = if scenario == "xgboost" { 1e-6 } else { 1e-5 };
    let mut diff = 0.0_f64;
    for line in fs::read_to_string(sweep.join("trials.jsonl")).unwrap().lines() {
        let mut trial: Value = serde_json::from_str(line).unwrap();
        let id = trial["trial_id"].as_str().unwrap();
        let metrics = trial["cv_metrics"].as_object().unwrap();
        if scenario == "mlp" {
            assert!(metrics.values().all(|value| value.as_f64().unwrap().is_finite()));
            assert!((0.0..=1.0).contains(&metrics["accuracy"].as_f64().unwrap()));
        } else {
            let wanted = &expected["means"][id];
            assert!(metrics.contains_key("macro_f1") && wanted["macro_f1"].is_number());
            diff = diff.max(metric_diff(metrics, wanted));
            if scenario != "base" {
                let std = trial["cv_metrics_std"].as_object().unwrap();
                assert!(metric_diff(std, &expected["deviations"][id]) <= 1e-6, "{id} deviation");
            }
        }
        for key in ["cv_metrics", "cv_metrics_std"] {
            for value in trial[key].as_object_mut().unwrap().values_mut() {
                assert!(value.is_number(), "{key}");
                *value = json!(0);
            }
        }
        trials.push(trial);
    }
    assert_eq!(json!(trials), expected["trials"]);
    assert!(diff <= tolerance, "{scenario}: metric diff {diff}");
    let recorded = expected["diff"].as_f64().unwrap();
    assert!((diff - recorded).abs() <= tolerance, "{scenario}: {diff} vs {recorded}");
}

fn metric_diff(got: &serde_json::Map<String, Value>, expected: &Value) -> f64 {
    let expected = expected.as_object().unwrap();
    assert_eq!(got.keys().collect::<Vec<_>>(), expected.keys().collect::<Vec<_>>());
    got.iter().map(|(key, value)| (value.as_f64().unwrap() - expected[key].as_f64().unwrap()).abs()).fold(0.0, f64::max)
}
