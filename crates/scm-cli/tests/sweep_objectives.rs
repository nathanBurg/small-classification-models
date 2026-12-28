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
            .join(format!("sweep-objectives-{}-{id}", std::process::id()));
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
    let value = serde_json::from_slice(&output.stdout)
        .unwrap_or_else(|err| panic!("{err}: {}", String::from_utf8_lossy(&output.stderr)));
    (output.status.code().unwrap(), value)
}

fn sweep(root: &Path, name: &str, objectives: &str, extra: &[&str]) -> (i32, Value) {
    let out = root.join(name);
    let mut args = vec![
        "sweep",
        root.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
        "--folds",
        "2",
        "--optimize-for",
        objectives,
    ];
    args.extend(extra);
    cli(&args)
}

#[test]
fn sweep_discards_output_when_every_trial_fails() {
    let scratch = Scratch::new();
    let root = &scratch.0;
    let source = root.join("data");
    fs::create_dir(&source).unwrap();
    // These finite targets overflow the trial's numerical calculations.
    fs::write(
        source.join("data.csv"),
        "x,label\n0,1e308\n1,-1e308\n2,1.2e308\n3,-1.2e308\n",
    )
    .unwrap();
    let out = root.join("out");
    let args = [
        "sweep",
        source.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
        "--folds",
        "2",
        "--max-trials",
        "1",
        "--task",
        "regression",
    ];
    let expected = json!({
        "success": false,
        "error": {
            "code": "TRAIN_FAILED",
            "message": "sweep has no rankable trials",
            "hint": "See trials.jsonl for the trial error",
        }
    });
    assert_eq!(cli(&args), (7, expected.clone()));
    assert!(!out.exists());

    let mut with_ops = args.to_vec();
    with_ops.extend(["--feature-ops", r#"[{"op":"pca","n_components":2}]"#]);
    assert_eq!(cli(&with_ops), (7, expected.clone()));
    assert!(!out.exists());

    let oracle = &oracle()["failure"];
    assert_eq!(oracle["status"], 7);
    assert_eq!(oracle["envelope"], expected);
    assert_eq!(oracle["out_exists"], false);
}

#[test]
fn sweep_objectives_match_frozen_oracle() {
    let root = Scratch::new();
    let root = &root.0;
    fs::write(
        root.join("data.csv"),
        format!(
            "x,label\n{}",
            "0,0.2\n1,1.3\n2,3.1\n3,4.6\n4,6.8\n5,7.9\n".repeat(10)
        ),
    )
    .unwrap();
    let golden = &oracle()["rankings"];
    for (index, spec) in [
        "balanced",
        "size",
        "latency",
        "accuracy",
        r#"{"size":2,"rmse":3,"head_bytes":1,"mean_per_class_accuracy":0}"#,
    ]
    .into_iter()
    .enumerate()
    {
        let name = format!("run-{index}");
        let (code, envelope) = sweep(root, &name, spec, &[]);
        assert_eq!(code, 0, "{envelope}");
        let data = &envelope["data"];
        let expected = &golden["cases"][index];
        let dir = root.join(&name).join("sweep");
        sweep_schema::validate_artifacts(&dir);
        let summary_text = fs::read_to_string(dir.join("sweep.json")).unwrap();
        let summary: Value = serde_json::from_str(&summary_text).unwrap();
        assert_eq!(json!(keys(&summary)), expected["summary_keys"]);
        let positions: Vec<_> = expected["objective_order"]
            .as_array()
            .unwrap()
            .iter()
            .map(|key| summary_text.rfind(&format!("{key}:")).unwrap())
            .collect();
        assert!(positions.windows(2).all(|pair| pair[0] < pair[1]));
        assert_eq!(data["primary_metric"], "rmse");
        assert_eq!(data["objectives"], expected["objectives"]);

        let path = dir.join("trials.jsonl");
        let mut trials: Vec<Value> = fs::read_to_string(&path)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(
            json!(trials.iter().map(keys).collect::<Vec<_>>()),
            expected["trial_keys"]
        );
        for trial in &trials {
            let p50 = trial["head_ms_p50"].as_f64().unwrap();
            assert!(0.0 <= p50 && p50 <= trial["head_ms_p95"].as_f64().unwrap());
            assert!(trial["fit_seconds"].as_f64().unwrap() >= 0.0);
            match trial["config"]["family"].as_str().unwrap() {
                "ridge" => assert_eq!(trial["head_bytes"], golden["probe_bytes"]),
                "rf" => assert!(trial["head_bytes"].as_u64() > golden["probe_bytes"].as_u64()),
                _ => {}
            }
        }
        let live = live_objective_rows(expected, &trials);
        assert_rows(&data["rows"], &live);
        assert_eq!(data["best_trial_id"], live[0]["trial_id"]);
        assert_eq!(summary["best_trial_id"], data["best_trial_id"]);
        assert_eq!(summary["pareto_trial_ids"], pareto_ids(&live));
        let manifest: Value = serde_json::from_slice(
            &fs::read(root.join(&name).join("model/manifest.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(manifest["sweep"]["trial_id"], data["best_trial_id"]);

        let (code, reread) = cli(&["leaderboard", dir.to_str().unwrap()]);
        assert_eq!(code, 0, "{reread}");
        assert_rows(&reread["data"]["rows"], &live);
        for (i, trial) in trials.iter_mut().enumerate() {
            trial["head_ms_p50"] = json!(i + 1);
            trial["head_ms_p95"] = json!(i + 1);
        }
        write_trials(&path, &trials);
        let (code, reread) = cli(&["leaderboard", dir.to_str().unwrap()]);
        assert_eq!(code, 0, "{reread}");
        let replay = &reread["data"];
        assert_rows(&replay["rows"], &expected["rows"]);
        assert_eq!(replay["best_trial_id"], expected["best"]);
        assert_eq!(pareto_ids(&replay["rows"]), expected["pareto"]);
    }
}

fn write_trials(path: &Path, rows: &[Value]) {
    use std::io::Write;

    let mut log = fs::File::create(path).unwrap();
    for row in rows {
        writeln!(log, "{row}").unwrap();
    }
}

fn oracle() -> Value {
    serde_json::from_slice(include_bytes!("fixtures/oracle/sweep_objectives.json")).unwrap()
}

fn keys(value: &Value) -> Vec<&str> {
    let mut keys: Vec<_> = value
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    keys.sort_unstable();
    keys
}

fn pareto_ids(rows: &Value) -> Value {
    json!(
        rows.as_array()
            .unwrap()
            .iter()
            .filter(|row| row["pareto"] == true)
            .map(|row| &row["trial_id"])
            .collect::<Vec<_>>()
    )
}

// Recompute timing-dependent scores using the frozen metric values and live probes.
fn live_objective_rows(expected: &Value, trials: &[Value]) -> Value {
    if expected["objectives"]["head_ms_p50"].is_null() {
        return expected["rows"].clone();
    }
    let mut rows = expected["rows"].as_array().unwrap().clone();
    for row in &mut rows {
        let trial = trials
            .iter()
            .find(|trial| trial["trial_id"] == row["trial_id"])
            .unwrap();
        row["head_ms_p50"] = trial["head_ms_p50"].clone();
        row["score"] = json!(0.0);
    }
    let axes = expected["objectives"].as_object().unwrap();
    for axis in expected["objective_order"].as_array().unwrap() {
        let axis = axis.as_str().unwrap();
        let weight = axes[axis].as_f64().unwrap();
        let values = rows.iter().map(|row| row[axis].as_f64().unwrap());
        let min = values.clone().reduce(f64::min).unwrap();
        let max = values.reduce(f64::max).unwrap();
        if min != max {
            for row in &mut rows {
                let normalized = (row[axis].as_f64().unwrap() - min) / (max - min);
                row["score"] = json!(row["score"].as_f64().unwrap() + weight * normalized);
            }
        }
    }
    let weighted = |row: &Value, axis: &str| {
        row[axis].as_f64().unwrap() * axes[axis].as_f64().unwrap().signum()
    };
    let pareto: Vec<_> = rows
        .iter()
        .map(|row| {
            !rows.iter().any(|other| {
                axes.keys()
                    .all(|axis| weighted(other, axis) >= weighted(row, axis))
                    && axes
                        .keys()
                        .any(|axis| weighted(other, axis) > weighted(row, axis))
            })
        })
        .collect();
    for (row, pareto) in rows.iter_mut().zip(pareto) {
        row["pareto"] = json!(pareto);
    }
    rows.sort_by(|left, right| {
        right["score"]
            .as_f64()
            .unwrap()
            .partial_cmp(&left["score"].as_f64().unwrap())
            .unwrap()
            .then_with(|| {
                left["primary_std"]
                    .as_f64()
                    .unwrap()
                    .total_cmp(&right["primary_std"].as_f64().unwrap())
            })
            .then_with(|| left["trial_id"].as_str().cmp(&right["trial_id"].as_str()))
    });
    for (i, row) in rows.iter_mut().enumerate() {
        row["rank"] = json!(i + 1);
    }
    json!(rows)
}

fn assert_rows(actual: &Value, expected: &Value) {
    let (actual, expected) = (actual.as_array().unwrap(), expected.as_array().unwrap());
    assert_eq!(actual.len(), expected.len());
    for (left, right) in actual.iter().zip(expected) {
        for key in ["rank", "trial_id", "status", "pareto", "family"] {
            assert_eq!(left[key], right[key], "{key}");
        }
        for key in ["score", "primary", "primary_std"] {
            match (left[key].as_f64(), right[key].as_f64()) {
                (Some(a), Some(b)) => assert!((a - b).abs() <= 1e-12, "{key}: {a} != {b}"),
                _ => assert_eq!(left[key], right[key], "{key}"),
            }
        }
    }
}

#[test]
fn pareto_ties_and_ineligible_trials_match_frozen_oracle() {
    let root = Scratch::new();
    let root = &root.0;
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/leaderboard/sweep");
    fs::copy(fixture.join("sweep.json"), root.join("sweep.json")).unwrap();
    let mut rows: Vec<Value> = fs::read_to_string(fixture.join("trials.jsonl"))
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let mut tied = rows[0].clone();
    tied["trial_id"] = json!("t-aa");
    let mut dominated = tied.clone();
    dominated["trial_id"] = json!("t-dominated");
    dominated["head_bytes"] = json!(101);
    let mut missing = tied.clone();
    missing["trial_id"] = json!("t-nan");
    missing["cv_metrics"]
        .as_object_mut()
        .unwrap()
        .remove("macro_f1");
    rows.extend([dominated, tied, missing]);
    write_trials(&root.join("trials.jsonl"), &rows);
    let (code, actual) = cli(&["leaderboard", root.to_str().unwrap()]);
    assert_eq!(code, 0, "{actual}");
    assert_rows(&actual["data"]["rows"], &oracle()["ties"]);
}

#[test]
fn invalid_objectives_report_the_expected_error() {
    let root = Scratch::new();
    let root = &root.0;
    fs::write(
        root.join("data.csv"),
        "x,label\n0,0.2\n1,1.3\n2,3.1\n3,4.6\n4,6.8\n5,7.9\n",
    )
    .unwrap();
    for (index, (spec, exit, message)) in [
        ("", 5, "optimize_for preset must be non-empty"),
        ("bogus", 5, "unknown objective preset 'bogus'; expected one of accuracy, latency, size, resources, balanced, log_loss, roc_auc, ece"),
        (r#"{"":1}"#, 5, "optimize_for names must be non-empty strings"),
        (r#"{"rmse":true}"#, 5, "optimize_for weights must be numbers"),
        (r#"{"rmse":0}"#, 5, "objectives must name at least one non-zero weight"),
        (r#"{"accuracy":1,"rmse":1}"#, 5, "objectives must name at least one non-zero weight"),
        (r#"{"encoder_ms_p50":-1}"#, 7, "sweep has no rankable trials"),
    ].into_iter().enumerate() {
        let (code, result) = sweep(root, &format!("bad-{index}"), spec, &[]);
        assert_eq!(code, exit, "{result}");
        assert_eq!(result["error"]["message"], message);
    }
    let (code, result) = sweep(root, "nonfinite", r#"{"rmse":1e999}"#, &[]);
    assert_eq!(code, 5);
    assert_eq!(
        result["error"]["message"],
        "objective weight must be finite"
    );
    let (code, result) = sweep(root, "malformed", "{", &[]);
    assert_eq!(code, 5);
    assert!(
        result["error"]["message"]
            .as_str()
            .unwrap()
            .starts_with("invalid --optimize-for: ")
    );
    // A failure after the trials ran discards the staged run.
    assert!(!root.join("bad-6").exists());
}

#[test]
fn log_loss_preset_ranks_probability_heads_and_default_stays_accuracy() {
    let scratch = Scratch::new();
    let root = &scratch.0;
    fs::write(
        root.join("data.csv"),
        "x,label\n-2,a\n-1.5,a\n-1,a\n-0.5,a\n0.5,b\n1,b\n1.5,b\n2,b\n",
    )
    .unwrap();
    let (code, loss) = sweep(
        root,
        "loss",
        "log_loss",
        &["--max-trials", "4", "--task", "classification"],
    );
    assert_eq!(code, 0, "{loss}");
    let data = &loss["data"];
    assert_eq!(data["objectives"], json!({"log_loss": -1.0}));
    let rows = data["rows"].as_array().unwrap();
    let mut ranked = Vec::new();
    for family in ["ridge", "knn", "prototype"] {
        let row = rows
            .iter()
            .find(|row| row["family"] == family)
            .unwrap_or_else(|| panic!("missing {family} in {rows:?}"));
        let value = row["log_loss"].as_f64().expect("log_loss");
        let rank = row["rank"].as_u64().expect("rank");
        assert!(value.is_finite() && rank >= 1, "{family}");
        ranked.push((rank, value));
    }
    ranked.sort_by_key(|(rank, _)| *rank);
    for pair in ranked.windows(2) {
        assert!(pair[0].1 <= pair[1].1, "{ranked:?}");
    }
    let best = rows
        .iter()
        .find(|row| row["trial_id"] == data["best_trial_id"])
        .unwrap();
    let best_loss = best["log_loss"].as_f64().unwrap();
    assert!(
        rows.iter()
            .filter_map(|row| row["log_loss"].as_f64())
            .all(|value| best_loss <= value)
    );

    for (preset, weight) in [("roc_auc", 1.0), ("ece", -1.0)] {
        let (code, value) = sweep(
            root,
            preset,
            preset,
            &["--max-trials", "1", "--task", "classification"],
        );
        assert_eq!(code, 0, "{value}");
        assert_eq!(value["data"]["objectives"][preset], json!(weight));
    }

    let out = root.join("plain");
    let (code, plain) = cli(&[
        "sweep",
        root.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
        "--folds",
        "2",
        "--max-trials",
        "1",
        "--task",
        "classification",
    ]);
    assert_eq!(code, 0, "{plain}");
    assert_eq!(plain["data"]["objectives"], json!({"accuracy": 1.0}));
    assert_eq!(plain["data"]["primary_metric"], "accuracy");
}

#[test]
fn capped_sweep_matches_python_stop_reason() {
    let root = Scratch::new();
    let root = &root.0;
    fs::write(
        root.join("data.csv"),
        "x,label\n0,a\n1,a\n2,a\n3,b\n4,b\n5,b\n",
    )
    .unwrap();
    let golden = oracle();
    let budgets = &golden["budgets"];
    assert_eq!(
        budgets,
        &json!([
            [2, "max_trials", 1],
            [3, "time_budget", 1],
            [3, "max_minutes", 1],
            [3, "max_minutes", 1],
            [3, "time_budget", 1],
            [3, "time_budget", 1],
        ])
    );
    let (code, result) = sweep(root, "capped", "accuracy", &["--max-trials", "1"]);
    assert_eq!(code, 0, "{result}");
    assert_eq!(result["data"]["stop_reason"], budgets[0][1]);
}

#[test]
fn execution_control_errors_and_budget_record() {
    let root = Scratch::new();
    let root = &root.0;
    fs::write(
        root.join("data.csv"),
        "x,label\n-3,a\n-2,a\n-1,a\n1,b\n2,b\n3,b\n",
    )
    .unwrap();
    for (flag, value, message) in [
        ("--max-minutes", "0", "max_minutes must be >= 1"),
        ("--max-minutes", "invalid", "max_minutes must be an int"),
        (
            "--max-threads",
            "1025",
            "--max-threads must be an integer from 1 to 1024",
        ),
        (
            "--max-memory",
            "8796093022208",
            "--max-memory must be below 2**63 bytes",
        ),
    ] {
        let (code, result) = sweep(root, "invalid", "accuracy", &[flag, value]);
        assert_eq!(code, 5, "{result}");
        assert_eq!(result["error"]["message"], message);
    }
    let (code, result) = sweep(
        root,
        "minutes",
        "accuracy",
        &["--max-minutes", "1", "--max-trials", "1"],
    );
    assert_eq!(code, 0, "{result}");
    assert_eq!(result["data"]["stop_reason"], "max_trials");
    let summary: Value =
        serde_json::from_slice(&fs::read(root.join("minutes/sweep/sweep.json")).unwrap()).unwrap();
    assert_eq!(
        summary["search"]["budget"],
        json!({"max_trials": 1, "max_minutes": 1})
    );

    fs::create_dir_all(root.join(".unwritable.lock")).unwrap();
    let (code, result) = sweep(root, "unwritable", "accuracy", &[]);
    assert_eq!(code, 7, "{result}");
    assert!(!root.join("unwritable").exists());
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
#[cfg(target_os = "linux")]
mod streamed_sweep {
    use super::{Scratch, keys, sweep_schema};
    use serde_json::{Value, json};
    use std::{
        collections::BTreeMap,
        fs, io,
        os::{
            fd::AsRawFd,
            unix::process::{CommandExt, ExitStatusExt},
        },
        path::{Path, PathBuf},
        process::{Child, Command, Output, Stdio},
        thread,
        time::{Duration, Instant},
    };

    fn command(root: &Path, out: &str) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_scm"));
        cmd.current_dir(root)
            .env("SCM_HOME", root.join("registry"))
            .args([
                "--json",
                "sweep",
                ".",
                "--out",
                out,
                "--folds",
                "2",
                "--max-threads",
                "1",
                "--max-memory",
                "8192",
            ]);
        cmd
    }

    fn envelope(output: &Output) -> Value {
        serde_json::from_slice(&output.stdout).unwrap_or_else(|err| panic!("{err}: {output:?}"))
    }

    fn trials(path: &Path) -> Vec<Value> {
        fs::read_to_string(path)
            .unwrap()
            .lines()
            .map(|line| {
                let _: scm_core::TrialResult = serde_json::from_str(line).unwrap();
                serde_json::from_str(line).unwrap()
            })
            .collect()
    }

    fn assert_events(stderr: &[u8], expected: &Value) {
        let events: Vec<Value> = std::str::from_utf8(stderr)
            .unwrap()
            .lines()
            .map(|line| {
                let mut event: Value = serde_json::from_str(line).unwrap();
                let timestamp = event.as_object_mut().unwrap().remove("timestamp").unwrap();
                assert_timestamp(timestamp.as_str().unwrap());
                event
            })
            .collect();
        assert_eq!(json!(events), expected["events"]);
        assert_eq!(
            json!(
                events
                    .iter()
                    .map(|event| &event["done"])
                    .collect::<Vec<_>>()
            ),
            expected["flushed"]
        );
    }

    fn assert_timestamp(stamp: &str) {
        let shape = "0000-00-00T00:00:00Z";
        assert_eq!(stamp.len(), shape.len(), "{stamp}");
        assert!(
            stamp.bytes().zip(shape.bytes()).all(|(byte, pattern)| {
                if pattern == b'0' {
                    byte.is_ascii_digit()
                } else {
                    byte == pattern
                }
            }),
            "{stamp}"
        );
        let number = |start, end| stamp[start..end].parse::<u32>().unwrap();
        let (year, month, day) = (number(0, 4), number(5, 7), number(8, 10));
        assert!(year > 0 && (1..=12).contains(&month), "{stamp}");
        let days = match month {
            2 => 28 + u32::from(year % 4 == 0 && (year % 100 != 0 || year % 400 == 0)),
            4 | 6 | 9 | 11 => 30,
            _ => 31,
        };
        assert!((1..=days).contains(&day), "{stamp}");
        assert!(
            number(11, 13) < 24 && number(14, 16) < 60 && number(17, 19) <= 61,
            "{stamp}"
        );
    }

    fn assert_trial(actual: &Value, expected: &Value, dataset_version: &Value) {
        for field in [
            "schema_version",
            "trial_id",
            "status",
            "seed",
            "limits",
            "error",
            "config_hash",
        ] {
            assert_eq!(actual[field], expected[field], "{field}");
        }
        assert_eq!(actual["cv"]["splits"], expected["cv"]["splits"]);
        assert!(actual["cv"]["version"].is_null());
        assert_eq!(expected["cv"]["version"], *dataset_version);
        assert_eq!(actual["runtime"], "rust");
        assert_eq!(expected["runtime"], "python");
        let mut config = expected["config"].clone();
        assert_eq!(config["backend"], "sklearn");
        config["backend"] = json!("rust");
        assert_eq!(actual["config"], config);

        for field in ["cv_metrics", "cv_metrics_std", "cv_metrics_n_folds"] {
            let (got, want) = (&actual[field], &expected[field]);
            match config["family"].as_str().unwrap() {
                "rf" | "mlp" if field != "cv_metrics_n_folds" => {
                    assert_eq!(json!(keys(got)), *want)
                }
                "rf" | "mlp" => assert_eq!(got, want),
                "lightgbm" | "xgboost" => {
                    assert_eq!(keys(got), keys(want));
                    for (key, value) in want.as_object().unwrap() {
                        assert!(
                            (got[key].as_f64().unwrap() - value.as_f64().unwrap()).abs() <= 1e-6,
                            "{field}.{key}: {got} vs {want}"
                        );
                    }
                }
                _ => assert_eq!(
                    got["accuracy"].as_f64().unwrap(),
                    want["accuracy"].as_f64().unwrap(),
                    "{field}"
                ),
            }
        }
    }

    fn assert_completed(
        root: &Path,
        out: &str,
        output: &Output,
        expected: &Value,
        version: &Value,
    ) {
        assert!(output.status.success(), "{output:?}");
        assert_eq!(
            envelope(output)["data"]["stop_reason"],
            expected["stop_reason"]
        );
        assert_events(&output.stderr, expected);
        let dir = root.join(out).join("sweep");
        sweep_schema::validate_artifacts(&dir);
        let rows = trials(&dir.join("trials.jsonl"));
        assert_eq!(
            json!(rows.iter().map(keys).collect::<Vec<_>>()),
            expected["trial_keys"]
        );
        let expected_trials = expected["trials"].as_array().unwrap();
        assert_eq!(rows.len(), expected_trials.len());
        for (row, expected) in rows.iter().zip(expected_trials) {
            assert_trial(row, expected, version);
        }
        let raw = fs::read(dir.join("sweep.json")).unwrap();
        let _: scm_core::SweepSummary = serde_json::from_slice(&raw).unwrap();
        let summary: Value = serde_json::from_slice(&raw).unwrap();
        assert_eq!(json!(keys(&summary)), expected["summary_keys"]);
        for field in [
            "n_trials",
            "best_trial_id",
            "pareto_trial_ids",
            "objectives",
            "trials_file",
        ] {
            assert_eq!(summary[field], expected["summary"][field], "{field}");
        }
    }

    fn snapshot(root: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
        fn visit(dir: &Path, files: &mut BTreeMap<PathBuf, Vec<u8>>) {
            for entry in fs::read_dir(dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    visit(&path, files);
                } else if path.is_file() {
                    files.insert(path.clone(), fs::read(path).unwrap());
                }
            }
        }
        let mut files = BTreeMap::new();
        visit(root, &mut files);
        files
    }

    struct SweepChild(Option<Child>);

    impl Drop for SweepChild {
        fn drop(&mut self) {
            if let Some(child) = &mut self.0 {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }

    fn after_first_trial(
        root: &Path,
        out: &str,
        signal: libc::c_int,
        count: u64,
    ) -> (Output, PathBuf) {
        let mut guard = SweepChild(Some(
            command(root, out)
                .env("SCM_TEST_STOP_AFTER_TRIAL", "1")
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap(),
        ));
        let child = guard.0.as_mut().unwrap();
        let pid = child.id();
        let proc = PathBuf::from(format!("/proc/{pid}"));
        let deadline = Instant::now() + Duration::from_secs(120);
        loop {
            assert!(
                child.try_wait().unwrap().is_none(),
                "sweep exited before stopping"
            );
            let stat = fs::read_to_string(proc.join("stat")).unwrap();
            if stat.rsplit_once(')').unwrap().1.split_whitespace().next() == Some("T") {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "sweep did not stop after trial 1"
            );
            thread::sleep(Duration::from_millis(5));
        }
        let staged = root.join(format!(".{out}.sweep-{pid}"));
        let log = staged.join("sweep/trials.jsonl");
        assert_eq!(
            fs::read_to_string(&log).unwrap().lines().count() as u64,
            count
        );
        let limits = fs::read_to_string(proc.join("limits")).unwrap();
        let limit = limits
            .lines()
            .find_map(|line| line.strip_prefix("Max address space"))
            .unwrap();
        assert_eq!(
            limit
                .split_whitespace()
                .next()
                .unwrap()
                .parse::<u64>()
                .unwrap(),
            8192 << 20
        );

        for signal in [signal, libc::SIGCONT]
            .into_iter()
            .take(if signal == libc::SIGKILL { 1 } else { 2 })
        {
            // SAFETY: pid identifies this stopped child, which has yet to be reaped.
            assert_eq!(
                unsafe { libc::kill(pid as libc::pid_t, signal) },
                0,
                "{}",
                io::Error::last_os_error()
            );
        }
        let deadline = Instant::now() + Duration::from_secs(120);
        while child.try_wait().unwrap().is_none() {
            assert!(
                Instant::now() < deadline,
                "sweep did not exit after signal {signal}"
            );
            thread::sleep(Duration::from_millis(5));
        }
        (guard.0.take().unwrap().wait_with_output().unwrap(), staged)
    }

    pub(super) fn check() {
        let golden: Value =
            serde_json::from_slice(include_bytes!("fixtures/oracle/sweep_stream.json")).unwrap();
        assert_eq!(golden["exit"], 0);
        let cases = &golden["cases"];
        let version = &cases["dataset_version"];
        let scratch = Scratch::new();
        let root = &scratch.0;
        fs::write(root.join("data.csv"), cases["csv"].as_str().unwrap()).unwrap();

        let complete = command(root, "complete").output().unwrap();
        assert_completed(root, "complete", &complete, &cases["complete"], version);
        let capped = command(root, "capped")
            .args(["--max-trials", "1"])
            .output()
            .unwrap();
        assert_eq!(cases["capped"]["stop_reason"], "max_trials");
        assert_completed(root, "capped", &capped, &cases["capped"], version);

        for (signal, case) in [(libc::SIGINT, "sigint"), (libc::SIGTERM, "sigterm")] {
            let expected = &cases[case];
            assert!(expected["stop_reason"].is_null());
            assert_eq!(expected["trials"].as_array().unwrap().len(), 1);
            let out = format!("signal-{signal}");
            let (run, staged) =
                after_first_trial(root, &out, signal, expected["flushed"][0].as_u64().unwrap());
            assert_eq!(run.status.code(), Some(130));
            assert!(run.stdout.is_empty());
            assert!(!root.join(out).exists() && !staged.exists());
            assert_events(&run.stderr, expected);
        }

        let (killed, staged) = after_first_trial(root, "killed", libc::SIGKILL, 1);
        assert_eq!(killed.status.signal(), Some(libc::SIGKILL));
        assert!(!root.join("killed").exists());
        assert_eq!(trials(&staged.join("sweep/trials.jsonl")).len(), 1);

        let complete = root.join("complete");
        fs::write(complete.join("notes.txt"), "kept").unwrap();
        let before = snapshot(&complete);
        let failed = command(root, "complete")
            .args(["--optimize-for", r#"{"encoder_ms_p50": 1}"#])
            .output()
            .unwrap();
        assert_eq!(failed.status.code(), Some(7), "{failed:?}");
        assert_eq!(snapshot(&complete), before);
        let (interrupted, staged) = after_first_trial(root, "complete", libc::SIGINT, 1);
        assert_eq!(interrupted.status.code(), Some(130));
        assert_eq!(snapshot(&complete), before);
        assert!(!staged.exists());

        let mut limited = command(root, "hard-limit");
        // SAFETY: the hook only sets the child's resource limit and reports errno.
        unsafe {
            limited.pre_exec(|| {
                let limit = libc::rlimit {
                    rlim_cur: 4096 << 20,
                    rlim_max: 4096 << 20,
                };
                if libc::setrlimit(libc::RLIMIT_AS, &limit) == 0 {
                    Ok(())
                } else {
                    Err(io::Error::last_os_error())
                }
            });
        }
        let limited = limited.output().unwrap();
        assert_eq!(limited.status.code(), Some(5));
        assert_eq!(
            envelope(&limited)["error"]["message"],
            "--max-memory 8192 MiB is above the process hard limit"
        );

        {
            let lock = fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(root.join(".complete.lock"))
                .unwrap();
            // SAFETY: lock owns this live file descriptor until the end of the block.
            assert_eq!(
                unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) },
                0
            );
            let blocked = command(root, "complete").output().unwrap();
            assert_eq!(blocked.status.code(), Some(7));
            assert!(
                envelope(&blocked)["error"]["message"]
                    .as_str()
                    .unwrap()
                    .starts_with("could not lock ")
            );
            assert_eq!(snapshot(&complete), before);
        }
        let rerun = command(root, "complete").output().unwrap();
        assert_completed(root, "complete", &rerun, &cases["rerun"], version);
        assert_eq!(
            fs::read_to_string(complete.join("notes.txt")).unwrap(),
            "kept"
        );
        for entry in fs::read_dir(root).unwrap() {
            let name = entry.unwrap().file_name();
            let name = name.to_str().unwrap();
            assert!(
                !name.starts_with(".complete.sweep-") && !name.starts_with(".complete.replacing-"),
                "{name}"
            );
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn streamed_trials_and_interrupt_match_frozen_oracle() {
    streamed_sweep::check();
}

mod baseline_zoo {
    use super::*;
    use base64::{Engine, engine::general_purpose::STANDARD};

    fn run(root: &Path, args: &[&str], status: i32) -> Value {
        let output = Command::new(env!("CARGO_BIN_EXE_scm"))
            .current_dir(root)
            .env("SCM_HOME", root.join("registry"))
            .arg("--json")
            .args(args)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(status), "{args:?}: {output:?}");
        serde_json::from_slice(&output.stdout).unwrap()
    }

    fn write_inputs(root: &Path, name: &str, inputs: &Value) {
        let source = root.join(name);
        fs::create_dir(&source).unwrap();
        fs::write(source.join("data.csv"), inputs["csv"].as_str().unwrap()).unwrap();
        let embeddings = STANDARD.decode(inputs["npy"].as_str().unwrap()).unwrap();
        fs::write(root.join(format!("{name}.npy")), embeddings).unwrap();
    }

    fn trials(root: &Path, out: &str) -> Vec<Value> {
        fs::read_to_string(root.join(out).join("sweep/trials.jsonl"))
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }

    fn predict(root: &Path, out: &str, name: &str) -> Vec<Value> {
        run(
            root,
            &[
                "predict",
                "--model",
                &format!("{out}/model"),
                "--embeddings",
                &format!("{name}.npy"),
            ],
            0,
        )["data"]["rows"]
            .as_array()
            .unwrap()
            .clone()
    }

    fn manifest(root: &Path, out: &str) -> Value {
        serde_json::from_slice(&fs::read(root.join(out).join("model/manifest.json")).unwrap())
            .unwrap()
    }

    fn close(actual: &Value, expected: &Value, tolerance: f64, metric: &str) {
        let actual = actual.as_f64().unwrap();
        let expected = expected.as_f64().unwrap();
        assert!(
            (actual - expected).abs() <= tolerance,
            "{metric}: {actual} vs {expected}"
        );
    }

    fn assert_trial(trial: &Value, expected: &Value, primary: &str, ops: &Value) {
        assert_eq!(expected["status"], "ok");
        for field in ["status", "trial_id", "seed", "config_hash"] {
            assert_eq!(trial[field], expected[field], "{field}: {trial}");
        }
        let mut config = expected["config"].clone();
        assert_eq!(config["backend"], "sklearn");
        config["backend"] = json!("rust");
        assert_eq!(trial["config"], config);
        assert_eq!(trial["config"]["features"]["ops"], *ops);

        let metrics = &trial["cv_metrics"];
        match config["family"].as_str().unwrap() {
            "rf" | "mlp" => {
                for field in ["cv_metrics", "cv_metrics_std"] {
                    assert_eq!(json!(keys(&trial[field])), expected[field]);
                }
                assert_eq!(trial["cv_metrics_n_folds"], expected["cv_metrics_n_folds"]);
                // RF bootstraps and MLP initial weights differ across engines.
                assert!(
                    metrics
                        .as_object()
                        .unwrap()
                        .values()
                        .all(|value| { value.as_f64().unwrap().is_finite() })
                );
                assert!(
                    trial["cv_metrics_std"]
                        .as_object()
                        .unwrap()
                        .values()
                        .all(|value| {
                            let value = value.as_f64().unwrap();
                            value.is_finite() && value >= 0.0
                        })
                );
                let upper = if primary == "rmse" {
                    f64::INFINITY
                } else {
                    1.0
                };
                assert!((0.0..=upper).contains(&metrics[primary].as_f64().unwrap()));
            }
            "lightgbm" | "xgboost" => {
                for field in ["cv_metrics", "cv_metrics_std", "cv_metrics_n_folds"] {
                    assert_eq!(keys(&trial[field]), keys(&expected[field]));
                    for (key, value) in expected[field].as_object().unwrap() {
                        close(&trial[field][key], value, 1e-6, key);
                    }
                }
            }
            "svc" => {
                close(
                    &metrics[primary],
                    &expected["cv_metrics"][primary],
                    1e-6,
                    primary,
                );
                for (key, value) in expected["cv_metrics"].as_object().unwrap() {
                    // The inner Platt splits differ across engines.
                    let tolerance = match key.as_str() {
                        "log_loss" | "ece" | "roc_auc" | "roc_auc_ovo" | "top_k_accuracy" => 0.03,
                        _ => 1e-6,
                    };
                    close(&metrics[key], value, tolerance, key);
                }
            }
            _ => close(
                &metrics[primary],
                &expected["cv_metrics"][primary],
                1e-6,
                primary,
            ),
        }
    }

    fn assert_probability_row(row: &Value, classes: &Value) {
        let probabilities = &row["probabilities"];
        assert_eq!(json!(keys(probabilities)), *classes);
        let sum: f64 = probabilities
            .as_object()
            .unwrap()
            .values()
            .map(|p| p.as_f64().unwrap())
            .sum();
        assert!((sum - 1.0).abs() <= 1e-7, "{row}");
    }

    fn assert_serialized_head(root: &Path, out: &str, expected: &Value) {
        let head = fs::read(root.join(out).join("model/head.safetensors")).unwrap();
        safetensors::SafeTensors::deserialize(&head).unwrap();
        assert_eq!(json!(head.len()), expected["file_bytes"]);
        let header_size = u64::from_le_bytes(head[..8].try_into().unwrap()) as usize;
        let header: Value = serde_json::from_slice(&head[8..8 + header_size]).unwrap();
        assert_eq!(header, expected["header"]);
    }

    fn assert_exports(root: &Path, name: &str, case: &Value, args: &[&str]) {
        let regression = name == "regression";
        let (source, objective, budget) = if regression {
            (name, r#"{"rmse":1}"#, "2")
        } else {
            let expected = &case["svc"];
            let mut rerank = args.to_vec();
            rerank.extend(["--optimize-for", r#"{"log_loss":-1}"#]);
            let board = run(root, &rerank, 0);
            let ranked = board["data"]["rows"].as_array().unwrap();
            // kNN vote fractions make log loss finite, and this set is separable.
            assert_eq!(ranked[0]["family"], "knn");
            let knn_loss = ranked[0]["log_loss"].as_f64().unwrap();
            let svc_row = ranked.iter().find(|row| row["family"] == "svc").unwrap();
            assert!(svc_row["rank"].as_u64().unwrap() > 1);
            assert!(svc_row["log_loss"].as_f64().unwrap() > knn_loss);

            // Size keeps the calibrated SVC as the written model for the Platt check.
            let svc_out = format!("{}-svc", args[3]);
            let mut export = args.to_vec();
            export[3] = &svc_out;
            export.extend([
                "--optimize-for",
                r#"{"log_loss":-1,"ece":-1,"head_bytes":-1}"#,
            ]);
            let board = run(root, &export, 0);
            assert_eq!(board["data"]["rows"][0]["family"], expected["family"]);
            assert_eq!(
                manifest(root, &svc_out)["head"]["kernel_svm_tensors"]["prob_a"],
                expected["prob_a"],
            );
            let rows = predict(root, &svc_out, name);
            assert_eq!(rows.len(), case["row_count"].as_u64().unwrap() as usize);
            let labels: Vec<_> = rows
                .iter()
                .map(|row| {
                    assert_probability_row(row, &case["classes"]);
                    let p = &row["probabilities"];
                    if p["a"].as_f64().unwrap() >= p["b"].as_f64().unwrap() {
                        "a"
                    } else {
                        "b"
                    }
                })
                .collect();
            assert_eq!(json!(labels), expected["labels"]);
            write_inputs(root, "interval", &case["interval"]);
            // The same size term keeps the forest ahead of a perfect kNN tie.
            (
                "interval",
                r#"{"log_loss":-1,"ece":-1,"head_bytes":-1}"#,
                "5",
            )
        };

        let expected = &case["forest"];
        let out = format!("{name}-rf");
        let mut forest_args = vec!["sweep", source, "--out", &out];
        forest_args.extend(&args[4..]);
        forest_args.extend(["--optimize-for", objective, "--max-trials", budget]);
        let envelope = run(root, &forest_args, 0);
        let board = &envelope["data"];
        assert_eq!(board["rows"][0]["family"], expected["family"]);
        let manifest = manifest(root, &out);
        assert_eq!(manifest["sweep"]["trial_id"], board["best_trial_id"]);
        assert_eq!(manifest["head"]["layout"], expected["layout"]);
        let winner = trials(root, &out)
            .into_iter()
            .find(|trial| trial["trial_id"] == board["best_trial_id"])
            .unwrap();
        assert_eq!(winner["head_bytes"], expected["probe_bytes"]);

        assert_serialized_head(root, &out, expected);

        let rows = predict(root, &out, source);
        assert_eq!(json!(rows.len()), expected["row_count"]);
        for row in rows {
            if regression {
                let scores = row["scores"].as_array().unwrap();
                assert_eq!(scores.len(), 1);
                assert!(scores[0].as_f64().unwrap().is_finite());
            } else {
                assert_probability_row(&row, &case["classes"]);
            }
        }
        sweep_schema::validate_artifacts(&root.join(out).join("sweep"));
    }

    fn write_modality(root: &Path, name: &str, inputs: &Value) {
        use parquet::data_type::{ByteArray, ByteArrayType};
        use parquet::file::writer::SerializedFileWriter;
        use parquet::schema::parser::parse_message_type;
        use std::sync::Arc;

        let source = root.join(name);
        fs::create_dir(&source).unwrap();
        let mut spec = inputs["dataset"].clone();
        assert_eq!(spec["created_at"], "{created_at}");
        spec["created_at"] = json!("2000-01-01T00:00:00Z");
        fs::write(source.join("dataset.json"), spec.to_string()).unwrap();
        fs::write(
            source.join("excluded.txt"),
            inputs["excluded"].as_str().unwrap(),
        )
        .unwrap();
        let embeddings = STANDARD.decode(inputs["npy"].as_str().unwrap()).unwrap();
        fs::write(root.join(format!("{name}.npy")), embeddings).unwrap();

        let columns = inputs["columns"].as_array().unwrap();
        let mut schema = String::from("message items {\n");
        for column in columns {
            let name = column[0].as_str().unwrap();
            schema.push_str(&format!("REQUIRED BYTE_ARRAY {name} (UTF8);\n"));
        }
        schema.push('}');
        let mut writer = SerializedFileWriter::new(
            fs::File::create(source.join("items.parquet")).unwrap(),
            Arc::new(parse_message_type(&schema).unwrap()),
            Default::default(),
        )
        .unwrap();
        let mut group = writer.next_row_group().unwrap();
        for column in columns {
            let mut output = group.next_column().unwrap().unwrap();
            let values: Vec<_> = column[1]
                .as_array()
                .unwrap()
                .iter()
                .map(|value| ByteArray::from(value.as_str().unwrap()))
                .collect();
            output
                .typed::<ByteArrayType>()
                .write_batch(&values, None, None)
                .unwrap();
            output.close().unwrap();
        }
        group.close().unwrap();
        writer.close().unwrap();
    }

    fn assert_modality(root: &Path, name: &str, case: &Value) {
        write_modality(root, name, &case["inputs"]);
        let out = format!("{name}-rust");
        let npy = format!("{name}.npy");
        let args = [
            "sweep",
            name,
            "--out",
            &out,
            "--seed",
            "0",
            "--folds",
            "2",
            "--embeddings",
            &npy,
            "--modality",
            name,
        ];
        let board = run(root, &args, 0);
        assert_eq!(board["data"]["modality"], name);
        // On XOR, kNN precedes rf and already reaches the maximum primary score.
        assert_eq!(board["data"]["best_trial_id"], case["best_trial_id"]);

        let actual = trials(root, &out);
        let families: Vec<_> = actual
            .iter()
            .map(|trial| &trial["config"]["family"])
            .collect();
        assert_eq!(json!(families), case["families"]);
        let expected = case["trials"].as_array().unwrap();
        assert_eq!(actual.len(), expected.len());
        let ops = if name == "text" {
            json!([{"op": "l2_normalize"}])
        } else {
            json!([])
        };
        for (trial, expected) in actual.iter().zip(expected) {
            assert_trial(trial, expected, "accuracy", &ops);
        }

        let rows = predict(root, &out, name);
        assert_eq!(rows.len(), case["labels"].as_array().unwrap().len());
        let count = case["classes"].as_array().unwrap().len();
        assert!(
            rows.iter()
                .all(|row| row["probabilities"].as_object().unwrap().len() == count)
        );
        if name == "text" {
            // Keep the kNN reranking check on its original candidates before rf.
            let mut rerank = args.to_vec();
            rerank.extend([
                "--max-trials",
                "4",
                "--optimize-for",
                r#"{"accuracy":-1,"head_bytes":2}"#,
            ]);
            let reranked = run(root, &rerank, 0);
            assert_eq!(reranked["data"]["rows"][0]["family"], "knn");
            assert_eq!(
                manifest(root, &out)["sweep"]["trial_id"],
                reranked["data"]["best_trial_id"]
            );
            let rows = predict(root, &out, name);
            assert_eq!(
                json!(rows.iter().map(|row| &row["label"]).collect::<Vec<_>>()),
                case["labels"]
            );

            let mut no_ops = args.to_vec();
            no_ops.extend(["--feature-ops", "[]"]);
            run(root, &no_ops, 0);
            assert_eq!(
                trials(root, &out)[0]["config"]["features"]["ops"],
                json!([])
            );
        }
    }

    fn assert_size_winner(root: &Path, task: &str, family: &str, case: &Value) {
        let name = format!("{task}-{family}");
        write_inputs(root, &name, &case["inputs"]);
        let out = format!("{name}-winner");
        let mut args = vec![
            "sweep",
            &name,
            "--out",
            &out,
            "--task",
            task,
            "--folds",
            "2",
            "--optimize-for",
            case["objective"].as_str().unwrap_or(r#"{"head_bytes":1}"#),
        ];
        let mlp = family == "mlp";
        if mlp {
            args.extend(["--max-trials", "6"]);
        }
        let envelope = run(root, &args, 0);
        let board = &envelope["data"];
        assert_eq!(board["rows"][0]["family"], family);
        let manifest = manifest(root, &out);
        assert_eq!(manifest["sweep"]["trial_id"], board["best_trial_id"]);
        assert_eq!(
            manifest["head"]["layout"],
            if mlp { "mlp" } else { "lightgbm" }
        );
        if !mlp {
            assert_eq!(manifest["head"]["family"], family);
            assert_eq!(
                manifest["head"]["params"]["split"],
                if family == "xgboost" { "<" } else { "<=" }
            );
        }
        let winner = trials(root, &out)
            .into_iter()
            .find(|trial| trial["trial_id"] == board["best_trial_id"])
            .unwrap();
        assert_eq!(winner["head_bytes"], case["probe_bytes"]);

        // The Python probe size is a function of the exported tensor schema.
        assert_serialized_head(root, &out, case);

        let rows = predict(root, &out, &name);
        assert_eq!(json!(rows.len()), case["row_count"]);
        let tolerance = if family == "lightgbm" { 1e-7 } else { 1e-6 };
        if task == "classification" {
            if mlp {
                for row in &rows {
                    assert_probability_row(row, &json!(["a", "b"]));
                }
            } else {
                assert_eq!(
                    json!(rows.iter().map(|row| &row["label"]).collect::<Vec<_>>()),
                    case["labels"]
                );
                for (row, expected) in rows.iter().zip(case["probabilities"].as_array().unwrap()) {
                    for (index, label) in ["a", "b"].into_iter().enumerate() {
                        close(
                            &row["probabilities"][label],
                            &expected[index],
                            tolerance,
                            label,
                        );
                    }
                }
            }
        } else if mlp {
            for row in &rows {
                let scores = row["scores"].as_array().unwrap();
                assert_eq!(scores.len(), 1);
                assert!(scores[0].as_f64().unwrap().is_finite());
            }
        } else {
            for (row, expected) in rows.iter().zip(case["scores"].as_array().unwrap()) {
                close(&row["scores"][0], expected, tolerance, "score");
            }
        }
        sweep_schema::validate_artifacts(&root.join(out).join("sweep"));
    }

    pub(super) fn check_text_fusion_and_exports() {
        let golden: Value =
            serde_json::from_slice(include_bytes!("fixtures/oracle/sweep_zoo_text.json")).unwrap();
        assert_eq!(golden["exit"], 0);
        let root = Scratch::new();
        let cases = &golden["cases"];
        for name in ["text", "fusion"] {
            assert_modality(&root.0, name, &cases[name]);
        }
        for task in ["classification", "regression"] {
            for family in ["mlp", "lightgbm", "xgboost"] {
                assert_size_winner(&root.0, task, family, &cases[format!("{task}-{family}")]);
            }
        }
    }

    pub(super) fn check() {
        let golden: Value =
            serde_json::from_slice(include_bytes!("fixtures/oracle/sweep_zoo.json")).unwrap();
        assert_eq!(golden["exit"], 0);
        let root = Scratch::new();
        let root = &root.0;
        for name in ["classification", "regression"] {
            let case = &golden["cases"][name];
            write_inputs(root, name, &case["inputs"]);
            let out = format!("{name}-rust");
            let args = ["sweep", name, "--out", &out, "--seed", "0", "--folds", "2"];
            let envelope = run(root, &args, 0);
            assert_eq!(envelope["data"]["modality"], "tabular");
            assert_eq!(envelope["data"]["best_trial_id"], case["best_trial_id"]);

            let trials = trials(root, &out);
            let families: Vec<_> = trials
                .iter()
                .map(|trial| &trial["config"]["family"])
                .collect();
            assert_eq!(json!(families), case["families"]);
            let expected = case["trials"].as_array().unwrap();
            assert_eq!(trials.len(), expected.len());
            for (trial, expected) in trials.iter().zip(expected) {
                assert_trial(
                    trial,
                    expected,
                    case["primary"].as_str().unwrap(),
                    &json!([]),
                );
            }

            let rows = predict(root, &out, name);
            assert_eq!(json!(rows.len()), case["row_count"]);
            if name == "classification" {
                let count = case["classes"].as_array().unwrap().len();
                assert!(
                    rows.iter()
                        .all(|row| row["probabilities"].as_object().unwrap().len() == count)
                );
            }
            assert_exports(root, name, case, &args);
        }

        for case in golden["cases"]["invalid_presets"].as_array().unwrap() {
            let error = run(
                root,
                &[
                    "sweep",
                    "classification",
                    "--preset",
                    case["preset"].as_str().unwrap(),
                ],
                case["status"].as_i64().unwrap() as i32,
            );
            for field in ["code", "message"] {
                assert_eq!(error["error"][field], case["error"][field]);
            }
        }
    }
}

#[test]
fn app_baseline_tabular_zoo_matches_frozen_python_and_exports_nonlinear_winners() {
    baseline_zoo::check();
}

#[test]
fn app_baseline_text_fusion_and_mlp_booster_exports_match_frozen_oracle() {
    baseline_zoo::check_text_fusion_and_exports();
}
