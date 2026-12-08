use scm_sweep::{Dataset, Family, Labels, SweepConfig, Sweeper, Task};
use serde_json::{Value, from_value};
use std::{collections::BTreeMap, fs, path::Path, process::Command};

fn sweep(scratch: &Path, command: &Value) -> Value {
    let args: Vec<String> = from_value(command["args"].clone()).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_scm"))
        .args(["--json", "sweep"])
        .args(&args)
        .current_dir(scratch)
        .env("SCM_HOME", scratch.join("registry"))
        .output()
        .unwrap();
    assert_eq!(
        output.status.code(),
        Some(command["status"].as_i64().unwrap() as i32),
        "{args:?}: {}
{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

fn check_cli(scratch: &Path, kind: &str, case: &Value) {
    let dataset = scratch.join(kind);
    fs::create_dir(&dataset).unwrap();
    let csv = dataset.join("data.csv");
    fs::write(&csv, case["data"].as_str().unwrap()).unwrap();

    let failures = case["failures"].as_array().unwrap();
    let (invalid_labels, failures) = match case["bad_data"].as_str() {
        Some(data) => {
            let (last, before) = failures.split_last().unwrap();
            (Some((data, last)), before)
        }
        None => (None, failures.as_slice()),
    };
    let check_error = |failure: &Value| {
        assert_eq!(
            sweep(scratch, failure)["error"]["message"],
            failure["message"]
        );
    };
    for failure in failures {
        check_error(failure);
    }

    let success = &case["success"];
    if !success.is_null() {
        let output = sweep(scratch, success);
        assert_eq!(output["data"]["primary_metric"], case["primary"]);
        let trial: Value = serde_json::from_slice(
            &fs::read(scratch.join(format!("{kind}-out/sweep/trials.jsonl"))).unwrap(),
        )
        .unwrap();
        let actual: BTreeMap<String, f64> = from_value(trial["cv_metrics"].clone()).unwrap();
        let expected: BTreeMap<String, f64> = from_value(success["metrics"].clone()).unwrap();
        assert!(
            actual.keys().eq(expected.keys()),
            "{kind}: {actual:?} vs {expected:?}"
        );
        let diff = expected
            .iter()
            .map(|(key, value)| (actual[key] - value).abs())
            .fold(0.0, f64::max);
        assert!(diff <= 0.005, "{kind} CLI max diff: {diff}");
    }

    if let Some((data, failure)) = invalid_labels {
        fs::write(csv, data).unwrap();
        check_error(failure);
    }
}

#[test]
fn continuous_tasks_match_python_folds_metrics_and_errors() {
    let oracle: Value =
        serde_json::from_slice(include_bytes!("fixtures/oracle/sweep_tasks.json")).unwrap();
    assert_eq!(oracle["exit"], 0);
    let cases = oracle["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 5);
    let scratch = tempfile::tempdir().unwrap();
    for (name, contents) in [
        (
            "left.npy",
            include_bytes!("fixtures/oracle/sweep_tasks-inputs/left.npy").as_slice(),
        ),
        (
            "right.npy",
            include_bytes!("fixtures/oracle/sweep_tasks-inputs/right.npy").as_slice(),
        ),
        (
            "short.npy",
            include_bytes!("fixtures/oracle/sweep_tasks-inputs/short.npy").as_slice(),
        ),
    ] {
        fs::write(scratch.path().join(name), contents).unwrap();
    }
    for (task, case) in [
        Task::QualityScoring,
        Task::AnomalyDetection,
        Task::Similarity,
        Task::Reranking,
        Task::RelevanceScoring,
    ]
    .into_iter()
    .zip(cases)
    {
        assert_eq!(case["kind"], task.name());
        check_cli(scratch.path(), task.name(), case);
        let y = from_value(case["y"].clone()).unwrap();
        let labels = if task.is_ranking() {
            Labels::Ranking {
                y,
                queries: from_value(case["groups"].clone()).unwrap(),
            }
        } else {
            Labels::Value(y)
        };
        let data = Dataset {
            x: from_value(case["x"].clone()).unwrap(),
            width: case["width"].as_u64().unwrap() as usize,
            labels,
        };
        let config = |family| SweepConfig {
            task,
            families: vec![family],
            n_splits: 3,
            max_trials: None,
            time_budget: None,
            max_minutes: None,
            seed: 573,
            folds: None,
            metric: None,
        };
        let result = Sweeper::new(config(Family::Ridge { alpha: vec![1.0] }))
            .with_feature_ops(from_value(case["ops"].clone()).unwrap())
            .fit(&data)
            .unwrap();
        assert_eq!(serde_json::to_value(result.folds).unwrap(), case["folds"]);
        assert_eq!(
            result
                .summary
                .as_ref()
                .unwrap()
                .task
                .primary_metric
                .as_deref(),
            case["primary"].as_str()
        );
        let diff = (result.leaderboard[0].score - case["expected"].as_f64().unwrap()).abs();
        println!("{} primary diff {diff}", task.name());
        assert!(diff <= 0.005);
        let error = Sweeper::new(config(Family::Logreg { c: vec![1.0] }))
            .fit(&data)
            .err()
            .unwrap();
        assert!(
            matches!(error, scm_core::Error::InvalidInput(text) if Some(text.as_str()) == case["unsupported"].as_str())
        );
    }
}
