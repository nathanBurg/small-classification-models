//! Rust sweep against `tests/fixtures/sweep.json`.
//!
//! An earlier Python implementation generated these fixtures.
use scm_sweep::{Dataset, Family, Head, Labels, SweepConfig, Sweeper, Task};
use serde_json::Value;

fn fixture() -> Value {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/sweep.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn f64s(value: &Value) -> Vec<f64> {
    value.as_array().unwrap().iter().map(|item| item.as_f64().unwrap()).collect()
}

fn usizes(value: &Value) -> Vec<usize> {
    value.as_array().unwrap().iter().map(|item| usize::try_from(item.as_u64().unwrap()).unwrap()).collect()
}

#[test]
fn python_fixture_parity() {
    let doc = fixture();
    let seed = doc["seed"].as_u64().unwrap();
    let n_splits = usize::try_from(doc["n_splits"].as_u64().unwrap()).unwrap();
    let mut max_diff = 0.0f64;
    for task in doc["tasks"].as_array().unwrap() {
        let kind = match task["task"].as_str().unwrap() {
            "classification" => Task::Classification,
            "regression" => Task::Regression,
            other => panic!("unknown task {other}"),
        };
        let result = sweep(task, kind, seed, n_splits);
        let folds = task["folds"].as_array().unwrap();
        assert_eq!(result.folds.len(), folds.len());
        for (got, fold) in result.folds.iter().zip(folds) {
            assert_eq!(got.0, usizes(&fold["train"]));
            assert_eq!(got.1, usizes(&fold["val"]));
        }
        let trials = task["trials"].as_array().unwrap();
        assert_eq!(result.trials.len(), trials.len());
        for (index, trial) in trials.iter().enumerate() {
            let row = result.leaderboard.iter().find(|row| row.trial_index == index).unwrap();
            max_diff = max_diff.max((row.score - trial["mean"].as_f64().unwrap()).abs());
            for (got, expected) in row.fold_scores.iter().zip(f64s(&trial["folds"])) {
                max_diff = max_diff.max((got - expected).abs());
            }
        }
        let ranking: Vec<usize> = result.leaderboard.iter().map(|row| row.trial_index).collect();
        assert_eq!(ranking, usizes(&task["ranking"]), "{}", task["task"]);
        assert!(!result.stopped_by_budget);
        assert_eq!(result.summary.as_ref().unwrap().task.primary_metric.as_deref(), Some(task["metric"].as_str().unwrap()));
    }
    println!("parity max abs diff {max_diff:.3e}");
    assert!(max_diff <= 1e-6, "max abs diff {max_diff}");
    let overlap_diff = overlap_parity(&doc["overlap"]);
    println!("overlap parity max abs diff {overlap_diff:.3e}");
    assert!(overlap_diff <= 1e-6, "overlap max abs diff {overlap_diff}");
}

fn overlap_parity(task: &Value) -> f64 {
    let result = sweep(task, Task::Classification, 0, usize::try_from(task["n_splits"].as_u64().unwrap_or(3)).unwrap());
    let mut max_diff = 0.0f64;
    let trials = task["trials"].as_array().unwrap();
    for (index, trial) in trials.iter().enumerate() {
        let row = result.leaderboard.iter().find(|row| row.trial_index == index).unwrap();
        max_diff = max_diff.max((row.score - trial["mean"].as_f64().unwrap()).abs());
        for (got, expected) in row.fold_scores.iter().zip(f64s(&trial["folds"])) {
            max_diff = max_diff.max((got - expected).abs());
        }
    }
    let means: Vec<f64> = trials.iter().map(|trial| trial["mean"].as_f64().unwrap()).collect();
    assert!(means.windows(2).any(|pair| (pair[0] - pair[1]).abs() > 1e-3), "C values did not separate");
    let ranking: Vec<usize> = result.leaderboard.iter().map(|row| row.trial_index).collect();
    assert_eq!(ranking, usizes(&task["ranking"]));
    let winner = result.leaderboard[0].trial_index;
    let Some(Head::Linear(head)) = &result.best else { panic!("expected a linear refit") };
    assert_eq!(head.c, result.trials[winner].config.params["C"].as_f64().unwrap());
    assert_eq!(head.c, task["best_param"].as_f64().unwrap());
    let width = usize::try_from(task["width"].as_u64().unwrap()).unwrap();
    let pred = result.predict(&f64s(&task["holdout_x"]), width).unwrap();
    let expected: Vec<i32> = task["holdout_labels"].as_array().unwrap().iter().map(|item| item.as_i64().unwrap() as i32).collect();
    assert_eq!(pred, expected);
    max_diff
}

fn sweep(task: &Value, kind: Task, seed: u64, n_splits: usize) -> scm_sweep::SweepResult {
    let seed = task.get("seed").and_then(Value::as_u64).unwrap_or(seed);
    let n_splits = task.get("n_splits").and_then(Value::as_u64).map(|n| usize::try_from(n).unwrap()).unwrap_or(n_splits);
    let x = f64s(&task["x"]);
    let width = usize::try_from(task["width"].as_u64().unwrap()).unwrap();
    let grid = f64s(&task["grid"]);
    let (labels, family) = match kind {
        Task::Classification => {
            let names = task["classes"].as_array().unwrap().iter().map(|item| item.as_str().unwrap().to_string()).collect();
            (Labels::Class { y: usizes(&task["y"]), names }, Family::Logreg { c: grid })
        }
        _ => (Labels::Value(f64s(&task["y"])), Family::Ridge { alpha: grid }),
    };
    Sweeper::new(SweepConfig {
        task: kind,
        families: vec![family],
        n_splits,
        max_trials: None,
        time_budget: None,
        max_minutes: None,
        seed,
        folds: None,
        metric: None,
    })
    .fit(&Dataset { x, width, labels })
    .unwrap()
}

#[test]
fn svm_and_ridge_classifier_python_parity() {
    use scm_sweep::SvcKernel::{Linear, Rbf};

    let doc: Value = serde_json::from_str(include_str!("fixtures/svm.json")).unwrap();
    for case in doc["tasks"].as_array().unwrap() {
        let grid = &case["grids"];
        let (task, labels, families) = if case["task"] == "classification" {
            (
                Task::Classification,
                Labels::Class {
                    y: usizes(&case["y"]),
                    names: serde_json::from_value(case["classes"].clone()).unwrap(),
                },
                vec![
                    Family::LinearSvc { c: f64s(&grid["linear_svc"]["C"]) },
                    Family::Svc {
                        c: f64s(&grid["svc"]["C"]),
                        kernel: vec![Linear, Rbf],
                    },
                    Family::Ridge { alpha: f64s(&grid["ridge"]["alpha"]) },
                ],
            )
        } else {
            (
                Task::Regression,
                Labels::Value(f64s(&case["y"])),
                vec![
                    Family::LinearSvr { c: f64s(&grid["linear_svr"]["C"]) },
                    Family::Svr {
                        c: f64s(&grid["svr"]["C"]),
                        kernel: vec![Linear, Rbf],
                    },
                ],
            )
        };
        let data = Dataset {
            x: f64s(&case["x"]),
            width: case["width"].as_u64().unwrap() as usize,
            labels,
        };
        let sweeper = Sweeper::new(SweepConfig {
            task,
            families,
            n_splits: doc["n_splits"].as_u64().unwrap() as usize,
            max_trials: None,
            time_budget: None,
            max_minutes: None,
            seed: doc["seed"].as_u64().unwrap(),
            folds: None,
            metric: None,
        })
        // Python's Sweeper records every task metric.
        .with_full_metrics();
        let result = sweeper.fit(&data).unwrap();
        assert_eq!(serde_json::to_value(&result.folds).unwrap(), case["folds"]);
        assert_eq!(result.summary.as_ref().unwrap().best_trial_id, case["best"].as_str().unwrap());
        let expected = case["trials"].as_array().unwrap();
        assert_eq!(result.trials.len(), expected.len());
        for (got, want) in result.trials.iter().zip(expected) {
            let got = serde_json::to_value(got).unwrap();
            assert_eq!(got["status"], "ok");
            for key in ["trial_id", "seed", "config", "config_hash", "cv_metrics_n_folds"] {
                assert_eq!(got[key], want[key], "{key} in {}", want["trial_id"]);
            }
            for field in ["cv_metrics", "cv_metrics_std"] {
                let metrics = want[field].as_object().unwrap();
                assert_eq!(got[field].as_object().unwrap().len(), metrics.len());
                for (name, expected) in metrics {
                    let diff = (got[field][name].as_f64().unwrap() - expected.as_f64().unwrap()).abs();
                    assert!(diff <= 1e-6, "{} {} {field}.{name} diff={diff}", want["config"]["family"], want["trial_id"]);
                }
            }
        }
    }
}
