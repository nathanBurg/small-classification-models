use scm_sweep::{Dataset, Family, Labels, SweepConfig, Sweeper, Task};
use std::time::Duration;

fn class_data() -> Dataset {
    Dataset {
        x: vec![-2.0, -1.0, 1.0, 2.0],
        width: 1,
        labels: Labels::Class {
            y: vec![0, 0, 1, 1],
            names: vec!["0".into(), "1".into()],
        },
    }
}

fn classify(families: Vec<Family>, max_trials: Option<u32>, time_budget: Option<Duration>) -> SweepConfig {
    SweepConfig {
        task: Task::Classification,
        families,
        n_splits: 2,
        max_trials,
        time_budget,
        max_minutes: None,
        seed: 0,
        folds: None,
        metric: None,
    }
}

#[test]
fn svc_checks_the_kernel_limit_on_folds_and_refit() {
    use scm_core::{ModelFamily, TrialStatus};
    let config = classify(vec![Family::AppBaselineSvc, Family::Prototype { metric: vec!["euclidean".into()] }], None, None);
    let sweep = Sweeper::new(config);
    let binary = |n| Dataset {
        x: (0..n).map(|i| if i % 2 == 0 { -1.0 } else { 1.0 }).collect(),
        width: 1,
        labels: Labels::Class {
            y: (0..n).map(|i| i % 2).collect(),
            names: vec!["left".into(), "right".into()],
        },
    };
    let small = sweep.fit(&binary(40)).unwrap();
    assert_eq!(small.trials[0].status, TrialStatus::Ok);
    assert_eq!(small.leaderboard[0].trial_id, small.trials[0].trial_id);
    assert_eq!(small.leaderboard[0].fold_scores, [1.0, 1.0]);
    assert_eq!(small.predict(&[-1.0, 1.0], 1).unwrap(), [0, 1]);

    // SVC wins ties in this grid. Both folds fit exactly, but the refit would fail.
    let refit = sweep.fit(&binary(14_480)).unwrap();
    assert!(refit.folds.iter().all(|(train, _)| train.len() == 7240));
    assert_eq!(refit.trials[0].status, TrialStatus::Pruned);
    assert_eq!(refit.leaderboard[0].trial_id, refit.trials[1].trial_id);
    assert_eq!(refit.predict(&[-1.0, 1.0], 1).unwrap(), [0, 1]);

    let large = sweep.fit(&binary(14_484)).unwrap();
    let svc = &large.trials[0];
    assert_eq!(svc.config.family, ModelFamily::Svc);
    assert_eq!(svc.status, TrialStatus::Pruned);
    assert_eq!(
        svc.error.as_deref(),
        Some("svc excluded: a training fold uses 7242 rows for one class pair, above the 7240 rows that fit the 200 MiB SVC kernel cache")
    );
    assert!(svc.cv_metrics.is_none());
    assert_eq!(large.trials[1].status, TrialStatus::Ok);
    assert_eq!(large.leaderboard.len(), 1);
    assert_eq!(large.leaderboard[0].trial_id, large.trials[1].trial_id);
    let counts = large.summary.unwrap().n_trials;
    assert_eq!((counts.ok, counts.pruned, counts.failed), (1, 1, 0));
}

#[test]
fn max_trials_stops_after_one() {
    let families = vec![Family::Logreg { c: vec![0.1, 1.0] }];
    let result = Sweeper::new(classify(families, Some(1), None)).fit(&class_data()).unwrap();
    assert_eq!(result.trials.len(), 1);
    assert_eq!(result.leaderboard.len(), 1);
    assert_eq!(result.leaderboard[0].trial_index, 0);
    assert!(result.stopped_by_budget);
}

#[test]
fn tiny_time_budget_completes_nothing() {
    let families = vec![Family::Logreg { c: vec![0.1, 1.0] }];
    let result = Sweeper::new(classify(families, None, Some(Duration::ZERO))).fit(&class_data()).unwrap();
    assert!(result.summary.is_none());
    assert!(result.best.is_none());
    assert!(result.leaderboard.is_empty());
    assert!(result.trials.is_empty());
    assert_eq!(result.folds.len(), 2);
    assert!(result.stopped_by_budget);
    assert_eq!(result.stop_reason, Some("time_budget"));
}

#[test]
fn empty_grid_and_no_families() {
    let err = Sweeper::new(classify(vec![Family::Logreg { c: vec![] }], None, None)).fit(&class_data()).unwrap_err();
    assert!(err.to_string().contains("empty hyperparameter grid"), "{err}");
    let err = Sweeper::new(classify(vec![], None, None)).fit(&class_data()).unwrap_err();
    assert!(err.to_string().contains("no families"), "{err}");
}

#[test]
fn family_task_mismatch() {
    let data = Dataset {
        x: vec![0.0, 1.0, 2.0, 3.0],
        width: 1,
        labels: Labels::Value(vec![0.0, 1.0, 2.0, 3.0]),
    };
    let config = SweepConfig {
        task: Task::Regression,
        families: vec![Family::Logreg { c: vec![1.0] }],
        n_splits: 2,
        max_trials: None,
        time_budget: None,
        max_minutes: None,
        seed: 0,
        folds: None,
        metric: None,
    };
    let err = Sweeper::new(config).fit(&data).unwrap_err();
    assert!(err.to_string().contains("logreg"), "{err}");
}

#[test]
fn two_runs_match() {
    let families = vec![Family::Logreg { c: vec![0.5, 1.0] }];
    let once = Sweeper::new(classify(families.clone(), None, None)).fit(&class_data()).unwrap();
    let twice = Sweeper::new(classify(families, None, None)).fit(&class_data()).unwrap();
    assert_eq!(once.leaderboard, twice.leaderboard);
    assert_eq!(once.folds, twice.folds);
    assert_eq!(once.stopped_by_budget, twice.stopped_by_budget);
    assert_eq!(once.summary.unwrap().best_trial_id, twice.summary.unwrap().best_trial_id);
}

#[test]
fn failed_trial_in_the_middle_is_not_best() {
    let families = vec![Family::Logreg { c: vec![1.0, -1.0, 0.5] }];
    let result = Sweeper::new(classify(families, None, None)).fit(&class_data()).unwrap();
    assert_eq!(result.trials.len(), 3);
    assert!(!result.stopped_by_budget);
    let failed = serde_json::to_value(&result.trials[1]).unwrap();
    assert_eq!(failed["status"], "failed");
    assert!(failed["error"].as_str().unwrap().contains("C must"), "{failed}");
    assert_eq!(failed["config"]["features"]["encoders"][0]["encoder_id"], "precomputed");
    assert!(result.leaderboard.iter().all(|row| row.trial_index != 1));
    let summary = result.summary.unwrap();
    assert_ne!(summary.best_trial_id, result.trials[1].trial_id);
    assert_eq!(summary.n_trials.ok, 2);
    assert_eq!(summary.n_trials.failed, 1);

    let failed = Sweeper::new(classify(vec![Family::Logreg { c: vec![-1.0, 0.0] }], None, None)).fit(&class_data()).unwrap();
    assert!(failed.summary.is_none());
    assert!(failed.best.is_none());
    assert!(failed.leaderboard.is_empty());
    assert_eq!(failed.trials.len(), 2);
    assert!(failed.trials.iter().all(|trial| trial.status == scm_core::TrialStatus::Failed));
    assert_eq!(failed.folds, result.folds);
    assert!(!failed.stopped_by_budget);
    assert_eq!(failed.stop_reason, None);
}

#[test]
fn knn_and_prototype_complete() {
    let families = vec![Family::Knn { n_neighbors: vec![1, 3] }, Family::Prototype { metric: vec!["euclidean".into()] }];
    let result = Sweeper::new(classify(families, None, None)).fit(&class_data()).unwrap();
    assert_eq!(result.trials.len(), 3);
    assert_eq!(result.leaderboard.len(), 3);
    let knn = serde_json::to_value(&result.trials[0]).unwrap();
    assert_eq!(knn["status"], "ok");
    assert_eq!(knn["config"]["family"], "knn");
    assert_eq!(knn["config"]["params"]["n_neighbors"], 1);
    let prototype = serde_json::to_value(&result.trials[2]).unwrap();
    assert_eq!(prototype["config"]["family"], "prototype");
    assert_eq!(prototype["config"]["params"]["metric"], "euclidean");
    assert_eq!(result.leaderboard.iter().find(|row| row.trial_index == 0).unwrap().score, 1.0);
    assert_eq!(result.leaderboard.iter().find(|row| row.trial_index == 2).unwrap().score, 1.0);
}

#[test]
fn trial_result_meets_encoder_min_items() {
    let result = Sweeper::new(classify(vec![Family::Logreg { c: vec![1.0] }], None, None)).fit(&class_data()).unwrap();
    let trial = serde_json::to_value(&result.trials[0]).unwrap();
    let schema: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../contracts/schemas/trial_result.json")).unwrap()).unwrap();
    for key in schema["required"].as_array().unwrap() {
        assert!(trial.get(key.as_str().unwrap()).is_some(), "{key}");
    }
    let encoders = trial["config"]["features"]["encoders"].as_array().unwrap();
    let spec = &schema["$defs"]["FeatureConfig"]["properties"]["encoders"];
    assert!(encoders.len() as u64 >= spec["minItems"].as_u64().unwrap());
    assert_eq!(encoders[0]["encoder_id"], "precomputed");
    let pooling = encoders[0]["pooling"].as_str().unwrap();
    assert!(spec["items"]["properties"]["pooling"]["enum"].as_array().unwrap().iter().any(|item| item.as_str() == Some(pooling)));
    assert_eq!(trial["schema_version"], 1);
    assert_eq!(trial["runtime"], "rust");
    assert_eq!(trial["status"], "ok");
    assert_eq!(trial["config_hash"].as_str().unwrap().len(), 64);
}

#[test]
fn provided_folds_reject_out_of_bounds_and_overlap() {
    let data = class_data();
    for (bad, message) in [
        ((vec![usize::MAX], vec![1]), "train fold index is out of bounds"),
        ((vec![0], vec![usize::MAX]), "validation fold index is out of bounds"),
        ((vec![0], vec![0]), "fold train and validation indices overlap"),
    ] {
        let mut config = classify(vec![Family::Logreg { c: vec![1.0] }], None, None);
        config.folds = Some(vec![bad, (vec![1], vec![0])]);
        let error = Sweeper::new(config).fit(&data).unwrap_err();
        assert!(matches!(error, scm_core::Error::InvalidInput(text) if text == message));
    }
}

#[test]
fn incompatible_families_report_the_task() {
    use scm_sweep::SvcKernel::Linear;
    for (task, family, expected) in [
        (Task::Regression, Family::Knn { n_neighbors: vec![3] }, "knn does not support regression"),
        (Task::Regression, Family::LinearSvc { c: vec![1.0] }, "linear_svc does not support regression"),
        (Task::Regression, Family::Svc { c: vec![1.0], kernel: vec![Linear] }, "svc does not support regression"),
        (Task::Classification, Family::LinearSvr { c: vec![1.0] }, "linear_svr does not support classification"),
        (Task::Classification, Family::Svr { c: vec![1.0], kernel: vec![Linear] }, "svr does not support classification"),
    ] {
        let mut config = classify(vec![family], None, None);
        config.task = task;
        let error = Sweeper::new(config).fit(&class_data()).unwrap_err();
        assert_eq!(error.to_string(), format!("Invalid input: unknown family: {expected}"));
    }
}
