#[path = "support/schema.rs"]
mod schema;

#[path = "support/sweep_schema.rs"]
mod sweep_schema;

use base64::{Engine, engine::general_purpose::STANDARD};
use parquet::file::reader::{FileReader, SerializedFileReader};
use serde_json::{Value, json};
use std::{fmt::Write, fs, path::Path, process::Command};

use scm_core::redact::Redactor;
use scm_sweep::{Dataset, Family, Labels, NamedCv, SweepConfig, Sweeper, Task};

fn text(v: &Value) -> &str {
    v.as_str().unwrap()
}

fn array(v: &Value) -> &[Value] {
    v.as_array().unwrap()
}

fn cli(root: &Path, args: &str, status: i32) -> Value {
    let output = Command::new(env!("CARGO_BIN_EXE_scm"))
        .current_dir(root)
        .env("SCM_HOME", root.join("registry"))
        .env("SCM_CACHE_DIR", root.join("cache"))
        .arg("--json")
        .args(args.split(' '))
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let code = output.status.code();
    assert_eq!(code, Some(status), "{args}\n{stdout}\n{stderr}");
    serde_json::from_slice(&output.stdout).unwrap()
}

fn read(path: impl AsRef<Path>) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

fn close(got: &Value, want: &Value, abs: f64, rel: f64) {
    let (got, want) = (got.as_f64().unwrap(), want.as_f64().unwrap());
    let tolerance = abs.max(rel * got.abs().max(want.abs()));
    assert!((got - want).abs() <= tolerance, "{got} vs {want}");
}

fn metrics(got: &Value, want: &Value, abs: f64, rel: f64) {
    let got = got.as_object().unwrap();
    let want = want.as_object().unwrap();
    assert!(got.keys().eq(want.keys()), "{got:?} vs {want:?}");
    for (key, value) in want {
        if value.is_null() {
            assert!(got[key].as_f64().unwrap().is_finite());
        } else {
            close(&got[key], value, abs, rel);
        }
    }
    if want.get("rmse").is_some_and(Value::is_null) {
        assert!(got["rmse"].as_f64().unwrap() >= 0.0);
    }
}

fn predictions(root: &Path, model: &str, matrix: &str, want: &Value) {
    let args = format!("predict --model {model} --embeddings {matrix}");
    let prediction = cli(root, &args, 0);
    let rows = array(&prediction["data"]["rows"]);
    assert_eq!(rows.len(), array(want).len());
    for (row, value) in rows.iter().zip(array(want)) {
        close(&row["value"], value, 1e-5, 0.0);
    }
}

#[test]
fn manifest_cv_matches_python_folds_ridge_and_validation() {
    let scratch = tempfile::tempdir().unwrap();
    let root = scratch.path();
    let reference: Value =
        serde_json::from_slice(include_bytes!("fixtures/oracle/sweep_split.json")).unwrap();
    for (name, fixture) in ["dataset", "class-data"]
        .into_iter()
        .zip(array(&reference["datasets"]))
    {
        let dir = root.join(name);
        fs::create_dir(&dir).unwrap();
        let mut spec = fixture[0].clone();
        spec["created_at"] = json!("2000-01-01T00:00:00Z");
        fs::write(dir.join("dataset.json"), spec.to_string()).unwrap();
        fs::write(dir.join("excluded.txt"), text(&fixture[2])).unwrap();
        let items = STANDARD.decode(text(&fixture[1])).unwrap();
        fs::write(dir.join("items.parquet"), items).unwrap();
    }
    let matrix = include_bytes!("fixtures/oracle/sweep_split.npy");
    fs::write(root.join("matrix.npy"), matrix).unwrap();
    let split = "dataset split dataset --strategy kfold --k 3 --seed 9";
    cli(root, split, 0);
    let sweep = |name, status| {
        let args = format!(
            "sweep dataset --split {name} --out out --embeddings matrix.npy --folds 2 --max-trials 1"
        );
        cli(root, &args, status)
    };
    sweep("cv", 0);
    let trial = read(root.join("out/sweep/trials.jsonl"));
    let summary = read(root.join("out/sweep/sweep.json"));
    let version = &reference["version"];
    assert_eq!(trial["cv"], json!({"splits": "cv", "version": version}));
    assert_eq!(summary["search"]["cv"], trial["cv"]);
    assert_eq!(summary["dataset"]["version"], *version);
    assert_eq!(summary["dataset"]["name"], "fold-fixture");
    let train = array(&reference["train"]);
    assert_eq!(summary["dataset"]["n_train"], train.len());
    assert_eq!(trial["cv_metrics_n_folds"]["rmse"], 3);
    let ops = &trial["config"]["features"]["ops"];
    let ridge = &reference["ridge"];
    assert_eq!(*ops, json!([{"op":"l2_normalize"}]));
    close(&trial["cv_metrics"]["rmse"], &ridge[0], 0.005, 0.0);
    predictions(root, "out/model", "matrix.npy", &ridge[1]);

    // Exercise the full regression zoo with 50 training rows and a disjoint holdout.
    let mut items = String::new();
    for i in 1..=60 {
        let row = json!({
            "id": format!("{i:02}"), "text": format!("item {i}"),
            "label": i as f64 / 4.0 + 0.5, "split": if i <= 50 { "train" } else { "test" },
        });
        writeln!(items, "{row}").unwrap();
    }
    fs::write(root.join("zoo-items.jsonl"), items).unwrap();
    fs::write(
        root.join("zoo.npy"),
        include_bytes!("fixtures/oracle/sweep_split_zoo.npy"),
    )
    .unwrap();
    cli(
        root,
        "dataset import zoo-items.jsonl --out zoo --task regression --split-column split",
        0,
    );
    cli(root, "dataset split zoo --strategy kfold --k 3 --seed 9", 0);
    let ops = reference["ops"].to_string();
    for mode in ["split", "regular"] {
        let split = if mode == "split" { " --split cv" } else { "" };
        let args = format!(
            "sweep zoo --out {mode} --embeddings zoo.npy --max-trials 5 --folds 3 --feature-ops {ops} --optimize-for size{split}"
        );
        cli(root, &args, 0);
        let run = &reference["zoo_runs"][mode];
        check_trials(&root.join(mode), run, &reference["ops"]);
        let manifest = read(root.join(mode).join("model/manifest.json"));
        assert_eq!(manifest["head"]["family"], "ridge");
        assert_eq!(manifest["encoders"][0]["dim"], 2);
        let components = &manifest["features"][1]["tensors"]["components"];
        assert_eq!(*components, "pca.1.components");
        assert_eq!(array(&run[1]).len(), array(&run[2]).len());
        for (expected, loaded) in array(&run[1]).iter().zip(array(&run[2])) {
            close(loaded, expected, 1e-5, 0.0);
        }
        predictions(root, &format!("{mode}/model"), "zoo.npy", &run[1]);
    }

    let cases = &reference["validation"];
    let splits = root.join("dataset/splits");
    let manifest = fs::read_to_string(splits.join("splits.json")).unwrap();
    assert_eq!(manifest, text(&cases[4]));
    for (name, snap) in cases[3].as_object().unwrap() {
        check_table(&splits.join(name), snap);
    }
    let original = ["splits.json", "cv.parquet", "holdout.parquet"]
        .map(|name| (splits.join(name), fs::read(splits.join(name)).unwrap()));
    let restore = || {
        for (path, bytes) in &original {
            fs::write(path, bytes).unwrap();
        }
    };
    apply(&splits, &cases[0]);
    sweep("recorded", 0);
    let named = read(root.join("out/sweep/trials.jsonl"));
    let named_cv = json!({"splits": "recorded", "version": version});
    assert_eq!(named["cv"], named_cv);
    assert_eq!(named["cv_metrics"], trial["cv_metrics"]);
    fs::remove_file(splits.join("recorded.parquet")).unwrap();
    restore();
    let raw_root = root.to_str().unwrap();
    let shown_root = Redactor::from_env().text(raw_root, true);
    for case in array(&cases[1]) {
        apply(&splits, &case[1]);
        let error = &sweep(text(&case[0]), 5)["error"];
        assert_eq!(error["code"], "INVALID_INPUT");
        let message = text(&error["message"])
            .replace(raw_root, "{scratch}")
            .replace(&shown_root, "{scratch}");
        assert_eq!(message, text(&case[2]));
        restore();
    }
    apply(&splits, &cases[2]);
    let empty = sweep("cv", 5);
    let message = &empty["error"]["message"];
    assert_eq!(*message, "training index is empty or out of bounds");
    restore();
    let no_embeddings = cli(root, "sweep dataset --split cv", 6);
    let message = &no_embeddings["error"]["message"];
    assert_eq!(*message, "manifest CV requires dataset embeddings");
    for split in ["", "holdout", "splits"] {
        let invalid = sweep(split, 5);
        let message = &invalid["error"]["message"];
        assert_eq!(*message, "cv must be a non-empty split name");
    }
    let stratified = "dataset split class-data --strategy stratified --k 3";
    cli(root, stratified, 0);
    let args = r#"sweep class-data --out class-out --embeddings matrix.npy --split cv --max-trials 1 --feature-ops [{"op":"zscore"}]"#;
    cli(root, args, 0);
    let class = read(root.join("class-out/sweep/trials.jsonl"));
    let expected = &reference["classification"];
    assert_eq!(expected[1], "ok");
    metrics(&class["holdout_metrics"], &expected[0], 0.005, 0.0);
    let recorded = scm_data::split::read_cv(&root.join("dataset"), "cv").unwrap();
    assert_eq!(json!(recorded.folds), reference["folds"]);
    assert_eq!(json!(recorded.holdout_train), reference["train"]);
    for dir in ["out", "split", "regular", "class-out"] {
        sweep_schema::validate_artifacts(&root.join(dir).join("sweep"));
    }
}

fn check_trials(dir: &Path, run: &Value, ops: &Value) {
    let raw = fs::read_to_string(dir.join("sweep/trials.jsonl")).unwrap();
    let parse = |line: &str| serde_json::from_str::<Value>(line).unwrap();
    let trials: Vec<_> = raw.lines().map(parse).collect();
    let families = [
        ("ridge", json!({"alpha": 1.0})),
        ("rf", json!({"n_estimators": 4, "max_depth": 3})),
        ("mlp", json!({"epochs": 20, "hidden": 4})),
        (
            "lightgbm",
            json!({"n_estimators": 4, "num_leaves": 4, "min_child_samples": 1}),
        ),
        ("xgboost", json!({"n_estimators": 4, "max_depth": 3})),
    ];
    assert_eq!(trials.len(), families.len());
    assert_eq!(trials.len(), array(&run[0]).len());
    for (i, (trial, (family, params))) in trials.iter().zip(families).enumerate() {
        let expected = &run[0][i];
        assert_eq!(trial["trial_id"], format!("t-{i:04}"));
        assert_eq!(&trial["config"]["features"]["ops"], ops);
        assert_eq!(trial["config"]["family"], family);
        assert_eq!(trial["config"]["params"], params);
        assert_eq!(trial["config_hash"], expected[0]);
        assert_eq!(expected[5], "ok");
        let rel = if family == "xgboost" { 1e-7 } else { 0.0 };
        let mut abs = 0.005;
        match family {
            "rf" | "mlp" => {
                metrics(&trial["cv_metrics"], &expected[1], abs, rel);
                assert_eq!(trial["cv_metrics_n_folds"], expected[3]);
            }
            _ => close(&trial["cv_metrics"]["rmse"], &expected[1]["rmse"], abs, 0.0),
        }
        if matches!(family, "lightgbm" | "xgboost") {
            abs = 1e-6;
            let fields = ["cv_metrics", "cv_metrics_std", "cv_metrics_n_folds"];
            for (field, want) in fields.into_iter().zip(&array(expected)[1..4]) {
                metrics(&trial[field], want, abs, rel);
            }
        }
        if expected[4].is_null() {
            assert!(trial["holdout_metrics"].is_null());
        } else {
            metrics(&trial["holdout_metrics"], &expected[4], abs, rel);
        }
    }
}

fn apply(dir: &Path, changes: &Value) {
    for (name, value) in changes.as_object().unwrap() {
        let path = dir.join(name);
        match value {
            Value::Null => fs::remove_file(path).unwrap(),
            _ if name.ends_with(".json") => fs::write(path, text(value)).unwrap(),
            _ => fs::write(path, STANDARD.decode(text(value)).unwrap()).unwrap(),
        }
    }
}

fn check_table(path: &Path, expected: &Value) {
    let reader = SerializedFileReader::new(fs::File::open(path).unwrap()).unwrap();
    let meta = reader.metadata().file_metadata();
    let fields: Vec<_> = meta
        .schema_descr()
        .columns()
        .iter()
        .map(|col| {
            json!([
                col.name(),
                col.physical_type().to_string(),
                col.converted_type().to_string(),
                col.self_type().get_basic_info().repetition().to_string() == "OPTIONAL"
            ])
        })
        .collect();
    assert_eq!(json!(fields), expected[0], "{path:?}");
    let rows = scm_data::dataset::read_parquet_rows(path).unwrap();
    for (field, values) in fields.iter().zip(array(&expected[1])) {
        let column: Vec<_> = rows.iter().map(|row| &row[text(&field[0])]).collect();
        assert_eq!(json!(column), *values, "{path:?}");
    }
    let entries = meta.key_value_metadata().into_iter().flatten();
    let kv: std::collections::BTreeMap<_, _> = entries.map(|e| (&e.key, &e.value)).collect();
    assert_eq!(json!(kv), expected[2], "{path:?}");
}

#[test]
fn named_folds_reject_a_different_embedding_table_version() {
    let cv = NamedCv {
        name: "cv",
        dataset_name: "test".into(),
        strategy: scm_core::types::SplitStrategy::Random,
        version: "old".into(),
        folds: vec![],
        refit_rows: None,
        holdout_test: None,
    };
    let error = cv.check_table_version("new").unwrap_err();
    assert_eq!(error.code, "INVALID_INPUT");
    assert_eq!(
        error.message,
        "fold dataset version 'old' does not match table 'new'"
    );
}

#[test]
fn explicit_boosters_match_python_on_the_original_twelve_rows() {
    let reference: Value =
        serde_json::from_slice(include_bytes!("fixtures/oracle/sweep_split.json")).unwrap();
    let data = Dataset {
        x: (1..=12)
            .flat_map(|i| [i as f64, (i % 3) as f64 + (i % 7) as f64 / 16.0])
            .collect(),
        width: 2,
        labels: Labels::Value((1..=12).map(|i| (i * i) as f64 / 4.0 + 0.5).collect()),
    };
    let folds = serde_json::from_value(reference["folds"].clone()).unwrap();
    let train: Vec<usize> = serde_json::from_value(reference["train"].clone()).unwrap();
    let test = (0..12).filter(|i| !train.contains(i)).collect();
    let holdout = (train, test);
    // Each booster is deterministic. Two identical folds let the explicit sweeper
    // score the frozen holdout with the same train/test indices as the original CLI run.
    for (mode, folds, is_holdout) in [
        ("regular", None, false),
        ("split", Some(folds), false),
        ("split", Some(vec![holdout.clone(), holdout]), true),
    ] {
        let sweeper = Sweeper::new(SweepConfig {
            task: Task::Regression,
            families: vec![
                Family::Lightgbm {
                    n_estimators: vec![4],
                    num_leaves: vec![4],
                    min_child_samples: vec![1],
                },
                Family::Xgboost {
                    n_estimators: vec![4],
                    max_depth: vec![3],
                },
            ],
            n_splits: 3,
            seed: 42,
            folds,
            max_trials: None,
            max_minutes: None,
            time_budget: None,
            metric: None,
        })
        .with_feature_ops(serde_json::from_value(reference["ops"].clone()).unwrap())
        .with_full_metrics();
        let result = sweeper.fit(&data).unwrap();
        let expected = &array(&reference["runs"][mode][0])[3..];
        assert_eq!(result.trials.len(), expected.len());
        for (trial, oracle) in result.trials.iter().zip(expected) {
            let trial = serde_json::to_value(trial).unwrap();
            if is_holdout {
                metrics(&trial["cv_metrics"], &oracle[4], 1e-6, 1e-7);
            } else {
                for (field, oracle) in ["cv_metrics", "cv_metrics_std", "cv_metrics_n_folds"]
                    .into_iter()
                    .zip(&array(oracle)[1..4])
                {
                    metrics(&trial[field], oracle, 1e-6, 1e-7);
                }
            }
        }
    }
}
