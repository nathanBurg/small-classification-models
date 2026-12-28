#[path = "support/schema.rs"]
mod schema;
#[path = "support/sweep_schema.rs"]
mod sweep_schema;

use serde_json::{Value, json};
use std::{fs, path::Path, process::Command};

fn cli(root: &Path, args: &str, code: i32) -> Value {
    let output = Command::new(env!("CARGO_BIN_EXE_scm"))
        .current_dir(root)
        .env("SCM_HOME", root.join("home"))
        .env("SCM_CACHE_DIR", root.join("cache"))
        .arg("--json")
        .args(args.split_whitespace())
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(code), "{args}: {output:?}");
    let mut result: Value = serde_json::from_slice(&output.stdout).unwrap();
    result[if code == 0 { "data" } else { "error" }].take()
}

#[test]
fn import_train_resume_and_score_label_sets() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let rows =
        "x,y,label\n-2,3,b\n2,3,b | a | b\n-2,-3,\n2,-3,a\n-3,4,b\n3,4,a|b\n-3,-4,\n3,-4,a\n";
    fs::write(root.join("samples.csv"), rows).unwrap();
    let train = "train samples.csv --out run --task multilabel --folds 2";
    let report = cli(root, train, 0);
    assert_eq!(report["primary_metric"], "micro_f1");
    assert_eq!(report["rows"].as_array().unwrap().len(), 3);
    let items = root.join("run/dataset/items.parquet");
    let table = scm_data::read_items(&items).unwrap();
    assert_eq!(&table.text_column("label").unwrap()[1..3], ["a|b", ""]);
    cli(
        root,
        "dataset import run/dataset/items.parquet --out parquet --task multilabel",
        0,
    );
    assert_eq!(
        cli(root, "dataset inspect parquet", 0)["labels"],
        json!(["a", "b"])
    );

    let manifest = root.join("run/model/manifest.json");
    sweep_schema::validate_artifacts(&root.join("run/sweep"));
    let mut saved = sweep_schema::validate_manifest(&manifest);
    assert_eq!(saved["task"]["classes"], json!(["a", "b"]));
    assert_eq!(saved["features"][0]["op"], "zscore");
    assert!(saved["metrics"]["val"]["f1/a"].is_number());
    let cuts = &saved["head"]["params"]["thresholds"];
    assert_ne!(cuts[0], cuts[1]);
    let log = root.join("run/sweep/trials.jsonl");
    let trials = fs::read_to_string(&log).unwrap();
    let winner = trials
        .lines()
        .map(|s| serde_json::from_str::<Value>(s).unwrap())
        .find(|t| t["trial_id"] == report["best_trial_id"])
        .unwrap();
    assert_eq!(*cuts, winner["label_thresholds"]);
    assert_eq!(
        cli(root, train, 0)["best_trial_id"],
        report["best_trial_id"]
    );
    assert_eq!(fs::read_to_string(log).unwrap(), trials);

    fs::write(root.join("test.csv"), "x,y,label\n-8,-8,\n8,8,b|a\n").unwrap();
    let eval = cli(root, "evaluate run test.csv", 0);
    let pred = cli(root, "predict --model run/model test.csv", 0);
    assert_eq!(
        eval["metrics"],
        json!({"micro_f1":1., "macro_f1":1., "subset_accuracy":1.})
    );
    assert_eq!(eval["per_label"]["a"]["support"], 1);
    for (i, expected) in [json!([]), json!(["a", "b"])].iter().enumerate() {
        assert_eq!(&eval["rows"][i]["labels"], expected);
        assert_eq!(&pred["rows"][i]["labels"], expected);
        let probs = &pred["rows"][i]["probabilities"];
        assert_eq!(*probs, eval["rows"][i]["probabilities"]);
        for (j, name) in ["a", "b"].iter().enumerate() {
            assert_eq!(
                probs[name].as_f64().unwrap() >= cuts[j].as_f64().unwrap(),
                i == 1
            );
        }
    }
    fs::write(root.join("test.csv"), "x,y,label\n0,1,unknown\n").unwrap();
    cli(root, "evaluate run test.csv", 5);
    saved["head"]["params"]["thresholds"] = json!([0.9, 0.1]);
    fs::write(&manifest, saved.to_string()).unwrap();
    assert!(scm_models::Model::load_for_predict(manifest.parent().unwrap()).is_err());
    saved["head"]["params"]["thresholds"] = json!([0.9]);
    fs::write(&manifest, saved.to_string()).unwrap();
    assert!(scm_models::Model::load_for_predict(manifest.parent().unwrap()).is_err());
}

#[test]
fn test_rows_cannot_change_heads_vocabulary_or_thresholds() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let run = |name: &str, test: &str, test_x: f64, val: &str| {
        let mut lines = String::new();
        let labels = ["", "a", "b", "a|b", "", val, "b", "a|b", test];
        for (i, label) in labels.iter().enumerate() {
            let role = ["train", "val", "test"][i / 4];
            lines.push_str(&format!(
                "{}\n",
                json!({"text":format!("doc {i}"),"label":label,"role":role})
            ));
        }
        fs::write(root.join("docs.jsonl"), lines).unwrap();
        cli(
            root,
            &format!(
                "dataset import docs.jsonl --task multilabel --split-column role --out {name}"
            ),
            0,
        );
        let x = [-3., -1., 1., 3., -4., -2., 2., 4., test_x];
        let bytes: Vec<_> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        let tensor =
            safetensors::tensor::TensorView::new(safetensors::Dtype::F64, vec![9, 1], &bytes)
                .unwrap();
        let matrix = safetensors::tensor::serialize([("embeddings", tensor)], &None).unwrap();
        fs::write(root.join("matrix"), matrix).unwrap();
        cli(
            root,
            &format!(
                "sweep {name} --embeddings matrix --out {name}-run --feature-ops [] --max-trials 1"
            ),
            0,
        );
        let run = root.join(format!("{name}-run"));
        let manifest = sweep_schema::validate_manifest(&run.join("model/manifest.json"));
        assert_eq!(manifest["task"]["classes"], json!(["a", "b"]));
        assert_eq!(manifest["dataset"]["n_train"], 4);
        let pred = cli(
            root,
            &format!("predict --model {name}-run/model --embeddings matrix"),
            0,
        );
        let probs: Vec<_> = pred["rows"].as_array().unwrap()[..8]
            .iter()
            .map(|r| r["probabilities"].clone())
            .collect();
        (
            manifest["head"]["params"].clone(),
            manifest["metrics"].clone(),
            probs,
        )
    };
    let original = run("first", "test-only", -500., "a");
    assert_eq!(original, run("second", "a|b", 900., "a"));
    let changed = run("third", "", 0., "");
    assert_ne!(original.0["thresholds"][0], changed.0["thresholds"][0]);
    assert_eq!(original.2, changed.2);
}

#[test]
fn rare_and_constant_labels_are_finite_and_malformed_cells_fail() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let path = root.join("data.csv");
    fs::write(&path, "x,label\n1,a|rare\n2,a\n3,a\n4,a\n").unwrap();
    cli(
        root,
        "sweep . --task multilabel --folds 2 --out run --optimize-for balanced",
        0,
    );
    let manifest = sweep_schema::validate_manifest(&root.join("run/model/manifest.json"));
    assert_eq!(manifest["head"]["params"]["thresholds"], json!([0.99, 0.5]));
    for target in ["", "a||b", "|a", "a| "] {
        fs::write(&path, format!("x,label\n1,{target}\n2,\n")).unwrap();
        cli(
            root,
            "train data.csv --task multilabel --folds 2 --out bad",
            5,
        );
    }
}

#[test]
fn empty_embedding_csv_label_is_only_valid_for_multilabel() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fs::write(root.join("data.csv"), "x,label\n1,a\n2,\n3,b\n4,b\n").unwrap();
    let error = cli(root, "sweep . --out run --task classification --folds 2", 5);
    assert_eq!(error["code"], "INVALID_INPUT");
    assert_eq!(error["message"], "row 1 classification label is empty");
    cli(root, "sweep . --out run --task multilabel --folds 2", 0);
}
