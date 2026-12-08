//! Sweep, then score the §7.4 artifact.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::Value;

fn run(args: &[&str]) -> (i32, String, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_scm"))
        .args(args)
        .output()
        .unwrap();
    (
        output.status.code().unwrap_or(1),
        String::from_utf8(output.stdout).unwrap(),
        String::from_utf8(output.stderr).unwrap(),
    )
}

fn temp() -> PathBuf {
    let n = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("scm-eval-{}-{n}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn csv(dir: &Path, body: &str) {
    fs::create_dir_all(dir).unwrap();
    fs::write(dir.join("data.csv"), body).unwrap();
}

fn sweep(data: &Path, out: &Path) {
    let (code, stdout, stderr) = run(&[
        "--json",
        "sweep",
        data.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
        "--folds",
        "2",
        "--max-trials",
        "1",
    ]);
    assert_eq!(code, 0, "{stderr}{stdout}");
}

fn parse(text: &str) -> Value {
    serde_json::from_str(text).unwrap()
}

#[test]
fn evaluate_classification_scores_the_sweep_artifact() {
    let root = temp();
    let data = root.join("data");
    csv(&data, "x,y,label\n0,0,a\n0,1,a\n1,0,b\n1,1,b\n");
    let out = root.join("out");
    sweep(&data, &out);
    let model = out.join("model");
    let (code, stdout, stderr) = run(&[
        "--json",
        "evaluate",
        model.to_str().unwrap(),
        data.to_str().unwrap(),
        "--max-threads",
        "2",
    ]);
    assert_eq!(code, 0, "{stderr}{stdout}");
    let body = &parse(&stdout)["data"];
    assert_eq!(body["command"], "evaluate");
    assert_eq!(body["task"], "classification");
    assert_eq!(body["dataset"], data.to_str().unwrap());
    assert_eq!(body["n_rows"], 4);
    assert_eq!(body["n_embedded"], 0);
    assert_eq!(body["schema_version"], 1);
    assert_eq!(body["metrics"]["accuracy"], 1.0);
    assert!(body["metrics"]["macro_f1"].is_number());
    assert_eq!(body["per_class"]["a"]["support"], 2);
    assert_eq!(body["per_class"]["b"]["support"], 2);
    let sum: u64 = body["confusion_matrix"]["counts"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|row| row.as_array().unwrap())
        .map(|value| value.as_u64().unwrap())
        .sum();
    assert_eq!(sum, 4);
    assert_eq!(body["confusion_matrix"]["labels"], parse(r#"["a","b"]"#));
    let via = out.join("sweep");
    let (code, stdout, stderr) = run(&[
        "--json",
        "evaluate",
        via.to_str().unwrap(),
        data.to_str().unwrap(),
    ]);
    assert_eq!(code, 0, "{stderr}{stdout}");
    assert_eq!(parse(&stdout)["data"]["model_dir"], body["model_dir"]);
    let (code, human, stderr) = run(&["evaluate", model.to_str().unwrap(), data.to_str().unwrap()]);
    assert_eq!(code, 0, "{stderr}{human}");
    assert!(human.contains("accuracy:") && human.contains("label\tprecision\trecall\tf1\tsupport"));
    assert!(human.contains("confusion\t"));
    csv(&root.join("birds"), "x,y,label\n0,0,a\n0,0,birds\n");
    let (code, stdout, _) = run(&[
        "--json",
        "evaluate",
        model.to_str().unwrap(),
        root.join("birds").to_str().unwrap(),
    ]);
    assert_eq!(code, 5, "{stdout}");
    let err = &parse(&stdout)["error"];
    assert_eq!(err["code"], "INVALID_INPUT");
    assert_eq!(err["message"], "labels not in the model: birds");
    assert_eq!(
        err["hint"],
        "Pass data whose labels are a subset of the model"
    );
    let (code, stdout, _) = run(&[
        "--json",
        "evaluate",
        root.join("absent").to_str().unwrap(),
        data.to_str().unwrap(),
    ]);
    assert_eq!(code, 4, "{stdout}");
    assert!(
        parse(&stdout)["error"]["message"]
            .as_str()
            .unwrap()
            .contains("Model not found")
    );
    fs::write(root.join("file"), "x").unwrap();
    let (code, stdout, _) = run(&[
        "--json",
        "evaluate",
        root.join("file").to_str().unwrap(),
        data.to_str().unwrap(),
    ]);
    assert_eq!(code, 5, "{stdout}");
    assert_eq!(
        parse(&stdout)["error"]["message"],
        "Model is not a directory"
    );
    fs::create_dir_all(root.join("empty")).unwrap();
    let (code, stdout, _) = run(&[
        "--json",
        "evaluate",
        model.to_str().unwrap(),
        root.join("empty").to_str().unwrap(),
    ]);
    assert_eq!(code, 6, "{stdout}");
    assert_eq!(parse(&stdout)["error"]["code"], "NOT_IMPLEMENTED");
    assert_eq!(
        parse(&stdout)["error"]["message"],
        "tabular encoders are not available in Rust yet; pass --cache with embeddings from Python scm embed"
    );
    let (code, stdout, _) = run(&[
        "--json",
        "evaluate",
        model.to_str().unwrap(),
        data.to_str().unwrap(),
        "--max-threads",
        "0",
    ]);
    assert_eq!(code, 5, "{stdout}");
    assert!(
        parse(&stdout)["error"]["message"]
            .as_str()
            .unwrap()
            .contains("--max-threads")
    );
    let (code, stdout, stderr) = run(&[
        "--json",
        "evaluate",
        out.to_str().unwrap(),
        data.to_str().unwrap(),
    ]);
    assert_eq!(code, 0, "{stderr}{stdout}");
    assert_eq!(parse(&stdout)["data"]["metrics"]["accuracy"], 1.0);
    let _ = fs::remove_dir_all(root);
}

#[test]
fn evaluate_regression_reports_rmse() {
    let root = temp();
    let data = root.join("data");
    csv(&data, "x,y\n0,0.5\n1,1.5\n2,2.5\n3,3.5\n");
    sweep(&data, &root.join("out"));
    let model = root.join("out/model");
    let (code, stdout, stderr) = run(&[
        "--json",
        "evaluate",
        model.to_str().unwrap(),
        data.to_str().unwrap(),
    ]);
    assert_eq!(code, 0, "{stderr}{stdout}");
    let body = &parse(&stdout)["data"];
    assert_eq!(body["task"], "regression");
    assert_eq!(body["n_rows"], 4);
    assert!(body["metrics"]["rmse"].as_f64().unwrap() < 1.0);
    assert!(body["metrics"]["mae"].is_number());
    assert!(body.get("per_class").is_none());
    assert!(body.get("confusion_matrix").is_none());
    let _ = fs::remove_dir_all(root);
}
