//! `scm leaderboard` on a saved run folder. No sweep and no network.
//! Success `--json` is checked against `contracts/cli/output.json`.
//! A missing sweep is exit 4 and `contracts/cli/error.json`.

use std::process::Command;

use scm_core::redact::Redactor;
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

fn fixture() -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/leaderboard/sweep")
}

#[test]
fn json_shape_matches_the_output_contract() {
    let sweep = fixture();
    let sweep_arg = sweep.display().to_string();
    let (code, stdout, stderr) = run(&["--json", "leaderboard", &sweep_arg]);
    assert_eq!(code, 0, "{stderr}{stdout}");
    assert!(stderr.is_empty(), "{stderr}");
    let envelope: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(envelope["success"], true);
    assert!(envelope.get("error").is_none());
    assert!(envelope.get("warnings").is_none());
    let data = &envelope["data"];
    assert_eq!(data["command"], "leaderboard");
    assert_eq!(data["sweep_dir"], sweep_arg);
    assert_eq!(data["sweep_json"], format!("{sweep_arg}/sweep.json"));
    assert_eq!(data["best_trial_id"], "t-b");
    assert_eq!(data["primary_metric"], "macro_f1");
    assert_eq!(data["objectives"]["macro_f1"], 1.0);
    assert_eq!(data["objectives"]["head_bytes"], -1.0);
    assert_eq!(data["task"], "classification");
    assert_eq!(data["task_auto"], false);
    assert_eq!(data["rows"][0]["rank"], 1);
    assert_eq!(data["rows"][0]["trial_id"], "t-b");
    assert_eq!(data["rows"][0]["score"], 0.0);
    assert_eq!(data["rows"][0]["primary"], 0.0);
    assert_eq!(data["rows"][0]["family"], "ridge");
    assert_eq!(data["rows"][0]["pareto"], true);
    assert_eq!(data["rows"][1]["trial_id"], "t-a");
    assert_eq!(data["rows"][1]["primary"], 1.0);
    assert_eq!(data["rows"][2]["rank"], Value::Null);
    assert_eq!(data["rows"][2]["status"], "failed");
    let row = stdout.split("\"trial_id\": \"t-b\"").next().unwrap();
    let macro_at = row.rfind("\"macro_f1\"").unwrap();
    let bytes_at = row.rfind("\"head_bytes\"").unwrap();
    let rank_at = row.rfind("\"rank\"").unwrap();
    assert!(macro_at < bytes_at && bytes_at < rank_at, "{stdout}");
    let (code, stdout, stderr) = run(&["leaderboard", &sweep_arg]);
    assert_eq!(code, 0, "{stderr}{stdout}");
    let mut lines = stdout.lines();
    assert_eq!(
        lines.next().unwrap(),
        "rank\ttrial_id\tscore\tprimary\tfamily"
    );
    assert_eq!(lines.next().unwrap(), "1\tt-b\t0.0\t0.0\tridge");
    assert!(
        lines
            .next()
            .unwrap()
            .starts_with("2\tt-a\t0.0\t1.0\tlogreg")
    );
    let shown_path = Redactor::from_env().text(&format!("{sweep_arg}/sweep.json"), true);
    assert_eq!(
        stdout.lines().last().unwrap(),
        format!("sweep.json: {shown_path}")
    );
}

#[test]
fn missing_sweep_matches_the_error_contract() {
    let missing = std::env::temp_dir().join(format!("scm-missing-sweep-{}", std::process::id()));
    let (code, stdout, stderr) = run(&["--json", "leaderboard", missing.to_str().unwrap()]);
    assert_eq!(code, 4, "{stderr}{stdout}");
    assert!(stderr.is_empty(), "{stderr}");
    let envelope: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(envelope["success"], false);
    assert!(envelope.get("data").is_none());
    assert_eq!(envelope["error"]["code"], "NOT_FOUND");
    let shown_path = Redactor::from_env().text(missing.to_str().unwrap(), true);
    assert_eq!(
        envelope["error"]["message"],
        format!("Sweep not found: {shown_path}")
    );
    assert_eq!(
        envelope["error"]["hint"],
        "Pass the directory that contains sweep.json"
    );
    assert!(envelope["error"].get("details").is_none());
}

fn stage() -> std::path::PathBuf {
    let tick = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let root = std::env::temp_dir().join(format!("scm-lb-{}-{tick}", std::process::id()));
    let sweep = root.join("sweep");
    std::fs::create_dir_all(&sweep).unwrap();
    let src =
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/leaderboard");
    std::fs::copy(src.join("train.json"), root.join("train.json")).unwrap();
    std::fs::copy(src.join("sweep/sweep.json"), sweep.join("sweep.json")).unwrap();
    std::fs::copy(src.join("sweep/trials.jsonl"), sweep.join("trials.jsonl")).unwrap();
    root
}

fn envelope(dir: &std::path::Path) -> (i32, Value) {
    let (code, stdout, stderr) = run(&["--json", "leaderboard", dir.to_str().unwrap()]);
    assert!(stderr.is_empty(), "{stderr}{stdout}");
    (code, serde_json::from_str(&stdout).unwrap())
}

#[test]
fn sweep_id_objectives_still_ranks() {
    let root = stage();
    let sweep = root.join("sweep");
    let path = sweep.join("sweep.json");
    let text = std::fs::read_to_string(&path).unwrap();
    let renamed = text.replace("\"sweep_id\": \"sweep\"", "\"sweep_id\": \"objectives\"");
    assert_ne!(renamed, text);
    std::fs::write(path, renamed).unwrap();
    let (code, body) = envelope(&sweep);
    assert_eq!(code, 0);
    assert_eq!(body["data"]["best_trial_id"], "t-b");
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn torn_non_utf8_tail_still_ranks() {
    let root = stage();
    let sweep = root.join("sweep");
    let mut bytes = std::fs::read(sweep.join("trials.jsonl")).unwrap();
    bytes.extend_from_slice(b"{\"trial_id\":\xff");
    std::fs::write(sweep.join("trials.jsonl"), bytes).unwrap();
    let (code, body) = envelope(&sweep);
    assert_eq!(code, 0);
    assert_eq!(body["data"]["rows"].as_array().unwrap().len(), 3);
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn missing_trials_matches_the_error_contract() {
    let root = stage();
    let sweep = root.join("sweep");
    let log = sweep.join("trials.jsonl");
    std::fs::remove_file(&log).unwrap();
    let (code, body) = envelope(&sweep);
    assert_eq!(code, 4);
    assert_eq!(body["success"], false);
    assert!(body.get("data").is_none());
    assert_eq!(body["error"]["code"], "NOT_FOUND");
    assert!(body["error"]["message"].is_string());
    assert_eq!(
        body["error"]["hint"],
        "The sweep directory needs sweep.json and trials.jsonl"
    );
    assert!(body["error"].get("details").is_none());
    std::fs::create_dir(&log).unwrap();
    let (code, body) = envelope(&sweep);
    assert_eq!(
        (code, body["error"]["code"].as_str()),
        (5, Some("INVALID_INPUT"))
    );
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn bare_sweep_json_uses_dot_as_the_directory() {
    let root = stage();
    let sweep = root.join("sweep");
    std::fs::copy(root.join("train.json"), sweep.join("train.json")).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_scm"))
        .current_dir(&sweep)
        .args(["--json", "leaderboard", "sweep.json"])
        .output()
        .unwrap();
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert_eq!(output.status.code(), Some(0), "{stdout}");
    let body: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(body["data"]["sweep_dir"], ".");
    assert_eq!(body["data"]["task"], "classification");
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn multiclass_saved_leaderboard_matches_python_golden() {
    let root = stage();
    let sweep = root.join("sweep");
    let golden: Value =
        serde_json::from_slice(include_bytes!("fixtures/oracle/leaderboard.json")).unwrap();
    let summary_path = sweep.join("sweep.json");
    let mut summary: Value =
        serde_json::from_slice(&std::fs::read(&summary_path).unwrap()).unwrap();
    summary
        .as_object_mut()
        .unwrap()
        .extend(golden["summary_changes"].as_object().unwrap().clone());
    std::fs::write(summary_path, summary.to_string()).unwrap();
    std::fs::write(
        sweep.join("trials.jsonl"),
        golden["trials"].as_str().unwrap(),
    )
    .unwrap();

    let (code, output) = envelope(&sweep);
    std::fs::remove_dir_all(root).unwrap();
    assert_eq!(code, 0, "{output}");
    assert_eq!(golden["best_trial_id"], "t-logreg");
    assert_eq!(
        golden["pareto_trial_ids"],
        serde_json::json!(["t-logreg", "t-prototype", "t-knn"])
    );
    let expected = golden["rows"].as_array().unwrap();
    assert_eq!(
        expected
            .iter()
            .map(|row| row["trial_id"].as_str().unwrap())
            .collect::<Vec<_>>(),
        ["t-logreg", "t-prototype", "t-knn", "t-ridge", "t-failed"]
    );
    let actual = &output["data"];
    for key in ["best_trial_id", "primary_metric", "objectives"] {
        assert_eq!(actual[key], golden[key], "{key}");
    }
    let rows = actual["rows"].as_array().unwrap();
    assert_eq!(rows.len(), expected.len());
    for (got, want) in rows.iter().zip(expected) {
        let got = got.as_object().unwrap();
        let want = want.as_object().unwrap();
        assert!(got.keys().eq(want.keys()), "{got:?} vs {want:?}");
        for (key, value) in want {
            if value.is_f64() {
                assert!(
                    (got[key].as_f64().unwrap() - value.as_f64().unwrap()).abs() <= 1e-12,
                    "{key}: {got:?} vs {want:?}"
                );
            } else {
                assert_eq!(&got[key], value, "{key}");
            }
        }
    }
}
