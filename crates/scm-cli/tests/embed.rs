//! `scm embed` in a stub build (Windows, or `--no-default-features`).

use std::process::Command;

#[test]
fn embed_help_lists_cache_and_model_dir() {
    let output = Command::new(env!("CARGO_BIN_EXE_scm"))
        .args(["embed", "--help"])
        .output()
        .unwrap();
    assert!(output.status.success());
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(text.contains("--model-dir"));
    assert!(text.contains("--batch-size"));
    assert!(text.contains("--threads"));
    assert!(text.contains("--cache"));
    assert!(text.contains("--registry"));
}

#[test]
fn embed_threads_must_be_at_least_one() {
    let output = Command::new(env!("CARGO_BIN_EXE_scm"))
        .args(["embed", "--threads", "0", "dataset"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let text = String::from_utf8(output.stderr).unwrap();
    assert!(text.contains("--threads must be an integer >= 1"), "{text}");
}

#[cfg(not(all(feature = "ort", not(windows))))]
#[test]
fn embed_without_ort_is_not_implemented() {
    let output = Command::new(env!("CARGO_BIN_EXE_scm"))
        .args(["--json", "embed", "missing-dataset"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(6));
    let envelope: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(envelope["success"], false);
    assert_eq!(envelope["error"]["code"], "NOT_IMPLEMENTED");
    let message = envelope["error"]["message"].as_str().unwrap();
    assert!(message.contains("`ort` feature"), "{message}");
    assert!(output.stderr.is_empty());
}
