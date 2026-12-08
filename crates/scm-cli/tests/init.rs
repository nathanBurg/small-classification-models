//! `scm init`.

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use std::collections::BTreeSet;

use serde_json::Value;

fn scratch() -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "scm-init-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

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

fn keys(value: &Value) -> BTreeSet<String> {
    value.as_object().unwrap().keys().cloned().collect()
}

#[test]
fn init_writes_scm_yaml_and_rejects_a_second_run() {
    let root = scratch();
    let project = root.join("pets");
    let (code, stdout, stderr) = run(&["init", project.to_str().unwrap()]);
    assert_eq!(code, 0, "{stderr}{stdout}");
    assert!(stdout.starts_with("project\tpets\n"), "{stdout}");
    assert!(!stdout.trim_start().starts_with('{'));
    let yaml = fs::read_to_string(project.join("scm.yaml")).unwrap();
    assert!(yaml.contains("schema_version: 1\n"));
    assert!(yaml.contains("project: pets\n"));
    assert!(stderr.is_empty(), "{stderr}");

    let (code, stdout, stderr) = run(&["--json", "init", project.to_str().unwrap()]);
    assert_eq!(code, 5, "{stderr}{stdout}");
    let body: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(body["success"], false);
    assert_eq!(
        keys(&body),
        BTreeSet::from(["success".into(), "error".into()])
    );
    assert_eq!(
        keys(&body["error"]),
        BTreeSet::from(["code".into(), "message".into(), "hint".into()])
    );
    assert_eq!(body["error"]["code"], "INVALID_INPUT");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("already initialized")
    );
    assert!(stderr.is_empty(), "{stderr}");
}

#[test]
fn init_json_shape_and_a_file_path() {
    let root = scratch();
    let project = root.join("demo");
    let (code, stdout, stderr) = run(&["--json", "init", project.to_str().unwrap()]);
    assert_eq!(code, 0, "{stderr}{stdout}");
    let body: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(body["success"], true);
    assert_eq!(
        keys(&body),
        BTreeSet::from(["success".into(), "data".into()])
    );
    assert_eq!(body["data"]["command"], "init");
    assert_eq!(body["data"]["project"], "demo");
    assert!(
        body["data"]["config"]
            .as_str()
            .unwrap()
            .ends_with("scm.yaml")
    );
    assert!(stderr.is_empty(), "{stderr}");

    let file = root.join("not-a-dir");
    fs::write(&file, "x").unwrap();
    let (code, stdout, _) = run(&["--json", "init", file.to_str().unwrap()]);
    assert_eq!(code, 5, "{stdout}");
    let body: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(body["error"]["code"], "INVALID_INPUT");
    assert!(body["error"]["message"].as_str().unwrap().contains("file"));
}
