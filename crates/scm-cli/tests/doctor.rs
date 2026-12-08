//! `scm doctor`. Token values stay out of stdout.

use std::fs;
use std::process::Command;

use serde_json::Value;

fn run(env: &[(&str, &str)], args: &[&str]) -> (i32, String, String) {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_scm"));
    cmd.args(args);
    for (key, value) in env {
        cmd.env(key, value);
    }
    let output = cmd.output().unwrap();
    (
        output.status.code().unwrap_or(1),
        String::from_utf8(output.stdout).unwrap(),
        String::from_utf8(output.stderr).unwrap(),
    )
}

#[test]
fn doctor_json_reports_rust_keys_and_hides_token_values() {
    let dir = std::env::temp_dir().join(format!(
        "scm-doctor-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let cache = dir.display().to_string();
    let (code, stdout, stderr) = run(
        &[
            ("SCM_CACHE_DIR", cache.as_str()),
            ("HF_TOKEN", "super-secret-token"),
            ("HUGGING_FACE_HUB_TOKEN", "   "),
        ],
        &["--json", "doctor"],
    );
    assert_eq!(code, 0, "{stderr}{stdout}");
    assert!(stderr.is_empty());
    assert!(!stdout.contains("super-secret-token"), "{stdout}");
    let envelope: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(envelope["success"], true);
    let body = &envelope["data"];
    assert_eq!(body["command"], "doctor");
    assert_eq!(body["ort"], cfg!(all(feature = "ort", not(windows))));
    assert_eq!(body["scm"], env!("CARGO_PKG_VERSION"));
    assert_eq!(body["implementation"], "rust");
    assert_eq!(body["cache_dir"], cache);
    assert_eq!(body["cache_writable"], true);
    assert_eq!(body["os"], std::env::consts::OS);
    assert_eq!(body["arch"], std::env::consts::ARCH);
    assert_eq!(body["tokens"]["HF_TOKEN"], "present");
    assert_eq!(body["tokens"]["HUGGING_FACE_HUB_TOKEN"], "absent");
    assert!(body.get("python").is_none());
    assert!(body.get("torch").is_none());
    assert!(body.get("extras").is_none());
    assert!(fs::read_dir(&dir).unwrap().next().is_none());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn doctor_checks_pinned_files_in_the_default_pull_directory() {
    let scratch = tempfile::tempdir().unwrap();
    let root = scratch.path().to_str().unwrap();
    let registry = concat!(env!("CARGO_MANIFEST_DIR"), "/../../contracts/encoders.json");
    let specs = scm_encoders::load_registry(std::path::Path::new(registry)).unwrap();
    let spec = scm_encoders::lookup_encoder(&specs, "dinov2-small").unwrap();
    let files = scm_encoders::files_for(spec).unwrap();
    let report = || {
        let (code, stdout, stderr) = run(
            &[("SCM_CACHE_DIR", root), ("SCM_ENCODERS_DIR", root)],
            &["--json", "doctor", "--registry", registry],
        );
        assert_eq!(code, 0, "{stderr}{stdout}");
        let envelope: Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(envelope["success"], true);
        envelope["data"].clone()
    };

    let data = report();
    let statuses = data["encoders"].as_object().unwrap();
    assert_eq!(statuses.len(), specs.len());
    assert_eq!(statuses["dinov2-small"], false);
    assert!(statuses["tabular-passthrough"].is_null());
    let runtime = &data["ort_runtime"];
    assert_eq!(runtime.as_object().unwrap().len(), 2);
    let available = runtime["available"].as_bool().unwrap();
    if cfg!(all(feature = "ort", not(windows))) {
        if available {
            assert!(runtime["reason"].is_null());
        } else {
            assert_eq!(runtime["reason"], "initialization failed");
        }
    } else {
        assert!(!available);
        assert_eq!(runtime["reason"], "not compiled");
    }

    let dest = scratch.path().join(&spec.name);
    for file in &files {
        let path = dest.join(&file.filename);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::File::create(path)
            .unwrap()
            .set_len(file.size.unwrap())
            .unwrap();
    }
    assert_eq!(report()["encoders"]["dinov2-small"], true);
    let (code, stdout, stderr) = run(
        &[
            ("SCM_CACHE_DIR", root),
            ("SCM_ENCODERS_DIR", root),
            ("SCM_ENCODERS_JSON", registry),
        ],
        &["doctor"],
    );
    assert_eq!(code, 0, "{stderr}{stdout}");
    assert!(stdout.lines().any(|line| line.starts_with("ort_runtime: ")));
    assert!(
        stdout
            .lines()
            .any(|line| line == "encoder dinov2-small: present")
    );

    fs::File::create(dest.join(&files[0].filename)).unwrap();
    assert_eq!(report()["encoders"]["dinov2-small"], false);
}
