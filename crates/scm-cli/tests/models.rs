#![cfg(unix)]

#[allow(dead_code)] // CLI calls exercise removal.
#[path = "../src/registry.rs"]
mod registry;
#[allow(dead_code)] // Only the directory copy helper is used here.
#[path = "fixtures/oracle/tabular.rs"]
mod tabular;

use scm_core::redact::Redactor;
use serde_json::{Value, json};
use std::{fs, os::unix::fs::symlink, path::Path, process::Command};

fn golden() -> Value {
    serde_json::from_slice(include_bytes!("fixtures/oracle/models.json")).unwrap()
}

fn run(root: &Path, home: &Path, json_mode: bool, args: &[&str]) -> Value {
    let mut command = Command::new(env!("CARGO_BIN_EXE_scm"));
    if json_mode {
        command.arg("--json");
    }
    let output = command
        .current_dir(root)
        .env("SCM_HOME", home)
        .arg("models")
        .args(args)
        .output()
        .unwrap();
    let raw_root = root.to_str().unwrap();
    let shown_root = Redactor::from_env().text(raw_root, true);
    let stdout = String::from_utf8(output.stdout)
        .unwrap()
        .replace(raw_root, "{scratch}")
        .replace(&shown_root, "{scratch}");
    let body = if json_mode {
        serde_json::from_str(&stdout).unwrap_or_else(|error| {
            panic!(
                "{args:?}: {error}: {}",
                String::from_utf8_lossy(&output.stderr)
            )
        })
    } else {
        json!(stdout)
    };
    json!([output.status.code().unwrap(), body])
}

#[test]
fn registry_python_parity() {
    let golden = golden();
    let scratch = tempfile::tempdir().unwrap();
    let root = scratch.path().canonicalize().unwrap();
    let home = root.join("registry");
    let index = home.join("registry.json");
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../scm-models/tests/fixtures");
    for (source, name) in [("ridge", "ridge"), ("logreg", "logreg-🎄")] {
        tabular::copy_dir(&fixtures.join(source), &root.join(name));
    }
    let child_dir = root.join("logreg-🎄");
    let manifest = child_dir.join("manifest.json");
    let mut payload: Value = serde_json::from_slice(&fs::read(&manifest).unwrap()).unwrap();
    payload["metrics"]["val"]
        .as_object_mut()
        .unwrap()
        .extend(golden["metrics"].as_object().unwrap().clone());
    fs::write(manifest, payload.to_string()).unwrap();

    let parent = golden["parent"].as_str().unwrap();
    let child = golden["child"].as_str().unwrap();
    let expand = |value: &Value| {
        value
            .as_str()
            .unwrap()
            .replace("{scratch}", root.to_str().unwrap())
            .replace("{noncanonical}", "/tmp/../tmp")
    };
    let original = expand(&golden["original"]);
    let mut cases = golden["cases"].as_array().unwrap().iter();
    let mut check = |args: &[&str], status, json_mode| {
        let actual = run(&root, &home, json_mode, args);
        assert_eq!(actual[0], status, "{args:?}: {actual}");
        assert_eq!(&actual, cases.next().unwrap(), "{args:?}");
        actual[1].clone()
    };
    check(&["list"], 0, true);
    check(&["show", "absent"], 4, true);
    assert!(!home.exists());

    fs::create_dir(&home).unwrap();
    fs::write(&index, &original).unwrap();
    let registered = check(&["list"], 0, true);
    assert_eq!(
        check(&["show", child], 0, true)["data"]["model"]["parent"],
        parent
    );
    check(&["list"], 0, false);
    check(&["show", child], 0, false);
    check(&["show", "absent"], 4, true);

    for body in golden["corrupt"].as_array().unwrap() {
        fs::write(&index, expand(body)).unwrap();
        assert_eq!(
            check(&["list"], 5, true)["error"]["message"],
            "model index is corrupt"
        );
    }
    let target = index.with_extension("original");
    fs::rename(&index, &target).unwrap();
    symlink(&target, &index).unwrap();
    check(&["list"], 5, true);
    fs::remove_file(&index).unwrap();
    fs::create_dir(&index).unwrap();
    assert_eq!(
        check(&["list"], 5, true)["error"]["message"],
        "could not read the model index"
    );
    fs::remove_dir(&index).unwrap();
    fs::write(&index, &original).unwrap();
    check(&["rm", child], 2, true);
    check(&["rm", "absent", "--yes"], 4, true);

    let outside = root.join("outside");
    fs::create_dir(&outside).unwrap();
    fs::write(outside.join("keep"), []).unwrap();
    symlink(&outside, child_dir.join("external")).unwrap();
    symlink(&child_dir, root.join("alias")).unwrap();
    let good: Value = serde_json::from_str(&original).unwrap();
    let mut row = good["models"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["id"] == child)
        .unwrap()
        .clone();
    for (path, message) in [
        (
            outside.clone(),
            "refusing to delete a path that is not a model directory",
        ),
        (
            root.join("ridge"),
            "refusing to delete a path that is not this model",
        ),
        (
            root.clone(),
            "refusing to delete a directory that contains the model index",
        ),
        (root.join("alias"), "model index is corrupt"),
    ] {
        row["path"] = json!(path);
        let before =
            json!({"schema_version": good["schema_version"], "models": [&row]}).to_string();
        fs::write(&index, &before).unwrap();
        assert_eq!(
            check(&["rm", child, "--yes"], 5, true)["error"]["message"],
            message
        );
        assert_eq!(fs::read_to_string(&index).unwrap(), before);
        assert!(path.is_dir());
    }
    assert!(cases.next().is_none());

    let writer_home = root.join("rust-registry");
    registry::register(&child_dir, &writer_home, Some(parent)).unwrap();
    registry::register(&root.join("ridge"), &writer_home, None).unwrap();
    assert_eq!(
        fs::read_to_string(writer_home.join("registry.json")).unwrap(),
        original
    );
    let list = run(&root, &writer_home, true, &["list"]);
    assert_eq!(list[0], 0);
    assert_eq!(list[1]["data"]["models"], registered["data"]["models"]);

    for _ in 0..2 {
        fs::write(&index, &original).unwrap();
        let removed = run(&root, &home, true, &["rm", child, "--yes"]);
        assert_eq!(removed[0], 0);
        assert_eq!(removed, golden["removed"]);
        assert_eq!(
            fs::read_to_string(&index).unwrap(),
            expand(&golden["after_removal"])
        );
        assert!(!child_dir.exists());
        assert!(outside.join("keep").is_file());
    }
}

#[test]
fn models_rm_refuses_symlinked_registry_like_python() {
    let scratch = tempfile::tempdir().unwrap();
    let root = scratch.path();
    let target = root.join("external.json");
    let body = br#"{"schema_version":1,"models":[]}"#;
    fs::write(&target, body).unwrap();
    let home = root.join("home");
    fs::create_dir(&home).unwrap();
    let index = home.join("registry.json");
    symlink(&target, &index).unwrap();

    let actual = run(root, &home, true, &["rm", "example", "--yes"]);
    assert_eq!(actual[0], 5);
    assert_eq!(actual, golden()["symlink"]);
    let refusal = &actual[1];
    assert_eq!(refusal["error"]["code"], "INVALID_INPUT");
    assert_eq!(refusal["error"]["message"], "model index is corrupt");

    assert_eq!(
        registry::write(&home, &mut []),
        Err("could not write the model index")
    );
    assert_eq!(fs::read_link(&index).unwrap(), target);
    assert_eq!(fs::read(target).unwrap(), body);
}
