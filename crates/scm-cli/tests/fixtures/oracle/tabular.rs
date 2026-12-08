use serde_json::{Value, json};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

pub fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/oracle")
        .join(name)
}

pub fn copy_dir(from: &Path, to: &Path) {
    fs::create_dir_all(to).unwrap();
    for entry in fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let dest = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_dir(&entry.path(), &dest);
        } else {
            fs::copy(entry.path(), dest).unwrap();
        }
    }
}

#[allow(dead_code)] // Used by the evaluate and predict tests.
pub fn image_model(path: &Path) -> Value {
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("../scm-models/tests/fixtures/logreg");
    let dest = path.join("image-model");
    copy_dir(&source, &dest);
    let manifest = dest.join("manifest.json");
    let mut value: Value = serde_json::from_slice(&fs::read(&manifest).unwrap()).unwrap();
    value["inference"]["input_modality"] = json!("image");
    fs::write(manifest, value.to_string()).unwrap();
    json!({
        "code": "NOT_IMPLEMENTED",
        "message": "image encoders are not available in Rust yet; pass --cache with embeddings from Python scm embed",
    })
}

pub fn cli(path: &Path, args: &[&str], status: i32) -> Value {
    let output = Command::new(env!("CARGO_BIN_EXE_scm"))
        .current_dir(path)
        .env("SCM_HOME", path.join("registry"))
        .env("SCM_CACHE_DIR", path.join("cache"))
        .arg("--json")
        .args(args)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(status), "{args:?}: {output:?}");
    serde_json::from_slice(&output.stdout).unwrap()
}

pub fn setup(path: &Path, inputs: &Value, name: &str, train: &str) {
    for (file, data) in inputs.as_object().unwrap() {
        fs::write(path.join(file), data.as_str().unwrap()).unwrap();
    }
    copy_dir(
        &fixture(&format!("{name}-model")),
        &path.join("python/model"),
    );
    let args = ["train", train, "--out=rust", "--folds=2", "--max-trials=1"];
    cli(path, &args, 0);
}
