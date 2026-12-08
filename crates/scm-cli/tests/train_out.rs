//! `scm train` refuses an `--out` it could not safely copy or replace.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("scm-train-out-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("data")).unwrap();
    let rows = "-3,a\n-2,a\n-1,a\n1,b\n2,b\n3,b\n";
    fs::write(dir.join("data/samples.csv"), format!("x,label\n{rows}")).unwrap();
    dir.canonicalize().unwrap()
}

fn train(root: &Path, cwd: &str, out: &str) -> (i32, serde_json::Value) {
    let data = root.join("data/samples.csv");
    let output = Command::new(env!("CARGO_BIN_EXE_scm"))
        .current_dir(root.join(cwd))
        .args([
            "--json",
            "train",
            data.to_str().unwrap(),
            "--folds",
            "2",
            "--max-trials",
            "1",
            "--out",
            out,
        ])
        .output()
        .unwrap();
    let envelope = serde_json::from_slice(&output.stdout)
        .unwrap_or_else(|_| panic!("{}", String::from_utf8_lossy(&output.stderr)));
    (output.status.code().unwrap(), envelope)
}

fn refused(root: &Path, cwd: &str, out: &str, why: &str) {
    let (status, envelope) = train(root, cwd, out);
    assert_eq!(status, 5, "{envelope}");
    assert_eq!(envelope["error"]["code"], "INVALID_INPUT", "{envelope}");
    let message = envelope["error"]["message"].as_str().unwrap();
    assert!(message.contains(why), "{message}");
}

#[test]
fn refuses_cwd_dataset_ancestors_and_foreign_dirs() {
    let dir = scratch("refuse");
    refused(&dir, "", ".", "it contains the current directory");
    refused(&dir, "data", "..", "it contains the current directory");
    refused(&dir, "", "data", "it contains the dataset");
    fs::create_dir(dir.join("notes")).unwrap();
    fs::write(dir.join("notes/todo.txt"), "keep\n").unwrap();
    refused(
        &dir,
        "",
        "notes",
        "it is not empty and is not an scm train output",
    );
    assert_eq!(
        fs::read_to_string(dir.join("notes/todo.txt")).unwrap(),
        "keep\n"
    );
    fs::remove_dir_all(dir).unwrap();
}

#[cfg(unix)]
#[test]
fn copies_links_as_links_and_refuses_fifos() {
    let dir = scratch("copy");
    fs::create_dir_all(dir.join("run/dataset")).unwrap();
    fs::create_dir(dir.join("elsewhere")).unwrap();
    fs::write(dir.join("elsewhere/big.bin"), "x").unwrap();
    std::os::unix::fs::symlink(dir.join("elsewhere"), dir.join("run/link")).unwrap();
    let (status, envelope) = train(&dir, "", "run");
    assert_eq!(status, 0, "{envelope}");
    assert!(
        fs::symlink_metadata(dir.join("run/link"))
            .unwrap()
            .file_type()
            .is_symlink()
    );
    assert!(dir.join("run/model/manifest.json").is_file());

    fs::create_dir_all(dir.join("piped/dataset")).unwrap();
    assert!(
        Command::new("mkfifo")
            .arg(dir.join("piped/pipe"))
            .status()
            .unwrap()
            .success()
    );
    refused(&dir, "", "piped", "not a regular file or directory");
    assert!(!dir.join("piped/model").exists());
    assert!(!dir.join(".piped.lock").exists());
    fs::remove_dir_all(dir).unwrap();
}
