mod common;

use common::Scratch;
use scm_models::{ArtifactStamp, LinearHead, Model, write_artifact};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

fn write(dir: &Path, version: &str) -> Result<(), scm_models::Error> {
    let head = LinearHead {
        label_thresholds: None,
        coef: vec![1.0],
        intercept: vec![0.0],
        classes: vec!["a".into(), "b".into()],
        c: 1.0,
        alpha: 1.0,
        family: "logreg".into(),
        regression: false,
        n_train: 2,
        train_accuracy: 1.0,
        train_macro_f1: 1.0,
        val_accuracy: None,
        val_macro_f1: None,
        n_val: None,
        peak_bytes: 0,
        n_iter: 0,
    };
    let stamp = ArtifactStamp {
        created_at: "2026-01-01T00:00:00Z".into(),
        fingerprint: "a".repeat(64),
        dataset: "publish".into(),
        version: version.into(),
    };
    write_artifact(dir, &head, &stamp)
}

#[test]
fn replaces_the_whole_model_directory() {
    let root = Scratch::new("replace");
    let dir = root.0.join("model");
    fs::create_dir(&dir).unwrap();
    write(&dir, "old").unwrap();
    fs::write(dir.join("old-only"), "").unwrap();

    #[cfg(unix)]
    let old = fs::File::open(&dir).unwrap();
    write(&dir, "new").unwrap();

    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        assert_ne!(old.metadata().unwrap().ino(), dir.metadata().unwrap().ino());
    }
    assert_eq!(Model::load(&dir).unwrap().manifest.dataset.version, "new");
    assert!(!dir.join("old-only").exists());
    assert_eq!(fs::read_dir(&root.0).unwrap().count(), 1);
}

#[cfg(unix)]
#[test]
fn file_write_failure_preserves_old_model() {
    use std::{io, os::unix::process::CommandExt, process::Command};

    let root = Scratch::new("write-failure");
    let dir = root.0.join("model");
    write(&dir, "old").unwrap();
    let before = ["features.safetensors", "head.safetensors", "manifest.json"].map(|name| fs::read(dir.join(name)).unwrap());

    let mut child = Command::new(std::env::current_exe().unwrap());
    child.args(["--exact", "limited_writer"]).env("SCM_TEST_LIMITED_WRITER", &dir);
    // SAFETY: These libc calls use no allocation and only affect the child.
    unsafe {
        child.pre_exec(|| {
            let limit = libc::rlimit {
                rlim_cur: 128,
                rlim_max: 128,
            };
            if libc::signal(libc::SIGXFSZ, libc::SIG_IGN) == libc::SIG_ERR || libc::setrlimit(libc::RLIMIT_FSIZE, &limit) != 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        });
    }
    assert!(before[0].len() < 128 && before[1].len() > 128);
    let output = child.output().unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stdout));
    let after = ["features.safetensors", "head.safetensors", "manifest.json"].map(|name| fs::read(dir.join(name)).unwrap());
    assert_eq!(before, after);
    assert_eq!(Model::load(&dir).unwrap().manifest.dataset.version, "old");
    assert_eq!(fs::read_dir(&root.0).unwrap().count(), 1);
}

#[cfg(unix)]
#[test]
fn limited_writer() {
    if let Some(dir) = std::env::var_os("SCM_TEST_LIMITED_WRITER") {
        let err = write(Path::new(&dir), "new").unwrap_err();
        assert!(err.to_string().contains("head.safetensors"), "{err}");
    }
}

const GOLDEN: &[u8] = include_bytes!("oracle/publish.json");

#[test]
fn recovers_backups_across_languages() {
    let golden: Value = serde_json::from_slice(GOLDEN).unwrap();
    let root = Scratch::new("recovery");
    let dir = root.0.join("model");
    write(&dir, "original").unwrap();

    // Recovery only considers backups whose writer has exited.
    interrupt_publish(&dir, true);

    let crash = &golden["python_crash"];
    assert_eq!(crash["exit_code"], 0);
    assert!(!dir.exists());
    assert_eq!(json!(dir.exists()), crash["model_exists"]);
    assert_eq!(fs::read_dir(&root.0).unwrap().count(), 2);
    let mut entries = Vec::new();
    let mut partial = false;
    for entry in fs::read_dir(&root.0).unwrap() {
        let entry = entry.unwrap();
        let name = entry.file_name();
        let parts: Vec<_> = name.to_str().unwrap().split('.').collect();
        let ["", "model", pid, ns, suffix] = parts.as_slice() else {
            panic!("unexpected publish entry {name:?}");
        };
        assert!(pid.parse::<u32>().is_ok() && ns.parse::<u128>().is_ok(), "{name:?}");
        assert!(entry.file_type().unwrap().is_dir(), "{name:?}");
        if *suffix == "tmp" {
            partial = entry.path().join("partial").is_file();
        }
        entries.push(format!(".model.{{pid}}.{{ns}}.{suffix}"));
    }
    entries.sort_unstable();
    assert_eq!(json!(entries), crash["entries"]);
    assert_eq!(json!(partial), crash["partial"]);
    assert_eq!(Model::load(&dir).unwrap().manifest.dataset.version, "original");
    assert_eq!(fs::read_dir(&root.0).unwrap().count(), 1);

    interrupt_publish(&dir, false);
    assert!(!dir.exists());
    assert_eq!(fs::read_dir(&root.0).unwrap().count(), 2);
    let result = Model::load(&dir).unwrap().manifest.dataset.version;
    assert_eq!(result, "original");
    let recovery = &golden["python_recovery"];
    assert_eq!(json!(result), recovery["version"]);
    let count = fs::read_dir(&root.0).unwrap().count();
    assert_eq!(count, 1);
    assert_eq!(json!(count), recovery["entry_count"]);
}

fn interrupt_publish(dir: &Path, partial: bool) {
    // Simulate the fallback writer stopping just after it moves the old model aside.
    let mut writer = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "leave_interrupted_publish"])
        .env("SCM_TEST_INTERRUPTED_PUBLISH", dir)
        .env("SCM_TEST_INTERRUPTED_PARTIAL", if partial { "1" } else { "0" })
        .spawn()
        .unwrap();
    assert!(writer.wait().unwrap().success());
}

fn publish_stem(dir: &Path) -> String {
    let ns = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    format!(".{}.{}.{ns}", dir.file_name().unwrap().to_str().unwrap(), std::process::id())
}

#[test]
fn leave_interrupted_publish() {
    let Some(dir) = std::env::var_os("SCM_TEST_INTERRUPTED_PUBLISH").map(PathBuf::from) else {
        return;
    };
    let stem = publish_stem(&dir);
    let temporary = dir.with_file_name(format!("{stem}.tmp"));
    fs::create_dir(&temporary).unwrap();
    let backup_stem = if std::env::var("SCM_TEST_INTERRUPTED_PARTIAL").as_deref() == Ok("1") {
        fs::write(temporary.join("partial"), "").unwrap();
        publish_stem(&dir)
    } else {
        stem
    };
    fs::rename(&dir, dir.with_file_name(format!("{backup_stem}.bak"))).unwrap();
}

fn stage_publish_errors(root: &Path) -> Vec<PathBuf> {
    let occupied = root.join("occupied");
    fs::create_dir(&occupied).unwrap();
    fs::write(occupied.join("keep"), "untouched").unwrap();
    let mut paths = vec![occupied];
    for (name, pooling) in [("default", "pooler"), ("override", "cls+mean")] {
        let dir = root.join(name);
        write(&dir, "new").unwrap();
        let path = dir.join("manifest.json");
        let mut manifest: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        let encoder = &mut manifest["encoders"][0];
        encoder["name"] = json!("dinov2-small");
        encoder["pooling"] = json!(pooling);
        encoder["fingerprint"] = json!("0".repeat(64));
        fs::write(path, serde_json::to_vec(&manifest).unwrap()).unwrap();
        paths.push(dir);
    }
    paths
}

#[test]
fn occupied_and_fingerprint_errors_match_python() {
    let root = Scratch::new("publish-errors");
    let paths = stage_publish_errors(&root.0);
    let occupied = &paths[0];
    let mut actual = vec![write(occupied, "new").unwrap_err().to_string()];
    for dir in &paths[1..] {
        // Both loaders check the encoder before the head binding.
        actual.push(Model::load(dir).unwrap_err().to_string());
    }
    for (error, dir) in actual.iter_mut().zip(&paths) {
        *error = error.replace(dir.to_str().unwrap(), "{dir}").replace('\\', "/");
    }
    let golden: Value = serde_json::from_slice(GOLDEN).unwrap();
    assert_eq!(json!(actual), golden["errors"]);
    assert_eq!(fs::read_to_string(occupied.join("keep")).unwrap(), "untouched");
}

#[test]
#[ignore = "stages Rust artifacts for the Python oracle generator"]
fn dump_publish_oracle() {
    let Some(root) = std::env::var_os("SCM_PUBLISH_ORACLE_DIR").map(PathBuf::from) else {
        return;
    };
    let errors = root.join("errors");
    fs::create_dir(&errors).unwrap();
    stage_publish_errors(&errors);
    for scenario in ["python-crash", "rust-crash"] {
        let directory = root.join(scenario);
        fs::create_dir(&directory).unwrap();
        let dir = directory.join("model");
        write(&dir, "original").unwrap();
        if scenario == "rust-crash" {
            interrupt_publish(&dir, false);
        }
    }
}

#[cfg(unix)]
#[test]
fn publish_keeps_a_private_target_private() {
    use std::os::unix::fs::PermissionsExt;
    // In an earlier Python implementation, fit created its artifact dir with mode 0700.
    let root = Scratch::new("publish-mode");
    fs::set_permissions(&root.0, fs::Permissions::from_mode(0o700)).unwrap();
    for version in ["first", "re-export"] {
        write(&root.0, version).unwrap();
        assert_eq!(fs::metadata(&root.0).unwrap().permissions().mode() & 0o777, 0o700, "{version}");
    }
}
