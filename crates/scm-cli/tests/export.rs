//! Sweep, then copy the §7.4 artifact.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::Value;

fn run_at(dir: Option<&Path>, args: &[&str]) -> (i32, String, String) {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_scm"));
    cmd.args(args);
    if let Some(dir) = dir {
        cmd.current_dir(dir);
    }
    let output = cmd.output().unwrap();
    (
        output.status.code().unwrap_or(1),
        String::from_utf8(output.stdout).unwrap(),
        String::from_utf8(output.stderr).unwrap(),
    )
}

fn run(args: &[&str]) -> (i32, String, String) {
    run_at(None, args)
}

fn temp() -> PathBuf {
    let n = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("scm-export-{}-{n}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn csv(dir: &Path, body: &str) {
    fs::create_dir_all(dir).unwrap();
    fs::write(dir.join("data.csv"), body).unwrap();
}

fn sweep(data: &Path, out: &Path) -> PathBuf {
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
    out.join("model")
}

fn parse(text: &str) -> Value {
    serde_json::from_str(text).unwrap()
}

#[test]
fn export_copies_the_sweep_artifact_and_it_still_evaluates() {
    let root = temp();
    let data = root.join("data");
    csv(&data, "x,y,label\n0,0,a\n0,1,a\n1,0,b\n1,1,b\n");
    let model = sweep(&data, &root.join("out"));
    let bundle = root.join("bundle");
    let (code, stdout, stderr) = run(&[
        "--json",
        "export",
        model.to_str().unwrap(),
        "--out",
        bundle.to_str().unwrap(),
    ]);
    assert_eq!(code, 0, "{stderr}{stdout}");
    let exported = &parse(&stdout)["data"];
    assert_eq!(exported["command"], "export");
    let names: Vec<_> = exported["files"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item["name"].as_str().unwrap())
        .collect();
    assert!(names.contains(&"manifest.json"));
    assert!(names.contains(&"head.safetensors"));
    assert!(names.contains(&"features.safetensors"));
    assert!(
        exported["files"]
            .as_array()
            .unwrap()
            .iter()
            .all(|item| item["sha256"].as_str().unwrap().len() == 64)
    );
    let (code, stdout, stderr) = run(&[
        "--json",
        "evaluate",
        bundle.to_str().unwrap(),
        data.to_str().unwrap(),
    ]);
    assert_eq!(code, 0, "{stderr}{stdout}");
    assert_eq!(parse(&stdout)["data"]["metrics"]["accuracy"], 1.0);
    let (code, human, stderr) = run(&[
        "export",
        model.to_str().unwrap(),
        "--out",
        root.join("human").to_str().unwrap(),
    ]);
    assert_eq!(code, 0, "{stderr}{human}");
    assert!(human.starts_with("exported ") && human.contains("manifest.json\t"));
    let via = root.join("out/sweep");
    let (code, stdout, stderr) = run(&[
        "--json",
        "export",
        via.to_str().unwrap(),
        "--out",
        root.join("from-sweep").to_str().unwrap(),
    ]);
    assert_eq!(code, 0, "{stderr}{stdout}");
    assert!(root.join("from-sweep/manifest.json").is_file());
    let (code, stdout, _) = run(&[
        "--json",
        "export",
        model.to_str().unwrap(),
        "--out",
        bundle.to_str().unwrap(),
    ]);
    assert_eq!(code, 5, "{stdout}");
    assert_eq!(
        parse(&stdout)["error"]["hint"],
        "Pass --force to replace it"
    );
    assert!(bundle.join("manifest.json").is_file());
    let (code, replaced, stderr) = run(&[
        "--json",
        "export",
        model.to_str().unwrap(),
        "--out",
        bundle.to_str().unwrap(),
        "--force",
    ]);
    assert_eq!(code, 0, "{stderr}{replaced}");
    assert_eq!(parse(&replaced)["data"]["command"], "export");
    let (code, stdout, _) = run(&[
        "--json",
        "export",
        root.join("absent").to_str().unwrap(),
        "--out",
        root.join("nope").to_str().unwrap(),
    ]);
    assert_eq!(code, 4, "{stdout}");
    assert!(
        parse(&stdout)["error"]["message"]
            .as_str()
            .unwrap()
            .contains("Model not found")
    );
    let _ = fs::remove_dir_all(root);
}

#[test]
fn export_refuses_overlap_foreign_trees_and_non_directories() {
    let root = temp();
    let data = root.join("data");
    csv(&data, "x,y,label\n0,0,a\n0,1,a\n1,0,b\n1,1,b\n");
    let out = root.join("out");
    let model = sweep(&data, &out);
    let before = fs::read(model.join("manifest.json")).unwrap();
    let hint = "Pass a --out that does not contain the model and is not inside it";
    let (code, stdout, _) = run(&[
        "--json",
        "export",
        model.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
        "--force",
    ]);
    assert_eq!(code, 5, "{stdout}");
    let err = parse(&stdout);
    assert_eq!(
        err["error"]["message"],
        "refusing to overwrite the source model"
    );
    assert_eq!(err["error"]["hint"], hint);
    assert_eq!(fs::read(model.join("manifest.json")).unwrap(), before);
    let (code, stdout, _) = run_at(
        Some(&out),
        &[
            "--json",
            "export",
            model.to_str().unwrap(),
            "--out",
            ".",
            "--force",
        ],
    );
    assert_eq!(code, 5, "{stdout}");
    assert_eq!(parse(&stdout)["error"]["hint"], hint);
    let nested = model.join("nested");
    let (code, stdout, _) = run(&[
        "--json",
        "export",
        model.to_str().unwrap(),
        "--out",
        nested.to_str().unwrap(),
        "--force",
    ]);
    assert_eq!(code, 5, "{stdout}");
    assert!(!nested.exists());
    assert_eq!(fs::read(model.join("manifest.json")).unwrap(), before);
    let notes = root.join("notes");
    fs::create_dir_all(&notes).unwrap();
    fs::write(notes.join("keep.txt"), "stay\n").unwrap();
    let (code, stdout, _) = run(&[
        "--json",
        "export",
        model.to_str().unwrap(),
        "--out",
        notes.to_str().unwrap(),
        "--force",
    ]);
    assert_eq!(code, 5, "{stdout}");
    assert!(
        parse(&stdout)["error"]["message"]
            .as_str()
            .unwrap()
            .ends_with("exists and is not a model export")
    );
    assert_eq!(
        parse(&stdout)["error"]["hint"],
        "Pass a new directory, an empty directory, or a previous export"
    );
    assert_eq!(
        fs::read_to_string(notes.join("keep.txt")).unwrap(),
        "stay\n"
    );
    let empty = root.join("empty");
    fs::create_dir_all(&empty).unwrap();
    let (code, _, stderr) = run(&[
        "--json",
        "export",
        model.to_str().unwrap(),
        "--out",
        empty.to_str().unwrap(),
        "--force",
    ]);
    assert_eq!(code, 0, "{stderr}");
    assert!(empty.join("manifest.json").is_file());
    let blocked = root.join("blocked");
    fs::write(&blocked, "x").unwrap();
    let (code, stdout, _) = run(&[
        "--json",
        "export",
        model.to_str().unwrap(),
        "--out",
        blocked.to_str().unwrap(),
        "--force",
    ]);
    assert_eq!(code, 7, "{stdout}");
    assert!(
        parse(&stdout)["error"]["message"]
            .as_str()
            .unwrap()
            .contains("--out exists and is not a directory")
    );
    assert_eq!(fs::read(model.join("manifest.json")).unwrap(), before);
    #[cfg(unix)]
    {
        let link = root.join("link");
        std::os::unix::fs::symlink(&empty, &link).unwrap();
        let (code, stdout, _) = run(&[
            "--json",
            "export",
            model.to_str().unwrap(),
            "--out",
            link.to_str().unwrap(),
            "--force",
        ]);
        assert_eq!(code, 5, "{stdout}");
        assert!(
            parse(&stdout)["error"]["message"]
                .as_str()
                .unwrap()
                .contains("refusing to replace a symlinked")
        );
    }
    let _ = fs::remove_dir_all(root);
}
