use serde_json::Value;
use std::{fs, path::Path, process::Command};

#[test]
fn hub_publish_dry_run_matches_golden() {
    let mut expected: Value =
        serde_json::from_str(include_str!("fixtures/oracle/hub.json")).unwrap();
    // The frozen Python CLI predates config.json in the publish file list.
    for key in ["without_board", "with_board", "benchmark", "leaky", "repro"] {
        expected[key]["data"]["files"]
            .as_array_mut()
            .unwrap()
            .insert(1, "config.json".into());
    }
    expected["plain"][0] = expected["plain"][0]
        .as_str()
        .unwrap()
        .replacen("README.md\n", "README.md\nconfig.json\n", 1)
        .into();
    let scratch = tempfile::tempdir().unwrap();
    let cwd = scratch.path();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let model = cwd.join("model");
    fs::create_dir_all(model.join("notes")).unwrap();
    fs::write(model.join("notes/extra.txt"), []).unwrap();
    copy_files(
        &root.join("crates/scm-models/tests/fixtures/logreg"),
        &model,
    );
    let manifest = model.join("manifest.json");
    let mut payload: Value = serde_json::from_slice(&fs::read(&manifest).unwrap()).unwrap();
    payload["producer"]["version"] = "9.8.7-fixture".into();
    fs::write(manifest, payload.to_string()).unwrap();

    let invoke = |flags: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_scm"))
            .current_dir(cwd)
            .env("HF_HUB_OFFLINE", "1")
            .env("HF_ENDPOINT", "http://127.0.0.1:1")
            .args([
                "hub",
                "publish",
                "./model/",
                "--repo",
                "ns/x",
                "--private",
                "--dry-run",
            ])
            .args(flags)
            .output()
            .unwrap()
    };
    let run = |flags: &[&str]| {
        let out = invoke(flags);
        assert!(out.status.success(), "{out:?}");
        out
    };
    let json = |flags: &[&str]| -> Value { serde_json::from_slice(&run(flags).stdout).unwrap() };

    for (with_board, key) in [(false, "without_board"), (true, "with_board")] {
        if with_board {
            let sweep = root.join("crates/scm-cli/tests/fixtures/leaderboard/sweep");
            copy_files(&sweep, &cwd.join("sweep"));
        }
        let actual = json(&["--json"]);
        // Both cards use the manifest's producer version, independent of CLI version.
        let card = actual["data"]["card"].as_str().unwrap();
        assert!(card.contains("produced by scm 9.8.7-fixture ("));
        assert_eq!(actual, expected[key]);
        assert_ne!(actual.get("warnings").is_some(), with_board);
        if !with_board {
            let plain = run(&[]);
            let bytes = |index: usize| expected["plain"][index].as_str().unwrap().as_bytes();
            assert_eq!(plain.stdout, bytes(0));
            assert_eq!(plain.stderr, bytes(1));
        }
    }

    let compare_benchmark = |key: &str, flag: &str, path: &str| {
        let actual = json(&["--json", flag, path]);
        let card = actual["data"]["card"].as_str().unwrap();
        assert_eq!(
            card.as_bytes(),
            expected[key]["data"]["card"].as_str().unwrap().as_bytes()
        );
        assert_eq!(actual, expected[key]);
        assert!(card.contains("# Benchmark card"));
        assert!(actual.get("warnings").is_none());
        if key == "leaky" {
            assert!(!card.contains("FAKEtok"));
        }
    };
    let results = root.join("benchmarks/results");
    let benchmark = results.join("rerank_askubuntu/results.json");
    compare_benchmark("benchmark", "--benchmark", benchmark.to_str().unwrap());
    let mut leaky: Value = serde_json::from_slice(&fs::read(benchmark).unwrap()).unwrap();
    leaky["reproduce"] =
        "scm bench run --token hf_FAKEtok12345 hf_short hf_abcdefghhf_12345678".into();
    fs::write(cwd.join("leaky.json"), leaky.to_string()).unwrap();
    compare_benchmark("leaky", "--benchmark", "leaky.json");
    let repro = results.join("dinov2_reference/repro.json");
    fs::copy(repro, cwd.join("repro.json")).unwrap();
    compare_benchmark("repro", "--leaderboard", "ignored.json");
    fs::write(cwd.join("bad.json"), "{").unwrap();
    for path in ["missing.json", "bad.json"] {
        let expected = &expected["errors"][path];
        let out = invoke(&["--json", "--benchmark", path]);
        assert_eq!(
            out.status.code().map(i64::from),
            expected[1].as_i64(),
            "{out:?}"
        );
        let actual: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(actual["error"]["code"], expected[0]);
    }
    fs::write(model.join("README.md"), format!("hf_{}", "a1B".repeat(10))).unwrap();
    assert_eq!(invoke(&[]).status.code(), Some(5));
}

fn copy_files(source: &Path, target: &Path) {
    fs::create_dir_all(target).unwrap();
    for entry in fs::read_dir(source).unwrap() {
        let entry = entry.unwrap();
        fs::copy(entry.path(), target.join(entry.file_name())).unwrap();
    }
}
