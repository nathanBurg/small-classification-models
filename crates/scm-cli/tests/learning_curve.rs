#[allow(dead_code)]
#[path = "fixtures/oracle/tabular.rs"]
mod oracle;

use serde_json::Value;
use std::{fs, path::PathBuf, process::Command};

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("scm-curve-{}-{nonce}", std::process::id()));
        fs::create_dir(&root).unwrap();
        Self(root)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn command(root: &Scratch, cmd: &str, args: &[&str]) -> (i32, Value) {
    let output = Command::new(env!("CARGO_BIN_EXE_scm"))
        .current_dir(&root.0)
        .args(["--json", cmd])
        .args(args)
        .output()
        .unwrap();
    let result = serde_json::from_slice(&output.stdout)
        .unwrap_or_else(|err| panic!("{err}: {}", String::from_utf8_lossy(&output.stderr)));
    (output.status.code().unwrap(), result)
}

fn cli(root: &Scratch, args: &[&str]) -> (i32, Value) {
    command(root, "learning-curve", args)
}

#[test]
fn resolves_train_cache() {
    let root = Scratch::new();
    let mut csv = String::from("x,label\n");
    csv.extend((0..18).map(|i| format!("{i},{}\n", ["a", "b", "c"][i / 6])));
    fs::write(root.0.join("samples.csv"), csv).unwrap();
    let args = ["samples.csv", "--out=out", "--max-trials=1", "--folds=2"];
    let (code, result) = command(&root, "train", &args);
    assert_eq!(code, 0, "{result}");
    let manifest = scm_models::verify_artifact(&root.0.join("out/model")).unwrap();
    let fp = &manifest.encoders[0].fingerprint;
    let mut caches = fs::read_dir(root.0.join("out/embeddings")).unwrap();
    assert!(caches.next().unwrap().unwrap().path().join(fp).is_dir());
    let (code, result) = cli(&root, &["out/model", "out/dataset", "--n", "1"]);
    assert_eq!(code, 0, "{result}");
    assert_eq!(result["data"]["curve"].as_array().unwrap().len(), 1);
}

#[test]
fn learning_curve_matches_oracle() {
    let root = Scratch::new();
    let expected: Value =
        serde_json::from_slice(include_bytes!("fixtures/oracle/learning_curve.json")).unwrap();
    oracle::copy_dir(&oracle::fixture("learning-curve-inputs"), &root.0);
    for (family, dest) in [("knn", "knn"), ("logreg", "logreg"), ("knn", "tampered")] {
        oracle::copy_dir(
            &oracle::fixture(&format!("learning-curve-{family}-model")),
            &root.0.join(dest),
        );
    }
    assert_eq!(expected["n_failed"], 0);
    assert_eq!(
        expected["split"],
        serde_json::json!([
            [3, 14, 18],
            [2, 5, 4, 0, 1, 8, 13, 10, 11, 7, 6, 9, 12, 17, 15, 16, 19]
        ])
    );
    // With k=1, the oracle fixture's score distinguishes these two sampled subsets.
    assert_ne!(
        expected["knn"][0][0]["metric"],
        expected["knn"][1][0]["metric"]
    );

    for family in ["knn", "logreg"] {
        for (index, seed) in ["0", "17"].into_iter().enumerate() {
            let (code, result) = cli(
                &root,
                &[
                    family,
                    "dataset",
                    "--cache",
                    "embeddings-stub",
                    "--seed",
                    seed,
                    "--n",
                    "1",
                    "--n",
                    "2",
                    "--n",
                    "4",
                    "--n",
                    "8",
                    "--n",
                    "20",
                ],
            );
            assert_eq!(code, 0, "{result}");
            assert_eq!(result["success"], true);
            let data = &result["data"];
            assert_eq!(data["command"], "learning-curve");
            assert_eq!(data["model_dir"], family);
            assert_eq!(data["dataset_dir"], "dataset");
            assert_eq!(data["seed"], seed.parse::<u64>().unwrap());
            let actual = data["curve"].as_array().unwrap();
            let oracle = expected[family][index].as_array().unwrap();
            assert_eq!(actual.len(), oracle.len());
            for (actual, oracle) in actual.iter().zip(oracle) {
                assert_eq!(actual["n"], oracle["n"]);
                let delta = actual["metric"].as_f64().unwrap() - oracle["metric"].as_f64().unwrap();
                assert!(
                    delta.abs() <= 1e-9,
                    "{family}, seed {seed}: {actual} vs {oracle}"
                );
            }
        }
    }

    let (code, result) = cli(&root, &["knn", "dataset"]);
    assert_eq!(code, 0, "{result}");
    assert_eq!(result["data"]["curve"], expected["knn"][0]);
    let (code, ghost) = cli(&root, &["knn", "ghost"]);
    assert_eq!(code, 0, "{ghost}");
    assert_eq!(ghost["data"]["curve"], result["data"]["curve"]);
    assert_eq!(ghost["data"]["curve"], expected["ghost"]);

    let model = root.0.join("tampered");
    let head = model.join("head.safetensors");
    fs::write(&head, b"garbage").unwrap();
    let entries = || fs::read_dir(&model).unwrap();
    let names = || entries().map(|entry| entry.unwrap().file_name());
    let before: std::collections::BTreeSet<_> = names().collect();
    let (code, result) = cli(&root, &["tampered", "dataset"]);
    assert_eq!(names().collect::<std::collections::BTreeSet<_>>(), before);
    let args = ["--model=tampered", "--embeddings=vectors.npy"];
    let (predict_code, predict) = command(&root, "predict", &args);
    assert_eq!(code, 5, "{result}");
    assert_eq!(code, predict_code);
    assert_eq!(result["error"]["code"], predict["error"]["code"]);
    #[cfg(unix)]
    {
        fs::remove_file(&head).unwrap();
        std::os::unix::fs::symlink("../knn/head.safetensors", &head).unwrap();
        let (code, result) = cli(&root, &["tampered", "dataset"]);
        assert_eq!(code, 5, "{result}");
    }
    for n in ["0", "-1"] {
        let (code, result) = cli(&root, &["knn", "dataset", "--n", n]);
        assert_eq!(code, 5, "{result}");
        assert_eq!(result["error"]["code"], "INVALID_INPUT");
        assert_eq!(result["error"]["message"], expected["invalid_n"]);
    }
    for (model, dataset) in [("missing", "dataset"), ("knn", "missing")] {
        let (code, result) = cli(&root, &[model, dataset, "--n", "0"]);
        assert_eq!(code, 4, "{result}");
        assert_eq!(result["error"]["code"], "NOT_FOUND");
    }
    let (code, result) = cli(&root, &["knn", "dataset", "--cache", "missing"]);
    assert_eq!(code, 5, "{result}");
    assert_eq!(result["error"]["code"], "INVALID_INPUT");
    assert!(
        result["error"]["message"]
            .as_str()
            .unwrap()
            .contains("missing embedding")
    );

    let manifest_path = root.0.join("knn/manifest.json");
    let manifest: Value = serde_json::from_slice(&fs::read(&manifest_path).unwrap()).unwrap();
    let fingerprint = manifest["encoders"][0]["fingerprint"].as_str().unwrap();
    let spec = root
        .0
        .join(format!("embeddings-stub/{fingerprint}/spec.json"));
    let mut wrong_spec: Value = serde_json::from_slice(&fs::read(&spec).unwrap()).unwrap();
    wrong_spec["revision"] = "b".repeat(40).into();
    fs::write(&spec, wrong_spec.to_string()).unwrap();
    let (code, result) = cli(&root, &["knn", "dataset"]);
    assert_eq!(code, 5, "{result}");
    assert_eq!(
        result["error"]["message"],
        "encoder fingerprint does not match the model"
    );
}
