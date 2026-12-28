//! `scm sweep` on a tiny CSV. No network.

#[path = "support/items.rs"]
mod items;

use items::text_column;
use scm_data::{Column, ColumnValues, ItemsTable, write_items};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::Value;

#[path = "support/schema.rs"]
mod schema;

#[path = "support/sweep_schema.rs"]
mod sweep_schema;

fn run(args: &[&str]) -> (i32, String, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_scm"))
        .args(args)
        .env("OMP_NUM_THREADS", "9")
        .output()
        .unwrap();
    (
        output.status.code().unwrap_or(1),
        String::from_utf8(output.stdout).unwrap(),
        String::from_utf8(output.stderr).unwrap(),
    )
}

fn temp() -> PathBuf {
    let n = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("scm-sweep-{}-{n}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn contract(name: &str) -> Value {
    let path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("../../contracts/cli/{name}"));
    serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap()
}

fn csv(dir: &Path, body: &str) {
    fs::create_dir_all(dir).unwrap();
    fs::write(dir.join("data.csv"), body).unwrap();
}

fn go(dir: &Path, extra: &[&str]) -> (i32, String, String) {
    let out = dir.join("out");
    let mut args = vec![
        "--json",
        "sweep",
        dir.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
        "--folds",
        "2",
        "--max-trials",
        "1",
    ];
    args.extend(extra);
    run(&args)
}

fn parse(stdout: &str) -> Value {
    serde_json::from_str(stdout).unwrap()
}

fn assert_artifact(dir: &Path, family: &str, encoder: &str, modality: &str) {
    let manifest = parse(&fs::read_to_string(dir.join("manifest.json")).unwrap());
    assert_eq!(manifest["schema_version"], 1);
    assert_eq!(manifest["portable"], true);
    assert_eq!(manifest["head"]["family"], family);
    assert_eq!(manifest["head"]["layout"], "linear");
    assert_eq!(manifest["head"]["file"], "head.safetensors");
    assert_eq!(manifest["encoders"][0]["name"], encoder);
    assert_eq!(manifest["inference"]["input_modality"], modality);
    assert_eq!(
        manifest["encoders"][0]["fingerprint"]
            .as_str()
            .unwrap()
            .len(),
        64
    );
    assert!(
        manifest["sweep"]["trial_id"]
            .as_str()
            .unwrap()
            .starts_with("t-")
    );
    assert!(dir.join("features.safetensors").is_file());
    assert!(dir.join("head.safetensors").is_file());
    assert!(!dir.join("best.json").exists());
}

#[test]
fn sweep_json_matches_the_output_contract_and_uses_accuracy() {
    let root = temp();
    let data = root.join("data");
    csv(&data, "x,y,label\n0,0,a\n0,1,a\n1,0,b\n1,1,b\n");
    let extra = [
        "--task",
        "classification",
        "--max-threads",
        "2",
        "--max-memory",
        "8192",
        "--time-budget",
        "30s",
    ];
    let (code, stdout, stderr) = go(&data, &extra);
    assert_eq!(code, 0, "{stderr}{stdout}");
    for line in stderr.lines() {
        let event: Value = parse(line);
        schema::validate(&contract("progress.json"), &event).unwrap();
        assert_eq!(event["stage"], "sweep");
    }
    let envelope = parse(&stdout);
    schema::validate(&contract("output.json"), &envelope).unwrap();
    let body = &envelope["data"];
    assert_eq!(body["primary_metric"], "accuracy");
    assert_eq!(body["objectives"]["accuracy"], 1.0);
    assert!(body["objectives"].get("macro_f1").is_none());
    assert_eq!(body["stop_reason"], "max_trials");
    assert_eq!(body["rows"][0]["family"], "logreg");
    let trial = parse(
        fs::read_to_string(data.join("out/sweep/trials.jsonl"))
            .unwrap()
            .lines()
            .next()
            .unwrap(),
    );
    assert!(trial["cv_metrics"]["accuracy"].is_number(), "{trial}");
    assert!(trial["cv_metrics"].get("macro_f1").is_none());
    assert_eq!(trial["limits"]["max_threads"], 2);
    assert_eq!(trial["limits"]["max_memory_mb"], 8192);
    assert_eq!(trial["limits"]["time_limit_seconds"], 30);
    sweep_schema::validate_artifacts(&data.join("out/sweep"));
    let saved = fs::read_to_string(data.join("out/sweep/sweep.json")).unwrap();
    assert!(saved.contains("\"primary_metric\": \"accuracy\""));
    assert_artifact(&data.join("out/model"), "logreg", "precomputed", "tabular");
    let matrix = root.join("rows.npy");
    fs::write(
        &matrix,
        npy_f64(&[[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]),
    )
    .unwrap();
    let model = data.join("out/model");
    let (code, stdout, stderr) = run(&[
        "--json",
        "predict",
        "--model",
        model.to_str().unwrap(),
        "--embeddings",
        matrix.to_str().unwrap(),
    ]);
    assert_eq!(code, 0, "{stderr}{stdout}");
    let predicted = parse(&stdout);
    let labels: Vec<&str> = predicted["data"]["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row["label"].as_str().unwrap())
        .collect();
    assert_eq!(labels, ["a", "a", "b", "b"]);
    let _ = fs::remove_dir_all(root);
}

#[test]
fn svc_is_pruned_when_only_the_refit_exceeds_the_kernel_cache() {
    let root = tempfile::tempdir().unwrap();
    csv(
        root.path(),
        &format!("x,label\n{}", "-1,a\n1,b\n".repeat(7240)),
    );
    let out = root.path().join("out");
    let (code, stdout, stderr) = run(&[
        "--json",
        "sweep",
        root.path().to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
        "--folds",
        "2",
    ]);
    assert_eq!(code, 0, "{stderr}{stdout}");
    let sweep = out.join("sweep");
    sweep_schema::validate_artifacts(&sweep);
    let summary = parse(&fs::read_to_string(sweep.join("sweep.json")).unwrap());
    assert_eq!(summary["dataset"]["n_train"], 14_480);
    assert_eq!(summary["n_trials"]["pruned"], 1);
    let svc = fs::read_to_string(sweep.join("trials.jsonl"))
        .unwrap()
        .lines()
        .map(parse)
        .find(|trial| trial["config"]["family"] == "svc")
        .unwrap();
    assert_eq!(svc["status"], "pruned");
    assert!(svc["error"].as_str().unwrap().contains("refit uses 14480"));
    assert_ne!(summary["best_trial_id"], svc["trial_id"]);
    assert!(out.join("model/manifest.json").is_file());
}

#[test]
fn integer_labels_stay_classification_and_fractions_are_rmse() {
    let root = temp();
    csv(&root.join("ints"), "x,y\n0,1\n1,1\n0,2\n1,2\n");
    csv(&root.join("floats"), "x,y\n0,0.5\n1,1.5\n2,2.5\n3,3.5\n");
    let (code, stdout, stderr) = go(&root.join("ints"), &[]);
    assert_eq!(code, 0, "{stderr}{stdout}");
    let body = parse(&stdout);
    assert_eq!(body["data"]["task"], "classification");
    assert_eq!(body["data"]["task_auto"], true);
    assert_eq!(body["data"]["primary_metric"], "accuracy");
    let (code, stdout, stderr) = go(&root.join("floats"), &[]);
    assert_eq!(code, 0, "{stderr}{stdout}");
    let body = parse(&stdout);
    assert_eq!(body["data"]["task"], "regression");
    assert_eq!(body["data"]["primary_metric"], "rmse");
    sweep_schema::validate_artifacts(&root.join("floats/out/sweep"));
    let _ = fs::remove_dir_all(root);
}

#[test]
fn optimized_sweep_artifacts_match_contracts() {
    let root = temp();
    for (name, labels) in [
        ("classification", ["a", "b", "c"]),
        ("regression", ["0.5", "1.5", "2.5"]),
    ] {
        let data = root.join(name);
        let mut body = String::from("x,label\n");
        for i in 0..18 {
            body.push_str(&format!("{i},{}\n", labels[i % labels.len()]));
        }
        csv(&data, &body);
        let out = data.join("out");
        let (code, stdout, stderr) = run(&[
            "--json",
            "sweep",
            data.to_str().unwrap(),
            "--task",
            name,
            "--out",
            out.to_str().unwrap(),
            "--folds",
            "2",
            "--optimize-for",
            "balanced",
        ]);
        assert_eq!(code, 0, "{stderr}{stdout}");
        sweep_schema::validate_artifacts(&out.join("sweep"));
        // Negative control: the checker must reject contract violations the writer avoids.
        let raw = fs::read_to_string(out.join("sweep/trials.jsonl")).unwrap();
        let trial: Value = serde_json::from_str(raw.lines().next().unwrap()).unwrap();
        let contract = sweep_schema::trial_contract();
        assert!(schema::validate(&contract, &trial).is_ok());
        let metric = trial["cv_metrics"]
            .as_object()
            .unwrap()
            .keys()
            .next()
            .unwrap();
        for (pointer, bad) in [
            ("/config_hash".to_string(), Value::from("ABC")),
            (format!("/cv_metrics/{metric}"), Value::from("high")),
            (format!("/cv_metrics_n_folds/{metric}"), Value::from(0)),
            ("/status".to_string(), Value::from("done")),
        ] {
            let mut broken = trial.clone();
            *broken.pointer_mut(&pointer).unwrap() = bad;
            assert!(schema::validate(&contract, &broken).is_err(), "{pointer}");
        }
    }
    let _ = fs::remove_dir_all(root);
}

#[test]
fn missing_dataset_and_raw_modality_use_the_error_contract() {
    let root = temp();
    let (code, stdout, stderr) = go(&root.join("nope"), &[]);
    assert_eq!(code, 4, "{stderr}{stdout}");
    let envelope = parse(&stdout);
    schema::validate(&contract("error.json"), &envelope["error"]).unwrap();
    assert_eq!(envelope["error"]["code"], "NOT_FOUND");
    let raw = root.join("images");
    fs::create_dir_all(raw.join("cats")).unwrap();
    fs::write(raw.join("cats/a.txt"), "cat\n").unwrap();
    let (code, stdout, stderr) = go(&raw, &[]);
    assert_eq!(code, 6, "{stderr}{stdout}");
    let envelope = parse(&stdout);
    schema::validate(&contract("error.json"), &envelope["error"]).unwrap();
    assert_eq!(envelope["error"]["code"], "NOT_IMPLEMENTED");
    assert_eq!(envelope["error"]["hint"], "Run scm embed first");
    let (code, stdout, _) = go(&raw, &["--time-budget", "later"]);
    assert_eq!(code, 5, "{stdout}");
    assert_eq!(parse(&stdout)["error"]["code"], "INVALID_INPUT");
    let _ = fs::remove_dir_all(root);
}

fn run_with(cache: Option<&std::path::Path>, args: &[&str]) -> (i32, String, String) {
    let mut command = Command::new(env!("CARGO_BIN_EXE_scm"));
    command.args(args).env("OMP_NUM_THREADS", "9");
    if let Some(cache) = cache {
        command.env("SCM_CACHE_DIR", cache);
    }
    let output = command.output().unwrap();
    (
        output.status.code().unwrap_or(1),
        String::from_utf8(output.stdout).unwrap(),
        String::from_utf8(output.stderr).unwrap(),
    )
}

fn npy_f64<const WIDTH: usize>(rows: &[[f64; WIDTH]]) -> Vec<u8> {
    let mut header = format!(
        "{{'descr': '<f8', 'fortran_order': False, 'shape': ({}, {WIDTH}), }}",
        rows.len()
    );
    let pad = (16 - ((10 + header.len() + 1) % 16)) % 16;
    header.extend(std::iter::repeat(' ').take(pad));
    header.push('\n');
    let mut out = b"\x93NUMPY\x01\x00".to_vec();
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend(header.as_bytes());
    for row in rows {
        for value in row {
            out.extend_from_slice(&value.to_le_bytes());
        }
    }
    out
}

fn text_spec() -> scm_core::EncoderSpec {
    serde_json::from_str(
        r#"{"schema_version":1,"name":"tiny","modality":"text","model_id":"scm/tiny","revision":"0123456789abcdef0123456789abcdef01234567","pooling":"mean","dim":2,"max_length":16,"dtype":"float32","preprocess":{"kind":"text","max_length":16},"backends":["ort"],"license":"apache-2.0","gated":false}"#,
    )
    .unwrap()
}

fn write_dataset_spec(dir: &Path, task: &str, modality: &str, column: &str) {
    fs::write(
        dir.join("dataset.json"),
        serde_json::json!({
            "schema_version": 1, "name": "sweep", "version": "v1",
            "task": {"type": task, "target": "label"},
            "modalities": {modality: column}, "created_at": "2026-01-01T00:00:00Z",
        })
        .to_string(),
    )
    .unwrap();
}

#[test]
fn sweep_uses_the_embed_cache_and_scores_accuracy() {
    let root = temp();
    let cache = root.join("cache");
    let data = root.join("data");
    fs::create_dir_all(&data).unwrap();
    write_dataset_spec(&data, "classification", "text", "text");
    let spec = text_spec();
    let fingerprint = spec.fingerprint().unwrap();
    let labels = ["a", "a", "b", "b"];
    let texts = ["a1", "a2", "b1", "b2"];
    let vectors: [[f32; 2]; 4] = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]];
    let owned: Vec<_> = texts
        .into_iter()
        .map(scm_core::content_hash_text)
        .zip(vectors)
        .collect();
    let hashes: Vec<_> = owned.iter().map(|(digest, _)| digest.clone()).collect();
    let mut items = ItemsTable {
        columns: vec![
            text_column("item_id", texts),
            text_column("content_sha256", hashes.clone()),
            text_column("text", texts),
            text_column("label", labels),
        ],
    };
    write_items(&data.join("items.parquet"), &items).unwrap();
    let refs: Vec<(&str, &[f32])> = owned
        .iter()
        .map(|(digest, vector)| (digest.as_str(), vector.as_slice()))
        .collect();
    let dir = cache.join(&fingerprint);
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("spec.json"), serde_json::to_string(&spec).unwrap()).unwrap();
    scm_cache::EmbeddingCache::open(&cache, &fingerprint)
        .unwrap()
        .put_many(
            &refs,
            &scm_cache::Put {
                backend: "test",
                backend_version: "0",
                created_at: "2026-11-12T00:00:00Z",
                shard_id: None,
            },
        )
        .unwrap();
    let out = root.join("out");
    let (code, stdout, stderr) = run_with(
        Some(&cache),
        &[
            "--json",
            "sweep",
            data.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
            "--folds",
            "2",
            "--max-trials",
            "1",
            "--time-budget",
            "30s",
        ],
    );
    assert_eq!(code, 0, "{stderr}{stdout}");
    let body = parse(&stdout);
    schema::validate(&contract("output.json"), &body).unwrap();
    assert_eq!(body["data"]["primary_metric"], "accuracy");
    assert_eq!(body["data"]["encoder_fingerprint"], fingerprint);
    assert_eq!(body["data"]["encoder"], "tiny");
    assert_eq!(body["data"]["rows"][0]["family"], "logreg");
    assert_artifact(&out.join("model"), "logreg", "tiny", "text");
    let manifest = parse(&fs::read_to_string(out.join("model/manifest.json")).unwrap());
    assert_eq!(manifest["encoders"][0]["fingerprint"], fingerprint);
    items.columns = vec![
        text_column("item_id", texts.into_iter().chain(["zz"])),
        text_column(
            "content_sha256",
            hashes.into_iter().chain(["ab".repeat(32)]),
        ),
        text_column("text", texts.into_iter().chain(["zz"])),
        text_column("label", labels.into_iter().chain(["a"])),
    ];
    let missing = root.join("missing");
    fs::create_dir_all(&missing).unwrap();
    write_dataset_spec(&missing, "classification", "text", "text");
    write_items(&missing.join("items.parquet"), &items).unwrap();
    let (code, stdout, _) = run_with(
        Some(&cache),
        &[
            "--json",
            "sweep",
            missing.to_str().unwrap(),
            "--out",
            root.join("out-miss").to_str().unwrap(),
            "--max-trials",
            "1",
        ],
    );
    assert_eq!(code, 5, "{stdout}");
    let envelope = parse(&stdout);
    schema::validate(&contract("error.json"), &envelope["error"]).unwrap();
    assert_eq!(envelope["error"]["code"], "INVALID_INPUT");
    assert!(
        envelope["error"]["message"]
            .as_str()
            .unwrap()
            .contains("cache miss")
    );
    let _ = fs::remove_dir_all(root);
}

#[test]
fn sweep_embeddings_file_is_rmse_and_bad_paths_use_the_error_contract() {
    let root = temp();
    let data = root.join("data");
    csv(&data, "x,y\n0,0.5\n1,1.5\n2,2.5\n3,3.5\n");
    let matrix = root.join("emb.npy");
    fs::write(
        &matrix,
        npy_f64(&[[0.0, 0.5], [1.0, 1.5], [2.0, 2.5], [3.0, 3.5]]),
    )
    .unwrap();
    let parquet = root.join("parquet");
    fs::create_dir(&parquet).unwrap();
    write_dataset_spec(&parquet, "regression", "tabular", "features");
    fs::write(parquet.join("excluded.txt"), "b\n").unwrap();
    write_items(
        &parquet.join("items.parquet"),
        &ItemsTable {
            columns: vec![
                text_column("item_id", ["a", "b", "c", "d", "e"]),
                text_column("content_sha256", (0..5).map(|id| format!("{id:064x}"))),
                text_column("features", ["{}"; 5]),
                Column {
                    name: "label".into(),
                    values: ColumnValues::Float(vec![0.5, 99.0, 1.5, 2.5, 3.5]),
                },
            ],
        },
    )
    .unwrap();
    let out = root.join("out");
    let (code, stdout, stderr) = run_with(
        None,
        &[
            "--json",
            "sweep",
            parquet.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
            "--folds",
            "2",
            "--max-trials",
            "1",
            "--time-budget",
            "30s",
            "--embeddings",
            matrix.to_str().unwrap(),
        ],
    );
    assert_eq!(code, 0, "{stderr}{stdout}");
    let body = parse(&stdout);
    assert_eq!(body["data"]["task"], "regression");
    assert_eq!(body["data"]["primary_metric"], "rmse");
    assert_eq!(body["data"]["modality"], "tabular");
    assert_artifact(&out.join("model"), "ridge", "precomputed", "tabular");
    let model = out.join("model");
    let (code, stdout, stderr) = run(&[
        "--json",
        "predict",
        "--model",
        model.to_str().unwrap(),
        "--embeddings",
        matrix.to_str().unwrap(),
    ]);
    assert_eq!(code, 0, "{stderr}{stdout}");
    let rows = &parse(&stdout)["data"]["rows"];
    for (row, target) in rows.as_array().unwrap().iter().zip([0.5, 1.5, 2.5, 3.5]) {
        assert!(
            (row["value"].as_f64().unwrap() - target).abs() < 0.75,
            "{row}"
        );
    }
    let missing = root.join("missing.npy");
    let (code, stdout, _) = run_with(
        None,
        &[
            "--json",
            "sweep",
            data.to_str().unwrap(),
            "--out",
            root.join("out2").to_str().unwrap(),
            "--embeddings",
            missing.to_str().unwrap(),
        ],
    );
    assert_eq!(code, 4, "{stdout}");
    let envelope = parse(&stdout);
    schema::validate(&contract("error.json"), &envelope["error"]).unwrap();
    assert_eq!(envelope["error"]["code"], "NOT_FOUND");
    fs::write(&matrix, npy_f64(&[[0.0, 1.0]])).unwrap();
    let (code, stdout, _) = run_with(
        None,
        &[
            "--json",
            "sweep",
            data.to_str().unwrap(),
            "--out",
            root.join("out3").to_str().unwrap(),
            "--embeddings",
            matrix.to_str().unwrap(),
        ],
    );
    assert_eq!(code, 5, "{stdout}");
    assert_eq!(parse(&stdout)["error"]["code"], "INVALID_INPUT");
    let _ = fs::remove_dir_all(root);
}

fn checked(args: &[&str]) -> Value {
    let (code, stdout, stderr) = run(args);
    assert_eq!(code, 0, "{stderr}{stdout}");
    parse(&stdout)["data"].clone()
}

#[test]
fn embedding_sweep_uses_twenty_training_labels_and_generalizes_to_holdout() {
    use std::fmt::Write;
    let tmp = tempfile::tempdir().unwrap();
    let path = |name| tmp.path().join(name);
    let mut items = String::new();
    let mut embeddings = Vec::new();
    // Two noisy clusters with a distributed signal. Fixed-width IDs preserve matrix order.
    for i in 0..100 {
        let positive = i % 2 == 0;
        let item = serde_json::json!({
            "id": format!("{i:03}"), "text": format!("item {i}"),
            "label": if positive { "a" } else { "b" }, "split": if i < 20 { "train" } else { "test" }
        });
        writeln!(items, "{item}").unwrap();
        let mut noise: [f64; 128] = std::array::from_fn(|j| j as f64 / 64.0 - 1.0);
        scm_core::random::SplitMix64::new(i).shuffle(&mut noise);
        for (j, x) in noise.iter_mut().enumerate() {
            *x += if positive == (j % 2 == 0) {
                0.35
            } else {
                -0.35
            };
        }
        embeddings.push(noise);
    }
    let source = path("items.jsonl");
    fs::write(&source, items).unwrap();
    let data = path("dataset");
    let dir = data.to_str().unwrap();
    checked(&[
        "--json",
        "dataset",
        "import",
        source.to_str().unwrap(),
        "--out",
        dir,
        "--split-column",
        "split",
    ]);
    checked(&[
        "--json",
        "dataset",
        "split",
        dir,
        "--strategy",
        "stratified",
    ]);
    let matrix = path("vectors.npy");
    fs::write(&matrix, npy_f64(&embeddings)).unwrap();
    let out = path("out");
    let board = checked(&[
        "--json",
        "sweep",
        dir,
        "--out",
        out.to_str().unwrap(),
        "--embeddings",
        matrix.to_str().unwrap(),
        "--split",
        "cv",
    ]);
    let trials: Vec<_> = fs::read_to_string(out.join("sweep/trials.jsonl"))
        .unwrap()
        .lines()
        .map(parse)
        .collect();
    let families: Vec<_> = trials
        .iter()
        .map(|t| t["config"]["family"].as_str().unwrap())
        .collect();
    assert_eq!(families, ["logreg", "ridge", "knn", "prototype", "svc"]);
    let winner = trials
        .iter()
        .find(|trial| trial["trial_id"] == board["best_trial_id"])
        .unwrap();
    let manifest = parse(&fs::read_to_string(out.join("model/manifest.json")).unwrap());
    assert_eq!(manifest["head"]["family"], winner["config"]["family"]);
    let summary = parse(&fs::read_to_string(out.join("sweep/sweep.json")).unwrap());
    assert_eq!(summary["dataset"]["n_train"], 20);
    assert!(
        winner["holdout_metrics"]["accuracy"].as_f64().unwrap() >= 0.95,
        "{winner}"
    );
}
