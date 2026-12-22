//! Text `scm evaluate` with the tiny ONNX fixture. No network.

#![cfg(not(windows))]

#[path = "support/items.rs"]
mod items;

use items::text_column;
use scm_core::content_hash_text;
use scm_data::{ItemsTable, write_items};
use serde_json::{Value, json};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../scm-encoders/tests/fixtures")
}

fn scratch() -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "scm-eval-text-{}-{}",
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

fn tiny_registry(dir: &Path) -> PathBuf {
    let path = dir.join("encoders.json");
    fs::write(
        &path,
        r#"{"encoders":[{"schema_version":1,"name":"tiny","modality":"text","model_id":"scm/tiny","revision":"0123456789abcdef0123456789abcdef01234567","pooling":"mean","dim":2,"max_length":16,"dtype":"float32","preprocess":{"kind":"text","max_length":16},"backends":["ort"],"license":"apache-2.0","gated":false}]}"#,
    )
    .unwrap();
    path
}

fn dataset(dir: &Path) -> (PathBuf, Vec<String>, Vec<String>) {
    let path = dir.join("dataset");
    fs::create_dir_all(&path).unwrap();
    fs::write(
        path.join("dataset.json"),
        r#"{"schema_version":1,"name":"toy","version":"v1","task":{"type":"classification","target":"label"},"modalities":{"text":"text"},"created_at":"2026-01-01T00:00:00Z"}"#,
    )
    .unwrap();
    let texts = ["alpha one", "alpha two", "beta one", "beta two"];
    let labels = ["a", "a", "b", "b"];
    let hashes: Vec<String> = texts.iter().copied().map(content_hash_text).collect();
    write_items(
        &path.join("items.parquet"),
        &ItemsTable {
            columns: vec![
                text_column("item_id", ["a", "b", "c", "d"]),
                text_column("content_sha256", hashes.iter().cloned()),
                text_column("text", texts),
                text_column("label", labels),
            ],
        },
    )
    .unwrap();
    (
        path,
        hashes,
        labels.into_iter().map(str::to_string).collect(),
    )
}

fn run(cache: Option<&Path>, args: &[&str]) -> (i32, String, String) {
    let mut command = Command::new(env!("CARGO_BIN_EXE_scm"));
    command.args(args);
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

fn parse(text: &str) -> Value {
    serde_json::from_str(text).unwrap()
}

fn scores(body: &Value) -> Value {
    json!({
        "metrics": body["metrics"],
        "per_class": body["per_class"],
        "confusion_matrix": body["confusion_matrix"],
    })
}

fn fresh(message: &str) {
    let lower = message.to_ascii_lowercase();
    assert!(!lower.contains("python"), "{message}");
    assert!(!lower.contains("not available in rust"), "{message}");
}

fn embeddings_csv(
    dir: &Path,
    cache: &Path,
    fingerprint: &str,
    hashes: &[String],
    labels: &[String],
) {
    fs::create_dir_all(dir).unwrap();
    let keys: Vec<&str> = hashes.iter().map(String::as_str).collect();
    let stored = scm_cache::EmbeddingCache::open(cache, fingerprint)
        .unwrap()
        .get_many(&keys)
        .unwrap();
    let mut lines = vec!["f0,f1,label".to_string()];
    for (row, label) in stored.iter().zip(labels) {
        let cells = row
            .as_ref()
            .unwrap()
            .iter()
            .map(|value| serde_json::to_string(&f64::from(*value)).unwrap())
            .collect::<Vec<_>>()
            .join(",");
        lines.push(format!("{cells},{label}"));
    }
    fs::write(dir.join("data.csv"), lines.join("\n") + "\n").unwrap();
}

fn evaluate(model: &str, data: &str, extra: &[&str]) -> Value {
    let mut args = vec!["--json", "evaluate", model, data];
    args.extend(extra);
    let (code, stdout, stderr) = run(None, &args);
    assert_eq!(code, 0, "{stderr}{stdout}");
    parse(&stdout)["data"].clone()
}

#[test]
fn evaluate_text_matches_cached_embeddings_with_and_without_latency() {
    let root = scratch();
    let registry = tiny_registry(&root);
    let (data, hashes, labels) = dataset(&root);
    let cache = root.join("cache");
    let onnx = fixtures().display().to_string();
    let registry_s = registry.display().to_string();
    let data_s = data.display().to_string();
    let cache_s = cache.display().to_string();
    let (code, stdout, stderr) = run(
        None,
        &[
            "embed",
            &data_s,
            "--encoder",
            "tiny",
            "--registry",
            &registry_s,
            "--model-dir",
            &onnx,
            "--cache",
            &cache_s,
        ],
    );
    assert_eq!(code, 0, "{stderr}{stdout}");
    let out = root.join("out");
    let (code, stdout, stderr) = run(
        Some(&cache),
        &[
            "--json",
            "sweep",
            &data_s,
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
    let model = out.join("model");
    let model_s = model.display().to_string();
    let manifest = parse(&fs::read_to_string(model.join("manifest.json")).unwrap());
    assert_eq!(manifest["inference"]["input_modality"], "text");
    let fingerprint = manifest["encoders"][0]["fingerprint"]
        .as_str()
        .unwrap()
        .to_string();

    let cached = evaluate(&model_s, &data_s, &["--cache", &cache_s]);
    assert_eq!(cached["n_rows"], 4);
    assert_eq!(cached["n_embedded"], 0);
    assert_eq!(cached["n_skipped"], 4);
    assert!(cached["metrics"]["accuracy"].is_number());

    let cold = root.join("cold");
    let cold_s = cold.display().to_string();
    let encoded = evaluate(
        &model_s,
        &data_s,
        &[
            "--cache",
            &cold_s,
            "--registry",
            &registry_s,
            "--model-dir",
            &onnx,
        ],
    );
    assert_eq!(encoded["n_embedded"], 4);
    assert_eq!(encoded["n_skipped"], 0);
    assert_eq!(scores(&encoded), scores(&cached));

    let matrix = root.join("embeddings");
    embeddings_csv(&matrix, &cold, &fingerprint, &hashes, &labels);
    assert_eq!(
        scores(&evaluate(&model_s, matrix.to_str().unwrap(), &[])),
        scores(&cached)
    );

    let timed = evaluate(
        &model_s,
        &data_s,
        &["--cache", &cache_s, "--model-dir", &onnx, "--latency"],
    );
    assert_eq!(scores(&timed), scores(&cached));
    let row = &timed["latency"][0];
    assert_eq!(row["threads"], 1);
    assert_eq!(row["hardware_profile"], "local");
    for key in [
        "encoder_ms_p50",
        "encoder_ms_p95",
        "head_ms_p50",
        "head_ms_p95",
    ] {
        let value = row[key].as_f64().unwrap();
        assert!(value.is_finite() && value >= 0.0, "{key}={value}");
    }

    let empty = root.join("empty-cache");
    let (code, stdout, _) = run(
        None,
        &[
            "--json",
            "evaluate",
            &model_s,
            &data_s,
            "--cache",
            empty.to_str().unwrap(),
            "--registry",
            &registry_s,
        ],
    );
    assert_eq!(code, 5, "{stdout}");
    let missing = parse(&stdout);
    let message = missing["error"]["message"].as_str().unwrap();
    assert!(message.contains("--model-dir"), "{message}");
    fresh(message);

    let empty_dir = root.join("empty");
    fs::create_dir_all(&empty_dir).unwrap();
    let (code, stdout, _) = run(
        None,
        &["--json", "evaluate", &model_s, empty_dir.to_str().unwrap()],
    );
    assert_eq!(code, 6, "{stdout}");
    let err = parse(&stdout);
    assert_eq!(
        err["error"]["message"],
        "raw text scoring needs an imported text dataset"
    );
    fresh(err["error"]["message"].as_str().unwrap());

    fs::write(data.join("excluded.txt"), "d\n").unwrap();
    let held_out = evaluate(&model_s, &data_s, &["--cache", &cache_s]);
    assert_eq!(held_out["n_rows"], 3);
    assert_ne!(held_out["n_rows"], cached["n_rows"]);
    let _ = fs::remove_dir_all(root);
}
