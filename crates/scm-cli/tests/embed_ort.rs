//! Text `scm embed` with the tiny ONNX fixture.

#![cfg(not(windows))]

#[path = "support/items.rs"]
mod items;

use items::text_column;
use scm_data::{ItemsTable, write_items};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use scm_core::content_hash_text;
use serde_json::Value;

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../scm-encoders/tests/fixtures")
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "scm-embed-{name}-{}-{}",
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

fn dataset(dir: &Path, modalities: &str, items: Option<&ItemsTable>) -> PathBuf {
    let path = dir.join("dataset");
    fs::create_dir_all(&path).unwrap();
    fs::write(
        path.join("dataset.json"),
        format!(
            r#"{{"schema_version":1,"name":"toy","version":"v1","task":{{"type":"classification","target":"label"}},"modalities":{modalities},"created_at":"2026-01-01T00:00:00Z"}}"#
        ),
    )
    .unwrap();
    if let Some(table) = items {
        write_items(&path.join("items.parquet"), table).unwrap();
    }
    path
}

fn run(args: &[&str]) -> (i32, String, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_scm"))
        .args(args)
        .output()
        .unwrap();
    (
        output.status.code().unwrap_or(1),
        String::from_utf8(output.stdout).unwrap(),
        String::from_utf8(output.stderr).unwrap(),
    )
}

fn text_table<const N: usize>(ids: [&str; N], hashes: [&str; N], texts: [&str; N]) -> ItemsTable {
    ItemsTable {
        columns: vec![
            text_column("item_id", ids),
            text_column("content_sha256", hashes),
            text_column("text", texts),
            text_column("label", ["class"; N]),
        ],
    }
}

fn text_items() -> (ItemsTable, String, String) {
    let hello_world = content_hash_text("hello world");
    let hello = content_hash_text("hello");
    let table = text_table(["a", "b"], [&hello_world, &hello], ["hello world", "hello"]);
    (table, hello_world, hello)
}

#[test]
fn text_embed_writes_content_sha256_keys() {
    let root = scratch("text");
    let registry = tiny_registry(&root);
    let (items, left, right) = text_items();
    let data = dataset(&root, r#"{"text":"text"}"#, Some(&items));
    let cache = root.join("cache");
    let model = fixtures();
    let registry = registry.display().to_string();
    let data = data.display().to_string();
    let cache_s = cache.display().to_string();
    let model_s = model.display().to_string();
    let (code, stdout, stderr) = run(&[
        "embed",
        &data,
        "--encoder",
        "tiny",
        "--registry",
        &registry,
        "--model-dir",
        &model_s,
        "--cache",
        &cache_s,
        "--batch-size",
        "1",
    ]);
    assert_eq!(code, 0, "{stderr}{stdout}");
    let envelope: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(envelope["success"], true);
    let body = &envelope["data"];
    assert_eq!(body["n_items"], 2);
    assert_eq!(body["n_embedded"], 2);
    assert_eq!(body["n_skipped"], 0);
    assert_eq!(body["n_failed"], 0);
    let rate = body["items_per_second"].as_f64().unwrap();
    assert!(rate.is_finite() && rate > 0.0, "{rate}");
    assert_eq!(body["dim"], 2);
    assert_eq!(body["device"], "auto");
    assert_eq!(body["modality"], "text");
    assert_eq!(body["task"], "classification");
    assert_eq!(body["task_auto"], false);
    let shown = fs::canonicalize(&data).unwrap().display().to_string();
    assert_eq!(body["dataset_dir"], shown);
    let cache_shown = fs::canonicalize(&cache).unwrap().display().to_string();
    assert_eq!(body["cache_root"], cache_shown);
    let fingerprint = body["encoder_fingerprint"].as_str().unwrap();
    let stored = scm_cache::EmbeddingCache::open(&cache, fingerprint)
        .unwrap()
        .get_many(&[&left, &right])
        .unwrap();
    let expected: Value =
        serde_json::from_str(&fs::read_to_string(fixtures().join("expected.json")).unwrap())
            .unwrap();
    for (got, want) in stored.iter().zip(expected["mean"].as_array().unwrap()) {
        let got = got.as_ref().unwrap();
        let want = want.as_array().unwrap();
        assert_eq!(got.len(), 2);
        for (value, expect) in got.iter().zip(want) {
            assert!((f64::from(*value) - expect.as_f64().unwrap()).abs() < 1e-5);
        }
    }

    let (code, stdout, stderr) = run(&[
        "embed",
        &data,
        "--encoder",
        "tiny",
        "--registry",
        &registry,
        "--model-dir",
        &model_s,
        "--cache",
        &cache_s,
    ]);
    assert_eq!(code, 0, "{stderr}{stdout}");
    let again: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(again["data"]["n_embedded"], 0);
    assert_eq!(again["data"]["n_skipped"], 2);
}

#[test]
fn unsupported_modalities_and_legacy_json_are_rejected() {
    let root = scratch("gaps");
    let contracts = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../contracts/encoders.json");
    let data = dataset(&root, r#"{"image":"path"}"#, None);
    let data_s = data.display().to_string();
    let registry = contracts.display().to_string();
    for (encoder, exit, kind, needle) in [
        ("clap-htsat", 6, "NOT_IMPLEMENTED", "audio"),
        ("tabular-passthrough", 5, "INVALID_INPUT", "tabular"),
        ("fusion", 7, "TRAIN_FAILED", "fusion components"),
    ] {
        let (code, stdout, _) = run(&[
            "--json",
            "embed",
            &data_s,
            "--encoder",
            encoder,
            "--registry",
            &registry,
        ]);
        assert_eq!(code, exit, "{encoder}: {stdout}");
        let err: Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(err["error"]["code"], kind);
        assert!(
            err["error"]["message"].as_str().unwrap().contains(needle),
            "{encoder}: {err}"
        );
    }

    let text = dataset(&root.join("legacy-root"), r#"{"text":"text"}"#, None);
    fs::write(text.join("items.json"), "[]").unwrap();
    let registry = tiny_registry(&root);
    let (code, stdout, _) = run(&[
        "--json",
        "embed",
        &text.display().to_string(),
        "--encoder",
        "tiny",
        "--registry",
        &registry.display().to_string(),
    ]);
    assert_eq!(code, 5, "{stdout}");
    let err: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(err["error"]["code"], "INVALID_INPUT");
    assert_eq!(
        err["error"]["message"],
        "items.json is the old dataset format"
    );
    assert_eq!(err["error"]["hint"], "Re-run scm dataset import");
}

#[test]
fn non_text_dataset_is_not_implemented_for_default_and_named_encoder() {
    let root = scratch("image-dataset");
    let contracts = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../contracts/encoders.json");
    let data = dataset(&root, r#"{"image":"path"}"#, None);
    let data_s = data.display().to_string();
    let registry = contracts.display().to_string();
    let (code, stdout, _) = run(&[
        "--json",
        "embed",
        data_s.as_str(),
        "--registry",
        registry.as_str(),
    ]);
    assert_eq!(code, 6, "{stdout}");
    let err: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(err["error"]["code"], "NOT_IMPLEMENTED");
    assert!(
        err["error"]["message"]
            .as_str()
            .unwrap()
            .contains("non-text"),
        "{stdout}"
    );

    let text = dataset(&root.join("text"), r#"{"text":"text"}"#, None);
    let (code, stdout, _) = run(&[
        "--json",
        "embed",
        text.to_str().unwrap(),
        "--encoder",
        "dinov2-small",
        "--registry",
        registry.as_str(),
    ]);
    assert_eq!(code, 6, "{stdout}");
    let err: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(err["error"]["code"], "NOT_IMPLEMENTED");
    assert!(
        err["error"]["message"].as_str().unwrap().contains("image"),
        "{stdout}"
    );
}

#[test]
fn corrupt_onnx_is_train_failed() {
    let root = scratch("bad-onnx");
    let registry = tiny_registry(&root);
    let (items, _, _) = text_items();
    let data = dataset(&root, r#"{"text":"text"}"#, Some(&items));
    let model = root.join("model");
    fs::create_dir_all(&model).unwrap();
    fs::copy(
        fixtures().join("tokenizer.json"),
        model.join("tokenizer.json"),
    )
    .unwrap();
    fs::write(model.join("tiny.onnx"), b"not-an-onnx").unwrap();
    let (code, stdout, _) = run(&[
        "--json",
        "embed",
        &data.display().to_string(),
        "--encoder",
        "tiny",
        "--registry",
        &registry.display().to_string(),
        "--model-dir",
        &model.display().to_string(),
        "--cache",
        &root.join("cache").display().to_string(),
    ]);
    assert_eq!(code, 7, "{stdout}");
    let err: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(err["error"]["code"], "TRAIN_FAILED");
}

#[test]
fn hash_mismatch_is_invalid_input() {
    let root = scratch("hash");
    let registry = tiny_registry(&root);
    let data = dataset(
        &root,
        r#"{"text":"text"}"#,
        Some(&text_table(["a"], [&"a".repeat(64)], ["hello"])),
    );
    let (code, stdout, _) = run(&[
        "--json",
        "embed",
        &data.display().to_string(),
        "--encoder",
        "tiny",
        "--registry",
        &registry.display().to_string(),
    ]);
    assert_eq!(code, 5, "{stdout}");
    let err: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(err["error"]["code"], "INVALID_INPUT");
    assert!(stdout.contains("does not match"), "{stdout}");
}

fn within_tolerance(left: &[f32], right: &[f32]) -> bool {
    assert_eq!(left.len(), right.len());
    let (mut dot, mut left_sq, mut right_sq, mut max_abs) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for (a, b) in left.iter().zip(right) {
        let a = f64::from(*a);
        let b = f64::from(*b);
        max_abs = max_abs.max((a - b).abs());
        dot += a * b;
        left_sq += a * a;
        right_sq += b * b;
    }
    let cosine = dot / (left_sq * right_sq).sqrt();
    cosine >= 0.9999 && max_abs <= 1e-4
}

fn mixed_rows() -> (ItemsTable, Vec<String>) {
    let texts = [
        "hi",
        "hello world",
        "one two three four five six seven eight nine ten eleven twelve",
        "short",
        "alpha beta gamma delta epsilon zeta eta theta iota kappa",
        "x",
        "a longer row with several tokens in the middle of the batch",
        "yo",
    ];
    let hashes: Vec<String> = texts.iter().copied().map(content_hash_text).collect();
    let table = ItemsTable {
        columns: vec![
            text_column("item_id", ["a", "b", "c", "d", "e", "f", "g", "h"]),
            text_column("content_sha256", hashes.iter().map(String::as_str)),
            text_column("text", texts),
            text_column("label", ["class"; 8]),
        ],
    };
    (table, hashes)
}

fn cached_rows(cache: &Path, fingerprint: &str, keys: &[String]) -> Vec<Vec<f32>> {
    let refs: Vec<&str> = keys.iter().map(String::as_str).collect();
    scm_cache::EmbeddingCache::open(cache, fingerprint)
        .unwrap()
        .get_many(&refs)
        .unwrap()
        .into_iter()
        .map(|row| row.expect("cache key"))
        .collect()
}

fn embed_mixed(label: &str, extra: &[&str]) -> (Value, Vec<Vec<f32>>) {
    let root = scratch(label);
    let registry = tiny_registry(&root);
    let (items, hashes) = mixed_rows();
    let data = dataset(&root, r#"{"text":"text"}"#, Some(&items));
    let cache = root.join("cache");
    let mut args = vec![
        "embed".to_string(),
        data.display().to_string(),
        "--encoder".into(),
        "tiny".into(),
        "--registry".into(),
        registry.display().to_string(),
        "--model-dir".into(),
        fixtures().display().to_string(),
        "--cache".into(),
        cache.display().to_string(),
    ];
    args.extend(extra.iter().copied().map(str::to_string));
    let refs: Vec<&str> = args.iter().map(String::as_str).collect();
    let started = std::time::Instant::now();
    let (code, stdout, stderr) = run(&refs);
    let elapsed = started.elapsed();
    assert_eq!(code, 0, "{stderr}{stdout}");
    let body: Value = serde_json::from_str(&stdout).unwrap();
    let data = body["data"].clone();
    let n = data["n_items"].as_u64().unwrap() as f64;
    let ms = elapsed.as_secs_f64() * 1000.0 / n;
    let rate = data["items_per_second"].as_f64().unwrap();
    assert!(rate.is_finite() && rate > 0.0, "{rate}");
    println!("mixed-length ms/item={ms:.4} items={n:.0} items_per_second={rate:.4} args={extra:?}");
    let fingerprint = data["encoder_fingerprint"].as_str().unwrap();
    let rows = cached_rows(&cache, fingerprint, &hashes);
    (data, rows)
}

#[test]
fn threads_and_length_order_stay_within_tolerance() {
    let (_, one) = embed_mixed("mix-t1", &["--threads", "1", "--batch-size", "8"]);
    let (_, four) = embed_mixed("mix-t4", &["--threads", "4", "--batch-size", "8"]);
    let (_, single) = embed_mixed("mix-b1", &["--threads", "1", "--batch-size", "1"]);
    let (_, sorted) = embed_mixed("mix-default", &["--batch-size", "8"]);
    for (label, rows) in [
        ("threads-4", &four),
        ("batch-1", &single),
        ("default", &sorted),
    ] {
        for (index, (left, right)) in one.iter().zip(rows).enumerate() {
            assert!(
                within_tolerance(left, right),
                "{label} row {index} left={left:?} right={right:?}"
            );
        }
    }
}
