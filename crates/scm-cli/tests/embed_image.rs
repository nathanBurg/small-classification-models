//! Image dataset embedding through the CLI and shared cache.

#![cfg(all(feature = "ort", not(windows)))]

#[path = "support/items.rs"]
mod items;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use items::text_column;
use scm_core::content_hash_bytes;
use serde_json::{Value, json};

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn dataset<const N: usize>(dir: &Path, source: &str, rows: [(&str, &str, &str); N]) {
    fs::write(
        dir.join("dataset.json"),
        json!({
            "schema_version": 1, "name": "toy", "version": "v1",
            "task": {"type": "classification", "target": "label"},
            "modalities": {"image": "image_path"},
            "source": {"kind": "local", "uri": source},
            "created_at": "2026-01-01T00:00:00Z"
        })
        .to_string(),
    )
    .unwrap();
    let table = scm_data::ItemsTable {
        columns: vec![
            text_column("item_id", rows.map(|(id, _, _)| id)),
            text_column("content_sha256", rows.map(|(_, digest, _)| digest)),
            text_column("image_path", rows.map(|(_, _, path)| path)),
            text_column("label", ["class"; N]),
        ],
    };
    scm_data::write_items(&dir.join("items.parquet"), &table).unwrap();
}

fn run(dir: &Path, model: &Path, registry: &Path, name: &str, code: i32) -> Value {
    let output = Command::new(env!("CARGO_BIN_EXE_scm"))
        .args(["--json", "embed"])
        .arg(dir)
        .args(["--encoder", name, "--model-dir"])
        .arg(model)
        .arg("--registry")
        .arg(registry)
        .arg("--cache")
        .arg(dir.join("cache"))
        .args(["--batch-size", "2"])
        .output()
        .unwrap();
    assert_eq!(
        output.status.code(),
        Some(code),
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

fn cached(dir: &Path, body: &Value, keys: &[&str]) -> Vec<Option<Vec<f32>>> {
    let fingerprint = body["encoder_fingerprint"].as_str().unwrap();
    assert!(
        dir.join("cache")
            .join(fingerprint)
            .join("spec.json")
            .is_file()
    );
    scm_cache::EmbeddingCache::open(&dir.join("cache"), fingerprint)
        .unwrap()
        .get_many(keys)
        .unwrap()
}

fn copy_image(source: &Path, dest: &Path, name: &str) -> String {
    let raw = fs::read(source.join(name)).unwrap();
    fs::write(dest.join(name), &raw).unwrap();
    content_hash_bytes(&raw)
}

#[test]
fn tiny_image_cache_hits_exclusions_and_item_errors() {
    let scratch = tempfile::tempdir().unwrap();
    let dir = scratch.path();
    let content = dir.join("image content");
    fs::create_dir(&content).unwrap();
    let encoded = content.display().to_string().replace(' ', "%20");
    let source = format!("file://{encoded}");

    let registry_path = dir.join("encoders.json");
    let specs = scm_encoders::load_registry(&repo().join("contracts/encoders.json")).unwrap();
    let mut spec = scm_encoders::lookup_encoder(&specs, "dinov2-small")
        .unwrap()
        .clone();
    spec.name = "tiny-image".into();
    spec.dim = 3;
    fs::write(&registry_path, json!({"encoders": [spec]}).to_string()).unwrap();
    let model = repo().join("crates/scm-encoders/tests/fixtures");
    let images = model.join("image");
    let left = copy_image(&images, &content, "one.png");
    let right = copy_image(&images, &content, "gray.png");
    let excluded = copy_image(&images, &content, "color.jpg");
    let padded = format!(" {} ", left.to_ascii_uppercase());
    let rows = [
        ("a", padded.as_str(), "one.png"),
        ("c", right.as_str(), "gray.png"),
        ("excluded", excluded.as_str(), "color.jpg"),
    ];
    fs::write(dir.join("excluded.txt"), "excluded\n").unwrap();
    let embed = |code| run(dir, &model, &registry_path, "tiny-image", code);
    let failures = [
        (
            "bad-decode",
            "bad.png",
            "unsupported image format (expected PNG or JPEG)",
        ),
        ("missing", "missing.png", "unreadable image missing.png"),
        ("wrong", "one.png", "content_sha256 does not match"),
        ("z-traversal", "../outside.png", "escapes the content root"),
    ];
    fs::write(content.join("bad.png"), failures[0].0).unwrap();
    let hashes = failures.map(|(id, _, _)| content_hash_bytes(id.as_bytes()));
    let [decode, missing, wrong, traversal] =
        [0, 1, 2, 3].map(|i| (failures[i].0, hashes[i].as_str(), failures[i].1));
    dataset(
        dir,
        &source,
        [rows[0], decode, rows[1], rows[2], missing, wrong, traversal],
    );
    let error = &embed(7)["error"];
    assert_eq!(error["code"], "TRAIN_FAILED");
    let (first_id, _, first_message) = failures[0];
    assert_eq!(
        error["message"],
        format!("embed failed for 4 items ({first_id}: {first_message})")
    );
    let body = &error["details"];
    assert_eq!(body["modality"], "image");
    assert_eq!(body["n_items"], 6);
    assert_eq!(body["n_embedded"], 2);
    assert_eq!(body["n_skipped"], 0);
    let errors = body["errors"].as_array().unwrap();
    assert_eq!(errors.len(), failures.len());
    for ((row, (id, _, message)), digest) in errors.iter().zip(failures).zip(hashes) {
        assert_eq!(row["item_id"], id);
        assert_eq!(row["content_sha256"], digest);
        assert!(row["message"].as_str().unwrap().contains(message), "{row}");
    }
    let keys = [left.as_str(), right.as_str(), excluded.as_str()];
    let vectors = cached(dir, body, &keys);
    for vector in &vectors[..2] {
        let vector = vector.as_ref().unwrap();
        assert_eq!(vector.len(), 3);
        assert!(vector.iter().all(|value| value.is_finite()));
    }
    assert_ne!(vectors[0], vectors[1]);
    assert_eq!(vectors[2], None);

    dataset(dir, &source, rows);
    fs::rename(dir.join("cache"), dir.join("old-cache")).unwrap();
    let fresh = embed(0);
    assert_eq!(cached(dir, &fresh["data"], &keys), vectors);

    // Hits still work when the source files are gone.
    fs::remove_dir_all(content).unwrap();
    let hit = embed(0);
    assert_eq!(hit["data"]["n_embedded"], 0);
    assert_eq!(hit["data"]["n_skipped"], 2);
    assert_eq!(cached(dir, &hit["data"], &keys), vectors);
}

#[test]
fn dinov2_small_matches_python_golden_embeddings() {
    let Some(model) = std::env::var_os("SCM_DINOV2_SMALL_DIR").filter(|dir| !dir.is_empty()) else {
        eprintln!("SKIP dinov2-small CLI golden test: SCM_DINOV2_SMALL_DIR is unset");
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    let golden = repo().join("tests/golden/encoders/dinov2-small");
    let names = ["edge-gray.png", "edge-tiny.png"];
    let keys = names.map(|name| copy_image(&golden.join("raw"), dir.path(), name));
    dataset(
        dir.path(),
        dir.path().to_str().unwrap(),
        [
            (names[0], &keys[0], names[0]),
            (names[1], &keys[1], names[1]),
        ],
    );
    let output = run(
        dir.path(),
        Path::new(&model),
        &repo().join("contracts/encoders.json"),
        "dinov2-small",
        0,
    );
    assert_eq!(output["data"]["n_embedded"], 2);
    let vectors = cached(
        dir.path(),
        &output["data"],
        &keys.each_ref().map(String::as_str),
    );
    for (name, vector) in names.into_iter().zip(vectors) {
        let vector = vector.unwrap();
        let stem = name.strip_suffix(".png").unwrap();
        let bytes = fs::read(
            golden
                .join("embeddings")
                .join(format!("{stem}.safetensors")),
        )
        .unwrap();
        let tensors = safetensors::SafeTensors::deserialize(&bytes).unwrap();
        let pooler = tensors.tensor("pooler").unwrap();
        assert_eq!(pooler.shape(), &[384]);
        assert_eq!(vector.len(), 384);
        let (mut dot, mut a2, mut b2) = (0., 0., 0.);
        for (value, expected) in vector.into_iter().zip(pooler.data().chunks_exact(4)) {
            let a = f64::from(value);
            let b = f64::from(f32::from_le_bytes(expected.try_into().unwrap()));
            assert!(a.is_finite());
            dot += a * b;
            a2 += a * a;
            b2 += b * b;
        }
        let cosine = dot / (a2 * b2).sqrt();
        assert!(cosine >= 0.9999, "{name}: cosine {cosine}");
    }
}
