#![cfg(scm_ort_backend)]

use std::{
    env, fs,
    path::{Path, PathBuf},
};

use ndarray::Array2;
use scm_encoders::{load_encoder, load_registry, load_text_encoder, lookup_encoder};
use serde_json::{Value, json};

fn check_tokens(actual: &Array2<i64>, expected: Value, pad: i64, encoder: &str, tensor: &str) {
    let rows: Vec<Vec<i64>> = serde_json::from_value(expected).unwrap();
    let width = rows.iter().map(Vec::len).max().unwrap();
    assert_eq!(actual.dim(), (rows.len(), width), "{encoder} {tensor}");
    for (index, mut expected) in rows.into_iter().enumerate() {
        expected.resize(width, pad);
        assert_eq!(
            actual.row(index).as_slice().unwrap(),
            expected,
            "{encoder} {tensor} differs at text {index}"
        );
    }
}

fn check_g4(name: &str, model_env: &str) {
    let Some(model_dir) = env::var_os(model_env)
        .filter(|dir| !dir.is_empty())
        .map(PathBuf::from)
    else {
        eprintln!("SKIP {name} G4: {model_env} is unset");
        return;
    };

    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let registry = load_registry(&repo.join("contracts/encoders.json")).unwrap();
    let spec = lookup_encoder(&registry, name).unwrap();
    let root = repo.join("tests/golden/encoders").join(name);
    let read_json = |file| {
        let path = root.join(file);
        let bytes = fs::read(&path).unwrap_or_else(|err| panic!("{}: {err}", path.display()));
        serde_json::from_slice::<Value>(&bytes).unwrap()
    };

    let texts: Vec<String> = serde_json::from_value(read_json("golden_set.json")["texts"].take())
        .expect("golden_set.json must contain texts");
    assert!(!texts.is_empty());
    let manifest = read_json("golden_manifest.json");
    let dim = spec.dim as usize;
    assert_eq!(manifest["encoder"], name);
    assert_eq!(manifest["model_id"], spec.model_id);
    assert_eq!(manifest["revision"], spec.revision);
    assert_eq!(manifest["shape"], json!([texts.len(), dim]));

    let mut encoder = load_encoder(spec, &model_dir).unwrap();
    let (ids, mask) = encoder.token_ids(&texts).unwrap();
    let mut tokens = read_json("tokens.json");
    let pad = manifest["pad_token_id"].as_i64().unwrap();
    check_tokens(&ids, tokens["input_ids"].take(), pad, name, "input_ids");
    check_tokens(
        &mask,
        tokens["attention_mask"].take(),
        0,
        name,
        "attention_mask",
    );

    let actual = encoder.embed_batch(&texts).unwrap();
    assert_eq!(actual.dim(), (texts.len(), dim));
    let reference = fs::read(root.join("embeddings.bin")).unwrap();
    assert_eq!(reference.len(), texts.len() * dim * 4);

    let (mut max_abs, mut min_cosine) = (0.0_f64, 1.0_f64);
    for (index, (actual, reference)) in actual
        .rows()
        .into_iter()
        .zip(reference.chunks_exact(dim * 4))
        .enumerate()
    {
        let (mut dot, mut a2, mut b2) = (0.0, 0.0, 0.0);
        for (&a, bytes) in actual.iter().zip(reference.chunks_exact(4)) {
            let a = f64::from(a);
            let b = f64::from(f32::from_le_bytes(bytes.try_into().unwrap()));
            assert!(
                a.is_finite() && b.is_finite(),
                "{name} nonfinite embedding at text {index}"
            );
            max_abs = max_abs.max((a - b).abs());
            dot += a * b;
            a2 += a * a;
            b2 += b * b;
        }
        assert!(
            a2 > 0.0 && b2 > 0.0,
            "{name} zero embedding at text {index}"
        );
        min_cosine = min_cosine.min(dot / (a2 * b2).sqrt());
    }
    let report = format!("{name} G4 max-abs={max_abs:.9e}, min cosine={min_cosine:.12}");
    println!("{report}");
    assert!(min_cosine >= 0.9999 && max_abs <= 1e-4, "{report}");
}

#[test]
fn minilm_l6_g4() {
    check_g4("minilm-l6", "SCM_MINILM_L6_DIR");
}

#[test]
fn e5_small_v2_g4() {
    check_g4("e5-small-v2", "SCM_E5_SMALL_V2_DIR");
}

#[test]
fn mixed_length_records_ms_per_item() {
    let Some(model_dir) = env::var_os("SCM_MINILM_L6_DIR")
        .filter(|dir| !dir.is_empty())
        .map(PathBuf::from)
    else {
        eprintln!("SKIP mixed-length ms/item: SCM_MINILM_L6_DIR is unset");
        return;
    };
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let registry = load_registry(&repo.join("contracts/encoders.json")).unwrap();
    let spec = lookup_encoder(&registry, "minilm-l6").unwrap();
    let texts: Vec<String> = (0..64)
        .map(|index| {
            if index % 32 == 0 {
                format!("long {index} {}", "word ".repeat(120))
            } else {
                format!("short {index} alpha beta gamma delta")
            }
        })
        .collect();
    let views: Vec<&str> = texts.iter().map(String::as_str).collect();
    let threads = std::thread::available_parallelism()
        .map(|count| count.get())
        .unwrap_or(1);
    let mut encoder = load_text_encoder(spec, &model_dir, threads).unwrap();
    let lengths = encoder.token_lengths(&views).unwrap();
    let mut order: Vec<usize> = (0..views.len()).collect();
    order.sort_by_key(|&index| lengths[index]);
    let ordered: Vec<&str> = order.iter().map(|&index| views[index]).collect();
    let started = std::time::Instant::now();
    for chunk in ordered.chunks(32) {
        let rows = encoder.embed_batch(chunk).unwrap();
        assert_eq!(rows.nrows(), chunk.len());
        assert!(rows.iter().all(|value| value.is_finite()));
    }
    let ms = started.elapsed().as_secs_f64() * 1000.0 / texts.len() as f64;
    println!(
        "mixed-length ms/item={ms:.4} items={} threads={threads} batch=32",
        texts.len()
    );
    assert!(ms.is_finite() && ms > 0.0, "{ms}");
}
