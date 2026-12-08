//! Load every NumPy embed-op fixture and check scm-embed against it.

use ndarray::{Array1, Array2, ArrayD, IxDyn};
use scm_embed::{
    PoolKind, class_means, cosine_similarity, fuse_concat, l2_normalize, pca_fit, pca_transform,
    pca_transform_whiten, pool, stratified_means, topk, zscore_fit, zscore_normalize,
};
use serde_json::Value;
use std::path::{Path, PathBuf};

const ATOL: f32 = 1e-6;
const RTOL: f32 = 1e-6;

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../contracts/fixtures/embed_ops")
}

fn decode_hex(hex_str: &str) -> Vec<f32> {
    assert!(hex_str.len() % 8 == 0, "hex length {}", hex_str.len());
    hex_str
        .as_bytes()
        .chunks(8)
        .map(|chunk| {
            let mut bits = 0u32;
            for &byte in chunk {
                bits = (bits << 4) | hex_nibble(byte);
            }
            f32::from_bits(bits)
        })
        .collect()
}

fn hex_nibble(byte: u8) -> u32 {
    match byte {
        b'0'..=b'9' => u32::from(byte - b'0'),
        b'a'..=b'f' => u32::from(byte - b'a' + 10),
        _ => panic!("bad hex byte {byte}"),
    }
}

fn tensor(value: &Value) -> (Vec<usize>, Vec<f32>) {
    let shape: Vec<usize> = value["shape"]
        .as_array()
        .unwrap()
        .iter()
        .map(|dim| dim.as_u64().unwrap() as usize)
        .collect();
    let data = decode_hex(value["hex"].as_str().unwrap());
    assert_eq!(shape.iter().product::<usize>(), data.len());
    (shape, data)
}

fn arr_d(value: &Value) -> ArrayD<f32> {
    let (shape, data) = tensor(value);
    ArrayD::from_shape_vec(IxDyn(&shape), data).unwrap()
}

fn arr2(value: &Value) -> Array2<f32> {
    let array = arr_d(value);
    array.into_dimensionality().unwrap()
}

fn arr1(value: &Value) -> Array1<f32> {
    let (_shape, data) = tensor(value);
    Array1::from_vec(data)
}

fn i32s(value: &Value) -> Vec<i32> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|item| i32::try_from(item.as_i64().unwrap()).unwrap())
        .collect()
}

/// Scale-aware parity. Non-finite values match only when the bits are identical.
fn scale_close(left: f32, right: f32, atol: f32, rtol: f32) -> bool {
    let tol = atol + rtol * right.abs();
    (left.is_finite() && right.is_finite() && (left - right).abs() <= tol)
        || left.to_bits() == right.to_bits()
}

fn max_abs_diff(got: &[f32], expected: &[f32]) -> f32 {
    got.iter()
        .zip(expected)
        .filter(|(left, right)| left.is_finite() && right.is_finite())
        .map(|(left, right)| (left - right).abs())
        .fold(0.0f32, f32::max)
}

fn assert_bits(name: &str, got_shape: &[usize], got: &[f32], expected: &Value) {
    let (shape, data) = tensor(expected);
    assert_eq!(got_shape, shape.as_slice(), "{name} shape");
    let mismatches = got
        .iter()
        .zip(&data)
        .filter(|(left, right)| left.to_bits() != right.to_bits())
        .count();
    println!("{name} max_abs_diff={:.8e}", max_abs_diff(got, &data));
    assert_eq!(
        mismatches, 0,
        "{name} has {mismatches} values that are not bit-exact"
    );
}

fn assert_scale(name: &str, got_shape: &[usize], got: &[f32], expected: &Value) {
    let (shape, data) = tensor(expected);
    assert_eq!(got_shape, shape.as_slice(), "{name} shape");
    let mismatches = got
        .iter()
        .zip(&data)
        .filter(|(left, right)| !scale_close(**left, **right, ATOL, RTOL))
        .count();
    println!("{name} max_abs_diff={:.8e}", max_abs_diff(got, &data));
    assert_eq!(
        mismatches, 0,
        "{name} has {mismatches} values outside atol + rtol*|expected|"
    );
}

fn check_pool(value: &Value, file: &Path) {
    let mut seen = Vec::new();
    let mut rejected_content = Vec::new();
    for case in value["cases"].as_array().unwrap() {
        let raw_name = case["name"].as_str().unwrap();
        seen.push(raw_name.to_owned());
        let name = format!(
            "{}/{}",
            file.file_name().unwrap().to_string_lossy(),
            raw_name
        );
        let tokens = arr_d(&case["tokens"]);
        let mask = case.get("mask").map(arr_d);
        let kind = PoolKind::from_name(case["kind"].as_str().unwrap()).unwrap();
        let n_register = case["n_register"].as_u64().unwrap() as usize;
        let got = pool(
            tokens.view(),
            kind,
            n_register,
            mask.as_ref().map(ArrayD::view),
        );
        if case.get("error").and_then(Value::as_bool).unwrap_or(false) {
            let err = match got {
                Err(err) => err,
                Ok(_) => panic!("{name} should be rejected"),
            };
            // Finite gap / cls+mean errors in this fixture are the empty-content
            // cases. Non-finite tokens still fail earlier, with their own message.
            if tokens.iter().copied().all(f32::is_finite)
                && matches!(kind, PoolKind::Gap | PoolKind::ClsMean)
            {
                assert_eq!(
                    err.to_string(),
                    "Invalid input: gap pooling requires at least one content token",
                    "{name}"
                );
                rejected_content.push(raw_name.to_owned());
            }
            println!("{name} rejected: {err}");
        } else {
            let got = got.unwrap();
            assert_bits(
                &name,
                got.shape(),
                &got.iter().copied().collect::<Vec<_>>(),
                &case["expected"],
            );
        }
    }
    for required in [
        "gap_cls_only",
        "cls_mean_cls_only",
        "gap_cls_only_batch",
        "cls_mean_cls_only_batch",
        "gap_registers_only",
        "cls_mean_registers_only",
        "gap_registers_only_batch",
        "cls_mean_registers_only_batch",
    ] {
        assert!(
            rejected_content.iter().any(|name| name == required),
            "pool.json missing rejected zero-content case {required}"
        );
    }
    for required in [
        "mean_cls_only",
        "mean_cls_only_batch",
        "mean_registers_only",
        "mean_registers_only_batch",
        "gap_zero_weight",
        "cls_mean_zero_weight",
    ] {
        assert!(
            seen.iter().any(|name| name == required),
            "pool.json missing {required}"
        );
    }
}

#[test]
fn numpy_fixtures_within_tolerance() {
    let mut paths: Vec<_> = std::fs::read_dir(fixtures_dir())
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "json"))
        .collect();
    paths.sort();
    assert!(!paths.is_empty(), "embed_ops fixtures are missing");
    for path in &paths {
        let value: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        match value["op"].as_str().unwrap() {
            "pool" => check_pool(&value, path),
            "l2" => {
                let label = path.file_name().unwrap().to_string_lossy();
                let input = arr2(&value["input"]);
                let got = l2_normalize(input.view()).unwrap();
                assert_bits(
                    &format!("{label}"),
                    got.shape(),
                    &got.iter().copied().collect::<Vec<_>>(),
                    &value["expected"],
                );
            }
            "zscore" => {
                let input = arr2(&value["input"]);
                let (mean, scale) = zscore_fit(&input).unwrap();
                assert_scale("zscore.mean", mean.shape(), &mean.to_vec(), &value["mean"]);
                assert_scale(
                    "zscore.scale",
                    scale.shape(),
                    &scale.to_vec(),
                    &value["scale"],
                );
                let mean_f = arr1(&value["mean"]);
                let scale_f = arr1(&value["scale"]);
                let got = zscore_normalize(&input, &mean_f, &scale_f).unwrap();
                assert_scale(
                    "zscore.apply",
                    got.shape(),
                    &got.iter().copied().collect::<Vec<_>>(),
                    &value["expected"],
                );
            }
            "pca" => check_pca(&value, path),
            "class_means" => check_prototypes(&value, path, false),
            "stratified_means" => check_prototypes(&value, path, true),
            "fusion" => {
                let blocks: Vec<Array2<f32>> = value["blocks"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(arr2)
                    .collect();
                let views: Vec<_> = blocks.iter().map(Array2::view).collect();
                let got = fuse_concat(&views).unwrap();
                assert_bits(
                    "fusion",
                    got.shape(),
                    &got.iter().copied().collect::<Vec<_>>(),
                    &value["expected"],
                );
            }
            "topk" => check_topk(&value, path),
            "cosine_topk" => {
                let label = path.file_name().unwrap().to_string_lossy();
                let a = arr2(&value["a"]);
                let b = arr2(&value["b"]);
                let k = value["k"].as_u64().unwrap() as usize;
                let scores = cosine_similarity(&a, &b).unwrap();
                assert_bits(
                    &format!("{label} cosine"),
                    scores.shape(),
                    &scores.iter().copied().collect::<Vec<_>>(),
                    &value["expected"],
                );
                let (indices, _picked) = topk(scores.view(), k).unwrap();
                let expected: Vec<usize> = value["indices"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .flat_map(|row| {
                        row.as_array()
                            .unwrap()
                            .iter()
                            .map(|item| item.as_u64().unwrap() as usize)
                    })
                    .collect();
                assert_eq!(
                    indices.iter().copied().collect::<Vec<_>>(),
                    expected,
                    "topk indices"
                );
            }
            other => panic!("unknown op {other} in {}", path.display()),
        }
    }
}

fn check_topk(value: &Value, path: &Path) {
    for case in value["cases"].as_array().unwrap() {
        let name = format!(
            "{}/{}",
            path.file_name().unwrap().to_string_lossy(),
            case["name"].as_str().unwrap()
        );
        let scores = arr2(&case["scores"]);
        let k = case["k"].as_u64().unwrap() as usize;
        let (indices, _picked) = topk(scores.view(), k).unwrap();
        let expected: Vec<usize> = case["indices"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|row| {
                row.as_array()
                    .unwrap()
                    .iter()
                    .map(|item| item.as_u64().unwrap() as usize)
            })
            .collect();
        assert_eq!(
            indices.iter().copied().collect::<Vec<_>>(),
            expected,
            "{name} indices"
        );
        println!("{name} indices match");
    }
}

fn check_prototypes(value: &Value, path: &Path, stratified: bool) {
    let input = arr2(&value["input"]);
    let labels = i32s(&value["labels"]);
    let got = if stratified {
        stratified_means(&input, &labels, &i32s(&value["strata"])).unwrap()
    } else {
        class_means(&input, &labels).unwrap()
    };
    let name = path.file_name().unwrap().to_string_lossy();
    assert_eq!(got.labels, i32s(&value["expected_labels"]), "{name} labels");
    assert_bits(
        &name,
        got.means.shape(),
        &got.means.iter().copied().collect::<Vec<_>>(),
        &value["expected"],
    );
}

fn check_pca(value: &Value, path: &Path) {
    let label = path.file_name().unwrap().to_string_lossy();
    let input = arr2(&value["input"]);
    let k = value["n_components"].as_u64().unwrap() as usize;
    let fitted = pca_fit(input.view(), k).unwrap();
    assert_scale(
        &format!("{label} mean"),
        fitted.mean.shape(),
        &fitted.mean.to_vec(),
        &value["mean"],
    );
    assert_scale(
        &format!("{label} components"),
        fitted.components.shape(),
        &fitted.components.iter().copied().collect::<Vec<_>>(),
        &value["components"],
    );
    assert_scale(
        &format!("{label} explained_variance"),
        fitted.explained_variance.shape(),
        &fitted.explained_variance.to_vec(),
        &value["explained_variance"],
    );
    let mean = arr1(&value["mean"]);
    let components = arr2(&value["components"]);
    let explained = arr1(&value["explained_variance"]);
    let plain = pca_transform(input.view(), mean.view(), components.view()).unwrap();
    assert_scale(
        &format!("{label} apply"),
        plain.shape(),
        &plain.iter().copied().collect::<Vec<_>>(),
        &value["expected"],
    );
    let whitened = pca_transform_whiten(
        input.view(),
        mean.view(),
        components.view(),
        explained.view(),
    );
    if value
        .get("whiten_rejected")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        assert!(
            whitened.is_err(),
            "{label} whitening should reject a near-zero variance"
        );
        println!("{label} whiten rejected");
    } else {
        let whitened = whitened.unwrap();
        assert_scale(
            &format!("{label} whiten"),
            whitened.shape(),
            &whitened.iter().copied().collect::<Vec<_>>(),
            &value["expected_whiten"],
        );
    }
}

#[test]
fn nan_mutant_fails_parity_compare() {
    assert!(!scale_close(f32::NAN, 0.0, ATOL, RTOL));
    assert!(!scale_close(0.0, f32::NAN, ATOL, RTOL));
    assert!(scale_close(f32::NAN, f32::NAN, ATOL, RTOL));
    let other = f32::from_bits(0x7fc0_0001);
    assert_ne!(f32::NAN.to_bits(), other.to_bits());
    assert!(!scale_close(f32::NAN, other, ATOL, RTOL));
    assert!(scale_close(1.0, 1.0, 0.0, 0.0));
    assert!(!scale_close(1.0, 1.0 + f32::EPSILON, 0.0, 0.0));
}

#[test]
fn tampered_fixture_bits_fail() {
    let value: Value =
        serde_json::from_str(&std::fs::read_to_string(fixtures_dir().join("l2.json")).unwrap())
            .unwrap();
    let input = arr2(&value["input"]);
    let got = l2_normalize(input.view()).unwrap();
    let mut expected = value["expected"].clone();
    let mut hex = expected["hex"].as_str().unwrap().to_string();
    let flipped = if hex.as_bytes()[0] == b'0' { '1' } else { '0' };
    hex.replace_range(0..1, &flipped.to_string());
    expected["hex"] = Value::String(hex);
    let (_shape, data) = tensor(&expected);
    let flat: Vec<f32> = got.iter().copied().collect();
    assert!(
        flat.iter()
            .zip(&data)
            .any(|(left, right)| left.to_bits() != right.to_bits()),
        "a flipped fixture nibble must fail the bit-exact compare"
    );
    assert_bits("l2 committed", got.shape(), &flat, &value["expected"]);
}
