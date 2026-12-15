//! The score and probability max-abs tolerance is 1e-5. Classification labels are exact.

use ndarray::Array2;
use scm_models::{Error, Model, Trainer};
use serde_json::Value;
use sha2::Digest;
use std::path::{Path, PathBuf};

const ATOL: f64 = 1e-5;
const FUSION_ATOL: f64 = 1e-6;

#[test]
fn python_artifacts_match_within_plan_tolerance() {
    let mut seen = Vec::new();
    for dir in dirs() {
        let name = dir.file_name().unwrap().to_str().unwrap().to_string();
        let exp = read_json(&dir.join("expected.json"));
        let model = Model::load(&dir).unwrap();
        let got = if exp["task"] == "similarity" {
            model
                .predict_pairs(matrix(&exp["left"]).view(), matrix(&exp["right"]).view())
                .unwrap()
        } else {
            model.predict(matrix(&exp["inputs"]).view()).unwrap()
        };
        if exp["task"] == "classification" {
            assert_eq!(got.labels, text_list(&exp["labels"]), "{name}");
        } else {
            let pred: Vec<f64> = got.scores.iter().map(|row| row[0]).collect();
            let diff = max_abs(&pred, &exp["labels"]);
            assert!(diff <= ATOL, "{name} labels {diff}");
            println!("{name} regression label max_abs={diff:.3e}");
        }
        let score = max_rows(&got.scores, &exp["scores"]);
        let proba = got
            .probabilities
            .as_ref()
            .map(|rows| max_rows(rows, &exp["probabilities"]))
            .unwrap_or(0.0);
        assert!(score <= ATOL && proba <= ATOL, "{name} {score} {proba}");
        println!("{name} score max_abs={score:.3e} proba max_abs={proba:.3e}");
        seen.push(name);
    }
    let want = [
        "anomaly",
        "knn",
        "knn_reg",
        "linear_svc",
        "linear_svr",
        "logreg",
        "mlp",
        "mlp_reg",
        "prototype",
        "relevance",
        "reranking",
        "rf",
        "rf_reg",
        "ridge",
        "ridge_reg",
        "similarity",
        "svc",
        "svc_proba",
    ];
    assert_eq!(seen.join(" "), want.join(" "));
}

#[test]
fn boosting_heads_match_python_within_plan_tolerance() {
    let mut seen = Vec::new();
    for dir in boosting_dirs() {
        let name = dir.file_name().unwrap().to_str().unwrap().to_string();
        let exp = read_json(&dir.join("expected.json"));
        let got = Model::load(&dir).unwrap().predict(matrix(&exp["inputs"]).view()).unwrap();
        if exp["task"] == "classification" {
            assert_eq!(got.labels, text_list(&exp["labels"]), "{name}");
        } else {
            let pred: Vec<f64> = got.scores.iter().map(|row| row[0]).collect();
            assert!(max_abs(&pred, &exp["labels"]) <= ATOL, "{name}");
        }
        let score = max_rows(&got.scores, &exp["scores"]);
        let proba = got
            .probabilities
            .as_ref()
            .map(|rows| max_rows(rows, &exp["probabilities"]))
            .unwrap_or(0.0);
        assert!(score <= ATOL && proba <= ATOL, "{name} {score} {proba}");
        seen.push(name);
    }
    assert_eq!(seen, ["lgb_reg", "lightgbm", "xgboost"]);
}

#[test]
fn svc_platt_probabilities_match_within_1e_9() {
    let dir = dirs().into_iter().find(|path| path.ends_with("svc_proba")).unwrap();
    let exp = read_json(&dir.join("expected.json"));
    let got = Model::load(&dir).unwrap().predict(matrix(&exp["inputs"]).view()).unwrap();
    assert_eq!(got.labels, text_list(&exp["labels"]));
    let proba = max_rows(got.probabilities.as_ref().unwrap(), &exp["probabilities"]);
    println!("svc_proba platt max_abs={proba:.3e}");
    assert!(proba <= 1e-9, "{proba}");
}

#[test]
fn ridge_and_linear_svc_probabilities_match_logreg_mapping() {
    for name in ["ridge", "linear_svc"] {
        let dir = dirs().into_iter().find(|path| path.ends_with(name)).unwrap();
        let exp = read_json(&dir.join("expected.json"));
        let got = Model::load(&dir).unwrap().predict(matrix(&exp["inputs"]).view()).unwrap();
        let want = scm_models::probs(&got.scores, got.scores[0].len() == 1);
        assert_eq!(got.probabilities.as_ref(), Some(&want), "{name}");
    }
    let sample = scm_models::Sample {
        x: vec![-2.0, 0.0, -1.0, 0.1, 1.0, -0.2, 2.0, 0.3],
        y: vec![0, 0, 1, 1],
        width: 2,
        classes: vec!["a".into(), "b".into()],
        val_x: Vec::new(),
        val_y: Vec::new(),
    };
    let stamp = scm_models::ArtifactStamp {
        created_at: "2026-01-15T12:00:00Z".into(),
        fingerprint: "ab".repeat(32),
        dataset: "synthetic".into(),
        version: format!("sha256:{}", "cd".repeat(32)),
    };
    let x = Array2::from_shape_vec((4, 2), sample.x.clone()).unwrap();
    let heads = [
        ("binary-ridge", scm_models::RidgeTrainer::default().fit(&sample, 0).unwrap()),
        (
            "binary-linear-svc",
            scm_models::LinearSvcTrainer::default().fit(&sample, 0).unwrap(),
        ),
    ];
    for (name, head) in heads {
        let dir = scratch(name);
        scm_models::write_artifact(&dir, &head, &stamp).unwrap();
        let got = Model::load(&dir).unwrap().predict(x.view()).unwrap();
        assert_eq!(got.scores[0].len(), 1, "{name}");
        let probabilities = got.probabilities.unwrap();
        // Hand logistic, not `probs`: softmax of one margin is [1] and must not match.
        for (scores, row) in got.scores.iter().zip(&probabilities) {
            let positive = 1.0 / (1.0 + (-scores[0]).exp());
            assert!((row[1] - positive).abs() < 1e-12 && (row[1] - 1.0).abs() > 0.05, "{name}");
        }
    }
    let dir = dirs().into_iter().find(|path| path.ends_with("ridge")).unwrap();
    let exp = read_json(&dir.join("expected.json"));
    let got = Model::load(&dir).unwrap().predict(matrix(&exp["inputs"]).view()).unwrap();
    assert!(got.scores[0].len() > 1, "multiclass ridge");
    for (scores, row) in got.scores.iter().zip(got.probabilities.unwrap()) {
        let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let weights: Vec<_> = scores.iter().map(|value| (value - max).exp()).collect();
        let total: f64 = weights.iter().sum();
        let softmax: Vec<_> = weights.iter().map(|weight| weight / total).collect();
        let sigmoid: Vec<_> = scores.iter().map(|value| 1.0 / (1.0 + (-value).exp())).collect();
        for (got, want) in row.iter().zip(&softmax) {
            assert!((got - want).abs() < 1e-12);
        }
        let gap = sigmoid
            .iter()
            .zip(&softmax)
            .map(|(left, right)| (left - right).abs())
            .fold(0.0, f64::max);
        assert!(gap > 0.05, "per-class sigmoid must not match softmax");
    }
}

#[test]
fn rejects_fused_manifest() {
    let dir = stage("fusion");
    let mut manifest = read_json(&dir.join("manifest.json"));
    manifest["encoders"][0]["name"] = Value::from("fusion");
    manifest["encoders"][0]["fingerprint"] = Value::from("6aba64776e32db1bf6e0fcfafd1543b45cb50e3df0c77b39ba15d5823b328648");
    std::fs::write(dir.join("manifest.json"), manifest.to_string()).unwrap();
    let err = Model::load(&dir).unwrap_err().to_string();
    assert!(err.contains("not servable"), "{err}");
}

#[test]
fn rejects_unknown_family() {
    let dir = scratch("family");
    let mut manifest = read_json(&dirs()[0].join("manifest.json"));
    manifest["head"]["family"] = Value::from("no-such-family");
    std::fs::write(dir.join("manifest.json"), manifest.to_string()).unwrap();
    assert!(matches!(Model::load(&dir), Err(Error::UnknownFamily(_))));
}

#[test]
fn rejects_unsupported_manifest_version() {
    let dir = scratch("version");
    std::fs::write(dir.join("manifest.json"), br#"{"schema_version":2}"#).unwrap();
    assert!(matches!(Model::load(&dir), Err(Error::UnsupportedVersion(ref v)) if v.contains('2')));
}

#[test]
fn rejects_shape_mismatch() {
    let model = Model::load(&dirs()[0]).unwrap();
    let bad = Array2::<f64>::zeros((2, model.manifest.encoders[0].dim as usize + 1));
    assert!(matches!(model.predict(bad.view()), Err(Error::ShapeMismatch(_))));
}

#[test]
fn rejects_missing_tensor() {
    let dir = stage("tensor");
    let head = safetensor(&[("intercept", "F32", &[1], &0.0f32.to_le_bytes())]);
    std::fs::write(dir.join("head.safetensors"), &head).unwrap();
    rewrite(&dir, &head, None);
    assert!(matches!(Model::load(&dir), Err(Error::MissingTensor(ref n)) if n == "coef"));
}

#[test]
fn rejects_zero_width_select_and_pca() {
    let bias = 0.5f32.to_le_bytes();
    let head = safetensor(&[("coef", "F32", &[1, 0], &[]), ("intercept", "F32", &[1], &bias)]);
    let cases = [
        (
            "select",
            serde_json::json!([{"op":"select","tensors":{"columns":"c"}}]),
            safetensor(&[("c", "I64", &[0], &[])]),
        ),
        (
            "pca",
            serde_json::json!([{"op":"pca","tensors":{"mean":"m","components":"c"}}]),
            safetensor(&[("m", "F64", &[8], &[0u8; 64]), ("c", "F64", &[0, 8], &[])]),
        ),
    ];
    for (name, ops, features) in cases {
        let dir = stage(name);
        std::fs::write(dir.join("features.safetensors"), &features).unwrap();
        std::fs::write(dir.join("head.safetensors"), &head).unwrap();
        rewrite(&dir, &head, Some(ops));
        let err = Model::load(&dir).unwrap().predict(Array2::from_elem((3, 8), 0.1).view());
        assert!(matches!(err, Err(Error::ShapeMismatch(_))), "{name} {err:?}");
    }
}

#[test]
fn rejects_tampered_head_sha() {
    let dir = stage("sha-head");
    let mut manifest = read_json(&dir.join("manifest.json"));
    let zeros = "0".repeat(64);
    manifest["head"]["sha256"] = Value::from(zeros.clone());
    std::fs::write(dir.join("manifest.json"), manifest.to_string()).unwrap();
    match Model::load(&dir) {
        Err(Error::DigestMismatch { file, expected, .. }) => {
            assert_eq!((file.as_str(), expected.as_str()), ("head.safetensors", zeros.as_str()));
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn rejects_tampered_features_sha() {
    let dir = stage("sha-feat");
    let path = dir.join("features.safetensors");
    let mut bytes = std::fs::read(&path).unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 0xff;
    std::fs::write(&path, bytes).unwrap();
    match Model::load(&dir) {
        Err(Error::DigestMismatch { file, .. }) => assert_eq!(file, "features.safetensors"),
        other => panic!("{other:?}"),
    }
}

#[cfg(unix)]
#[test]
fn rejects_symlinked_head_and_features() {
    for name in ["head.safetensors", "features.safetensors"] {
        let dir = stage(&format!("sym-{name}"));
        let real = dir.join(format!("{name}.real"));
        std::fs::rename(dir.join(name), &real).unwrap();
        std::os::unix::fs::symlink(&real, dir.join(name)).unwrap();
        assert!(matches!(Model::load(&dir), Err(Error::Symlink(_))), "{name}");
    }
}

#[test]
fn rejects_fitted_encoder_state() {
    let dir = stage("state");
    let mut manifest = read_json(&dir.join("manifest.json"));
    let state = serde_json::json!({"format": "scm-tabular-ops", "schema_version": 1, "files": {"ops": "ops.json"}});
    manifest["encoders"][0]["state"] = state;
    std::fs::write(dir.join("manifest.json"), manifest.to_string()).unwrap();
    let err = Model::load(&dir).unwrap_err().to_string();
    assert_eq!(err, "fitted encoder state (tabular) not yet supported in Rust");
}

#[test]
fn rejects_binding_mismatch() {
    let dir = stage("bind");
    let mut manifest = read_json(&dir.join("manifest.json"));
    manifest["task"]["classes"][0] = Value::from("edited");
    std::fs::write(dir.join("manifest.json"), manifest.to_string()).unwrap();
    assert!(matches!(Model::load(&dir), Err(Error::BindingMismatch { .. })));
}

#[test]
fn rejects_non_finite_input() {
    let dir = &dirs()[0];
    let mut inputs = matrix(&read_json(&dir.join("expected.json"))["inputs"]);
    inputs[[0, 0]] = f64::NAN;
    assert!(matches!(
        Model::load(dir).unwrap().predict(inputs.view()),
        Err(Error::NonFinite("non-finite input"))
    ));
}

#[test]
fn rejects_pair_feature_that_overflows_f64() {
    let dir = dirs().into_iter().find(|path| path.ends_with("similarity")).unwrap();
    let model = Model::load(&dir).unwrap();
    let mut left = Array2::from_elem((1, 4), 1.0);
    left[[0, 0]] = 1e300;
    let right = Array2::from_elem((1, 4), 1.0);
    let err = model.predict_pairs(left.view(), right.view()).unwrap_err();
    assert!(matches!(err, Error::NonFinite("feature matrix contains NaN or infinity")));
}

#[test]
fn fusion_heads_match_python() {
    let mut seen = Vec::new();
    for dir in fusion_dirs() {
        let name = dir.file_name().unwrap().to_str().unwrap().to_string();
        let exp = read_json(&dir.join("expected.json"));
        let got = Model::load(&dir).unwrap().predict(matrix(&exp["inputs"]).view()).unwrap();
        if exp["task"] == "classification" {
            assert_eq!(got.labels, text_list(&exp["labels"]), "{name}");
        } else {
            let pred: Vec<f64> = got.scores.iter().map(|row| row[0]).collect();
            let diff = max_abs(&pred, &exp["labels"]);
            assert!(diff <= FUSION_ATOL, "{name} labels {diff}");
        }
        let score = max_rows(&got.scores, &exp["scores"]);
        let proba = got
            .probabilities
            .as_ref()
            .map(|rows| max_rows(rows, &exp["probabilities"]))
            .unwrap_or(0.0);
        assert!(score <= FUSION_ATOL && proba <= FUSION_ATOL, "{name} {score} {proba}");
        println!("{name} fusion score max_abs={score:.3e} proba max_abs={proba:.3e}");
        seen.push(name);
    }
    assert_eq!(seen, ["logreg", "ridge"]);
}

fn fusion_dirs() -> Vec<PathBuf> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fusion");
    let mut dirs: Vec<_> = std::fs::read_dir(&root)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.join("expected.json").is_file())
        .collect();
    dirs.sort();
    assert_eq!(dirs.len(), 2, "run tests/fusion_gen.py");
    dirs
}

fn boosting_dirs() -> Vec<PathBuf> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/boosting");
    let mut dirs: Vec<_> = std::fs::read_dir(&root)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.join("expected.json").is_file())
        .collect();
    dirs.sort();
    assert_eq!(dirs.len(), 3, "run tests/boosting_gen.py");
    dirs
}

fn dirs() -> Vec<PathBuf> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let mut dirs: Vec<_> = std::fs::read_dir(&root)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.join("expected.json").is_file())
        .collect();
    dirs.sort();
    assert!(!dirs.is_empty(), "expected committed parity fixtures");
    dirs
}

fn scratch(name: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!("scm-models-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&path);
    std::fs::create_dir_all(&path).unwrap();
    path
}

fn stage(name: &str) -> PathBuf {
    let dir = scratch(name);
    let src = dirs().into_iter().find(|path| path.ends_with("logreg")).unwrap();
    for file in ["manifest.json", "features.safetensors", "head.safetensors"] {
        std::fs::copy(src.join(file), dir.join(file)).unwrap();
    }
    dir
}

fn rewrite(dir: &Path, head: &[u8], ops: Option<Value>) {
    let mut manifest = read_json(&dir.join("manifest.json"));
    if let Some(ops) = ops {
        manifest["features"] = ops;
    }
    manifest["head"]["sha256"] = Value::from(sha256(head));
    std::fs::write(dir.join("manifest.json"), manifest.to_string()).unwrap();
}

fn text_list(value: &Value) -> Vec<&str> {
    value.as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect()
}

fn read_json(path: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn matrix(value: &Value) -> Array2<f64> {
    let rows = value.as_array().unwrap();
    let d = rows[0].as_array().unwrap().len();
    let flat: Vec<f64> = rows
        .iter()
        .flat_map(|r| r.as_array().unwrap())
        .map(|v| v.as_f64().unwrap())
        .collect();
    Array2::from_shape_vec((rows.len(), d), flat).unwrap()
}

fn max_rows(got: &[Vec<f64>], want: &Value) -> f64 {
    let rows = want.as_array().unwrap();
    assert_eq!(got.len(), rows.len());
    got.iter().zip(rows).map(|(g, w)| max_abs(g, w)).fold(0.0f64, f64::max)
}

fn max_abs(got: &[f64], want: &Value) -> f64 {
    let want = want.as_array().unwrap();
    assert_eq!(got.len(), want.len());
    got.iter()
        .zip(want)
        .map(|(g, w)| (g - w.as_f64().unwrap()).abs())
        .fold(0.0f64, f64::max)
}

fn sha256(bytes: &[u8]) -> String {
    hex::encode(sha2::Sha256::digest(bytes))
}

fn safetensor(entries: &[(&str, &str, &[usize], &[u8])]) -> Vec<u8> {
    let mut hdr = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, dtype, shape, bytes) in entries {
        let start = data.len();
        data.extend_from_slice(bytes);
        hdr.insert(
            (*name).to_string(),
            serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [start, data.len()]}),
        );
    }
    let mut header = serde_json::to_vec(&Value::Object(hdr)).unwrap();
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend(header);
    out.extend(data);
    out
}
