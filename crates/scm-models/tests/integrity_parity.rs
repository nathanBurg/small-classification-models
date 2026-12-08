mod common;

use common::Scratch;
use ndarray::Array2;
use scm_models::{
    ArtifactStamp, GbdtTrainer, KnnTrainer, LinearSvcTrainer, LinearSvrTrainer, LogregTrainer, MlpTrainer, Model, PrototypeTrainer,
    RandomForestTrainer, RidgeTrainer, Sample, SvcTrainer, SvrTrainer, Trainer, XgbTrainer, write_artifact, write_gbdt_artifact,
    write_knn_artifact, write_mlp_artifact, write_prototype_artifact, write_rf_artifact, write_svc_artifact, write_svr_artifact,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
};

const MANIFEST: &str = "manifest.json";
const HEAD: &str = "head.safetensors";
const FEATURES: &str = "features.safetensors";

const GOLDEN: &[u8] = include_bytes!("oracle/integrity.json");
const ROWS: [[f64; 2]; 4] = [[-2.25, 0.5], [-0.25, 0.5], [0.75, -1.5], [2.75, 0.25]];

fn stage_integrity_cases(root: &Path) -> Vec<PathBuf> {
    let mut cases = Vec::new();
    let mut stage = |name: &str, fixture: &str| {
        let dir = root.join(name);
        fs::create_dir(&dir).unwrap();
        for file in [MANIFEST, HEAD, FEATURES] {
            fs::copy(tests_dir().join(fixture).join(file), dir.join(file)).unwrap();
        }
        Model::load(&dir).unwrap();
        cases.push(dir.clone());
        dir
    };
    let mut logreg = |name| stage(name, "fixtures/logreg");
    fs::remove_file(logreg("missing-manifest").join(MANIFEST)).unwrap();
    fs::write(logreg("invalid-json").join(MANIFEST), b"{").unwrap();
    fs::write(logreg("non-object-manifest").join(MANIFEST), b"[]").unwrap();
    fs::write(logreg("invalid-utf8-manifest").join(MANIFEST), [0xff]).unwrap();
    edit_manifest(&logreg("schema-version"), |m| m["schema_version"] = json!(2));
    edit_manifest(&logreg("string-schema-version"), |m| m["schema_version"] = json!("1"));
    edit_manifest(&logreg("missing-schema-version"), |m| {
        m.as_object_mut().unwrap().remove("schema_version");
    });
    edit_manifest(&logreg("head-parent-path"), |m| m["head"]["file"] = json!("../x"));
    edit_manifest(&logreg("head-nested-path"), |m| m["head"]["file"] = json!("a/b"));
    fs::remove_file(logreg("missing-head").join(HEAD)).unwrap();
    edit_manifest(&logreg("head-digest"), |m| m["head"]["sha256"] = json!("0".repeat(64)));

    let nonportable = logreg("nonportable");
    fs::rename(nonportable.join(HEAD), nonportable.join("pipeline.skops")).unwrap();
    edit_manifest(&nonportable, |m| {
        m["portable"] = json!(false);
        m["head"]["file"] = json!("pipeline.skops");
    });
    fs::remove_file(logreg("missing-features").join(FEATURES)).unwrap();
    #[cfg(unix)]
    for (case, file) in [("head-symlink", HEAD), ("features-symlink", FEATURES)] {
        let dir = logreg(case);
        fs::rename(dir.join(file), dir.join("real")).unwrap();
        std::os::unix::fs::symlink("real", dir.join(file)).unwrap();
    }
    #[cfg(unix)]
    {
        let dir = logreg("manifest-symlink");
        fs::rename(dir.join("manifest.json"), dir.join("real.json")).unwrap();
        std::os::unix::fs::symlink("real.json", dir.join("manifest.json")).unwrap();
    }

    replace_head(&logreg("safetensors-too-small"), b"small");
    replace_head(&logreg("safetensors-header-length"), &99u64.to_le_bytes());
    replace_head(&logreg("safetensors-header-json"), &safetensors(b"{", &[]));
    replace_head(&logreg("safetensors-header-non-object"), &safetensors(b"[]", &[]));
    edit_head(&logreg("safetensors-offset"), |header| {
        header["coef"]["data_offsets"][1] = json!(999999);
    });
    edit_head(&logreg("safetensors-negative-offset"), |header| {
        header["coef"]["data_offsets"][0] = json!(-1);
    });
    edit_head(&logreg("layout-spoof"), |header| {
        header["__metadata__"]["layout"] = json!("trees");
    });
    edit_head(&logreg("features-digest"), |header| {
        header["__metadata__"]["features_sha256"] = json!("0".repeat(64));
    });
    edit_head(&logreg("binding-digest"), |header| {
        header["__metadata__"]["binding_sha256"] = json!("0".repeat(64));
    });

    for (layout, fixture) in [("trees", "fixtures/rf"), ("mlp", "fixtures/mlp"), ("lightgbm", "boosting/lightgbm")] {
        let missing = stage(&format!("{layout}-missing-layout-version"), fixture);
        edit_head(&missing, |header| {
            header["__metadata__"].as_object_mut().unwrap().remove("layout_version");
        });
        let unsupported = stage(&format!("{layout}-unsupported-layout-version"), fixture);
        edit_head(&unsupported, |header| {
            header["__metadata__"]["layout_version"] = json!("2");
        });
    }

    cases
}

#[test]
fn artifact_integrity_errors_match_python() {
    let root = Scratch::new("integrity");
    let cases = stage_integrity_cases(&root.0);
    let golden: Value = serde_json::from_slice(GOLDEN).unwrap();
    let expected = golden["errors"].as_object().unwrap();
    // Symlink cases use Unix-only staging and are kept in the shared golden.
    let unix_only = ["head-symlink", "features-symlink", "manifest-symlink"];
    let names = cases.iter().map(|dir| dir.file_name().unwrap().to_str().unwrap());
    let expected_names = expected
        .keys()
        .map(String::as_str)
        .filter(|name| cfg!(unix) || !unix_only.contains(name));
    assert_eq!(names.collect::<std::collections::BTreeSet<_>>(), expected_names.collect());

    for dir in cases {
        let name = dir.file_name().unwrap().to_str().unwrap();
        let error = Model::load(&dir).unwrap_err();
        let error = error.to_string().replace(dir.to_str().unwrap(), "{dir}").replace('\\', "/");
        assert_eq!(error, expected[name].as_str().unwrap(), "{name}");
    }
}

fn edit_manifest(dir: &Path, edit: impl FnOnce(&mut Value)) {
    let path = dir.join(MANIFEST);
    let mut manifest = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    edit(&mut manifest);
    fs::write(path, serde_json::to_vec_pretty(&manifest).unwrap()).unwrap();
}

fn replace_head(dir: &Path, bytes: &[u8]) {
    fs::write(dir.join(HEAD), bytes).unwrap();
    // Keep the outer digest valid so both loaders reach the tampered payload.
    edit_manifest(dir, |m| m["head"]["sha256"] = json!(hex::encode(Sha256::digest(bytes))));
}

fn edit_head(dir: &Path, edit: impl FnOnce(&mut Value)) {
    let bytes = fs::read(dir.join(HEAD)).unwrap();
    let end = 8 + u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let mut header = serde_json::from_slice(&bytes[8..end]).unwrap();
    edit(&mut header);
    replace_head(dir, &safetensors(&serde_json::to_vec(&header).unwrap(), &bytes[end..]));
}

fn safetensors(header: &[u8], data: &[u8]) -> Vec<u8> {
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header);
    bytes.extend_from_slice(data);
    bytes
}

fn tests_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests")
}

#[test]
#[ignore = "stages Rust artifacts for the Python oracle generator"]
fn dump_integrity_oracle() {
    let Some(root) = std::env::var_os("SCM_INTEGRITY_ORACLE_DIR").map(PathBuf::from) else {
        return;
    };
    let errors = root.join("errors");
    fs::create_dir(&errors).unwrap();
    stage_integrity_cases(&errors);
    let predictions = root.join("predictions");
    fs::create_dir(&predictions).unwrap();
    stage_prediction_artifacts(&predictions);
    fs::write(root.join("inputs.json"), serde_json::to_vec(&ROWS).unwrap()).unwrap();
}

fn stage_prediction_artifacts(root: &Path) -> Vec<PathBuf> {
    let sample = Sample {
        x: vec![
            -3., 0., -2., 1., -2., -1., -1., 0., -1., 2., -3., 1., 1., -2., 1., 0., 2., 1., 2., -1., 3., 0., 3., 1.,
        ],
        y: vec![0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1],
        width: 2,
        classes: vec!["left".into(), "right".into()],
        val_x: vec![],
        val_y: vec![],
    };
    let targets = [-2., -1., -3., -0.5, 0., -2.5, 0.5, 1., 2., 1.5, 3., 4.];
    let stamp = ArtifactStamp {
        created_at: "2026-01-15T12:00:00Z".into(),
        fingerprint: "0".repeat(64),
        dataset: "synthetic".into(),
        version: "sha256:".to_owned() + &"0".repeat(64),
    };
    let svc = SvcTrainer {
        probability: true,
        ..SvcTrainer::default()
    };
    let mut dirs = Vec::new();
    // The head types vary, but each writer takes the fitted head and the same stamp.
    macro_rules! export {
        ($name:literal, $writer:ident, $fit:expr) => {{
            let dir = root.join($name);
            $writer(&dir, &$fit.unwrap(), &stamp).unwrap();
            dirs.push(dir);
        }};
    }
    export!("logreg", write_artifact, LogregTrainer::default().fit(&sample, 0));
    export!("ridge", write_artifact, RidgeTrainer::default().fit(&sample, 0));
    export!("linear_svc", write_artifact, LinearSvcTrainer::default().fit(&sample, 0));
    export!(
        "linear_svr",
        write_artifact,
        LinearSvrTrainer::default().fit_reg(&sample.x, &targets, sample.width)
    );
    export!("svc", write_svc_artifact, svc.fit(&sample, 0));
    export!(
        "svr",
        write_svr_artifact,
        SvrTrainer::default().fit_reg(&sample.x, &targets, sample.width)
    );
    export!("knn", write_knn_artifact, KnnTrainer::default().fit(&sample, 0));
    export!("prototype", write_prototype_artifact, PrototypeTrainer::default().fit(&sample, 0));
    export!("rf", write_rf_artifact, RandomForestTrainer::default().fit(&sample, 0));
    export!("mlp", write_mlp_artifact, MlpTrainer::default().fit(&sample, 0));
    export!("lightgbm", write_gbdt_artifact, GbdtTrainer::default().fit(&sample, 0));
    export!("xgboost", write_gbdt_artifact, XgbTrainer::default().fit(&sample, 0));

    dirs
}

#[test]
fn rust_artifacts_cross_load_in_python() {
    let root = Scratch::new("cross-load");
    let dirs = stage_prediction_artifacts(&root.0);
    let golden: Value = serde_json::from_slice(GOLDEN).unwrap();
    let expected = &golden["predictions"];
    assert_eq!(golden["boosters_not_imported"], true);
    assert_eq!(dirs.len(), expected.as_object().unwrap().len());
    let x = Array2::from_shape_vec((ROWS.len(), ROWS[0].len()), ROWS.concat()).unwrap();
    for dir in &dirs {
        let family = dir.file_name().unwrap().to_str().unwrap();
        let model = Model::load(dir).unwrap();
        assert_eq!(model.manifest.head.family, family);
        let predictions = model.predict(x.view()).unwrap();
        let want = &expected[family];
        assert_eq!(want["integrity"], "current", "{family}");
        assert_eq!(json!(predictions.labels), want["labels"], "{family}");
        assert_close(family, "scores", &predictions.scores, &want["scores"]);
        if let Some(probabilities) = predictions.probabilities {
            assert_close(family, "probabilities", &probabilities, &want["probabilities"]);
        } else {
            assert!(want["probabilities"].is_null(), "{family}");
        }
    }
}

fn assert_close(family: &str, field: &str, rust: &[Vec<f64>], python: &Value) {
    const ATOL: f64 = 1e-5; // Same tolerance as in parity.rs.
    let python: Vec<Vec<f64>> = serde_json::from_value(python.clone()).unwrap();
    assert_eq!(rust.len(), python.len(), "{family} {field}");
    for (rust_row, python_row) in rust.iter().zip(python) {
        assert_eq!(rust_row.len(), python_row.len(), "{family} {field}");
        for (r, p) in rust_row.iter().zip(python_row) {
            assert!((r - p).abs() <= ATOL, "{family} {field}: Rust {r}, Python {p}");
        }
    }
}
