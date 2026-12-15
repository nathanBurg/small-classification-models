//! Shapes, pooling, and error paths for the tiny local ONNX fixture.
//! Expected vectors are `expected.json`, written by `parity.py`.

#![cfg(scm_ort_backend)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process;

use scm_core::{EncoderSpec, Error, Modality, PreprocessConfig};
use scm_encoders::{encoder_info, load_encoder, load_registry, load_text_encoder, lookup_encoder};

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("scm-encoders-{name}-{}", process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn text_spec(name: &str, pooling: &str) -> EncoderSpec {
    let raw = format!(
        r#"{{"schema_version":1,"name":"{name}","modality":"text","model_id":"scm/tiny","revision":"0123456789abcdef0123456789abcdef01234567","pooling":"{pooling}","dim":2,"max_length":16,"dtype":"float32","preprocess":{{"kind":"text","max_length":16}},"backends":["ort"],"license":"apache-2.0","gated":false}}"#
    );
    serde_json::from_str(&raw).unwrap()
}

fn with_prefix(mut spec: EncoderSpec, prefix: &str) -> EncoderSpec {
    if let Some(PreprocessConfig::Text(text)) = &mut spec.preprocess {
        text.prefix = Some(prefix.into());
    }
    spec
}

fn close(got: &ndarray::Array2<f32>, expect: &[[f32; 2]]) {
    assert_eq!(got.dim(), (expect.len(), 2));
    for (row, expected) in got.rows().into_iter().zip(expect) {
        for (value, want) in row.iter().zip(expected) {
            assert!((value - want).abs() < 1e-6, "{value} != {want}");
        }
    }
}

fn expected() -> (Vec<[f32; 2]>, Vec<[f32; 2]>) {
    let value: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(fixtures().join("expected.json")).unwrap())
            .unwrap();
    let rows = |key: &str| {
        value[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| {
                let row = row.as_array().unwrap();
                [
                    row[0].as_f64().unwrap() as f32,
                    row[1].as_f64().unwrap() as f32,
                ]
            })
            .collect()
    };
    (rows("mean"), rows("cls"))
}

#[test]
fn registry_lists_known_ids_and_rejects_unknown() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../contracts/encoders.json");
    let specs = load_registry(&path).unwrap();
    let mini = lookup_encoder(&specs, "minilm-l6").unwrap();
    assert_eq!(mini.dim, 384);
    assert_eq!(mini.modality, Modality::Text);
    let err = lookup_encoder(&specs, "not-an-encoder").unwrap_err();
    assert!(err.to_string().contains("unknown encoder"), "{err}");
}

#[test]
fn registry_rejects_duplicates_and_a_bare_list() {
    let contract = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../contracts/encoders.json");
    let mut value: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&contract).unwrap()).unwrap();
    let first = value["encoders"][0].clone();
    value["encoders"].as_array_mut().unwrap().push(first);
    let dir = scratch("registry");
    let path = dir.join("encoders.json");
    fs::write(&path, serde_json::to_string(&value).unwrap()).unwrap();
    let err = load_registry(&path).unwrap_err();
    assert!(err.to_string().contains("duplicate"), "{err}");
    fs::write(&path, "[1]").unwrap();
    let err = load_registry(&path).unwrap_err();
    assert!(err.to_string().contains("JSON object"), "{err}");
}

#[test]
fn mean_and_cls_match_the_python_fixture() {
    let (mean, cls) = expected();
    let texts = ["hello world", "hello"];
    let mut encoder = load_encoder(&text_spec("tiny", "mean"), &fixtures()).unwrap();
    let got = encoder.embed_batch(&texts).unwrap();
    assert_eq!(got.dim(), (2, 2));
    close(&got, &mean);
    let norm = (f64::from(got[[0, 0]]).powi(2) + f64::from(got[[0, 1]]).powi(2)).sqrt();
    assert!(
        (norm - 1.0).abs() > 0.1,
        "vectors are un-normalized, norm {norm}"
    );
    let mut cls_encoder = load_encoder(&text_spec("tiny", "cls"), &fixtures()).unwrap();
    close(&cls_encoder.embed_batch(&texts).unwrap(), &cls);
    assert_eq!(encoder.embed_batch(&[""; 0]).unwrap().dim(), (0, 2));
    assert_eq!(
        encoder.embed_images(&[]).unwrap_err().to_string(),
        "Invalid input: embed_images requires an image encoder"
    );
}

#[test]
fn token_lengths_ignore_batch_padding_and_keep_order() {
    let mut encoder = load_encoder(&text_spec("tiny", "mean"), &fixtures()).unwrap();
    let lengths = encoder
        .token_lengths(&["hi", "hello world hello hello"])
        .unwrap();
    assert!(lengths[0] < lengths[1], "{lengths:?}");
    assert_eq!(
        encoder
            .token_lengths(&["hello world hello hello", "hi"])
            .unwrap(),
        vec![lengths[1], lengths[0]]
    );
    assert!(encoder.token_lengths(&[] as &[&str]).unwrap().is_empty());
    close(
        &encoder.embed_batch(&["hello world", "hello"]).unwrap(),
        &expected().0,
    );
}

#[test]
fn intra_thread_counts_match_within_tolerance() {
    let spec = text_spec("tiny", "mean");
    let texts = ["hello world", "hi", "hello world hello hello"];
    let mut one = load_text_encoder(&spec, &fixtures(), 1).unwrap();
    let mut four = load_text_encoder(&spec, &fixtures(), 4).unwrap();
    let left = one.embed_batch(&texts).unwrap();
    let right = four.embed_batch(&texts).unwrap();
    assert_eq!(left.dim(), right.dim());
    for (row, other) in left.rows().into_iter().zip(right.rows()) {
        for (a, b) in row.iter().zip(other) {
            assert!((a - b).abs() <= 1e-4, "{a} vs {b}");
        }
    }
}

#[test]
fn query_prefix_is_prepended_before_pooling() {
    let spec = with_prefix(text_spec("tiny", "mean"), "query: ");
    let mut encoder = load_encoder(&spec, &fixtures()).unwrap();
    let got = encoder.embed_batch(&["hello"]).unwrap();
    close(&got, &[[1.625, -0.8125]]);
}

#[test]
fn missing_file_and_wrong_dims() {
    let empty = scratch("missing");
    let err = load_encoder(&text_spec("tiny", "mean"), &empty).unwrap_err();
    match err {
        Error::Io(io) => assert_eq!(io.kind(), std::io::ErrorKind::NotFound),
        other => panic!("{other}"),
    }
    let dir = scratch("tokenizer");
    fs::copy(fixtures().join("tiny.onnx"), dir.join("tiny.onnx")).unwrap();
    let err = load_encoder(&text_spec("tiny", "mean"), &dir).unwrap_err();
    assert!(err.to_string().contains("tokenizer.json"), "{err}");

    let mut fixed = load_encoder(&text_spec("tiny-fixed", "mean"), &fixtures()).unwrap();
    let err = fixed.embed_batch(&["hello world hello"]).unwrap_err();
    assert!(err.to_string().contains("wrong input dims"), "{err}");
}

#[test]
fn tabular_load_is_not_implemented() {
    let mut spec = text_spec("tabular-passthrough", "mean");
    spec.modality = Modality::Tabular;
    spec.dim = 2;
    let info = encoder_info(&spec);
    assert_eq!(info.backend, "tabular");
    assert_eq!(info.backend_version, "1");
    let err = load_encoder(&spec, &fixtures()).unwrap_err();
    assert!(matches!(err, Error::NotImplemented(_)), "{err}");
    assert!(err.to_string().contains("tabular.json"), "{err}");
}

#[test]
fn image_load_validates_preprocess_and_graph_outputs() {
    let registry =
        load_registry(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../contracts/encoders.json"))
            .unwrap();
    let mut spec = lookup_encoder(&registry, "dinov2-small").unwrap().clone();
    spec.name = "tiny".into();
    let err = load_encoder(&spec, &fixtures()).unwrap_err();
    assert!(
        err.to_string()
            .contains("ONNX outputs missing pooler_output, hidden_states_normed_last4"),
        "{err}"
    );

    spec.preprocess = None;
    let err = load_encoder(&spec, &fixtures()).unwrap_err();
    assert!(
        err.to_string().contains("has no image preprocess config"),
        "{err}"
    );
}
