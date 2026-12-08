#![cfg(scm_ort_backend)]

use std::{
    env, fs,
    path::{Path, PathBuf},
};

use ndarray::Array4;
use scm_core::{Pooling, PreprocessConfig};
use scm_encoders::{image::preprocess_images, load_encoder, load_registry, lookup_encoder};
use serde_json::{Value, json};

fn tensor(file: &[u8], name: &str, shape: &[usize]) -> Vec<f32> {
    let header_len = u64::from_le_bytes(file[..8].try_into().unwrap()) as usize;
    let data_start = 8 + header_len;
    let header: Value = serde_json::from_slice(&file[8..data_start]).unwrap();
    let entry = &header[name];
    assert_eq!(entry["dtype"], "F32");
    assert_eq!(entry["shape"], json!(shape));
    let offsets = &entry["data_offsets"];
    let start = offsets[0].as_u64().unwrap() as usize;
    let end = offsets[1].as_u64().unwrap() as usize;
    assert_eq!(end - start, shape.iter().product::<usize>() * 4);
    file[data_start + start..data_start + end]
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .collect()
}

struct Metrics {
    max_abs: f64,
    min_cosine: f64,
}

impl Metrics {
    fn new() -> Self {
        Self {
            max_abs: 0.0,
            min_cosine: 1.0,
        }
    }

    fn record(&mut self, actual: impl Iterator<Item = f32>, reference: &[f32]) {
        let (mut dot, mut a2, mut b2) = (0.0, 0.0, 0.0);
        for (a, &b) in actual.zip(reference) {
            let (a, b) = (f64::from(a), f64::from(b));
            assert!(a.is_finite() && b.is_finite());
            self.max_abs = self.max_abs.max((a - b).abs());
            dot += a * b;
            a2 += a * a;
            b2 += b * b;
        }
        assert!(a2 > 0.0 && b2 > 0.0);
        self.min_cosine = self.min_cosine.min(dot / (a2 * b2).sqrt());
    }

    fn report(&self, pooling: &str, path: &str) -> String {
        format!(
            "{pooling} {path}: max-abs={:.9e}, min cosine={:.12}",
            self.max_abs, self.min_cosine
        )
    }
}

#[test]
fn dinov2_small_g3() {
    let Some(model_dir) = env::var_os("SCM_DINOV2_SMALL_DIR")
        .filter(|dir| !dir.is_empty())
        .map(PathBuf::from)
    else {
        eprintln!("SKIP dinov2_small_g3: SCM_DINOV2_SMALL_DIR is unset");
        return;
    };
    if !model_dir.join("model.onnx").is_file() {
        eprintln!(
            "SKIP dinov2_small_g3: no model.onnx in {}",
            model_dir.display()
        );
        return;
    }
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let root = repo.join("tests/golden/encoders/dinov2-small");
    let read_json =
        |name| serde_json::from_slice::<Value>(&fs::read(root.join(name)).unwrap()).unwrap();
    let manifest = read_json("golden_manifest.json");
    let set = read_json("golden_set.json");
    assert_eq!(manifest["encoder"], "dinov2-small");
    assert_eq!(manifest["encoder"], set["encoder"]);
    assert_eq!(manifest["encoder_fingerprint"], set["encoder_fingerprint"]);
    let items = set["items"].as_array().unwrap();
    assert_eq!(items.len(), 6);
    assert_eq!(manifest["item_count"], items.len());
    let registry = load_registry(&repo.join("contracts/encoders.json")).unwrap();
    let base = lookup_encoder(&registry, "dinov2-small").unwrap();
    let Some(PreprocessConfig::Image(preprocess)) = &base.preprocess else {
        panic!("missing image preprocess")
    };
    let width = base.dim as usize;
    let shape = [1, 3, 224, 224];
    let samples: Vec<_> = items
        .iter()
        .map(|item| {
            let read = |key: &str| fs::read(root.join(item[key].as_str().unwrap())).unwrap();
            let raw = read("raw_input_path");
            let jpeg = item["item_id"].as_str().unwrap().ends_with(".jpg");
            let golden = tensor(&read("preprocessed_tensors_path"), "pixel_values", &shape);
            let pixels = preprocess_images(&[&raw], preprocess).unwrap();
            assert_eq!(pixels.shape(), &shape);
            let max_abs = pixels
                .iter()
                .zip(&golden)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            println!("{} pixel_values max-abs={max_abs}", item["item_id"]);
            assert!(
                max_abs
                    <= if jpeg {
                        4.0 / 255.0 / 0.224 + 1e-6
                    } else {
                        1e-5
                    }
            );
            let golden = Array4::from_shape_vec((1, 3, 224, 224), golden).unwrap();
            (raw, jpeg, pixels, golden, read("reference_embedding_path"))
        })
        .collect();

    let mut failures = Vec::new();
    for (kind, name, factor) in [
        (Pooling::Cls, "cls", 1),
        (Pooling::Mean, "mean", 1),
        (Pooling::ClsMean, "cls+mean", 2),
        (Pooling::Gap, "gap", 1),
        (Pooling::Last4, "last4", 4),
        (Pooling::Pooler, "pooler", 1),
        (Pooling::Last4, "last4 subset", 2),
    ] {
        let subset = name == "last4 subset";
        let mut spec = base.clone();
        spec.pooling = kind;
        spec.dim *= factor;
        if subset {
            spec.extra = Some(serde_json::from_value(json!({"last4_layers": [-1, -3]})).unwrap());
        }
        let dim = spec.dim as usize;
        let mut encoder = load_encoder(&spec, &model_dir).unwrap();
        assert_eq!(encoder.embed_images(&[]).unwrap().dim(), (0, dim));
        assert_eq!(
            encoder
                .embed_pixels(&Array4::zeros((0, 3, 224, 224)))
                .unwrap()
                .dim(),
            (0, dim)
        );
        assert!(
            encoder
                .embed_batch(&[""])
                .unwrap_err()
                .to_string()
                .contains("requires a text encoder")
        );
        let (mut strict, mut rust_pixels, mut raw_metrics, mut png_raw) = (
            Metrics::new(),
            Metrics::new(),
            Metrics::new(),
            Metrics::new(),
        );
        for (raw, jpeg, pixels, golden, embeddings) in &samples {
            let expected = if subset {
                let all = tensor(embeddings, "last4", &[4 * width]);
                [&all[3 * width..], &all[width..2 * width]].concat()
            } else {
                tensor(embeddings, name, &[dim])
            };
            let processed = encoder.embed_pixels(pixels).unwrap();
            assert_eq!(processed.dim(), (1, dim));
            rust_pixels.record(processed.iter().copied(), &expected);
            // Pillow and jpeg-decoder differ in RGB decoding. Use the saved
            // JPEG pixels to apply the strict ORT gate independently of decoding.
            if *jpeg {
                let reference_pixels = encoder.embed_pixels(golden).unwrap();
                assert_eq!(reference_pixels.dim(), (1, dim));
                strict.record(reference_pixels.iter().copied(), &expected);
            } else {
                strict.record(processed.iter().copied(), &expected);
            }

            let end_to_end = encoder.embed_images(&[raw]).unwrap();
            assert_eq!(end_to_end.dim(), (1, dim));
            raw_metrics.record(end_to_end.iter().copied(), &expected);
            if !jpeg {
                png_raw.record(end_to_end.iter().copied(), &expected);
            }
        }
        for (path, metrics, abs_gate) in [
            ("embed_pixels (Rust PNG / saved JPEG pixels)", strict, true),
            ("embed_pixels (all Rust pixels)", rust_pixels, false),
            ("embed_images (all raw)", raw_metrics, false),
            ("embed_images (PNG)", png_raw, true),
        ] {
            let report = metrics.report(name, path);
            println!("{report}");
            if metrics.min_cosine < 0.9999 || (abs_gate && metrics.max_abs > 1e-4) {
                failures.push(report);
            }
        }
    }
    assert!(
        failures.is_empty(),
        "G3 thresholds failed:\n{}",
        failures.join("\n")
    );
}
