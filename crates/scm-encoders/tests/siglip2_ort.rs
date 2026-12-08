#![cfg(scm_ort_backend)]

use std::{env, fs, path::Path};

use scm_core::PreprocessConfig;
use scm_encoders::{
    image::{decode_rgb, preprocess_images},
    load_encoder, load_registry, lookup_encoder,
};
use serde_json::{Value, json};

fn pooler_tensor(file: &[u8], dim: usize) -> Vec<f32> {
    let header_len = u64::from_le_bytes(file[..8].try_into().unwrap()) as usize;
    let data_start = 8 + header_len;
    let header: Value = serde_json::from_slice(&file[8..data_start]).unwrap();
    let tensor = &header["pooler"];
    assert_eq!(tensor["dtype"], "F32");
    assert_eq!(tensor["shape"], json!([dim]));
    assert_eq!(tensor["data_offsets"], json!([0, dim * 4]));
    assert_eq!(file.len() - data_start, dim * 4);
    file[data_start..]
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .collect()
}

#[test]
fn siglip2_base_g3() {
    let Some(model_dir) = env::var_os("SCM_SIGLIP2_BASE_DIR").filter(|dir| !dir.is_empty()) else {
        eprintln!("SKIP siglip2_base_g3: SCM_SIGLIP2_BASE_DIR is unset");
        return;
    };
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let root = repo.join("tests/golden/encoders/siglip2-base");
    let registry = load_registry(&repo.join("contracts/encoders.json")).unwrap();
    let spec = lookup_encoder(&registry, "siglip2-base").unwrap();
    let Some(PreprocessConfig::Image(preprocess)) = &spec.preprocess else {
        panic!("missing image preprocess");
    };
    let manifest: Value =
        serde_json::from_slice(&fs::read(root.join("golden_manifest.json")).unwrap()).unwrap();
    assert_eq!(manifest["encoder"], spec.name);
    assert_eq!(manifest["model_id"], spec.model_id);
    assert_eq!(manifest["revision"], spec.revision);
    assert_eq!(manifest["encoder_fingerprint"], spec.fingerprint().unwrap());
    let items = manifest["items"].as_array().unwrap();
    assert_eq!(items.len(), 5);
    let read = |item: &Value, key: &str| fs::read(root.join(item[key].as_str().unwrap())).unwrap();
    let raw: Vec<_> = items
        .iter()
        .map(|item| read(item, "raw_input_path"))
        .collect();
    let inputs: Vec<_> = raw.iter().map(Vec::as_slice).collect();
    let pixels = preprocess_images(&inputs, preprocess).unwrap();
    assert_eq!(pixels.dim(), (items.len(), 3, 224, 224));
    let mut encoder = load_encoder(spec, Path::new(&model_dir)).unwrap();
    let embeddings = encoder.embed_images(&inputs).unwrap();
    let dim = spec.dim as usize;
    assert_eq!(embeddings.dim(), (items.len(), dim));
    for (row, item) in items.iter().enumerate() {
        let name = item["item_id"].as_str().unwrap();
        let expected_pixels = decode_rgb(&read(item, "pixel_values_path")).unwrap();
        assert_eq!(expected_pixels.dimensions(), (224, 224));
        let mut pixel_max_abs = 0.0_f32;
        for (index, rgb) in expected_pixels.pixels().iter().enumerate() {
            for (channel, &byte) in rgb.iter().enumerate() {
                let expected = (f32::from(byte) / 255.0 - 0.5) / 0.5;
                let actual = pixels[[row, channel, index / 224, index % 224]];
                assert!(actual.is_finite(), "{name} contains non-finite pixels");
                pixel_max_abs = pixel_max_abs.max((actual - expected).abs());
            }
        }
        let expected = pooler_tensor(&read(item, "reference_embedding_path"), dim);
        let (mut dot, mut a2, mut b2, mut max_abs) = (0.0, 0.0, 0.0, 0.0_f64);
        for (&a, b) in embeddings.row(row).iter().zip(expected) {
            let (a, b) = (f64::from(a), f64::from(b));
            assert!(
                a.is_finite() && b.is_finite(),
                "{name} contains non-finite embeddings"
            );
            max_abs = max_abs.max((a - b).abs());
            dot += a * b;
            a2 += a * a;
            b2 += b * b;
        }
        let cosine = dot / (a2 * b2).sqrt();
        println!(
            "{name}: pixel max-abs={pixel_max_abs:.9e}, pooler max-abs={max_abs:.9e}, cosine={cosine:.12}"
        );
        assert!(
            pixel_max_abs <= 1e-5,
            "{name} pixel max-abs {pixel_max_abs}"
        );
        assert!(max_abs <= 1e-4, "{name} pooler max-abs {max_abs}");
        assert!(cosine >= 0.9999, "{name} cosine {cosine}");
    }
}
