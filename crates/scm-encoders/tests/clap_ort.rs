#![cfg(scm_ort_backend)]

#[path = "common/clap.rs"]
mod clap;

use std::{env, fs, path::Path};

use scm_encoders::{audio::load_wav, load_encoder};

#[test]
fn clap_ort_g5() {
    let Some(model_dir) = env::var_os("SCM_CLAP_HTSAT_DIR").filter(|dir| !dir.is_empty()) else {
        eprintln!("SKIP clap_ort_g5: SCM_CLAP_HTSAT_DIR is unset");
        return;
    };
    let (spec, root, items) = clap::fixtures();
    let paths: Vec<_> = items
        .iter()
        .map(|item| root.join(item["raw_input_path"].as_str().unwrap()))
        .collect();
    let waves: Vec<_> = paths
        .iter()
        .map(|path| load_wav(path, true, 48000, None).unwrap())
        .collect();
    let mut encoder = load_encoder(&spec, Path::new(&model_dir)).unwrap();
    let dim = spec.dim as usize;
    assert_eq!(encoder.embed_audio(&[]).unwrap().dim(), (0, dim));
    assert_eq!(
        encoder.embed_audio_files(&[] as &[&Path]).unwrap().dim(),
        (0, dim)
    );
    assert!(
        encoder
            .embed_audio(&[&[]])
            .unwrap_err()
            .to_string()
            .contains("encoder clap-htsat audio waveform is empty")
    );
    assert!(
        encoder
            .embed_audio(&[&[0.0, f32::NAN]])
            .unwrap_err()
            .to_string()
            .contains("audio input 0 has non-finite samples at index 1")
    );
    let files = encoder.embed_audio_files(&paths).unwrap();
    let inputs: Vec<_> = waves.iter().map(Vec::as_slice).collect();
    let memory = encoder.embed_audio(&inputs).unwrap();
    for (source, embeddings) in [("files", files), ("memory", memory)] {
        assert_eq!(embeddings.dim(), (items.len(), dim));
        for (item, actual) in items.iter().zip(embeddings.rows()) {
            let name = item["item_id"].as_str().unwrap();
            let file =
                fs::read(root.join(item["reference_embedding_path"].as_str().unwrap())).unwrap();
            let expected = clap::tensor(&file, "audio_embeds", &[dim]);
            let (mut dot, mut a2, mut b2, mut max_abs) = (0.0, 0.0, 0.0, 0.0_f64);
            for (&a, b) in actual.iter().zip(expected) {
                let (a, b) = (f64::from(a), f64::from(b));
                assert!(a.is_finite() && b.is_finite(), "{name}");
                dot += a * b;
                a2 += a * a;
                b2 += b * b;
                max_abs = max_abs.max((a - b).abs());
            }
            let cosine = dot / (a2 * b2).sqrt();
            println!("{source} {name}: max-abs={max_abs:.9e}, cosine={cosine:.12}");
            // The raw projections have components on the order of one.
            assert!(max_abs <= 1e-4, "{source} {name}: max-abs {max_abs}");
            assert!(cosine >= 0.9999, "{source} {name}: cosine {cosine}");
        }
    }
}
