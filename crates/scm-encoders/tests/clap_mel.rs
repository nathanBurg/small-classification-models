#[path = "common/clap.rs"]
mod clap;

use std::fs;

use scm_core::PreprocessConfig;
use scm_encoders::{
    audio::{head_crop, load_wav},
    mel::{MelConfig, clap_input_features, log_mel_features},
};

#[test]
fn clap_mel_g5() {
    let (spec, root, items) = clap::fixtures();
    let Some(PreprocessConfig::Audio(preprocess)) = &spec.preprocess else {
        panic!("missing audio preprocess");
    };
    let config = MelConfig::try_from(preprocess).unwrap();
    let rate = preprocess.sample_rate.unwrap();
    for item in items {
        let name = item["item_id"].as_str().unwrap();
        let path = root.join(item["raw_input_path"].as_str().unwrap());
        let full = load_wav(&path, true, rate, None).unwrap();
        let wave = load_wav(&path, true, rate, preprocess.max_seconds).unwrap();
        let max_seconds = preprocess.max_seconds.unwrap();
        let wave = head_crop(&wave, rate, max_seconds).unwrap();
        let expected_wave = head_crop(&full, rate, max_seconds).unwrap();
        assert_eq!(wave.len(), expected_wave.len(), "{name} WAV length");
        assert!(
            wave.iter()
                .zip(expected_wave)
                .all(|(actual, expected)| actual.to_bits() == expected.to_bits()),
            "{name} cropped WAV samples differ"
        );
        let features = clap_input_features(&[wave]).unwrap();
        assert_eq!(features.dim(), (1, 1, 1001, 64));
        let single = log_mel_features(wave, &config).unwrap();
        assert_eq!(single.view(), features.slice(ndarray::s![0, 0, .., ..]));
        let file = fs::read(root.join(item["input_features_path"].as_str().unwrap())).unwrap();
        let expected = clap::tensor(&file, "input_features", &[1, 1, 1001, 64]);
        let max_abs = features.iter().zip(expected).fold(0.0_f32, |max, (a, b)| {
            assert!(a.is_finite() && b.is_finite(), "{name}");
            max.max((a - b).abs())
        });
        println!("{name}: mel max-abs={max_abs:.9e}");
        assert!(max_abs <= 1e-4, "{name}: mel max-abs {max_abs}");
    }
}
