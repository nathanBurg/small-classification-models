use std::{fs, path::Path};

use scm_core::Error;
use scm_encoders::audio::{decode_wav, load_wav, resample};
use serde_json::Value;

#[test]
fn matches_numpy_audio_fixtures() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/audio");
    let cases: Vec<Value> =
        serde_json::from_str(include_str!("fixtures/audio/manifest.json")).unwrap();

    for case in cases {
        let name = case["file"].as_str().unwrap();
        let path = root.join(name);
        let mono = case["mono"].as_bool().unwrap();
        let origin = u32::try_from(case["header_rate"].as_u64().unwrap()).unwrap();
        let target = u32::try_from(case["target_rate"].as_u64().unwrap()).unwrap();
        let bytes = fs::read(&path).unwrap();

        if case["must_error"].as_bool() == Some(true) {
            assert!(
                matches!(
                    load_wav(&path, mono, target, None),
                    Err(Error::InvalidInput(_))
                ),
                "{name} must return InvalidInput"
            );
            continue;
        }

        let (samples, rate) =
            decode_wav(&bytes, mono).unwrap_or_else(|err| panic!("{name}: {err}"));
        assert_eq!(rate, origin, "{name} header rate");
        let actual = resample(&samples, rate, target).unwrap_or_else(|err| panic!("{name}: {err}"));
        assert_eq!(
            actual,
            load_wav(&path, mono, target, None).unwrap(),
            "{name}"
        );

        let expected_bytes = fs::read(root.join(case["expected"].as_str().unwrap())).unwrap();
        let length = usize::try_from(case["expected_length"].as_u64().unwrap()).unwrap();
        assert_eq!(expected_bytes.len(), length * 4, "{name} fixture size");
        assert_eq!(actual.len(), length, "{name} output length");
        let mut max_diff = 0.0_f32;
        for (sample, expected) in actual.into_iter().zip(expected_bytes.chunks_exact(4)) {
            let expected = f32::from_le_bytes(expected.try_into().unwrap());
            assert!(sample.is_finite() && expected.is_finite(), "{name}");
            max_diff = max_diff.max((sample - expected).abs());
        }
        assert!(max_diff <= 1e-6, "{name} max absolute error {max_diff}");
    }
}
