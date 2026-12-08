use std::{
    fs,
    path::{Path, PathBuf},
};

use scm_core::types::ImagePreprocess;
use scm_encoders::image::{Filter, decode_rgb, preprocess_images, resize_pil};
use serde_json::Value;

const PNG_FLOAT_BOUND: f32 = 1e-6;
// jpeg-decoder uses different IDCT/chroma upsampling from Pillow's libjpeg-turbo.
// Compare after RGB conversion and each subsequent stage in units of uint8 levels.
const JPEG_RGB_BOUND: u8 = 3;
const JPEG_RESIZE_BOUND: u8 = 3;
const JPEG_GOLDEN_BOUND: u8 = 4;
const MIN_STD: f32 = 0.224;

fn jpeg_float_bound(uint8_bound: u8) -> f32 {
    f32::from(uint8_bound) / 255.0 / MIN_STD + PNG_FLOAT_BOUND
}

fn registry_preprocess(name: &str) -> ImagePreprocess {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../contracts/encoders.json");
    let contract: Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    let encoder = contract["encoders"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["name"] == name)
        .unwrap();
    serde_json::from_value(encoder["preprocess"].clone()).unwrap()
}

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/image")
}

fn compare_rgb(name: &str, stage: &str, actual: &[[u8; 3]], expected: &[u8], bound: u8) {
    assert_eq!(actual.len() * 3, expected.len(), "{name} {stage}");
    let max_abs = actual
        .iter()
        .flatten()
        .zip(expected)
        .map(|(&a, &b)| a.abs_diff(b))
        .max()
        .unwrap();
    println!("{name} {stage} max-abs={max_abs}");
    assert!(max_abs <= bound, "{name} {stage}: {max_abs} > {bound}");
}

fn compare_float(
    name: &str,
    actual: impl ExactSizeIterator<Item = f32>,
    expected: &[u8],
    bound: f32,
) {
    assert_eq!(actual.len() * 4, expected.len(), "{name}");
    let max_abs = actual
        .zip(expected.chunks_exact(4))
        .map(|(a, b)| {
            let diff = (a - f32::from_le_bytes(b.try_into().unwrap())).abs();
            assert!(diff.is_finite(), "{name} contains non-finite values");
            diff
        })
        .fold(0.0_f32, f32::max);
    println!("{name} NCHW max-abs={max_abs}");
    assert!(max_abs <= bound, "{name}: {max_abs} > {bound}");
}

#[test]
fn python_fixtures() {
    let dir = fixture_dir();
    let dinov2 = registry_preprocess("dinov2-small");
    let siglip2 = registry_preprocess("siglip2-base");
    for (name, width, height) in [
        ("rgba.png", 37, 23),
        ("gray.png", 5, 71),
        ("la.png", 37, 23),
        ("palette.png", 37, 23),
        ("one.png", 5, 71),
        ("gray16.png", 11, 7),
        ("color.jpg", 37, 23),
        ("exif.jpg", 37, 23), // Orientation=6 would swap these dimensions.
        ("gray.jpg", 5, 71),
    ] {
        let bytes = fs::read(dir.join(name)).unwrap();
        let rgb = decode_rgb(&bytes).unwrap();
        assert_eq!(rgb.dimensions(), (width, height), "{name}");
        let jpeg = name.ends_with(".jpg");
        let expected = fs::read(dir.join(format!("{name}.rgb"))).unwrap();
        compare_rgb(
            name,
            "decode",
            rgb.pixels(),
            &expected,
            if jpeg { JPEG_RGB_BOUND } else { 0 },
        );

        let mut cases = vec![
            (16, 12, "bicubic", Filter::Bicubic),
            (16, 12, "bilinear", Filter::Bilinear),
        ];
        match name {
            "gray.png" => cases.extend([
                (5, 8, "bicubic", Filter::Bicubic),
                (3, 2, "bicubic", Filter::Bicubic),
                (3, 2, "bilinear", Filter::Bilinear),
            ]),
            "one.png" => cases.push((5, 5, "bicubic", Filter::Bicubic)),
            _ => {}
        }
        for (short, crop, interp, filter) in cases {
            let prefix = format!("{name}.{short}.{crop}.{interp}");
            let (w, h) = (
                short * width / width.min(height),
                short * height / width.min(height),
            );
            let resized = resize_pil(&rgb, w, h, filter).unwrap();
            assert_eq!(resized.dimensions(), (w, h));
            compare_rgb(
                &prefix,
                "resize",
                resized.pixels(),
                &fs::read(dir.join(format!("{prefix}.u8"))).unwrap(),
                if jpeg { JPEG_RESIZE_BOUND } else { 0 },
            );

            let (base, min_std) = if interp == "bilinear" {
                (&siglip2, 0.5)
            } else {
                (&dinov2, MIN_STD)
            };
            let spec = ImagePreprocess {
                resize: Some(short.to_string()),
                crop: Some(crop.to_string()),
                interp: Some(interp.into()),
                ..base.clone()
            };
            let tensor = preprocess_images(&[&bytes], &spec).unwrap();
            assert_eq!(tensor.dim(), (1, 3, crop, crop));
            assert!(tensor.is_standard_layout());
            compare_float(
                &prefix,
                tensor.iter().copied(),
                &fs::read(dir.join(format!("{prefix}.f32"))).unwrap(),
                if jpeg {
                    f32::from(JPEG_RESIZE_BOUND) / 255.0 / min_std + PNG_FLOAT_BOUND
                } else {
                    PNG_FLOAT_BOUND
                },
            );
        }
    }
}

fn pixel_values(file: &[u8], shape: [usize; 4]) -> &[u8] {
    let header_len = u64::from_le_bytes(file[..8].try_into().unwrap()) as usize;
    let data_start = 8 + header_len;
    let header: Value = serde_json::from_slice(&file[8..data_start]).unwrap();
    let tensor = &header["pixel_values"];
    assert_eq!(tensor["dtype"], "F32");
    assert_eq!(tensor["shape"], serde_json::json!(shape));
    let offsets = tensor["data_offsets"].as_array().unwrap();
    let start = offsets[0].as_u64().unwrap() as usize;
    let end = offsets[1].as_u64().unwrap() as usize;
    &file[data_start + start..data_start + end]
}

#[test]
fn dinov2_existing_goldens() {
    let root =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/golden/encoders/dinov2-small");
    let spec = registry_preprocess("dinov2-small");
    let mut files: Vec<_> = fs::read_dir(root.join("raw"))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect();
    files.sort();
    assert_eq!(files.len(), 6);
    for path in files {
        let name = path.file_name().unwrap().to_str().unwrap();
        let golden = root
            .join("tensors")
            .join(path.file_stem().unwrap())
            .with_extension("safetensors");
        let bytes = fs::read(&path).unwrap();
        let tensor = preprocess_images(&[&bytes], &spec).unwrap();
        assert_eq!(tensor.dim(), (1, 3, 224, 224));
        let golden = fs::read(golden).unwrap();
        let bound = if name.ends_with(".jpg") {
            jpeg_float_bound(JPEG_GOLDEN_BOUND)
        } else {
            PNG_FLOAT_BOUND
        };
        compare_float(
            name,
            tensor.iter().copied(),
            pixel_values(&golden, [1, 3, 224, 224]),
            bound,
        );
    }
}

#[test]
fn error_messages() {
    let dir = fixture_dir();
    let bytes = fs::read(dir.join("rgba.png")).unwrap();
    let base = registry_preprocess("dinov2-small");
    for (field, value, expected) in [
        (
            "interp",
            "invalid",
            "unsupported preprocess.interp 'invalid'",
        ),
        (
            "resize",
            "16.0",
            "invalid literal for int() with base 10: '16.0'",
        ),
        (
            "crop",
            "cheese",
            "invalid literal for int() with base 10: 'cheese'",
        ),
        ("resize", "0", "preprocess.resize must be >= 1"),
        ("crop", "-4", "preprocess.crop must be >= 1"),
    ] {
        let mut spec = base.clone();
        let option = match field {
            "interp" => &mut spec.interp,
            "resize" => &mut spec.resize,
            "crop" => &mut spec.crop,
            _ => unreachable!(),
        };
        *option = Some(value.into());
        assert_eq!(
            preprocess_images(&[&bytes], &spec).unwrap_err().to_string(),
            expected
        );
    }
    for spec in [
        ImagePreprocess {
            mean: None,
            ..base.clone()
        },
        ImagePreprocess {
            std: Some(vec![]),
            ..base.clone()
        },
    ] {
        assert_eq!(
            preprocess_images(&[&bytes], &spec).unwrap_err().to_string(),
            "image preprocess requires mean and std"
        );
    }
    for signature in [b"BM".as_slice(), b"GIF89a", b"II*\0", b"RIFF\0\0\0\0WEBP"] {
        assert_eq!(
            decode_rgb(signature).unwrap_err().to_string(),
            "unsupported image format (expected PNG or JPEG)"
        );
    }
    let rgb = decode_rgb(&bytes).unwrap();
    assert!(resize_pil(&rgb, usize::MAX, 16, Filter::Bicubic).is_err());
    assert!(resize_pil(&rgb, 0, 16, Filter::Bilinear).is_err());
    assert!(decode_rgb(&bytes[..24]).is_err());
    assert!(decode_rgb(b"\xff\xd8").is_err());
}

#[test]
fn batches_and_optional_stages() {
    let dir = fixture_dir();
    let a = fs::read(dir.join("gray.png")).unwrap();
    let b = fs::read(dir.join("rgba.png")).unwrap();
    let mut spec = registry_preprocess("dinov2-small");
    spec.resize = Some(" +1_6 ".into());
    spec.crop = Some("12".into());
    spec.interp = None;
    let batch = preprocess_images(&[&a, &b], &spec).unwrap();
    assert_eq!(batch.dim(), (2, 3, 12, 12));
    for (i, bytes) in [&a, &b].into_iter().enumerate() {
        let one = preprocess_images(&[bytes], &spec).unwrap();
        assert_eq!(
            batch.index_axis(ndarray::Axis(0), i),
            one.index_axis(ndarray::Axis(0), 0)
        );
    }
    spec.resize = None;
    spec.crop = None;
    spec.interp = Some("ignored".into());
    assert_eq!(
        preprocess_images(&[&a], &spec).unwrap().dim(),
        (1, 3, 71, 5)
    );
    assert_eq!(
        preprocess_images(&[&a, &b], &spec).unwrap_err().to_string(),
        "all input arrays must have the same shape"
    );
    spec.mean = None;
    assert_eq!(preprocess_images(&[], &spec).unwrap().dim(), (0, 3, 0, 0));
}
