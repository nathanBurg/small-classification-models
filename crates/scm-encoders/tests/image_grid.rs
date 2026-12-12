use std::path::Path;

use ndarray::Axis;
use scm_core::types::{SegmentationResize, SegmentationUpsample};
use scm_core::{EncoderSpec, Error, Modality, PreprocessConfig};
use scm_encoders::image::{
    Filter, decode_rgb, normalize, preprocess_images, preprocess_images_squash, resize_pil,
};
use scm_encoders::{load_registry, patch_layout};

fn encoder(name: &str) -> EncoderSpec {
    load_registry(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../contracts/encoders.json"))
        .unwrap()
        .into_iter()
        .find(|spec| spec.name == name)
        .unwrap()
}

#[test]
fn derives_layout_and_segmentation_metadata() {
    for (name, tokens, dim, patch, grid, prefix) in [
        ("dinov2-small", 257, 384, 14, 16, 1),
        ("dinov2-small-reg", 261, 384, 14, 16, 5),
        ("dinov2-base", 257, 768, 14, 16, 1),
        ("dinov3-vits16", 201, 384, 16, 14, 5),
    ] {
        let layout = patch_layout(&encoder(name), 224, 224, tokens, dim).unwrap();
        assert_eq!(layout.patch_size, patch);
        assert_eq!((layout.grid_h, layout.grid_w), (grid, grid));
        assert_eq!(layout.prefix_tokens, prefix);
        assert_eq!(layout.dim, dim);
        let metadata = layout.segmentation_inference().unwrap();
        assert_eq!(
            (metadata.grid_h, metadata.grid_w),
            (grid as u32, grid as u32)
        );
        assert_eq!(metadata.patch_size, patch as u32);
        assert_eq!(metadata.prefix_tokens, prefix as u32);
        assert_eq!(metadata.input_size, 224);
        assert_eq!(metadata.resize, SegmentationResize::Squash);
        assert_eq!(metadata.upsample, SegmentationUpsample::Bilinear);
    }

    let rectangular = patch_layout(&encoder("dinov2-small"), 28, 42, 7, 384).unwrap();
    assert_eq!((rectangular.grid_h, rectangular.grid_w), (2, 3));
    assert!(rectangular.segmentation_inference().is_err());
}

#[test]
fn rejects_invalid_layouts() {
    let mut spec = encoder("dinov2-small-reg");
    let assert_invalid = |result: scm_core::Result<_>, message: &str| match result.unwrap_err() {
        Error::InvalidInput(error) => assert!(error.contains(message), "{error}"),
        other => panic!("expected InvalidInput, got {other}"),
    };
    for (height, width, tokens, dim, message) in [
        (224, 224, 257, 384, "expected 5"),
        (224, 224, 255, 384, "255 tokens for 256 patches"),
        (225, 224, 261, 384, "divisible by 14"),
        (224, 225, 261, 384, "divisible by 14"),
        (0, 224, 261, 384, "positive dimensions"),
        (224, 224, 261, 768, "width 768"),
    ] {
        assert_invalid(patch_layout(&spec, height, width, tokens, dim), message);
    }
    spec.extra
        .as_mut()
        .unwrap()
        .insert("n_register_tokens".into(), 2.into());
    assert_invalid(patch_layout(&spec, 224, 224, 261, 384), "expected 3");
    spec.modality = Modality::Text;
    assert_invalid(patch_layout(&spec, 224, 224, 261, 384), "image encoder");
    assert_invalid(
        patch_layout(&encoder("siglip2-base"), 224, 224, 196, 768),
        "unsupported for encoder siglip2-base",
    );
    let mut spec = encoder("dinov3-vits16");
    assert_invalid(patch_layout(&spec, 224, 224, 197, 384), "expected 5");
    spec.onnx.as_mut().unwrap().outputs = Some(vec!["pooler_output".into()]);
    assert_invalid(patch_layout(&spec, 224, 224, 201, 384), "last_hidden_state");
}

#[test]
fn squashes_the_full_non_square_image() {
    let bytes = include_bytes!("fixtures/image/rgba.png");
    let rgb = decode_rgb(bytes).unwrap();
    assert_eq!(rgb.dimensions(), (37, 23));
    let Some(PreprocessConfig::Image(mut config)) = encoder("dinov2-small").preprocess else {
        panic!("expected image preprocessing");
    };
    for (interp, filter) in [
        (None, Filter::Bicubic),
        (Some("bilinear"), Filter::Bilinear),
    ] {
        config.interp = interp.map(str::to_owned);
        let expected = normalize(&resize_pil(&rgb, 224, 224, filter).unwrap(), &config).unwrap();
        let actual = preprocess_images_squash(&[bytes, bytes], &config, 224).unwrap();
        assert_eq!(actual.dim(), (2, 3, 224, 224));
        for image in actual.axis_iter(Axis(0)) {
            assert_eq!(image, expected);
        }
        let cropped = preprocess_images(&[bytes], &config).unwrap();
        assert_ne!(
            actual.index_axis(Axis(0), 0),
            cropped.index_axis(Axis(0), 0)
        );
    }
    assert_eq!(
        preprocess_images_squash(&[], &config, 224).unwrap().dim(),
        (0, 3, 224, 224)
    );
}

#[cfg(scm_ort_backend)]
mod ort_grid {
    use std::{fs, process};

    use ndarray::Array4;
    use scm_core::Pooling;
    use scm_encoders::load_encoder;

    use super::encoder;

    // Minimal protobuf writer for a float32 ONNX graph with a constant output.
    #[derive(Default)]
    struct Proto(Vec<u8>);

    impl Proto {
        fn varint(&mut self, mut value: u64) {
            while value >= 128 {
                self.0.push((value as u8 & 0x7f) | 0x80);
                value >>= 7;
            }
            self.0.push(value as u8);
        }

        fn integer(&mut self, field: u64, value: u64) {
            self.varint(field << 3);
            self.varint(value);
        }

        fn bytes(&mut self, field: u64, value: &[u8]) {
            self.varint((field << 3) | 2);
            self.varint(value.len() as u64);
            self.0.extend_from_slice(value);
        }

        fn message(&mut self, field: u64, write: impl FnOnce(&mut Self)) {
            let mut child = Self::default();
            write(&mut child);
            self.bytes(field, &child.0);
        }

        fn value_info(&mut self, name: &[u8], dims: &[u64]) {
            self.bytes(1, name);
            self.message(2, |ty| {
                ty.message(1, |tensor| {
                    tensor.integer(1, 1); // FLOAT
                    tensor.message(2, |shape| {
                        for &dim in dims {
                            shape.message(1, |axis| axis.integer(1, dim));
                        }
                    });
                });
            });
        }
    }

    fn model(output_name: &[u8], tokens: u64) -> Vec<u8> {
        let mut model = Proto::default();
        model.integer(1, 8); // IR version
        model.message(8, |opset| opset.integer(2, 13));
        model.message(7, |graph| {
            graph.bytes(2, b"patch-grid-fixture");
            graph.message(5, |initializer| {
                for dim in [2, tokens, 1] {
                    initializer.integer(1, dim);
                }
                initializer.integer(2, 1); // FLOAT
                initializer.bytes(8, output_name);
                let values: Vec<_> = (0..2 * tokens)
                    .flat_map(|index| (index as f32).to_le_bytes())
                    .collect();
                initializer.bytes(9, &values);
            });
            graph.message(11, |input| {
                input.value_info(b"pixel_values", &[2, 3, 224, 224])
            });
            graph.message(12, |output| output.value_info(output_name, &[2, tokens, 1]));
        });
        model.0
    }

    #[test]
    fn grid_entry_points_use_hidden_state_only() {
        let mut spec = encoder("dinov2-small");
        spec.pooling = Pooling::PatchGrid;
        spec.dim = 1;
        let dir = std::env::temp_dir().join(format!("scm-encoder-grid-{}", process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("model.onnx");
        fs::write(&path, model(b"last_hidden_state", 257)).unwrap();

        let mut loaded = load_encoder(&spec, &dir).unwrap();
        let pixels = Array4::zeros((2, 3, 224, 224));
        let encoded = include_bytes!("fixtures/image/rgba.png");
        let grids = loaded.embed_pixel_grids(&pixels).unwrap();
        assert_eq!(
            grids,
            loaded.embed_image_grids(&[encoded, encoded]).unwrap()
        );
        assert_eq!(grids.len(), 2);
        assert_eq!(grids[0].values().dim(), (16, 16, 1));
        assert_eq!(grids[0].values()[[0, 0, 0]], 1.0);
        assert_eq!(grids[1].values()[[15, 15, 0]], 513.0);
        let image_error = loaded.embed_images(&[]).unwrap_err().to_string();
        let pixel_error = loaded.embed_pixels(&pixels).unwrap_err().to_string();
        assert!(image_error.contains("embed_image_grids"));
        assert!(pixel_error.contains("embed_pixel_grids"));
        assert!(loaded.embed_image_grids(&[]).unwrap().is_empty());
        drop(loaded);

        for (name, tokens, expected) in [
            (&b"pooler_output"[..], 257, "missing last_hidden_state"),
            (&b"last_hidden_state"[..], 1, "1 tokens for 256 patches"),
        ] {
            fs::write(&path, model(name, tokens)).unwrap();
            let error = load_encoder(&spec, &dir).unwrap_err().to_string();
            assert!(error.contains(expected), "{error}");
        }
        fs::remove_dir_all(&dir).unwrap();
    }
}
