use scm_core::types::SegmentationSpec;
use scm_data::dataset::segmentation_labels::append_png_labels;

fn aggregate(w: u32, h: u32, patch: usize, pixels: &[u8]) -> (Vec<u8>, Vec<f32>) {
    let mut bytes = Vec::new();
    let mut encoder = png::Encoder::new(&mut bytes, w, h);
    encoder.set_color(png::ColorType::Indexed);
    encoder.set_palette(vec![0; 256 * 3]);
    encoder.write_header().unwrap().write_image_data(pixels).unwrap();
    let spec: SegmentationSpec = serde_json::from_str(r#"{"class_map":{"0":"a","1":"b","2":"c"},"mask_format":"png_indexed"}"#).unwrap();
    let (mut labels, mut shares) = (Vec::new(), Vec::new());
    append_png_labels(&bytes, (w, h), &spec, patch, &mut labels, &mut shares).unwrap();
    (labels, shares)
}

#[test]
fn votes_exclude_ignore_and_break_ties_by_index() {
    let mut pixels = vec![255; 224 * 224];
    pixels[..19].copy_from_slice(&[2, 1, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 2, 0, 2, 2, 0]);
    pixels[14 * 224] = 0;
    let (labels, shares) = aggregate(224, 224, 14, &pixels);
    assert_eq!(labels.len(), 256);
    assert_eq!(&labels[..3], &[1, 2, 255]);
    assert_eq!(&shares[..3], &[0.5, 0.6, 0.0]);
    assert_eq!((labels[16], shares[16]), (0, 1.0));
}

#[test]
fn squashes_non_square_masks_to_patch16_cells() {
    for (w, h, patch_row, patch_col, ys, xs) in [(32, 48, 1, 2, 3..7, 4..7), (40, 900, 1, 2, 66..127, 5..9)] {
        let mut pixels = vec![0; (w * h) as usize];
        for y in ys {
            for x in xs.clone() {
                pixels[(y * w + x) as usize] = 2;
            }
        }
        // Output cell [16,32) × [32,48) samples those source ranges.
        let (labels, shares) = aggregate(w, h, 16, &pixels);
        assert_eq!(labels.len(), 196);
        assert_eq!((labels[patch_row * 14 + patch_col], shares[patch_row * 14 + patch_col]), (2, 1.0));
        assert_eq!((labels[0], shares[0]), (0, 1.0));
    }
}
