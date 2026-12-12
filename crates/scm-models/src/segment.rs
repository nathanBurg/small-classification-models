//! Convert row-major patch predictions to original-resolution segmentation masks.

use crate::{Error, error::invalid, linear};
use scm_core::{EncoderSpec, Pooling};
use serde_json::json;

/// Cache layout for flattened patch grids.
pub const GRID_FORMAT: &str = "scm-seg-grid-v1";
/// Side length of the image passed to the patch encoder.
pub const INPUT: usize = 224;

/// Apply the same fingerprint overrides during embedding and artifact loading.
pub fn configure_encoder(spec: &mut EncoderSpec) {
    spec.pooling = Pooling::PatchGrid;
    spec.extra.get_or_insert_with(Default::default).insert(
        "segmentation_embed".into(),
        json!({
            "format": GRID_FORMAT, "resize": "squash", "input_size": INPUT, "storage": "flat_grid_f32",
        }),
    );
}

/// Score a flattened cache row using the saved feature pipeline and patch head.
pub fn predict_mask(model: &crate::Model, row: &[f32], width: u32, height: u32) -> Result<Vec<u8>, Error> {
    let manifest = &model.manifest;
    let layout = manifest
        .inference
        .segmentation
        .as_ref()
        .ok_or_else(|| invalid("missing segmentation layout"))?;
    let grid = (layout.grid_h as usize, layout.grid_w as usize);
    let patches = grid.0.checked_mul(grid.1).ok_or_else(|| invalid("grid size overflow"))?;
    let [encoder] = manifest.encoders.as_slice() else {
        return Err(invalid("segmentation requires one encoder"));
    };
    let features = ndarray::ArrayView2::from_shape((patches, encoder.dim as usize), row)
        .map_err(|_| invalid("cached grid does not match encoder dimensions"))?;
    let batch = model.predict(features.mapv(f64::from).view())?;
    let probabilities = match batch.probabilities {
        Some(probs) => probs,
        // Ridge supplies margins. Use the same binary sigmoid or multiclass softmax as logreg.
        None if manifest.head.family == "ridge" => linear::probs(&batch.scores, batch.scores[0].len() == 1),
        None => return Err(invalid("segmentation head has no class probabilities")),
    };
    let indices = manifest
        .head
        .params
        .get("class_indices")
        .ok_or_else(|| invalid("missing head.params.class_indices"))?;
    let indices: Vec<u32> = serde_json::from_value(indices.clone()).map_err(|_| invalid("invalid head.params.class_indices"))?;
    let classes = &manifest
        .task
        .segmentation
        .as_ref()
        .ok_or_else(|| invalid("missing segmentation class map"))?
        .class_map;
    if let Some(index) = indices.iter().chain(classes.keys()).find(|&&id| id > 255) {
        return Err(invalid(format!("class index {index} exceeds 255 for an 8-bit mask")));
    }
    let names = linear::classes(&manifest.head.params)?;
    if indices.len() != classes.len() || indices.iter().map(|i| classes.get(i)).ne(names.iter().map(Some)) {
        return Err(invalid("head class indices do not match the segmentation class map"));
    }
    mask(&probabilities, grid, (width, height), &indices)
}

// PyTorch F.interpolate(..., mode="bilinear", align_corners=false): map pixel
// centers to patch centers, clamping out-of-bounds samples to the edge.
fn axis(pixel: u32, size: u32, patches: usize) -> (usize, usize, f64) {
    let p = ((pixel as f64 + 0.5) * patches as f64 / size as f64 - 0.5).max(0.0);
    let lo = p as usize;
    (lo, (lo + 1).min(patches - 1), p - lo as f64)
}

fn bilinear(rows: &[Vec<f64>], stride: usize, (y0, y1, dy): (usize, usize, f64), (x0, x1, dx): (usize, usize, f64), out: &mut [f64]) {
    for (c, value) in out.iter_mut().enumerate() {
        let horizontal = |y: usize| rows[y * stride + x0][c] * (1.0 - dx) + rows[y * stride + x1][c] * dx;
        *value = horizontal(y0) * (1.0 - dy) + horizontal(y1) * dy;
    }
}

fn mask(rows: &[Vec<f64>], (h, w): (usize, usize), (width, height): (u32, u32), indices: &[u32]) -> Result<Vec<u8>, Error> {
    if rows.is_empty()
        || h.checked_mul(w) != Some(rows.len())
        || indices.is_empty()
        || rows
            .iter()
            .any(|row| row.len() != indices.len() || row.iter().any(|p| !p.is_finite()))
    {
        return Err(invalid("invalid patch probability grid"));
    }
    // Match the pixel limit of the image decoder used by embed.
    let count = width
        .checked_mul(height)
        .filter(|n| (1..=16 * 1024 * 1024).contains(n))
        .ok_or_else(|| invalid("invalid or oversized mask dimensions"))?;
    let mut pixels = Vec::with_capacity(count as usize);
    // Reuse one pixel's probabilities instead of allocating H * W * C floats.
    let mut pixel = vec![0.0; indices.len()];
    for y in 0..height {
        let vertical = axis(y, height, h);
        for x in 0..width {
            bilinear(rows, w, vertical, axis(x, width, w), &mut pixel);
            pixels.push(indices[linear::argmax(&pixel)] as u8);
        }
    }
    Ok(pixels)
}

/// Encode row-major mask indices as a single-channel 8-bit PNG.
pub fn encode_png(width: u32, height: u32, pixels: &[u8]) -> Result<Vec<u8>, png::EncodingError> {
    let mut bytes = Vec::new();
    let mut encoder = png::Encoder::new(&mut bytes, width, height);
    encoder.set_color(png::ColorType::Grayscale);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header()?;
    writer.write_image_data(pixels)?;
    writer.finish()?;
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grayscale_png_preserves_indices() {
        let bytes = encode_png(3, 1, &[0, 3, 7]).unwrap();
        let mut reader = png::Decoder::new(std::io::Cursor::new(bytes)).read_info().unwrap();
        let mut pixels = [0; 3];
        let info = reader.next_frame(&mut pixels).unwrap();
        assert_eq!((info.color_type, info.bit_depth), (png::ColorType::Grayscale, png::BitDepth::Eight));
        assert_eq!(pixels, [0, 3, 7]);
    }

    #[test]
    fn half_pixel_centers_and_edge_padding() {
        let rows = [vec![0.0], vec![0.25], vec![0.5], vec![0.75]];
        let mut p = [0.0];
        for (y, x, expected) in [(0, 0, 0.0), (1, 1, 0.1875), (1, 2, 0.3125), (3, 3, 0.75)] {
            bilinear(&rows, 2, axis(y, 4, 2), axis(x, 4, 2), &mut p);
            assert_eq!(p[0], expected);
        }
    }

    #[test]
    fn interpolate_before_argmax_and_map_lowest_dense_winner() {
        let rows = [vec![1., 0., 0.], vec![0., 1., 0.], vec![0., 0., 1.]];
        let indices = [0, 3, 7];
        assert_eq!(mask(&rows, (1, 3), (6, 1), &indices).unwrap(), [0, 0, 3, 3, 7, 7]);
        assert_eq!(mask(&rows[1..], (1, 2), (3, 1), &indices).unwrap(), [3, 3, 7]);
        let rows = [vec![0.51, 0.49, 0.], vec![0., 1., 0.]];
        assert_eq!(mask(&rows, (1, 2), (4, 1), &indices).unwrap(), [0, 3, 3, 3]);
    }
}
