//! Convert row-major patch predictions to original-resolution segmentation masks.

use crate::{Error, error::invalid, filters, linear};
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

/// A complete cached embedding grid mapped to the original image's pixel centers.
pub struct PixelGrid {
    rows: Vec<Vec<f64>>,
    grid: (usize, usize),
    size: (usize, usize),
}

impl PixelGrid {
    /// Grid dimensions are (rows, columns), image dimensions are (width, height).
    pub fn new(values: &[f32], grid: (usize, usize), size: (usize, usize)) -> Result<Self, Error> {
        let count = grid
            .0
            .checked_mul(grid.1)
            .filter(|&n| n > 0)
            .ok_or_else(|| invalid("invalid patch grid"))?;
        if values.is_empty() || values.len() % count != 0 || size.0 == 0 || size.1 == 0 {
            return Err(invalid("invalid pixel grid dimensions"));
        }
        let rows = values
            .chunks_exact(values.len() / count)
            .map(|row| row.iter().copied().map(f64::from).collect())
            .collect();
        Ok(Self { rows, grid, size })
    }

    /// Append the filter channels followed by the bilinearly sampled patch channels.
    pub fn append(&self, out: &mut Vec<f64>, pixel: usize, filters: &[f64]) {
        let (w, h) = self.size;
        let y = axis((pixel / w) as u32, h as u32, self.grid.0);
        let x = axis((pixel % w) as u32, w as u32, self.grid.1);
        out.extend_from_slice(filters);
        let start = out.len();
        out.resize(start + self.rows[0].len(), 0.0);
        bilinear(&self.rows, self.grid.1, y, x, &mut out[start..]);
    }

    /// Stream full-resolution features in bounded batches for prediction and refit scoring.
    pub fn batches<'a>(&'a self, bank: &'a [f64]) -> impl Iterator<Item = Vec<f64>> + 'a {
        const BATCH: usize = 4096;
        bank.chunks(BATCH * filters::WIDTH).enumerate().map(|(batch, chunk)| {
            let mut rows = Vec::with_capacity(chunk.len() / filters::WIDTH * (filters::WIDTH + self.rows[0].len()));
            for (i, filters) in chunk.chunks_exact(filters::WIDTH).enumerate() {
                self.append(&mut rows, batch * BATCH + i, filters);
            }
            rows
        })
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

/// Decode one 8-bit grayscale or indexed PNG mask. Palette entries stay as indices.
#[rustfmt::skip]
pub fn read_mask(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>), Error> {
    let mut decoder = png::Decoder::new(std::io::Cursor::new(bytes));
    decoder.set_transformations(png::Transformations::IDENTITY);
    let mut reader = decoder.read_info().map_err(|err| invalid(format!("invalid mask PNG: {err}")))?;
    let (width, height, kind, depth) = { let info = reader.info(); (info.width, info.height, info.color_type, info.bit_depth) };
    if depth != png::BitDepth::Eight || !matches!(kind, png::ColorType::Grayscale | png::ColorType::Indexed) {
        return Err(invalid("mask must be an 8-bit grayscale or indexed PNG"));
    }
    let n = (width as usize).checked_mul(height as usize).ok_or_else(|| invalid("mask size overflow"))?;
    let size = reader.output_buffer_size().ok_or_else(|| invalid("mask is too large"))?;
    let mut buf = vec![0; size];
    let frame = reader.next_frame(&mut buf).map_err(|err| invalid(format!("invalid mask PNG: {err}")))?;
    if frame.width != width || frame.height != height || frame.buffer_size() != n {
        return Err(invalid("mask PNG frame does not match its header"));
    }
    buf.truncate(n);
    Ok((width, height, buf))
}

/// Class indices for each feature row, using the same probability argmax as patch masks.
#[rustfmt::skip]
pub fn predict_rows(model: &crate::Model, rows: &[f64], width: usize) -> Result<Vec<u8>, Error> {
    if width == 0 || rows.is_empty() || rows.len() % width != 0 {
        return Err(invalid("pixel features must be non-empty row-major rows"));
    }
    let view = ndarray::ArrayView2::from_shape((rows.len() / width, width), rows).map_err(|_| invalid("pixel feature shape"))?;
    let batch = model.predict(view)?;
    let probabilities = match batch.probabilities {
        Some(probs) => probs,
        None if model.manifest.head.family == "ridge" => linear::probs(&batch.scores, batch.scores[0].len() == 1),
        None => return Err(invalid("segmentation head has no class probabilities")),
    };
    let indices = class_indices(&model.manifest)?;
    if probabilities.iter().any(|row| row.len() != indices.len() || row.iter().any(|p| !p.is_finite())) {
        return Err(invalid("segmentation probabilities do not match the class map"));
    }
    Ok(probabilities.into_iter().map(|row| indices[linear::argmax(&row)] as u8).collect())
}

#[rustfmt::skip]
fn class_indices(manifest: &scm_core::ModelManifest) -> Result<Vec<u32>, Error> {
    let indices = manifest.head.params.get("class_indices").ok_or_else(|| invalid("missing head.params.class_indices"))?;
    let indices: Vec<u32> = serde_json::from_value(indices.clone()).map_err(|_| invalid("invalid head.params.class_indices"))?;
    let classes = &manifest.task.segmentation.as_ref().ok_or_else(|| invalid("missing segmentation class map"))?.class_map;
    if let Some(index) = indices.iter().chain(classes.keys()).find(|&&id| id > 255) {
        return Err(invalid(format!("class index {index} exceeds 255 for an 8-bit mask")));
    }
    let names = linear::classes(&manifest.head.params)?;
    if indices.len() != classes.len() || indices.iter().map(|i| classes.get(i)).ne(names.iter().map(Some)) {
        return Err(invalid("head class indices do not match the segmentation class map"));
    }
    Ok(indices)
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
    fn combined_rows_preserve_filter_order_then_interpolate_each_channel() {
        let grid = PixelGrid::new(&[0., 10., 4., 14., 8., 18., 12., 22.], (2, 2), (4, 4)).unwrap();
        let bank: Vec<_> = (0..16 * filters::WIDTH).map(|i| i as f64).collect();
        let rows = grid.batches(&bank).next().unwrap();
        assert_eq!(rows.len(), 16 * 16);
        for (row, filters) in rows.chunks_exact(16).zip(bank.chunks_exact(14)) {
            assert_eq!(&row[..14], filters);
        }
        assert_eq!(&rows[14..16], &[0., 10.]);
        assert_eq!(&rows[94..96], &[3., 13.]);
        assert_eq!(&rows[254..], &[12., 22.]);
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
