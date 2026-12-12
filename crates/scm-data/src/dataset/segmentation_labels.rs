//! Decode class indices and aggregate them on the encoder's square input grid.

use scm_core::types::SegmentationSpec;

const INPUT: usize = 224;

/// Append row-major patch labels and majority shares from an 8-bit index PNG.
/// Boundary filtering and sampling only need the majority share. Full class
/// fractions can be recomputed from the source mask if needed.
pub fn append_png_labels(bytes: &[u8], dimensions: (u32, u32), spec: &SegmentationSpec, patch: usize, labels: &mut Vec<u8>, shares: &mut Vec<f32>) -> Result<(), String> {
    let png_error = |err| format!("invalid PNG mask: {err}");
    let mut decoder = png::Decoder::new(std::io::Cursor::new(bytes));
    decoder.set_transformations(png::Transformations::IDENTITY);
    let header = decoder.read_header_info().map_err(png_error)?;
    if header.bit_depth != png::BitDepth::Eight || !matches!(header.color_type, png::ColorType::Indexed | png::ColorType::Grayscale) {
        return Err("mask must be an 8-bit Indexed or Grayscale PNG".into());
    }
    let (w, h) = (header.width, header.height);
    if (w, h) != dimensions {
        return Err(format!("mask size {w}x{h} does not match image size {}x{}", dimensions.0, dimensions.1));
    }
    if patch == 0 || INPUT % patch != 0 {
        return Err(format!("patch size must divide {INPUT}"));
    }
    let mut reader = decoder.read_info().map_err(png_error)?;
    if reader.info().animation_control.is_some() {
        return Err("mask must be a single PNG image".into());
    }
    let mut pixels = vec![0; reader.output_buffer_size().ok_or("PNG mask buffer size overflow")?];
    let frame = reader.next_frame(&mut pixels).map_err(png_error)?;
    reader.finish().map_err(png_error)?;
    let ignore = u8::try_from(spec.ignore_index.unwrap_or(255)).map_err(|_| "ignore index exceeds u8")?;
    let pixels = &pixels[..frame.buffer_size()];
    if let Some(&value) = pixels.iter().find(|&&value| {
        let index = u32::from(value);
        value != ignore && !spec.class_map.contains_key(&index)
    }) {
        return Err(format!("mask has unknown class index {value}"));
    }
    let axis = |size| (0..INPUT).map(move |i| (((2 * i + 1) as u64 * u64::from(size)) / (2 * INPUT) as u64) as usize);
    let columns: Vec<_> = axis(w).collect();
    let rows: Vec<_> = axis(h).map(|y| y * w as usize).collect();
    for ys in rows.chunks_exact(patch) {
        for xs in columns.chunks_exact(patch) {
            let mut counts = [0u32; 256];
            for &y in ys {
                for &x in xs {
                    counts[pixels[y + x] as usize] += 1;
                }
            }
            counts[ignore as usize] = 0;
            let total: u32 = counts.iter().sum();
            if total == 0 {
                labels.push(ignore);
                shares.push(0.0);
            } else {
                let (index, &count) = counts.iter().enumerate().rev().max_by_key(|(_, count)| *count).unwrap();
                labels.push(index as u8);
                shares.push(count as f32 / total as f32);
            }
        }
    }
    Ok(())
}
