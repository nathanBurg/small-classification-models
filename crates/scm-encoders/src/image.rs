//! PNG and JPEG preprocessing for image encoders.

use std::{fmt, io::Cursor};

use jpeg_decoder::PixelFormat;
use ndarray::{Array3, Array4};
use png::{BitDepth, ColorType, Transformations};
use scm_core::types::ImagePreprocess;

const MAX_PIXELS: usize = 16 * 1024 * 1024;
const PRECISION_BITS: u32 = 32 - 8 - 2;
const COEFF_SCALE: i32 = 1 << PRECISION_BITS;

/// An image decode or preprocessing error.
#[derive(Debug)]
pub struct Error(String);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

/// Packed RGB pixels in row-major (HWC) order.
#[derive(Clone, Debug)]
pub struct RgbImage {
    width: usize,
    height: usize,
    pixels: Vec<[u8; 3]>,
}

impl RgbImage {
    fn new(width: usize, height: usize, pixels: Vec<[u8; 3]>) -> Self {
        Self {
            width,
            height,
            pixels,
        }
    }

    /// Return the width and height, in pixels.
    pub fn dimensions(&self) -> (usize, usize) {
        (self.width, self.height)
    }

    /// Return the packed RGB pixels, one triplet per pixel.
    pub fn pixels(&self) -> &[[u8; 3]] {
        &self.pixels
    }
}

fn pixel_count(width: usize, height: usize) -> Result<usize, Error> {
    width
        .checked_mul(height)
        .filter(|count| (1..=MAX_PIXELS).contains(count))
        .ok_or_else(|| {
            Error(format!(
                "invalid or oversized image dimensions {width}x{height}"
            ))
        })
}

/// Decode PNG or JPEG to RGB, ignoring transparency and EXIF orientation.
pub fn decode_rgb(bytes: &[u8]) -> Result<RgbImage, Error> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        decode_png(bytes)
    } else if bytes.starts_with(b"\xff\xd8") {
        decode_jpeg(bytes)
    } else {
        Err(Error(
            "unsupported image format (expected PNG or JPEG)".into(),
        ))
    }
}

fn decode_png(bytes: &[u8]) -> Result<RgbImage, Error> {
    let error = |err| Error(format!("PNG decode failed: {err}"));
    let mut decoder = png::Decoder::new(Cursor::new(bytes));
    decoder.set_ignore_text_chunk(true);
    decoder.set_ignore_iccp_chunk(true);
    let header = decoder.read_header_info().map_err(error)?;
    let (width, height) = (header.width as usize, header.height as usize);
    let count = pixel_count(width, height)?;
    let gray16 = header.color_type == ColorType::Grayscale && header.bit_depth == BitDepth::Sixteen;
    if !gray16 {
        decoder.set_transformations(Transformations::normalize_to_color8());
    }

    let mut reader = decoder.read_info().map_err(error)?;
    let size = reader
        .output_buffer_size()
        .ok_or_else(|| Error("oversized PNG output buffer".into()))?;
    let mut data = vec![0; size];
    let frame = reader.next_frame(&mut data).map_err(error)?;
    let data = data
        .get(..frame.buffer_size())
        .ok_or_else(|| Error("invalid PNG frame size".into()))?;
    let mut pixels = Vec::with_capacity(count);
    if gray16 {
        // Pillow opens grayscale 16-bit PNG as I;16 and saturates on conversion.
        pixels.extend(data.chunks_exact(2).map(|p| {
            let gray = u16::from_be_bytes([p[0], p[1]]).min(255) as u8;
            [gray; 3]
        }));
    } else {
        let step = frame.color_type.samples();
        match frame.color_type {
            ColorType::Grayscale | ColorType::GrayscaleAlpha => {
                pixels.extend(data.chunks_exact(step).map(|p| [p[0]; 3]));
            }
            ColorType::Rgb | ColorType::Rgba => {
                pixels.extend(data.chunks_exact(step).map(|p| [p[0], p[1], p[2]]));
            }
            ColorType::Indexed => return Err(Error("unexpanded PNG palette".into())),
        }
    }
    if pixels.len() != count || frame.width as usize != width || frame.height as usize != height {
        return Err(Error("invalid PNG frame dimensions".into()));
    }
    Ok(RgbImage::new(width, height, pixels))
}

fn decode_jpeg(bytes: &[u8]) -> Result<RgbImage, Error> {
    let error = |err| Error(format!("JPEG decode failed: {err}"));
    let mut decoder = jpeg_decoder::Decoder::new(bytes);
    decoder.set_max_decoding_buffer_size(MAX_PIXELS * 4);
    decoder.read_info().map_err(error)?;
    let info = decoder
        .info()
        .ok_or_else(|| Error("missing JPEG header".into()))?;
    let (width, height) = (usize::from(info.width), usize::from(info.height));
    let count = pixel_count(width, height)?;
    let data = decoder.decode().map_err(error)?;
    if data.len() != count * info.pixel_format.pixel_bytes() {
        return Err(Error("invalid JPEG frame size".into()));
    }
    let pixels = match info.pixel_format {
        PixelFormat::L8 => data.into_iter().map(|gray| [gray; 3]).collect(),
        PixelFormat::RGB24 => data.chunks_exact(3).map(|p| [p[0], p[1], p[2]]).collect(),
        PixelFormat::CMYK32 => data
            .chunks_exact(4)
            .map(|p| {
                let ink = |c| (((255 - u16::from(c)) * (255 - u16::from(p[3])) + 127) / 255) as u8;
                [ink(p[0]), ink(p[1]), ink(p[2])]
            })
            .collect(),
        PixelFormat::L16 => return Err(Error("unsupported 16-bit grayscale JPEG".into())),
    };
    Ok(RgbImage::new(width, height, pixels))
}

/// Supported Pillow resize filters.
#[derive(Clone, Copy, Debug)]
pub enum Filter {
    Bilinear,
    Bicubic,
}

impl Filter {
    fn weight(self, x: f64) -> f64 {
        let x = x.abs();
        match self {
            Self::Bilinear => (1.0 - x).max(0.0),
            Self::Bicubic if x < 1.0 => (1.5 * x - 2.5) * x * x + 1.0,
            Self::Bicubic if x < 2.0 => (((x - 5.0) * x + 8.0) * x - 4.0) * -0.5,
            Self::Bicubic => 0.0,
        }
    }
}

/// Resize the full RGB image using Pillow's 8-bit separable resampling.
/// Unchanged axes are skipped. There is no integer reduction pass.
pub fn resize_pil(
    rgb: &RgbImage,
    width: usize,
    height: usize,
    filter: Filter,
) -> Result<RgbImage, Error> {
    pixel_count(width, height)?;
    // Pillow 13 runs the vertical pass first when height shrinks by more than twice
    // as many pixels as width does (ImagingResampleInner).
    let dy = rgb.height as i128 - height as i128;
    let horizontal_first = !(dy > 0 && dy > (rgb.width as i128 - width as i128) * 2);
    let mut out = None;
    for horizontal in [horizontal_first, !horizontal_first] {
        let (size, current) = if horizontal {
            (width, rgb.width)
        } else {
            (height, rgb.height)
        };
        if size != current {
            out = Some(resample(
                out.as_ref().unwrap_or(rgb),
                size,
                filter,
                horizontal,
            )?);
        }
    }
    Ok(out.unwrap_or_else(|| rgb.clone()))
}

// Coefficients and fixed-point rounding follow Pillow libImaging/Resample.c.
fn resample(
    rgb: &RgbImage,
    size: usize,
    filter: Filter,
    horizontal: bool,
) -> Result<RgbImage, Error> {
    let (input, lines, width, height, stride) = if horizontal {
        (rgb.width, rgb.height, size, rgb.height, 1)
    } else {
        (rgb.height, rgb.width, rgb.width, size, rgb.width)
    };
    let mut pixels = vec![[0; 3]; pixel_count(width, height)?];
    let scale = input as f64 / size as f64;
    let inv_filter_scale = 1.0 / scale.max(1.0);
    let support = match filter {
        Filter::Bilinear => 1.0,
        Filter::Bicubic => 2.0,
    } * scale.max(1.0);
    let mut weights = Vec::new();
    let mut coeffs = Vec::new();
    for out in 0..size {
        let center = (out as f64 + 0.5) * scale;
        let start = (center - support + 0.5) as usize;
        let end = ((center + support + 0.5) as usize).min(input);
        weights.clear();
        weights.extend(
            (start..end).map(|x| filter.weight((x as f64 - center + 0.5) * inv_filter_scale)),
        );
        let total: f64 = weights.iter().sum();
        coeffs.clear();
        coeffs.extend(
            weights
                .iter()
                .map(|weight| (weight / total * f64::from(COEFF_SCALE)).round() as i32),
        );

        // Both images have validated dimensions and complete pixel buffers.
        // The outer coordinate stays on the resampled axis and start..end stays in bounds.
        for line in 0..lines {
            let (src, dst) = if horizontal {
                (line * rgb.width, line * width)
            } else {
                (line, line)
            };
            let mut sums = [COEFF_SCALE / 2; 3];
            for (x, &coeff) in (start..end).zip(&coeffs) {
                for (sum, channel) in sums.iter_mut().zip(rgb.pixels[src + x * stride]) {
                    *sum += i32::from(channel) * coeff;
                }
            }
            pixels[dst + out * stride] =
                sums.map(|sum| (sum >> PRECISION_BITS).clamp(0, 255) as u8);
        }
    }
    Ok(RgbImage::new(width, height, pixels))
}

/// Crop a square from the center, padding with black as needed.
pub fn center_crop(rgb: &RgbImage, side: usize) -> Result<RgbImage, Error> {
    let mut pixels = vec![[0; 3]; pixel_count(side, side)?];
    let src_x = rgb.width.saturating_sub(side) / 2;
    let src_y = rgb.height.saturating_sub(side) / 2;
    let dst_x = side.saturating_sub(rgb.width).div_ceil(2);
    let dst_y = side.saturating_sub(rgb.height).div_ceil(2);
    let cols = side.min(rgb.width);
    let rows = side.min(rgb.height);
    for y in 0..rows {
        let src = (src_y + y) * rgb.width + src_x;
        let dst = (dst_y + y) * side + dst_x;
        pixels[dst..dst + cols].copy_from_slice(&rgb.pixels[src..src + cols]);
    }
    Ok(RgbImage::new(side, side, pixels))
}

fn stats(values: &[String]) -> Result<[f32; 3], Error> {
    let parse = |value: &str| {
        value.trim().parse::<f64>().map(|x| x as f32).map_err(|_| {
            Error(format!(
                "could not convert string to float: {}",
                quoted(value)
            ))
        })
    };
    match values {
        [one] => Ok([parse(one)?; 3]),
        [r, g, b] => Ok([parse(r)?, parse(g)?, parse(b)?]),
        _ => Err(Error(
            "image preprocess mean and std must each have one or three values".into(),
        )),
    }
}

/// Scale uint8 by 1/255 in float64, then normalize in float32 and return CHW.
pub fn normalize(rgb: &RgbImage, preprocess: &ImagePreprocess) -> Result<Array3<f32>, Error> {
    let (mean, std) = preprocess
        .mean
        .as_deref()
        .zip(preprocess.std.as_deref())
        .filter(|(mean, std)| !mean.is_empty() && !std.is_empty())
        .ok_or_else(|| Error("image preprocess requires mean and std".into()))?;
    let mean = stats(mean)?;
    let std = stats(std)?;
    Ok(Array3::from_shape_fn(
        (3, rgb.height, rgb.width),
        |(c, y, x)| {
            let value = rgb.pixels[y * rgb.width + x][c];
            let scaled = (f64::from(value) * (1.0 / 255.0)) as f32;
            (scaled - mean[c]) / std[c]
        },
    ))
}

fn quoted(value: &str) -> String {
    let quote = if value.contains('\'') && !value.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut result = String::from(quote);
    for c in value.chars() {
        match c {
            '\n' => result.push_str("\\n"),
            '\r' => result.push_str("\\r"),
            '\t' => result.push_str("\\t"),
            c if c == quote || c == '\\' => {
                result.push('\\');
                result.push(c);
            }
            c if c.is_ascii_control() => result.push_str(&format!("\\x{:02x}", u32::from(c))),
            c => result.push(c),
        }
    }
    result.push(quote);
    result
}

fn parse_size(value: &str, name: &str) -> Result<usize, Error> {
    let trimmed = value.trim();
    let digits = trimmed.strip_prefix(['+', '-']).unwrap_or(trimmed);
    if !digits
        .split('_')
        .all(|group| !group.is_empty() && group.bytes().all(|b| b.is_ascii_digit()))
    {
        let value = quoted(value);
        return Err(Error(format!(
            "invalid literal for int() with base 10: {value}"
        )));
    }
    if trimmed.starts_with('-') || digits.bytes().all(|b| b == b'0' || b == b'_') {
        return Err(Error(format!("preprocess.{name} must be >= 1")));
    }
    digits
        .replace('_', "")
        .parse()
        .map_err(|_| Error(format!("preprocess.{name} is too large")))
}

/// Preprocess a batch of encoded PNG or JPEG images to float32 NCHW.
pub fn preprocess_images(
    images: &[&[u8]],
    preprocess: &ImagePreprocess,
) -> Result<Array4<f32>, Error> {
    preprocess_batch(images, preprocess, false)
}

pub(crate) fn preprocess_batch(
    images: &[&[u8]],
    preprocess: &ImagePreprocess,
    square: bool,
) -> Result<Array4<f32>, Error> {
    let mut data = Vec::new();
    let mut shape = None;
    for &bytes in images {
        let mut rgb = decode_rgb(bytes)?;
        if let Some(resize) = &preprocess.resize {
            let shortest = parse_size(resize, "resize")?;
            let scale_long = |long, short| (shortest as f64 * long as f64 / short as f64) as usize;
            let (width, height) = if square {
                (shortest, shortest)
            } else if rgb.width <= rgb.height {
                (shortest, scale_long(rgb.height, rgb.width))
            } else {
                (scale_long(rgb.width, rgb.height), shortest)
            };
            let filter = resize_filter(preprocess)?;
            rgb = resize_pil(&rgb, width, height, filter)?;
        }
        if let Some(crop) = &preprocess.crop {
            rgb = center_crop(&rgb, parse_size(crop, "crop")?)?;
        }
        let frame = normalize(&rgb, preprocess)?;
        if *shape.get_or_insert(rgb.dimensions()) != rgb.dimensions() {
            return Err(Error("all input arrays must have the same shape".into()));
        }
        data.try_reserve(frame.len())
            .map_err(|err| Error(err.to_string()))?;
        data.extend(frame);
    }
    let (width, height) = shape.unwrap_or_default();
    Array4::from_shape_vec((images.len(), 3, height, width), data)
        .map_err(|err| Error(err.to_string()))
}

fn resize_filter(preprocess: &ImagePreprocess) -> Result<Filter, Error> {
    match preprocess.interp.as_deref() {
        None | Some("" | "bicubic") => Ok(Filter::Bicubic),
        Some("bilinear") => Ok(Filter::Bilinear),
        Some(other) => {
            let name = quoted(other);
            Err(Error(format!("unsupported preprocess.interp {name}")))
        }
    }
}

/// Resize the whole image directly to a square, then normalize to float32 NCHW.
pub fn preprocess_images_squash(
    images: &[&[u8]],
    preprocess: &ImagePreprocess,
    side: usize,
) -> Result<Array4<f32>, Error> {
    pixel_count(side, side)?;
    let filter = resize_filter(preprocess)?;
    let mut data = Vec::new();
    for &bytes in images {
        let rgb = resize_pil(&decode_rgb(bytes)?, side, side, filter)?;
        let frame = normalize(&rgb, preprocess)?;
        data.try_reserve(frame.len())
            .map_err(|err| Error(err.to_string()))?;
        data.extend(frame);
    }
    Array4::from_shape_vec((images.len(), 3, side, side), data)
        .map_err(|err| Error(err.to_string()))
}
