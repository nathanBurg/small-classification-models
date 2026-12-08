//! WAV preprocessing for audio encoders.

use std::{
    f64::consts::PI,
    fs::File,
    io::{Cursor, Read, Seek, SeekFrom},
    path::Path,
};

use scm_core::Error;

const EXTENSIBLE: u16 = 0xfffe;
const PCM_GUID: [u8; 16] = [1, 0, 0, 0, 0, 0, 16, 0, 128, 0, 0, 170, 0, 56, 155, 113];
const FLOAT_GUID: [u8; 16] = [3, 0, 0, 0, 0, 0, 16, 0, 128, 0, 0, 170, 0, 56, 155, 113];
// Bound the actual file payload read, including on the crop path.
const MAX_WAV_PREFIX_BYTES: usize = 64 * 1024 * 1024;
// This frame cap applies only when no duration crop is requested.
const MAX_DECODED_FRAMES: usize = 1 << 21;
const MAX_RESAMPLED_SAMPLES: usize = 1 << 21;
const FILTER_HALF_WIDTH: usize = 32;

#[derive(Clone, Copy)]
struct Format {
    tag: u16,
    channels: usize,
    rate: u32,
    block: usize,
    bits: usize,
}

impl Format {
    fn read(bytes: &[u8]) -> Result<Self, Error> {
        let header = bytes.get(..16).ok_or_else(|| invalid("truncated fmt"))?;
        let word = |offset| u16::from_le_bytes([header[offset], header[offset + 1]]);
        Ok(Self {
            tag: word(0),
            channels: usize::from(word(2)),
            rate: le_u32(&header[4..8]),
            block: usize::from(word(12)),
            bits: usize::from(word(14)),
        })
    }

    fn container_width(self) -> Result<usize, Error> {
        if self.channels == 0 || self.block == 0 || self.block % self.channels != 0 {
            return Err(invalid("container width is not a whole number of bytes"));
        }
        let width = self.block / self.channels;
        if self.bits > width * 8 {
            return Err(invalid("bits per sample exceeds the container width"));
        }
        Ok(width)
    }
}

struct Frames {
    start: u64,
    size: usize,
    format: Format,
    width: usize,
    float: bool,
}

fn invalid(message: impl Into<String>) -> Error {
    Error::InvalidInput(message.into())
}

fn le_u32(bytes: &[u8]) -> u32 {
    u32::from_le_bytes(bytes.try_into().unwrap())
}

fn subtype(fmt: &[u8]) -> Result<&[u8], Error> {
    fmt.get(24..40)
        .ok_or_else(|| invalid("truncated extensible fmt"))
}

// Start with the stdlib wave rules. Float, unfamiliar extensible subtypes,
// and PCM whose container width differs from wave's width take the fallback.
fn wav_frames(reader: &mut (impl Read + Seek), len: u64, fallback: bool) -> Result<Frames, Error> {
    let mut riff = [0; 12];
    if len < 12 {
        return Err(invalid("not a RIFF/WAVE file"));
    }
    reader.seek(SeekFrom::Start(0))?;
    reader.read_exact(&mut riff)?;
    if !riff.starts_with(b"RIFF") || &riff[8..12] != b"WAVE" {
        return Err(invalid("not a RIFF/WAVE file"));
    }
    let limit = len.min(u64::from(le_u32(&riff[4..8])) + 8);
    let mut offset = 12;
    let mut first = None;
    let mut last = None;
    while limit.saturating_sub(offset) >= 8 {
        reader.seek(SeekFrom::Start(offset))?;
        let mut chunk = [0; 8];
        reader.read_exact(&mut chunk)?;
        let id = &chunk[..4];
        let size = u64::from(le_u32(&chunk[4..]));
        let start = offset + 8;
        let available = limit - start;
        if fallback && size > available && id != b"data" {
            return Err(invalid("truncated WAV"));
        }
        if id == b"fmt " {
            // The extensible subtype ends at byte 40.
            let mut fmt = [0; 40];
            let count = size.min(available).min(fmt.len() as u64) as usize;
            let payload = &mut fmt[..count];
            reader.read_exact(payload)?;
            let payload = &*payload;
            if first.is_none() {
                first = Some(Format::read(payload)?);
            }
            if !fallback {
                // wave checks the tag after reading 14 bytes, before the bit depth.
                if payload.len() < 14 {
                    return Err(invalid("truncated fmt"));
                }
                match u16::from_le_bytes([payload[0], payload[1]]) {
                    1 => {}
                    3 => return wav_frames(reader, len, true),
                    EXTENSIBLE if subtype(payload)? == PCM_GUID => {}
                    EXTENSIBLE => return wav_frames(reader, len, true),
                    tag => return Err(invalid(format!("unsupported WAV format {tag}"))),
                }
                let format = Format::read(payload)?;
                if format.bits == 0 || format.channels == 0 {
                    return Err(invalid("invalid sample width or channel count"));
                }
            }
            last = Some((fmt, count));
        } else if id == b"data" {
            if size > available {
                return Err(invalid("truncated WAV data"));
            }
            let (Some(first), Some((last, count))) = (first, last) else {
                return Err(invalid("data chunk before fmt chunk"));
            };
            let last = &last[..count];
            let format = Format::read(last)?;
            if first.channels != format.channels {
                return Err(invalid(format!(
                    "fmt nChannels is {} but the decoded channel count is {}",
                    first.channels, format.channels
                )));
            }
            let (width, float) = if fallback {
                fallback_layout(format, last)?
            } else {
                let width = first.container_width()?;
                if width != format.bits.div_ceil(8) {
                    return wav_frames(reader, len, true);
                }
                (width, false)
            };
            return Ok(Frames {
                start,
                size: size as usize,
                format,
                width,
                float,
            });
        }
        offset = start + size + (size & 1);
    }
    Err(invalid("missing fmt or data chunk"))
}

fn fallback_layout(format: Format, fmt: &[u8]) -> Result<(usize, bool), Error> {
    let float = match format.tag {
        1 => false,
        3 => true,
        EXTENSIBLE => match subtype(fmt)? {
            guid if guid == PCM_GUID => false,
            guid if guid == FLOAT_GUID => true,
            _ => return Err(invalid("unsupported extensible WAV subtype")),
        },
        tag => return Err(invalid(format!("unsupported WAV format {tag}"))),
    };
    if float {
        if format.channels == 0 || format.bits != 32 {
            return Err(invalid(
                "IEEE float WAV requires channels and 32-bit samples",
            ));
        }
        Ok((4, true))
    } else {
        Ok((format.container_width()?, false))
    }
}

/// Decode little-endian PCM or IEEE float WAV, returning samples and the header rate.
/// Multichannel files require `mono` and are averaged across channels.
pub fn decode_wav(bytes: &[u8], mono: bool) -> Result<(Vec<f32>, u32), Error> {
    let (samples, rate, _) = decode_wav_prefix(bytes, mono, None)?;
    Ok((samples, rate))
}

fn decode_wav_prefix(
    bytes: &[u8],
    mono: bool,
    crop: Option<(f64, u32)>,
) -> Result<(Vec<f32>, u32, usize), Error> {
    let frames = wav_frames(&mut Cursor::new(bytes), bytes.len() as u64, false)?;
    let start = frames.start as usize;
    decode_frames(frames, mono, crop, |count| Ok(&bytes[start..start + count]))
}

fn decode_frames<B: AsRef<[u8]>>(
    Frames {
        size,
        format,
        width,
        float,
        ..
    }: Frames,
    mono: bool,
    crop: Option<(f64, u32)>,
    read_prefix: impl FnOnce(usize) -> Result<B, Error>,
) -> Result<(Vec<f32>, u32, usize), Error> {
    if format.rate == 0 {
        return Err(invalid("sample rate must be positive"));
    }
    let decode: fn(&[u8]) -> f32 = match (float, width) {
        (true, 4) => |b| f32::from_bits(le_u32(b)),
        (false, 1) => |b| (f32::from(b[0]) - 128.0) / 128.0,
        (false, 2) => |b| f32::from(i16::from_le_bytes([b[0], b[1]])) / 32_768.0,
        (false, 3) => |b| (i32::from_le_bytes([0, b[0], b[1], b[2]]) >> 8) as f32 / 8_388_608.0,
        (false, 4) => |b| le_u32(b) as i32 as f32 / 2_147_483_648.0,
        _ => return Err(invalid(format!("unsupported WAV sample width {width}"))),
    };
    let channels = format.channels;
    if channels > 1 && !mono {
        return Err(invalid(format!(
            "WAV has {channels} channels and mono is false"
        )));
    }
    let frame_size = width * channels;
    let total_frames = size / frame_size;
    if total_frames == 0 {
        return Err(invalid("WAV has no frames"));
    }
    let (frames, decoded) = match crop {
        Some((seconds, target_rate)) => {
            let frames = total_frames.min(head_crop_count(format.rate, seconds)?);
            // Keep the right interpolation endpoint and its filter taps.
            let decoded = match format.rate.cmp(&target_rate) {
                std::cmp::Ordering::Less => frames.saturating_add(1),
                std::cmp::Ordering::Equal => frames,
                // Preserve the full kernel width even for a very short crop.
                std::cmp::Ordering::Greater => {
                    (frames.saturating_add(FILTER_HALF_WIDTH + 1)).max(2 * FILTER_HALF_WIDTH + 1)
                }
            };
            (frames, total_frames.min(decoded))
        }
        None => (total_frames, total_frames),
    };
    if crop.is_none() && decoded > MAX_DECODED_FRAMES {
        return Err(invalid(format!(
            "decoded audio length {decoded} exceeds the cap of {MAX_DECODED_FRAMES} frames"
        )));
    }
    let bytes = read_prefix(decoded * frame_size)?;
    let bytes = bytes.as_ref();
    let samples = if channels == 1 {
        bytes.chunks_exact(width).map(decode).collect()
    } else {
        let mut frame = Vec::with_capacity(channels);
        bytes
            .chunks_exact(frame_size)
            .map(|bytes| {
                frame.clear();
                frame.extend(bytes.chunks_exact(width).map(decode));
                channel_sum(&frame) / channels as f32
            })
            .collect::<Vec<_>>()
    };
    reject_non_finite(&samples, "WAV")?;
    Ok((samples, format.rate, frames))
}

// Match NumPy's float32 pairwise reduction for a contiguous channel axis.
fn channel_sum(frame: &[f32]) -> f32 {
    if frame.len() < 8 {
        return frame.iter().copied().fold(-0.0, |sum, sample| sum + sample);
    }
    let aligned = frame.len() / 8 * 8;
    if frame.len() > 128 {
        let split = frame.len() / 16 * 8;
        return channel_sum(&frame[..split]) + channel_sum(&frame[split..]);
    }
    let mut lanes: [f32; 8] = frame[..8].try_into().unwrap();
    for block in frame[8..aligned].chunks_exact(8) {
        for (lane, sample) in lanes.iter_mut().zip(block) {
            *lane += sample;
        }
    }
    let [a, b, c, d, e, f, g, h] = lanes;
    frame[aligned..]
        .iter()
        .fold(((a + b) + (c + d)) + ((e + f) + (g + h)), |sum, sample| {
            sum + sample
        })
}

/// Reject NaN or infinity and report the first offending sample index.
pub fn reject_non_finite(samples: &[f32], where_: &str) -> Result<(), Error> {
    if let Some(index) = samples.iter().position(|sample| !sample.is_finite()) {
        return Err(invalid(format!(
            "{where_} has non-finite samples at index {index}"
        )));
    }
    Ok(())
}

fn lowpass_kernel(half: usize, ratio: f64) -> Vec<f64> {
    let mut kernel: Vec<_> = (0..=2 * half)
        .map(|i| {
            let offset = i as f64 - half as f64;
            let x = PI * (ratio * offset);
            let sinc = if x == 0.0 { 1.0 } else { x.sin() / x };
            let hamming = 0.54 + 0.46 * (PI * offset / half as f64).cos();
            (ratio * sinc) * hamming
        })
        .collect();
    let gain: f64 = kernel.iter().sum();
    for tap in &mut kernel {
        *tap /= gain;
    }
    kernel
}

fn anti_alias(samples: Vec<f64>, ratio: f64) -> Vec<f64> {
    let half = FILTER_HALF_WIDTH.min((samples.len() - 1) / 2);
    if half == 0 {
        return samples;
    }
    let kernel = lowpass_kernel(half, ratio);
    (0..samples.len())
        .map(|i| {
            let before = half.min(i);
            let after = half.min(samples.len() - 1 - i);
            let taps = kernel[half - after..=half + before].iter().rev();
            samples[i - before..=i + after]
                .iter()
                .zip(taps)
                .map(|(sample, tap)| sample * tap)
                .sum()
        })
        .collect()
}

/// Resample at fixed time steps, low-pass filtering before decimation.
pub fn resample(samples: &[f32], origin: u32, target: u32) -> Result<Vec<f32>, Error> {
    resample_prefix(samples, origin, target, samples.len())
}

fn resample_prefix(
    samples: &[f32],
    origin: u32,
    target: u32,
    frames: usize,
) -> Result<Vec<f32>, Error> {
    if origin == 0 || target == 0 {
        return Err(invalid("sample rate must be positive"));
    }
    let numerator = frames as u128 * u128::from(target);
    let count = (numerator as f64 / f64::from(origin)).round_ties_even();
    if count > MAX_RESAMPLED_SAMPLES as f64 {
        return Err(invalid(format!(
            "resampled audio length {count} exceeds the cap of {MAX_RESAMPLED_SAMPLES} samples"
        )));
    }
    if origin == target {
        return Ok(samples[..frames].to_vec());
    }
    let count = count as usize;
    if count == 0 {
        return Err(invalid("audio is too short to resample"));
    }
    let mut output = Vec::new();
    output
        .try_reserve_exact(count)
        .map_err(|err| invalid(format!("cannot allocate resampled audio: {err}")))?;
    let samples: Vec<_> = samples.iter().copied().map(f64::from).collect();
    let samples = if origin > target {
        anti_alias(samples, f64::from(target) / f64::from(origin))
    } else {
        samples
    };
    let step = f64::from(origin) / f64::from(target);
    let last = samples.len() - 1;
    for i in 0..count {
        let position = i as f64 * step;
        let left = (position as usize).min(last);
        let a = samples[left];
        let fraction = position - left as f64;
        let value = if left == last || fraction == 0.0 {
            a
        } else {
            let b = samples[left + 1];
            let slope = b - a;
            let value = slope * fraction + a;
            if value.is_nan() {
                // NumPy tries the opposite endpoint for non-finite inputs.
                let value = slope * (fraction - 1.0) + b;
                if value.is_nan() && a == b { a } else { value }
            } else {
                value
            }
        };
        output.push(value as f32);
    }
    Ok(output)
}

/// Read a WAV file and resample it to the requested positive rate.
/// If supplied, `max_seconds` limits the decoded prefix at the source rate.
pub fn load_wav(
    path: impl AsRef<Path>,
    mono: bool,
    target_rate: u32,
    max_seconds: Option<f64>,
) -> Result<Vec<f32>, Error> {
    let path = path.as_ref();
    let label = |err| match err {
        Error::Io(err) => Error::Io(std::io::Error::new(
            err.kind(),
            format!("{}: {err}", path.display()),
        )),
        Error::InvalidInput(message) => invalid(format!("audio file {path:?}: {message}")),
        other => other,
    };
    let file = File::open(path).map_err(|err| label(err.into()))?;
    let len = file.metadata().map_err(|err| label(err.into()))?.len();
    load_wav_reader(file, len, mono, target_rate, max_seconds).map_err(label)
}

fn load_wav_reader(
    mut reader: impl Read + Seek,
    len: u64,
    mono: bool,
    target_rate: u32,
    max_seconds: Option<f64>,
) -> Result<Vec<f32>, Error> {
    let frames = wav_frames(&mut reader, len, false)?;
    let start = frames.start;
    let crop = max_seconds.map(|seconds| (seconds, target_rate));
    let (samples, origin, frames) = decode_frames(frames, mono, crop, |count| {
        if count > MAX_WAV_PREFIX_BYTES {
            return Err(invalid(format!(
                "WAV prefix length {count} exceeds the cap of {MAX_WAV_PREFIX_BYTES} bytes"
            )));
        }
        reader.seek(SeekFrom::Start(start))?;
        let mut bytes = vec![0; count];
        reader.read_exact(&mut bytes)?;
        Ok(bytes)
    })?;
    resample_prefix(&samples, origin, target_rate, frames)
}

/// Borrow the head of a clip up to the duration rounded to the nearest even sample count on ties.
pub fn head_crop(samples: &[f32], sample_rate: u32, max_seconds: f64) -> Result<&[f32], Error> {
    let count = head_crop_count(sample_rate, max_seconds)?;
    Ok(&samples[..samples.len().min(count)])
}

fn head_crop_count(sample_rate: u32, max_seconds: f64) -> Result<usize, Error> {
    if !max_seconds.is_finite() || max_seconds <= 0.0 {
        return Err(invalid("max_seconds must be a positive finite number"));
    }
    let count = (f64::from(sample_rate) * max_seconds).round_ties_even();
    if count < 1.0 {
        return Err(invalid("max_seconds is too small for the sample rate"));
    }
    if !count.is_finite() {
        return Err(invalid("max_seconds produces a non-finite sample count"));
    }
    Ok(count as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::{fs, path::PathBuf};

    struct Counting<R> {
        inner: R,
        bytes_read: usize,
    }

    impl<R: Read> Read for Counting<R> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let count = self.inner.read(buf)?;
            self.bytes_read += count;
            Ok(count)
        }
    }

    impl<R: Seek> Seek for Counting<R> {
        fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
            self.inner.seek(pos)
        }
    }

    struct WavFile(PathBuf);

    impl WavFile {
        fn new(name: &str) -> Self {
            Self(std::env::temp_dir().join(format!("scm-wav-{}-{name}.wav", std::process::id())))
        }
    }

    impl Drop for WavFile {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    // Standard 44-byte mono PCM16 WAV header; rate and sizes are overwritten.
    const PCM16_HEADER: [u8; 44] = [
        82, 73, 70, 70, 98, 0, 0, 0, 87, 65, 86, 69, 102, 109, 116, 32, 16, 0, 0, 0, 1, 0, 1, 0,
        128, 187, 0, 0, 0, 119, 1, 0, 2, 0, 16, 0, 100, 97, 116, 97, 62, 0, 0, 0,
    ];

    fn pcm16(rate: u32, frames: usize) -> Vec<u8> {
        let data_size = (2 * frames) as u32;
        let mut bytes = PCM16_HEADER.to_vec();
        bytes[4..8].copy_from_slice(&(36 + data_size).to_le_bytes());
        bytes[24..28].copy_from_slice(&rate.to_le_bytes());
        bytes[28..32].copy_from_slice(&(2 * rate).to_le_bytes());
        bytes[40..44].copy_from_slice(&data_size.to_le_bytes());
        bytes.resize(44 + data_size as usize, 0);
        bytes
    }

    #[test]
    fn crops_wav_larger_than_16_mib() {
        let file = WavFile::new("sparse");
        let mut bytes = pcm16(48_000, 480_001);
        bytes[44 + 2 * 480_000..].copy_from_slice(&i16::MAX.to_le_bytes());
        let (full, rate) = decode_wav(&bytes, true).unwrap();

        // Keep the PCM payload even-sized and leave one byte outside RIFF.
        let riff_end = 16_u32 * 1024 * 1024;
        bytes[4..8].copy_from_slice(&(riff_end - 8).to_le_bytes());
        bytes[40..44].copy_from_slice(&(riff_end - 44).to_le_bytes());
        fs::write(&file.0, bytes).unwrap();
        File::options()
            .write(true)
            .open(&file.0)
            .unwrap()
            .set_len(u64::from(riff_end) + 1)
            .unwrap();

        let cropped = load_wav(&file.0, true, 48_000, Some(10.0)).unwrap();
        assert_eq!(cropped.len(), 480_000);
        assert_eq!(cropped, head_crop(&full, rate, 10.0).unwrap());
        assert_ne!(full[480_000], 0.0);
        assert!(!cropped.contains(&full[480_000]));
    }

    #[test]
    fn cropping_reads_only_the_wav_prefix() {
        let path = WavFile::new("prefix-read");
        let header_size = PCM16_HEADER.len();
        let prefix_frames = 480_000;
        let prefix_bytes = 2 * prefix_frames;
        let mut bytes = pcm16(48_000, prefix_frames + 1);
        bytes[header_size..header_size + 2].copy_from_slice(&i16::MIN.to_le_bytes());
        bytes[header_size + prefix_bytes..].copy_from_slice(&i16::MAX.to_le_bytes());
        let (full, rate) = decode_wav(&bytes, true).unwrap();

        let data_size = 20_u32 * 1024 * 1024;
        let len = u64::from(data_size) + header_size as u64;
        bytes[4..8].copy_from_slice(&((len - 8) as u32).to_le_bytes());
        bytes[40..44].copy_from_slice(&data_size.to_le_bytes());
        fs::write(&path.0, bytes).unwrap();
        File::options()
            .write(true)
            .open(&path.0)
            .unwrap()
            .set_len(len)
            .unwrap();

        let mut reader = Counting {
            inner: File::open(&path.0).unwrap(),
            bytes_read: 0,
        };
        let cropped = load_wav_reader(&mut reader, len, true, 48_000, Some(10.0)).unwrap();
        assert!(
            reader.bytes_read <= header_size + prefix_bytes + 128,
            "cropping read {} bytes",
            reader.bytes_read
        );
        assert_eq!(cropped, head_crop(&full, rate, 10.0).unwrap());
    }

    #[test]
    fn crops_same_rate_wav_at_the_source() {
        let file = WavFile::new("long");
        let mut bytes = pcm16(48_000, 480_001);
        bytes[44 + 2 * 480_000..].copy_from_slice(&i16::MAX.to_le_bytes());
        fs::write(&file.0, bytes).unwrap();

        let full = load_wav(&file.0, true, 48_000, None).unwrap();
        assert_ne!(full[480_000], 0.0);
        let cropped = load_wav(&file.0, true, 48_000, Some(10.0)).unwrap();
        assert_eq!(cropped.len(), 480_000);
        assert_eq!(cropped, head_crop(&full, 48_000, 10.0).unwrap());
    }

    #[test]
    fn cropped_downsampling_preserves_the_filter_boundary() {
        let file = WavFile::new("downsample");
        let mut bytes = pcm16(96_000, 128);
        for (i, sample) in bytes[44..].chunks_exact_mut(2).enumerate() {
            sample.copy_from_slice(&(i as i16 * 128).to_le_bytes());
        }
        fs::write(&file.0, bytes).unwrap();

        let full = load_wav(&file.0, true, 48_000, None).unwrap();
        let cropped = load_wav(&file.0, true, 48_000, Some(2.0 / 96_000.0)).unwrap();
        assert_eq!(cropped, full[..1]);
    }

    #[test]
    fn crops_low_rate_wav_before_resampling() {
        let file = WavFile::new("low-rate");
        fs::write(&file.0, pcm16(1, 2048)).unwrap();

        let cropped = load_wav(&file.0, true, 48_000, Some(10.0)).unwrap();
        assert_eq!(cropped.len(), 480_000);
        let err = load_wav(&file.0, true, 48_000, None).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(message)
            if message.contains("resampled audio length") && message.contains("exceeds the cap")));
    }

    #[test]
    fn rejects_truncated_data_even_when_cropping() {
        let mut bytes = pcm16(48_000, 31);
        bytes[40..44].copy_from_slice(&u32::MAX.to_le_bytes());
        let err = decode_wav_prefix(&bytes, true, Some((10.0, 48_000))).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(message) if message == "truncated WAV data"));
    }

    #[test]
    fn wav_decoding_rejects_zero_sample_rate() {
        let err = decode_wav(&pcm16(0, 31), true).unwrap_err();
        assert!(
            matches!(&err, Error::InvalidInput(message)
            if message.contains("sample rate must be positive")),
            "{err:?}"
        );
    }

    #[test]
    fn resampling_rejects_zero_sample_rates() {
        for (origin, target) in [(0, 48_000), (48_000, 0), (0, 0)] {
            let err = resample(&[1.0], origin, target).unwrap_err();
            assert!(
                matches!(&err, Error::InvalidInput(message)
                if message.contains("sample rate must be positive")),
                "{origin} -> {target}: {err:?}"
            );
        }
    }

    #[test]
    fn caps_decoding_and_same_rate_resampling() {
        let bytes = pcm16(48_000, MAX_DECODED_FRAMES + 1);
        let err = decode_wav(&bytes, true).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(message)
            if message.contains("decoded audio length") && message.contains("exceeds the cap")));
        let samples = vec![0.0; MAX_RESAMPLED_SAMPLES + 1];
        let err = resample(&samples, 48_000, 48_000).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(message)
            if message.contains("resampled audio length") && message.contains("exceeds the cap")));
    }

    #[test]
    fn resampling_rejects_lengths_above_the_cap() {
        let target = MAX_RESAMPLED_SAMPLES as u32 + 1;
        let err = resample(&[0.0], 1, target).unwrap_err();
        assert!(matches!(
            err,
            Error::InvalidInput(message)
                if message.contains(&target.to_string())
                    && message.contains(&MAX_RESAMPLED_SAMPLES.to_string())
        ));
    }

    #[test]
    fn resampling_interpolates_at_fixed_time_steps() {
        assert_eq!(resample(&[0.0, 1.0], 2, 4).unwrap(), [0.0, 0.5, 1.0, 1.0]);
    }

    #[test]
    fn resampled_lengths_round_half_to_even() {
        assert!(resample(&[0.0; 1], 96_000, 48_000).is_err());
        assert_eq!(resample(&[0.0; 3], 96_000, 48_000).unwrap().len(), 2);
        assert_eq!(resample(&[0.0; 5], 96_000, 48_000).unwrap().len(), 2);
    }

    #[test]
    fn lowpass_has_unity_dc_gain() {
        for half in [1, 7, 32] {
            for ratio in [0.01, 0.5, 0.95] {
                let kernel = lowpass_kernel(half, ratio);
                assert_eq!(kernel.len(), 2 * half + 1);
                assert!((kernel.iter().sum::<f64>() - 1.0).abs() < 1e-14);
            }
        }
    }
}
