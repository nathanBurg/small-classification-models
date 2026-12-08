//! Log-mel preprocessing for the pinned unfused CLAP HTSAT encoder.

use std::f64::consts::TAU;

use ndarray::{Array2, Array4, Axis};
use scm_core::{AudioPreprocess, Result};

use crate::{audio::reject_non_finite, registry::invalid};

// Pinned processor values from the CLAP ONNX export manifest. SCM head-crops
// before processing, so rand_trunc always takes the short/equal Slaney path.
const SAMPLE_RATE: u32 = 48_000;
const MAX_SAMPLES: usize = 480_000;
const FFT_SIZE: usize = 1024;
const HOP: usize = 480;
const BINS: usize = FFT_SIZE / 2 + 1;
const MELS: usize = 64;
const FRAMES: usize = MAX_SAMPLES / HOP + 1;

/// Preprocessing settings compatible with the pinned CLAP input shape.
#[derive(Clone, Copy)]
pub struct MelConfig {
    pub(crate) sample_rate: u32,
    pub(crate) max_seconds: f64,
}

impl Default for MelConfig {
    fn default() -> Self {
        Self {
            sample_rate: SAMPLE_RATE,
            max_seconds: MAX_SAMPLES as f64 / f64::from(SAMPLE_RATE),
        }
    }
}

impl TryFrom<&AudioPreprocess> for MelConfig {
    type Error = scm_core::Error;

    fn try_from(preprocess: &AudioPreprocess) -> Result<Self> {
        let cfg = Self::default();
        if preprocess.sample_rate != Some(cfg.sample_rate) {
            return Err(invalid("CLAP preprocess.sample_rate must be 48000"));
        }
        if preprocess.max_seconds != Some(cfg.max_seconds) {
            return Err(invalid("CLAP preprocess.max_seconds must be 10"));
        }
        if preprocess.padding.as_deref().unwrap_or("repeatpad") != "repeatpad" {
            return Err(invalid("CLAP preprocess.padding must be repeatpad"));
        }
        Ok(cfg)
    }
}

/// Head-crop a mono waveform at the configured sample rate and return [frames, mel bins] in dB.
pub fn log_mel_features(wave: &[f32], cfg: &MelConfig) -> Result<Array2<f32>> {
    let mut features = Array2::zeros((FRAMES, MELS));
    extract(wave, cfg, 0, |frame, mel, db| features[[frame, mel]] = db)?;
    Ok(features)
}

/// Preprocess 48 kHz mono waveforms into [batch, 1, 1001, 64].
pub fn clap_input_features(waves: &[&[f32]]) -> Result<Array4<f32>> {
    clap_batch(waves, &MelConfig::default())
}

pub(crate) fn clap_batch(waves: &[&[f32]], cfg: &MelConfig) -> Result<Array4<f32>> {
    let mut batch = Array4::zeros((waves.len(), 1, FRAMES, MELS));
    for (index, (wave, mut item)) in waves.iter().zip(batch.axis_iter_mut(Axis(0))).enumerate() {
        extract(wave, cfg, index, |frame, mel, db| {
            item[[0, frame, mel]] = db
        })?;
    }
    Ok(batch)
}

fn repeatpad(wave: &[f32], length: usize) -> Vec<f32> {
    let mut padded = wave.repeat(length / wave.len());
    padded.resize(length, 0.0);
    padded
}

fn extract(
    wave: &[f32],
    cfg: &MelConfig,
    index: usize,
    mut write: impl FnMut(usize, usize, f32),
) -> Result<()> {
    if wave.is_empty() {
        return Err(invalid("encoder clap-htsat audio waveform is empty"));
    }
    reject_non_finite(wave, &format!("audio input {index}"))?;
    let wave = crate::audio::head_crop(wave, cfg.sample_rate, cfg.max_seconds)?;
    let padded = repeatpad(wave, MAX_SAMPLES);
    let (window, twiddles, bank) = &*KERNEL;
    let mut spectrum = [[0.0; 2]; FFT_SIZE];
    let mut power = [0.0; BINS];
    let end = padded.len() as isize - 1;
    for frame in 0..FRAMES {
        for (i, (bin, weight)) in spectrum.iter_mut().zip(window).enumerate() {
            let pos = (frame * HOP + i) as isize - (FFT_SIZE / 2) as isize;
            let reflected = if pos > end { 2 * end - pos } else { pos.abs() };
            *bin = [f64::from(padded[reflected as usize]) * weight, 0.0];
        }
        fft(&mut spectrum, twiddles);
        for (out, &[re, im]) in power.iter_mut().zip(&spectrum) {
            // NumPy stores the FFT as complex64, then computes power in float64.
            *out = f64::from(re as f32).powi(2) + f64::from(im as f32).powi(2);
        }
        for (mel, (start, weights)) in bank.iter().enumerate() {
            let energy: f64 = power[*start..]
                .iter()
                .zip(weights)
                .map(|(bin, weight)| bin * weight)
                .sum();
            // mel_floor and min_value are both 1e-10, with ref=1 and no dB clipping.
            write(frame, mel, (10.0 * energy.max(1e-10).log10()) as f32);
        }
    }
    Ok(())
}

type Kernel = ([f64; FFT_SIZE], Vec<[f64; 2]>, [(usize, Vec<f64>); MELS]);
static KERNEL: std::sync::LazyLock<Kernel> = std::sync::LazyLock::new(|| {
    let window = std::array::from_fn(|i| 0.5 - 0.5 * (TAU * i as f64 / FFT_SIZE as f64).cos());
    (window, roots(FFT_SIZE), filter_bank())
});

// Triangles are built in Hz from evenly spaced Slaney mel points, with
// each triangle scaled by 2 / bandwidth. Store only the nonzero bins.
fn filter_bank() -> [(usize, Vec<f64>); MELS] {
    let logstep = 6.4_f64.ln() / 27.0;
    let low = 50.0 * 3.0 / 200.0;
    let high = 15.0 + (14_000.0_f64 / 1000.0).ln() / logstep;
    let edges: [f64; MELS + 2] = std::array::from_fn(|i| {
        let mel = low + i as f64 * ((high - low) / (MELS + 1) as f64);
        if mel >= 15.0 {
            1000.0 * (logstep * (mel - 15.0)).exp()
        } else {
            200.0 * mel / 3.0
        }
    });
    let bin_hz = f64::from(SAMPLE_RATE) / FFT_SIZE as f64;
    std::array::from_fn(|i| {
        let (left, center, right) = (edges[i], edges[i + 1], edges[i + 2]);
        let start = (left / bin_hz).ceil() as usize;
        let end = (right / bin_hz).floor() as usize;
        let weights = (start..=end)
            .map(|bin| {
                let hz = bin as f64 * bin_hz;
                ((hz - left) / (center - left)).min((right - hz) / (right - center))
                    * (2.0 / (right - left))
            })
            .collect();
        (start, weights)
    })
}

fn roots(n: usize) -> Vec<[f64; 2]> {
    (0..n / 2)
        .map(|k| {
            let (sin, cos) = (-TAU * k as f64 / n as f64).sin_cos();
            [cos, sin]
        })
        .collect()
}

fn fft(data: &mut [[f64; 2]], twiddles: &[[f64; 2]]) {
    let n = data.len();
    for i in 1..n {
        let j = i.reverse_bits() >> (usize::BITS - n.ilog2());
        if i < j {
            data.swap(i, j);
        }
    }
    let mut width = 2;
    while width <= n {
        let half = width / 2;
        for block in data.chunks_exact_mut(width) {
            let (left, right) = block.split_at_mut(half);
            for (k, (a, b)) in left.iter_mut().zip(right).enumerate() {
                let [cos, sin] = twiddles[k * (n / width)];
                let re = b[0] * cos - b[1] * sin;
                let im = b[0] * sin + b[1] * cos;
                *b = [a[0] - re, a[1] - im];
                *a = [a[0] + re, a[1] + im];
            }
        }
        width *= 2;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_naive_dft() {
        let input = [[1., 2.], [3., -1.], [-4., 2.], [7., 8.]];
        let mut actual = input;
        fft(&mut actual, &roots(input.len()));
        for (k, [re, im]) in actual.into_iter().enumerate() {
            let mut expected = [0.0; 2];
            for (t, [a, b]) in input.into_iter().enumerate() {
                let (sin, cos) = (-TAU * (k * t) as f64 / input.len() as f64).sin_cos();
                expected[0] += a * cos - b * sin;
                expected[1] += a * sin + b * cos;
            }
            assert!((re - expected[0]).abs() < 1e-12);
            assert!((im - expected[1]).abs() < 1e-12);
        }
    }

    #[test]
    fn slaney_filter_support_and_sums() {
        let bank = filter_bank();
        assert_eq!(bank[0].0, 2);
        assert_eq!(bank[63].0 + bank[63].1.len(), 299);
        for (_, weights) in &bank {
            assert!(weights.iter().all(|&weight| weight > 0.0));
        }
        // Sums from the pinned Transformers mel_filter_bank.
        for (mel, expected) in [
            (0, 0.020963298065083298),
            (31, 0.020905554364551084),
            (63, 0.021328069730296467),
        ] {
            assert!((bank[mel].1.iter().sum::<f64>() - expected).abs() < 1e-12);
        }
    }

    #[test]
    fn repeatpad_uses_whole_copies() {
        assert_eq!(
            repeatpad(&[1., 2., 3.], 8),
            [1., 2., 3., 1., 2., 3., 0., 0.]
        );
        assert_eq!(repeatpad(&[1.], 3), [1.; 3]);
    }
}
