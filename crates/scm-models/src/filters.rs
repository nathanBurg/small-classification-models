//! Fixed 14-channel filter bank. See `docs/segmentation.md`.

use crate::error::{Error, invalid};

pub const WIDTH: usize = 14;
pub const ENCODER: &str = "pixel-filters";
#[rustfmt::skip]
pub const SPEC: &str = "scm-pixel-filters-v1;intensity;gauss,log,grad@1,2,4;hessian@1,2;radius=round(3*sigma);border=reflect;luma=rec601;scale-norm";

pub fn fingerprint() -> String {
    scm_core::content_hash_text(SPEC)
}

pub fn radius(sigma: f64) -> usize {
    (3.0 * sigma).round() as usize
}

#[rustfmt::skip]
pub fn luminance(rgb: &[[u8; 3]]) -> Vec<f64> {
    rgb.iter().map(|p| (0.299 * f64::from(p[0]) + 0.587 * f64::from(p[1]) + 0.114 * f64::from(p[2])) / 255.0).collect()
}

pub fn bank(gray: &[f64], width: usize, height: usize) -> Result<Vec<f64>, Error> {
    let n = width
        .checked_mul(height)
        .filter(|n| *n > 0 && gray.len() == *n)
        .ok_or_else(|| invalid("grayscale image must be non-empty and width * height"))?;
    if gray.iter().any(|v| !v.is_finite()) {
        return Err(invalid("grayscale image must be finite"));
    }
    let mut maps = vec![Vec::new(); WIDTH];
    maps[0] = gray.to_vec();
    for (index, sigma) in [1.0_f64, 2.0, 4.0].into_iter().enumerate() {
        let (g, d1, d2) = kernels(sigma);
        let ixx = convolve(gray, width, height, &d2, &g);
        let iyy = convolve(gray, width, height, &g, &d2);
        let ix = convolve(gray, width, height, &d1, &g);
        let iy = convolve(gray, width, height, &g, &d1);
        let s2 = sigma * sigma;
        maps[1 + index] = convolve(gray, width, height, &g, &g);
        maps[4 + index] = ixx.iter().zip(&iyy).map(|(a, b)| s2 * (a + b)).collect();
        maps[7 + index] = ix.iter().zip(&iy).map(|(a, b)| sigma * a.hypot(*b)).collect();
        if index < 2 {
            let ixy = convolve(gray, width, height, &d1, &d1);
            let (mut lo, mut hi) = (Vec::with_capacity(n), Vec::with_capacity(n));
            for i in 0..n {
                let (a, b, c) = (s2 * ixx[i], s2 * iyy[i], s2 * ixy[i]);
                let half = 0.5 * (a + b);
                let root = (0.25 * (a - b) * (a - b) + c * c).sqrt();
                lo.push(half - root);
                hi.push(half + root);
            }
            maps[10 + 2 * index] = lo;
            maps[11 + 2 * index] = hi;
        }
    }
    let mut out = vec![0.0; n * WIDTH];
    for i in 0..n {
        for (f, map) in maps.iter().enumerate() {
            out[i * WIDTH + f] = map[i];
        }
    }
    Ok(out)
}

#[rustfmt::skip]
fn kernels(sigma: f64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let r = radius(sigma) as i32;
    let (s2, s4) = (sigma * sigma, sigma.powi(4));
    let (mut g, mut d1, mut d2) = (Vec::new(), Vec::new(), Vec::new());
    for i in -r..=r {
        let x = f64::from(i);
        let e = (-0.5 * x * x / s2).exp();
        g.push(e);
        d1.push(-x / s2 * e);
        d2.push((x * x / s4 - 1.0 / s2) * e);
    }
    let sum: f64 = g.iter().sum();
    let shift = d2.iter().sum::<f64>() / sum / d2.len() as f64;
    for ((weight, first), second) in g.iter_mut().zip(&mut d1).zip(&mut d2) {
        *weight /= sum;
        *first /= sum;
        *second = *second / sum - shift;
    }
    (g, d1, d2)
}

fn reflect(index: i32, n: i32) -> usize {
    if n <= 1 {
        return 0;
    }
    let period = 2 * (n - 1);
    let mut m = index.rem_euclid(period);
    if m >= n {
        m = period - m;
    }
    m as usize
}

#[rustfmt::skip]
fn convolve(src: &[f64], w: usize, h: usize, kx: &[f64], ky: &[f64]) -> Vec<f64> {
    let (rx, ry) = ((kx.len() / 2) as i32, (ky.len() / 2) as i32);
    let mut mid = vec![0.0; w * h];
    for y in 0..h { for x in 0..w {
        mid[y * w + x] = kx.iter().enumerate().map(|(i, &weight)| src[y * w + reflect(x as i32 + i as i32 - rx, w as i32)] * weight).sum();
    } }
    let mut out = vec![0.0; w * h];
    for y in 0..h { for x in 0..w {
        out[y * w + x] = ky.iter().enumerate().map(|(i, &weight)| mid[reflect(y as i32 + i as i32 - ry, h as i32) * w + x] * weight).sum();
    } }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[rustfmt::skip]
    fn constant_image_is_intensity_only_and_repeatable() {
        let gray = vec![0.4; 9];
        let a = bank(&gray, 3, 3).unwrap();
        assert_eq!(a, bank(&gray, 3, 3).unwrap());
        for px in a.chunks(WIDTH) {
            assert_eq!(px[0], 0.4);
            assert!((px[1] - 0.4).abs() < 1e-12 && px[4..].iter().all(|v| v.abs() < 1e-9), "{px:?}");
        }
        assert!(bank(&[], 0, 0).is_err());
        assert_eq!((radius(1.0), radius(4.0), fingerprint().len()), (3, 12, 64));
        let mut line = vec![0.1; 17 * 17];
        for x in 0..17 { line[8 * 17 + x] = 1.0; }
        let rows = bank(&line, 17, 17).unwrap();
        let (on, off) = (8 * 17 * WIDTH, 2 * 17 * WIDTH);
        assert!(rows[on + 4] < rows[off + 4] && rows[on + 10] < rows[off + 10]);
    }
}
