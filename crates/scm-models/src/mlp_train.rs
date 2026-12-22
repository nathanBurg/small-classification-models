//! Full-batch ReLU MLP training and portable artifact export.
use crate::error::invalid;
use crate::{ArtifactStamp, Error, PredictionBatch, Sample, Trainer, linear, train};
use std::collections::HashMap;
use std::path::Path;

const MAX_BYTES: usize = 1024 * 1024 * 1024;

/// Hyperparameters for a one-hidden-layer MLP.
#[derive(Debug, Clone, Copy)]
pub struct MlpTrainer {
    pub hidden: usize,
    pub epochs: usize,
    pub lr: f64,
    /// Training memory cap in bytes. None uses 1 GiB.
    pub max_bytes: Option<usize>,
}

impl Default for MlpTrainer {
    fn default() -> Self {
        Self {
            hidden: 8,
            epochs: 30,
            lr: 0.2,
            max_bytes: None,
        }
    }
}

/// Row-major initial weights, with zero biases. Only observed classes have rows in `w2`.
#[derive(Debug)]
pub struct MlpInit {
    pub w1: Vec<f64>,
    pub w2: Vec<f64>,
}

/// Fitted head with input and target scaling folded into its affine layers.
#[derive(Debug)]
pub struct MlpHead {
    weights: MlpInit,
    b1: Vec<f64>,
    b2: Vec<f64>,
    classes: Vec<String>,
    width: usize,
    n_train: usize,
    n_val: Option<u32>,
    trainer: MlpTrainer,
}

impl Trainer for MlpTrainer {
    type Head = MlpHead;

    fn fit(&self, sample: &Sample, seed: i64) -> Result<MlpHead, Error> {
        self.fit_class(sample, seed, None)
    }
}

impl MlpTrainer {
    /// Fit a classifier using supplied initial weights in observed class order.
    pub fn fit_from_init(&self, sample: &Sample, init: MlpInit) -> Result<MlpHead, Error> {
        self.fit_class(sample, 0, Some(init))
    }

    /// Fit a scalar regressor on row-major inputs.
    pub fn fit_reg(&self, x: &[f64], y: &[f64], width: usize, seed: i64) -> Result<MlpHead, Error> {
        self.fit_inner(x, width, Targets::Regression(y), seed, None)
    }

    /// Fit a scalar regressor using supplied initial weights.
    pub fn fit_reg_from_init(&self, x: &[f64], y: &[f64], width: usize, init: MlpInit) -> Result<MlpHead, Error> {
        self.fit_inner(x, width, Targets::Regression(y), 0, Some(init))
    }

    fn fit_class(&self, sample: &Sample, seed: i64, init: Option<MlpInit>) -> Result<MlpHead, Error> {
        let k = sample.classes.len();
        if sample.width.checked_mul(sample.y.len()) != Some(sample.x.len())
            || sample.width.checked_mul(sample.val_y.len()) != Some(sample.val_x.len())
        {
            return Err(invalid("invalid or oversized mlp classification shape"));
        }
        train::check(sample, 1.0)?;
        let present = train::present_classes(&sample.y, k);
        // Python's sweep refuses single-class folds for every family (SINGLE_CLASS_FOLD),
        // so the trial fails instead of fitting NumpyMlp's degenerate one-output model.
        if present.len() < 2 {
            return Err(invalid("single-class training fold"));
        }
        let coded = train::map_labels(&sample.y, &present);
        let mut head = self.fit_inner(
            &sample.x,
            sample.width,
            Targets::Classification(&coded, present.len(), k),
            seed,
            init,
        )?;
        if k != present.len() {
            let mut weights = vec![0.0; k * self.hidden];
            let mut bias = vec![-1.0e30; k];
            for (i, class) in present.into_iter().enumerate() {
                weights[class * self.hidden..(class + 1) * self.hidden]
                    .copy_from_slice(&head.weights.w2[i * self.hidden..(i + 1) * self.hidden]);
                bias[class] = head.b2[i];
            }
            head.weights.w2 = weights;
            head.b2 = bias;
        }
        head.classes.clone_from(&sample.classes);
        head.n_val = u32::try_from(sample.val_y.len()).ok().filter(|n| *n > 0);
        Ok(head)
    }

    fn check_memory(&self, n: usize, d: usize, k: usize) -> Result<(), Error> {
        let [n, d, h, k] = [n, d, self.hidden, k].map(|size| size as u128);
        // Include the gathered input, standardization, forward/backward buffers,
        // targets, and a second output layer for absent-class padding.
        let row = 2 * d + 2 * h + k + 1;
        let layers = h.saturating_mul(d + 1).saturating_add(k.saturating_mul(h + 1).saturating_mul(2));
        let estimate = n
            .saturating_mul(row)
            .saturating_add(layers)
            .saturating_add(2 * d + k)
            .saturating_mul(std::mem::size_of::<f64>() as u128);
        let cap = self.max_bytes.unwrap_or(MAX_BYTES);
        if estimate > cap as u128 {
            return Err(invalid(format!(
                "mlp training memory estimate {estimate} bytes exceeds cap {cap} bytes"
            )));
        }
        Ok(())
    }

    fn fit_inner(&self, x: &[f64], d: usize, targets: Targets<'_>, seed: i64, init: Option<MlpInit>) -> Result<MlpHead, Error> {
        let h = self.hidden;
        let (n, k, outputs) = match targets {
            Targets::Regression(y) => (y.len(), 1, 1),
            Targets::Classification(y, k, outputs) => (y.len(), k, outputs),
        };
        if h == 0 || self.epochs == 0 || self.lr <= 0.0 || !self.lr.is_finite() || seed < 0 {
            return Err(invalid(
                "mlp requires positive hidden, epochs and finite lr, and a nonnegative seed",
            ));
        }
        if n == 0 || d == 0 || d.checked_mul(n) != Some(x.len()) {
            return Err(invalid("x must be [n, width] and y [n]"));
        }
        self.check_memory(n, d, outputs)?;
        finite(x)?;
        let (x, center, spread) = standardize(x, d)?;
        let (regression_goals, y_center, y_spread) = match targets {
            Targets::Regression(y) => {
                finite(y)?;
                let (scaled, center, spread) = standardize(y, 1)?;
                (scaled, center[0], spread[0])
            }
            Targets::Classification(..) => (Vec::new(), 0.0, 1.0),
        };
        let MlpInit { mut w1, mut w2 } = init.unwrap_or_else(|| {
            let mut rng = Normal(seed as u64);
            MlpInit {
                w1: rng.weights(h, d),
                w2: rng.weights(k, h),
            }
        });
        if w1.len() != h * d || w2.len() != k * h {
            return Err(invalid("mlp initial weight shape mismatch"));
        }
        finite(&w1)?;
        finite(&w2)?;
        let mut b1 = vec![0.0; h];
        let mut b2 = vec![0.0; k];
        let mut hidden = vec![0.0; n * h];
        let mut residual = vec![0.0; n * k];
        let mut backward = vec![0.0; n * h];
        let step = self.lr / n as f64;
        for _ in 0..self.epochs {
            for (row, act) in x.chunks_exact(d).zip(hidden.chunks_exact_mut(h)) {
                affine(row, &w1, &b1, act);
                finite(act)?;
                act.iter_mut().for_each(|v| *v = v.max(0.0));
            }
            for (i, (act, out)) in hidden.chunks_exact(h).zip(residual.chunks_exact_mut(k)).enumerate() {
                affine(act, &w2, &b2, out);
                finite(out)?;
                match targets {
                    Targets::Classification(y, ..) => {
                        out.copy_from_slice(&linear::softmax(out));
                        out[y[i]] -= 1.0;
                    }
                    Targets::Regression(_) => out[0] -= regression_goals[i],
                }
                out.iter_mut().for_each(|v| *v *= step);
            }
            update(&mut w2, &mut b2, &hidden, &residual, h);
            // NumPy backpropagates through the weights after the output update.
            for ((res, act), back) in residual
                .chunks_exact(k)
                .zip(hidden.chunks_exact(h))
                .zip(backward.chunks_exact_mut(h))
            {
                for (j, value) in back.iter_mut().enumerate() {
                    *value = res.iter().zip(w2.iter().skip(j).step_by(h)).map(|(r, w)| r * w).sum::<f64>() * f64::from(act[j] > 0.0);
                }
            }
            update(&mut w1, &mut b1, &x, &backward, d);
        }
        for (weights, bias) in w1.chunks_exact_mut(d).zip(&mut b1) {
            for (w, s) in weights.iter_mut().zip(&spread) {
                *w /= s;
            }
            *bias -= dot(weights, &center);
        }
        if matches!(targets, Targets::Regression(_)) {
            w2.iter_mut().for_each(|w| *w *= y_spread);
            b2[0] = b2[0] * y_spread + y_center;
        }
        for values in [&w1, &b1, &w2, &b2] {
            finite(values)?;
        }
        Ok(MlpHead {
            weights: MlpInit { w1, w2 },
            b1,
            b2,
            classes: Vec::new(),
            width: d,
            n_train: n,
            n_val: None,
            trainer: *self,
        })
    }
}

enum Targets<'a> {
    Regression(&'a [f64]),
    Classification(&'a [usize], usize, usize),
}

fn bounded(a: usize, b: usize) -> bool {
    a.checked_mul(b).is_some_and(|n| n <= 8 * 1024 * 1024)
}

fn finite(values: &[f64]) -> Result<(), Error> {
    if values.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(Error::NonFinite("non-finite mlp values"))
    }
}

type Standardized = (Vec<f64>, Vec<f64>, Vec<f64>);

fn standardize(x: &[f64], d: usize) -> Result<Standardized, Error> {
    let n = (x.len() / d) as f64;
    let center: Vec<_> = (0..d).map(|j| x[j..].iter().step_by(d).sum::<f64>() / n).collect();
    let mut normed: Vec<_> = x.iter().zip(center.iter().cycle()).map(|(v, c)| v - c).collect();
    let spread: Vec<_> = (0..d)
        .map(|j| {
            let variance = normed[j..].iter().step_by(d).map(|v| v * v).sum::<f64>() / n;
            let std = variance.sqrt();
            if std < 1e-6 { 1.0 } else { std }
        })
        .collect();
    finite(&spread)?;
    for (v, s) in normed.iter_mut().zip(spread.iter().cycle()) {
        *v /= s;
    }
    Ok((normed, center, spread))
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn affine(row: &[f64], w: &[f64], b: &[f64], out: &mut [f64]) {
    for ((weights, bias), value) in w.chunks_exact(row.len()).zip(b).zip(out) {
        *value = dot(row, weights) + bias;
    }
}

fn update(w: &mut [f64], b: &mut [f64], x: &[f64], grad: &[f64], d: usize) {
    let outputs = b.len();
    for (i, weights) in w.chunks_exact_mut(d).enumerate() {
        for (j, weight) in weights.iter_mut().enumerate() {
            *weight -= grad[i..]
                .iter()
                .step_by(outputs)
                .zip(x[j..].iter().step_by(d))
                .map(|(g, v)| g * v)
                .sum::<f64>();
        }
    }
    for (i, bias) in b.iter_mut().enumerate() {
        *bias -= grad[i..].iter().step_by(outputs).sum::<f64>();
    }
}

// SplitMix64 uniforms with a Box–Muller transform.
struct Normal(u64);

impl Normal {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((z ^ (z >> 31)) >> 12) as f64 * (1.0 / (1_u64 << 52) as f64)
    }

    fn weights(&mut self, outputs: usize, inputs: usize) -> Vec<f64> {
        let scale = (inputs as f64).sqrt().recip();
        (0..outputs * inputs)
            .map(|_| scale * (-2.0 * (1.0 - self.uniform()).ln()).sqrt() * (std::f64::consts::TAU * self.uniform()).cos())
            .collect()
    }
}

impl MlpHead {
    /// Hidden and output widths of the exported layers.
    pub fn tensor_dimensions(&self) -> (usize, usize) {
        (self.b1.len(), self.b2.len())
    }

    /// Predict class labels and probabilities, or scalar regression scores.
    pub fn predict(&self, x: &[f64], width: usize) -> Result<PredictionBatch, Error> {
        if width != self.width || x.is_empty() || x.len() % width != 0 || !bounded(x.len() / width, self.b2.len()) {
            return Err(invalid("invalid or oversized mlp prediction shape"));
        }
        finite(x)?;
        score(x, width, (&self.weights.w1, &self.b1), (&self.weights.w2, &self.b2), &self.classes)
    }
}

pub(crate) fn score(
    x: &[f64],
    width: usize,
    first: (&[f64], &[f64]),
    second: (&[f64], &[f64]),
    classes: &[String],
) -> Result<PredictionBatch, Error> {
    let mut hidden = vec![0.0; first.1.len()];
    let mut scores = Vec::new();
    let mut labels = Vec::new();
    for row in x.chunks_exact(width) {
        affine(row, first.0, first.1, &mut hidden);
        finite(&hidden)?;
        hidden.iter_mut().for_each(|v| *v = v.max(0.0));
        let mut out = vec![0.0; second.1.len()];
        affine(&hidden, second.0, second.1, &mut out);
        finite(&out)?;
        if !classes.is_empty() {
            labels.push(classes[linear::argmax(&out)].clone());
            out = linear::softmax(&out);
        }
        scores.push(out);
    }
    Ok(PredictionBatch {
        label_sets: Vec::new(),
        labels,
        probabilities: (!classes.is_empty()).then(|| scores.clone()),
        scores,
    })
}

/// Write a standalone portable MLP artifact.
pub fn write_mlp_artifact(dir: &Path, head: &MlpHead, stamp: &ArtifactStamp) -> Result<(), Error> {
    write_mlp_sweep_artifact(dir, head, stamp, None, None, None)
}

/// Write a portable MLP with optional sweep feature pipeline and task metadata.
/// Hyperparameters equal to the trainer defaults are treated as omitted trial parameters.
pub fn write_mlp_sweep_artifact(
    dir: &Path,
    head: &MlpHead,
    stamp: &ArtifactStamp,
    features: Option<(&crate::Pipeline, usize)>,
    task: Option<&scm_core::TaskSpec>,
    pair_width: Option<usize>,
) -> Result<(), Error> {
    use serde_json::json;
    let regression = head.classes.is_empty();
    let link = if regression { "identity" } else { "softmax" };
    let mut params = HashMap::from([("activations".into(), json!(["relu"])), ("output_link".into(), json!(link))]);
    let defaults = MlpTrainer::default();
    let trainer = head.trainer;
    for (key, actual, default) in [
        ("hidden", json!(trainer.hidden), json!(defaults.hidden)),
        ("epochs", json!(trainer.epochs), json!(defaults.epochs)),
        ("lr", json!(trainer.lr), json!(defaults.lr)),
    ] {
        if actual != default {
            params.insert(key.into(), actual);
        }
    }
    if !regression {
        params.insert("classes".into(), train::class_values(&head.classes));
    }
    let primary = if regression { "rmse" } else { "accuracy" };
    let manifest = train::manifest(
        stamp,
        head.width,
        head.n_train as u32,
        head.n_val,
        "mlp",
        "mlp",
        regression,
        &head.classes,
        params,
        HashMap::new(),
        primary,
    );
    let h = head.b1.len();
    let k = head.b2.len();
    let tensors = [
        ("layers.0.weight", "F64", vec![h, head.width], train::le_f64(&head.weights.w1)),
        ("layers.0.bias", "F64", vec![h], train::le_f64(&head.b1)),
        ("layers.1.weight", "F64", vec![k, h], train::le_f64(&head.weights.w2)),
        ("layers.1.bias", "F64", vec![k], train::le_f64(&head.b2)),
    ];
    train::commit_sweep(dir, stamp, manifest, &tensors, features, task, pair_width)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn realistic_training_shape_fits_default_cap() {
        MlpTrainer::default().check_memory(20_000, 768, 10).unwrap();
    }
}
