//! Batched training of many small classification heads on one frozen matrix.
//!
//! `X` is loaded once. The `K` weight sets of a single family are stacked on
//! one tensor, so each step's forward is one matmul: `X @ W` with `W` viewed
//! as `(d, K * outputs)`. Softmax, the mean negative-log-likelihood gradient,
//! and SGD (L2 on weights only) then run for every config together.
//!
//! Families are multinomial logistic regression and ReLU MLPs. MLP configs
//! with the same hidden depth and width share a matmul at each layer.
//! Successive halving trains the survivors for a few epochs, scores validation
//! accuracy, and keeps `max(1, n / 3)`.
//!
//! The `metal` cargo feature is off by default. On macOS it enables candle's
//! Metal backend. Linux builds, including `--all-features`, stay on CPU.

use candle_core::{DType, Tensor};

pub use candle_core::Device;

/// `max(1, n / 3)` for `n > 0`. A rung keeps this many configs (integer division).
pub fn survivors_to_keep(n: usize) -> usize {
    if n == 0 { 0 } else { (n / 3).max(1) }
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Candle(#[from] candle_core::Error),
    #[error("{0}")]
    BadInput(String),
}

pub type Result<T> = std::result::Result<T, Error>;

/// CPU, or Metal when this crate is built with `--features metal` on macOS.
pub fn open_device(name: &str) -> Result<Device> {
    match name {
        "cpu" => Ok(Device::Cpu),
        "metal" if candle_core::utils::metal_is_available() => Ok(Device::new_metal(0)?),
        "metal" => Err(Error::BadInput("metal device requires the Cargo feature `metal` on macOS".into())),
        other => Err(Error::BadInput(format!("unknown device {other:?}"))),
    }
}

/// Row-major features `x` (`rows * width`) and class indexes `y`.
pub struct ClassBatch {
    x: Tensor,
    y: Tensor,
}

impl ClassBatch {
    pub fn new(x: &[f32], y: &[u32], width: usize, device: &Device) -> Result<Self> {
        if width == 0 || x.is_empty() || x.len() % width != 0 || y.len() != x.len() / width {
            return Err(Error::BadInput("x must be non-empty row-major [rows, width] aligned with y".into()));
        }
        Ok(Self {
            x: Tensor::from_slice(x, (y.len(), width), device)?,
            y: Tensor::from_slice(y, (y.len(),), device)?,
        })
    }
}

#[derive(Debug, Clone, Copy)]
pub struct LogregSpec {
    pub lr: f32,
    pub l2: f32,
    pub seed: u64,
}

/// Explicit weights (`width * n_class`, row-major) for a deterministic fixture.
#[derive(Debug, Clone)]
pub struct LogregRow {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
    pub lr: f32,
    pub l2: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct MlpSpec {
    /// Number of ReLU hidden layers, each with `width` units. Must be positive.
    pub hidden_layers: usize,
    pub lr: f32,
    pub l2: f32,
    pub width: usize,
    pub seed: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Params {
    pub id: usize,
    pub values: Vec<f32>,
}

/// One halving rung. `kept` is original config indexes, best first.
#[derive(Debug, Clone, PartialEq)]
pub struct Rung {
    pub kept: Vec<usize>,
    pub accuracy: Vec<f32>,
}

struct Scored {
    id: usize,
    accuracy: f32,
    nll: f32,
}

/// Multinomial logistic regression. Weights are `(K, width, classes)`.
pub struct LogregModel {
    w: Tensor,
    b: Tensor,
    lr: Tensor,
    l2: Tensor,
    ids: Vec<usize>,
}

impl LogregModel {
    pub fn init(specs: &[LogregSpec], width: usize, n_class: usize, device: &Device) -> Result<Self> {
        let mut rows = Vec::with_capacity(specs.len());
        for spec in specs {
            finite("lr", spec.lr)?;
            finite("l2", spec.l2)?;
            rows.push(LogregRow {
                weight: normal(spec.seed, width * n_class, fan_in(width)),
                bias: vec![0.0; n_class],
                lr: spec.lr,
                l2: spec.l2,
            });
        }
        Self::from_rows(&rows, width, n_class, device)
    }

    pub fn from_rows(rows: &[LogregRow], width: usize, n_class: usize, device: &Device) -> Result<Self> {
        classes(width, n_class)?;
        if rows.is_empty() {
            return Err(Error::BadInput("need at least one config".into()));
        }
        let mut weight = Vec::new();
        let mut bias = Vec::new();
        let mut lr = Vec::new();
        let mut l2 = Vec::new();
        for row in rows {
            finite("lr", row.lr)?;
            finite("l2", row.l2)?;
            if row.weight.len() != width * n_class || row.bias.len() != n_class {
                return Err(Error::BadInput("logreg weight must be [width, classes] and bias [classes]".into()));
            }
            weight.extend_from_slice(&row.weight);
            bias.extend_from_slice(&row.bias);
            lr.push(row.lr);
            l2.push(row.l2);
        }
        let k = rows.len();
        Ok(Self {
            w: Tensor::from_vec(weight, (k, width, n_class), device)?,
            b: Tensor::from_vec(bias, (k, n_class), device)?,
            lr: Tensor::from_vec(lr, (k,), device)?,
            l2: Tensor::from_vec(l2, (k,), device)?,
            ids: (0..k).collect(),
        })
    }

    pub fn train_epochs(&mut self, data: &ClassBatch, epochs: usize, batch: usize) -> Result<()> {
        for _ in 0..epochs {
            for_epoch(data, batch, |x, y| self.step(x, y))?;
        }
        Ok(())
    }

    /// Fixed number of mini-batches, cycling to the top of `data`.
    pub fn train_steps(&mut self, data: &ClassBatch, steps: usize, batch: usize) -> Result<()> {
        for_steps(data, steps, batch, |x, y| self.step(x, y))
    }

    pub fn successive_halving(&mut self, train: &ClassBatch, val: &ClassBatch, epochs: usize, batch: usize) -> Result<Vec<Rung>> {
        successive_halving(self, train, val, epochs, batch)
    }

    pub fn snapshots(&self) -> Result<Vec<Params>> {
        snapshot(&self.ids, &[&self.w, &self.b])
    }

    fn step(&mut self, x: &Tensor, y: &Tensor) -> Result<()> {
        let logits = affine_x(x, &self.w, &self.b)?;
        let grad = softmax_grad(&logits, y)?;
        let (dw, db) = grad_affine_x(x, &grad)?;
        self.w = sgd(&self.w, &dw, &self.lr, Some(&self.l2))?;
        self.b = sgd(&self.b, &db, &self.lr, None)?;
        Ok(())
    }
}

struct Layer {
    w: Tensor,
    b: Tensor,
}

impl Layer {
    fn select(&self, local: &[usize]) -> Result<Self> {
        Ok(Self {
            w: select0(&self.w, local)?,
            b: select0(&self.b, local)?,
        })
    }

    fn update(&mut self, dw: &Tensor, db: &Tensor, lr: &Tensor, l2: &Tensor) -> Result<()> {
        self.w = sgd(&self.w, dw, lr, Some(l2))?;
        self.b = sgd(&self.b, db, lr, None)?;
        Ok(())
    }
}

struct MlpGroup {
    // Only the first layer operates on the shared (rows, features) matrix.
    first: Layer,
    rest: Vec<Layer>,
    lr: Tensor,
    l2: Tensor,
    ids: Vec<usize>,
}

impl MlpGroup {
    fn predict_scores(&self, x: &Tensor, mut save_hidden: impl FnMut(&Tensor)) -> Result<Tensor> {
        let mut scores = affine_x(x, &self.first.w, &self.first.b)?;
        for layer in &self.rest {
            let hidden = scores.relu()?;
            save_hidden(&hidden);
            scores = hidden.matmul(&layer.w)?.broadcast_add(&layer.b.unsqueeze(1)?)?;
        }
        Ok(scores)
    }

    fn step(&mut self, x: &Tensor, y: &Tensor) -> Result<()> {
        let mut activations = Vec::with_capacity(self.rest.len());
        let logits = self.predict_scores(x, |h| activations.push(h.clone()))?;
        let mut grad = softmax_grad(&logits, y)?;
        for (layer, hidden) in self.rest.iter_mut().zip(activations).rev() {
            let dw = hidden.transpose(1, 2)?.matmul(&grad)?;
            let db = grad.sum(1)?;
            let grad_h = grad.matmul(&layer.w.transpose(1, 2)?)?;
            grad = grad_h.broadcast_mul(&hidden.gt(0f32)?.to_dtype(DType::F32)?)?;
            layer.update(&dw, &db, &self.lr, &self.l2)?;
        }
        let (dw, db) = grad_affine_x(x, &grad)?;
        self.first.update(&dw, &db, &self.lr, &self.l2)
    }
}

/// ReLU MLPs grouped by hidden depth and width.
pub struct MlpModel {
    groups: Vec<MlpGroup>,
}

impl MlpModel {
    pub fn init(specs: &[MlpSpec], width: usize, n_class: usize, device: &Device) -> Result<Self> {
        classes(width, n_class)?;
        if specs.is_empty() {
            return Err(Error::BadInput("need at least one config".into()));
        }
        let mut buckets = std::collections::BTreeMap::new();
        for (index, spec) in specs.iter().enumerate() {
            finite("lr", spec.lr)?;
            finite("l2", spec.l2)?;
            if spec.width == 0 {
                return Err(Error::BadInput("mlp hidden width must be > 0".into()));
            }
            if spec.hidden_layers == 0 {
                return Err(Error::BadInput("mlp hidden_layers must be positive".into()));
            }
            buckets.entry((spec.hidden_layers, spec.width)).or_insert_with(Vec::new).push(index);
        }
        let mut groups = Vec::with_capacity(buckets.len());
        for ((depth, hidden), ids) in buckets {
            let k = ids.len();
            let layer = |index, inputs, outputs| -> Result<Layer> {
                let weights = ids.iter().flat_map(|&id| normal(salt(specs[id].seed, index), inputs * outputs, fan_in(inputs))).collect();
                Ok(Layer {
                    w: Tensor::from_vec(weights, (k, inputs, outputs), device)?,
                    b: Tensor::zeros((k, outputs), DType::F32, device)?,
                })
            };
            groups.push(MlpGroup {
                first: layer(1, width, hidden)?,
                rest: (1..=depth).map(|i| layer(i as u64 + 1, hidden, if i == depth { n_class } else { hidden })).collect::<Result<_>>()?,
                lr: Tensor::from_vec(ids.iter().map(|&id| specs[id].lr).collect(), (k,), device)?,
                l2: Tensor::from_vec(ids.iter().map(|&id| specs[id].l2).collect(), (k,), device)?,
                ids,
            });
        }
        Ok(Self { groups })
    }

    pub fn train_epochs(&mut self, data: &ClassBatch, epochs: usize, batch: usize) -> Result<()> {
        for _ in 0..epochs {
            for_epoch(data, batch, |x, y| self.step(x, y))?;
        }
        Ok(())
    }

    pub fn train_steps(&mut self, data: &ClassBatch, steps: usize, batch: usize) -> Result<()> {
        for_steps(data, steps, batch, |x, y| self.step(x, y))
    }

    pub fn successive_halving(&mut self, train: &ClassBatch, val: &ClassBatch, epochs: usize, batch: usize) -> Result<Vec<Rung>> {
        successive_halving(self, train, val, epochs, batch)
    }

    pub fn snapshots(&self) -> Result<Vec<Params>> {
        let mut rows = Vec::new();
        for group in &self.groups {
            let tensors: Vec<_> = std::iter::once(&group.first).chain(&group.rest).flat_map(|layer| [&layer.w, &layer.b]).collect();
            rows.extend(snapshot(&group.ids, &tensors)?);
        }
        rows.sort_by_key(|row| row.id);
        Ok(rows)
    }

    fn step(&mut self, x: &Tensor, y: &Tensor) -> Result<()> {
        for group in &mut self.groups {
            group.step(x, y)?;
        }
        Ok(())
    }
}

trait Active {
    fn active_len(&self) -> usize;
    fn train_for(&mut self, data: &ClassBatch, epochs: usize, batch: usize) -> Result<()>;
    fn validate(&self, data: &ClassBatch, batch: usize) -> Result<Vec<Scored>>;
    fn retain_ids(&mut self, ids: &[usize]) -> Result<()>;
}

impl Active for LogregModel {
    fn active_len(&self) -> usize {
        self.ids.len()
    }

    fn train_for(&mut self, data: &ClassBatch, epochs: usize, batch: usize) -> Result<()> {
        self.train_epochs(data, epochs, batch)
    }

    fn validate(&self, data: &ClassBatch, batch: usize) -> Result<Vec<Scored>> {
        let scores = mean_scores(self.ids.len(), self.w.device(), data, batch, |x, _y| affine_x(x, &self.w, &self.b))?;
        pack_scores(&self.ids, &scores)
    }

    fn retain_ids(&mut self, ids: &[usize]) -> Result<()> {
        let local = positions(&self.ids, ids)?;
        self.w = select0(&self.w, &local)?;
        self.b = select0(&self.b, &local)?;
        self.lr = select0(&self.lr, &local)?;
        self.l2 = select0(&self.l2, &local)?;
        self.ids = ids.to_vec();
        Ok(())
    }
}

impl Active for MlpModel {
    fn active_len(&self) -> usize {
        self.groups.iter().map(|group| group.ids.len()).sum()
    }

    fn train_for(&mut self, data: &ClassBatch, epochs: usize, batch: usize) -> Result<()> {
        self.train_epochs(data, epochs, batch)
    }

    fn validate(&self, data: &ClassBatch, batch: usize) -> Result<Vec<Scored>> {
        let mut scored = Vec::new();
        for group in &self.groups {
            let scores = mean_scores(group.ids.len(), group.lr.device(), data, batch, |x, _y| group.predict_scores(x, |_| {}))?;
            scored.extend(pack_scores(&group.ids, &scores)?);
        }
        Ok(scored)
    }

    fn retain_ids(&mut self, ids: &[usize]) -> Result<()> {
        let mut next = Vec::new();
        for group in &self.groups {
            let local: Vec<usize> = ids.iter().filter_map(|id| group.ids.iter().position(|cur| cur == id)).collect();
            if local.is_empty() {
                continue;
            }
            let kept = local.iter().map(|&i| group.ids[i]).collect();
            next.push(MlpGroup {
                first: group.first.select(&local)?,
                rest: group.rest.iter().map(|layer| layer.select(&local)).collect::<Result<_>>()?,
                lr: select0(&group.lr, &local)?,
                l2: select0(&group.l2, &local)?,
                ids: kept,
            });
        }
        if next.iter().map(|group| group.ids.len()).sum::<usize>() != ids.len() {
            return Err(Error::BadInput("retain ids are not a subset of the active configs".into()));
        }
        self.groups = next;
        Ok(())
    }
}

fn successive_halving<M: Active>(model: &mut M, train: &ClassBatch, val: &ClassBatch, epochs: usize, batch: usize) -> Result<Vec<Rung>> {
    let mut rungs = Vec::new();
    loop {
        let n = model.active_len();
        let keep = survivors_to_keep(n);
        if keep >= n {
            break;
        }
        model.train_for(train, epochs, batch)?;
        let mut scores = model.validate(val, batch)?;
        if scores.len() != n {
            return Err(Error::BadInput("score count does not match active configs".into()));
        }
        scores.sort_by(|a, b| b.accuracy.total_cmp(&a.accuracy).then(a.nll.total_cmp(&b.nll)).then(a.id.cmp(&b.id)));
        let kept: Vec<usize> = scores.iter().take(keep).map(|score| score.id).collect();
        let accuracy: Vec<f32> = scores.iter().take(keep).map(|score| score.accuracy).collect();
        model.retain_ids(&kept)?;
        rungs.push(Rung { kept, accuracy });
        if keep <= 1 {
            break;
        }
    }
    Ok(rungs)
}

/// `X @ W + b` for `W` shaped `(K, width, hidden)`. One gemm over the stacked heads.
fn affine_x(x: &Tensor, w: &Tensor, b: &Tensor) -> Result<Tensor> {
    let (k, width, hidden) = w.dims3()?;
    let rows = x.dims().first().copied().unwrap_or(0);
    if x.dims() != [rows, width] {
        return Err(Error::BadInput("x width does not match the head".into()));
    }
    let flat = w.permute((1, 0, 2))?.reshape((width, k * hidden))?;
    let y = x.matmul(&flat)?.reshape((rows, k, hidden))?.permute((1, 0, 2))?;
    Ok(y.broadcast_add(&b.unsqueeze(1)?)?)
}

fn grad_affine_x(x: &Tensor, grad: &Tensor) -> Result<(Tensor, Tensor)> {
    let (k, rows, hidden) = grad.dims3()?;
    let width = x.dims()[1];
    let flat = grad.permute((1, 0, 2))?.reshape((rows, k * hidden))?;
    let dw = x.t()?.matmul(&flat)?.reshape((width, k, hidden))?.permute((1, 0, 2))?;
    Ok((dw, grad.sum(1)?))
}

struct MeanPair {
    accuracy: Vec<f32>,
    nll: Vec<f32>,
}

fn mean_scores(k: usize, device: &Device, data: &ClassBatch, batch: usize, mut logits_of: impl FnMut(&Tensor, &Tensor) -> Result<Tensor>) -> Result<MeanPair> {
    let mut correct = Tensor::zeros((k,), DType::F32, device)?;
    let mut nll = Tensor::zeros((k,), DType::F32, device)?;
    let mut seen = 0usize;
    for_epoch(data, batch, |x, y| {
        let logits = logits_of(x, y)?;
        let (hit, loss) = batch_stats(&logits, y)?;
        correct = (correct.clone() + hit)?;
        nll = (nll.clone() + loss)?;
        seen += y.dims()[0];
        Ok(())
    })?;
    let scale = 1.0 / seen as f64;
    Ok(MeanPair {
        accuracy: correct.affine(scale, 0.0)?.to_vec1::<f32>()?,
        nll: nll.affine(scale, 0.0)?.to_vec1::<f32>()?,
    })
}

fn batch_stats(logits: &Tensor, y: &Tensor) -> Result<(Tensor, Tensor)> {
    let (k, rows, n_class) = logits.dims3()?;
    let log_probs = log_softmax(logits)?;
    let one = one_hot(y, n_class)?.unsqueeze(0)?;
    let nll = log_probs.neg()?.broadcast_mul(&one)?.sum(2)?.sum(1)?;
    let pred = logits.argmax(2)?.to_dtype(DType::U32)?;
    let labels = y.to_dtype(DType::U32)?.unsqueeze(0)?.broadcast_as((k, rows))?;
    let correct = pred.broadcast_eq(&labels)?.to_dtype(DType::F32)?.sum(1)?;
    Ok((correct, nll))
}

fn softmax_grad(logits: &Tensor, y: &Tensor) -> Result<Tensor> {
    let (k, rows, n_class) = logits.dims3()?;
    let one = one_hot(y, n_class)?.unsqueeze(0)?.broadcast_as((k, rows, n_class))?;
    let probs = log_softmax(logits)?.exp()?;
    Ok((probs - one)?.affine(1.0 / rows as f64, 0.0)?)
}

fn log_softmax(logits: &Tensor) -> Result<Tensor> {
    let max = logits.max_keepdim(2)?;
    let shifted = logits.broadcast_sub(&max)?;
    let log_z = shifted.exp()?.sum_keepdim(2)?.log()?;
    Ok(shifted.broadcast_sub(&log_z)?)
}

fn one_hot(y: &Tensor, n_class: usize) -> Result<Tensor> {
    let labels = y.to_vec1::<u32>()?;
    let mut data = vec![0f32; labels.len() * n_class];
    for (row, label) in labels.iter().enumerate() {
        let class = *label as usize;
        if class >= n_class {
            return Err(Error::BadInput("label out of range".into()));
        }
        data[row * n_class + class] = 1.0;
    }
    Ok(Tensor::from_vec(data, (labels.len(), n_class), y.device())?)
}

fn sgd(param: &Tensor, grad: &Tensor, lr: &Tensor, l2: Option<&Tensor>) -> Result<Tensor> {
    let step = match l2 {
        Some(l2) => grad.broadcast_add(&param.broadcast_mul(&expand(l2, param.rank())?)?)?,
        None => grad.clone(),
    };
    Ok(param.broadcast_sub(&step.broadcast_mul(&expand(lr, param.rank())?)?)?)
}

fn expand(v: &Tensor, rank: usize) -> Result<Tensor> {
    let k = v.dims()[0];
    let shape: Vec<usize> = std::iter::once(k).chain(std::iter::repeat_n(1, rank - 1)).collect();
    Ok(v.reshape(shape)?)
}

fn pack_scores(ids: &[usize], scores: &MeanPair) -> Result<Vec<Scored>> {
    if ids.len() != scores.accuracy.len() {
        return Err(Error::BadInput("score count does not match active configs".into()));
    }
    Ok(ids
        .iter()
        .enumerate()
        .map(|(index, &id)| Scored {
            id,
            accuracy: scores.accuracy[index],
            nll: scores.nll[index],
        })
        .collect())
}

fn snapshot(ids: &[usize], tensors: &[&Tensor]) -> Result<Vec<Params>> {
    let mut rows = Vec::with_capacity(ids.len());
    for (row, &id) in ids.iter().enumerate() {
        let mut values = Vec::new();
        for tensor in tensors {
            values.extend(tensor.narrow(0, row, 1)?.flatten_all()?.to_vec1::<f32>()?);
        }
        rows.push(Params { id, values });
    }
    rows.sort_by_key(|row| row.id);
    Ok(rows)
}

fn select0(tensor: &Tensor, local: &[usize]) -> Result<Tensor> {
    let index = local
        .iter()
        .map(|&i| u32::try_from(i).map_err(|_| Error::BadInput("index exceeds u32".into())))
        .collect::<Result<Vec<_>>>()?;
    let idx = Tensor::from_vec(index, (local.len(),), tensor.device())?;
    Ok(tensor.index_select(&idx, 0)?)
}

fn positions(ids: &[usize], want: &[usize]) -> Result<Vec<usize>> {
    want.iter()
        .map(|id| {
            ids.iter()
                .position(|cur| cur == id)
                .ok_or_else(|| Error::BadInput("retain ids are not a subset of the active configs".into()))
        })
        .collect()
}

fn for_epoch(data: &ClassBatch, batch: usize, body: impl FnMut(&Tensor, &Tensor) -> Result<()>) -> Result<()> {
    let n = data.x.dims()[0];
    if batch == 0 || n == 0 {
        return Err(Error::BadInput("batch size and row count must be > 0".into()));
    }
    for_steps(data, n.div_ceil(batch), batch, body)
}

fn for_steps(data: &ClassBatch, steps: usize, batch: usize, mut body: impl FnMut(&Tensor, &Tensor) -> Result<()>) -> Result<()> {
    if batch == 0 {
        return Err(Error::BadInput("batch size must be > 0".into()));
    }
    let n = data.x.dims()[0];
    if n == 0 || data.y.dims() != [n] {
        return Err(Error::BadInput("x and y must have the same non-zero row count".into()));
    }
    let mut start = 0usize;
    for _ in 0..steps {
        if start >= n {
            start = 0;
        }
        let len = batch.min(n - start);
        body(&data.x.narrow(0, start, len)?, &data.y.narrow(0, start, len)?)?;
        start += len;
    }
    Ok(())
}

fn classes(width: usize, n_class: usize) -> Result<()> {
    if width == 0 || n_class < 2 {
        Err(Error::BadInput("width must be > 0 and n_class must be >= 2".into()))
    } else {
        Ok(())
    }
}

fn finite(name: &str, value: f32) -> Result<()> {
    if value.is_finite() { Ok(()) } else { Err(Error::BadInput(format!("{name} must be finite"))) }
}

fn fan_in(width: usize) -> f32 {
    1.0 / (width as f32).sqrt()
}

fn salt(seed: u64, which: u64) -> u64 {
    seed ^ which.wrapping_mul(0x9E3779B97F4A7C15)
}

fn normal(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    (0..len).map(|_| rng.normal() * scale).collect()
}

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        let mut z = seed.wrapping_add(0x9E3779B97F4A7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        Self((z ^ (z >> 31)) | 1)
    }

    fn unit(&mut self) -> f32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        ((x >> 8) as u32 as f32 + 0.5) / 16_777_216.0
    }

    fn normal(&mut self) -> f32 {
        let u1 = self.unit().clamp(1e-6, 1.0);
        let u2 = self.unit();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
}

#[cfg(test)]
mod tests {
    use super::{Active, ClassBatch, Device, LogregModel, LogregRow, LogregSpec, MlpModel, MlpSpec, survivors_to_keep};

    fn toy() -> (Vec<f32>, Vec<u32>) {
        let mut x = vec![0f32; 24 * 4];
        let y = (0..24).map(|i| (i % 3) as u32).collect::<Vec<_>>();
        for (i, &class) in y.iter().enumerate() {
            x[i * 4 + class as usize] = 1.0;
            x[i * 4 + 3] = i as f32 * 0.01;
        }
        (x, y)
    }

    fn specs() -> [LogregSpec; 4] {
        [
            LogregSpec { lr: 0.2, l2: 0.0, seed: 1 },
            LogregSpec { lr: 0.05, l2: 0.01, seed: 2 },
            LogregSpec { lr: 0.4, l2: 0.001, seed: 3 },
            LogregSpec { lr: 0.1, l2: 0.1, seed: 7 },
        ]
    }

    fn flat_logreg(models: &[LogregModel]) -> Vec<f32> {
        models.iter().flat_map(|model| model.snapshots().unwrap().into_iter().flat_map(|row| row.values)).collect()
    }

    fn assert_close(left: &[f32], right: &[f32]) {
        assert_eq!(left.len(), right.len());
        let max = left.iter().zip(right).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(max <= 1e-3, "max abs diff {max}");
    }

    #[test]
    fn batched_logreg_matches_independent_runs() {
        let device = Device::Cpu;
        let (x, y) = toy();
        let data = ClassBatch::new(&x, &y, 4, &device).unwrap();
        let specs = specs();
        let batched = LogregModel::init(&specs, 4, 3, &device).unwrap();
        let alone: Vec<_> = specs.iter().map(|spec| LogregModel::init(std::slice::from_ref(spec), 4, 3, &device).unwrap()).collect();
        assert_eq!(flat_logreg(std::slice::from_ref(&batched)), flat_logreg(&alone));
        let mut batched = batched;
        batched.train_epochs(&data, 3, 8).unwrap();
        let alone: Vec<_> = specs
            .iter()
            .map(|spec| {
                let mut model = LogregModel::init(std::slice::from_ref(spec), 4, 3, &device).unwrap();
                model.train_epochs(&data, 3, 8).unwrap();
                model
            })
            .collect();
        assert_close(&flat_logreg(std::slice::from_ref(&batched)), &flat_logreg(&alone));
    }

    fn mlp_specs() -> Vec<MlpSpec> {
        [(1, 5), (2, 5), (3, 8), (2, 8), (1, 5), (2, 5), (3, 8)]
            .into_iter()
            .enumerate()
            .map(|(id, (hidden_layers, width))| MlpSpec {
                lr: 0.05 * (id + 1) as f32,
                l2: 0.001 * id as f32,
                width,
                hidden_layers,
                seed: id as u64 + 4,
            })
            .collect()
    }

    #[test]
    fn batched_mlp_matches_independent_runs() {
        let device = Device::Cpu;
        let (x, y) = toy();
        let data = ClassBatch::new(&x, &y, 4, &device).unwrap();
        let specs = mlp_specs();
        let mut batched = MlpModel::init(&specs, 4, 3, &device).unwrap();
        assert_eq!(batched.groups.len(), 4);
        batched.train_epochs(&data, 2, 8).unwrap();
        let scores = batched.validate(&data, 8).unwrap();
        for (row, spec) in batched.snapshots().unwrap().iter().zip(&specs) {
            let mut model = MlpModel::init(std::slice::from_ref(spec), 4, 3, &device).unwrap();
            model.train_epochs(&data, 2, 8).unwrap();
            let h = spec.width;
            let params = (4 + 1) * h + (spec.hidden_layers - 1) * (h + 1) * h + (h + 1) * 3;
            assert_eq!(row.values.len(), params);
            assert_close(&row.values, &model.snapshots().unwrap()[0].values);
            let actual = scores.iter().find(|s| s.id == row.id).unwrap();
            let expected = &model.validate(&data, 8).unwrap()[0];
            assert_close(&[actual.accuracy, actual.nll], &[expected.accuracy, expected.nll]);
        }
    }

    #[test]
    fn mixed_mlp_halving_retains_survivors_across_layers() {
        let specs = mlp_specs();
        let (x, y) = toy();
        let data = ClassBatch::new(&x, &y, 4, &Device::Cpu).unwrap();
        let mut model = MlpModel::init(&specs, 4, 3, &Device::Cpu).unwrap();
        let initial = model.snapshots().unwrap();
        model.retain_ids(&[6, 5, 4, 2, 1, 0]).unwrap();
        assert_eq!(model.groups.len(), 3);
        assert_eq!(model.snapshots().unwrap(), initial.into_iter().filter(|p| p.id != 3).collect::<Vec<_>>());
        let rungs = model.successive_halving(&data, &data, 1, 8).unwrap();
        assert_eq!(rungs.iter().map(|r| r.kept.len()).collect::<Vec<_>>(), [2, 1]);
        let winner = rungs[1].kept[0];
        assert!(rungs[0].kept.contains(&winner));
        assert_eq!(model.groups.len(), 1);
        assert_eq!(model.groups[0].ids, [winner]);
        let mut alone = MlpModel::init(&specs[winner..=winner], 4, 3, &Device::Cpu).unwrap();
        alone.train_epochs(&data, 2, 8).unwrap();
        assert_close(&model.snapshots().unwrap()[0].values, &alone.snapshots().unwrap()[0].values);
    }

    #[test]
    fn mlp_rejects_zero_hidden_layers() {
        let mut specs = mlp_specs();
        specs[1].hidden_layers = 0;
        assert!(matches!(MlpModel::init(&specs, 4, 3, &Device::Cpu), Err(super::Error::BadInput(message)) if message.contains("hidden_layers must be positive")));
    }

    #[test]
    fn successive_halving_keeps_the_top_third() {
        let device = Device::Cpu;
        let mut x = vec![0f32; 6 * 3];
        let y = vec![0, 0, 1, 1, 2, 2];
        for (row, &class) in y.iter().enumerate() {
            x[row * 3 + class as usize] = 1.0;
        }
        let data = ClassBatch::new(&x, &y, 3, &device).unwrap();
        let row = |scale: f32| LogregRow {
            weight: (0..9).map(|i| if i % 4 == 0 { scale } else { 0.0 }).collect(),
            bias: vec![0.0; 3],
            lr: 0.0,
            l2: 0.0,
        };
        // Identity scale 3 and 1 beat scale 0.2 on NLL. Zeros tie with each other.
        // Negative identity is always wrong. Top third of 6 is 2, then 1.
        let rows = vec![row(0.0), row(0.0), row(1.0), row(3.0), row(-1.0), row(0.2)];
        let mut model = LogregModel::from_rows(&rows, 3, 3, &device).unwrap();
        let rungs = model.successive_halving(&data, &data, 1, 8).unwrap();
        assert_eq!(rungs.len(), 2);
        assert_eq!(rungs[0].kept, vec![3, 2]);
        assert_eq!(rungs[1].kept, vec![3]);
        assert!(rungs[1].accuracy[0] > 0.99);
        let kept = model.snapshots().unwrap();
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].id, 3);
        assert_eq!(kept[0].values, row(3.0).weight.into_iter().chain([0.0, 0.0, 0.0]).collect::<Vec<_>>());
    }

    #[test]
    fn top_third_rounds_down_and_keeps_one() {
        assert_eq!(survivors_to_keep(0), 0);
        assert_eq!(survivors_to_keep(1), 1);
        assert_eq!(survivors_to_keep(2), 1);
        assert_eq!(survivors_to_keep(3), 1);
        assert_eq!(survivors_to_keep(6), 2);
        assert_eq!(survivors_to_keep(9), 3);
    }

    #[test]
    fn metal_device_reports_why_it_is_unavailable() {
        if candle_core::utils::metal_is_available() {
            return;
        }
        let message = super::open_device("metal").unwrap_err().to_string();
        assert!(message.contains("metal"), "{message}");
    }
}
