//! Best-split CART forests with sklearn's dense, finite-input defaults.
use crate::error::{invalid, shape};
use crate::heads::{Forest, score_forest};
use crate::{ArtifactStamp, Error, PredictionBatch, Sample, Trainer, train};
use serde_json::json;
use std::collections::{HashMap, HashSet};
use std::path::Path;

const MAX_BYTES: usize = 1024 * 1024 * 1024;
const FEATURE_THRESHOLD: f32 = 1e-7;

/// Number of columns sampled without replacement at each split.
#[derive(Clone, Copy, Debug)]
pub enum MaxFeatures {
    Sqrt,
    Log2,
    All,
    Fraction(f64),
    Count(usize),
}

/// Gini classification and squared-error regression forests.
#[derive(Clone, Debug)]
pub struct RandomForestTrainer {
    pub n_estimators: usize,
    pub max_depth: Option<usize>,
    pub max_features: MaxFeatures,
    pub min_samples_split: usize,
    pub min_samples_leaf: usize,
    pub bootstrap: bool,
    /// Estimated training memory cap in bytes. None uses the 1 GiB default.
    pub max_bytes: Option<usize>,
}

impl Default for RandomForestTrainer {
    fn default() -> Self {
        Self {
            n_estimators: 100,
            max_depth: None,
            max_features: MaxFeatures::Sqrt,
            min_samples_split: 2,
            min_samples_leaf: 1,
            bootstrap: true,
            max_bytes: None,
        }
    }
}

/// Fitted forest with class fractions or regression means in node order.
#[derive(Debug)]
pub struct RandomForestHead {
    left: Vec<i64>,
    right: Vec<i64>,
    feature: Vec<i64>,
    threshold: Vec<f64>,
    value: Vec<f64>,
    offsets: Vec<i64>,
    classes: Vec<String>,
    width: usize,
    n_train: usize,
    params: HashMap<String, serde_json::Value>,
}

impl RandomForestHead {
    /// Number of nodes, value columns, and tree offsets in the exported tensors.
    pub fn tensor_dimensions(&self) -> (usize, usize, usize) {
        (self.left.len(), self.classes.len().max(1), self.offsets.len())
    }

    /// Score a row-major matrix at the fitted feature width.
    pub fn predict(&self, x: &[f64]) -> Result<PredictionBatch, Error> {
        if x.len() % self.width != 0 {
            return Err(shape("forest input has the wrong width"));
        }
        if x.iter().any(|&v| !(v as f32).is_finite()) {
            return Err(Error::NonFinite("forest features must be finite in float32"));
        }
        let nodes = Forest {
            left: &self.left,
            right: &self.right,
            feature: &self.feature,
            threshold: &self.threshold,
            offsets: &self.offsets,
            strict: false,
            compare64: false,
            categorical: false,
        };
        let task = if self.classes.is_empty() { "regression" } else { "classification" };
        score_forest(x, self.width, nodes, &self.value, self.classes.len().max(1), &self.params, task)
    }
}

enum Target<'a> {
    Class(&'a [usize], &'a [String]),
    Reg(&'a [f64]),
}

impl Trainer for RandomForestTrainer {
    type Head = RandomForestHead;

    fn fit(&self, sample: &Sample, seed: i64) -> Result<Self::Head, Error> {
        let classes = &sample.classes;
        let mut seen = HashSet::new();
        if classes.is_empty()
            || classes.iter().any(|label| label.is_empty() || !seen.insert(label))
            || sample.y.iter().any(|&i| i >= classes.len())
        {
            return Err(invalid("forest requires unique classes and valid class indexes"));
        }
        self.fit_target(&sample.x, Target::Class(&sample.y, classes), sample.width, seed)
    }
}

impl RandomForestTrainer {
    /// Construct sklearn's regression defaults, which consider all columns.
    pub fn regression() -> Self {
        Self {
            max_features: MaxFeatures::All,
            ..Self::default()
        }
    }

    /// Fit a regression forest on row-major features and one target per row.
    pub fn fit_reg(&self, x: &[f64], y: &[f64], width: usize, seed: i64) -> Result<RandomForestHead, Error> {
        if y.iter().any(|v| !v.is_finite()) {
            return Err(Error::NonFinite("non-finite forest target"));
        }
        if y.iter().any(|v| v.abs() > f64::MAX.sqrt() / (4.0 * y.len() as f64)) {
            return Err(invalid("forest targets are too large for squared error"));
        }
        self.fit_target(x, Target::Reg(y), width, seed)
    }

    fn fit_target(&self, x: &[f64], target: Target<'_>, width: usize, seed: i64) -> Result<RandomForestHead, Error> {
        let (n, classes) = match target {
            Target::Class(y, classes) => (y.len(), classes),
            Target::Reg(y) => (y.len(), &[][..]),
        };
        if n == 0 || width == 0 || n.checked_mul(width) != Some(x.len()) {
            return Err(shape("forest requires x [n, width] and y [n]"));
        }
        if self.n_estimators == 0 || self.max_depth == Some(0) || self.min_samples_split < 2 || self.min_samples_leaf == 0 {
            return Err(invalid("invalid forest size, depth, or minimum sample count"));
        }
        let (budget, features) = match self.max_features {
            MaxFeatures::Sqrt => ((width as f64).sqrt() as usize, classes.is_empty().then(|| json!("sqrt"))),
            MaxFeatures::Log2 => (width.ilog2() as usize, Some(json!("log2"))),
            MaxFeatures::All => (width, (!classes.is_empty()).then(|| json!(1.0))),
            MaxFeatures::Fraction(f) if f > 0.0 && f <= 1.0 => ((f * width as f64) as usize, Some(json!(f))),
            MaxFeatures::Count(k) if k > 0 => (k.min(width), Some(json!(k))),
            _ => return Err(invalid("max_features must be a positive count or a fraction in (0, 1]")),
        };
        let estimate = self.estimated_bytes(x.len(), n, classes.len());
        let cap = self.max_bytes.unwrap_or(MAX_BYTES);
        if estimate > cap {
            return Err(invalid(format!(
                "forest estimated training memory {estimate} bytes exceeds cap {cap} bytes"
            )));
        }
        let x: Vec<_> = x.iter().map(|&v| v as f32).collect();
        if x.iter().any(|v| !v.is_finite()) {
            return Err(Error::NonFinite("forest features must be finite in float32"));
        }

        let mut params = HashMap::from([
            ("n_estimators".into(), json!(self.n_estimators)),
            ("max_depth".into(), json!(self.max_depth)),
        ]);
        if let Some(features) = features {
            params.insert("max_features".into(), features);
        }
        let split = self.min_samples_split;
        let leaf = self.min_samples_leaf;
        for (key, set, value) in [
            ("min_samples_split", split != 2, json!(split)),
            ("min_samples_leaf", leaf != 1, json!(leaf)),
            ("bootstrap", !self.bootstrap, json!(self.bootstrap)),
        ] {
            if set {
                params.insert(key.into(), value);
            }
        }
        if !classes.is_empty() {
            params.insert("classes".into(), train::class_values(classes));
        }
        let mut head = RandomForestHead {
            left: vec![],
            right: vec![],
            feature: vec![],
            threshold: vec![],
            value: vec![],
            offsets: vec![0],
            classes: classes.to_vec(),
            width,
            n_train: n,
            params,
        };
        let mut rng = SplitMix64(seed as u64);
        for _ in 0..self.n_estimators {
            let mut tree_rng = SplitMix64(rng.next());
            let mut weights = vec![usize::from(!self.bootstrap); n];
            if self.bootstrap {
                for _ in 0..n {
                    weights[tree_rng.bounded(n)] += 1;
                }
            }
            let data = Training {
                x: &x,
                width,
                weights: &weights,
                target: &target,
            };
            self.grow(&mut head, &data, budget.max(1), &mut tree_rng);
        }
        Ok(head)
    }

    fn estimated_bytes(&self, x_len: usize, n: usize, n_classes: usize) -> usize {
        // Estimate the number of distinct rows in n draws with replacement.
        let rows = if self.bootstrap {
            let draws = n as f64;
            (-draws * (draws * (-1.0 / draws).ln_1p()).exp_m1()).ceil() as usize
        } else {
            n
        };
        let leaves = (rows.min(n) / self.min_samples_leaf).max(1);
        let levels = self.max_depth.map_or(usize::BITS as usize, |d| d.saturating_add(1));
        let depth_nodes = if levels < usize::BITS as usize {
            (1 << levels) - 1
        } else {
            usize::MAX
        };
        let nodes = leaves.saturating_add(leaves - 1).min(depth_nodes);
        let node_bytes = n_classes.max(1).saturating_add(5).saturating_mul(8);
        let bytes = nodes.saturating_mul(node_bytes).saturating_mul(self.n_estimators);
        // Share the float32 input across trees. The remaining buffers are reused
        // tree by tree: weights, row indices, sorted pairs, and class counts.
        let scratch = x_len
            .saturating_mul(4)
            .saturating_add(n.saturating_mul(8 + 8 + 16))
            .saturating_add(n_classes.saturating_mul(16));
        bytes.saturating_add(scratch)
    }

    fn grow(&self, head: &mut RandomForestHead, data: &Training<'_>, budget: usize, rng: &mut SplitMix64) {
        let base = head.left.len();
        let mut rows: Vec<_> = (0..data.weights.len()).filter(|&i| data.weights[i] != 0).collect();
        let mut pending = vec![(0, rows.len(), 0, None)];
        let mut columns: Vec<_> = (0..data.width).collect();
        let mut sorted = Vec::new();
        while let Some((start, end, depth, parent)) = pending.pop() {
            let rows = &mut rows[start..end];
            let node = head.left.len();
            if let Some((parent, right)) = parent {
                let children = if right { &mut head.right } else { &mut head.left };
                children[parent] = (node - base) as i64;
            }
            head.left.push(-1);
            head.right.push(-1);
            head.feature.push(-2);
            head.threshold.push(-2.0);
            let weight = rows.iter().map(|&i| data.weights[i]).sum::<usize>() as f64;
            let (totals, impurity) = data.stats(rows, weight);
            head.value.extend(totals.iter().map(|v| v / weight));
            if self.max_depth == Some(depth)
                || rows.len() < self.min_samples_split
                || rows.len() / 2 < self.min_samples_leaf
                || impurity <= f64::EPSILON
            {
                continue;
            }
            let mut split = None;
            let mut best = f64::NEG_INFINITY;
            let mut found_nonconstant = false;
            // BestSplitter extends the draw budget if every feature seen so far is constant.
            for draw in 0..columns.len() {
                if draw >= budget && found_nonconstant {
                    break;
                }
                columns.swap(draw, draw + rng.bounded(data.width - draw));
                let column = columns[draw];
                sorted.clear();
                sorted.extend(rows.iter().map(|&i| (data.at(i, column), i)));
                sorted.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                if sorted[sorted.len() - 1].0 <= sorted[0].0 + FEATURE_THRESHOLD {
                    continue;
                }
                found_nonconstant = true;
                // Maximize squared class counts or target sums divided by child weight.
                let mut counts = vec![0.0; totals.len()];
                let (mut left_weight, mut left_squared, mut right_squared) = (0.0, 0.0, totals.iter().map(|v| v * v).sum::<f64>());
                for (i, pair) in sorted.windows(2).enumerate() {
                    let [(a, row), (b, _)] = [pair[0], pair[1]];
                    let w = data.weights[row] as f64;
                    let (k, delta) = match data.target {
                        Target::Class(y, _) => (y[row], w),
                        Target::Reg(y) => (0, w * y[row]),
                    };
                    let l = counts[k];
                    left_squared += delta * (2.0 * l + delta);
                    right_squared -= delta * (2.0 * (totals[k] - l) - delta);
                    counts[k] += delta;
                    left_weight += w;
                    if b <= a + FEATURE_THRESHOLD || i + 1 < self.min_samples_leaf || rows.len() - i - 1 < self.min_samples_leaf {
                        continue;
                    }
                    let score = left_squared / left_weight + right_squared / (weight - left_weight);
                    if score > best {
                        best = score;
                        let midpoint = (f64::from(a) + f64::from(b)) / 2.0;
                        split = Some((column, if midpoint == f64::from(b) { f64::from(a) } else { midpoint }));
                    }
                }
            }
            if let Some((column, threshold)) = split {
                let mut left = 0;
                for i in 0..rows.len() {
                    if f64::from(data.at(rows[i], column)) <= threshold {
                        rows.swap(i, left);
                        left += 1;
                    }
                }
                head.feature[node] = column as i64;
                head.threshold[node] = threshold;
                pending.push((start + left, end, depth + 1, Some((node, true))));
                pending.push((start, start + left, depth + 1, Some((node, false))));
            }
        }
        head.offsets.push(head.left.len() as i64);
    }
}

struct Training<'a> {
    x: &'a [f32],
    width: usize,
    weights: &'a [usize],
    target: &'a Target<'a>,
}

impl Training<'_> {
    fn at(&self, row: usize, column: usize) -> f32 {
        self.x[row * self.width + column]
    }

    fn stats(&self, rows: &[usize], weight: f64) -> (Vec<f64>, f64) {
        match self.target {
            Target::Class(y, classes) => {
                let mut counts = vec![0.0; classes.len()];
                for &i in rows {
                    counts[y[i]] += self.weights[i] as f64;
                }
                let impurity = 1.0 - counts.iter().map(|v| (v / weight).powi(2)).sum::<f64>();
                (counts, impurity)
            }
            Target::Reg(y) => {
                let sum = rows.iter().map(|&i| self.weights[i] as f64 * y[i]).sum::<f64>();
                let impurity = rows
                    .iter()
                    .map(|&i| self.weights[i] as f64 * (y[i] - sum / weight).powi(2))
                    .sum::<f64>()
                    / weight;
                (vec![sum], impurity)
            }
        }
    }
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    fn bounded(&mut self, bound: usize) -> usize {
        let bound = bound as u64;
        let cutoff = bound.wrapping_neg() % bound;
        loop {
            let value = self.next();
            if value >= cutoff {
                return (value % bound) as usize;
            }
        }
    }
}

/// Write a portable classification or regression forest.
pub fn write_rf_artifact(dir: &Path, head: &RandomForestHead, stamp: &ArtifactStamp) -> Result<(), Error> {
    write_rf_sweep_artifact(dir, head, stamp, None, None, None)
}

/// Write a portable forest with optional sweep task and feature pipeline.
pub fn write_rf_sweep_artifact(
    dir: &Path,
    head: &RandomForestHead,
    stamp: &ArtifactStamp,
    features: Option<(&crate::Pipeline, usize)>,
    task: Option<&scm_core::TaskSpec>,
    pair_width: Option<usize>,
) -> Result<(), Error> {
    let regression = head.classes.is_empty();
    let primary = if regression { "rmse" } else { "accuracy" };
    let manifest = train::manifest(
        stamp,
        head.width,
        head.n_train as u32,
        None,
        "rf",
        "trees",
        regression,
        &head.classes,
        head.params.clone(),
        HashMap::new(),
        primary,
    );
    let (nodes, values, offsets) = head.tensor_dimensions();
    let i32_bytes = |values: &[i64]| values.iter().flat_map(|&v| (v as i32).to_le_bytes()).collect();
    let f64_bytes = |values: &[f64]| values.iter().flat_map(|v| v.to_le_bytes()).collect();
    train::commit_sweep(
        dir,
        stamp,
        manifest,
        &[
            ("left", "I32", vec![nodes], i32_bytes(&head.left)),
            ("right", "I32", vec![nodes], i32_bytes(&head.right)),
            ("feature", "I32", vec![nodes], i32_bytes(&head.feature)),
            ("threshold", "F64", vec![nodes], f64_bytes(&head.threshold)),
            ("value", "F64", vec![nodes, values], f64_bytes(&head.value)),
            ("tree_offsets", "I32", vec![offsets], i32_bytes(&head.offsets)),
        ],
        features,
        task,
        pair_width,
    )
}
