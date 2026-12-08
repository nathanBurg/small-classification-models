//! Leaf-wise numerical GBDT for dense, finite float32 training data.
use crate::error::{invalid, shape};
use crate::heads::{Forest, score_boosting};
use crate::{ArtifactStamp, Error, PredictionBatch, Sample, Trainer, softmax, train};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::path::Path;

pub(crate) const MAX_BYTES: usize = 1 << 30;
pub(crate) const ABSENT_CLASS_DECISION: f64 = -1e30;
const ZERO: f64 = 1e-35_f32 as f64;
const EPSILON: f64 = 1e-15;

/// LightGBM-style binary, multiclass and L2 regression boosting.
#[derive(Clone, Debug)]
pub struct GbdtTrainer {
    pub n_estimators: usize,
    pub num_leaves: usize,
    pub min_child_samples: usize,
    pub learning_rate: f64,
    pub max_bin: usize,
    pub min_child_weight: f64,
    pub reg_lambda: f64,
    /// Estimated training memory cap. None uses 1 GiB.
    pub max_bytes: Option<usize>,
}

impl Default for GbdtTrainer {
    fn default() -> Self {
        Self {
            n_estimators: 4,
            num_leaves: 4,
            min_child_samples: 1,
            learning_rate: 0.1,
            max_bin: 255,
            min_child_weight: 1e-3,
            reg_lambda: 0.0,
            max_bytes: None,
        }
    }
}

/// Fitted booster with iteration-major trees in portable node order.
#[derive(Debug)]
pub struct GbdtHead {
    family: &'static str,
    split: &'static str,
    left: Vec<i64>,
    right: Vec<i64>,
    feature: Vec<i64>,
    threshold: Vec<f64>,
    value: Vec<f64>,
    offsets: Vec<i64>,
    init: Vec<f64>,
    classes: Vec<String>,
    width: usize,
    n_train: usize,
    params: HashMap<String, Value>,
}

impl GbdtHead {
    pub(crate) fn new(
        family: &'static str,
        split: &'static str,
        init: Vec<f64>,
        classes: &[String],
        width: usize,
        n_train: usize,
        mut params: HashMap<String, Value>,
    ) -> Self {
        params.insert("split".into(), json!(split));
        if !classes.is_empty() {
            params.insert("classes".into(), json!(classes));
        }
        Self {
            family,
            split,
            init,
            width,
            n_train,
            params,
            classes: classes.to_vec(),
            left: Vec::new(),
            right: Vec::new(),
            feature: Vec::new(),
            threshold: Vec::new(),
            value: Vec::new(),
            offsets: vec![0],
        }
    }

    /// Number of nodes, value columns and tree offsets.
    pub fn tensor_dimensions(&self) -> (usize, usize, usize) {
        (self.left.len(), self.init.len(), self.offsets.len())
    }

    /// Score a row-major matrix using the booster's portable split comparisons.
    pub fn predict(&self, x: &[f64], width: usize) -> Result<PredictionBatch, Error> {
        if width != self.width || x.len() % width != 0 || x.is_empty() {
            return Err(shape("gbdt input has the wrong shape"));
        }
        if !x.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite("non-finite gbdt input"));
        }
        let nodes = Forest {
            left: &self.left,
            right: &self.right,
            feature: &self.feature,
            threshold: &self.threshold,
            offsets: &self.offsets,
            strict: self.split == "<",
            compare64: self.split != "<",
            categorical: false,
        };
        let task = if self.classes.is_empty() { "regression" } else { "classification" };
        score_boosting(x, width, nodes, &self.value, &self.init, &self.params, task)
    }

    pub(crate) fn append(&mut self, tree: &[Node], column: usize) {
        for node in tree {
            let start = self.value.len();
            self.value.resize(start + self.init.len(), 0.0);
            self.value[start + column] = node.value;
            self.left.push(node.left);
            self.right.push(if node.left < 0 { -1 } else { node.left + 1 });
            self.feature.push(node.feature);
            self.threshold.push(node.threshold);
        }
        self.offsets.push(self.left.len() as i64);
    }
}

impl Trainer for GbdtTrainer {
    type Head = GbdtHead;

    fn fit(&self, sample: &Sample, _seed: i64) -> Result<GbdtHead, Error> {
        validate_classes(sample, "gbdt")?;
        self.fit_target(&sample.x, sample.width, Target::Class(&sample.y), &sample.classes)
    }
}

pub(crate) fn validate_classes(sample: &Sample, family: &str) -> Result<(), Error> {
    let mut seen = HashSet::new();
    if sample.classes.iter().any(|label| label.is_empty() || !seen.insert(label))
        || sample.y.iter().any(|&label| label >= sample.classes.len())
    {
        return Err(invalid(format!("{family} requires unique classes and valid class indexes")));
    }
    Ok(())
}

pub(crate) fn class_counts(y: &[usize], k: usize) -> Result<(Vec<usize>, Vec<usize>), Error> {
    let mut counts = vec![0; k];
    for &label in y {
        counts[label] += 1;
    }
    let present: Vec<_> = (0..k).filter(|&c| counts[c] != 0).collect();
    if present.len() < 2 {
        return Err(invalid("single-class training fold"));
    }
    Ok((counts, present))
}

pub(crate) fn check_memory(family: &str, estimate: u128, cap: Option<usize>) -> Result<(), Error> {
    let cap = cap.unwrap_or(MAX_BYTES);
    if estimate > cap as u128 {
        return Err(invalid(format!(
            "{family} training memory estimate {estimate} bytes exceeds cap {cap} bytes"
        )));
    }
    Ok(())
}

pub(crate) fn validate_matrix(x: &[f64], d: usize, n: usize) -> Result<(), Error> {
    if n == 0 || d == 0 || n.checked_mul(d) != Some(x.len()) {
        return Err(shape("gbdt requires a non-empty matrix and one target per row"));
    }
    Ok(())
}

enum Target<'a> {
    Class(&'a [usize]),
    Reg(&'a [f64]),
}

impl GbdtTrainer {
    /// Fit on row-major features and one finite target per row.
    pub fn fit_reg(&self, x: &[f64], y: &[f64], width: usize, _seed: i64) -> Result<GbdtHead, Error> {
        if y.iter().any(|&v| !(v as f32).is_finite()) {
            return Err(Error::NonFinite("gbdt targets must be finite in float32"));
        }
        self.fit_target(x, width, Target::Reg(y), &[])
    }

    fn memory(&self, n: usize, d: usize, k: usize) -> u128 {
        let (n, d, k) = (n as u128, d as u128, k as u128);
        let leaves = self.num_leaves as u128;
        let trees = (self.n_estimators as u128 * k).saturating_mul(2 * leaves);
        let histograms = (d * self.max_bin as u128).saturating_mul(8 + 24 * leaves);
        (n * d * 2)
            .saturating_add(n.saturating_mul(24 * k + 96))
            .saturating_add(histograms)
            .saturating_add(trees.saturating_mul(48 + 8 * k))
    }

    fn fit_target(&self, x: &[f64], d: usize, target: Target<'_>, classes: &[String]) -> Result<GbdtHead, Error> {
        let n = match target {
            Target::Class(y) => y.len(),
            Target::Reg(y) => y.len(),
        };
        validate_matrix(x, d, n)?;
        if self.n_estimators == 0
            || self.num_leaves < 2
            || self.min_child_samples == 0
            || !(2..=65536).contains(&self.max_bin)
            || !self.learning_rate.is_finite()
            || self.learning_rate <= 0.0
            || [self.min_child_weight, self.reg_lambda].iter().any(|v| !v.is_finite() || *v < 0.0)
        {
            return Err(invalid("invalid gbdt parameters"));
        }
        let k = classes.len().max(1);
        check_memory("gbdt", self.memory(n, d, k), self.max_bytes)?;
        if n > i32::MAX as usize
            || d > i32::MAX as usize
            || (self.n_estimators as u128 * k as u128).saturating_mul(2 * self.num_leaves as u128 - 1) > i32::MAX as u128
        {
            return Err(invalid("gbdt dimensions exceed artifact limits"));
        }
        if x.iter().any(|&v| !(v as f32).is_finite()) {
            return Err(Error::NonFinite("gbdt features must be finite in float32"));
        }
        let mut init = vec![0.0; k];
        let mut columns = vec![0];
        match target {
            Target::Reg(y) => init[0] = y.iter().map(|&v| f64::from(v as f32)).sum::<f64>() / n as f64,
            Target::Class(y) => {
                let (counts, present) = class_counts(y, k)?;
                columns = present;
                match columns.as_slice() {
                    &[negative, positive] => {
                        let p = counts[positive] as f64 / n as f64;
                        init.fill(ABSENT_CLASS_DECISION);
                        init[negative] = 0.0;
                        init[positive] = (p / (1.0 - p)).ln();
                        columns = vec![positive];
                    }
                    _ => {
                        for (slot, count) in init.iter_mut().zip(counts) {
                            *slot = if count == 0 {
                                ABSENT_CLASS_DECISION
                            } else {
                                (count as f64 / n as f64).ln()
                            };
                        }
                    }
                }
            }
        }
        let data = Bins::new(x, d, self.max_bin);
        let params = HashMap::from([
            ("n_estimators".into(), json!(self.n_estimators)),
            ("num_leaves".into(), json!(self.num_leaves)),
            ("min_child_samples".into(), json!(self.min_child_samples)),
        ]);
        let mut scores = init.repeat(n);
        let mut head = GbdtHead::new("lightgbm", "<=", init, classes, d, n, params);
        let binary = !classes.is_empty() && columns.len() == 1;
        for iteration in 0..self.n_estimators {
            let probability: Vec<_> = if columns.len() > 1 {
                scores.chunks_exact(k).flat_map(softmax).collect()
            } else {
                vec![]
            };
            let mut trees = Vec::with_capacity(columns.len());
            let classes_in_fold = columns.len().max(2) as f64;
            let class_factor = classes_in_fold / (classes_in_fold - 1.0);
            for &c in &columns {
                let derivatives: Vec<_> = scores
                    .chunks_exact(k)
                    .enumerate()
                    .map(|(i, row)| {
                        let (g, h) = match target {
                            Target::Reg(y) => (row[c] - f64::from(y[i] as f32), 1.0),
                            Target::Class(y) if binary => {
                                let response = if y[i] == c { -1.0 } else { 1.0 };
                                let g = response / (1.0 + (-response * row[c]).exp());
                                (g, g.abs() * (1.0 - g.abs()))
                            }
                            Target::Class(y) => {
                                let p = probability[i * k + c];
                                (p - f64::from(y[i] == c), class_factor * p * (1.0 - p))
                            }
                        };
                        // The oracle rounds derivatives to float32 before summing histograms.
                        Stats {
                            g: f64::from(g as f32),
                            h: f64::from(h as f32),
                        }
                    })
                    .collect();
                if derivatives.iter().any(|s| !s.g.is_finite()) {
                    return Err(Error::NonFinite("non-finite gbdt gradient"));
                }
                let tree = self.grow(&data, &derivatives, &mut scores[c..], k);
                trees.push(tree);
            }
            let stopped = trees.iter().all(|tree| tree.len() == 1);
            if stopped && iteration != 0 {
                break;
            }
            if scores.iter().any(|v| !v.is_finite()) {
                return Err(Error::NonFinite("non-finite gbdt margin"));
            }
            for (&column, tree) in columns.iter().zip(trees) {
                head.append(&tree, column);
            }
            if stopped {
                break;
            }
        }
        Ok(head)
    }

    fn grow(&self, data: &Bins, derivatives: &[Stats], scores: &mut [f64], stride: usize) -> Vec<Node> {
        let all: Vec<_> = (0..derivatives.len()).collect();
        let mut nodes = vec![Node::leaf(0.0)];
        let mut leaves = vec![(0, self.best_split(data, derivatives, &all), all)];
        while leaves.len() < self.num_leaves {
            let chosen = leaves
                .iter()
                .enumerate()
                .filter_map(|(i, (_, split, _))| split.as_ref().map(|s| (i, s)))
                .reduce(|a, b| if b.1.gain > a.1.gain { b } else { a });
            let Some((index, split)) = chosen else { break };
            let split = *split;
            let left = nodes.len();
            let (node, _, members) = &mut leaves[index];
            nodes[*node] = Node {
                left: left as i64,
                feature: split.feature as i64,
                threshold: data.bounds[split.feature][split.bin],
                value: 0.0,
            };
            nodes.extend(split.outputs.map(Node::leaf));
            let (left_rows, right_rows): (Vec<_>, Vec<_>) = members
                .drain(..)
                .partition(|&i| usize::from(data.columns[split.feature][i]) <= split.bin);
            leaves[index] = (left, self.best_split(data, derivatives, &left_rows), left_rows);
            leaves.push((left + 1, self.best_split(data, derivatives, &right_rows), right_rows));
        }
        for (node, _, members) in leaves {
            for row in members {
                scores[row * stride] += nodes[node].value;
            }
        }
        nodes
    }

    fn best_split(&self, data: &Bins, derivatives: &[Stats], rows: &[usize]) -> Option<Split> {
        let mut total = Stats::default();
        for &i in rows {
            total.add(derivatives[i]);
        }
        if total.h <= 0.0 || rows.len() / 2 < self.min_child_samples {
            return None;
        }
        let parent = total.gain(self.reg_lambda);
        let count_factor = rows.len() as f64 / total.h;
        let mut best = None::<Split>;
        for (feature, (column, bounds)) in data.columns.iter().zip(&data.bounds).enumerate() {
            if bounds.len() < 2 {
                continue;
            }
            let mut histogram = vec![Stats::default(); bounds.len()];
            for &i in rows {
                histogram[usize::from(column[i])].add(derivatives[i]);
            }
            let mut right = Stats { g: 0.0, h: EPSILON };
            let mut count = 0;
            // LightGBM estimates counts by rounding each bin's share of the leaf Hessian.
            for bin in (1..bounds.len()).rev() {
                // Keep the first threshold for an unchanged partition across empty bins.
                if histogram[bin].h == 0.0 && histogram[bin].g == 0.0 {
                    continue;
                }
                count += (histogram[bin].h * count_factor).round() as usize;
                right.add(histogram[bin]);
                let left = Stats {
                    g: total.g - right.g,
                    h: total.h + 2.0 * EPSILON - right.h,
                };
                if count < self.min_child_samples
                    || rows.len().saturating_sub(count) < self.min_child_samples
                    || left.h < self.min_child_weight
                    || right.h < self.min_child_weight
                    || left.h <= EPSILON
                    || right.h <= EPSILON
                {
                    continue;
                }
                let gain = left.gain(self.reg_lambda) + right.gain(self.reg_lambda) - parent;
                if gain > 0.0
                    && best.is_none_or(|previous| {
                        gain > previous.gain || (gain == previous.gain && feature == previous.feature && bin - 1 < previous.bin)
                    })
                {
                    let outputs = [left, right].map(|stats| -self.learning_rate * (stats.g / (stats.h + self.reg_lambda)));
                    best = Some(Split {
                        gain,
                        feature,
                        bin: bin - 1,
                        outputs,
                    });
                }
            }
        }
        best
    }
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Stats {
    pub(crate) g: f64,
    pub(crate) h: f64,
}

impl Stats {
    pub(crate) fn add(&mut self, other: Self) {
        self.g += other.g;
        self.h += other.h;
    }

    fn gain(self, lambda: f64) -> f64 {
        self.g * self.g / (self.h + lambda)
    }
}

#[derive(Clone, Copy)]
struct Split {
    gain: f64,
    feature: usize,
    bin: usize,
    outputs: [f64; 2],
}

pub(crate) struct Node {
    pub(crate) left: i64,
    pub(crate) feature: i64,
    pub(crate) threshold: f64,
    pub(crate) value: f64,
}

impl Node {
    pub(crate) fn leaf(value: f64) -> Self {
        Self {
            left: -1,
            feature: -2,
            threshold: 0.0,
            value,
        }
    }
}

struct Bins {
    bounds: Vec<Vec<f64>>,
    columns: Vec<Vec<u16>>,
}

impl Bins {
    fn new(x: &[f64], d: usize, max_bin: usize) -> Self {
        let (bounds, columns) = (0..d)
            .map(|feature| {
                let mut values: Vec<_> = x.chunks_exact(d).map(|row| f64::from(row[feature] as f32)).collect();
                values.sort_unstable_by(f64::total_cmp);
                let distinct: Vec<_> = values.chunk_by(|a, b| a == b).map(|group| (group[0], group.len())).collect();
                let left = distinct.partition_point(|&(v, _)| v <= -ZERO);
                let right = distinct.partition_point(|&(v, _)| v <= ZERO);
                let negative = &distinct[..left];
                let positive = &distinct[right..];
                let left_count: usize = negative.iter().map(|&(_, count)| count).sum();
                let right_count: usize = positive.iter().map(|&(_, count)| count).sum();
                let mut bounds = vec![];
                if left_count != 0 {
                    let budget = ((max_bin - 1) as f64 * (left_count as f64 / (left_count + right_count) as f64)) as usize;
                    greedy_bounds(negative, budget.max(1), left_count, &mut bounds);
                    bounds.push(-ZERO);
                }
                let budget = max_bin - 1 - bounds.len();
                if right_count != 0 && budget != 0 {
                    bounds.push(ZERO);
                    greedy_bounds(positive, budget, right_count, &mut bounds);
                }
                bounds.push(f64::INFINITY);
                let column = x
                    .chunks_exact(d)
                    .map(|row| bounds.partition_point(|&bound| bound < f64::from(row[feature] as f32)) as u16)
                    .collect();
                (bounds, column)
            })
            .unzip();
        Self { bounds, columns }
    }
}

// GreedyFindBin for one side of the reserved zero bin. The last bound is supplied by the caller.
fn greedy_bounds(values: &[(f64, usize)], budget: usize, total: usize, bounds: &mut Vec<f64>) {
    let start = bounds.len();
    let capped = values.len() > budget;
    let budget = if capped { budget.min((total / 3).max(1)) } else { budget };
    let heavy_limit = total as f64 / budget as f64;
    let heavy = |i: usize| values[i].1 as f64 >= heavy_limit;
    let (mut remaining_rows, mut remaining_bins) = (total, budget);
    if capped {
        for i in (0..values.len()).filter(|&i| heavy(i)) {
            remaining_rows -= values[i].1;
            remaining_bins -= 1;
        }
    }
    let mut mean = remaining_rows as f64 / remaining_bins as f64;
    let mut count = 0;
    for (i, pair) in values.windows(2).enumerate() {
        if bounds.len() - start >= budget - 1 {
            break;
        }
        count += pair[0].1;
        let split = if capped {
            if !heavy(i) {
                remaining_rows -= pair[0].1;
            }
            heavy(i) || count as f64 >= mean || (heavy(i + 1) && count as f64 >= (mean * 0.5).max(1.0))
        } else {
            count >= 3
        };
        if split {
            let midpoint = (pair[0].0 + pair[1].0) * 0.5;
            // Both endpoints are strictly on the same side of zero.
            bounds.push(f64::from_bits(if midpoint > 0.0 {
                midpoint.to_bits() + 1
            } else {
                midpoint.to_bits() - 1
            }));
            count = 0;
            if capped && !heavy(i) {
                remaining_bins = remaining_bins.saturating_sub(1);
                mean = remaining_rows as f64 / remaining_bins as f64;
            }
        }
    }
}

/// Write a portable boosting artifact.
pub fn write_gbdt_artifact(dir: &Path, head: &GbdtHead, stamp: &ArtifactStamp) -> Result<(), Error> {
    write_gbdt_sweep_artifact(dir, head, stamp, None, None, None)
}

/// Write a portable booster with optional sweep task and feature pipeline.
pub fn write_gbdt_sweep_artifact(
    dir: &Path,
    head: &GbdtHead,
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
        head.family,
        "lightgbm",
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
            ("init", "F64", vec![values], f64_bytes(&head.init)),
            ("tree_offsets", "I32", vec![offsets], i32_bytes(&head.offsets)),
        ],
        features,
        task,
        pair_width,
    )
}

#[test]
fn default_memory_budget() {
    assert!(GbdtTrainer::default().memory(20_000, 768, 10) < MAX_BYTES as u128);
}
