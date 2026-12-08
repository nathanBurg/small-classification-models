//! Depthwise numerical boosting for dense, finite float32 training data.
use crate::error::invalid;
use crate::gbdt_train::{ABSENT_CLASS_DECISION, Node, Stats, check_memory, class_counts, validate_classes, validate_matrix};
use crate::{Error, GbdtHead, Sample, Trainer};
use serde_json::json;
use std::collections::VecDeque;

const EPSILON: f32 = 1e-6;

/// XGBoost-style CPU histogram trainer for binary, multiclass and squared-error objectives.
#[derive(Clone, Debug)]
pub struct XgbTrainer {
    pub n_estimators: usize,
    pub max_depth: usize,
    pub learning_rate: f64,
    pub max_bin: usize,
    pub min_child_weight: f64,
    pub reg_lambda: f64,
    pub gamma: f64,
    /// Estimated training memory cap. None uses 1 GiB.
    pub max_bytes: Option<usize>,
}

impl Default for XgbTrainer {
    fn default() -> Self {
        Self {
            n_estimators: 4,
            max_depth: 3,
            learning_rate: f64::from(0.3_f32),
            max_bin: 256,
            min_child_weight: 1.0,
            reg_lambda: 1.0,
            gamma: 0.0,
            max_bytes: None,
        }
    }
}

impl Trainer for XgbTrainer {
    type Head = GbdtHead;

    fn fit(&self, sample: &Sample, _seed: i64) -> Result<GbdtHead, Error> {
        validate_classes(sample, "xgboost")?;
        self.fit_target(&sample.x, sample.width, Objective::Class(&sample.y), &sample.classes)
    }
}

enum Objective<'a> {
    Reg(&'a [f64]),
    Class(&'a [usize]),
}

impl Objective<'_> {
    fn intercept(&self, k: usize, n: usize) -> Result<(Vec<f64>, Vec<usize>), Error> {
        let y = match self {
            Self::Reg(y) => {
                let sum: f64 = y.iter().map(|&v| f64::from(v as f32)).sum();
                return Ok((vec![f64::from((sum / n as f64) as f32)], vec![0]));
            }
            Self::Class(y) => y,
        };
        let (counts, present) = class_counts(y, k)?;
        let mut init = vec![ABSENT_CLASS_DECISION; k];
        let fraction = |c: usize| counts[c] as f32 / n as f32;
        if let &[negative, positive] = present.as_slice() {
            let p = fraction(positive).clamp(EPSILON, 1.0 - EPSILON);
            init[negative] = 0.0;
            init[positive] = f64::from(-(1.0 / p - 1.0).ln());
            return Ok((init, vec![positive]));
        }
        let log_freq = |c| (fraction(c) + EPSILON).ln();
        let mean = (present.iter().map(|&c| f64::from(log_freq(c))).sum::<f64>() / present.len() as f64) as f32;
        for &c in &present {
            init[c] = f64::from(log_freq(c) - mean);
        }
        Ok((init, present))
    }

    fn stats(&self, row: usize, column: usize, score: f32, multiclass: Option<f32>) -> Stats {
        let (g, h) = match self {
            Self::Reg(y) => (score - y[row] as f32, 1.0),
            Self::Class(y) => {
                let p = multiclass.unwrap_or_else(|| 1.0 / (1.0 + (-score).min(88.7).exp()));
                let factor = if multiclass.is_some() { 2.0 } else { 1.0 };
                (p - f32::from(y[row] == column), (factor * p * (1.0 - p)).max(1e-16))
            }
        };
        Stats {
            g: f64::from(g),
            h: f64::from(h),
        }
    }
}

impl XgbTrainer {
    /// Fit one finite target per row with the squared-error objective.
    pub fn fit_reg(&self, x: &[f64], y: &[f64], width: usize, _seed: i64) -> Result<GbdtHead, Error> {
        if y.iter().any(|&v| !(v as f32).is_finite()) {
            return Err(Error::NonFinite("xgboost targets must be finite in float32"));
        }
        self.fit_target(x, width, Objective::Reg(y), &[])
    }

    fn node_limit(&self) -> u128 {
        let levels = self.max_depth + 1;
        (1_u128 << levels) - 1
    }

    fn memory(&self, n: usize, d: usize, k: usize) -> u128 {
        let (n, d, k) = (n as u128, d as u128, k as u128);
        let trees = (self.n_estimators as u128 * k).saturating_mul(self.node_limit());
        // Bins, row partitions, margins and probabilities, one column's sketch
        // and histogram, retained model and scratch space for tensor export.
        (2 * n * d)
            .saturating_add(n * (8 * k + 96))
            .saturating_add(d * (4 * self.max_bin as u128 + 64))
            .saturating_add(trees.saturating_mul(96 + 16 * k))
    }

    fn fit_target(&self, x: &[f64], d: usize, objective: Objective<'_>, classes: &[String]) -> Result<GbdtHead, Error> {
        let n = match objective {
            Objective::Reg(y) => y.len(),
            Objective::Class(y) => y.len(),
        };
        validate_matrix(x, d, n)?;
        if self.n_estimators == 0
            || !(1..=31).contains(&self.max_depth)
            || !(2..=65536).contains(&self.max_bin)
            || self.learning_rate as f32 <= 0.0
            || !((self.learning_rate as f32).is_finite())
            || [self.min_child_weight, self.reg_lambda, self.gamma]
                .iter()
                .any(|&v| !(v as f32).is_finite() || v < 0.0)
        {
            return Err(invalid("invalid xgboost parameters"));
        }
        let k = classes.len().max(1);
        check_memory("xgboost", self.memory(n, d, k), self.max_bytes)?;
        if n > i32::MAX as usize
            || d > i32::MAX as usize
            || (self.n_estimators as u128 * k as u128).saturating_mul(self.node_limit()) > i32::MAX as u128
        {
            return Err(invalid("xgboost dimensions exceed artifact limits"));
        }
        if x.iter().any(|&v| !(v as f32).is_finite()) {
            return Err(Error::NonFinite("xgboost features must be finite in float32"));
        }
        let (init, columns) = objective.intercept(k, n)?;
        let mut scores = init.iter().map(|&v| v as f32).collect::<Vec<_>>().repeat(n);
        let mut head = GbdtHead::new(
            "xgboost",
            "<",
            init,
            classes,
            d,
            n,
            [
                ("n_estimators".into(), json!(self.n_estimators)),
                ("max_depth".into(), json!(self.max_depth)),
            ]
            .into(),
        );
        let data = HistData::new(x, d, self.max_bin);
        for _ in 0..self.n_estimators {
            let probability: Vec<_> = if columns.len() > 1 {
                scores.chunks_exact(k).flat_map(training_softmax).collect()
            } else {
                vec![]
            };
            for &c in &columns {
                let derivatives: Vec<_> = (0..n)
                    .map(|i| objective.stats(i, c, scores[i * k + c], probability.get(i * k + c).copied()))
                    .collect();
                if derivatives.iter().any(|s| !s.g.is_finite()) {
                    return Err(Error::NonFinite("non-finite xgboost gradient"));
                }
                let nodes = self.grow(&data, &derivatives, &mut scores[c..], k);
                head.append(&nodes, c);
            }
            if scores.iter().any(|v| !v.is_finite()) {
                return Err(Error::NonFinite("non-finite xgboost margin"));
            }
        }
        Ok(head)
    }

    fn grow(&self, data: &HistData, derivatives: &[Stats], scores: &mut [f32], stride: usize) -> Vec<Node> {
        let mut nodes = vec![Node::leaf(0.0)];
        let mut pending = VecDeque::from([(0, 0, (0..derivatives.len()).collect::<Vec<_>>())]);
        while let Some((node, depth, rows)) = pending.pop_front() {
            let mut total = Stats::default();
            for &i in &rows {
                total.add(derivatives[i]);
            }
            if depth < self.max_depth {
                if let Some((feature, bin)) = self.best_split(data, derivatives, &rows, total) {
                    let left = nodes.len();
                    nodes[node] = Node {
                        left: left as i64,
                        feature: feature as i64,
                        threshold: f64::from(data.cuts[feature][bin]),
                        value: 0.0,
                    };
                    nodes.extend([Node::leaf(0.0), Node::leaf(0.0)]);
                    let (l, r) = rows.into_iter().partition(|&i| usize::from(data.columns[feature][i]) <= bin);
                    pending.push_back((left, depth + 1, l));
                    pending.push_back((left + 1, depth + 1, r));
                    continue;
                }
            }
            let value = self.weight(total) * self.learning_rate as f32;
            nodes[node] = Node::leaf(f64::from(value));
            for i in rows {
                scores[i * stride] += value;
            }
        }
        nodes
    }

    fn weight(&self, stats: Stats) -> f32 {
        (-stats.g / (stats.h + f64::from(self.reg_lambda as f32))) as f32
    }

    fn gain(&self, stats: Stats) -> f32 {
        // The scalar CPU evaluator rounds the weight and its square to float32.
        let w = self.weight(stats);
        let lambda = f64::from(self.reg_lambda as f32);
        (-(2.0 * stats.g * f64::from(w) + (stats.h + lambda) * f64::from(w * w))) as f32
    }

    fn best_split(&self, data: &HistData, derivatives: &[Stats], rows: &[usize], total: Stats) -> Option<(usize, usize)> {
        let parent = self.gain(total);
        let min_child = f64::from(self.min_child_weight as f32);
        let mut best_gain = 0.0;
        let mut best = None;
        for (feature, (column, cuts)) in data.columns.iter().zip(&data.cuts).enumerate() {
            let mut hist = vec![Stats::default(); cuts.len()];
            for &i in rows {
                hist[usize::from(column[i])].add(derivatives[i]);
            }
            let mut left = Stats::default();
            // Ascending feature and cut order preserves the first candidate in a tie.
            for (bin, &stats) in hist[..hist.len() - 1].iter().enumerate() {
                left.add(stats);
                let right = Stats {
                    g: total.g - left.g,
                    h: total.h - left.h,
                };
                if left.h <= 0.0 || right.h <= 0.0 || left.h < min_child || right.h < min_child {
                    continue;
                }
                let gain = self.gain(left) + self.gain(right) - parent;
                if gain > best_gain {
                    best_gain = gain;
                    best = Some((feature, bin));
                }
            }
        }
        best.filter(|_| best_gain > EPSILON && best_gain >= self.gamma as f32)
    }
}

fn training_softmax(row: &[f32]) -> Vec<f32> {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut p: Vec<_> = row.iter().map(|&v| (v - max).exp()).collect();
    let sum = p.iter().map(|&v| f64::from(v)).sum::<f64>() as f32;
    p.iter_mut().for_each(|v| *v /= sum);
    p
}

struct HistData {
    cuts: Vec<Vec<f32>>,
    columns: Vec<Vec<u16>>,
}

impl HistData {
    fn new(x: &[f64], d: usize, max_bin: usize) -> Self {
        let (cuts, columns) = (0..d)
            .map(|f| {
                let values: Vec<_> = x.chunks_exact(d).map(|row| row[f] as f32).collect();
                let cuts = quantile_cuts(&values, max_bin);
                let column = values
                    .iter()
                    .map(|&v| cuts.partition_point(|&cut| cut <= v).min(cuts.len() - 1) as u16)
                    .collect();
                (cuts, column)
            })
            .unzip();
        Self { cuts, columns }
    }
}

#[derive(Clone, Copy)]
struct Rank {
    value: f32,
    lo: f32,
    hi: f32,
    weight: f32,
}

impl Rank {
    fn lower_after(self) -> f32 {
        self.lo + self.weight
    }

    fn upper_before(self) -> f32 {
        self.hi - self.weight
    }
}

// XGBoost 3.4.1's HostSketchContainer uses WQuantileSketch for a dense CPU
// QuantileDMatrix. This is its single-worker, numeric, unit-weight path.
fn quantile_cuts(values: &[f32], max_bin: usize) -> Vec<f32> {
    let n = values.len();
    let internal_epsilon = (1.0 / max_bin.min(n) as f64) / 2.0;
    let mut level = 1;
    let limit = loop {
        let size = n.min((level as f64 / internal_epsilon).ceil() as usize + 1);
        if (size as u64) << level >= n as u64 {
            break size;
        }
        level += 1;
    };

    let queue_limit = 2 * limit;
    let mut queue: Vec<(f32, f32)> = Vec::new();
    let mut levels = Vec::new();
    for &value in values {
        if let Some((_, weight)) = queue.last_mut().filter(|(last, _)| *last == value) {
            *weight += 1.0;
            continue;
        }
        if queue.len() == queue_limit {
            flush_summary(&mut queue, &mut levels, limit);
        }
        queue.push((value, 1.0));
    }
    flush_summary(&mut queue, &mut levels, limit);

    let mut summary = Vec::new();
    for resident in levels {
        summary = merge_summaries(summary, resident);
        prune_summary(&mut summary, limit);
    }
    cuts_from_summary(&summary, max_bin)
}

fn flush_summary(queue: &mut Vec<(f32, f32)>, levels: &mut Vec<Vec<Rank>>, limit: usize) {
    queue.sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let mut rank = 0.0;
    let mut summary: Vec<_> = queue
        .chunk_by(|a, b| a.0 == b.0)
        .map(|group| {
            let weight = group.iter().map(|entry| entry.1).sum::<f32>();
            let lo = rank;
            rank += weight;
            Rank {
                value: group[0].0,
                lo,
                hi: rank,
                weight,
            }
        })
        .collect();
    queue.clear();

    for resident in levels.iter_mut() {
        prune_summary(&mut summary, limit);
        summary = merge_summaries(summary, std::mem::take(resident));
        if summary.len() <= limit {
            *resident = summary;
            return;
        }
    }
    prune_summary(&mut summary, limit);
    levels.push(summary);
}

fn prune_summary(summary: &mut Vec<Rank>, limit: usize) {
    if summary.len() <= limit {
        return;
    }
    let first = summary[0];
    let last = summary[summary.len() - 1];
    let range = last.lo - first.hi;
    let (mut cursor, mut written) = (1, 1);
    for i in 1..limit - 1 {
        let rank2 = 2.0 * (i as f32 * range / (limit - 1) as f32 + first.hi);
        while cursor + 1 < summary.len() && rank2 >= summary[cursor + 1].lo + summary[cursor + 1].hi {
            cursor += 1;
        }
        if cursor + 1 == summary.len() {
            break;
        }
        let (left, right) = (summary[cursor], summary[cursor + 1]);
        let entry = if rank2 < left.lower_after() + right.upper_before() {
            left
        } else {
            right
        };
        if entry.value > summary[written - 1].value && entry.value < last.value {
            summary[written] = entry;
            written += 1;
        }
    }
    summary[written] = last;
    summary.truncate(written + 1);
}

fn merge_summaries(a: Vec<Rank>, b: Vec<Rank>) -> Vec<Rank> {
    if a.is_empty() {
        return b;
    }
    if b.is_empty() {
        return a;
    }
    let mut merged = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0, 0);
    let (mut a_lower, mut b_lower) = (0.0, 0.0);
    let (mut lo, mut hi) = (0.0_f32, 0.0_f32);
    while i < a.len() || j < b.len() {
        let left = a.get(i).copied();
        let right = b.get(j).copied();
        let mut entry = match (left, right) {
            (Some(left), Some(right)) if left.value == right.value => {
                i += 1;
                j += 1;
                a_lower = left.lower_after();
                b_lower = right.lower_after();
                Rank {
                    value: left.value,
                    lo: left.lo + right.lo,
                    hi: left.hi + right.hi,
                    weight: left.weight + right.weight,
                }
            }
            (_, Some(right)) if left.is_none_or(|left| right.value < left.value) => {
                j += 1;
                b_lower = right.lower_after();
                Rank {
                    lo: right.lo + a_lower,
                    hi: right.hi + left.map_or_else(|| a[a.len() - 1].hi, Rank::upper_before),
                    ..right
                }
            }
            (Some(left), _) => {
                i += 1;
                a_lower = left.lower_after();
                Rank {
                    lo: left.lo + b_lower,
                    hi: left.hi + right.map_or_else(|| b[b.len() - 1].hi, Rank::upper_before),
                    ..left
                }
            }
            (None, _) => unreachable!(),
        };
        // SetCombine repairs rank invariants after float32 rounding.
        lo = lo.max(entry.lo);
        entry.lo = lo;
        hi = hi.max(entry.hi).max(entry.lower_after());
        entry.hi = hi;
        merged.push(entry);
    }
    merged
}

fn cuts_from_summary(summary: &[Rank], max_bin: usize) -> Vec<f32> {
    let last = summary[summary.len() - 1];
    let mut cuts = Vec::with_capacity(max_bin.min(summary.len()));
    if summary.len() <= max_bin {
        cuts.extend(summary[1..].iter().map(|entry| entry.value));
    } else {
        let (mut cursor, mut next) = (0, 1);
        for i in 1..max_bin {
            let rank2 = 2.0 * (i as f64 * f64::from(last.hi) / max_bin as f64);
            let value = query_rank(summary, &mut cursor, rank2).value.max(summary[next].value);
            cuts.push(value);
            next += summary[next..].partition_point(|entry| entry.value <= value);
            if next == summary.len() {
                break;
            }
        }
    }
    cuts.push(last.value + (last.value.abs() + 1e-5));
    cuts
}

fn query_rank(summary: &[Rank], cursor: &mut usize, rank2: f64) -> Rank {
    while *cursor < summary.len() - 2 {
        let next = summary[*cursor + 1];
        if rank2 < f64::from(next.lo + next.hi) {
            break;
        }
        *cursor += 1;
    }
    let (a, b) = (summary[*cursor], summary[*cursor + 1]);
    if rank2 < f64::from(a.lower_after() + b.upper_before()) {
        a
    } else {
        b
    }
}

#[test]
fn default_memory_budget() {
    use crate::gbdt_train::MAX_BYTES;
    assert!(XgbTrainer::default().memory(20_000, 768, 10) < MAX_BYTES as u128);
}

#[test]
fn pinned_xgboost_cut_values() {
    use sha2::{Digest, Sha256};

    let mut golden: serde_json::Value = serde_json::from_str(include_str!("../tests/oracle/xgb_cuts.json")).unwrap();
    let offsets: Vec<usize> = serde_json::from_value(golden["offsets"].take()).unwrap();
    let cuts: Vec<u32> = serde_json::from_value(golden["cuts"].take()).unwrap();
    let inputs_sha256 = golden["inputs_sha256"].as_str().unwrap();
    let inputs = include_bytes!("../tests/oracle/xgb_cuts_inputs.bin");
    assert_eq!(hex::encode(Sha256::digest(inputs)), inputs_sha256, "cut inputs sha256");

    // The continuous column forces multiple flushes. The second column contains
    // consecutive and nonconsecutive duplicates, and the third is constant.
    const ROWS: usize = 20_000;
    let (first, rest) = inputs.split_at(ROWS * 4);
    let (second, integers) = rest.split_at(ROWS * 4);
    assert_eq!(integers.len(), ROWS * 2);
    let mut x = Vec::with_capacity(ROWS * 4);
    for ((first, second), integer) in first.chunks_exact(4).zip(second.chunks_exact(4)).zip(integers.chunks_exact(2)) {
        x.extend([
            f64::from(f32::from_le_bytes(first.try_into().unwrap())),
            f64::from(f32::from_le_bytes(second.try_into().unwrap())),
            -5.0,
            f64::from(i16::from_le_bytes(integer.try_into().unwrap())),
        ]);
    }
    let actual = HistData::new(&x, 4, 256);
    assert_eq!(offsets.len(), actual.cuts.len() + 1);
    assert_eq!(offsets.last(), Some(&cuts.len()));
    for (feature, column) in actual.cuts.iter().enumerate() {
        // The C API prepends the first bin's lower bound to the stored upper cuts.
        let exported = &cuts[offsets[feature]..offsets[feature + 1]];
        assert_eq!(exported[0], f32::NEG_INFINITY.to_bits());
        assert_eq!(column.len() + 1, exported.len(), "feature {feature}");
        for (bin, (cut, &expected)) in column.iter().zip(&exported[1..]).enumerate() {
            assert_eq!(cut.to_bits(), expected, "feature {feature}, bin {bin}");
        }
    }
}
