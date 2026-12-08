use crate::error::{Error, invalid, shape};
use crate::tensors::{self, Tensor};
use scm_core::FeatureOp;
use std::collections::HashMap;

#[derive(Debug)]
pub struct Pipeline {
    pub(crate) ops: Vec<FeatureOp>,
    pub(crate) map: HashMap<String, Tensor>,
}

impl Pipeline {
    pub(crate) fn build(ops: &[FeatureOp], map: HashMap<String, Tensor>) -> Self {
        Self { ops: ops.to_vec(), map }
    }

    pub fn apply(&self, rows: &[f64], d: usize) -> Result<(Vec<f64>, usize), Error> {
        crate::feature_fit::check_matrix(rows, d)?;
        let (mut cur, width) = self.apply_raw(rows, d)?;
        for value in &mut cur {
            *value = f64::from(*value as f32);
        }
        Ok((cur, width))
    }

    pub(crate) fn apply_raw(&self, rows: &[f64], d: usize) -> Result<(Vec<f64>, usize), Error> {
        let n = rows.len() / d;
        let mut cur = rows.to_vec();
        let mut width = d;
        for op in &self.ops {
            cur = match op.op.as_str() {
                "l2" | "l2_normalize" => l2(&cur, width),
                "zscore" => zscore(&cur, width, &self.f64(op, "mean")?, &self.f64(op, "scale")?)?,
                "pca" => self.pca(&cur, width, op)?,
                "select" => self.select(&cur, width, op)?,
                // Pairing happens before the pipeline. This marker is an identity.
                "pair_abs_diff_product_cosine" => cur,
                other => return Err(invalid(format!("unsupported feature op {other}"))),
            };
            width = cur.len() / n;
            if width == 0 {
                return Err(shape(format!("feature op {} produced zero columns", op.op)));
            }
        }
        Ok((cur, width))
    }

    fn f64(&self, op: &FeatureOp, key: &str) -> Result<Vec<f64>, Error> {
        tensors::f64_data(self.tensor(op, key)?)
    }

    fn tensor<'a>(&'a self, op: &FeatureOp, key: &str) -> Result<&'a Tensor, Error> {
        let name = op.tensors.as_ref().and_then(|n| n.get(key)).ok_or_else(|| Error::missing(key))?;
        self.map.get(name).ok_or_else(|| Error::missing(name))
    }

    fn pca(&self, rows: &[f64], d: usize, op: &FeatureOp) -> Result<Vec<f64>, Error> {
        let mean = self.f64(op, "mean")?;
        let (comp, k, width) = matrix(self.tensor(op, "components")?)?;
        if width != d || mean.len() != width {
            return Err(shape("pca components do not match mean"));
        }
        let scale = match op.tensors.as_ref().and_then(|n| n.get("scale")) {
            Some(name) => Some(tensors::f64_data(self.map.get(name).ok_or_else(|| Error::missing(name))?)?),
            None => None,
        };
        if scale.as_ref().is_some_and(|s| s.len() != k) {
            return Err(shape("pca scale does not match components"));
        }
        Ok(each(rows, d, |row, out| {
            for c in 0..k {
                let mut acc = 0.0;
                for (j, value) in row.iter().enumerate() {
                    acc += (value - mean[j]) * comp[c * width + j];
                }
                if let Some(scale) = &scale {
                    acc /= scale[c];
                }
                out.push(acc);
            }
        }))
    }

    fn select(&self, rows: &[f64], d: usize, op: &FeatureOp) -> Result<Vec<f64>, Error> {
        let cols: Vec<usize> = tensors::i64_data(self.tensor(op, "columns")?)?
            .into_iter()
            .map(|col| usize::try_from(col).map_err(|_| shape("select column is negative")))
            .collect::<Result<_, _>>()?;
        if let Some(col) = cols.iter().find(|col| **col >= d) {
            return Err(invalid(format!("index {col} is out of bounds for axis 1 with size {d}")));
        }
        Ok(each(rows, d, |row, out| out.extend(cols.iter().map(|c| row[*c]))))
    }
}

fn zscore(rows: &[f64], d: usize, mean: &[f64], scale: &[f64]) -> Result<Vec<f64>, Error> {
    if mean.len() != d || scale.len() != d {
        return Err(shape("zscore mean and scale lengths differ"));
    }
    Ok(each(rows, d, |row, out| {
        for ((value, center), denom) in row.iter().zip(mean).zip(scale) {
            out.push((value - center) / denom);
        }
    }))
}

fn l2(rows: &[f64], d: usize) -> Vec<f64> {
    each(rows, d, |row, out| {
        let norm = row.iter().map(|v| v * v).sum::<f64>().sqrt();
        if norm == 0.0 {
            out.extend_from_slice(row);
        } else {
            out.extend(row.iter().map(|v| v / norm));
        }
    })
}

fn each(rows: &[f64], d: usize, mut one: impl FnMut(&[f64], &mut Vec<f64>)) -> Vec<f64> {
    let mut out = Vec::with_capacity(rows.len());
    for row in rows.chunks(d) {
        one(row, &mut out);
    }
    out
}

fn matrix(tensor: &Tensor) -> Result<(Vec<f64>, usize, usize), Error> {
    let values = tensors::f64_data(tensor)?;
    let (rows, cols) = match tensor.shape.as_slice() {
        [cols] => (1, *cols),
        [rows, cols] => (*rows, *cols),
        _ => return Err(shape("components must be a matrix")),
    };
    if values.len() != rows * cols {
        return Err(shape("components shape does not match its data"));
    }
    Ok((values, rows, cols))
}
