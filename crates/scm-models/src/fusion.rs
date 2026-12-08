//! Per-block L2 then concat, matching `scm.encoders.fusion.l2_rows`.
//!
//! Each manifest encoder is one block, in manifest order. The norm is float64.
//! The quotient is stored as float32, and a zero row stays zero (`max(norm, 1e-12)`).

use crate::error::{Error, invalid, shape};

pub(crate) fn l2_blocks(flat: &[f64], dims: &[u32]) -> Result<Vec<f64>, Error> {
    if dims.len() < 2 || dims.iter().any(|dim| *dim == 0) {
        return Err(invalid("fusion encoder dims must be positive"));
    }
    let width: usize = dims.iter().map(|dim| *dim as usize).sum();
    if width == 0 || flat.len() % width != 0 {
        return Err(shape("fusion width mismatch"));
    }
    let mut out = Vec::with_capacity(flat.len());
    for row in flat.chunks(width) {
        let mut offset = 0usize;
        for dim in dims {
            let dim = *dim as usize;
            let block = &row[offset..offset + dim];
            offset += dim;
            let norm = block.iter().map(|value| value * value).sum::<f64>().sqrt();
            let denom = norm.max(1e-12);
            for value in block {
                out.push(f64::from((*value / denom) as f32));
            }
        }
    }
    Ok(out)
}
