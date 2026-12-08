use crate::error::{Error, invalid, shape};
use safetensors::Dtype;
use serde_json::Value;
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub dtype: Dtype,
    pub data: Vec<u8>,
}

type Meta = HashMap<String, String>;

pub fn parse(filename: &str, bytes: &[u8]) -> Result<(HashMap<String, Tensor>, Meta), Error> {
    let parsed = safetensors::SafeTensors::deserialize(bytes).map_err(|err| diagnose(filename, bytes, err))?;
    let (_size, header) = safetensors::SafeTensors::read_metadata(bytes).map_err(|err| invalid(err.to_string()))?;
    let meta = header.metadata().clone().unwrap_or_default();
    let mut out = HashMap::new();
    for name in parsed.names() {
        let view = parsed.tensor(name).map_err(|err| invalid(err.to_string()))?;
        match view.dtype() {
            Dtype::F32 | Dtype::F64 | Dtype::I32 | Dtype::I64 | Dtype::U8 => {}
            other => return Err(invalid(format!("unsupported tensor dtype {other:?}"))),
        }
        let dims = view.shape().to_vec();
        let expect = dims.iter().product::<usize>() * view.dtype().size();
        if view.data().len() != expect {
            return Err(shape(format!("{name} has the wrong size")));
        }
        out.insert(
            name.to_string(),
            Tensor {
                shape: dims,
                dtype: view.dtype(),
                data: view.data().to_vec(),
            },
        );
    }
    Ok((out, meta))
}

// The safetensors crate has different diagnostics and validates some files more
// strictly. Recover the portable loader's diagnostics for malformed headers.
fn diagnose(filename: &str, bytes: &[u8], err: safetensors::SafeTensorError) -> Error {
    let Some((length, body)) = bytes.split_first_chunk::<8>() else {
        return invalid(format!("{filename} is too small to be safetensors"));
    };
    let Some((header, data)) = usize::try_from(u64::from_le_bytes(*length))
        .ok()
        .and_then(|len| body.split_at_checked(len))
    else {
        return invalid(format!("{filename} has a bad safetensors header"));
    };
    let Ok(header) = serde_json::from_slice::<Value>(header) else {
        return invalid(format!("{filename} has a bad safetensors header"));
    };
    let Some(entries) = header.as_object() else {
        return invalid(format!("{filename} safetensors header must be an object"));
    };
    for (name, info) in entries {
        if name == "__metadata__" {
            if !info.is_object() {
                return invalid(format!("{filename} safetensors metadata must be an object"));
            }
            continue;
        }
        let Some([start, stop]) = info["data_offsets"].as_array().map(Vec::as_slice) else {
            continue;
        };
        let integer = |value: &Value| value.as_i64().map(i128::from).or_else(|| value.as_u64().map(i128::from));
        let (Some(start), Some(stop)) = (integer(start), integer(stop)) else {
            continue;
        };
        if start < 0 || stop < start || stop > data.len() as i128 {
            return invalid(format!("{filename} tensor {name} has an out-of-range offset"));
        }
    }
    invalid(err.to_string())
}

pub fn f64_data(tensor: &Tensor) -> Result<Vec<f64>, Error> {
    match tensor.dtype {
        Dtype::F32 => Ok(chunks(&tensor.data, f32::from_le_bytes)?.into_iter().map(f64::from).collect()),
        Dtype::F64 => chunks(&tensor.data, f64::from_le_bytes),
        _ => Err(shape("expected a float tensor")),
    }
}

pub fn u8_data(tensor: &Tensor) -> Result<Vec<u8>, Error> {
    match tensor.dtype {
        Dtype::U8 => Ok(tensor.data.clone()),
        _ => Err(shape("expected a byte tensor")),
    }
}

pub fn i64_data(tensor: &Tensor) -> Result<Vec<i64>, Error> {
    match tensor.dtype {
        Dtype::I64 => chunks(&tensor.data, i64::from_le_bytes),
        Dtype::I32 => Ok(chunks(&tensor.data, i32::from_le_bytes)?.into_iter().map(i64::from).collect()),
        _ => Err(shape("expected an integer tensor")),
    }
}

fn chunks<T, const N: usize>(data: &[u8], convert: fn([u8; N]) -> T) -> Result<Vec<T>, Error> {
    if data.len() % N != 0 {
        return Err(invalid("tensor data is not a whole number of elements"));
    }
    Ok(data.chunks_exact(N).map(|chunk| convert(chunk.try_into().unwrap())).collect())
}
