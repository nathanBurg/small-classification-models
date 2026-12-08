//! Fitted tabular encoder state shared by training and prediction.

use std::{collections::HashMap, fs, path::Path};

use safetensors::tensor::{Dtype, TensorView, serialize};
use scm_core::types::{EncoderRef, EncoderState};
use scm_core::{content_hash_bytes, python_strip};
use serde_json::{Map, Value, json};

use crate::error::{invalid, python_repr};
use crate::{Error, publish, tensors};

const FORMAT: &str = "scm-tabular-ops";
const OPS: &str = "tabular.json";
const TENSORS: &str = "tabular.safetensors";

/// Files to publish beside the head and manifest.
pub type StateFiles = Vec<(String, Vec<u8>)>;

#[derive(Debug)]
pub(crate) struct Tabular {
    columns: Vec<(String, Op)>,
    width: usize,
}

#[derive(Debug)]
enum Op {
    Standardize(f64, f64),
    OneHot(Vec<String>),
    Ordinal(Vec<String>),
}

impl Tabular {
    pub(crate) fn load(dir: &Path, encoder: &EncoderRef) -> Result<Self, Error> {
        let state = encoder
            .state
            .as_ref()
            .filter(|s| s.format == FORMAT && s.schema_version == 1)
            .ok_or_else(|| invalid("tabular encoder state is missing"))?;
        let ops = read_checked(dir, state, OPS)?;
        let bytes = read_checked(dir, state, TENSORS)?;
        for name in state.files.keys().filter(|name| !matches!(name.as_str(), OPS | TENSORS)) {
            read_checked(dir, state, name)?;
        }
        let payload: Value = serde_json::from_slice(&ops).map_err(|_| invalid("could not read tabular.json"))?;
        let columns = payload["columns"]
            .as_array()
            .filter(|cols| !cols.is_empty() && payload["format"] == FORMAT && payload["schema_version"].as_f64() == Some(1.0))
            .ok_or_else(|| invalid("tabular.json is not a tabular transform"))?;
        let (tensors, _) = tensors::parse(TENSORS, &bytes)?;
        let numeric = columns.iter().filter(|column| column["op"] == "standardize").count();
        let stats = |name| -> Result<Vec<f64>, Error> {
            let values = match tensors.get(name) {
                Some(tensor) if matches!(tensor.dtype, Dtype::I32 | Dtype::I64) => {
                    tensors::i64_data(tensor)?.into_iter().map(|n| n as f64).collect()
                }
                Some(tensor) if tensor.dtype == Dtype::U8 => tensors::u8_data(tensor)?.into_iter().map(f64::from).collect(),
                Some(tensor) => tensors::f64_data(tensor)?,
                None => vec![f64::NAN],
            };
            if values.len() != numeric {
                return Err(invalid("tabular.safetensors mean and scale do not match the numeric columns"));
            }
            Ok(values)
        };
        let means = stats("mean")?;
        let scales = stats("scale")?;
        let mut stats = means.into_iter().zip(scales);
        let mut width = 0;
        let mut fitted = Vec::new();
        for column in columns.iter().filter(|col| col.is_object()) {
            let op = column.get("op").map(state_text).ok_or_else(|| invalid("'op'"))?;
            let vocab = || -> Result<Vec<String>, Error> {
                match &column["vocab"] {
                    Value::Null => Ok(Vec::new()),
                    Value::Array(items) => Ok(items.iter().map(state_text).collect()),
                    Value::String(text) => Ok(text.chars().map(|ch| ch.to_string()).collect()),
                    Value::Object(items) => Ok(items.keys().cloned().collect()),
                    _ => Err(invalid("invalid tabular vocab")),
                }
            };
            let op = match op.as_str() {
                "standardize" => {
                    let (mean, scale) = stats.next().expect("counted numeric columns");
                    Op::Standardize(mean, scale)
                }
                "onehot" => Op::OneHot(vocab()?),
                "ordinal" => Op::Ordinal(vocab()?),
                _ => return Err(invalid(format!("unknown tabular op {}", python_repr(&op)))),
            };
            width += if let Op::OneHot(vocab) = &op { vocab.len() } else { 1 };
            let name = column.get("name").map(state_text).ok_or_else(|| invalid("'name'"))?;
            fitted.push((name, op));
        }
        if payload["dim"].as_f64() != Some(width as f64) {
            return Err(invalid(format!("tabular.json does not match fitted width {width}")));
        }
        if width != encoder.dim as usize {
            return Err(invalid(format!(
                "encoder {} dim {width} does not match manifest dim {}",
                encoder.name, encoder.dim
            )));
        }
        Ok(Self { columns: fitted, width })
    }

    pub(crate) fn encode(&self, rows: &[Map<String, Value>]) -> Result<ndarray::Array2<f64>, Error> {
        let mut matrix = ndarray::Array2::zeros((rows.len(), self.width));
        for (row, mut output) in rows.iter().zip(matrix.rows_mut()) {
            let absent: Vec<_> = self
                .columns
                .iter()
                .filter_map(|(name, _)| (!row.contains_key(name)).then_some(name.as_str()))
                .collect();
            if !absent.is_empty() {
                return Err(invalid(format!("missing tabular column(s): {}", absent.join(", "))));
            }
            let mut cursor = 0;
            for (name, op) in &self.columns {
                let cell = &row[name];
                match op {
                    Op::Standardize(mean, scale) => {
                        if *scale == 0.0 {
                            return Err(invalid("float division by zero"));
                        }
                        output[cursor] = f64::from(((number(cell).unwrap_or(*mean) - mean) / scale) as f32);
                        cursor += 1;
                    }
                    Op::OneHot(vocab) => {
                        if let Some(index) = category_slot(cell, vocab) {
                            output[cursor + index] = 1.0;
                        }
                        cursor += vocab.len();
                    }
                    Op::Ordinal(vocab) => {
                        output[cursor] = f64::from(category_slot(cell, vocab).map_or(0, |i| i + 1) as f32);
                        cursor += 1;
                    }
                }
            }
        }
        Ok(matrix)
    }
}

fn category_slot(cell: &Value, vocab: &[String]) -> Option<usize> {
    let key = (!missing(cell)).then(|| category(cell))?;
    vocab.iter().position(|value| *value == key)
}

fn state_text(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Null => "None".into(),
        _ => value.to_string(),
    }
}

pub(crate) fn read_checked(dir: &Path, state: &EncoderState, name: &str) -> Result<Vec<u8>, Error> {
    let missing_file = || invalid(format!("missing encoder state file {name}"));
    let expected = state.files.get(name).ok_or_else(missing_file)?;
    let path = dir.join(crate::bare_name(name).map_err(|_| missing_file())?);
    publish::refuse_symlink(&path, "read").map_err(|_| missing_file())?;
    if !path.is_file() {
        return Err(missing_file());
    }
    let bytes = fs::read(path).map_err(|_| missing_file())?;
    let actual = content_hash_bytes(&bytes);
    if actual != *expected {
        return Err(invalid(format!(
            "encoder state sha256 mismatch for {name}: manifest has {expected}, file is {actual}"
        )));
    }
    Ok(bytes)
}

/// Serialize a fitted transform and its manifest digests.
pub fn save_state(width: usize, columns: &[Value], means: &[f64], scales: &[f64]) -> Result<(EncoderState, StateFiles), Error> {
    let ops = json!({"format": FORMAT, "schema_version": 1, "dim": width, "columns": columns});
    let mean: Vec<_> = means.iter().flat_map(|v| v.to_le_bytes()).collect();
    let scale: Vec<_> = scales.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mean = TensorView::new(Dtype::F64, vec![means.len()], &mean).map_err(|err| invalid(err.to_string()))?;
    let scale = TensorView::new(Dtype::F64, vec![scales.len()], &scale).map_err(|err| invalid(err.to_string()))?;
    let tensors = serialize(
        [("mean", mean), ("scale", scale)],
        &Some(HashMap::from([("format".into(), FORMAT.into())])),
    )
    .map_err(|err| invalid(err.to_string()))?;
    let ops = serde_json::to_vec_pretty(&ops).map_err(|err| invalid(err.to_string()))?;
    let state: StateFiles = vec![(OPS.into(), ops), (TENSORS.into(), tensors)];
    let files = state
        .iter()
        .map(|(name, bytes)| (name.clone(), content_hash_bytes(bytes)))
        .collect();
    let manifest = EncoderState {
        format: FORMAT.into(),
        schema_version: 1,
        files,
    };
    Ok((manifest, state))
}

/// Whether a feature cell is missing.
pub fn missing(value: &Value) -> bool {
    value.is_null()
        || value.as_array().is_some_and(Vec::is_empty)
        || value.as_str().is_some_and(|s| {
            matches!(
                python_strip(s).to_lowercase().as_str(),
                "" | "nan" | "na" | "n/a" | "null" | "none" | "inf" | "+inf" | "-inf"
            )
        })
}

/// Parse a finite numeric feature cell.
pub fn number(value: &Value) -> Option<f64> {
    value
        .as_f64()
        .or_else(|| parse_number(python_strip(value.as_str()?)))
        .filter(|v| v.is_finite())
}

// Decimal zeroes from CPython 3.12's unicodedata.decimal (Unicode 15.0).
const DECIMAL_ZEROES: &[u32] = &[
    0x0030, 0x0660, 0x06f0, 0x07c0, 0x0966, 0x09e6, 0x0a66, 0x0ae6, 0x0b66, 0x0be6, 0x0c66, 0x0ce6, 0x0d66, 0x0de6, 0x0e50, 0x0ed0, 0x0f20,
    0x1040, 0x1090, 0x17e0, 0x1810, 0x1946, 0x19d0, 0x1a80, 0x1a90, 0x1b50, 0x1bb0, 0x1c40, 0x1c50, 0xa620, 0xa8d0, 0xa900, 0xa9d0, 0xa9f0,
    0xaa50, 0xabf0, 0xff10, 0x104a0, 0x10d30, 0x11066, 0x110f0, 0x11136, 0x111d0, 0x112f0, 0x11450, 0x114d0, 0x11650, 0x116c0, 0x11730,
    0x118e0, 0x11950, 0x11c50, 0x11d50, 0x11da0, 0x11f50, 0x16a60, 0x16ac0, 0x16b50, 0x1d7ce, 0x1d7d8, 0x1d7e2, 0x1d7ec, 0x1d7f6, 0x1e140,
    0x1e2f0, 0x1e4f0, 0x1e950, 0x1fbf0,
];

fn decimal_digit(ch: char) -> Option<u8> {
    let code = u32::from(ch);
    let index = DECIMAL_ZEROES.partition_point(|&zero| zero <= code);
    let offset = code - DECIMAL_ZEROES[index.checked_sub(1)?];
    (offset < 10).then(|| b'0' + offset as u8)
}

fn parse_number(text: &str) -> Option<f64> {
    // Rust accepts the same ASCII float grammar once digit separators are removed.
    if text.is_ascii() && !text.contains('_') {
        return parse_ascii_number(text);
    }
    let mut ascii = text
        .chars()
        .map(|ch| if ch.is_ascii() { Some(ch as u8) } else { decimal_digit(ch) })
        .collect::<Option<Vec<_>>>()?;
    // PEP 515: each underscore must have a decimal digit on both sides.
    let digit = |index| ascii.get(index).is_some_and(u8::is_ascii_digit);
    if ascii
        .iter()
        .enumerate()
        .any(|(i, &b)| b == b'_' && (!digit(i.wrapping_sub(1)) || !digit(i + 1)))
    {
        return None;
    }
    ascii.retain(|&b| b != b'_');
    parse_ascii_number(std::str::from_utf8(&ascii).ok()?)
}

fn parse_ascii_number(text: &str) -> Option<f64> {
    let value = text.parse::<f64>().ok()?;
    // Rust caps parsed exponents. Normalize long mantissas before they can cancel the cap.
    if text.len() < 0x10000 {
        return Some(value);
    }
    let Some((mantissa, exponent)) = text.split_once(['e', 'E']) else {
        return Some(value);
    };
    let sign = if mantissa.starts_with('-') { "-" } else { "" };
    let mantissa = mantissa.strip_prefix(['+', '-']).unwrap_or(mantissa);
    let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let digits = [whole, fraction].concat();
    let significant = digits.trim_start_matches('0');
    if significant.is_empty() {
        return Some(value);
    }
    let power = exponent
        .parse::<i64>()
        .unwrap_or(if exponent.starts_with('-') { i64::MIN } else { i64::MAX });
    let shift = whole.len() as i128 - (digits.len() - significant.len()) as i128 - 1;
    let power = (i128::from(power) + shift).clamp(-400, 400);
    format!("{sign}{}.{}e{power}", &significant[..1], &significant[1..]).parse().ok()
}

/// Normalize a categorical feature cell.
pub fn category(value: &Value) -> String {
    if let Some(s) = value.as_str() {
        python_strip(s).into()
    } else if let Some(n) = value.as_number().filter(|n| n.is_f64()).and_then(|n| n.as_f64()) {
        if n.fract() == 0.0 {
            format!("{:.0}", if n == 0.0 { 0.0 } else { n })
        } else {
            let text = format!("{n:?}");
            match text.split_once('e') {
                Some((base, exponent)) => format!("{base}e{:+03}", exponent.parse::<i32>().unwrap()),
                None => text,
            }
        }
    } else {
        value.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn string_numbers_match_python() {
        let golden = include_str!("../tests/oracle/tabular_numbers.json");
        let mut lines = golden.lines();
        let numbers = lines.next().unwrap();
        let expected: Vec<(String, Option<u64>)> = serde_json::from_str(numbers).unwrap();
        for (cell, bits) in expected {
            assert_eq!(number(&json!(cell)).map(f64::to_bits), bits, "{cell:?}");
        }
        let expected: Vec<Option<u64>> = serde_json::from_str(lines.next().unwrap()).unwrap();
        let zeroes = "0".repeat(1_000_000);
        for (cell, bits) in [format!("1{zeroes}e-1000000"), format!("0.{zeroes}1e1000001")]
            .into_iter()
            .zip(expected)
        {
            assert_eq!(number(&json!(cell)).map(f64::to_bits), bits);
        }
        let expected: Vec<(u32, u8)> = serde_json::from_str(lines.next().unwrap()).unwrap();
        let actual: Vec<_> = (0..=0x10ffff)
            .filter_map(|code| Some((code, decimal_digit(char::from_u32(code)?)? - b'0')))
            .collect();
        assert_eq!(actual, expected, "decimal digit table differs from Python");
    }
}
