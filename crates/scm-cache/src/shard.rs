//! Shard bytes match Python `dump_safetensors` (sorted compact JSON, `\uXXXX` escapes).

use crate::Error;
use crate::error::inv;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

type Meta = BTreeMap<String, String>;
type Spans = BTreeMap<String, Span>;
const META_KEYS: [&str; 5] = ["schema_version", "fingerprint", "backend", "backend_version", "created_at"];

#[derive(Clone, Debug)]
pub struct View {
    pub metadata: Meta,
    pub count: usize,
    pub dim: usize,
    pub data_start: u64,
    pub vector_at: u64,
}

pub fn encode(
    fingerprint: &str,
    backend: &str,
    backend_version: &str,
    created_at: &str,
    dim: usize,
    keys: &[[u8; 32]],
    vectors: &[f32],
) -> Result<Vec<u8>, Error> {
    let fingerprint = crate::hex64(fingerprint, "fingerprint")?;
    crate::created_at_ok(created_at)?;
    let count = keys.len();
    if count == 0 || dim == 0 || vectors.len() != count * dim {
        inv!("shard must store a non-empty [n, dim] matrix");
    }
    if vectors.iter().any(|value| !value.is_finite()) {
        inv!("vector must be finite");
    }
    let mut seen = std::collections::HashSet::new();
    if keys.iter().any(|key| !seen.insert(*key)) {
        inv!("shard contains a duplicate key row");
    }
    let mut vector_bytes = Vec::with_capacity(vectors.len() * 4);
    for value in vectors {
        vector_bytes.extend_from_slice(&value.to_le_bytes());
    }
    let mut key_bytes = Vec::with_capacity(count * 32);
    for key in keys {
        key_bytes.extend_from_slice(key);
    }
    let vector_end = vector_bytes.len();
    let header = json!({
        "__metadata__": {
            "backend": backend,
            "backend_version": backend_version,
            "created_at": created_at,
            "fingerprint": fingerprint,
            "schema_version": "1",
        },
        "keys": {
            "data_offsets": [vector_end, vector_end + key_bytes.len()],
            "dtype": "U8",
            "shape": [count, 32],
        },
        "vectors": {"data_offsets": [0, vector_end], "dtype": "F32", "shape": [count, dim]},
    });
    let mut encoded = ascii_json(&header)?;
    encoded.resize(encoded.len().next_multiple_of(8), b' ');
    let mut out = (encoded.len() as u64).to_le_bytes().to_vec();
    out.extend(encoded);
    out.extend(vector_bytes);
    out.extend(key_bytes);
    Ok(out)
}

fn ascii_json(value: &Value) -> Result<Vec<u8>, Error> {
    let raw = serde_json::to_vec(value).map_err(|err| Error::invalid(err.to_string()))?;
    let text = std::str::from_utf8(&raw).map_err(|err| Error::invalid(err.to_string()))?;
    let mut out = Vec::with_capacity(text.len());
    for ch in text.chars() {
        // Python json.dumps(ensure_ascii=True) escapes DEL; serde_json leaves it raw.
        if ch == '\u{007f}' {
            out.extend(b"\\u007f");
            continue;
        }
        if ch.is_ascii() {
            out.push(ch as u8);
            continue;
        }
        let mut units = [0u16; 2];
        for unit in ch.encode_utf16(&mut units) {
            out.extend(format!("\\u{unit:04x}").bytes());
        }
    }
    Ok(out)
}

pub fn read_keys(path: &Path) -> Result<(View, Vec<[u8; 32]>), Error> {
    let (view, spans, mut file) = open_header(path)?;
    let span = &spans["keys"];
    let mut raw = vec![0u8; span.stop.saturating_sub(span.start)];
    let Some(at) = view.data_start.checked_add(span.start as u64) else {
        inv!("safetensors header length is invalid");
    };
    read_at(&mut file, path, at, &mut raw)?;
    let mut keys = Vec::with_capacity(view.count);
    let mut seen = std::collections::HashSet::new();
    for row in raw.chunks_exact(32) {
        let mut key = [0u8; 32];
        key.copy_from_slice(row);
        if !seen.insert(key) {
            inv!("{} contains a duplicate key row", name(path));
        }
        keys.push(key);
    }
    Ok((view, keys))
}

pub fn read_vector(file: &mut File, path: &Path, view: &View, row: usize) -> Result<Vec<f32>, Error> {
    if row >= view.count {
        inv!("{} row is out of range", name(path));
    }
    let Some(width) = view.dim.checked_mul(4) else {
        inv!("safetensors header length is invalid");
    };
    let Some(row_bytes) = row.checked_mul(width) else {
        inv!("safetensors header length is invalid");
    };
    let Some(at) = view
        .data_start
        .checked_add(view.vector_at)
        .and_then(|base| base.checked_add(row_bytes as u64))
    else {
        inv!("safetensors header length is invalid");
    };
    let mut raw = vec![0u8; width];
    read_at(file, path, at, &mut raw)?;
    let mut out = Vec::with_capacity(view.dim);
    for chunk in raw.chunks_exact(4) {
        let value = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if !value.is_finite() {
            inv!("{} contains NaN or infinity", name(path));
        }
        out.push(value);
    }
    Ok(out)
}

fn parse_json(bytes: &[u8]) -> Result<Value, Error> {
    use serde::de::{DeserializeSeed, Deserializer, Visitor};
    struct Strict;
    impl<'de> DeserializeSeed<'de> for Strict {
        type Value = Value;
        fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Value, D::Error> {
            deserializer.deserialize_any(Json)
        }
    }
    struct Json;
    impl<'de> Visitor<'de> for Json {
        type Value = Value;
        fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
            formatter.write_str("json")
        }
        fn visit_bool<E: serde::de::Error>(self, value: bool) -> Result<Value, E> {
            Ok(Value::Bool(value))
        }
        fn visit_i64<E: serde::de::Error>(self, value: i64) -> Result<Value, E> {
            Ok(Value::Number(value.into()))
        }
        fn visit_u64<E: serde::de::Error>(self, value: u64) -> Result<Value, E> {
            Ok(Value::Number(value.into()))
        }
        fn visit_f64<E: serde::de::Error>(self, value: f64) -> Result<Value, E> {
            serde_json::Number::from_f64(value)
                .map(Value::Number)
                .ok_or_else(|| E::custom("safetensors header is invalid"))
        }
        fn visit_str<E: serde::de::Error>(self, value: &str) -> Result<Value, E> {
            Ok(Value::String(value.to_owned()))
        }
        fn visit_string<E: serde::de::Error>(self, value: String) -> Result<Value, E> {
            Ok(Value::String(value))
        }
        fn visit_unit<E: serde::de::Error>(self) -> Result<Value, E> {
            Ok(Value::Null)
        }
        fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<Value, A::Error> {
            let mut out = Vec::new();
            while let Some(item) = seq.next_element_seed(Strict)? {
                out.push(item);
            }
            Ok(Value::Array(out))
        }
        fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<Value, A::Error> {
            let mut out = serde_json::Map::new();
            while let Some(key) = map.next_key::<String>()? {
                let value = map.next_value_seed(Strict)?;
                if out.insert(key.clone(), value).is_some() {
                    return Err(serde::de::Error::custom(format!("duplicate safetensors key {key:?}")));
                }
            }
            Ok(Value::Object(out))
        }
    }
    let mut de = serde_json::Deserializer::from_slice(bytes);
    let value = Strict.deserialize(&mut de).map_err(|err| {
        let text = err.to_string();
        if text.contains("duplicate safetensors key") {
            Error::invalid(text)
        } else {
            Error::invalid("safetensors header is invalid")
        }
    })?;
    de.end().map_err(|_| Error::invalid("safetensors header is invalid"))?;
    Ok(value)
}

fn open_header(path: &Path) -> Result<(View, Spans, File), Error> {
    let mut file = File::open(path).map_err(|err| Error::io(path, &err))?;
    let size = file.metadata().map_err(|err| Error::io(path, &err))?.len();
    if size < 8 {
        inv!("safetensors header is too small");
    }
    let mut prefix = [0u8; 8];
    read_at(&mut file, path, 0, &mut prefix)?;
    let header_len = u64::from_le_bytes(prefix);
    if header_len > 100_000_000 || header_len > size.saturating_sub(8) {
        inv!("safetensors header length is invalid");
    }
    let data_start = 8 + header_len;
    let mut bytes = vec![0u8; header_len as usize];
    read_at(&mut file, path, 8, &mut bytes)?;
    let value = parse_json(&bytes)?;
    let object = value
        .as_object()
        .ok_or_else(|| Error::invalid("safetensors header must be an object"))?;
    let metadata = metadata(object.get("__metadata__"))?;
    let mut spans = BTreeMap::new();
    for (key, info) in object {
        if key != "__metadata__" {
            spans.insert(key.clone(), span(key, info)?);
        }
    }
    let Some(data_len) = usize::try_from(size.saturating_sub(data_start)).ok() else {
        inv!("safetensors header length is invalid");
    };
    cover(&spans, data_len)?;
    Ok((view_from(path, metadata, &spans, data_start)?, spans, file))
}

fn metadata(value: Option<&Value>) -> Result<Meta, Error> {
    let Some(value) = value else {
        return Ok(BTreeMap::new());
    };
    let object = value
        .as_object()
        .ok_or_else(|| Error::invalid("safetensors metadata must be an object"))?;
    let mut out = BTreeMap::new();
    for (key, item) in object {
        let Some(text) = item.as_str() else {
            inv!("safetensors metadata values must be strings")
        };
        out.insert(key.clone(), text.to_string());
    }
    Ok(out)
}

struct Span {
    start: usize,
    stop: usize,
    shape: Vec<usize>,
    dtype: &'static str,
}

fn span(label: &str, info: &Value) -> Result<Span, Error> {
    let object = info
        .as_object()
        .ok_or_else(|| Error::invalid(format!("tensor {label} metadata is invalid")))?;
    let dtype = match object.get("dtype").and_then(Value::as_str) {
        Some("F32") => "F32",
        Some("U8") => "U8",
        Some(other) => inv!("unsupported dtype {other}"),
        None => inv!("tensor {label} metadata is invalid"),
    };
    let shape = object
        .get("shape")
        .and_then(Value::as_array)
        .ok_or_else(|| Error::invalid(format!("tensor {label} metadata is invalid")))?;
    let offsets = object
        .get("data_offsets")
        .and_then(Value::as_array)
        .ok_or_else(|| Error::invalid(format!("tensor {label} metadata is invalid")))?;
    if offsets.len() != 2 {
        inv!("tensor {label} metadata is invalid");
    }
    Ok(Span {
        start: header_int(&offsets[0], "data_offsets")?,
        stop: header_int(&offsets[1], "data_offsets")?,
        shape: shape.iter().map(|item| header_int(item, "shape")).collect::<Result<_, _>>()?,
        dtype,
    })
}

fn header_int(value: &Value, label: &str) -> Result<usize, Error> {
    let Some(number) = value.as_u64() else {
        inv!("{label} must be a non-negative integer")
    };
    if number > (1u64 << 53) - 1 {
        inv!("{label} exceeds 2^53-1");
    }
    usize::try_from(number).map_err(|_| Error::invalid(format!("{label} exceeds 2^53-1")))
}

fn cover(spans: &Spans, data_len: usize) -> Result<(), Error> {
    let mut covered = 0usize;
    let mut ordered: Vec<_> = spans.iter().collect();
    ordered.sort_by_key(|(_, span)| span.start);
    for (label, span) in ordered {
        if span.start != covered || span.stop < span.start {
            inv!("safetensors offsets are not contiguous");
        }
        let width = if span.dtype == "F32" { 4 } else { 1 };
        let mut count = 1usize;
        for dim in &span.shape {
            count = count
                .checked_mul(*dim)
                .ok_or_else(|| Error::invalid(format!("tensor {label} has the wrong number of bytes")))?;
        }
        let nbytes = count
            .checked_mul(width)
            .ok_or_else(|| Error::invalid(format!("tensor {label} has the wrong number of bytes")))?;
        if span.stop.checked_sub(span.start) != Some(nbytes) {
            inv!("tensor {label} has the wrong number of bytes");
        }
        covered = span.stop;
    }
    if covered != data_len {
        inv!("safetensors data length does not match offsets");
    }
    Ok(())
}

fn view_from(path: &Path, metadata: Meta, spans: &Spans, data_start: u64) -> Result<View, Error> {
    let label = name(path);
    if spans.len() != 2 || !spans.contains_key("vectors") || !spans.contains_key("keys") {
        inv!("{label} must contain only vectors and keys");
    }
    let vectors = &spans["vectors"];
    let keys = &spans["keys"];
    if vectors.dtype != "F32" {
        inv!("{label} vectors must be F32");
    }
    if keys.dtype != "U8" {
        inv!("{label} keys must be U8");
    }
    if vectors.shape.len() != 2 || keys.shape.len() != 2 || keys.shape[1] != 32 {
        inv!("{label} has an unexpected tensor shape");
    }
    if vectors.shape[1] == 0 {
        inv!("{label} vector dim must be greater than 0");
    }
    if vectors.shape[0] != keys.shape[0] || vectors.shape[0] == 0 {
        inv!("{label} must store the same non-zero number of keys and vectors");
    }
    let unknown: Vec<_> = metadata.keys().filter(|key| !META_KEYS.contains(&key.as_str())).collect();
    if !unknown.is_empty() {
        inv!("{label} has unexpected metadata {unknown:?}");
    }
    if metadata.get("schema_version").map(String::as_str) != Some("1") {
        inv!("{label} schema_version must be \"1\"");
    }
    Ok(View {
        metadata,
        count: vectors.shape[0],
        dim: vectors.shape[1],
        data_start,
        vector_at: vectors.start as u64,
    })
}

fn read_at(file: &mut File, path: &Path, offset: u64, buf: &mut [u8]) -> Result<(), Error> {
    file.seek(SeekFrom::Start(offset)).map_err(|err| Error::io(path, &err))?;
    file.read_exact(buf).map_err(|err| Error::io(path, &err))
}

fn name(path: &Path) -> String {
    path.file_name().and_then(|text| text.to_str()).unwrap_or("shard").to_string()
}
