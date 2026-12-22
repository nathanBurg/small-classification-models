//! `binding_sha256` from `artifact.py`. Missing head metadata skips the check.

use crate::error::{Error, invalid};
use scm_core::{FeatureOp, ModelManifest};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

pub(crate) fn digest(manifest: &ModelManifest) -> Result<String, Error> {
    Ok(hex::encode(Sha256::digest(payload(manifest)?)))
}

pub fn verify(manifest: &ModelManifest, expected: &str) -> Result<(), Error> {
    let actual = digest(manifest)?;
    if actual == expected {
        Ok(())
    } else {
        Err(Error::BindingMismatch {
            expected: expected.into(),
            actual,
        })
    }
}

fn payload(manifest: &ModelManifest) -> Result<Vec<u8>, Error> {
    let task = &manifest.task;
    let classes = match &task.classes {
        Some(names) => Value::Array(names.iter().cloned().map(Value::String).collect()),
        None => Value::Null,
    };
    let metric = match &task.primary_metric {
        Some(metric) => Value::String(metric.clone()),
        None => Value::Null,
    };
    let kind = serde_json::to_value(task.task_type).map_err(|err| invalid(err.to_string()))?;
    let mut body = serde_json::json!({
        "classes": classes,
        "dims": manifest.encoders.iter().map(|enc| enc.dim).collect::<Vec<_>>(),
        "features": manifest.features.iter().map(feature_json).collect::<Vec<_>>(),
        "fingerprints": manifest.encoders.iter().map(|enc| &enc.fingerprint).collect::<Vec<_>>(),
        "head_classes": manifest.head.params.get("classes").cloned().unwrap_or(Value::Null),
        "task": {"primary_metric": metric, "target": &task.target, "type": kind},
    });
    if task.task_type == scm_core::TaskType::Multilabel {
        // Binding JSON supports integers. Preserve the exact comparison boundary.
        let cuts = crate::linear::thresholds(&manifest.head.params, task.classes.as_ref().map_or(0, Vec::len))?;
        body["threshold_bits"] = serde_json::json!(cuts.into_iter().map(f64::to_bits).collect::<Vec<_>>());
    }
    python_json(&body)
}

/// Canonical token used by Python's FeatureCache.
pub fn ops_cache_token(ops: &[FeatureOp]) -> Result<String, Error> {
    let value = Value::Array(ops.iter().map(feature_json).collect());
    String::from_utf8(python_json(&value)?).map_err(|err| invalid(err.to_string()))
}

fn feature_json(op: &FeatureOp) -> Value {
    let mut map = Map::new();
    map.insert("op".into(), Value::String(op.op.clone()));
    if let Some(n) = op.n_components {
        map.insert("n_components".into(), Value::from(n));
    }
    if let Some(whiten) = op.whiten {
        map.insert("whiten".into(), Value::Bool(whiten));
    }
    if let Some(tensors) = &op.tensors {
        let mut names = Map::new();
        for (key, value) in tensors {
            names.insert(key.clone(), Value::String(value.clone()));
        }
        map.insert("tensors".into(), Value::Object(names));
    }
    Value::Object(map)
}

/// `json.dumps(..., sort_keys=True, separators=(',', ':'), ensure_ascii=True)`.
fn python_json(value: &Value) -> Result<Vec<u8>, Error> {
    let mut out = Vec::new();
    write_json(&mut out, value)?;
    Ok(out)
}

fn write_json(out: &mut Vec<u8>, value: &Value) -> Result<(), Error> {
    match value {
        Value::Null => out.extend(b"null"),
        Value::Bool(flag) => out.extend(if *flag { b"true" as &[u8] } else { b"false" }),
        Value::Number(number) => {
            let text = match (number.as_i64(), number.as_u64()) {
                (Some(value), _) => value.to_string(),
                (_, Some(value)) => value.to_string(),
                _ => return Err(invalid("model binding could not be hashed")),
            };
            out.extend(text.into_bytes());
        }
        Value::String(text) => write_string(out, text),
        Value::Array(items) => {
            out.push(b'[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push(b',');
                }
                write_json(out, item)?;
            }
            out.push(b']');
        }
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort_unstable();
            out.push(b'{');
            for (index, key) in keys.iter().enumerate() {
                if index > 0 {
                    out.push(b',');
                }
                write_string(out, key);
                out.push(b':');
                write_json(out, &map[*key])?;
            }
            out.push(b'}');
        }
    }
    Ok(())
}

fn write_string(out: &mut Vec<u8>, text: &str) {
    out.push(b'"');
    for ch in text.chars() {
        match ch {
            '"' => out.extend(b"\\\""),
            '\\' => out.extend(b"\\\\"),
            '\u{0008}' => out.extend(b"\\b"),
            '\u{000c}' => out.extend(b"\\f"),
            '\n' => out.extend(b"\\n"),
            '\r' => out.extend(b"\\r"),
            '\t' => out.extend(b"\\t"),
            c if c.is_ascii() && !c.is_ascii_control() => out.push(c as u8),
            c => escape(out, c as u32),
        }
    }
    out.push(b'"');
}

fn escape(out: &mut Vec<u8>, n: u32) {
    if n <= 0xffff {
        out.extend(format!("\\u{n:04x}").into_bytes());
        return;
    }
    let n = n - 0x10000;
    let hi = 0xd800 + (n >> 10);
    let lo = 0xdc00 + (n & 0x3ff);
    out.extend(format!("\\u{hi:04x}\\u{lo:04x}").into_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_object_matches_dumps() {
        let value = serde_json::json!({
            "😀": 1,
            "\u{e000}": 2,
            "/": "a/b",
            "n": "\n",
            "q": "\"\\",
            "c": "\u{0001}",
        });
        let got = String::from_utf8(python_json(&value).unwrap()).unwrap();
        assert_eq!(got, r#"{"/":"a/b","c":"\u0001","n":"\n","q":"\"\\","\ue000":2,"\ud83d\ude00":1}"#);
    }

    #[test]
    fn non_ascii_binding_matches_python_fixture() {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        let case: Value = serde_json::from_str(&std::fs::read_to_string(root.join("binding.json")).unwrap()).unwrap();
        let text = std::fs::read_to_string(root.join("logreg/manifest.json")).unwrap();
        let mut manifest = crate::manifest::load_manifest(&text).unwrap();
        let classes = case["classes"].clone();
        manifest.task.classes = Some(
            classes
                .as_array()
                .unwrap()
                .iter()
                .map(|item| item.as_str().unwrap().to_string())
                .collect(),
        );
        manifest.task.target = case["target"].as_str().unwrap().to_string();
        manifest.head.params.insert("classes".into(), classes);
        let actual = hex::encode(Sha256::digest(payload(&manifest).unwrap()));
        assert_eq!(actual, case["sha"].as_str().unwrap());
    }
}
