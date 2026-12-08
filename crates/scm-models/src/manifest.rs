use crate::error::{Error, invalid, python_repr};
use scm_core::ModelManifest;
use serde_json::Value;

const REQUIRED: &[&str] = &[
    "schema_version",
    "artifact_id",
    "created_at",
    "producer",
    "portable",
    "task",
    "encoders",
    "features",
    "head",
    "dataset",
    "metrics",
    "performance",
    "inference",
];

pub fn load_manifest(text: &str) -> Result<ModelManifest, Error> {
    let value: Value = serde_json::from_str(text).map_err(|_| invalid("manifest.json is not valid JSON"))?;
    let obj = value.as_object().ok_or_else(|| invalid("manifest.json must be an object"))?;
    match obj.get("schema_version") {
        Some(Value::Number(n)) if n.is_i64() && n.as_i64() == Some(1) => {}
        other => {
            let found = match other {
                None | Some(Value::Null) => "None".into(),
                Some(Value::Bool(true)) => "True".into(),
                Some(Value::Bool(false)) => "False".into(),
                Some(Value::String(text)) => python_repr(text),
                Some(value) => value.to_string(),
            };
            return Err(Error::UnsupportedVersion(found));
        }
    }
    for key in REQUIRED {
        if !obj.contains_key(*key) {
            return Err(invalid(format!("manifest missing {key}")));
        }
    }
    if obj
        .get("features")
        .and_then(Value::as_object)
        .is_some_and(|block| block.contains_key("fusion"))
    {
        return Err(Error::Unsupported("fusion model is not servable in Rust yet".into()));
    }
    serde_json::from_value(value).map_err(|err| invalid(format!("manifest failed validation: {err}")))
}
