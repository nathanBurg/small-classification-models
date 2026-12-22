use std::fs::File;
use std::path::Path;

use scm_core::{EncoderSpec, Error, Modality, Result};

pub const ORT_BACKEND_VERSION: &str = "1.22";
pub const TABULAR_BACKEND_VERSION: &str = "1";

#[derive(Debug, Clone, PartialEq)]
pub struct EncoderInfo {
    pub id: String,
    pub modality: Modality,
    pub dim: u32,
    pub backend: String,
    pub backend_version: String,
}

pub fn load_registry(path: &Path) -> Result<Vec<EncoderSpec>> {
    parse_registry(File::open(path)?)
}

/// Load the registry shipped in the binary using the same validation as an on-disk registry.
pub fn builtin_registry() -> Result<Vec<EncoderSpec>> {
    parse_registry(include_str!("../../../contracts/encoders.json").as_bytes())
}

fn parse_registry(reader: impl std::io::Read) -> Result<Vec<EncoderSpec>> {
    let value: serde_json::Value = serde_json::from_reader(reader)?;
    let Some(obj) = value.as_object() else {
        return Err(invalid(
            "encoder registry must be a JSON object with an 'encoders' list",
        ));
    };
    let Some(entries) = obj.get("encoders") else {
        return Err(invalid("encoder registry is missing the 'encoders' key"));
    };
    if !entries.is_array() {
        return Err(invalid("encoder registry 'encoders' must be a list"));
    }
    let specs: Vec<EncoderSpec> = serde_json::from_value(entries.clone())?;
    let mut seen = std::collections::BTreeSet::new();
    let mut duplicates = Vec::new();
    for spec in &specs {
        crate::pull::pinned_files(spec)?;
        if !seen.insert(spec.name.as_str()) && !duplicates.contains(&spec.name.as_str()) {
            duplicates.push(spec.name.as_str());
        }
    }
    if !duplicates.is_empty() {
        return Err(invalid(format!(
            "encoder registry has duplicate name(s): {}",
            duplicates.join(", ")
        )));
    }
    Ok(specs)
}

pub fn lookup_encoder<'a>(specs: &'a [EncoderSpec], id: &str) -> Result<&'a EncoderSpec> {
    if let Some(spec) = specs.iter().find(|spec| spec.name == id) {
        return Ok(spec);
    }
    let known = specs
        .iter()
        .map(|spec| spec.name.as_str())
        .collect::<Vec<_>>()
        .join(", ");
    Err(invalid(format!(
        "unknown encoder {id:?}. Known encoders: {known}"
    )))
}

pub fn encoder_info(spec: &EncoderSpec) -> EncoderInfo {
    let (backend, backend_version) = match spec.modality {
        Modality::Tabular => ("tabular", TABULAR_BACKEND_VERSION),
        _ => ("ort", ORT_BACKEND_VERSION),
    };
    EncoderInfo {
        id: spec.name.clone(),
        modality: spec.modality.clone(),
        dim: spec.dim,
        backend: backend.to_string(),
        backend_version: backend_version.to_string(),
    }
}

pub(crate) fn invalid(message: impl Into<String>) -> Error {
    Error::InvalidInput(message.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_registry_contains_the_pinned_dinov2_export() {
        let specs = builtin_registry().unwrap();
        let spec = lookup_encoder(&specs, "dinov2-small").unwrap();
        let model = &spec.onnx.as_ref().unwrap().files[0];
        assert_eq!(model.path, "model.onnx");
        assert_eq!(model.sha256.len(), 64);
    }
}
