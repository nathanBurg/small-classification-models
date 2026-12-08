use std::{fs, path::PathBuf};

use scm_core::EncoderSpec;
use scm_encoders::{load_registry, lookup_encoder};
use serde_json::{Value, json};

pub fn fixtures() -> (EncoderSpec, PathBuf, Vec<Value>) {
    let repo = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let registry = load_registry(&repo.join("contracts/encoders.json")).unwrap();
    let spec = lookup_encoder(&registry, "clap-htsat").unwrap();
    let root = repo.join("tests/golden/encoders/clap-htsat");
    let manifest: Value =
        serde_json::from_slice(&fs::read(root.join("golden_manifest.json")).unwrap()).unwrap();
    assert_eq!(manifest["model_id"], spec.model_id);
    assert_eq!(manifest["revision"], spec.revision);
    assert_eq!(manifest["encoder_fingerprint"], spec.fingerprint().unwrap());
    let items = manifest["items"].as_array().unwrap().clone();
    assert_eq!(items.len(), 3);
    (spec.clone(), root, items)
}

pub fn tensor(file: &[u8], key: &str, shape: &[usize]) -> Vec<f32> {
    let header_len = u64::from_le_bytes(file[..8].try_into().unwrap()) as usize;
    let data_start = 8 + header_len;
    let header: Value = serde_json::from_slice(&file[8..data_start]).unwrap();
    let tensor = &header[key];
    assert_eq!(tensor["dtype"], "F32");
    assert_eq!(tensor["shape"], json!(shape));
    let offsets = tensor["data_offsets"].as_array().unwrap();
    let start = offsets[0].as_u64().unwrap() as usize;
    let end = offsets[1].as_u64().unwrap() as usize;
    assert_eq!(end - start, 4 * shape.iter().product::<usize>());
    file[data_start + start..data_start + end]
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .collect()
}
