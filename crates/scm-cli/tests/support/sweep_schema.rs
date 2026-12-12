use crate::schema;

use serde_json::Value;
use std::{fs, path::Path};

fn read_schema(file: &str) -> Value {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../contracts/schemas");
    serde_json::from_str(&fs::read_to_string(root.join(file)).unwrap()).unwrap()
}

// Expand the contracts' acyclic references for the CLI schema helper.
fn expand(value: &Value, root: &Value) -> Value {
    if let Some(reference) = value["$ref"].as_str() {
        let (file, pointer) = reference.split_once('#').unwrap();
        if file.is_empty() {
            return expand(root.pointer(pointer).unwrap(), root);
        }
        let document = read_schema(file);
        return expand(document.pointer(pointer).unwrap(), &document);
    }
    match value {
        Value::Object(properties) => Value::Object(
            properties
                .iter()
                .map(|(key, child)| (key.clone(), expand(child, root)))
                .collect(),
        ),
        Value::Array(items) => {
            Value::Array(items.iter().map(|child| expand(child, root)).collect())
        }
        _ => value.clone(),
    }
}

pub fn trial_contract() -> Value {
    let trial = read_schema("trial_result.json");
    expand(&trial, &trial)
}

pub fn validate_artifacts(dir: &Path) {
    let check = |contract: &Value, raw: &str, location: &str| {
        let value = serde_json::from_str(raw).unwrap_or_else(|err| panic!("{location}: {err}"));
        schema::validate(contract, &value).unwrap_or_else(|err| panic!("{location}: {err}"));
    };
    let summary = read_schema("sweep.json");
    let path = dir.join("sweep.json");
    check(
        &expand(&summary, &summary),
        &fs::read_to_string(&path).unwrap(),
        &path.display().to_string(),
    );
    let trial = trial_contract();
    let path = dir.join("trials.jsonl");
    let raw = fs::read_to_string(&path).unwrap();
    assert!(!raw.is_empty(), "{}", path.display());
    for (index, line) in raw.lines().enumerate() {
        check(&trial, line, &format!("{}:{}", path.display(), index + 1));
    }
}

#[allow(dead_code)]
pub fn validate_manifest(path: &Path) -> Value {
    let manifest = read_schema("model_manifest.json");
    let value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    schema::validate(&expand(&manifest, &manifest), &value)
        .unwrap_or_else(|err| panic!("{}: {err}", path.display()));
    value
}
