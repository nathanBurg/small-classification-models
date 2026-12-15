use super::*;
use scm_data::{ItemsTable, write_items};
use serde_json::Value;

#[path = "items.rs"]
mod items;

#[test]
fn embed_tabular_and_fusion_match_python() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let golden: Value =
        serde_json::from_str(include_str!("../fixtures/embed_golden.json")).unwrap();
    let columns = golden["columns"].as_object().unwrap();
    let registry = dir.join("encoders.json");
    let mut specs: Value =
        serde_json::from_str(include_str!("../../../../contracts/encoders.json")).unwrap();
    for entry in specs["encoders"].as_array_mut().unwrap() {
        if entry["name"] == "minilm-l6" {
            entry["dim"] = json!(2);
        }
    }
    fs::write(&registry, specs.to_string()).unwrap();

    let run = |encoder, modalities, table: &ItemsTable| {
        fs::write(dir.join("dataset.json"), format!(
            r#"{{"schema_version":1,"name":"toy","version":"v1","task":{{"type":"classification","target":"label"}},"modalities":{modalities},"created_at":"2026-01-01T00:00:00Z"}}"#
        )).unwrap();
        write_items(&dir.join("items.parquet"), table).unwrap();
        run_with(
            Args {
                dataset: dir.to_str().unwrap(),
                encoder,
                device: "cpu",
                cache: dir.to_str(),
                batch_size: 2,
                threads: None,
                model_dir: None,
                registry: Some(&registry),
                json_mode: true,
            },
            embed_fake::encode,
        )
    };
    let keys = |field: &str| serde_json::from_value::<Vec<String>>(columns[field].clone()).unwrap();
    let n = keys("item_id").len();
    let tabular = |digest| ItemsTable {
        columns: vec![
            items::text_column("item_id", keys("item_id")),
            items::text_column("label", keys("label")),
            items::text_column("features", keys("features")),
            items::text_column("content_sha256", keys(digest)),
        ],
    };
    let mode = r#"{"tabular":"features"}"#;
    let first = run(
        "tabular-passthrough",
        mode,
        &tabular("content_sha256__tabular"),
    )
    .unwrap();
    assert_eq!(first["n_embedded"], n);
    let error = run("tabular-passthrough", mode, &tabular("content_sha256")).unwrap_err();
    assert_eq!(error.code, "TRAIN_FAILED");
    assert!(error.message.ends_with("tabular row a"));

    let fusion = ItemsTable {
        columns: columns
            .keys()
            .map(|name| items::text_column(name, keys(name)))
            .collect(),
    };
    let mode = r#"{"tabular":"features","text":"body"}"#;
    assert_eq!(run("fusion", mode, &fusion).unwrap()["n_embedded"], n);
    assert_eq!(run("fusion", mode, &fusion).unwrap()["n_skipped"], n);
    assert!(run("fusion", r#"{"text":"body","tabular":"features"}"#, &fusion).is_err());
    for (name, field) in [
        ("tabular", "content_sha256__tabular"),
        ("text", "content_sha256__text"),
        ("fusion", "content_sha256"),
    ] {
        let expected = &golden[name];
        let root = dir.join(expected["scope"].as_str().unwrap());
        let fingerprint = expected["fingerprint"].as_str().unwrap();
        assert!(root.join(fingerprint).join("spec.json").is_file());
        let cache = scm_cache::EmbeddingCache::open(&root, fingerprint).unwrap();
        let keys = keys(field);
        let actual = cache
            .get_many(&keys.iter().map(String::as_str).collect::<Vec<_>>())
            .unwrap();
        let expected: Vec<Vec<f32>> = serde_json::from_value(expected["vectors"].clone()).unwrap();
        for (actual, expected) in actual.into_iter().zip(expected) {
            let actual = actual.unwrap();
            assert_eq!(actual.len(), expected.len());
            assert!(
                actual
                    .iter()
                    .zip(&expected)
                    .all(|(a, b)| (a - b).abs() <= 1e-6)
            );
        }
    }
}
