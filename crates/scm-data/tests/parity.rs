mod common;

use common::Scratch;
use parquet::basic::Compression;
use parquet::file::reader::{FileReader, SerializedFileReader};
use scm_data::{ColumnValues, dataset, read_items, write_items};
use serde_json::{Map, Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
};

const CASES: [&str; 3] = ["classification", "regression", "multimodal"];

#[test]
fn python_items_round_trip() {
    let scratch = Scratch::new();
    let oracle = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/oracle");
    let snapshots: Value = serde_json::from_slice(include_bytes!("fixtures/oracle/items_roundtrip.json")).unwrap();

    for case in CASES {
        let original = oracle.join(case);
        let source = original.join("items.parquet");
        let table = read_items(&source).unwrap();
        let copy = scratch.0.join(case);
        fs::create_dir(&copy).unwrap();
        fs::copy(original.join("dataset.json"), copy.join("dataset.json")).unwrap();
        let rust_file = copy.join("items.parquet");
        write_items(&rust_file, &table).unwrap();

        let parquet = |path: &Path| SerializedFileReader::new(fs::File::open(path).unwrap()).unwrap();
        let expected = parquet(&source);
        let actual = parquet(&rust_file);
        let metadata = actual.metadata();
        let file_metadata = metadata.file_metadata();
        assert_eq!(file_metadata.schema().get_fields(), expected.metadata().file_metadata().schema().get_fields(), "{case} schema");
        assert_eq!(read_items(&rust_file).unwrap(), table, "{case} table");
        assert_eq!(metadata.num_row_groups(), 1, "{case}");
        assert!(file_metadata.key_value_metadata().into_iter().flatten().all(|entry| entry.key != "ARROW:schema"), "{case}");
        assert!(metadata.row_group(0).columns().iter().all(|column| column.compression() == Compression::UNCOMPRESSED), "{case}");

        dataset::inspect(copy.to_str().unwrap()).unwrap();
        let mut spec = serde_json::to_value(dataset::read_spec(&copy).unwrap()).unwrap();
        assert_eq!(spec["created_at"], "2026-01-01T00:00:00Z");
        spec["created_at"] = json!("{fixture_time}");
        let table = dataset::read_items_table(&copy).unwrap();
        let items: Vec<Map<String, Value>> = (0..table.len())
            .map(|index| {
                table
                    .columns
                    .iter()
                    .map(|column| {
                        let value = match &column.values {
                            ColumnValues::Text(values) if column.name == "meta" => serde_json::from_str(&values[index]).unwrap(),
                            ColumnValues::Text(values) => json!(values[index]),
                            ColumnValues::Float(values) => json!(values[index]),
                        };
                        (column.name.clone(), value)
                    })
                    .collect()
            })
            .collect();
        let view = json!({
            "spec": spec,
            "items": items,
            "excluded": dataset::read_excluded(&copy).unwrap(),
            "warnings": [],
            "item_columns": table.columns.iter().map(|column| &column.name).collect::<Vec<_>>(),
        });
        assert_eq!(view, snapshots[case], "{case} dataset reader");
    }
}

#[test]
#[ignore = "exports Rust-written tables for oracle regeneration"]
fn dump_items_oracle() {
    let root = PathBuf::from(std::env::var_os("SCM_ITEMS_ORACLE_DIR").unwrap());
    for case in CASES {
        let table = read_items(&root.join(case).join("items.parquet")).unwrap();
        write_items(&root.join(format!("{case}.parquet")), &table).unwrap();
    }
}
