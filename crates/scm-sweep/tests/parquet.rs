//! Round-trip files written by `write_dataset` and `_write_splits`.

use scm_sweep::parquet::{Cell, read_table};
use serde_json::Value;
use std::path::Path;

#[test]
fn python_writers_round_trip() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/oracle/parquet");
    let expected: Value = serde_json::from_slice(include_bytes!("oracle/parquet/expected.json")).unwrap();
    let mut saw_text = false;
    let mut saw_int = false;
    let mut saw_float = false;
    compare(&dir.join("reg/items.parquet"), &expected["uncompressed"], &mut saw_text, &mut saw_int, &mut saw_float);
    compare(&dir.join("cls/splits/cv.parquet"), &expected["snappy"], &mut saw_text, &mut saw_int, &mut saw_float);
    assert!(saw_text && saw_int && saw_float, "missing text, int, or float column");
    let gzip = read_table(&dir.join("bad/gzip.parquet")).expect_err("gzip should be rejected");
    assert!(gzip.to_string().contains("unsupported codec"), "{gzip}");
}

fn compare(path: &Path, expected: &Value, saw_text: &mut bool, saw_int: &mut bool, saw_float: &mut bool) {
    let table = read_table(path).unwrap_or_else(|err| panic!("{path:?}: {err}"));
    let columns = expected.as_array().unwrap();
    assert_eq!(table.len(), columns.len(), "{path:?}");
    for (got, want) in table.iter().zip(columns) {
        assert_eq!(got.0, want["name"].as_str().unwrap());
        let values = want["values"].as_array().unwrap();
        assert_eq!(got.1.len(), values.len());
        for (cell, value) in got.1.iter().zip(values) {
            match (cell, value) {
                (Cell::Text(text), Value::String(expected)) => {
                    *saw_text = true;
                    assert_eq!(text, expected);
                }
                (Cell::Int(number), Value::Number(expected)) => {
                    *saw_int = true;
                    assert_eq!(i64::from(*number), expected.as_i64().unwrap());
                }
                (Cell::Float(number), Value::Number(expected)) => {
                    *saw_float = true;
                    assert_eq!(*number, expected.as_f64().unwrap());
                }
                other => panic!("cell mismatch {other:?}"),
            }
        }
    }
}
