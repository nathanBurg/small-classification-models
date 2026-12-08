mod common;

use common::Scratch;
use parquet::basic::Compression;
use parquet::column::writer::ColumnWriter;
use parquet::data_type::ByteArray;
use parquet::file::properties::WriterProperties;
use parquet::file::writer::SerializedFileWriter;
use parquet::schema::parser::parse_message_type;
use scm_core::{Error, Result};
use scm_data::{Column, ColumnValues, ItemsTable, read_items, write_items};
use std::fs::{self, File};
use std::path::Path;
use std::sync::Arc;

fn text(name: &str, values: &[&str]) -> Column {
    Column {
        name: name.into(),
        values: ColumnValues::Text(values.iter().map(|value| (*value).into()).collect()),
    }
}

fn float(name: &str, values: &[f64]) -> Column {
    Column {
        name: name.into(),
        values: ColumnValues::Float(values.to_vec()),
    }
}

fn sample() -> ItemsTable {
    ItemsTable {
        columns: vec![
            text("content_sha256", &["hash1", "hash2"]),
            float("label", &[-0.25, 1.5]),
            text("item_id", &["Ångström", "éclair"]),
            text("input text", &["", "猫"]),
        ],
    }
}

fn assert_invalid<T: std::fmt::Debug>(result: Result<T>, phrase: &str) {
    let err = result.unwrap_err();
    assert!(matches!(&err, Error::InvalidInput(msg) if msg.starts_with("items.parquet") && msg.contains(phrase)), "{err}");
}

#[test]
fn round_trip() {
    let scratch = Scratch::new();
    let path = scratch.0.join("items.parquet");
    let table = sample();
    assert_eq!(table.len(), 2);
    assert_eq!(table.item_ids(), ["Ångström", "éclair"]);
    assert_eq!(table.column("label"), Some(&float("label", &[-0.25, 1.5])));
    assert!(table.column("missing").is_none());
    write_items(&path, &table).unwrap();
    assert_eq!(read_items(&path).unwrap(), table);
}

#[test]
fn round_trip_across_batch_boundaries() {
    let scratch = Scratch::new();
    let path = scratch.0.join("items.parquet");
    let count = 2050;
    let ids = (0..count).map(|i| format!("{i:04}")).collect();
    let labels = (0..count).map(|i| f64::from(i) / 4.0).collect();
    let table = ItemsTable {
        columns: vec![
            Column {
                name: "item_id".into(),
                values: ColumnValues::Text(ids),
            },
            text("content_sha256", &vec!["hash"; count as usize]),
            Column {
                name: "label".into(),
                values: ColumnValues::Float(labels),
            },
        ],
    };
    write_items(&path, &table).unwrap();
    assert_eq!(read_items(&path).unwrap(), table);
}

#[test]
fn python_fixture() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/python_items/items.parquet");
    let expected = ItemsTable {
        columns: vec![
            text("item_id", &["Ångström", "éclair"]),
            text(
                "content_sha256",
                &[
                    "404cdd7bc109c432f8cc2443b45bcfe95980f5107215c645236e577929ac3e52",
                    "1811bdd29f2cfe95e6e23402e2390fa1012708fc52ef8b8a29ee540b1c481534",
                ],
            ),
            text("text", &["meow", "woof"]),
            text("label", &["cat", "dog"]),
            text("group_id", &["p1", "p2"]),
            text("split", &["train", "test"]),
            float("weight", &[1.25, 2.5]),
            text("patient", &["p1", "p2"]),
            text("meta", &["{\"rank\":1}", "{\"rank\":2}"]),
        ],
    };
    assert_eq!(read_items(&path).unwrap(), expected);
}

const STANDARD: &str = "required binary item_id (UTF8); required binary content_sha256 (UTF8); required double label;";

fn low_level(path: &Path, fields: &str, ids_by_group: &[&[&[u8]]], codec: Compression, dictionary: bool) {
    let schema = parse_message_type(&format!("message schema {{ {fields} }}")).unwrap();
    let props = WriterProperties::builder().set_compression(codec).set_dictionary_enabled(dictionary).build();
    let mut writer = SerializedFileWriter::new(File::create(path).unwrap(), Arc::new(schema), Arc::new(props)).unwrap();
    for ids in ids_by_group {
        let mut group = writer.next_row_group().unwrap();
        let mut index = 0;
        while let Some(mut column) = group.next_column().unwrap() {
            match column.untyped() {
                ColumnWriter::ByteArrayColumnWriter(writer) => {
                    let values: Vec<_> = ids.iter().map(|id| ByteArray::from(if index == 0 { id.to_vec() } else { b"hash".to_vec() })).collect();
                    writer.write_batch(&values, None, None).unwrap();
                }
                ColumnWriter::DoubleColumnWriter(writer) => {
                    writer.write_batch(&vec![1.25; ids.len()], None, None).unwrap();
                }
                _ => unreachable!(),
            }
            column.close().unwrap();
            index += 1;
        }
        group.close().unwrap();
    }
    writer.close().unwrap();
}

#[test]
fn reads_snappy_and_plain_across_row_groups() {
    let scratch = Scratch::new();
    let path = scratch.0.join("items.parquet");
    for dictionary in [false, true] {
        low_level(&path, STANDARD, &[&[b"a", b"b"], &[b"c"]], Compression::SNAPPY, dictionary);
        assert_eq!(
            read_items(&path).unwrap(),
            ItemsTable {
                columns: vec![text("item_id", &["a", "b", "c"]), text("content_sha256", &["hash"; 3]), float("label", &[1.25; 3])]
            },
        );
    }
}

#[test]
fn rejects_invalid_schemas() {
    let scratch = Scratch::new();
    let path = scratch.0.join("items.parquet");
    for (fields, phrase) in [
        (format!("{STANDARD} optional binary extra (UTF8);"), "must be non-nullable"),
        (format!("{STANDARD} repeated binary extra (UTF8);"), "must be non-nullable"),
        (format!("{STANDARD} required group extra {{ required double n; }}"), "must be non-nullable"),
        (format!("{STANDARD} required int32 extra;"), "has type INT32"),
        (format!("{STANDARD} required binary extra;"), "has type BYTE_ARRAY"),
        (format!("{STANDARD} required double label;"), "duplicate column 'label'"),
        (STANDARD.replace("required double label;", ""), "is missing column 'label'"),
        (STANDARD.replace("required binary item_id (UTF8);", ""), "is missing column 'item_id'"),
        (STANDARD.replace("required binary content_sha256 (UTF8);", ""), "is missing column 'content_sha256'"),
        (STANDARD.replace("binary item_id (UTF8)", "double item_id"), "column 'item_id' has type DOUBLE"),
        (STANDARD.replace("binary content_sha256 (UTF8)", "double content_sha256"), "column 'content_sha256' has type DOUBLE"),
    ] {
        low_level(&path, &fields, &[], Compression::UNCOMPRESSED, false);
        assert_invalid(read_items(&path), phrase);
    }
}

#[test]
fn rejects_bad_values_and_corruption() {
    let scratch = Scratch::new();
    let path = scratch.0.join("items.parquet");
    for (first, second, phrase) in [(b"b", b"a", "is not sorted by item_id"), (b"a", b"a", "duplicate item_id"), (b"a", b"\xff", "invalid UTF-8")] {
        low_level(&path, STANDARD, &[&[first], &[second]], Compression::UNCOMPRESSED, false);
        assert_invalid(read_items(&path), phrase);
    }

    low_level(&path, STANDARD, &[&[b"a"]], Compression::UNCOMPRESSED, false);
    let bytes = fs::read(&path).unwrap();
    for cut in [0, 4, 12, bytes.len() - 1] {
        fs::write(&path, &bytes[..cut]).unwrap();
        assert_invalid(read_items(&path), "");
    }
    fs::write(&path, b"PAR1\xff\xff\xff\xffPAR1").unwrap();
    assert_invalid(read_items(&path), "");
}

#[test]
fn failed_writes_leave_the_destination_intact() {
    let scratch = Scratch::new();
    let path = scratch.0.join("items.parquet");
    let table = sample();
    write_items(&path, &table).unwrap();
    let original = fs::read(&path).unwrap();
    for (ids, phrase) in [
        (text("item_id", &["a"]), "unequal length"),
        (text("item_id", &["b", "a"]), "is not sorted by item_id"),
        (text("item_id", &["a", "a"]), "duplicate item_id"),
        (float("item_id", &[1.0, 2.0]), "has type DOUBLE"),
        (text("label", &["a", "b"]), "duplicate column"),
        (text("id", &["a", "b"]), "is missing column 'item_id'"),
    ] {
        let mut invalid = table.clone();
        invalid.columns[2] = ids;
        assert_invalid(write_items(&path, &invalid), phrase);
        assert_eq!(fs::read(&path).unwrap(), original);
    }
    let empty = ItemsTable {
        columns: vec![text("item_id", &[]), text("content_sha256", &[]), text("label", &[])],
    };
    assert_invalid(write_items(&path, &empty), "has no rows");

    let directory = scratch.0.join("directory");
    fs::create_dir(&directory).unwrap();
    assert_invalid(write_items(&directory, &table), "could not be written");
    assert!(directory.is_dir());
    assert_eq!(fs::read_dir(&scratch.0).unwrap().count(), 2);
}
