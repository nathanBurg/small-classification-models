//! Thin reader over the `parquet` crate (59.3.2, snap only, no arrow).
//!
//! `datasets/core.py` `_write_parquet` writes uncompressed BYTE_ARRAY and DOUBLE
//! columns. `cli/train.py` `_write_splits` writes Snappy BYTE_ARRAY and INT32
//! columns. Both may dictionary-encode values. Crate errors become
//! [`scm_core::Error::InvalidInput`]. A panic inside the crate becomes an error too.

use parquet::basic::{Compression, Type as PhysicalType};
use parquet::errors::ParquetError;
use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::record::Field;
use scm_core::{Error, Result};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::panic::AssertUnwindSafe;
use std::path::Path;

/// One decoded Parquet value.
#[derive(Clone, Debug, PartialEq)]
pub enum Cell {
    Text(String),
    Int(i32),
    Float(f64),
}

/// Read a Parquet file into `(column name, values)` in file order.
pub fn read_table(path: &Path) -> Result<Vec<(String, Vec<Cell>)>> {
    let owned = path.to_path_buf();
    match std::panic::catch_unwind(AssertUnwindSafe(|| read_table_inner(&owned))) {
        Ok(result) => result,
        Err(_) => Err(invalid(&format!("{}: corrupt parquet", path.display()))),
    }
}

fn read_table_inner(path: &Path) -> Result<Vec<(String, Vec<Cell>)>> {
    let mut file = File::open(path).map_err(|err| invalid(&format!("could not read {}: {err}", path.display())))?;
    let len = file.metadata().map_err(|err| invalid(&format!("could not read {}: {err}", path.display())))?.len();
    if len < 8 {
        return Err(invalid(&format!("{}: short footer", path.display())));
    }
    let mut head = [0u8; 4];
    file.read_exact(&mut head).map_err(|err| invalid(&format!("{}: {err}", path.display())))?;
    file.seek(SeekFrom::End(-4)).map_err(|err| invalid(&format!("{}: {err}", path.display())))?;
    let mut tail = [0u8; 4];
    file.read_exact(&mut tail).map_err(|err| invalid(&format!("{}: {err}", path.display())))?;
    if &head != b"PAR1" {
        return Err(invalid(&format!("{}: bad magic", path.display())));
    }
    if &tail != b"PAR1" {
        return Err(invalid(&format!("{}: truncated file", path.display())));
    }
    file.seek(SeekFrom::Start(0)).map_err(|err| invalid(&format!("{}: {err}", path.display())))?;
    let reader = SerializedFileReader::new(file).map_err(|err| parquet_err(path, err))?;
    check_codecs(path, &reader)?;
    check_types(path, &reader)?;
    let mut columns: Vec<(String, Vec<Cell>)> = Vec::new();
    let rows = reader.get_row_iter(None).map_err(|err| parquet_err(path, err))?;
    for row in rows {
        let row = row.map_err(|err| parquet_err(path, err))?;
        let fields = row.into_columns();
        if !columns.is_empty() && fields.len() != columns.len() {
            return Err(invalid(&format!("{}: corrupt parquet", path.display())));
        }
        for (index, (name, field)) in fields.into_iter().enumerate() {
            if columns.len() == index {
                columns.push((name, Vec::new()));
            }
            columns[index].1.push(cell(field).map_err(|err| invalid(&format!("{}: {err}", path.display())))?);
        }
    }
    Ok(columns)
}

fn check_codecs(path: &Path, reader: &SerializedFileReader<File>) -> Result<()> {
    for group in reader.metadata().row_groups() {
        for column in group.columns() {
            match column.compression() {
                Compression::UNCOMPRESSED | Compression::SNAPPY => {}
                other => {
                    return Err(invalid(&format!("{}: unsupported codec {other}", path.display())));
                }
            }
        }
    }
    Ok(())
}

fn check_types(path: &Path, reader: &SerializedFileReader<File>) -> Result<()> {
    for field in reader.metadata().file_metadata().schema().get_fields() {
        if !field.is_primitive() {
            return Err(invalid(&format!("{}: unsupported type group", path.display())));
        }
        match field.get_physical_type() {
            PhysicalType::INT32 | PhysicalType::DOUBLE | PhysicalType::BYTE_ARRAY => {}
            other => {
                return Err(invalid(&format!("{}: unsupported type {other}", path.display())));
            }
        }
    }
    Ok(())
}

fn cell(field: Field) -> std::result::Result<Cell, String> {
    match field {
        Field::Int(value) => Ok(Cell::Int(value)),
        Field::Double(value) => Ok(Cell::Float(value)),
        Field::Str(value) => Ok(Cell::Text(value)),
        Field::Bytes(value) => {
            let text = std::str::from_utf8(value.data()).map_err(|_| "parquet string is not utf-8".to_string())?;
            Ok(Cell::Text(text.to_string()))
        }
        other => Err(format!("unsupported type {other}")),
    }
}

fn parquet_err(path: &Path, err: ParquetError) -> Error {
    let text = err.to_string();
    let lower = text.to_ascii_lowercase();
    let kind = if lower.contains("magic") {
        "bad magic"
    } else if lower.contains("footer") || lower.contains("too small") {
        "bad footer"
    } else {
        "corrupt parquet"
    };
    invalid(&format!("{}: {kind}: {text}", path.display()))
}

fn invalid(message: &str) -> Error {
    Error::InvalidInput(message.to_string())
}

#[cfg(test)]
mod tests {
    use super::read_table;
    use parquet::basic::Compression;
    use parquet::data_type::{Int32Type, Int64Type};
    use parquet::file::properties::WriterProperties;
    use parquet::file::writer::SerializedFileWriter;
    use parquet::schema::parser::parse_message_type;
    use std::fs::File;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("scm-sweep-pq-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_column(path: &Path, message: &str, int32: Option<&[i32]>, int64: Option<&[i64]>) {
        let schema = Arc::new(parse_message_type(message).unwrap());
        let props = Arc::new(WriterProperties::builder().set_compression(Compression::UNCOMPRESSED).build());
        let file = File::create(path).unwrap();
        let mut writer = SerializedFileWriter::new(file, schema, props).unwrap();
        let mut group = writer.next_row_group().unwrap();
        let mut column = group.next_column().unwrap().unwrap();
        if let Some(values) = int32 {
            column.typed::<Int32Type>().write_batch(values, None, None).unwrap();
        }
        if let Some(values) = int64 {
            column.typed::<Int64Type>().write_batch(values, None, None).unwrap();
        }
        column.close().unwrap();
        group.close().unwrap();
        writer.close().unwrap();
    }

    fn assert_err(path: &Path, phrase: &str) {
        let err = read_table(path).expect_err("corrupt input returned Ok");
        assert!(err.to_string().contains(phrase), "{err}");
    }

    #[test]
    fn short_footer() {
        let dir = scratch("short");
        let path = dir.join("empty.parquet");
        std::fs::write(&path, b"PAR1").unwrap();
        assert_err(&path, "short footer");
    }

    #[test]
    fn bad_magic() {
        let dir = scratch("magic");
        let path = dir.join("bad.parquet");
        std::fs::write(&path, b"XXXXXXXXXXXX").unwrap();
        assert_err(&path, "bad magic");
    }

    #[test]
    fn bad_footer() {
        let dir = scratch("footer");
        let path = dir.join("bad.parquet");
        let mut bytes = b"PAR1".to_vec();
        bytes.extend_from_slice(&u32::MAX.to_le_bytes());
        bytes.extend_from_slice(b"PAR1");
        std::fs::write(&path, bytes).unwrap();
        assert_err(&path, "bad footer");
    }

    #[test]
    fn truncated_file() {
        let dir = scratch("trunc");
        let path = dir.join("ok.parquet");
        write_column(&path, "message schema { required int32 n; }", Some(&[1, 2, 3]), None);
        let bytes = std::fs::read(&path).unwrap();
        let cut = dir.join("cut.parquet");
        std::fs::write(&cut, &bytes[..bytes.len() / 2]).unwrap();
        assert_err(&cut, "truncated file");
    }

    #[test]
    fn unsupported_type() {
        let dir = scratch("type");
        let path = dir.join("int64.parquet");
        write_column(&path, "message schema { required int64 n; }", None, Some(&[1, 2]));
        assert_err(&path, "unsupported type INT64");
    }

    #[test]
    fn no_panic_on_truncated_or_mutated_bytes() {
        let dir = scratch("panic");
        let path = dir.join("ok.parquet");
        write_column(&path, "message schema { required int32 n; }", Some(&[7]), None);
        let bytes = std::fs::read(&path).unwrap();
        let probe = dir.join("probe.parquet");
        for len in 0..=bytes.len() {
            std::fs::write(&probe, &bytes[..len]).unwrap();
            let caught = std::panic::catch_unwind(|| read_table(&probe));
            assert!(caught.is_ok(), "panic truncating to {len}");
        }
        for index in 0..bytes.len() {
            let mut mutated = bytes.clone();
            mutated[index] ^= 0xff;
            std::fs::write(&probe, &mutated).unwrap();
            let caught = std::panic::catch_unwind(|| read_table(&probe));
            assert!(caught.is_ok(), "panic mutating byte {index}");
        }
    }
}
