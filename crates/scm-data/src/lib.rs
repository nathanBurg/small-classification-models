//! Read and write SCM dataset item tables using flat, required Parquet columns.
//! Task and modality semantics are validated by the dataset layer.

#[rustfmt::skip]
pub mod dataset;
pub mod split;

use parquet::basic::{Compression, ConvertedType, LogicalType, Repetition, Type as PhysicalType};
use parquet::column::reader::ColumnReader;
use parquet::data_type::{ByteArray, ByteArrayType, DoubleType};
use parquet::file::properties::WriterProperties;
use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::file::writer::SerializedFileWriter;
use parquet::schema::types::Type;
use scm_core::{Error, Result};
use std::cmp::Ordering;
use std::collections::HashSet;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom};
use std::panic::{self, AssertUnwindSafe};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Values of a single non-nullable column.
#[derive(Clone, Debug, PartialEq)]
pub enum ColumnValues {
    /// UTF-8 strings.
    Text(Vec<String>),
    /// Double-precision floating-point values.
    Float(Vec<f64>),
}

impl ColumnValues {
    fn len(&self) -> usize {
        match self {
            Self::Text(values) => values.len(),
            Self::Float(values) => values.len(),
        }
    }
}

/// A named column in an item table.
#[derive(Clone, Debug, PartialEq)]
pub struct Column {
    /// The Parquet field name.
    pub name: String,
    /// The values in row order.
    pub values: ColumnValues,
}

/// A table in Parquet field order.
#[derive(Clone, Debug, PartialEq)]
pub struct ItemsTable {
    /// The columns of the table.
    pub columns: Vec<Column>,
}

impl ItemsTable {
    /// Number of rows, taken from the first column, or zero without columns.
    pub fn len(&self) -> usize {
        self.columns.first().map_or(0, |column| column.values.len())
    }

    /// Whether the table has zero rows.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Find a column by its exact name.
    pub fn column(&self, name: &str) -> Option<&Column> {
        self.columns.iter().find(|column| column.name == name)
    }

    /// Find a text column by its exact name.
    pub fn text_column(&self, name: &str) -> Option<&[String]> {
        match &self.column(name)?.values {
            ColumnValues::Text(values) => Some(values),
            ColumnValues::Float(_) => None,
        }
    }

    /// Return the item IDs, or an empty slice if the text column is absent.
    pub fn item_ids(&self) -> &[String] {
        self.text_column("item_id").unwrap_or_default()
    }

    fn validate_columns(&self) -> Result<()> {
        let mut names = HashSet::new();
        for column in &self.columns {
            if !names.insert(column.name.as_str()) {
                return Err(invalid(format!("has duplicate column '{}'", column.name)));
            }
        }
        for name in ["item_id", "content_sha256", "label"] {
            let column = self.column(name).ok_or_else(|| invalid(format!("is missing column '{name}'")))?;
            if name != "label" && matches!(column.values, ColumnValues::Float(_)) {
                return Err(invalid(format!("column '{name}' has type DOUBLE, expected string")));
            }
        }
        Ok(())
    }

    fn validate_ids(&self) -> Result<()> {
        for pair in self.item_ids().windows(2) {
            match pair[0].as_bytes().cmp(pair[1].as_bytes()) {
                Ordering::Less => {}
                Ordering::Equal => return Err(invalid(format!("has duplicate item_id '{}'", pair[0]))),
                Ordering::Greater => return Err(invalid("is not sorted by item_id")),
            }
        }
        Ok(())
    }
}

/// Read all row groups in order. Malformed or unsupported files return
/// [`Error::InvalidInput`].
pub fn read_items(path: &Path) -> Result<ItemsTable> {
    let table = read_items_with_schema(path, |_| Ok(()))?;
    table.validate_ids()?;
    Ok(table)
}

fn read_items_with_schema(path: &Path, validate: impl FnOnce(&[parquet::schema::types::TypePtr]) -> Result<()>) -> Result<ItemsTable> {
    panic::catch_unwind(AssertUnwindSafe(|| read_items_inner(path, validate))).unwrap_or_else(|_| Err(invalid("is corrupt")))
}

fn read_items_inner(path: &Path, validate: impl FnOnce(&[parquet::schema::types::TypePtr]) -> Result<()>) -> Result<ItemsTable> {
    let mut file = File::open(path).map_err(read_error)?;
    if file.metadata().map_err(read_error)?.len() < 12 {
        return Err(invalid("has a short footer"));
    }
    let mut magic = [0; 4];
    file.read_exact(&mut magic).map_err(read_error)?;
    if &magic != b"PAR1" {
        return Err(invalid("has bad magic"));
    }
    file.seek(SeekFrom::End(-4)).map_err(read_error)?;
    file.read_exact(&mut magic).map_err(read_error)?;
    if &magic != b"PAR1" {
        return Err(invalid("has a bad footer"));
    }

    let reader = SerializedFileReader::new(file).map_err(read_error)?;
    let fields = reader.metadata().file_metadata().schema().get_fields();
    validate(fields)?;
    let mut columns = Vec::new();
    for field in fields {
        let name = field.name();
        let info = field.get_basic_info();
        if !field.is_primitive() || info.repetition() != Repetition::REQUIRED {
            return Err(invalid(format!("column '{name}' must be non-nullable and flat")));
        }
        let physical = field.get_physical_type();
        let values = match (physical, info.logical_type_ref(), info.converted_type()) {
            (PhysicalType::BYTE_ARRAY, Some(LogicalType::String), _) | (PhysicalType::BYTE_ARRAY, None, ConvertedType::UTF8) => ColumnValues::Text(Vec::new()),
            (PhysicalType::DOUBLE, None, ConvertedType::NONE) => ColumnValues::Float(Vec::new()),
            _ => {
                return Err(invalid(format!(
                    "column '{name}' has type {physical} ({:?}, {}), expected string or DOUBLE",
                    info.logical_type_ref(),
                    info.converted_type()
                )));
            }
        };
        columns.push(Column { name: name.into(), values });
    }
    let mut table = ItemsTable { columns };
    table.validate_columns()?;

    let mut rows = 0usize;
    for (index, meta) in reader.metadata().row_groups().iter().enumerate() {
        for column in meta.columns() {
            let codec = column.compression();
            if !matches!(codec, Compression::UNCOMPRESSED | Compression::SNAPPY) {
                return Err(invalid(format!("uses unsupported codec {codec}")));
            }
        }
        let group = reader.get_row_group(index).map_err(read_error)?;
        let count = usize::try_from(meta.num_rows()).map_err(read_error)?;
        rows = rows.checked_add(count).ok_or_else(|| invalid("has too many rows"))?;
        for (index, column) in table.columns.iter_mut().enumerate() {
            read_column(group.get_column_reader(index).map_err(read_error)?, column)?;
            if column.values.len() != rows {
                return Err(invalid(format!("column '{}' has an inconsistent row count", column.name)));
            }
        }
    }
    if i64::try_from(rows).ok() != Some(reader.metadata().file_metadata().num_rows()) {
        return Err(invalid("has an inconsistent row count"));
    }
    Ok(table)
}

fn read_column(reader: ColumnReader, column: &mut Column) -> Result<()> {
    match (reader, &mut column.values) {
        (ColumnReader::ByteArrayColumnReader(mut reader), ColumnValues::Text(values)) => {
            let mut batch = Vec::new();
            while reader.read_records(1024, None, None, &mut batch).map_err(read_error)?.0 != 0 {
                for raw in batch.drain(..) {
                    let text = std::str::from_utf8(raw.data()).map_err(|_| invalid(format!("column '{}' contains invalid UTF-8", column.name)))?;
                    values.push(text.to_owned());
                }
            }
        }
        (ColumnReader::DoubleColumnReader(mut reader), ColumnValues::Float(values)) => while reader.read_records(1024, None, None, values).map_err(read_error)?.0 != 0 {},
        _ => return Err(invalid(format!("column '{}' has inconsistent types", column.name))),
    }
    Ok(())
}

/// Write one uncompressed row group in the given column order, then atomically
/// replace the destination. The table must contain at least one row.
pub fn write_items(path: &Path, table: &ItemsTable) -> Result<()> {
    table.validate_columns()?;
    if table.is_empty() {
        return Err(invalid("has no rows"));
    }
    if table.columns.iter().any(|column| column.values.len() != table.len()) {
        return Err(invalid("has columns of unequal length"));
    }
    table.validate_ids()?;

    static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);
    let (temp, file) = loop {
        let temp = path.with_file_name(format!(".scm-items-{}-{}.tmp", std::process::id(), NEXT_TEMP.fetch_add(1, Relaxed)));
        if temp.file_name() == path.file_name() {
            continue;
        }
        match OpenOptions::new().write(true).create_new(true).open(&temp) {
            Ok(file) => break (temp, file),
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(write_error(err)),
        }
    };
    let result = write_file(file, table).and_then(|()| fs::rename(&temp, path).map_err(write_error));
    if result.is_err() {
        let _ = fs::remove_file(temp);
    }
    result
}

fn write_file(file: File, table: &ItemsTable) -> Result<()> {
    let mut fields = Vec::new();
    for column in &table.columns {
        let field = match column.values {
            ColumnValues::Text(_) => Type::primitive_type_builder(&column.name, PhysicalType::BYTE_ARRAY)
                .with_logical_type(Some(LogicalType::String))
                .with_converted_type(ConvertedType::UTF8),
            ColumnValues::Float(_) => Type::primitive_type_builder(&column.name, PhysicalType::DOUBLE),
        };
        fields.push(Arc::new(field.with_repetition(Repetition::REQUIRED).build().map_err(write_error)?));
    }
    let schema = Type::group_type_builder("schema").with_fields(fields).build().map_err(write_error)?;
    let props = WriterProperties::builder().set_compression(Compression::UNCOMPRESSED).build();
    let mut writer = SerializedFileWriter::new(file, Arc::new(schema), Arc::new(props)).map_err(write_error)?;
    let mut group = writer.next_row_group().map_err(write_error)?;
    for column in &table.columns {
        let mut output = group.next_column().map_err(write_error)?.ok_or_else(|| invalid("writer is missing a column"))?;
        match &column.values {
            ColumnValues::Text(values) => {
                for chunk in values.chunks(1024) {
                    let bytes: Vec<_> = chunk.iter().map(|value| ByteArray::from(value.as_bytes().to_vec())).collect();
                    output.typed::<ByteArrayType>().write_batch(&bytes, None, None).map_err(write_error)?;
                }
            }
            ColumnValues::Float(values) => {
                output.typed::<DoubleType>().write_batch(values, None, None).map_err(write_error)?;
            }
        }
        output.close().map_err(write_error)?;
    }
    group.close().map_err(write_error)?;
    writer.close().map_err(write_error)?;
    Ok(())
}

fn invalid(message: impl std::fmt::Display) -> Error {
    Error::InvalidInput(format!("items.parquet {message}"))
}

fn read_error(err: impl std::fmt::Display) -> Error {
    invalid(format!("could not be read: {err}"))
}

fn write_error(err: impl std::fmt::Display) -> Error {
    invalid(format!("could not be written: {err}"))
}
