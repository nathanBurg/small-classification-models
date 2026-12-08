use scm_data::{Column, ColumnValues};

pub fn text_column(name: &str, values: impl IntoIterator<Item = impl Into<String>>) -> Column {
    Column {
        name: name.into(),
        values: ColumnValues::Text(values.into_iter().map(Into::into).collect()),
    }
}
