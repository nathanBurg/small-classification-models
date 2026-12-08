use scm_core::redact::Redactor;
use scm_data::read_items;
use serde_json::Value;
use std::fs;
use std::path::Path;
use std::process::{Command, Output};

fn run(cmd: &mut Command) -> Output {
    let output = cmd.output().unwrap();
    assert!(
        output.status.success(),
        "{cmd:?}\n{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    output
}

fn without(mut value: Value, key: &str) -> Value {
    value.as_object_mut().unwrap().remove(key).unwrap();
    value
}

fn inspect(cmd: &mut Command, dir: &Path) -> (i32, Value) {
    let output = cmd
        .args(["--json", "dataset", "inspect"])
        .arg(dir)
        .output()
        .unwrap();
    let envelope: Value = serde_json::from_slice(&output.stdout).unwrap();
    if output.status.success() {
        (0, without(envelope["data"].clone(), "dataset_dir"))
    } else {
        let mut error = envelope["error"].clone();
        let message = error["message"].as_str().unwrap();
        let raw_dir = dir.to_str().unwrap();
        let shown_dir = Redactor::from_env().text(raw_dir, true);
        error["message"] = message
            .replace(raw_dir, "DATASET_DIR")
            .replace(&shown_dir, "DATASET_DIR")
            .into();
        (output.status.code().unwrap(), error)
    }
}

fn import(cmd: &mut Command, source: &Path, dest: &Path, task: &str, flags: &[&str]) -> Value {
    let output = run(cmd
        .args(["--json", "dataset", "import"])
        .arg(source)
        .arg("--out")
        .arg(dest)
        .args(["--task", task])
        .args(flags));
    let mut envelope: Value = serde_json::from_slice(&output.stdout).unwrap();
    envelope["data"] = without(envelope["data"].take(), "dataset_dir");
    envelope
}

fn check_frozen_import(root: &Path, case: &Value) {
    use serde_json::json;

    let name = case["source"].as_str().unwrap();
    let source = root.join(name);
    if let Some(text) = case["content"].as_str() {
        fs::write(&source, text).unwrap();
    } else {
        write_import_parquet(&source, &case["content"], true);
    }
    let dest = source
        .parent()
        .unwrap()
        .join("rust")
        .join(source.file_stem().unwrap());
    let expected = &case["expected"];
    let flags: Vec<_> = case["flags"]
        .as_array()
        .unwrap()
        .iter()
        .map(|flag| flag.as_str().unwrap())
        .collect();
    let envelope = import(
        &mut Command::new(env!("CARGO_BIN_EXE_scm")),
        &source,
        &dest,
        case["task"].as_str().unwrap(),
        &flags,
    );
    let fusion = source.ends_with("fusion.jsonl") || source.ends_with("fusion.parquet");
    assert_import_snapshot(root, &dest, envelope, expected, if fusion { 5 } else { 0 });

    let items = dest.join("items.parquet");
    let inspect_dest = || inspect(&mut Command::new(env!("CARGO_BIN_EXE_scm")), &dest);
    for broken in case["invalid"].as_array().unwrap() {
        write_import_parquet(&items, &broken["columns"], false);
        let actual = inspect_dest();
        assert_eq!(actual.0, 5, "{name}");
        assert_eq!(actual.1["code"], "INVALID_INPUT", "{name}");
        assert_eq!(json!(actual), broken["inspect"], "{name}");
    }
}

fn write_import_parquet(path: &Path, columns: &Value, nullable: bool) {
    use parquet::data_type::{
        BoolType, ByteArray, ByteArrayType, DoubleType, FloatType, Int32Type, Int64Type,
    };
    use parquet::file::writer::SerializedFileWriter;
    use parquet::schema::parser::parse_message_type;
    use std::sync::Arc;

    let columns = columns.as_array().unwrap();
    let repetition = if nullable { "OPTIONAL" } else { "REQUIRED" };
    let mut schema = String::from("message schema {");
    for column in columns {
        let name = column[0].as_str().unwrap();
        let declaration = match column[1].as_str().unwrap() {
            "string" => format!("BINARY {name} (STRING)"),
            "binary" => format!("BINARY {name}"),
            "double" => format!("DOUBLE {name}"),
            "float" => format!("FLOAT {name}"),
            "int64" => format!("INT64 {name}"),
            "uint64" => format!("INT64 {name} (UINT_64)"),
            "bool" => format!("BOOLEAN {name}"),
            "null" => format!("INT32 {name} (UNKNOWN)"),
            kind => panic!("unexpected input column type {kind}"),
        };
        use std::fmt::Write;
        write!(schema, " {repetition} {declaration};").unwrap();
    }
    schema.push('}');
    let mut writer = SerializedFileWriter::new(
        fs::File::create(path).unwrap(),
        Arc::new(parse_message_type(&schema).unwrap()),
        Default::default(),
    )
    .unwrap();
    let mut group = writer.next_row_group().unwrap();
    for column in columns {
        let values = column[2].as_array().unwrap();
        let levels: Vec<_> = values
            .iter()
            .map(|value| i16::from(!value.is_null()))
            .collect();
        let levels = nullable.then_some(levels.as_slice());
        let present = values.iter().filter(|value| !value.is_null());
        let mut output = group.next_column().unwrap().unwrap();
        macro_rules! write_values {
            ($kind:ty, $convert:expr) => {{
                let values: Vec<_> = present.map($convert).collect();
                output
                    .typed::<$kind>()
                    .write_batch(&values, levels, None)
                    .unwrap();
            }};
        }
        match column[1].as_str().unwrap() {
            "string" | "binary" => {
                write_values!(ByteArrayType, |v| ByteArray::from(v.as_str().unwrap()))
            }
            "double" => write_values!(DoubleType, |v| {
                if v == "NaN" {
                    f64::NAN
                } else {
                    v.as_f64().unwrap()
                }
            }),
            "float" => write_values!(FloatType, |v| v.as_f64().unwrap() as f32),
            "int64" => write_values!(Int64Type, |v| v.as_i64().unwrap()),
            "uint64" => write_values!(Int64Type, |v| v.as_u64().unwrap() as i64),
            "bool" => write_values!(BoolType, |v| v.as_bool().unwrap()),
            "null" => {
                assert_eq!(present.count(), 0);
                output
                    .typed::<Int32Type>()
                    .write_batch(&[], levels, None)
                    .unwrap();
            }
            _ => unreachable!(),
        }
        output.close().unwrap();
    }
    group.close().unwrap();
    writer.close().unwrap();
}

fn assert_import_snapshot(
    root: &Path,
    dest: &Path,
    envelope: Value,
    expected: &Value,
    inspect_status: i32,
) {
    use scm_data::ColumnValues;
    use serde_json::json;

    let raw_root = root.to_str().unwrap();
    let name = dest.display();
    if !expected["envelope"].is_null() {
        let mut expected = expected["envelope"].clone();
        let path = expected["data"]["source_dir"].as_str().unwrap();
        expected["data"]["source_dir"] = path.replace("{scratch}", raw_root).into();
        assert_eq!(envelope, expected, "{name}");
    }

    let inspected = inspect(&mut Command::new(env!("CARGO_BIN_EXE_scm")), dest);
    assert_eq!(inspected.0, inspect_status, "{name}");
    assert_eq!(json!(inspected), expected["inspect"], "{name}");

    let body = fs::read(dest.join("dataset.json")).unwrap();
    let mut spec = without(serde_json::from_slice(&body).unwrap(), "created_at");
    let uri = spec["source"]["uri"].as_str().unwrap();
    let mut encoded_root = String::new();
    for byte in raw_root.bytes() {
        if byte.is_ascii_alphanumeric() || b"-._~/".contains(&byte) {
            encoded_root.push(char::from(byte));
        } else {
            use std::fmt::Write;
            write!(encoded_root, "%{byte:02X}").unwrap();
        }
    }
    spec["source"]["uri"] = uri
        .replace(raw_root, "{scratch}")
        .replace(&encoded_root, "{scratch}")
        .into();
    assert_eq!(spec, expected["spec"], "{name}");
    assert_eq!(
        fs::read(dest.join("excluded.txt")).unwrap(),
        expected["excluded"].as_str().unwrap().as_bytes(),
        "{name}"
    );

    let items = dest.join("items.parquet");
    assert_parquet_schema(&items, &expected["columns"], &expected["metadata"]);
    let columns: Vec<_> = read_items(&items)
        .unwrap()
        .columns
        .iter()
        .map(|column| match &column.values {
            ColumnValues::Text(values) => json!([column.name, "string", values]),
            ColumnValues::Float(values) => json!([column.name, "double", values]),
        })
        .collect();
    assert_eq!(json!(columns), expected["values"], "{name}");
}

fn check_folder_import(root: &Path, source: &Path, imports: &Value) {
    let name = source.file_name().unwrap().to_str().unwrap();
    let dest = root.join("rust").join(name);
    let envelope = import(
        &mut Command::new(env!("CARGO_BIN_EXE_scm")),
        source,
        &dest,
        "auto",
        &[],
    );
    assert_import_snapshot(root, &dest, envelope, &imports[name], 0);
}

#[test]
fn folder_import_and_paths_python_parity() {
    let scratch = tempfile::tempdir_in(env!("CARGO_TARGET_TMPDIR")).unwrap();
    let root = scratch.path();
    let golden: Value =
        serde_json::from_slice(include_bytes!("fixtures/oracle/dataset_folder.json")).unwrap();
    assert_eq!(golden["exit"], 0);
    let cases = &golden["cases"];
    #[rustfmt::skip]
    let folders: [(&str, &[_]); 4] = [
        ("images", &["cats/a.jpg", "cats/b.jpg", "dogs/c.jpg", "root.jpg", "root.txt", ".hidden.jpg"]),
        ("text", &["cats/a.txt", "cats/b.txt", "dogs/c.txt", "root.txt"]),
        ("audio", &["cats/cafe\u{301}.wav", "dogs/a.wav", "root.wav"]),
        ("unicode", &["cats/cafe\u{301}.jpg", "cats/b.jpg", "dogs/c.jpg"]),
    ];
    for (name, files) in folders {
        let source = root.join(name);
        for file in files {
            let path = source.join(file);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, file).unwrap();
        }
        check_folder_import(root, &source, &cases["imports"]);
    }
    check_nfc_and_paths(root, cases);
}

#[test]
fn file_import_parity() {
    let scratch = tempfile::tempdir_in(env!("CARGO_TARGET_TMPDIR")).unwrap();
    let root = scratch.path().canonicalize().unwrap();
    let golden: Value =
        serde_json::from_slice(include_bytes!("fixtures/oracle/dataset_import.json")).unwrap();
    assert_eq!(golden["exit"], 0);
    let cases = &golden["cases"];
    let media = root.join(cases["media_dir"].as_str().unwrap());
    fs::create_dir_all(media.join("media")).unwrap();
    for (name, content) in cases["media"].as_object().unwrap() {
        fs::write(media.join(name), content.as_str().unwrap()).unwrap();
    }
    for case in cases["imports"].as_array().unwrap() {
        check_frozen_import(&root, case);
    }
    for (name, columns) in cases["failure_inputs"].as_object().unwrap() {
        write_import_parquet(&root.join(name), columns, true);
    }

    #[rustfmt::skip]
    let failures = [
        ("label", "auto", "", "unsupported label type float"),
        ("label", "regression", "", "row 0 item 0 label is not a finite number"),
        ("extra", "auto", "", "meta value is not finite"),
        ("extra", "auto", "weight", "row 0 item 0 weight is not a finite number"),
        ("extra", "auto", "group", "row 0 item 0 group must be a string"),
        ("extra", "auto", "split", "row 0 item 0 split must be a string"),
        ("extra", "auto", "id", "row 0 id must be a string or number"),
    ];
    let expected = cases["failures"].as_array().unwrap();
    assert_eq!(failures.len(), expected.len());
    for ((column, task, role, message), expected) in failures.into_iter().zip(expected) {
        let source = root.join(format!("nan-{column}.parquet"));
        let dest = root.join("invalid");
        let mut rust = Command::new(env!("CARGO_BIN_EXE_scm"));
        rust.args(["--json", "dataset", "import"])
            .arg(&source)
            .arg("--out")
            .arg(&dest)
            .args(["--task", task, "--modality=text=text"]);
        if !role.is_empty() {
            rust.arg(format!("--{role}-column=extra"));
        }
        let output = rust.output().unwrap();
        assert_eq!(output.status.code(), Some(5), "{output:?}");
        let body: Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(body["error"]["code"], "INVALID_INPUT");
        assert_eq!(body["error"]["message"], message);
        assert!(!dest.exists());
        assert_eq!(
            serde_json::json!([output.status.code(), body["error"], dest.exists()]),
            *expected
        );
    }

    let output = Command::new(env!("CARGO_BIN_EXE_scm"))
        .args(["--json", "dataset", "import"])
        .arg(root.join("unsupported.parquet"))
        .arg("--out")
        .arg(root.join("unsupported"))
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(5));
    let body: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(body["error"]["code"], "INVALID_INPUT");
    assert!(body["error"]["message"].as_str().unwrap().contains("blob"));
    assert!(!root.join("unsupported").exists());
}

fn check_nfc_and_paths(root: &Path, cases: &Value) {
    use serde_json::json;

    let failure = |source: &Path, key: &str, message: &str| {
        let dest = root.join("invalid-path");
        let output = Command::new(env!("CARGO_BIN_EXE_scm"))
            .args(["--json", "dataset", "import"])
            .arg(source)
            .arg("--out")
            .arg(&dest)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(5), "{output:?}");
        let body: Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(body["error"]["code"], "INVALID_INPUT");
        assert_eq!(body["error"]["message"], message);
        assert!(!dest.exists());
        assert_eq!(
            json!([output.status.code(), body["error"], dest.exists()]),
            cases["failures"][key],
            "{key}"
        );
    };
    let jsonl = root.join("bad-id.jsonl");
    for (id, message) in [
        ("C:/a", "invalid item_id 'C:/a'"),
        ("a//b", "invalid item_id 'a//b'"),
        ("a\u{0085}b", r"invalid item_id 'a\x85b'"),
    ] {
        fs::write(
            &jsonl,
            json!({"id":id, "text":"example", "label":"cat"})
                .to_string()
                .replace('\u{85}', r"\u0085"),
        )
        .unwrap();
        failure(&jsonl, id, message);
    }

    let dir = root.join("rust/unicode");
    let items = dir.join("items.parquet");
    let rows = read_items(&items).unwrap();
    assert!(
        rows.text_column("item_id")
            .unwrap()
            .iter()
            .any(|id| id == "cats/café.jpg")
    );
    assert!(
        rows.text_column("image")
            .unwrap()
            .iter()
            .any(|path| path == "cats/cafe\u{301}.jpg")
    );
    let mut columns = cases["imports"]["unicode"]["values"].clone();
    let ids = columns
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|column| column[0] == "item_id")
        .unwrap();
    ids[2][0] = "z\u{301}".into();
    write_import_parquet(&items, &columns, false);
    let rust = inspect(&mut Command::new(env!("CARGO_BIN_EXE_scm")), &dir);
    assert_eq!(rust.0, 5);
    assert_eq!(rust.1["code"], "INVALID_INPUT");
    assert_eq!(rust.1["message"], "item_id is not Unicode NFC: 'z\u{301}'");
    assert_eq!(json!(rust), cases["non_nfc"]);

    if cfg!(target_os = "linux") {
        let source = root.join("unicode");
        fs::write(source.join("cats/café.jpg"), b"collision").unwrap();
        failure(
            &source,
            "collision",
            "item_id 'cats/café.jpg' collides after Unicode NFC: 'cats/cafe\u{301}.jpg' and 'cats/café.jpg'",
        );
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        let text = root.join("text");
        fs::write(text.join("cats/a\t.txt"), b"control").unwrap();
        failure(&text, "control", r"invalid item_id 'cats/a\t.txt'");
        fs::remove_file(text.join("cats/a\t.txt")).unwrap();
        for rel in ["cats/link.txt", ".hidden.bin", "root.link"] {
            let link = text.join(rel);
            symlink(text.join("cats/a.txt"), &link).unwrap();
            failure(&text, rel, &format!("refusing symlink {rel}"));
            fs::remove_file(link).unwrap();
        }
        let source = root.join("linked");
        fs::create_dir_all(source.join("cat")).unwrap();
        fs::create_dir(source.join(".hidden")).unwrap();
        fs::write(source.join("cat/anchor.jpg"), b"anchor").unwrap();
        fs::write(source.join(".hidden/asset.jpg"), b"directory target").unwrap();
        fs::write(source.join(".target"), b"file target").unwrap();
        symlink("../.target", source.join("cat/file.jpg")).unwrap();
        symlink("../.hidden", source.join("cat/dir")).unwrap();
        symlink("..", source.join("cat/loop")).unwrap();
        check_folder_import(root, &source, &cases["imports"]);

        let outside = root.join("outside.jpg");
        fs::write(&outside, b"outside").unwrap();
        let link = source.join("cat/outside.jpg");
        symlink(&outside, &link).unwrap();
        failure(
            &source,
            "escape",
            "path 'cat/outside.jpg' escapes the content root",
        );
        fs::remove_file(link).unwrap();
        symlink("cat", source.join("alias")).unwrap();
        failure(&source, "alias", "directory 'alias' is an alias of 'cat'");
    }
}

#[test]
fn g1_inspect_stored_split_and_weight_parity() {
    let scratch = tempfile::tempdir_in(env!("CARGO_TARGET_TMPDIR")).unwrap();
    let root = scratch.path();
    let golden: Value =
        serde_json::from_slice(include_bytes!("fixtures/oracle/dataset_rows.json")).unwrap();
    assert_eq!(golden["exit"], 0);
    let cases = &golden["cases"]["inspect"];
    let datasets = &golden["cases"]["datasets"];
    let inspect_case = |case: &str| {
        let dir = root.join(case);
        let expected = &cases[case];
        let dataset = &datasets[expected["base"].as_str().unwrap()];
        write_inspect_fixture(&dir, dataset, &expected["columns"], root);
        let rust = inspect(&mut Command::new(env!("CARGO_BIN_EXE_scm")), &dir);
        assert_eq!(serde_json::json!(rust), expected["inspect"], "{case}");
        rust
    };
    assert_eq!(inspect_case("valid").0, 0);
    let valid = read_items(&root.join("valid/items.parquet")).unwrap();
    assert_eq!(
        valid.text_column("split").unwrap(),
        ["train", "val", "test"]
    );
    assert_eq!(
        valid.column("weight").unwrap().values,
        scm_data::ColumnValues::Float(vec![0.5; 3])
    );
    for (case, message) in [
        ("nan", "row 1 item b weight is not a finite number"),
        ("inf", "row 1 item b weight is not a finite number"),
        ("neg-inf", "row 1 item b weight is not a finite number"),
        ("zero", "row 1 item b weight must be greater than 0"),
        ("negative", "row 1 item b weight must be greater than 0"),
        (
            "dev",
            "row 1 item b split 'dev' is not one of train, val, test",
        ),
        (
            "case",
            "row 1 item b split 'Train' is not one of train, val, test",
        ),
        (
            "quote",
            r#"row 1 item b split "de'v" is not one of train, val, test"#,
        ),
        (
            "split-before-weight",
            "row 1 item b split 'dev' is not one of train, val, test",
        ),
        (
            "hash-before-split",
            "row 1 item b text hash must be 64 hex characters",
        ),
        (
            "label-before-split",
            r"row 1 item b label contains a control character: 'bad\tlabel'",
        ),
        (
            "split-controls-before-value",
            r"row 1 item b split contains a control character: 'dev\t'",
        ),
        ("file-order", "row 1 item c weight must be greater than 0"),
        (
            "numeric-label-before-split",
            "row 0 item b label is not a finite number",
        ),
    ] {
        let (code, error) = inspect_case(case);
        assert_eq!(code, 5, "{case}");
        assert_eq!(error["code"], "INVALID_INPUT", "{case}");
        assert_eq!(error["message"], message, "{case}");
    }
}

fn write_inspect_fixture(dir: &Path, dataset: &Value, columns: &Value, root: &Path) {
    use parquet::data_type::{ByteArray, ByteArrayType, DoubleType};
    use parquet::file::metadata::KeyValue;
    use parquet::file::properties::WriterProperties;
    use parquet::file::writer::SerializedFileWriter;
    use parquet::schema::parser::parse_message_type;
    use std::sync::Arc;

    fs::create_dir(dir).unwrap();
    let mut spec = dataset["spec"].clone();
    spec["source"]["uri"] = spec["source"]["uri"]
        .as_str()
        .unwrap()
        .replace("{scratch}", root.to_str().unwrap())
        .into();
    spec["created_at"] = "2000-01-01T00:00:00Z".into();
    fs::write(dir.join("dataset.json"), spec.to_string()).unwrap();
    fs::write(
        dir.join("excluded.txt"),
        dataset["excluded"].as_str().unwrap(),
    )
    .unwrap();

    let fields = dataset["columns"].as_array().unwrap();
    let mut schema = String::from("message schema { ");
    for field in fields {
        let name = field["name"].as_str().unwrap();
        let declaration = match field["arrow"].as_str().unwrap() {
            "string" => format!("BINARY {name} (STRING)"),
            "double" => format!("DOUBLE {name}"),
            other => panic!("unexpected Arrow type {other}"),
        };
        schema.push_str(&format!(
            "{} {declaration}; ",
            field["repetition"].as_str().unwrap()
        ));
    }
    schema.push('}');
    let metadata = dataset["metadata"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(key, value)| KeyValue::new(key.clone(), value.as_str().unwrap().to_owned()))
        .collect();
    let props = WriterProperties::builder()
        .set_key_value_metadata(Some(metadata))
        .build();
    let path = dir.join("items.parquet");
    let mut writer = SerializedFileWriter::new(
        fs::File::create(&path).unwrap(),
        Arc::new(parse_message_type(&schema).unwrap()),
        Arc::new(props),
    )
    .unwrap();
    let mut group = writer.next_row_group().unwrap();
    assert_eq!(fields.len(), columns.as_array().unwrap().len());
    for (field, values) in fields.iter().zip(columns.as_array().unwrap()) {
        let values = values
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_str().unwrap());
        let mut column = group.next_column().unwrap().unwrap();
        if field["arrow"] == "string" {
            let values: Vec<_> = values.map(ByteArray::from).collect();
            column
                .typed::<ByteArrayType>()
                .write_batch(&values, None, None)
                .unwrap();
        } else {
            let values: Vec<f64> = values.map(|value| value.parse().unwrap()).collect();
            column
                .typed::<DoubleType>()
                .write_batch(&values, None, None)
                .unwrap();
        }
        column.close().unwrap();
    }
    group.close().unwrap();
    writer.close().unwrap();
    assert_parquet_schema(&path, &dataset["columns"], &dataset["metadata"]);
}

fn assert_parquet_schema(path: &Path, fields: &Value, metadata: &Value) {
    use parquet::file::reader::{FileReader, SerializedFileReader};
    use std::collections::BTreeMap;

    let reader = SerializedFileReader::new(fs::File::open(path).unwrap()).unwrap();
    let file = reader.metadata().file_metadata();
    let columns = file.schema_descr().columns();
    let fields = fields.as_array().unwrap();
    assert_eq!(columns.len(), fields.len(), "{path:?}");
    for (column, field) in columns.iter().zip(fields) {
        let converted = column.converted_type().to_string();
        let logical = column.logical_type_ref().map_or_else(
            || {
                if converted == "UTF8" {
                    "String".into()
                } else {
                    "None".into()
                }
            },
            |kind| format!("{kind:?}"),
        );
        let actual = [
            column.path().string(),
            column.physical_type().to_string(),
            logical,
            converted,
            column.self_type().get_basic_info().repetition().to_string(),
        ];
        let keys = ["name", "physical", "logical", "converted", "repetition"];
        assert_eq!(
            actual,
            keys.map(|key| field[key].as_str().unwrap()),
            "{path:?}"
        );
    }
    let key_values: BTreeMap<_, _> = file
        .key_value_metadata()
        .into_iter()
        .flatten()
        .map(|entry| (&entry.key, &entry.value))
        .collect();
    assert_eq!(&serde_json::json!(key_values), metadata, "{path:?}");
}
