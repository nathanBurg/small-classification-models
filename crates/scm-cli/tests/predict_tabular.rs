#[path = "fixtures/oracle/tabular.rs"]
mod tabular;

use safetensors::{Dtype, SafeTensors};
use serde_json::Value;
use std::fs;

fn train_and_write_parquet(
    rows: &str,
    feature: &str,
    values: impl FnOnce(&mut parquet::file::writer::SerializedColumnWriter<'_>),
) -> tempfile::TempDir {
    use parquet::data_type::{ByteArray, ByteArrayType};
    use parquet::file::writer::SerializedFileWriter;
    use parquet::schema::parser::parse_message_type;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path();
    fs::write(path.join("train.csv"), format!("x,label\n{rows}")).unwrap();
    let train = [
        "train",
        "train.csv",
        "--out=run",
        "--folds=2",
        "--max-trials=1",
    ];
    tabular::cli(path, &train, 0);
    let schema = parse_message_type(&format!(
        "message rows {{ {feature} REQUIRED BINARY label (STRING); }}"
    ))
    .unwrap();
    let file = fs::File::create(path.join("rows.parquet")).unwrap();
    let mut writer = SerializedFileWriter::new(file, schema.into(), Default::default()).unwrap();
    let mut group = writer.next_row_group().unwrap();
    let mut x = group.next_column().unwrap().unwrap();
    values(&mut x);
    x.close().unwrap();
    let mut label = group.next_column().unwrap().unwrap();
    label
        .typed::<ByteArrayType>()
        .write_batch(&["a", "a", "b", "b"].map(ByteArray::from), None, None)
        .unwrap();
    label.close().unwrap();
    group.close().unwrap();
    writer.close().unwrap();
    dir
}

#[test]
fn raw_parquet_rejects_list_features_before_scoring() {
    use parquet::data_type::{ByteArray, ByteArrayType};

    let dir = train_and_write_parquet(
        "-3,a\n-2,a\n-1,a\n1,b\n2,b\n3,b\n",
        "REQUIRED GROUP x (LIST) { REPEATED BINARY element (UTF8); }",
        |x| {
            let values = ["one", "two", "three", "four"].map(ByteArray::from);
            x.typed::<ByteArrayType>()
                .write_batch(&values, Some(&[1; 4]), Some(&[0; 4]))
                .unwrap();
        },
    );
    for args in [
        &[
            "predict",
            "--model=run/model",
            "rows.parquet",
            "--out=pred.json",
        ][..],
        &["evaluate", "run", "rows.parquet"],
    ] {
        let report = tabular::cli(dir.path(), args, 5);
        assert_eq!(
            report["error"]["message"],
            r#"unsupported Parquet type for column "x""#
        );
        assert!(report.get("data").is_none());
        assert!(!dir.path().join("pred.json").exists());
    }
}

#[test]
fn raw_parquet_non_finite_features_score_like_null() {
    use parquet::data_type::DoubleType;

    let dir = train_and_write_parquet(
        "{},a\nblue,a\nred,b\ngreen,b\nwhite,a\nblack,b\n",
        "OPTIONAL DOUBLE x;",
        |x| {
            let values = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
            x.typed::<DoubleType>()
                .write_batch(&values, Some(&[1, 1, 1, 0]), None)
                .unwrap();
        },
    );
    fs::write(dir.path().join("literal.csv"), "x\n{}\n").unwrap();
    let args = [
        "predict",
        "--model=run/model",
        "rows.parquet",
        "literal.csv",
    ];
    let report = tabular::cli(dir.path(), &args, 0);
    let rows = report["data"]["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 5);
    assert_eq!(rows[4]["label"], "a");
    assert_ne!(rows[4]["probabilities"], rows[3]["probabilities"]);
    for row in &rows[..3] {
        assert_eq!(row["label"], rows[3]["label"]);
        assert_eq!(row["probabilities"], rows[3]["probabilities"]);
    }
}

#[test]
fn raw_predict_matches_python_and_rejects_images() {
    let golden: Value =
        serde_json::from_slice(include_bytes!("fixtures/oracle/predict_tabular.json")).unwrap();
    let scratch = tempfile::tempdir().unwrap();
    let path = scratch.path();
    tabular::setup(path, &golden["inputs"], "predict_tabular", "strings.csv");
    let parquet = tabular::fixture("predict-rows.parquet");
    fs::copy(parquet, path.join("rows.parquet")).unwrap();
    for out in ["python", "rust"] {
        let model = format!("{out}/model");
        let predict = |inputs: &[&str], status| {
            let mut args = vec!["predict", "--model", &model];
            args.extend(inputs);
            tabular::cli(path, &args, status)
        };
        let cases = &golden[out];
        let inputs = [
            "./rows.csv",
            "empty.csv",
            "rows.parquet",
            "strings-predict.csv",
        ];
        compare(predict(&inputs, 0), cases["rows"].clone());

        let ops = path.join(&model).join("tabular.json");
        let state: Value = serde_json::from_slice(&fs::read(&ops).unwrap()).unwrap();
        let columns = state["columns"].as_array().unwrap();
        assert_eq!(state["columns"], golden["columns"]);
        assert_eq!(columns.len(), 2);
        for (name, op) in [("x", "standardize"), ("color", "onehot")] {
            assert!(
                columns
                    .iter()
                    .any(|col| col["name"] == name && col["op"] == op)
            );
        }

        let tensors = path.join(&model).join("tabular.safetensors");
        let original = fs::read(&tensors).unwrap();
        let stats = SafeTensors::deserialize(&original).unwrap();
        for name in ["mean", "scale"] {
            let tensor = stats.tensor(name).unwrap();
            assert_eq!(tensor.dtype(), Dtype::F64);
            let expected = golden["stats"][name].as_array().unwrap();
            assert_eq!(tensor.shape(), &[expected.len()]);
            for (bytes, value) in tensor.data().chunks_exact(8).zip(expected) {
                let actual = f64::from_le_bytes(bytes.try_into().unwrap());
                let delta = actual - value.as_f64().unwrap();
                assert!(delta.abs() <= 1e-12, "{name}: {actual} != {value}");
            }
        }

        let error = |input, key: &str, message| {
            let actual = predict(&[input], 5);
            assert_eq!(actual, cases[key]);
            assert_eq!(actual["error"]["code"], "INVALID_INPUT");
            let detail = actual["error"]["message"].as_str().unwrap();
            assert!(detail.contains(message), "{detail}");
        };
        error(
            "rows.txt",
            "rows.txt",
            "tabular predict expects a CSV or Parquet file: rows.txt",
        );
        error("empty.csv", "empty.csv", "tabular predict file has no rows");
        error("missing.csv", "missing.csv", "missing tabular column(s): x");
        fs::write(&tensors, [original.as_slice(), b"tampered"].concat()).unwrap();
        error(
            "rows.csv",
            "tampered",
            "encoder state sha256 mismatch for tabular.safetensors",
        );
        fs::write(&tensors, original).unwrap();
        #[cfg(unix)]
        {
            fs::rename(&ops, ops.with_extension("real")).unwrap();
            std::os::unix::fs::symlink("tabular.real", ops).unwrap();
            error(
                "rows.csv",
                "symlink",
                "missing encoder state file tabular.json",
            );
        }
    }

    let error = tabular::image_model(path);
    assert_eq!(
        tabular::cli(path, &["predict", "--model", "image-model", "image.png"], 6)["error"],
        error
    );
}

fn compare(mut actual: Value, mut expected: Value) {
    let a = actual["data"]["rows"].as_array_mut().unwrap();
    let b = expected["data"]["rows"].as_array_mut().unwrap();
    assert_eq!(a.len(), b.len());
    for (a, b) in a.iter_mut().zip(b) {
        let ap = a.as_object_mut().unwrap().remove("probabilities").unwrap();
        let bp = b.as_object_mut().unwrap().remove("probabilities").unwrap();
        let ap = ap.as_object().unwrap();
        let bp = bp.as_object().unwrap();
        assert!(ap.keys().eq(bp.keys()), "{ap:?} != {bp:?}");
        for (key, value) in ap {
            let delta = value.as_f64().unwrap() - bp[key].as_f64().unwrap();
            assert!(delta.abs() <= 1e-6, "{ap:?} != {bp:?}");
        }
    }
    assert_eq!(actual, expected);
}
