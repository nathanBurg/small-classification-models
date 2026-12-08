#[path = "fixtures/oracle/tabular.rs"]
mod tabular;

use serde_json::{Value, json};
use std::fs;

#[test]
fn evaluate_raw_tabular_against_python() {
    let golden: Value =
        serde_json::from_slice(include_bytes!("fixtures/oracle/evaluate_tabular.json")).unwrap();
    let scratch = tempfile::tempdir().unwrap();
    let path = scratch.path();
    tabular::setup(path, &golden["inputs"], "evaluate_tabular", "train.csv");
    let dataset = path.join("python/model/dataset");
    fs::rename(dataset, path.join("python/dataset")).unwrap();
    let evaluation = |out: &str, data: &str, extra: &[&str], status| {
        let mut args = vec!["evaluate", out, data];
        args.extend(extra);
        let result = tabular::cli(path, &args, status);
        result[if status == 0 { "data" } else { "error" }].clone()
    };
    let codecs = ["lz4.parquet", "brotli.parquet", "gzip.parquet"];
    for data in codecs {
        let parquet = tabular::fixture(&format!("evaluate-{data}"));
        fs::copy(parquet, path.join(data)).unwrap();
    }
    for out in ["python", "rust"] {
        let mut expected = golden[out]["csv"].clone();
        assert_eq!(expected["n_embedded"], 9);
        assert_eq!(expected["n_skipped"], 0);
        let model = path.canonicalize().unwrap().join(out).join("model");
        expected["model_dir"] = json!(model);
        for data in codecs.into_iter().chain(["eval.csv"]) {
            expected["dataset"] = json!(data);
            compare(&evaluation(out, data, &[], 0), &expected);
        }
        let mut dataset = golden[out]["dataset"].clone();
        dataset["model_dir"] = json!(model);
        compare(
            &evaluation(out, &format!("{out}/dataset"), &[], 0),
            &dataset,
        );
        assert_eq!(evaluation(out, "bad.csv", &[], 5), golden[out]["error"]);
        let mut timed = evaluation(out, "eval.csv", &["--latency", "--max-threads", "2"], 0);
        let mut latency = timed.as_object_mut().unwrap().remove("latency").unwrap();
        compare(&timed, &expected);
        let rows = latency.as_array_mut().unwrap();
        assert_eq!(rows.len(), 1);
        let row = rows[0].as_object_mut().unwrap();
        let keys: Vec<_> = row.keys().collect();
        assert_eq!(json!(keys), golden["latency_keys"]);
        assert_eq!(row.remove("threads").unwrap(), 2);
        assert_eq!(row.remove("hardware_profile").unwrap(), "local");
        for value in row.values() {
            let value = value.as_f64().unwrap();
            assert!(value.is_finite() && value >= 0.0, "{row:?}");
        }
    }
    let error = tabular::image_model(path);
    fs::create_dir_all(path.join("photos/cat")).unwrap();
    assert_eq!(evaluation("image-model", "photos", &[], 6), error);
}

fn compare(actual: &Value, expected: &Value) {
    match (actual, expected) {
        (Value::Object(a), Value::Object(b)) => {
            assert!(a.keys().eq(b.keys()), "{a:?} != {b:?}");
            for (key, value) in a {
                compare(value, &b[key]);
            }
        }
        (Value::Array(a), Value::Array(b)) => {
            assert_eq!(a.len(), b.len());
            for (a, b) in a.iter().zip(b) {
                compare(a, b);
            }
        }
        (Value::Number(a), Value::Number(b)) if b.is_f64() => {
            let delta = a.as_f64().unwrap() - b.as_f64().unwrap();
            assert!(delta.abs() <= 1e-6, "{a} != {b}");
        }
        _ => assert_eq!(actual, expected),
    }
}
