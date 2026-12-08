#[path = "support/serve.rs"]
mod serve;
#[path = "fixtures/oracle/tabular.rs"]
mod tabular;

use serde_json::{Value, json};
use serve::{Server, fixture};

#[test]
fn predictions_match_python() {
    let golden: Value =
        serde_json::from_slice(include_bytes!("fixtures/oracle/serve.json")).unwrap();
    let scratch = tempfile::tempdir().unwrap();
    let path = scratch.path();
    let inputs = json!({"train.csv": serve::TRAIN});
    tabular::setup(path, &inputs, "serve", "train.csv");
    let rows = json!({"rows":[
        {"x":"-4","color":"red","extra":null},
        {"x":4.0,"color":true,"extra":"blue"},
        {"x":null,"color":1e-7,"extra":null},
        {"x":"","color":"NaN"}
    ]});
    for out in ["python", "rust"] {
        let server = Server::start(&path.join(out));
        let (status, actual) = server.request("POST", "/predict/batch", &rows.to_string());
        assert_eq!(status, 200, "{actual}");
        let expected_rows = &golden[out]["rows"];
        compare(&actual["predictions"], expected_rows, "rows", "rows.csv");

        compare_singles(&server, "row", &rows["rows"], expected_rows);

        for (route, body) in [
            ("/predict/batch", r#"{"rows":[{"color":"red"}]}"#),
            ("/predict", r#"{"row":{"color":"red"}}"#),
        ] {
            assert_eq!(
                server.request("POST", route, body),
                (400, json!({"error":golden[out]["error"]}))
            );
        }
    }

    // Python scored this matrix using its SDK.
    let vectors = json!([[1, 0, 0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0, 0]]);
    let expected = &golden["embeddings"];
    let server = Server::start(&fixture());
    let body = json!({"embeddings":vectors}).to_string();
    let (status, actual) = server.request("POST", "/predict/batch", &body);
    assert_eq!(status, 200, "{actual}");
    compare(&actual["predictions"], expected, "embeddings", "embeddings");
    compare_singles(&server, "embedding", &vectors, expected);
}

fn compare_singles(server: &Server, key: &str, inputs: &Value, expected: &Value) {
    for (index, input) in inputs.as_array().unwrap().iter().enumerate() {
        let (status, actual) =
            server.request("POST", "/predict", &json!({(key):input}).to_string());
        assert_eq!(status, 200, "{actual}");
        assert_eq!(actual["prediction"]["input"], format!("{key}:0"));
        compare_row(&actual["prediction"], &expected[index]);
    }
}

fn compare(actual: &Value, expected: &Value, kind: &str, source: &str) {
    let (actual, expected) = (actual.as_array().unwrap(), expected.as_array().unwrap());
    assert_eq!(actual.len(), expected.len());
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(actual["input"], format!("{kind}:{index}"));
        assert_eq!(expected["input"], format!("{source}:{index}"));
        compare_row(actual, expected);
    }
}

fn compare_row(actual: &Value, expected: &Value) {
    assert!(
        actual
            .as_object()
            .unwrap()
            .keys()
            .eq(expected.as_object().unwrap().keys())
    );
    assert_eq!(actual["label"], expected["label"]);
    let a = actual["probabilities"].as_object().unwrap();
    let b = expected["probabilities"].as_object().unwrap();
    assert!(a.keys().eq(b.keys()), "{a:?} != {b:?}");
    for (name, value) in a {
        assert!(
            (value.as_f64().unwrap() - b[name].as_f64().unwrap()).abs() <= 1e-6,
            "{name}: {a:?} != {b:?}"
        );
    }
}
