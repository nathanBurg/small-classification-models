//! Rust kernels against `tests/fixtures/metrics.json`.
//!
//! An earlier Python implementation generated these fixtures.
use scm_core::Error;
use scm_eval::{
    accuracy, anomaly_metrics, classification_metrics, ece, expected_calibration_error, macro_f1, macro_f1_labels, mse, ndcg, ndcg_scores,
    ranking_metrics, regression_metrics, similarity_metrics,
};
use serde_json::Value;
use std::collections::BTreeMap;

fn fixture() -> Value {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/metrics.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn i32s(value: &Value) -> Vec<i32> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|item| i32::try_from(item.as_i64().unwrap()).unwrap())
        .collect()
}

fn f64s(value: &Value) -> Vec<f64> {
    value.as_array().unwrap().iter().map(|item| item.as_f64().unwrap()).collect()
}

fn f32s(value: &Value) -> Vec<f32> {
    f64s(value).into_iter().map(|item| item as f32).collect()
}

fn strings(value: &Value) -> Vec<String> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item.as_str().unwrap().to_string())
        .collect()
}

fn close(got: f64, expected: f64, tol: f64) -> bool {
    let scale = got.abs().max(expected.abs());
    scale == 0.0 || (got - expected).abs() / scale <= tol
}

fn assert_metrics(name: &str, got: &BTreeMap<String, f64>, expected: &Value, tol: f64) {
    let object = expected.as_object().unwrap();
    assert_eq!(got.len(), object.len(), "{name}: got {got:?} expected {object:?}");
    for (key, value) in object {
        let want = value.as_f64().unwrap();
        let have = *got.get(key).unwrap_or(&f64::NAN);
        assert!(close(have, want, tol), "{name} {key}: {have} vs {want}");
    }
}

fn score(case: &Value) -> BTreeMap<String, f64> {
    match case["kind"].as_str().unwrap() {
        "classification" => {
            let y_true = i32s(&case["y_true"]);
            let y_pred = i32s(&case["y_pred"]);
            let classes = i32s(&case["classes"]);
            let proba = case.get("proba").map(f64s);
            let got = classification_metrics(&y_true, &y_pred, &classes, proba.as_deref()).unwrap();
            assert!(close(accuracy(&y_true, &y_pred).unwrap(), got["accuracy"], 0.0));
            assert!(close(macro_f1_labels(&y_true, &y_pred, &classes).unwrap(), got["macro_f1"], 0.0));
            let mut union = y_true.clone();
            union.extend_from_slice(&y_pred);
            union.sort_unstable();
            union.dedup();
            if union == classes {
                assert!(close(macro_f1(&y_true, &y_pred).unwrap(), got["macro_f1"], 0.0));
            }
            got
        }
        "ece1d" => one(
            "ece",
            expected_calibration_error(
                &i32s(&case["y_true"]),
                &f64s(&case["probas"]),
                case["n_bins"].as_u64().unwrap() as usize,
            )
            .unwrap(),
        ),
        "ece" => one(
            "ece",
            ece(
                &i32s(&case["y_true"]),
                &f64s(&case["proba"]),
                &i32s(&case["classes"]),
                case["n_bins"].as_u64().unwrap() as usize,
            )
            .unwrap(),
        ),
        "mse" => one("mse", mse(&f32s(&case["y_true"]), &f32s(&case["y_pred"])).unwrap()),
        "regression" => regression_metrics(
            &f64s(&case["y_true"]),
            &f64s(&case["y_pred"]),
            case["include_r2"].as_bool().unwrap(),
        )
        .unwrap(),
        "ndcg" => one(
            "ndcg",
            ndcg(&f32s(&case["relevance"]), case["k"].as_u64().unwrap() as usize).unwrap(),
        ),
        "ndcg_scores" => one(
            "ndcg",
            ndcg_scores(
                &f64s(&case["scores"]),
                &f64s(&case["relevance"]),
                case["k"].as_u64().unwrap() as usize,
            )
            .unwrap(),
        ),
        "ranking" => {
            let queries = strings(&case["queries"]);
            let refs: Vec<&str> = queries.iter().map(String::as_str).collect();
            ranking_metrics(
                &f64s(&case["scores"]),
                &f64s(&case["relevance"]),
                &refs,
                case["k"].as_u64().unwrap() as usize,
            )
            .unwrap()
        }
        "similarity" => similarity_metrics(&f64s(&case["predicted"]), &f64s(&case["gold"])).unwrap(),
        "anomaly" => anomaly_metrics(
            &f64s(&case["scores"]),
            &f64s(&case["labels"]),
            case["threshold"].as_f64().unwrap(),
            case["k"].as_u64().unwrap() as usize,
        )
        .unwrap(),
        other => panic!("unknown kind {other}"),
    }
}

fn one(key: &str, value: f64) -> BTreeMap<String, f64> {
    BTreeMap::from([(key.to_string(), value)])
}

#[test]
fn parity_fixtures() {
    let doc = fixture();
    let tol = doc["tolerance"].as_f64().unwrap();
    for case in doc["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        assert_metrics(name, &score(case), &case["metrics"], tol);
    }
}

fn invalid<T: std::fmt::Debug>(result: scm_core::Result<T>) {
    assert!(matches!(result.unwrap_err(), Error::InvalidInput(_)));
}

#[test]
fn rejects_empty_mismatch_nonfinite_and_bounds() {
    invalid(accuracy(&[], &[]));
    invalid(accuracy(&[1], &[1, 0]));
    invalid(macro_f1(&[], &[1]));
    invalid(mse(&[], &[]));
    invalid(mse(&[1.0], &[1.0, 2.0]));
    invalid(mse(&[f32::NAN], &[0.0]));
    invalid(mse(&[f32::INFINITY], &[0.0]));
    invalid(ndcg(&[], 1));
    invalid(ndcg(&[1.0], 0));
    invalid(ndcg(&[f32::NAN], 1));
    invalid(ndcg(&[f32::NEG_INFINITY], 2));
    invalid(expected_calibration_error(&[], &[], 4));
    invalid(expected_calibration_error(&[0, 1], &[0.2], 4));
    invalid(expected_calibration_error(&[0, 1], &[0.2, 1.2], 4));
    invalid(expected_calibration_error(&[0, 1], &[-0.01, 0.2], 4));
    invalid(expected_calibration_error(&[0, 1], &[f64::NAN, 0.2], 4));
    invalid(expected_calibration_error(&[0, 1], &[0.2, 0.8], 0));
    invalid(expected_calibration_error(&[1, 1], &[0.2, 0.8], 5));
    invalid(ece(&[0, 1], &[0.2, 0.8], &[0, 1], 0));
    invalid(classification_metrics(&[0, 1, 0], &[0, 1, 2], &[0, 1], None));
    invalid(ndcg_scores(&[1.0], &[1.0], 0));
    invalid(ndcg_scores(&[], &[], 1));
    invalid(ndcg_scores(&[f64::NAN], &[0.0], 1));
    invalid(ndcg_scores(&[1.0], &[1.0, 0.0], 1));
    invalid(regression_metrics(&[1.0], &[f64::INFINITY], true));
    invalid(regression_metrics(&[], &[], true));
    invalid(ranking_metrics(&[], &[], &[], 1));
    invalid(ranking_metrics(&[1.0], &[1.0], &["q"], 0));
    invalid(ranking_metrics(&[1.0, 0.0], &[1.0], &["q", "q"], 1));
    invalid(ranking_metrics(&[f64::NAN], &[0.0], &["q"], 1));
    invalid(ranking_metrics(&[1.0], &[f64::INFINITY], &["q"], 1));
    invalid(similarity_metrics(&[], &[]));
    invalid(similarity_metrics(&[1.0], &[1.0, 2.0]));
    invalid(similarity_metrics(&[f64::NAN], &[1.0]));
    invalid(similarity_metrics(&[1.0], &[f64::NEG_INFINITY]));
    invalid(anomaly_metrics(&[], &[], 0.5, 1));
    invalid(anomaly_metrics(&[0.2], &[0.0, 1.0], 0.5, 1));
    invalid(anomaly_metrics(&[f64::NAN], &[0.0], 0.5, 1));
    invalid(anomaly_metrics(&[0.2], &[f64::INFINITY], 0.5, 1));
    invalid(anomaly_metrics(&[0.2], &[1.0], f64::NAN, 1));
    invalid(anomaly_metrics(&[0.2], &[1.0], 0.5, 0));
}
