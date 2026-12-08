use scm_core::FeatureOp;
use scm_models::{Pipeline, ops_cache_token};
use serde_json::{Value, from_value};

#[test]
fn transforms_and_tokens_match_python() {
    let oracle: Value =
        serde_json::from_slice(include_bytes!("fixtures/oracle/sweep_features.json")).unwrap();
    assert_eq!(oracle["exit"], 0);
    let cases = oracle["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 15);
    for case in cases {
        let ops: Vec<FeatureOp> = from_value(case["ops"].clone()).unwrap();
        assert_eq!(
            ops_cache_token(&ops).unwrap(),
            case["token"].as_str().unwrap()
        );
        let width = case["width"].as_u64().unwrap() as usize;
        let train: Vec<f64> = from_value(case["train"].clone()).unwrap();
        let state = Pipeline::fit(&ops, &train, width).unwrap();
        if let Some(error) = case["whiten_error"].as_str() {
            let mut whitened = ops.clone();
            whitened[0].whiten = Some(true);
            assert_eq!(
                error,
                "whitening rejects explained variance below 1e-8; reduce k to the numerical rank"
            );
            assert_eq!(
                Pipeline::fit(&whitened, &train, width)
                    .unwrap_err()
                    .to_string(),
                error
            );
        }
        for (source, expected) in [("train", "fitted"), ("val", "applied")] {
            let input: Vec<f64> = from_value(case[source].clone()).unwrap();
            let expected: Vec<Vec<f64>> = from_value(case[expected].clone()).unwrap();
            let (got, got_width) = state.apply(&input, width).unwrap();
            assert_eq!(got_width, expected[0].len());
            assert_eq!(got.len(), expected.len() * got_width);
            assert!(got.iter().all(|v| v.is_finite()));
            // Null-space scores on the training matrix are zero. Off-training
            // projections and components can differ for that arbitrary basis.
            let rank = case["rank"].as_u64().map_or(got_width, |v| v as usize);
            let comparable = if source == "val" { rank } else { got_width };
            let diff = got
                .iter()
                .zip(expected.into_iter().flatten())
                .enumerate()
                .filter(|(i, _)| i % got_width < comparable)
                .map(|(_, (a, b))| (a - b).abs())
                .fold(0.0, f64::max);
            println!("{} {source}: {diff}", case["name"]);
            assert!(diff <= 1e-6, "{} {source}: {diff}", case["name"]);
            if source == "val" && !case["components"].is_null() {
                let components: Vec<Vec<f64>> = from_value(case["components"].clone()).unwrap();
                let diff = got
                    .chunks_exact(got_width)
                    .skip(1)
                    .zip(components)
                    .flat_map(|(row, want)| row.iter().zip(want))
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f64::max);
                println!("{} components: {diff}", case["name"]);
                assert!(diff <= 1e-6, "{} components: {diff}", case["name"]);
            }
            if source == "train" && !case["explained"].is_null() {
                let explained: Vec<f64> = from_value(case["explained"].clone()).unwrap();
                let diff = explained
                    .iter()
                    .enumerate()
                    .map(|(j, want)| {
                        let column = got.chunks_exact(got_width).map(|row| row[j]);
                        let n = column.len();
                        let mean = column.clone().sum::<f64>() / n as f64;
                        let variance =
                            column.map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1) as f64;
                        (variance - want).abs()
                    })
                    .fold(0.0, f64::max);
                println!("{} explained variance: {diff}", case["name"]);
                assert!(diff <= 1e-6, "{} explained variance: {diff}", case["name"]);
            }
        }
    }
}

#[test]
fn invalid_features_report_python_errors() {
    let fit = |op: &str, n_components, whiten, x: &[f64], d| {
        Pipeline::fit(
            &[FeatureOp {
                op: op.to_string(),
                n_components,
                whiten,
                tensors: None,
            }],
            x,
            d,
        )
        .unwrap_err()
        .to_string()
    };
    let shape = "feature matrix must have shape [n, d] with n and d >= 1";
    let finite = "feature matrix contains NaN or infinity";
    assert_eq!(fit("l2", None, None, &[], 2), shape);
    assert_eq!(fit("l2_normalize", None, None, &[1.0], 0), shape);
    assert_eq!(fit("zscore", None, None, &[f64::NAN], 1), finite);
    assert_eq!(fit("l2", None, None, &[f64::INFINITY], 1), finite);
    assert_eq!(
        fit("bogus", None, None, &[1.0], 1),
        "unknown feature op 'bogus'"
    );
    for k in [None, Some(-1), Some(0), Some(3)] {
        assert_eq!(
            fit("select", k, None, &[1.0, 2.0], 2),
            "select n_components must be an int in 1..2"
        );
    }
    for k in [None, Some(-1), Some(0), Some(2)] {
        assert_eq!(
            fit("pca", k, None, &[1.0, 2.0], 2),
            "pca n_components must be an int in 1..1"
        );
    }
    assert_eq!(
        fit("pca", Some(1), Some(true), &[1.0, 1.0], 1),
        "whitening rejects explained variance below 1e-8; reduce k to the numerical rank"
    );
    let select = FeatureOp {
        op: "select".into(),
        n_components: Some(1),
        whiten: None,
        tensors: None,
    };
    let fitted = Pipeline::fit(&[select], &[0.0, 2.0, 0.0, 5.0], 2).unwrap();
    assert_eq!(
        fitted.apply(&[1.0], 1).unwrap_err().to_string(),
        "index 1 is out of bounds for axis 1 with size 1"
    );
    assert_eq!(
        fitted.apply(&[f64::NAN, 3.0], 2).unwrap_err().to_string(),
        finite
    );
}
