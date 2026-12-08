//! Pinned XGBoost prediction and portable tensor parity.
use scm_models::{ArtifactStamp, Model, Sample, Trainer, XgbTrainer, write_gbdt_artifact};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::fs;

// The portable scorer adds float32 leaves in float64. XGBoost rounds margins
// after each tree and returns float32 predictions. Allow that cumulative drift.
const PRED_TOL: f64 = 1e-6;

#[test]
fn pinned_xgboost_parity() {
    // Each case stores (n+61) x 4 row-major features, then n+61 targets, as LE f32.
    let input_bytes = include_bytes!("oracle/xgb_inputs.bin");
    // Update this digest after regenerating with oracle/xgb.py.
    assert_eq!(
        hex::encode(Sha256::digest(input_bytes)),
        "a04c6d557bae379c8cc130a04d2698d2cc781dd95c6838d63c1ad986bfae0928",
        "xgb_inputs.bin: SHA-256 mismatch"
    );
    let mut inputs = input_bytes.chunks_exact(4);
    let cases: Vec<Value> = include_str!("oracle/xgb.json")
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(cases.len(), 10);
    let root = std::env::temp_dir().join(format!("scm-xgb-{}", std::process::id()));
    let stamp = ArtifactStamp {
        created_at: "2026-01-15T12:00:00Z".into(),
        fingerprint: "ab".repeat(32),
        dataset: "synthetic".into(),
        version: format!("sha256:{}", "cd".repeat(32)),
    };
    for (i, case) in cases.iter().enumerate() {
        let size = |name: &str| case[name].as_u64().unwrap() as usize;
        let (n, k, rounds) = (size("n"), size("k"), size("rounds"));
        let mut read = |len| {
            (0..len)
                .map(|_| f64::from(f32::from_le_bytes(inputs.next().unwrap().try_into().unwrap())))
                .collect::<Vec<_>>()
        };
        let x = read(4 * (n + 61));
        let y = read(n + 61);
        let rows: Vec<Vec<f64>> = serde_json::from_value(case["p"].clone()).unwrap();
        let indices: Vec<usize> = serde_json::from_value(case["p_indices"].clone()).unwrap();
        assert_eq!(indices.len(), y.len());
        let expected: Vec<_> = indices.into_iter().map(|row| &rows[row]).collect();
        let labels = case["labels"].as_str().unwrap();
        let counts: Vec<usize> = serde_json::from_value(case["split_counts"].clone()).unwrap();
        let samples: [Vec<f64>; 2] = serde_json::from_value(case["samples"].clone()).unwrap();
        let sample = Sample {
            x: x[..4 * n].to_vec(),
            y: y[..n].iter().map(|&v| v as usize).collect(),
            width: 4,
            classes: (0..k).map(|c| c.to_string()).collect(),
            val_x: vec![],
            val_y: vec![],
        };
        let trainer = XgbTrainer {
            n_estimators: rounds,
            ..XgbTrainer::default()
        };
        let fit = |seed| {
            if k == 0 {
                trainer.fit_reg(&sample.x, &y[..n], 4, seed)
            } else {
                trainer.fit(&sample, seed)
            }
            .unwrap()
        };
        let head = fit(21);
        let result = head.predict(&x, 4).unwrap();
        // Values just below an exact float32 split still round to the split.
        let rounded: Vec<_> = x.iter().map(|&v| v - v.abs() * f64::EPSILON).collect();
        assert_eq!(result, head.predict(&rounded, 4).unwrap());
        for range in [0..n, n..y.len()] {
            let actual = &result.scores[range.clone()];
            let reference = &expected[range.clone()];
            let max = actual
                .iter()
                .flatten()
                .zip(reference.iter().flat_map(|row| row.iter()))
                .map(|(a, b)| (a - b).abs())
                .fold(0., f64::max);
            let matches = (k != 0).then(|| {
                result.labels[range.clone()]
                    .iter()
                    .zip(labels[range.clone()].as_bytes())
                    .filter(|(a, b)| a.as_bytes() == [**b])
                    .count()
            });
            eprintln!("n={n} k={k} rounds={rounds} rows={range:?} max diff={max:.3e} labels={matches:?}");
            assert!(max <= PRED_TOL, "n={n} k={k} rows={range:?} max diff={max:.3e}");
            if let Some(matches) = matches {
                assert_eq!(matches, range.len(), "n={n} k={k} rows={range:?}");
            }
        }
        let (dir, other) = (root.join(format!("{i}a")), root.join(format!("{i}b")));
        write_gbdt_artifact(&dir, &head, &stamp).unwrap();
        write_gbdt_artifact(&other, &fit(99), &stamp).unwrap();
        let blob = fs::read(dir.join("head.safetensors")).unwrap();
        assert_eq!(blob, fs::read(other.join("head.safetensors")).unwrap());
        let tensors = safetensors::SafeTensors::deserialize(&blob).unwrap();
        let tensor = |name| tensors.tensor(name).unwrap();
        let ints = |name| {
            tensor(name)
                .data()
                .chunks_exact(4)
                .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        let offsets = ints("tree_offsets");
        let features = ints("feature");
        let doubles = |name| {
            tensor(name)
                .data()
                .chunks_exact(8)
                .map(|b| f64::from_le_bytes(b.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        let thresholds = doubles("threshold");
        let base: Vec<f64> = serde_json::from_value(case["base"].clone()).unwrap();
        let init = doubles("init");
        assert_eq!(init.len(), base.len());
        assert!(init.iter().zip(base).all(|(a, b)| (a - b).abs() <= 2e-7));
        if k == 4 {
            assert_eq!(init[1], -1e30);
            assert!(result.scores.iter().all(|row| row[1] == 0.0));
        }
        assert_eq!(offsets.len(), counts.len() + 1);
        let mut digest = Sha256::new();
        for (tree, (nodes, &count)) in offsets.windows(2).zip(&counts).enumerate() {
            let mut actual: Vec<_> = (nodes[0] as usize..nodes[1] as usize)
                .filter(|&j| features[j] >= 0)
                .map(|j| thresholds[j])
                .collect();
            actual.sort_unstable_by(f64::total_cmp);
            assert_eq!(actual.len(), count, "case {i}, tree {tree}");
            if tree == 0 || tree + 1 == counts.len() {
                assert_eq!(actual, samples[usize::from(tree != 0)], "case {i}, tree {tree}");
            } else {
                // In model order, hash each interior tree's LE u64 split count
                // and sorted LE f64 cuts. Normalize signed zero as in f64 equality.
                digest.update((count as u64).to_le_bytes());
                for cut in actual {
                    digest.update((if cut == 0.0 { 0.0 } else { cut }).to_le_bytes());
                }
            }
        }
        assert_eq!(hex::encode(digest.finalize()), case["split_sha256"].as_str().unwrap(), "case {i}");
        let model = Model::load(&dir).unwrap();
        let matrix = ndarray::ArrayView2::from_shape((y.len(), 4), &x).unwrap();
        assert_eq!(result, model.predict(matrix).unwrap());
        assert_eq!(model.manifest.head.family.as_str(), "xgboost");
        assert_eq!(model.manifest.head.layout, "lightgbm");
        let mut params = serde_json::json!({"n_estimators": rounds, "max_depth": 3, "split": "<"});
        if k != 0 {
            params["classes"] = serde_json::json!(sample.classes);
        }
        assert_eq!(serde_json::to_value(&model.manifest.head.params).unwrap(), params);
    }
    assert!(inputs.len() == 0 && inputs.remainder().is_empty());
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn memory_and_single_class() {
    let trainer = XgbTrainer {
        max_bytes: Some(1),
        ..XgbTrainer::default()
    };
    let error = trainer.fit_reg(&[1., 2.], &[0., 1.], 1, 0).unwrap_err();
    assert_eq!(error.to_string(), "xgboost training memory estimate 8020 bytes exceeds cap 1 bytes");
    let sample = Sample {
        x: vec![1., 2.],
        y: vec![0, 0],
        width: 1,
        classes: vec!["a".into(), "b".into()],
        val_x: vec![],
        val_y: vec![],
    };
    assert_eq!(
        XgbTrainer::default().fit(&sample, 0).unwrap_err().to_string(),
        "single-class training fold"
    );
}
