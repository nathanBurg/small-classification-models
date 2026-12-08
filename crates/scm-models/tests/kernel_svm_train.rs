//! Kernel C-SVC versus sklearn 1.9 `SVC(tol=1e-12, shrinking=False)`.
//! Shrinking is off because that is the WSS3 path this trainer mirrors. Every
//! fixture asserts the dual and the support indexes, plus OvO decisions and
//! labels. `digits-rbf` reads rows from `linear_svm_train/digits.u8`.

use scm_models::{
    ArtifactStamp, Model, Sample, SvcGamma, SvcKernel, SvcTrainer, SvrTrainer, Trainer, write_svc_artifact, write_svr_artifact,
};
use serde_json::Value;
use sha2::{Digest, Sha256};

fn column(value: &Value) -> Vec<f64> {
    value.as_array().unwrap().iter().map(|item| item.as_f64().unwrap()).collect()
}

fn indexes(value: &Value) -> Vec<usize> {
    column(value).into_iter().map(|item| item as usize).collect()
}

fn max_abs(got: &[f64], expect: &[f64]) -> f64 {
    got.iter().zip(expect).map(|(got, expect)| (got - expect).abs()).fold(0.0, f64::max)
}

fn digits_matrix(index: &[usize]) -> (Vec<f64>, Vec<usize>) {
    let raw = include_bytes!("linear_svm_train/digits.u8");
    let mut x = Vec::with_capacity(index.len() * 64);
    let mut y = Vec::with_capacity(index.len());
    for &row in index {
        let start = row * 65;
        x.extend(raw[start..start + 64].iter().map(|pixel| f64::from(*pixel)));
        y.push(usize::from(raw[start + 64]));
    }
    (x, y)
}

fn f64_decision(x: &[f64], width: usize, support: &[f64], coef: (&[f64], &[f64], &[i32]), spec: (&str, f64, i32, f64)) -> Vec<f64> {
    let (dual, intercept, n_support) = coef;
    let (kernel, gamma, degree, coef0) = spec;
    let n_sv = support.len() / width;
    let n = x.len() / width;
    let mut dots = vec![0.0; n * n_sv];
    for (i, row) in x.chunks(width).enumerate() {
        for s in 0..n_sv {
            dots[i * n_sv + s] = row.iter().zip(&support[s * width..(s + 1) * width]).map(|(a, b)| a * b).sum();
        }
    }
    if kernel != "linear" {
        if kernel == "poly" {
            for value in &mut dots {
                let mut base = gamma * *value + coef0;
                let mut acc = 1.0;
                let mut times = degree;
                while times > 0 {
                    if times % 2 == 1 {
                        acc *= base;
                    }
                    base *= base;
                    times /= 2;
                }
                *value = acc;
            }
        } else if kernel == "sigmoid" {
            for value in &mut dots {
                *value = (gamma * *value + coef0).tanh();
            }
        } else {
            let left: Vec<f64> = x.chunks(width).map(|row| row.iter().map(|v| v * v).sum()).collect();
            let right: Vec<f64> = support.chunks(width).map(|row| row.iter().map(|v| v * v).sum()).collect();
            for i in 0..n {
                for s in 0..n_sv {
                    let raw = left[i] + right[s] - 2.0 * dots[i * n_sv + s];
                    dots[i * n_sv + s] = (-gamma * raw.max(0.0)).exp();
                }
            }
        }
    }
    if n_support.len() <= 2 && dual.len() == n_sv {
        return dots
            .chunks(n_sv)
            .map(|row| intercept[0] + row.iter().zip(dual).map(|(value, coef)| value * coef).sum::<f64>())
            .collect();
    }
    let mut starts = vec![0usize; n_support.len() + 1];
    for (index, count) in n_support.iter().enumerate() {
        starts[index + 1] = starts[index] + *count as usize;
    }
    let mut out = Vec::new();
    for row in dots.chunks(n_sv) {
        let mut pair = 0;
        for left in 0..n_support.len() {
            for right in (left + 1)..n_support.len() {
                let mut acc = intercept[pair];
                for slot in starts[left]..starts[left + 1] {
                    acc += row[slot] * dual[(right - 1) * n_sv + slot];
                }
                for slot in starts[right]..starts[right + 1] {
                    acc += row[slot] * dual[left * n_sv + slot];
                }
                out.push(acc);
                pair += 1;
            }
        }
    }
    out
}

fn kernel_of(name: &str) -> SvcKernel {
    match name {
        "linear" => SvcKernel::Linear,
        "poly" => SvcKernel::Poly,
        "sigmoid" => SvcKernel::Sigmoid,
        _ => SvcKernel::Rbf,
    }
}

#[test]
fn holdout_matches_the_sklearn_svc_oracle() {
    let path = format!("{}/tests/kernel_svm_train/expected.json", env!("CARGO_MANIFEST_DIR"));
    let doc: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    assert_eq!(doc["tolerance"].as_f64().unwrap(), 1e-5);
    let root = std::env::temp_dir().join(format!("scm-kernel-svc-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let stamp = ArtifactStamp {
        created_at: "2026-01-15T12:00:00Z".into(),
        fingerprint: "ab".repeat(32),
        dataset: "synthetic".into(),
        version: format!("sha256:{}", "cd".repeat(32)),
    };
    for case in doc["cases"].as_array().unwrap() {
        if case["task"] == "regression" || case["name"].as_str().unwrap().starts_with("poly-neg") {
            continue;
        }
        let name = case["name"].as_str().unwrap();
        let width = case["width"].as_u64().unwrap() as usize;
        let (x, y) = if case["source"] == "digits" {
            digits_matrix(&indexes(&case["index"]))
        } else {
            (column(&case["train_x"]), indexes(&case["train_y"]))
        };
        let classes: Vec<String> = (0..case["n_support"].as_array().unwrap().len())
            .map(|class| class.to_string())
            .collect();
        let trainer = SvcTrainer {
            kernel: kernel_of(case["kernel"].as_str().unwrap()),
            gamma: SvcGamma::Scale,
            degree: case["degree"].as_i64().unwrap() as i32,
            coef0: case["coef0"].as_f64().unwrap(),
            tol: 1e-12,
            ..SvcTrainer::default()
        };
        let head = trainer
            .fit(
                &Sample {
                    x: x.clone(),
                    y,
                    width,
                    classes,
                    val_x: Vec::new(),
                    val_y: Vec::new(),
                },
                0,
            )
            .unwrap();
        let n_iter: Vec<usize> = head.n_iter.iter().map(|steps| *steps as usize).collect();
        assert_eq!(n_iter, indexes(&case["n_iter"]), "{name} iterations");
        assert!(
            (head.gamma - case["gamma"].as_f64().unwrap()).abs() <= 1e-12,
            "{name} gamma {}",
            head.gamma
        );
        assert_eq!(head.support_index, indexes(&case["support"]), "{name} support");
        assert_eq!(
            head.n_support,
            indexes(&case["n_support"]).into_iter().map(|v| v as i32).collect::<Vec<_>>()
        );
        let dual_gap = max_abs(&head.dual, &column(&case["dual"]));
        let intercept_gap = max_abs(&head.intercept, &column(&case["intercept"]));
        let trainer_gap = max_abs(
            &f64_decision(
                &x,
                width,
                &head.support,
                (&head.dual, &head.intercept, &head.n_support),
                (head.kernel.as_str(), head.gamma, head.degree, head.coef0),
            ),
            &column(&case["decisions"]),
        );
        let dir = root.join(name);
        write_svc_artifact(&dir, &head, &stamp).unwrap();
        let matrix = ndarray::Array2::from_shape_vec((x.len() / width, width), x).unwrap();
        let batch = Model::load(&dir).unwrap().predict(matrix.view()).unwrap();
        let artifact_gap = max_abs(
            &batch.scores.iter().flatten().copied().collect::<Vec<_>>(),
            &column(&case["artifact"]),
        );
        let labels: Vec<String> = indexes(&case["labels"]).into_iter().map(|label| label.to_string()).collect();
        assert_eq!(batch.labels, labels, "{name}");
        assert!(
            trainer_gap <= 1e-5 && artifact_gap <= 1e-5 && intercept_gap <= 1e-5 && dual_gap <= 1e-5,
            "{name} trainer {trainer_gap} artifact {artifact_gap} intercept {intercept_gap} dual {dual_gap}"
        );
        eprintln!(
            "parity {name} iters={n_iter:?} dual={dual_gap:.3e} intercept={intercept_gap:.3e} trainer={trainer_gap:.3e} artifact={artifact_gap:.3e}"
        );
    }
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn holdout_matches_the_sklearn_svr_oracle() {
    let path = format!("{}/tests/kernel_svm_train/expected.json", env!("CARGO_MANIFEST_DIR"));
    let doc: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let root = std::env::temp_dir().join(format!("scm-kernel-svr-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let stamp = ArtifactStamp {
        created_at: "2026-01-15T12:00:00Z".into(),
        fingerprint: "ab".repeat(32),
        dataset: "synthetic".into(),
        version: format!("sha256:{}", "cd".repeat(32)),
    };
    for case in doc["cases"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|case| case["task"] == "regression" && !case["name"].as_str().unwrap().starts_with("poly-neg"))
    {
        let name = case["name"].as_str().unwrap();
        let width = case["width"].as_u64().unwrap() as usize;
        let x = column(&case["train_x"]);
        let y = column(&case["train_y"]);
        let head = SvrTrainer {
            kernel: kernel_of(case["kernel"].as_str().unwrap()),
            gamma: SvcGamma::Scale,
            degree: case["degree"].as_i64().unwrap() as i32,
            coef0: case["coef0"].as_f64().unwrap(),
            epsilon: case["epsilon"].as_f64().unwrap(),
            tol: 1e-12,
            ..SvrTrainer::default()
        }
        .fit_reg(&x, &y, width)
        .unwrap();
        assert_eq!(head.n_iter as usize, indexes(&case["n_iter"])[0], "{name} iterations");
        assert!((head.gamma - case["gamma"].as_f64().unwrap()).abs() <= 1e-12, "{name} gamma");
        assert_eq!(head.support_index, indexes(&case["support"]), "{name} support");
        assert_eq!(
            head.n_support,
            indexes(&case["n_support"]).into_iter().map(|v| v as i32).collect::<Vec<_>>()
        );
        let dual_gap = max_abs(&head.dual, &column(&case["dual"]));
        let intercept_gap = max_abs(&head.intercept, &column(&case["intercept"]));
        let trainer_gap = max_abs(
            &f64_decision(
                &x,
                width,
                &head.support,
                (&head.dual, &head.intercept, &head.n_support),
                (head.kernel.as_str(), head.gamma, head.degree, head.coef0),
            ),
            &column(&case["decisions"]),
        );
        let dir = root.join(name);
        write_svr_artifact(&dir, &head, &stamp).unwrap();
        let matrix = ndarray::Array2::from_shape_vec((x.len() / width, width), x).unwrap();
        let batch = Model::load(&dir).unwrap().predict(matrix.view()).unwrap();
        let artifact_gap = max_abs(
            &batch.scores.iter().flatten().copied().collect::<Vec<_>>(),
            &column(&case["artifact"]),
        );
        assert!(batch.labels.is_empty(), "{name}");
        assert!(
            trainer_gap <= 1e-5 && artifact_gap <= 1e-5 && intercept_gap <= 1e-5 && dual_gap <= 1e-5,
            "{name} trainer {trainer_gap} artifact {artifact_gap} intercept {intercept_gap} dual {dual_gap}"
        );
        eprintln!(
            "parity {name} iters={} dual={dual_gap:.3e} intercept={intercept_gap:.3e} trainer={trainer_gap:.3e} artifact={artifact_gap:.3e}",
            head.n_iter
        );
    }
    let _ = std::fs::remove_dir_all(&root);
}

fn trainer_decision(x: &[f64], width: usize, support: &[f64], dual: &[f64], intercept: f64) -> Vec<f64> {
    let n_sv = dual.len();
    x.chunks(width)
        .map(|row| {
            let mut acc = intercept;
            for s in 0..n_sv {
                let dot: f64 = row.iter().zip(&support[s * width..(s + 1) * width]).map(|(a, b)| a * b).sum();
                let base = dot - 2.0;
                acc += base * base * base * dual[s];
            }
            acc
        })
        .collect()
}

fn negative_poly(name: &str) {
    let path = format!("{}/tests/kernel_svm_train/expected.json", env!("CARGO_MANIFEST_DIR"));
    let doc: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let case = doc["cases"].as_array().unwrap().iter().find(|case| case["name"] == name).unwrap();
    let width = case["width"].as_u64().unwrap() as usize;
    let x = column(&case["train_x"]);
    let gamma = case["gamma"].as_f64().unwrap();
    let degree = case["degree"].as_i64().unwrap() as i32;
    let coef0 = case["coef0"].as_f64().unwrap();
    let regression = case["task"] == "regression";
    let dir = std::env::temp_dir().join(format!("scm-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let stamp = ArtifactStamp {
        created_at: "2026-01-15T12:00:00Z".into(),
        fingerprint: "ab".repeat(32),
        dataset: "synthetic".into(),
        version: format!("sha256:{}", "cd".repeat(32)),
    };
    let (support, dual, intercept) = if regression {
        let head = SvrTrainer {
            kernel: SvcKernel::Poly,
            gamma: SvcGamma::Value(gamma),
            degree,
            coef0,
            epsilon: case["epsilon"].as_f64().unwrap(),
            tol: 1e-12,
            ..SvrTrainer::default()
        }
        .fit_reg(&x, &column(&case["train_y"]), width)
        .unwrap();
        assert_eq!(head.n_iter as usize, indexes(&case["n_iter"])[0], "{name} iterations");
        assert_eq!(head.support_index, indexes(&case["support"]), "{name} support");
        write_svr_artifact(&dir, &head, &stamp).unwrap();
        (head.support, head.dual, head.intercept)
    } else {
        let classes: Vec<String> = (0..case["n_support"].as_array().unwrap().len())
            .map(|class| class.to_string())
            .collect();
        let head = SvcTrainer {
            kernel: SvcKernel::Poly,
            gamma: SvcGamma::Value(gamma),
            degree,
            coef0,
            tol: 1e-12,
            ..SvcTrainer::default()
        }
        .fit(
            &Sample {
                x: x.clone(),
                y: indexes(&case["train_y"]),
                width,
                classes,
                val_x: Vec::new(),
                val_y: Vec::new(),
            },
            0,
        )
        .unwrap();
        assert_eq!(
            head.n_iter.iter().map(|steps| *steps as usize).collect::<Vec<_>>(),
            indexes(&case["n_iter"]),
            "{name} iterations"
        );
        assert_eq!(head.support_index, indexes(&case["support"]), "{name} support");
        write_svc_artifact(&dir, &head, &stamp).unwrap();
        (head.support, head.dual, head.intercept)
    };
    assert!((gamma - 1.0).abs() <= 1e-12 && degree == 3 && coef0 == -2.0, "{name} kernel params");
    let trainer_gap = max_abs(
        &trainer_decision(&x, width, &support, &dual, intercept[0]),
        &column(&case["decisions"]),
    );
    let dual_gap = max_abs(&dual, &column(&case["dual"]));
    let intercept_gap = max_abs(&intercept, &column(&case["intercept"]));
    assert!(
        trainer_gap <= 1e-5 && dual_gap <= 1e-5 && intercept_gap <= 1e-5,
        "{name} trainer {trainer_gap} dual {dual_gap} intercept {intercept_gap}"
    );
    let matrix = ndarray::Array2::from_shape_vec((x.len() / width, width), x).unwrap();
    let batch = Model::load(&dir).unwrap().predict(matrix.view()).unwrap();
    let artifact_gap = max_abs(
        &batch.scores.iter().flatten().copied().collect::<Vec<_>>(),
        &column(&case["artifact"]),
    );
    if regression {
        assert!(batch.labels.is_empty(), "{name}");
    } else {
        let labels: Vec<String> = indexes(&case["labels"]).into_iter().map(|label| label.to_string()).collect();
        assert_eq!(batch.labels, labels, "{name}");
    }
    assert!(artifact_gap <= 1e-5, "{name} artifact {artifact_gap}");
    eprintln!("parity {name} trainer={trainer_gap:.3e} dual={dual_gap:.3e} intercept={intercept_gap:.3e} artifact={artifact_gap:.3e}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn negative_poly_svc_artifact_matches_python() {
    negative_poly("poly-neg-svc");
}

#[test]
fn negative_poly_svr_artifact_matches_python() {
    negative_poly("poly-neg-svr");
}

#[test]
fn platt_probabilities_match_sklearn() {
    let mut lines = include_str!("oracle/platt.json").lines();
    let digests: Value = serde_json::from_str(lines.next().unwrap()).unwrap();
    let checked = |name: &str, bytes: &'static [u8]| {
        assert_eq!(
            hex::encode(Sha256::digest(bytes)),
            digests[name].as_str().unwrap(),
            "{name}: SHA-256 mismatch"
        );
        bytes
    };
    // JSON case order: 320 x 2 train inputs, then 400 x 2 query inputs, row-major LE f32.
    let mut inputs = checked("platt_inputs.bin", include_bytes!("oracle/platt_inputs.bin"))
        .chunks_exact(4)
        .map(|bytes| f64::from(f32::from_le_bytes(bytes.try_into().unwrap())));
    // Each k has its own file. Within each file: JSON case order, seed, row, class, LE f64.
    let mut probabilities = [
        checked("platt_prob_2.bin", include_bytes!("oracle/platt_prob_2.bin")),
        checked("platt_prob_4.bin", include_bytes!("oracle/platt_prob_4.bin")),
    ]
    .map(|bytes| bytes.chunks_exact(8).map(|bytes| f64::from_le_bytes(bytes.try_into().unwrap())));
    let cases: Vec<Value> = lines.map(|line| serde_json::from_str(line).unwrap()).collect();
    assert_eq!(cases.len(), 4);
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("../../target/platt-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let stamp = ArtifactStamp {
        created_at: "2026-01-15T12:00:00Z".into(),
        fingerprint: "ab".repeat(32),
        dataset: "synthetic".into(),
        version: format!("sha256:{}", "cd".repeat(32)),
    };
    for (i, case) in cases.iter().enumerate() {
        let k = case["k"].as_u64().unwrap() as usize;
        let truth = indexes(&case["truth"]);
        let sample = Sample {
            x: inputs.by_ref().take(320 * 2).collect(),
            y: indexes(&case["y"]),
            width: 2,
            classes: (0..k).map(|class| class.to_string()).collect(),
            val_x: Vec::new(),
            val_y: Vec::new(),
        };
        let trainer = SvcTrainer {
            c: 2.0,
            probability: true,
            ..SvcTrainer::default()
        };
        let queries = ndarray::Array2::from_shape_vec((truth.len(), 2), inputs.by_ref().take(400 * 2).collect()).unwrap();
        let head = trainer.fit(&sample, 0).unwrap();
        let dir = root.join(format!("case-{i}"));
        write_svc_artifact(&dir, &head, &stamp).unwrap();
        let fitted = Model::load(&dir).unwrap().predict(queries.view()).unwrap().probabilities.unwrap();
        let values = match k {
            2 => &mut probabilities[0],
            4 => &mut probabilities[1],
            _ => panic!("unexpected Platt oracle class count {k}"),
        };
        let oracle: Vec<Vec<Vec<f64>>> = (0..8)
            .map(|_| (0..400).map(|_| values.by_ref().take(k).collect()).collect())
            .collect();
        let reference = &oracle[0];
        assert_eq!(fitted.len(), reference.len());
        for row in &fitted {
            assert_eq!(row.len(), k);
            assert!(row.iter().all(|p| (0.0..=1.0).contains(p)));
            assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        }
        let distance = |rows: &[Vec<f64>]| {
            let top = |row: &[f64]| row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
            let mut disagreements = 0;
            let mut loss_delta = 0.0;
            let mut absolute = 0.0;
            for ((row, want), &label) in rows.iter().zip(reference).zip(&truth) {
                disagreements += usize::from(top(row) != top(want));
                loss_delta += want[label].ln() - row[label].ln();
                absolute += row.iter().zip(want).map(|(p, q)| (p - q).abs()).sum::<f64>();
            }
            let n = truth.len() as f64;
            [disagreements as f64 / n, (loss_delta / n).abs(), absolute / (n * k as f64)]
        };
        let got = distance(&fitted);
        let spread = oracle[1..]
            .iter()
            .map(|rows| distance(rows))
            .fold([0.0_f64; 3], |a, b| std::array::from_fn(|metric| a[metric].max(b[metric])));
        eprintln!(
            "classes={k} noise={} [top-1 disagreement, log-loss delta, probability MAE] Rust={got:?} sklearn spread={spread:?}",
            case["noise"]
        );
        // Allow the shuffled folds to move a few examples across the top-1 boundary.
        // Bound every metric by both an absolute budget and sklearn's own seed spread.
        for (metric, (&delta, spread)) in got.iter().zip(spread).enumerate() {
            assert!(
                delta <= 0.03 && delta <= 3.0 * spread + 0.0025,
                "metric {metric}: Rust={got:?}, sklearn={spread:?}"
            );
        }

        let repeat = root.join(format!("repeat-{i}"));
        write_svc_artifact(&repeat, &trainer.fit(&sample, 0).unwrap(), &stamp).unwrap();
        let read_head = |path: &std::path::Path| std::fs::read(path.join("head.safetensors")).unwrap();
        let exported = read_head(&dir);
        assert_eq!(exported, read_head(&repeat));
        for name in ["manifest.json", "features.safetensors"] {
            assert_eq!(std::fs::read(dir.join(name)).unwrap(), std::fs::read(repeat.join(name)).unwrap());
        }
        let tensors = safetensors::SafeTensors::deserialize(&exported).unwrap();
        for name in ["prob_a", "prob_b"] {
            let tensor = tensors.tensor(name).unwrap();
            assert_eq!(tensor.dtype(), safetensors::Dtype::F32);
            assert_eq!(tensor.shape(), &[k * (k - 1) / 2]);
        }
        let bare = root.join(format!("bare-{i}"));
        let uncalibrated = SvcTrainer {
            probability: false,
            ..trainer
        }
        .fit(&sample, 0)
        .unwrap();
        assert_eq!(head.dual, uncalibrated.dual);
        assert_eq!(head.intercept, uncalibrated.intercept);
        write_svc_artifact(&bare, &uncalibrated, &stamp).unwrap();
        let bytes = read_head(&bare);
        let tensors = safetensors::SafeTensors::deserialize(&bytes).unwrap();
        assert!(tensors.tensor("prob_a").is_err() && tensors.tensor("prob_b").is_err());
        assert!(Model::load(&bare).unwrap().predict(queries.view()).unwrap().probabilities.is_none());
    }
    assert_eq!(inputs.len(), 0);
    assert!(probabilities.iter().all(|values| values.len() == 0));
    std::fs::remove_dir_all(root).unwrap();
}
