#[path = "../examples/validate.rs"]
#[allow(dead_code)]
mod validate;

use std::{fs, path::Path};
use validate::{Row, compare, run};

const REPO: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");

fn invoke(args: &[&str], baselines: &Path) -> (Vec<Row>, u8) {
    let args: Vec<_> = args.iter().map(ToString::to_string).collect();
    run(&args, baselines, Path::new(REPO)).unwrap()
}

fn real(args: &[&str]) -> (Vec<Row>, u8) {
    invoke(args, &Path::new(REPO).join("benchmarks/results"))
}

#[test]
fn default_skips() {
    let (rows, code) = real(&[]);
    assert_eq!(code, 0);
    for row in &rows {
        assert_eq!((row.status, row.delta), ("skip", None));
    }
    assert_eq!(rows.len(), 17);
    for row in &rows[..2] {
        assert_eq!(row.reason, "no local dataset");
    }
    for row in &rows[2..4] {
        assert_eq!(row.reason, "no local embedding matrix");
    }
    assert_eq!(rows[16].reason, "no frozen embedding cache");
    for row in &rows[4..16] {
        assert_eq!(row.reason, "no frozen baseline");
    }
    for config in ["text/sst2", "reranking/scifact", "reranking/askubuntu"] {
        assert!(rows.iter().any(|row| row.config_id == config));
    }
}

#[test]
fn input_skips() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().to_str().unwrap();
    let matrix = tmp.path().join("matrix.npy");
    fs::write(&matrix, "").unwrap();
    fs::write(tmp.path().join("data.csv"), "").unwrap();
    let matrix = matrix.to_str().unwrap();
    let flags = ["--tabular-adult", root, "--root", root];
    let args = [&["--eurosat-embeddings", matrix][..], &flags].concat();
    let (rows, code) = real(&args);
    assert_eq!(code, 0);
    assert_eq!(rows[0].reason, "no Rust CLI (--scm)");
    assert_eq!(rows[2].reason, "no local dataset");
    assert_eq!(rows.last().unwrap().reason, "no frozen embedding cache");
}

#[test]
fn boundary_roundoff() {
    for (actual, status) in [(0.79, "pass"), (0.78999999999, "fail")] {
        let row = compare("adult", "accuracy", 0.8, Some(actual), 0.01);
        assert_eq!(row.status, status);
    }
}

#[test]
fn missing_score_fails() {
    for actual in [None, Some(f64::NAN), Some(f64::INFINITY)] {
        let row = compare("adult", "accuracy", 0.8, actual, 0.01);
        assert_eq!(row.status, "fail", "{actual:?}");
        assert_eq!(row.reason, "missing finite five-fold CV score");
        assert_eq!(row.delta, None);
    }
}

#[cfg(unix)]
mod sweeps {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/validate");

    fn fake(root: &Path, mode: &str, winner: &str, score: f64) -> String {
        fake_with(root, mode, winner, score, "")
    }

    fn fake_with(root: &Path, mode: &str, winner: &str, score: f64, extra: &str) -> String {
        let env = format!(
            "export FAKE_MODE='{mode}' FAKE_WINNER='{winner}' FAKE_SCORE='{score}' {extra}"
        );
        let script = include_str!("fixtures/validate/scm.sh");
        let launcher = root.join("scm");
        fs::write(&launcher, script.replacen('\n', &format!("\n{env}\n"), 1)).unwrap();
        fs::set_permissions(&launcher, fs::Permissions::from_mode(0o755)).unwrap();
        launcher.to_str().unwrap().into()
    }

    fn mini(root: &Path) -> std::path::PathBuf {
        let baselines = root.join("baselines");
        fs::create_dir(&baselines).unwrap();
        let names = "tabular_adult california_housing g6_oxford_pets eurosat flowers102";
        for name in names.split_whitespace() {
            let fixtures = Path::new(FIXTURES).join(name);
            let real = Path::new(REPO).join("benchmarks/results").join(name);
            let source = if fixtures.is_dir() { fixtures } else { real };
            std::os::unix::fs::symlink(source, baselines.join(name)).unwrap();
        }
        baselines
    }

    #[test]
    fn g10_bands() {
        for (name, metric, expected, delta, status) in [
            ("--tabular-adult", "accuracy", 0.8, -0.01, "pass"),
            ("--tabular-adult", "accuracy", 0.8, 0.02, "fail"),
            ("--california-housing", "rmse", 2.0, 0.01999, "pass"),
            ("--california-housing", "rmse", 2.0, 0.02001, "fail"),
        ] {
            let tmp = tempfile::tempdir().unwrap();
            fs::write(tmp.path().join("data.csv"), "").unwrap();
            let root = tmp.path();
            let scm = fake(root, metric, "ridge", expected + delta);
            let (rows, code) = invoke(&["--scm", &scm, name, root.to_str().unwrap()], &mini(root));
            let row = &rows[usize::from(metric == "rmse")];
            assert_eq!(row.status, status, "{row:?}");
            assert_eq!(code, u8::from(status == "fail"));
            assert!((row.delta.unwrap() - delta).abs() < 1e-12);
        }
    }

    fn g10_row(metric: &str, name: &str, scm: impl Fn(&Path) -> String) -> (Row, u8) {
        let tmp = tempfile::tempdir().unwrap();
        fs::write(tmp.path().join("data.csv"), "").unwrap();
        let root = tmp.path();
        let scm = scm(root);
        let (rows, code) = invoke(&["--scm", &scm, name, root.to_str().unwrap()], &mini(root));
        (
            rows.into_iter().nth(usize::from(metric == "rmse")).unwrap(),
            code,
        )
    }

    #[test]
    fn rmse_takes_the_lowest_complete_score() {
        // min 2.01 is inside the 1% band; max 2.5 would fail it.
        let (row, code) = g10_row("rmse", "--california-housing", |root| {
            fake_with(root, "rmse", "ridge", 2.01, "FAKE_SECOND='2.5'")
        });
        assert_eq!((row.status, code), ("pass", 0), "{row:?}");
        assert!((row.delta.unwrap() - 0.01).abs() < 1e-12);
    }

    #[test]
    fn failed_and_partial_fold_trials_are_ignored() {
        // The better score sits on a failed trial and on a 4-fold trial.
        for (metric, name, expected, ignored) in [
            ("accuracy", "--tabular-adult", 0.8, 0.99),
            ("rmse", "--california-housing", 2.0, 0.1),
        ] {
            let (row, code) = g10_row(metric, name, |root| {
                let extra = format!("FAKE_IGNORED='{ignored}'");
                fake_with(root, metric, "ridge", expected, &extra)
            });
            assert_eq!((row.status, code), ("pass", 0), "{row:?}");
            assert!(row.delta.unwrap().abs() < 1e-12, "{row:?}");
        }
    }

    #[test]
    fn g6_winner_and_spread() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        fs::create_dir_all(root.join("dataset/splits")).unwrap();
        fs::create_dir_all(root.join("embeddings/fingerprint")).unwrap();
        let spec =
            r#"{"name":"dinov2-small","pooling":"pooler","onnx":{"repo":"legacy","sha256":"x"}}"#;
        fs::write(root.join("embeddings/fingerprint/spec.json"), spec).unwrap();
        let manifest = r#"{"splits":{"cv":{"k":5,"seed":0}}}"#;
        fs::write(root.join("dataset/splits/splits.json"), manifest).unwrap();
        for name in ["items.parquet", "dataset.json"] {
            fs::write(root.join("dataset").join(name), "").unwrap();
        }
        let baselines = mini(root);
        for (winner, status) in [("svc", "pass"), ("rf", "fail")] {
            let scm = fake(root, "g6", winner, 0.85);
            let args = ["--scm", &scm, "--g6-root", root.to_str().unwrap()];
            let (rows, code) = invoke(&args, &baselines);
            assert_eq!(code, u8::from(status == "fail"));
            let rows = &rows[16..];
            assert_eq!(rows.len(), 3, "{rows:?}");
            assert!(rows[0].config_id.ends_with("/svc"));
            assert_eq!(rows[1].status, "pass");
            assert_eq!(rows[1].reason, "limit 0.060000");
            assert_eq!(rows[2].status, status);
            let reason = format!("Rust winner {winner}, expected svc");
            assert_eq!(rows[2].reason, reason);
        }
        let original = fs::read_to_string(root.join("embeddings/fingerprint/spec.json")).unwrap();
        assert_eq!(original, spec);
    }
}
