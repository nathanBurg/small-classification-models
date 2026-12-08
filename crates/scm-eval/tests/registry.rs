use scm_eval::registry::{
    MetricEntry, MetricRegistry, RegistryError, check_metrics_cross_references, default_metrics_path, load_metric_registry,
};
use serde_json::{Value, json};
use std::path::Path;
use std::process::Command;

const CONTRACT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../contracts/metrics.json");

fn outcome<T: Into<Value>>(result: Result<T, RegistryError>) -> Value {
    match result {
        Ok(value) => value.into(),
        Err(error) => json!({"error": error.to_string()}),
    }
}

#[test]
fn python_registry_parity() {
    let fixture: Value = serde_json::from_str(include_str!("fixtures/registry.json")).unwrap();
    let registry = load_metric_registry(Some(Path::new(CONTRACT))).unwrap();
    assert_eq!(outcome(registry.names(None)), fixture["names"][0]);
    for row in fixture["entries"].as_array().unwrap() {
        let name = row[0].as_str().unwrap();
        let kind = registry.get(name).map(|entry| match entry {
            MetricEntry::Task(metric) => {
                assert_eq!(metric.name, name);
                "task"
            }
            MetricEntry::System(metric) => {
                assert_eq!(metric.name, name);
                "system"
            }
        });
        assert_eq!(outcome(kind), row[1], "get {name:?}");
        assert_eq!(outcome(registry.resolve(name)), row[2], "resolve {name:?}");
        assert_eq!(outcome(registry.canonical(name)), row[3], "canonical {name:?}");
    }
    for row in fixture["tasks"].as_array().unwrap() {
        let task = row[0].as_str().unwrap();
        assert_eq!(outcome(registry.names(Some(task))), row[1], "names {task:?}");
        assert_eq!(outcome(registry.default_primary(task)), row[2], "default_primary {task:?}");
    }
    for row in fixture["require_known"].as_array().unwrap() {
        let names: Vec<_> = row[0].as_array().unwrap().iter().map(|name| name.as_str().unwrap()).collect();
        assert_eq!(outcome(registry.require_known(&names).map(|()| Value::Null)), row[1], "{names:?}");
    }
    for row in fixture["cross_references"].as_array().unwrap() {
        let errors = check_metrics_cross_references(row[1].as_str().unwrap()).unwrap();
        assert_eq!(json!(errors), row[2], "{}", row[0]);
    }
    let mut document = registry.document().clone();
    document.metrics.push(document.metrics[0].clone());
    let error = MetricRegistry::new(document, registry.path().into()).unwrap_err();
    assert_eq!(error.to_string(), "metrics.json contains a duplicate metric name");
}

#[test]
fn metrics_path_override() {
    let dir = std::env::temp_dir().join(format!("scm-metric-registry-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let invalid = dir.join("invalid.json");
    std::fs::write(&invalid, "{oops").unwrap();
    let inconsistent = dir.join("inconsistent.json");
    let source = include_str!("../../../contracts/metrics.json").replace(r#""similarity": "spearman""#, r#""similarity": "accuracy""#);
    std::fs::write(&inconsistent, source).unwrap();
    for (case, path) in [
        ("empty", Path::new("")),
        ("missing", &dir.join("missing.json")),
        ("directory", &dir),
        ("invalid", &invalid),
        ("inconsistent", &inconsistent),
        ("valid", Path::new(CONTRACT)),
    ] {
        let output = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "override_child", "--nocapture"])
            .env("SCM_TEST_REGISTRY_OVERRIDE", case)
            .env("SCM_METRICS_PATH", path)
            .output()
            .unwrap();
        assert!(output.status.success(), "{case}: {}", String::from_utf8_lossy(&output.stderr));
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn override_child() {
    let Ok(case) = std::env::var("SCM_TEST_REGISTRY_OVERRIDE") else {
        return;
    };
    let path = std::path::PathBuf::from(std::env::var_os("SCM_METRICS_PATH").unwrap());
    assert!(load_metric_registry(Some(Path::new(CONTRACT))).is_ok());
    match case.as_str() {
        "empty" | "valid" => {
            let registry = load_metric_registry(None).unwrap();
            let expected = default_metrics_path().unwrap();
            if case == "valid" {
                assert_eq!(expected, path);
            }
            assert_eq!(expected.canonicalize().unwrap(), Path::new(CONTRACT).canonicalize().unwrap());
            assert_eq!(registry.path().canonicalize().unwrap(), expected.canonicalize().unwrap());
            assert_eq!(registry.default_primary("similarity").unwrap(), "spearman");
        }
        "missing" | "directory" => {
            let expected = format!("SCM_METRICS_PATH is not a file: {}", path.display());
            assert_eq!(default_metrics_path().unwrap_err().to_string(), expected);
            assert_eq!(load_metric_registry(None).unwrap_err().to_string(), expected);
        }
        "invalid" => {
            assert_eq!(default_metrics_path().unwrap(), path);
            let path = path.canonicalize().unwrap();
            for (explicit, suffix) in [(None, " (SCM_METRICS_PATH)"), (Some(path.as_path()), "")] {
                let error = load_metric_registry(explicit).unwrap_err().to_string();
                assert!(
                    error.starts_with(&format!("invalid metrics registry {}{suffix}: ", path.display())),
                    "{error}"
                );
            }
        }
        "inconsistent" => assert_eq!(
            load_metric_registry(None).unwrap_err().to_string(),
            "metrics.json is inconsistent: default_primary similarity names 'accuracy' which is not valid for that task"
        ),
        _ => panic!("unexpected child case {case}"),
    }
}
