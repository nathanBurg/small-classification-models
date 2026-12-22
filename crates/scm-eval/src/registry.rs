//! Contract-backed metric lookup and semantic validation.

mod cross_references;

use scm_core::{MetricDef, MetricsRegistry, SystemMetricDef, TaskType};
use serde_json::Value;
use std::collections::HashSet;
use std::path::{Path, PathBuf};

pub use cross_references::check_metrics_cross_references;
use cross_references::{check, repr};

const DEFAULT_JSON: &str = include_str!("../../../contracts/metrics.json");
const OVERRIDE: &str = "SCM_METRICS_PATH";

/// Registry diagnostics. For Python KeyError, this matches str(exc.args[0]),
/// omitting the extra repr quoting of str(exc).
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
#[error("{0}")]
pub struct RegistryError(String);

/// A concrete task or system metric borrowed from the contract.
#[derive(Debug, Clone, Copy)]
pub enum MetricEntry<'a> {
    Task(&'a MetricDef),
    System(&'a SystemMetricDef),
}

/// A typed metric registry and its source path.
#[derive(Debug, Clone)]
pub struct MetricRegistry {
    document: MetricsRegistry,
    path: PathBuf,
}

impl MetricRegistry {
    /// Construct from a typed document, rejecting duplicate concrete names.
    /// Use [load_metric_registry] to also validate raw cross-references.
    pub fn new(document: MetricsRegistry, path: PathBuf) -> Result<Self, RegistryError> {
        let mut names = HashSet::new();
        if document
            .metrics
            .iter()
            .map(|row| &row.name)
            .chain(document.system_metrics.iter().map(|row| &row.name))
            .any(|name| !names.insert(name))
        {
            return Err(RegistryError("metrics.json contains a duplicate metric name".into()));
        }
        Ok(Self { document, path })
    }

    /// The typed contract, including its version and alias targets.
    pub fn document(&self) -> &MetricsRegistry {
        &self.document
    }

    /// The registry source (a diagnostic path for the embedded default).
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Look up a concrete task or system metric.
    pub fn get(&self, name: &str) -> Result<MetricEntry<'_>, RegistryError> {
        if let Some(metric) = self.document.metrics.iter().find(|metric| metric.name == name) {
            return Ok(MetricEntry::Task(metric));
        }
        self.document
            .system_metrics
            .iter()
            .find(|metric| metric.name == name)
            .map(MetricEntry::System)
            .ok_or_else(|| RegistryError(format!("unknown metric {}; not in contracts/metrics.json", repr(name))))
    }

    /// List task metrics in contract order, optionally filtering by task name.
    pub fn names(&self, task: Option<&str>) -> Result<Vec<&str>, RegistryError> {
        let task = task.map(parse_task).transpose()?;
        Ok(self
            .document
            .metrics
            .iter()
            .filter(|metric| task.is_none_or(|task| metric.tasks.contains(&task)))
            .map(|metric| metric.name.as_str())
            .collect())
    }

    /// Require each input to be a concrete metric, in input order.
    pub fn require_known(&self, names: &[&str]) -> Result<(), RegistryError> {
        names.iter().try_for_each(|name| self.get(name).map(|_| ()))
    }

    /// Return immediate alias targets in contract order, or the concrete name.
    pub fn resolve(&self, name: &str) -> Result<Vec<&str>, RegistryError> {
        if let Some(targets) = self.document.optimize_for_aliases.get(name) {
            return Ok(targets.iter().map(String::as_str).collect());
        }
        let name = match self.get(name)? {
            MetricEntry::Task(metric) => &metric.name,
            MetricEntry::System(metric) => &metric.name,
        };
        Ok(vec![name])
    }

    /// Require the input to resolve to exactly one target.
    pub fn canonical(&self, name: &str) -> Result<&str, RegistryError> {
        let targets = self.resolve(name)?;
        match targets.as_slice() {
            [target] => Ok(target),
            _ => Err(RegistryError(format!(
                "{} names {} metrics, not a single metric",
                repr(name),
                targets.len()
            ))),
        }
    }

    /// Return the contract's default primary metric for a task.
    pub fn default_primary(&self, task: &str) -> Result<&str, RegistryError> {
        let primary = &self.document.default_primary;
        Ok(match parse_task(task)? {
            TaskType::Classification => &primary.classification,
            TaskType::Multilabel => primary
                .multilabel
                .as_deref()
                .ok_or_else(|| RegistryError("missing multilabel primary metric".into()))?,
            TaskType::Regression => &primary.regression,
            TaskType::Reranking => &primary.reranking,
            TaskType::RelevanceScoring => &primary.relevance_scoring,
            TaskType::QualityScoring => &primary.quality_scoring,
            TaskType::AnomalyDetection => &primary.anomaly_detection,
            TaskType::Similarity => &primary.similarity,
            TaskType::Segmentation => {
                return Err(RegistryError("segmentation is not implemented yet".into()));
            }
        })
    }
}

fn parse_task(task: &str) -> Result<TaskType, RegistryError> {
    serde_json::from_value(Value::String(task.into())).map_err(|_| RegistryError(format!("unknown task {}", repr(task))))
}

/// Return the override path, or the source path of the embedded registry.
pub fn default_metrics_path() -> Result<PathBuf, RegistryError> {
    Ok(metrics_override()?.unwrap_or_else(default_path))
}

fn default_path() -> PathBuf {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    manifest
        .parent()
        .and_then(Path::parent)
        .expect("crate is in crates/")
        .join("contracts/metrics.json")
}

fn metrics_override() -> Result<Option<PathBuf>, RegistryError> {
    let Some(path) = std::env::var_os(OVERRIDE).filter(|path| !path.is_empty()) else {
        return Ok(None);
    };
    // Match pathlib's normalization of redundant separators and dot components.
    let path: PathBuf = Path::new(&path).components().collect();
    let path = match path.strip_prefix("./") {
        Ok(relative) if !relative.as_os_str().is_empty() => relative.to_path_buf(),
        _ => path,
    };
    if !path.is_file() {
        return Err(RegistryError(format!("{OVERRIDE} is not a file: {}", path.display())));
    }
    Ok(Some(path))
}

/// Load an explicit path, then the environment override if present, otherwise
/// the embedded contract. The explicit path takes precedence over the override.
pub fn load_metric_registry(path: Option<&Path>) -> Result<MetricRegistry, RegistryError> {
    let override_path = if path.is_none() { metrics_override()? } else { None };
    if let Some(path) = path.or(override_path.as_deref()) {
        let path = path
            .canonicalize()
            .map_err(|error| RegistryError(format!("{}: {error}", path.display())))?;
        let source = std::fs::read_to_string(&path).map_err(|error| RegistryError(format!("{}: {error}", path.display())))?;
        load(&source, path, override_path.is_some())
    } else {
        load(DEFAULT_JSON, default_path(), false)
    }
}

fn load(source: &str, path: PathBuf, from_override: bool) -> Result<MetricRegistry, RegistryError> {
    let invalid = |error: serde_json::Error| {
        let origin = if from_override { " (SCM_METRICS_PATH)" } else { "" };
        RegistryError(format!("invalid metrics registry {}{origin}: {error}", path.display()))
    };
    let raw: Value = serde_json::from_str(source).map_err(invalid)?;
    let document = serde_json::from_value(raw.clone()).map_err(invalid)?;
    let errors = check(&raw, source);
    if !errors.is_empty() {
        return Err(RegistryError(format!("metrics.json is inconsistent: {}", errors.join("; "))));
    }
    MetricRegistry::new(document, path)
}
