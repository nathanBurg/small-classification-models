use std::time::Instant;

use scm_core::{MetricDirection, MetricsRegistry, Result, TrialResult};
use serde_json::json;

use crate::{Dataset, Head, Task, predict_continuous, predict_head, transform_rows};

/// An objective alias or ordered mapping, before expansion against a task.
pub enum ObjectiveSpec {
    Preset(String),
    Weights(Vec<(String, f64)>),
}

const OBJECTIVE_PRESETS: &str = "accuracy, latency, size, resources, balanced, log_loss, roc_auc, ece";

/// Probability metrics are also concrete names. A JSON weight keeps the sign the
/// caller wrote. The bare preset applies the registry direction instead.
fn probability_axis(name: &str) -> Option<&'static str> {
    match name {
        "log_loss" => Some("log_loss"),
        "roc_auc" => Some("roc_auc"),
        "ece" => Some("ece"),
        _ => None,
    }
}

fn presets<'a>(name: &str, primary: &'a str) -> Option<Vec<&'a str>> {
    if let Some(axis) = probability_axis(name) {
        return Some(vec![axis]);
    }
    // Rust sweep uses one fixed embedding table for all trials.
    Some(match name {
        "accuracy" => vec![primary],
        "micro_f1" if primary == "micro_f1" => vec!["micro_f1"],
        "macro_f1" if primary == "micro_f1" => vec!["macro_f1"],
        "subset_accuracy" if primary == "micro_f1" => vec!["subset_accuracy"],
        "latency" => vec!["head_ms_p50"],
        "size" => vec!["head_bytes"],
        "resources" => vec!["peak_rss_mb"],
        "balanced" => {
            let mut axes = vec![primary];
            axes.extend(["head_ms_p50", "head_bytes"].into_iter().filter(|&axis| axis != primary));
            axes
        }
        _ => return None,
    })
}

pub(crate) fn resolve(spec: &ObjectiveSpec, primary: &str) -> Result<Vec<(String, f64)>> {
    let registry: MetricsRegistry = serde_json::from_str(include_str!("../../../contracts/metrics.json"))?;
    let direction = |name: &str| {
        let found = registry
            .metrics
            .iter()
            .map(|metric| (&metric.name, &metric.direction))
            .chain(registry.system_metrics.iter().map(|metric| (&metric.name, &metric.direction)))
            .find(|(metric, _)| *metric == name);
        if matches!(found, Some((_, MetricDirection::Minimize))) { -1.0 } else { 1.0 }
    };
    let mut weights = Vec::<(String, f64)>::new();
    let mut add = |name: &str, weight: f64| {
        if let Some((_, slot)) = weights.iter_mut().find(|(metric, _)| metric == name) {
            *slot += weight;
        } else {
            weights.push((name.to_string(), weight));
        }
    };
    let natural = |name: &str| presets(name, primary);
    match spec {
        ObjectiveSpec::Preset(name) => {
            let axes = natural(name).ok_or_else(|| {
                // Match Python repr's default single-quoted spelling for ordinary names.
                let quoted = if name.contains('\'') {
                    format!("{name:?}")
                } else {
                    format!("'{}'", name.escape_debug().to_string().replace("\\\"", "\""))
                };
                crate::invalid(&format!("unknown objective preset {quoted}; expected one of {OBJECTIVE_PRESETS}"))
            })?;
            for axis in axes {
                add(axis, direction(axis));
            }
        }
        ObjectiveSpec::Weights(mapping) => {
            for (name, weight) in mapping.iter().filter(|(_, weight)| *weight != 0.0) {
                if !weight.is_finite() {
                    return Err(crate::invalid("objective weight must be finite"));
                }
                if probability_axis(name).is_some() {
                    add(name, *weight);
                } else if let Some(axes) = natural(name) {
                    for axis in axes {
                        add(axis, weight * direction(axis));
                    }
                } else if let Some(axes) = registry.optimize_for_aliases.get(name).filter(|axes| axes.as_slice() != [name.as_str()]) {
                    for axis in axes {
                        add(axis, weight * direction(axis));
                    }
                } else {
                    add(name, *weight);
                }
            }
        }
    }
    weights.retain(|(_, weight)| *weight != 0.0);
    if weights.is_empty() {
        return Err(crate::invalid("objectives must name at least one non-zero weight"));
    }
    if weights.iter().any(|(_, weight)| !weight.is_finite()) {
        return Err(crate::invalid("objective weight must be finite"));
    }
    Ok(weights)
}

pub(crate) fn probe(trial: &mut TrialResult, head: &Head, data: &Dataset, row: usize, features: Option<&scm_models::Pipeline>, task: Task) -> Result<()> {
    let (sample, width) = transform_rows(data, &[row], features)?;
    let predict = || -> Result<()> {
        if task == Task::Multilabel {
            std::hint::black_box(crate::multilabel::probabilities(head, &sample, width)?);
        } else if task == Task::Classification {
            std::hint::black_box(predict_head(head, &sample, 1, width)?);
        } else {
            std::hint::black_box(predict_continuous(head, &sample, 1, width)?);
        }
        Ok(())
    };
    for _ in 0..20 {
        predict()?;
    }
    let mut timings = [0.0; 200];
    for elapsed in &mut timings {
        let started = Instant::now();
        predict()?;
        *elapsed = started.elapsed().as_secs_f64() * 1000.0;
    }
    timings.sort_by(f64::total_cmp);
    let percentile = |low: usize, high: usize, fraction: f64| timings[low] + (timings[high] - timings[low]) * fraction;
    trial.head_ms_p50 = Some(percentile(99, 100, 0.5));
    trial.head_ms_p95 = Some(percentile(189, 190, 0.05));
    trial.head_bytes = Some(probe_size(head, width)?);
    trial.peak_rss_mb = peak_rss_mb();
    Ok(())
}

fn probe_size(head: &Head, width: usize) -> Result<u64> {
    // Ws4HeadProbe packs native tensor bytes into U8 arrays.
    let mut meta = serde_json::Map::new();
    let mut tensors = serde_json::Map::new();
    let mut offset = 0;
    let mut add = |name: &str, dtype: &str, size: usize, shape: &[usize]| {
        let bytes = size * shape.iter().product::<usize>();
        let dtype = if size == 1 {
            dtype.to_string()
        } else {
            format!("{}{dtype}", if cfg!(target_endian = "little") { '<' } else { '>' })
        };
        meta.insert(format!("dtype.{name}"), json!(dtype));
        meta.insert(format!("shape.{name}"), json!(shape.iter().map(usize::to_string).collect::<Vec<_>>().join(",")));
        tensors.insert(name.into(), json!({"dtype": "U8", "shape": [bytes], "data_offsets": [offset, offset + bytes]}));
        offset += bytes;
    };
    match head {
        Head::Linear(head) => {
            add("coef", "f4", 4, &[head.intercept.len(), width]);
            add("intercept", "f4", 4, &[head.intercept.len()]);
        }
        Head::Svc(head) => {
            add("dual_coef", "f4", 4, &[head.classes.len().saturating_sub(1), head.support_index.len()]);
            add("intercept", "f4", 4, &[head.intercept.len()]);
            add("n_support", "i4", 4, &[head.n_support.len()]);
            add("support_vectors", "f4", 4, &[head.support_index.len(), width]);
            if let (Some(a), Some(b)) = (&head.prob_a, &head.prob_b) {
                add("prob_a", "f4", 4, &[a.len()]);
                add("prob_b", "f4", 4, &[b.len()]);
            }
        }
        Head::Svr(head) => {
            add("dual_coef", "f4", 4, &[1, head.support_index.len()]);
            add("intercept", "f4", 4, &[1]);
            add("n_support", "i4", 4, &[1]);
            add("support_vectors", "f4", 4, &[head.support_index.len(), width]);
        }
        Head::Knn(head) => {
            add("reference", "f8", 8, &[head.n_train, width]);
            add("targets", "i4", 4, &[head.n_train]);
        }
        Head::Mlp(head) => {
            let mut inputs = width;
            for (i, outputs) in head.layer_widths().enumerate() {
                add(&format!("layers.{i}.weight"), "f8", 8, &[outputs, inputs]);
                add(&format!("layers.{i}.bias"), "f8", 8, &[outputs]);
                inputs = outputs;
            }
        }
        Head::Gbdt(head, _) => {
            let (nodes, values, offsets) = head.tensor_dimensions();
            add("left", "i4", 4, &[nodes]);
            add("right", "i4", 4, &[nodes]);
            add("feature", "i4", 4, &[nodes]);
            add("threshold", "f8", 8, &[nodes]);
            add("value", "f8", 8, &[nodes, values]);
            add("init", "f8", 8, &[values]);
            add("tree_offsets", "i4", 4, &[offsets]);
        }
        Head::Rf(head) => {
            let (nodes, values, offsets) = head.tensor_dimensions();
            add("feature", "i4", 4, &[nodes]);
            add("left", "i4", 4, &[nodes]);
            add("right", "i4", 4, &[nodes]);
            add("threshold", "f8", 8, &[nodes]);
            add("tree_offsets", "i4", 4, &[offsets]);
            add("value", "f8", 8, &[nodes, values]);
        }
        Head::Prototype(head) => {
            add("centroids", "f4", 4, &[head.classes.len(), width]);
            add("class_prior", "f4", 4, &[head.class_prior.len()]);
            add("present", "|u1", 1, &[head.present.len()]);
            add("within_class_std_dev", "f4", 4, &[head.std.len()]);
        }
    }
    tensors.insert("__metadata__".into(), json!(meta));
    let padded = serde_json::to_vec(&tensors)?.len().next_multiple_of(8);
    Ok((8 + padded + offset) as u64)
}

fn peak_rss_mb() -> Option<f64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let kib = status.lines().find_map(|line| line.strip_prefix("VmHWM:"))?.split_whitespace().next()?.parse::<f64>().ok()?;
    Some(kib / 1024.0)
}

// serde_json's map representation sorts keys. Keep the input axis order so
// reading the summary reproduces the same weighted floating-point additions.
pub(crate) fn summary_json(summary: &crate::SweepSummary, weights: &[(String, f64)]) -> Result<String> {
    let mut fields = serde_json::to_value(summary)?;
    if let Some(object) = fields.as_object_mut() {
        object.remove("objectives");
    }
    let mut text = serde_json::to_string_pretty(&fields)?;
    text.truncate(text.strip_suffix("\n}").ok_or_else(|| crate::invalid("expected sweep summary object"))?.len());
    text.push_str(",\n  \"objectives\": {");
    for (index, (name, weight)) in weights.iter().enumerate() {
        if index != 0 {
            text.push(',');
        }
        text.push_str(&format!("\n    {}: {}", serde_json::to_string(name)?, serde_json::to_string(weight)?));
    }
    text.push_str("\n  }\n}");
    Ok(text)
}

/// Return a finite objective value, preferring CV metrics over trial fields.
pub fn metric_value(trial: &TrialResult, name: &str) -> Option<f64> {
    if let Some(value) = trial.cv_metrics.as_ref().and_then(|metrics| metrics.get(name)).copied() {
        return Some(value).filter(|value| value.is_finite());
    }
    let field = match name {
        "head_bytes" => trial.head_bytes.map(|value| value as f64),
        "artifact_bytes" => trial.artifact_bytes.map(|value| value as f64),
        "head_ms_p50" => trial.head_ms_p50,
        "head_ms_p95" => trial.head_ms_p95,
        "encoder_ms_p50" => trial.encoder_ms_p50,
        "encoder_ms_p95" => trial.encoder_ms_p95,
        "peak_rss_mb" => trial.peak_rss_mb,
        "fit_seconds" => trial.fit_seconds,
        _ => None,
    };
    field.filter(|value| value.is_finite())
}

#[cfg(test)]
mod tests {
    use super::{ObjectiveSpec, resolve};

    #[test]
    fn probability_presets_follow_registry_direction() {
        let primary = "macro_f1";
        assert_eq!(resolve(&ObjectiveSpec::Preset("log_loss".into()), primary).unwrap(), vec![("log_loss".into(), -1.0)]);
        assert_eq!(resolve(&ObjectiveSpec::Preset("ece".into()), primary).unwrap(), vec![("ece".into(), -1.0)]);
        assert_eq!(resolve(&ObjectiveSpec::Preset("roc_auc".into()), primary).unwrap(), vec![("roc_auc".into(), 1.0)]);
        assert_eq!(resolve(&ObjectiveSpec::Preset("accuracy".into()), primary).unwrap(), vec![("macro_f1".into(), 1.0)]);
    }

    #[test]
    fn json_probability_weights_keep_the_written_sign() {
        let weights = vec![("log_loss".into(), -1.0)];
        assert_eq!(resolve(&ObjectiveSpec::Weights(weights), "accuracy").unwrap(), vec![("log_loss".into(), -1.0)]);
        let weights = vec![("log_loss".into(), 1.0)];
        assert_eq!(resolve(&ObjectiveSpec::Weights(weights), "accuracy").unwrap(), vec![("log_loss".into(), 1.0)]);
    }

    #[test]
    fn unknown_preset_names_the_probability_objectives() {
        let err = resolve(&ObjectiveSpec::Preset("bogus".into()), "accuracy").unwrap_err().to_string();
        assert!(err.contains("log_loss, roc_auc, ece"), "{err}");
    }
}
