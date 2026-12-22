//! `scm leaderboard`, matching `python/scm/cli/__init__.py` `_leaderboard`
//! and `python/scm/sweep/leaderboard.py`.

use std::path::{Path, PathBuf};

use std::{cmp::Ordering, io::ErrorKind};

use scm_core::{CliError, SweepSummary, TaskType, TrialResult, TrialStatus};
use scm_sweep::metric_value as metric;
use serde::Deserialize;
use serde::de::{Deserializer, MapAccess, Visitor};
use serde::ser::{Serialize, SerializeMap, Serializer};
use serde_json::{Value, json};

pub fn run(sweep: &str, json_mode: bool) -> Result<(), CliError> {
    let loaded = load(Path::new(sweep))?;
    let mut board = rank(&loaded.summary, &loaded.weights, &loaded.trials)?;
    let sweep_dir = parent_or_dot(&loaded.sweep_json).display().to_string();
    let sweep_json = loaded.sweep_json.display().to_string();
    finish(
        &sweep_dir,
        &sweep_json,
        &loaded.weights,
        &mut board,
        loaded.task.as_ref(),
        json_mode,
    )
}

struct Loaded {
    sweep_json: PathBuf,
    summary: SweepSummary,
    weights: Vec<(String, f64)>,
    trials: Vec<TrialResult>,
    task: Option<(String, bool)>,
}

pub(crate) struct Board {
    pub dataset: String,
    pub best: String,
    pub primary: String,
    pub best_metrics: Vec<(String, f64)>,
    pub rows: Vec<Vec<(String, Value)>>,
}

fn load(sweep: &Path) -> Result<Loaded, CliError> {
    let sweep_json = if sweep.extension().is_some_and(|ext| ext == "json") {
        sweep.to_path_buf()
    } else {
        sweep.join("sweep.json")
    };
    if !sweep.exists() && !sweep_json.is_file() {
        return Err(
            CliError::new("NOT_FOUND", format!("Sweep not found: {}", sweep.display()))
                .with_hint("Pass the directory that contains sweep.json"),
        );
    }
    if !sweep_json.is_file() {
        return Err(CliError::new(
            "NOT_FOUND",
            format!("sweep.json not found in {}", sweep.display()),
        )
        .with_hint("Run 'scm train' and pass its sweep directory"));
    }
    load_file(sweep_json)
}

pub(crate) fn load_card_board(path: &Path) -> Result<Board, CliError> {
    if !path.is_file() {
        return Err(CliError::new(
            "NOT_FOUND",
            format!("Leaderboard not found: {}", path.display()),
        ));
    }
    let loaded = load_file(path.to_path_buf())?;
    rank(&loaded.summary, &loaded.weights, &loaded.trials)
}

fn load_file(sweep_json: PathBuf) -> Result<Loaded, CliError> {
    let text = std::fs::read_to_string(&sweep_json).map_err(read_error)?;
    let summary: SweepSummary =
        serde_json::from_str(&text).map_err(|err| invalid(err.to_string()))?;
    let head: Head = serde_json::from_str(&text).map_err(|err| invalid(err.to_string()))?;
    let weights = weights_of(head.objectives)?;
    let log_path = parent_or_dot(&sweep_json).join(&summary.trials_file);
    let trials = read_trials(&log_path)?;
    let task = recorded_task(&sweep_json);
    Ok(Loaded {
        sweep_json,
        summary,
        weights,
        trials,
        task,
    })
}

fn invalid(message: impl Into<String>) -> CliError {
    CliError::new("INVALID_INPUT", message)
}

fn read_error(err: std::io::Error) -> CliError {
    if err.kind() == ErrorKind::NotFound {
        CliError::new("NOT_FOUND", err.to_string())
            .with_hint("The sweep directory needs sweep.json and trials.jsonl")
    } else {
        invalid(err.to_string())
    }
}

fn parent_or_dot(path: &Path) -> PathBuf {
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
        _ => PathBuf::from("."),
    }
}

#[derive(Deserialize)]
struct Head {
    objectives: Ordered<f64>,
}

pub(crate) struct Ordered<T>(pub(crate) Vec<(String, T)>);

impl<'de, T: Deserialize<'de>> Deserialize<'de> for Ordered<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_map(OrdVisit(std::marker::PhantomData))
    }
}

struct OrdVisit<T>(std::marker::PhantomData<T>);

impl<'de, T: Deserialize<'de>> Visitor<'de> for OrdVisit<T> {
    type Value = Ordered<T>;

    fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
        formatter.write_str("JSON object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Ordered<T>, A::Error> {
        let mut pairs = Vec::new();
        while let Some((key, value)) = map.next_entry::<String, T>()? {
            if let Some((_, slot)) = pairs.iter_mut().find(|(name, _)| name == &key) {
                *slot = value;
            } else {
                pairs.push((key, value));
            }
        }
        Ok(Ordered(pairs))
    }
}

fn weights_of(ordered: Ordered<f64>) -> Result<Vec<(String, f64)>, CliError> {
    let mut weights = Vec::new();
    for (key, weight) in ordered.0 {
        if key.is_empty() {
            return Err(invalid("objective names must be non-empty strings"));
        }
        if !weight.is_finite() {
            return Err(invalid(format!("objective {key} weight must be numeric")));
        }
        if weight != 0.0 {
            weights.push((key, weight));
        }
    }
    if weights.is_empty() {
        return Err(invalid("objectives must name at least one non-zero weight"));
    }
    Ok(weights)
}

pub(crate) fn parse_objectives(input: &str) -> Result<scm_sweep::ObjectiveSpec, CliError> {
    use scm_sweep::ObjectiveSpec;
    if input.is_empty() {
        return Err(invalid("optimize_for preset must be non-empty"));
    }
    if !input.trim_start().starts_with('{') {
        return Ok(ObjectiveSpec::Preset(input.into()));
    }
    let ordered: Ordered<Value> = serde_json::from_str(input).map_err(|error| {
        if error.to_string().starts_with("number out of range") {
            invalid("objective weight must be finite")
        } else {
            invalid(format!("invalid --optimize-for: {error}"))
        }
    })?;
    let weights = ordered
        .0
        .into_iter()
        .map(|(name, value)| {
            if name.is_empty() {
                return Err(invalid("optimize_for names must be non-empty strings"));
            }
            let weight = value
                .as_f64()
                .ok_or_else(|| invalid("optimize_for weights must be numbers"))?;
            Ok((name, weight))
        })
        .collect::<Result<_, _>>()?;
    Ok(ObjectiveSpec::Weights(weights))
}

pub(crate) fn rank(
    summary: &SweepSummary,
    weights: &[(String, f64)],
    trials: &[TrialResult],
) -> Result<Board, CliError> {
    let primary = summary
        .task
        .primary_metric
        .clone()
        .filter(|name| !name.is_empty())
        .map_or_else(
            || default_primary(&summary.task.task_type).map(String::from),
            Ok,
        )?;
    let mut eligible = Vec::new();
    let mut rest = Vec::new();
    for trial in trials {
        let values: Vec<Option<f64>> = weights
            .iter()
            .map(|(name, _)| metric(trial, name))
            .collect();
        let item = Scored {
            trial,
            values,
            std: std_of(trial, &primary),
            score: 0.0,
            pareto: false,
        };
        if trial.status == TrialStatus::Ok && item.values.iter().all(Option::is_some) {
            eligible.push(item);
        } else {
            rest.push(item);
        }
    }
    if eligible.is_empty() {
        return Err(CliError::new(
            "INVALID_INPUT",
            "no ok trial has a finite value for every objective",
        ));
    }
    let signs: Vec<f64> = weights
        .iter()
        .map(|(_, weight)| if *weight > 0.0 { 1.0 } else { -1.0 })
        .collect();
    for (axis, (_, weight)) in weights.iter().enumerate() {
        let column: Vec<f64> = eligible
            .iter()
            .map(|item| item.values[axis].unwrap_or(0.0))
            .collect();
        let low = column.iter().copied().fold(f64::INFINITY, f64::min);
        let high = column.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let span = high - low;
        for (item, value) in eligible.iter_mut().zip(column) {
            let norm = if span == 0.0 {
                0.0
            } else {
                (value - low) / span
            };
            item.score += weight * norm;
        }
    }
    let by_segmentation_metric = summary.task.task_type == TaskType::Segmentation
        && matches!(weights, [(axis, weight)] if axis == &primary && *weight > 0.0);
    eligible.sort_by(|a, b| {
        if by_segmentation_metric {
            // Preserve grid order on ties, as in the sweeper's winning refit.
            return b.values[0]
                .partial_cmp(&a.values[0])
                .unwrap_or(Ordering::Equal);
        }
        b.score
            .partial_cmp(&a.score)
            .unwrap_or_else(|| b.score.total_cmp(&a.score))
            .then_with(|| a.std.partial_cmp(&b.std).unwrap_or(Ordering::Equal))
            .then(a.trial.trial_id.cmp(&b.trial.trial_id))
    });
    let points: Vec<Vec<f64>> = eligible
        .iter()
        .map(|item| {
            item.values
                .iter()
                .map(|value| value.unwrap_or(0.0))
                .collect()
        })
        .collect();
    for index in 0..eligible.len() {
        eligible[index].pareto = !points
            .iter()
            .enumerate()
            .any(|(other, row)| other != index && dominates(row, &points[index], &signs));
    }
    rest.sort_by(|a, b| {
        (a.trial.status != TrialStatus::Ok)
            .cmp(&(b.trial.status != TrialStatus::Ok))
            .then(a.trial.trial_id.cmp(&b.trial.trial_id))
    });
    let best = eligible[0].trial.trial_id.clone();
    let names: Vec<String> = weights.iter().map(|(name, _)| name.clone()).collect();
    let mut rows = Vec::new();
    for (index, item) in eligible.iter().enumerate() {
        rows.push(record(&names, item, Some(index + 1), &primary));
    }
    for item in &rest {
        rows.push(record(&names, item, None, &primary));
    }
    let best_metrics = names
        .iter()
        .zip(&eligible[0].values)
        .filter_map(|(name, value)| value.map(|value| (name.clone(), value)))
        .collect();
    Ok(Board {
        dataset: summary.dataset.name.clone(),
        best_metrics,
        best,
        primary,
        rows,
    })
}

struct Scored<'a> {
    trial: &'a TrialResult,
    values: Vec<Option<f64>>,
    std: f64,
    score: f64,
    pareto: bool,
}

fn record(
    names: &[String],
    item: &Scored<'_>,
    rank_at: Option<usize>,
    primary: &str,
) -> Vec<(String, Value)> {
    let mut row = Vec::new();
    for (name, value) in names.iter().zip(&item.values) {
        if let Some(value) = value {
            row.push((name.clone(), json!(value)));
        }
    }
    if let Some(value) = metric(item.trial, "boundary_f1") {
        row.push(("boundary_f1".into(), json!(value)));
    }
    row.push((
        "rank".into(),
        rank_at.map(|rank| json!(rank)).unwrap_or(Value::Null),
    ));
    row.push(("trial_id".into(), json!(item.trial.trial_id)));
    row.push((
        "status".into(),
        serde_json::to_value(&item.trial.status).unwrap_or(Value::Null),
    ));
    row.push((
        "score".into(),
        if rank_at.is_some() {
            json!(item.score)
        } else {
            Value::Null
        },
    ));
    row.push((
        "primary".into(),
        metric(item.trial, primary)
            .map(|value| json!(value))
            .unwrap_or(Value::Null),
    ));
    row.push((
        "primary_std".into(),
        if item.std.is_finite() {
            json!(item.std)
        } else {
            Value::Null
        },
    ));
    row.push(("pareto".into(), json!(item.pareto)));
    row.push((
        "family".into(),
        serde_json::to_value(&item.trial.config.family).unwrap_or(Value::Null),
    ));
    row
}

fn dominates(left: &[f64], right: &[f64], signs: &[f64]) -> bool {
    let mut better = false;
    for ((left, right), sign) in left.iter().zip(right).zip(signs) {
        let gap = (left - right) * sign;
        if gap < 0.0 {
            return false;
        }
        if gap > 0.0 {
            better = true;
        }
    }
    better
}

fn finite(value: f64) -> Option<f64> {
    if value.is_finite() { Some(value) } else { None }
}

fn std_of(trial: &TrialResult, primary: &str) -> f64 {
    trial
        .cv_metrics_std
        .as_ref()
        .and_then(|metrics| metrics.get(primary))
        .copied()
        .and_then(finite)
        .unwrap_or(f64::INFINITY)
}

fn default_primary(task: &TaskType) -> Result<&'static str, CliError> {
    Ok(match task {
        TaskType::Classification => "macro_f1",
        TaskType::Multilabel => "micro_f1",
        TaskType::Regression | TaskType::QualityScoring => "rmse",
        TaskType::Reranking | TaskType::RelevanceScoring => "ndcg@10",
        TaskType::AnomalyDetection => "auroc",
        TaskType::Similarity => "spearman",
        TaskType::Segmentation => "miou",
    })
}

fn read_trials(path: &Path) -> Result<Vec<TrialResult>, CliError> {
    let bytes = std::fs::read(path).map_err(read_error)?;
    let torn_tail = !bytes.ends_with(b"\n") && !bytes.is_empty();
    let mut lines: Vec<&[u8]> = bytes.split(|byte| *byte == b'\n').collect();
    if lines.last().is_some_and(|line| line.is_empty()) {
        lines.pop();
    }
    let mut trials = Vec::new();
    let mut seen = std::collections::HashMap::<String, usize>::new();
    for (offset, line) in lines.iter().enumerate() {
        let index = offset + 1;
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        if line.is_empty() {
            continue;
        }
        let parsed = std::str::from_utf8(line)
            .ok()
            .and_then(|text| serde_json::from_str::<TrialResult>(text).ok());
        let trial = match parsed {
            Some(trial) => trial,
            None if torn_tail && index == lines.len() => continue,
            None => return Err(invalid(format!("invalid trial JSONL at line {index}"))),
        };
        if let Some(previous) = seen.get(&trial.trial_id) {
            return Err(CliError::new(
                "INVALID_INPUT",
                format!(
                    "duplicate trial_id '{}' at line {index} (first seen at line {previous}); the sweeper skips ids already in the log and never rewrites them. Pass on_corrupt=\"skip\" to keep the first record and continue",
                    trial.trial_id
                ),
            ));
        }
        seen.insert(trial.trial_id.clone(), index);
        trials.push(trial);
    }
    Ok(trials)
}

fn recorded_task(sweep_json: &Path) -> Option<(String, bool)> {
    let path = parent_or_dot(&parent_or_dot(sweep_json)).join("train.json");
    let payload: Value = serde_json::from_str(&std::fs::read_to_string(path).ok()?).ok()?;
    let name = payload.get("task")?.as_str()?.to_string();
    Some((name, payload.get("task_auto")?.as_bool()?))
}

struct Pairs<'a>(&'a [(String, Value)]);

impl Serialize for Pairs<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(self.0.len()))?;
        for (key, value) in self.0 {
            map.serialize_entry(key, value)?;
        }
        map.end()
    }
}

struct Doc<'a> {
    sweep_dir: &'a str,
    sweep_json: &'a str,
    best: &'a str,
    primary: &'a str,
    objectives: &'a [(String, f64)],
    rows: &'a [Vec<(String, Value)>],
    task: Option<&'a (String, bool)>,
}

impl Serialize for Doc<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let extra = usize::from(self.task.is_some()) * 2;
        let mut map = serializer.serialize_map(Some(7 + extra))?;
        map.serialize_entry("command", "leaderboard")?;
        map.serialize_entry("sweep_dir", self.sweep_dir)?;
        map.serialize_entry("sweep_json", self.sweep_json)?;
        map.serialize_entry("best_trial_id", self.best)?;
        map.serialize_entry("primary_metric", self.primary)?;
        map.serialize_entry("objectives", &Obj(self.objectives))?;
        map.serialize_entry("rows", &Rows(self.rows))?;
        if let Some((name, auto)) = self.task {
            map.serialize_entry("task", name)?;
            map.serialize_entry("task_auto", auto)?;
        }
        map.end()
    }
}

struct Obj<'a>(&'a [(String, f64)]);

impl Serialize for Obj<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(self.0.len()))?;
        for (key, value) in self.0 {
            map.serialize_entry(key, value)?;
        }
        map.end()
    }
}

struct Rows<'a>(&'a [Vec<(String, Value)>]);

impl Serialize for Rows<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;
        let mut seq = serializer.serialize_seq(Some(self.0.len()))?;
        for row in self.0 {
            seq.serialize_element(&Pairs(row))?;
        }
        seq.end()
    }
}

struct Envelope<'a> {
    doc: Doc<'a>,
}

impl Serialize for Envelope<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(2))?;
        map.serialize_entry("success", &true)?;
        map.serialize_entry("data", &self.doc)?;
        map.end()
    }
}

// Redact ordered maps in place so serialization keeps the original field order.
fn redact_keys<T>(pairs: &mut [(String, T)], redact: impl Fn(&str) -> String) {
    let mut seen = std::collections::HashSet::new();
    for (key, _) in pairs {
        let base = redact(key);
        *key = base.clone();
        let mut suffix = 2;
        while !seen.insert(key.clone()) {
            *key = format!("{base}#{suffix}");
            suffix += 1;
        }
    }
}

pub(crate) fn finish(
    sweep_dir: &str,
    sweep_json: &str,
    weights: &[(String, f64)],
    board: &mut Board,
    task: Option<&(String, bool)>,
    json_mode: bool,
) -> Result<(), CliError> {
    let redact = |value| crate::REDACTOR.data(value, json_mode);
    let redact_string = |text: &str| match redact(Value::String(text.into())) {
        Value::String(clean) => clean,
        _ => unreachable!(),
    };
    let sweep_json = redact_string(sweep_json);
    for row in &mut board.rows {
        redact_keys(row, redact_string);
        for (_, value) in row {
            *value = redact(std::mem::take(value));
        }
    }
    if json_mode {
        let mut weights = weights.to_vec();
        redact_keys(&mut weights, redact_string);
        let task = task.map(|(name, auto)| (redact_string(name), *auto));
        let text = serde_json::to_string_pretty(&Envelope {
            doc: Doc {
                sweep_dir: &redact_string(sweep_dir),
                sweep_json: &sweep_json,
                best: &redact_string(&board.best),
                primary: &redact_string(&board.primary),
                objectives: &weights,
                rows: &board.rows,
                task: task.as_ref(),
            },
        })
        .map_err(|err| CliError::new("INTERNAL", err.to_string()))?;
        println!("{text}");
        return Ok(());
    }
    print_human(board, &sweep_json);
    Ok(())
}

#[rustfmt::skip]
fn print_human(board: &Board, sweep_json: &str) {
    let boundary = board.rows.iter().any(|row| row.iter().any(|(key, _)| key == "boundary_f1"));
    println!("{}", if boundary { "rank\ttrial_id\tscore\tprimary\tboundary_f1\tfamily" } else { "rank\ttrial_id\tscore\tprimary\tfamily" });
    for row in &board.rows {
        let mut line = format!("{}\t{}\t{}\t{}", cell(field(row, "rank")), cell(field(row, "trial_id")), cell(field(row, "score")), cell(field(row, "primary")));
        if boundary {
            line.push('\t');
            line.push_str(&cell(field(row, "boundary_f1")));
        }
        line.push('\t');
        line.push_str(&cell(field(row, "family")));
        println!("{line}");
    }
    println!("sweep.json: {sweep_json}");
}

fn field<'a>(row: &'a [(String, Value)], key: &str) -> &'a Value {
    row.iter()
        .find(|(name, _)| name == key)
        .map(|(_, value)| value)
        .unwrap_or(&Value::Null)
}

fn cell(value: &Value) -> String {
    match value {
        Value::Null => "None".into(),
        Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nonfinite_cv_value_is_ineligible() {
        let fixture =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/leaderboard/sweep");
        let mut loaded = load(&fixture).unwrap();
        let trial = &mut loaded.trials[0];
        trial
            .cv_metrics
            .as_mut()
            .unwrap()
            .insert("macro_f1".into(), f64::NAN);
        let board = rank(&loaded.summary, &loaded.weights, &loaded.trials).unwrap();
        assert_eq!(board.best, "t-b");
        assert_eq!(field(&board.rows[1], "rank"), &Value::Null);
        assert_eq!(field(&board.rows[1], "pareto"), &Value::Bool(false));
    }
}
