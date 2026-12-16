use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;
use std::fs;
use std::path::{Path, PathBuf};

use scm_core::{CliError, ModelManifest};
use serde_json::{Map, Value};

use crate::leaderboard_cmd::{Board, load_card_board};

type Metrics = BTreeMap<String, (String, &'static str)>;

pub(super) fn generate(
    dir: &Path,
    manifest: &ModelManifest,
    leaderboard: Option<&Path>,
    benchmark: Option<&Path>,
) -> Result<(String, bool), CliError> {
    if dir
        .join("README.md")
        .try_exists()
        .map_err(|e| super::io_err(dir, e))?
    {
        let card = String::from_utf8(super::checked_file(dir, "README.md")?)
            .map_err(|_| CliError::new("INVALID_INPUT", "README.md must be UTF-8"))?;
        return Ok((card, true));
    }
    if let Some(path) = resolve_benchmark(dir, benchmark)? {
        return Ok((benchmark_card(&path)?, true));
    }
    let board_path = leaderboard.map(Path::to_path_buf).or_else(|| {
        let parent = dir.parent().unwrap_or_else(|| Path::new("."));
        [dir, parent]
            .into_iter()
            .flat_map(|root| {
                ["sweep/sweep.json", "sweep-stub/sweep.json", "sweep.json"]
                    .map(|name| root.join(name))
            })
            .find(|path| path.is_file())
    });
    let board = board_path.as_deref().map(load_card_board).transpose()?;
    let mut manifest = manifest.clone();
    for encoder in &mut manifest.encoders {
        if let Some(hf) = crate::encoders::manifest_hf(encoder)? {
            let registered = crate::encoders::registered_hf(&hf, encoder)?;
            encoder.model_id = hf.repo;
            if let Some(spec) = registered {
                encoder.revision = spec.revision;
                encoder.license = spec.license;
            } else if encoder.license == "apache-2.0" {
                // Rust sweeps inherited the synthetic encoder's license.
                encoder.license = "unknown".into();
            }
            if matches!(encoder.license.as_str(), "" | "unknown" | "unspecified") {
                encoder.license = "see encoder card".into();
            }
        }
    }
    let evaluation = ["evaluate.json", "evaluation.json", "eval.json"]
        .into_iter()
        .find_map(|name| local_json(dir, name));
    let evaluation = evaluation.as_ref().map(|v| v.get("data").unwrap_or(v));
    if manifest.dataset.name == "full" {
        let dataset = local_json(dir, "dataset.json");
        let name = [
            dataset.as_ref().and_then(|v| v["name"].as_str()),
            board.as_ref().map(|b| b.dataset.as_str()),
            evaluation.and_then(|v| v["dataset"]["name"].as_str()),
            evaluation.and_then(|v| Path::new(v["dataset"].as_str()?).file_name()?.to_str()),
        ]
        .into_iter()
        .flatten()
        .find(|s| !s.is_empty() && *s != "full");
        if let Some(name) = name {
            manifest.dataset.name = name.into();
        }
    }
    Ok((
        render(&manifest, board.as_ref(), evaluation)?,
        board.is_some() || evaluation.is_some(),
    ))
}

fn local_json(dir: &Path, name: &str) -> Option<Value> {
    serde_json::from_slice(&super::checked_file(dir, name).ok()?).ok()
}

fn render(
    manifest: &ModelManifest,
    board: Option<&Board>,
    evaluation: Option<&Value>,
) -> Result<String, CliError> {
    let task = manifest.task.task_type.name();
    let modality = manifest.inference.input_modality.trim_matches(python_space);
    let pipeline = match (task, modality) {
        ("similarity", "text") => "sentence-similarity".into(),
        ("reranking", "text") => "text-ranking".into(),
        (_, "") => task.into(),
        _ => format!("{modality}-{}", task.replace('_', "-")),
    };
    let mut tags = BTreeSet::from([
        "scm",
        "small-classification-models",
        task,
        &pipeline,
        &manifest.head.family,
    ]);
    if !modality.is_empty() {
        tags.insert(modality);
    }
    let license = manifest
        .encoders
        .first()
        .map(|e| e.license.trim_matches(python_space));
    let license = license.filter(|name| {
        !matches!(
            name.to_lowercase().as_str(),
            "" | "unknown" | "unspecified" | "none" | "other" | "see encoder card"
        ) && manifest
            .encoders
            .iter()
            .all(|e| e.license.trim_matches(python_space) == *name)
    });
    let mut metrics = Metrics::new();
    for (name, value) in &manifest.metrics.val {
        metrics.insert(name.clone(), (num(*value)?, "manifest"));
    }
    if let Some(values) = evaluation.and_then(|v| v["metrics"].as_object()) {
        for (name, value) in values {
            if let Some(value) = value.as_f64() {
                metrics
                    .entry(name.clone())
                    .or_insert((num(value)?, "evaluate"));
            }
        }
    }
    if let Some(board) = board {
        for (name, value) in &board.best_metrics {
            if !metrics.contains_key(name) {
                metrics.insert(name.clone(), (num(*value)?, "leaderboard"));
            }
        }
    }
    let mut card = front(&manifest.dataset.name, &pipeline, tags, license, &metrics);
    card.push_str(&body(manifest, &pipeline, &metrics, board)?);
    Ok(card)
}

fn front(
    dataset: &str,
    pipeline: &str,
    tags: BTreeSet<&str>,
    license: Option<&str>,
    metrics: &Metrics,
) -> String {
    let dataset = q(dataset);
    let task = q(pipeline);
    let mut text = String::from("---\nlibrary_name: \"scm\"\ntags:\n");
    for tag in tags {
        writeln!(text, "  - {}", q(tag)).unwrap();
    }
    writeln!(text, "pipeline_tag: {task}").unwrap();
    if let Some(license) = license {
        writeln!(text, "license: {}", q(license)).unwrap();
    }
    if metrics.is_empty() {
        text.push_str("---\n\n");
        return text;
    }
    text.push_str("metrics:\n");
    for name in metrics.keys() {
        writeln!(text, "  - {}", q(name)).unwrap();
    }
    text.push_str(&format!(
        "model-index:\n  - name: {dataset}\n    results:\n      - task:\n          type: {task}\n        dataset:\n          name: {dataset}\n          type: {dataset}\n        metrics:\n"
    ));
    for (name, (value, _)) in metrics {
        let name = q(name);
        writeln!(
            text,
            "          - name: {name}\n            type: {name}\n            value: {value}"
        )
        .unwrap();
    }
    text.push_str("---\n\n");
    text
}

fn body(
    manifest: &ModelManifest,
    pipeline: &str,
    metrics: &Metrics,
    board: Option<&Board>,
) -> Result<String, CliError> {
    let task = &manifest.task;
    let dataset = &manifest.dataset;
    let producer = &manifest.producer;
    let classes = match &task.classes {
        Some(names) if !names.is_empty() => format!(
            "\n- classes: {}",
            names
                .iter()
                .map(|name| cell(name))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        _ => String::new(),
    };
    let encoders = manifest
        .encoders
        .iter()
        .map(|e| {
            row([
                &e.name,
                &e.model_id,
                &e.revision,
                &e.license,
                &e.dim.to_string(),
            ])
        })
        .collect::<Vec<_>>()
        .join("\n");
    let sources = if metrics.is_empty() {
        ""
    } else if metrics.values().any(|(_, source)| *source == "evaluate") {
        "- Model-index numbers come from the manifest, evaluation, or best leaderboard trial."
    } else {
        "- Model-index numbers come from the artifact manifest. A metric missing there is filled from the best leaderboard trial."
    };
    let metrics = metrics
        .iter()
        .map(|(name, (value, source))| row([name, value, source]))
        .collect::<Vec<_>>()
        .join("\n");
    let metrics = if metrics.is_empty() {
        String::new()
    } else {
        format!("## Metrics\n\n| metric | value | provenance |\n| --- | --- | --- |\n{metrics}\n\n")
    };
    let ranked = match board {
        Some(board) => leaderboard_table(board)?,
        None => "No sweep leaderboard was found beside this model.".into(),
    };
    let notice = if manifest.encoders.iter().any(|e| {
        [&e.name, &e.model_id, &e.license]
            .iter()
            .any(|s| s.to_lowercase().contains("dinov3"))
    }) {
        "\n- DINOv3 notice: encoder weights are not in this artifact. contracts/encoders.json records dinov3 as an ungated timm copy; official facebook/dinov3 weights need Meta approval and are not granted here."
    } else {
        ""
    };
    let predict = if manifest.inference.input_modality == "text" {
        "scm predict --model MODEL_DIR \"example text\""
    } else {
        "scm predict MODEL_DIR INPUT..."
    };
    Ok(format!(
        "# {name}\n\nPortable SCM artifact `{artifact}` produced by {producer} {version} ({runtime}).\n\n\
         ## Task\n\n- type: {task_type}\n- pipeline: {pipeline}\n- target: {target}{classes}\n\n\
         ## Dataset\n\n- name: {name}\n- version: {dataset_version}\n- n_train: {n_train}\n\n\
         ## Encoders\n\n| name | model_id | revision | license | dim |\n| --- | --- | --- | --- | --- |\n{encoders}\n\n\
         {metrics}## Leaderboard\n\n{ranked}\n\n\
         ## Reproduction\n\n    {predict}\n\n\
         ## Limitations\n\n- Encoder weights are not stored in this artifact.\n\
         {sources}{notice}\n",
        name = cell(&dataset.name),
        artifact = cell(&manifest.artifact_id),
        producer = cell(&producer.name),
        version = cell(&producer.version),
        runtime = cell(&producer.runtime),
        task_type = task.task_type.name(),
        pipeline = cell(pipeline),
        target = cell(&task.target),
        dataset_version = cell(&dataset.version),
        n_train = dataset.n_train,
    ))
}

fn leaderboard_table(board: &Board) -> Result<String, CliError> {
    let mut table = format!(
        "Recomputed from sweep.json. Primary metric: {}. Best trial: {}.\n\n\
         | rank | trial_id | family | status | primary | score |\n| --- | --- | --- | --- | --- | --- |\n",
        cell(&board.primary),
        cell(&board.best)
    );
    let rows = board
        .rows
        .iter()
        .map(|fields| {
            let field = |key| {
                fields
                    .iter()
                    .rev()
                    .find(|(name, _)| name == key)
                    .map(|(_, value)| value)
                    .unwrap_or(&Value::Null)
            };
            let rank = field("rank")
                .as_u64()
                .map(|rank| rank.to_string())
                .unwrap_or_default();
            let metric = |key| {
                field(key)
                    .as_f64()
                    .map(num)
                    .transpose()
                    .map(Option::unwrap_or_default)
            };
            Ok(row([
                &rank,
                field("trial_id").as_str().unwrap_or_default(),
                field("family").as_str().unwrap_or_default(),
                field("status").as_str().unwrap_or_default(),
                &metric("primary")?,
                &metric("score")?,
            ]))
        })
        .collect::<Result<Vec<_>, CliError>>()?;
    table.push_str(&rows.join("\n"));
    Ok(table)
}

fn q(text: &str) -> String {
    serde_json::to_string(text).expect("strings serialize to JSON")
}

fn python_space(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\u{001c}'..='\u{001f}')
}

fn cell(text: &str) -> String {
    text.split(python_space)
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
        .replace('|', "\\|")
}

fn row<const N: usize>(cells: [&str; N]) -> String {
    let cells = cells.map(cell).join(" | ");
    format!("| {cells} |")
}

fn num(value: f64) -> Result<String, CliError> {
    if !value.is_finite() {
        return Err(CliError::new(
            "INVALID_INPUT",
            "model card metrics must be finite",
        ));
    }
    // Round once to ten significant digits, then choose Python's general-format notation.
    let scientific = format!("{:.9e}", value.abs());
    let (mantissa, exponent) = scientific.split_once('e').unwrap();
    let exponent: i32 = exponent.parse().unwrap();
    let sign = if value.is_sign_negative() { "-" } else { "" };
    let mantissa = mantissa.trim_end_matches('0').trim_end_matches('.');
    if !(-4..10).contains(&exponent) {
        return Ok(format!("{sign}{mantissa}e{exponent:+03}"));
    }
    let mut digits = mantissa.replace('.', "");
    let point = exponent + 1;
    if point <= 0 {
        return Ok(format!("{sign}0.{}{digits}", "0".repeat((-point) as usize)));
    }
    let point = point as usize;
    if point >= digits.len() {
        Ok(format!(
            "{sign}{digits}{}.0",
            "0".repeat(point - digits.len())
        ))
    } else {
        digits.insert(point, '.');
        Ok(format!("{sign}{digits}"))
    }
}

type Object = Map<String, Value>;
type BenchmarkMetric = [String; 5];

const DEFAULT_METRICS: [&str; 8] = [
    "accuracy", "macro_f1", "f1", "map", "mrr", "ndcg@10", "rmse", "spearman",
];

fn resolve_benchmark(dir: &Path, explicit: Option<&Path>) -> Result<Option<PathBuf>, CliError> {
    let is_file = |path: &Path| fs::symlink_metadata(path).is_ok_and(|meta| meta.is_file());
    if let Some(path) = explicit {
        if is_file(path) {
            return Ok(Some(path.to_path_buf()));
        }
        return Err(CliError::new(
            "NOT_FOUND",
            format!("Benchmark result not found: {}", path.display()),
        )
        .with_hint("Pass a model directory and a Hub repo id like namespace/name"));
    }
    Ok([dir, dir.parent().unwrap_or_else(|| Path::new("."))]
        .into_iter()
        .flat_map(|base| {
            ["benchmark.json", "repro.json", "results.json"].map(|name| base.join(name))
        })
        .find(|path| is_file(path)))
}

fn card_map() -> Value {
    serde_json::from_str(include_str!("../../../../benchmarks/hub_card_map.json"))
        .unwrap_or_default()
}

fn benchmark_card(path: &Path) -> Result<String, CliError> {
    let invalid_json = || CliError::new("INVALID_INPUT", "benchmark result is not valid JSON");
    let bytes = fs::read(path).map_err(|_| invalid_json())?;
    let payload: Value = serde_json::from_slice(&bytes).map_err(|_| invalid_json())?;
    let payload = payload
        .as_object()
        .ok_or_else(|| CliError::new("INVALID_INPUT", "benchmark result must be an object"))?;
    Ok(redact_benchmark_tokens(&render_benchmark(
        payload,
        &card_map(),
    )?))
}

fn render_benchmark(payload: &Object, mapping: &Value) -> Result<String, CliError> {
    let rows = ["probes", "rows"]
        .iter()
        .find_map(|key| payload.get(*key)?.as_array())
        .map(|rows| rows.iter().filter_map(Value::as_object).collect::<Vec<_>>())
        .unwrap_or_else(|| vec![payload]);
    let datasets = rows
        .iter()
        .filter_map(|row| pick(row, payload, &["dataset", "config_id"]));
    let encoders = rows
        .iter()
        .filter_map(|row| pick(row, payload, &["encoder"]));
    let families = rows.iter().filter_map(|row| {
        pick(row, payload, &["family", "method"]).or_else(|| {
            row.contains_key("best_c").then(|| {
                mapping["family_when_best_c"]
                    .as_str()
                    .filter(|name| !scm_core::python_strip(name).is_empty())
                    .unwrap_or("linear")
                    .to_owned()
            })
        })
    });
    let metrics = benchmark_metrics(&rows, payload, mapping)?;
    let version = bench_text(payload.get("scm_version"))
        .unwrap_or_else(|| env!("CARGO_PKG_VERSION").to_owned());
    let command = bench_text(payload.get("reproduce")).or_else(|| reproduce(payload, mapping));

    let mut card = String::from(
        "---\nlibrary_name: \"scm\"\ntags:\n  - benchmark\n  - scm\n---\n\n# Benchmark card\n",
    );
    let sections = [
        ("Dataset", bench_lines(datasets)),
        ("Encoder", bench_lines(encoders)),
        ("Family", bench_lines(families)),
        ("Metrics", metric_table(&metrics)),
        ("Version", Some(cell(&version))),
        ("Reproduce", command.map(|command| format!("    {command}"))),
    ];
    let mut missing = Vec::new();
    for (title, body) in sections {
        if body.is_none() {
            missing.push(title.to_ascii_lowercase());
        }
        write!(
            card,
            "\n## {title}\n\n{}\n",
            body.as_deref().unwrap_or("missing")
        )
        .unwrap();
    }
    if !missing.is_empty() {
        card.push_str("\n## Missing\n\n");
        for name in missing {
            writeln!(card, "- {name}").unwrap();
        }
    }
    Ok(card)
}

fn benchmark_metrics(
    rows: &[&Object],
    payload: &Object,
    mapping: &Value,
) -> Result<Vec<BenchmarkMetric>, CliError> {
    let keys = mapping["metric_keys"]
        .as_array()
        .and_then(|keys| keys.iter().map(Value::as_str).collect::<Option<Vec<_>>>())
        .unwrap_or_else(|| DEFAULT_METRICS.to_vec());
    let mut found = Vec::new();
    for row in rows {
        let dataset =
            pick(row, payload, &["dataset", "config_id"]).unwrap_or_else(|| "missing".into());
        let split = bench_text(row.get("split")).unwrap_or_else(|| {
            let present = |key| row.get(key).is_some_and(|value| !value.is_null());
            if present("n_test") || present("n_queries") {
                "test"
            } else if present("n_val") {
                "val"
            } else {
                "missing"
            }
            .into()
        });
        let count = pick(row, row, &["n", "n_test", "n_queries", "n_val", "n_train"])
            .unwrap_or_else(|| "missing".into());
        if let Some(items) = row.get("metrics").and_then(Value::as_array) {
            for item in items {
                if let (Some(name), Some(value)) = (
                    bench_text(item.get("name")),
                    item.get("value").and_then(Value::as_f64),
                ) {
                    found.push([
                        dataset.clone(),
                        name,
                        num(value)?,
                        bench_text(item.get("split")).unwrap_or_else(|| split.clone()),
                        bench_text(item.get("n")).unwrap_or_else(|| count.clone()),
                    ]);
                }
            }
        } else {
            for &name in &keys {
                if let Some(value) = row.get(name).and_then(Value::as_f64) {
                    found.push([
                        dataset.clone(),
                        name.into(),
                        num(value)?,
                        split.clone(),
                        count.clone(),
                    ]);
                }
            }
        }
    }
    found.sort();
    Ok(found)
}

fn reproduce(payload: &Object, mapping: &Value) -> Option<String> {
    let tier = payload.get("tier")?.as_str()?;
    if !matches!(tier, "smoke" | "nightly" | "full") {
        return None;
    }
    let (key, fallback) = if payload.contains_key("probes") {
        ("repro_command", "scm bench repro --tier {tier}")
    } else if payload.contains_key("rows") {
        ("run_command", "scm bench run --tier {tier}")
    } else {
        return None;
    };
    let template = mapping[key].as_str().unwrap_or(fallback);
    let command = template.replace("{tier}", tier);
    (!command.is_empty()).then_some(command)
}

fn pick(row: &Object, payload: &Object, keys: &[&str]) -> Option<String> {
    [row, payload]
        .into_iter()
        .find_map(|source| keys.iter().find_map(|key| bench_text(source.get(*key))))
}

fn bench_text(value: Option<&Value>) -> Option<String> {
    let text = match value? {
        Value::Null | Value::Bool(_) => return None,
        Value::String(text) => text.clone(),
        Value::Number(number) if number.is_f64() => crate::registry::float_repr(number.as_f64()?),
        value => scm_core::redact::python_repr(value),
    };
    let text = scm_core::python_strip(&text);
    (!text.is_empty()).then(|| text.to_owned())
}

fn bench_lines(values: impl Iterator<Item = String>) -> Option<String> {
    let values: BTreeSet<_> = values.collect();
    (!values.is_empty()).then(|| {
        values
            .iter()
            .map(|value| cell(value))
            .collect::<Vec<_>>()
            .join("\n")
    })
}

fn metric_table(metrics: &[BenchmarkMetric]) -> Option<String> {
    if metrics.is_empty() {
        return None;
    }
    let mut table =
        String::from("| dataset | metric | value | split | n |\n| --- | --- | --- | --- | --- |");
    for metric in metrics {
        table.push('\n');
        table.push_str(&row(metric.each_ref().map(String::as_str)));
    }
    Some(table)
}

fn redact_benchmark_tokens(text: &str) -> String {
    let mut redacted = String::new();
    let mut cursor = 0;
    for (start, prefix) in text.match_indices("hf_") {
        let suffix = start + prefix.len();
        let count = text.as_bytes()[suffix..]
            .iter()
            .take_while(|byte| byte.is_ascii_alphanumeric())
            .count();
        if start >= cursor && count >= 8 {
            redacted.push_str(&text[cursor..start]);
            redacted.push_str("[redacted]");
            cursor = suffix + count;
        }
    }
    redacted.push_str(&text[cursor..]);
    redacted
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn benchmark_prefers_listed_metrics_and_uses_row_and_payload_fallbacks() {
        let payload = serde_json::json!({
            "dataset": "set | one",
            "tier": "smoke",
            "probes": [null, {
                "encoder": " encoder ",
                "best_c": null,
                "n_val": 7,
                "accuracy": 0.2,
                "metrics": [
                    {"name": "skip bool", "value": true},
                    {"name": "z", "value": 0.1},
                    {"name": "a", "value": 2, "split": "test", "n": 5}
                ]
            }],
            "rows": [{"dataset": "ignored"}]
        });
        let card = render_benchmark(payload.as_object().unwrap(), &card_map()).unwrap();
        assert!(card.contains("## Dataset\n\nset \\| one\n"));
        assert!(card.contains("## Encoder\n\nencoder\n"));
        assert!(card.contains("## Family\n\nlinear\n"));
        assert!(
            card.contains(
                "| set \\| one | a | 2.0 | test | 5 |\n| set \\| one | z | 0.1 | val | 7 |"
            )
        );
        assert!(card.ends_with("    scm bench repro --tier smoke\n"));
        assert!(!card.contains("accuracy"));
        assert!(!card.contains("## Missing"));
    }

    #[test]
    fn benchmark_fallbacks_and_token_redaction() {
        let payload = serde_json::json!({
            "rows": [{"accuracy": 0.5, "n_test": 3}],
            "tier": "full"
        });
        let card = render_benchmark(payload.as_object().unwrap(), &Value::Null).unwrap();
        assert!(card.contains("| missing | accuracy | 0.5 | test | 3 |"));
        assert!(card.contains("    scm bench run --tier full"));
        assert!(card.ends_with("## Missing\n\n- dataset\n- encoder\n- family\n"));
        assert_eq!(
            redact_benchmark_tokens("hf_123 hf_01234567hf_87654321 éhf_0abcdefG"),
            "hf_123 [redacted]_87654321 é[redacted]"
        );
    }

    #[test]
    fn benchmark_discovery_prioritizes_model_directory_and_explicit_paths() {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path().join("model");
        fs::create_dir(&dir).unwrap();
        let parent_result = temp.path().join("benchmark.json");
        let local_result = dir.join("results.json");
        fs::write(&parent_result, "{}").unwrap();
        fs::write(&local_result, "{}").unwrap();
        assert_eq!(resolve_benchmark(&dir, None).unwrap(), Some(local_result));
        assert_eq!(
            resolve_benchmark(&dir, Some(&parent_result)).unwrap(),
            Some(parent_result)
        );
        let missing = dir.join("missing.json");
        assert_eq!(
            resolve_benchmark(&dir, Some(&missing)).unwrap_err().code,
            "NOT_FOUND"
        );
    }

    #[test]
    fn numbers_match_python_general_format() {
        for (value, expected) in [
            (-0.0, "-0.0"),
            (1.0, "1.0"),
            (0.123456789012, "0.123456789"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (9_999_999_999.8, "1e+10"),
            (123_456_789.25, "123456789.2"),
            (f64::from_bits(1), "4.940656458e-324"),
        ] {
            assert_eq!(num(value).unwrap(), expected);
        }
        assert!(num(f64::NAN).is_err());
        assert!(num(f64::INFINITY).is_err());
    }

    #[test]
    fn yaml_quotes_and_markdown_rows() {
        assert_eq!(q("café \"x\"\n\\\u{001f}"), r#""café \"x\"\n\\\u001f""#);
        assert_eq!(
            row(["  a\t\nb ", "c|d", "", "e\u{001c}f"]),
            "| a b | c\\|d |  | e f |"
        );
    }
}
