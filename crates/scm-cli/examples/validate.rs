use std::collections::{BTreeMap, HashSet};
use std::process::{Command, ExitCode};
use std::{error::Error, fs, path::Path};

use clap::{Arg, Command as Cli};
use serde_json::{Value, value::RawValue};

type GateResult<T> = Result<T, Box<dyn Error>>;
const G10: &str = "tabular-adult california-housing eurosat flowers102";
const EXTRA: &str = "image/dtd audio/esc50 audio/speech_commands_v2 reranking/askubuntu";

/// One frozen-baseline status row.
#[derive(Debug)]
pub struct Row {
    pub config_id: String,
    pub status: &'static str,
    pub metric: String,
    pub delta: Option<f64>,
    pub reason: String,
}

impl Row {
    fn new(config: &str, status: &'static str, metric: &str, reason: impl Into<String>) -> Self {
        Self {
            config_id: config.into(),
            status,
            metric: metric.into(),
            delta: None,
            reason: reason.into(),
        }
    }
}

fn read_json(path: &Path) -> GateResult<Value> {
    Ok(serde_json::from_str(&fs::read_to_string(path)?)?)
}

fn field<'a>(value: &'a Value, key: &str) -> GateResult<&'a str> {
    let value = value[key].as_str();
    Ok(value.ok_or_else(|| format!("missing or invalid {key}"))?)
}

fn number(value: &Value) -> GateResult<f64> {
    Ok(value.as_f64().ok_or("missing frozen score or tolerance")?)
}

/// Compare a complete CV score against its frozen tolerance.
pub fn compare(config: &str, metric: &str, expected: f64, actual: Option<f64>, tol: f64) -> Row {
    let Some(actual) = actual.filter(|score| score.is_finite()) else {
        return Row::new(config, "fail", metric, "missing finite five-fold CV score");
    };
    let delta = actual - expected;
    let status = verdict(delta.abs() <= tol + 1e-12);
    let mut row = Row::new(config, status, metric, format!("limit {tol:.6}"));
    row.delta = Some(delta);
    row
}

fn verdict(passed: bool) -> &'static str {
    if passed { "pass" } else { "fail" }
}

type Trials = BTreeMap<String, Value>;

fn sweep(cmd: &mut Command, out: &Path, metric: &str) -> GateResult<(Trials, String)> {
    let output = cmd.output()?;
    if !output.status.success() {
        let message = if output.stderr.is_empty() {
            &output.stdout
        } else {
            &output.stderr
        };
        let status = output.status;
        let code = status
            .code()
            .map_or_else(|| status.to_string(), |code| code.to_string());
        let message = String::from_utf8_lossy(message);
        return Err(format!("Rust sweep exited {code}: {}", message.trim()).into());
    }
    let directory = out.join("sweep");
    let summary = read_json(&directory.join("sweep.json"))?;
    if field(&summary["task"], "primary_metric")? != metric {
        return Err(format!("Rust primary metric differs from frozen {metric}").into());
    }
    let mut trials = BTreeMap::new();
    for line in fs::read_to_string(directory.join("trials.jsonl"))?.lines() {
        let trial: Value = serde_json::from_str(line)?;
        let id = field(&trial, "trial_id")?.to_owned();
        if trials.insert(id.clone(), trial).is_some() {
            return Err(format!("duplicate Rust trial ID {id}").into());
        }
    }
    let winner = field(&summary, "best_trial_id")?;
    let trial = trials.get(winner).ok_or("missing Rust winning trial")?;
    let family = field(&trial["config"], "family")?.to_owned();
    Ok((trials, family))
}

fn sweep_command(scm: &Path, dataset: &Path, out: &Path, cache: &Path) -> GateResult<Command> {
    let mut cmd = Command::new(scm.canonicalize()?);
    cmd.args(["--json", "sweep"]).arg(dataset.canonicalize()?);
    cmd.args(["--preset", "app_baseline", "--folds", "5", "--seed", "0"]);
    cmd.args(["--max-threads", "1", "--time-budget", "1h", "--out"])
        .arg(out);
    cmd.env("SCM_CACHE_DIR", cache);
    Ok(cmd)
}

fn score(trial: &Value, metric: &str) -> Option<f64> {
    if trial["status"] != "ok" || trial["cv_metrics_n_folds"][metric].as_f64() != Some(5.0) {
        return None;
    }
    let value = trial["cv_metrics"][metric].as_f64()?;
    value.is_finite().then_some(value)
}

fn g10(
    baseline: &Value,
    scm: Option<&Path>,
    dataset: Option<&Path>,
    embeddings: Option<&Path>,
) -> GateResult<Row> {
    let config = field(baseline, "config_id")?;
    let metric = field(baseline, "primary_metric")?;
    let skip = |reason| Ok(Row::new(config, "skip", metric, reason));
    let image = config.starts_with("image/");
    if image && !embeddings.is_some_and(Path::is_file) {
        return skip("no local embedding matrix");
    }
    let Some(dataset) = dataset.filter(|path| path.is_dir()) else {
        return skip("no local dataset");
    };
    let valid =
        dataset.join("data.csv").is_file() || image && dataset.join("items.parquet").is_file();
    match (valid, image) {
        (false, true) => return skip("local dataset needs items.parquet or data.csv"),
        (false, false) => return skip("local dataset needs data.csv"),
        _ => {}
    }
    let Some(scm) = scm else {
        return skip("no Rust CLI (--scm)");
    };
    let evaluate = || -> GateResult<Row> {
        let work = tempfile::Builder::new().prefix("scm-g10-").tempdir()?;
        let out = work.path().join("rust");
        let cache = work.path().join("empty-cache");
        let mut cmd = sweep_command(scm, dataset, &out, &cache)?;
        cmd.args(["--task", field(baseline, "task")?]);
        if let Some(path) = embeddings.filter(|_| image) {
            cmd.arg("--embeddings").arg(path.canonicalize()?);
        }
        let (trials, _) = sweep(&mut cmd, &out, metric)?;
        let (expected, rmse) = (number(&baseline["best"]["cv"])?, metric == "rmse");
        let scores = trials.values().filter_map(|trial| score(trial, metric));
        let best = scores.reduce(if rmse { f64::min } else { f64::max });
        let tolerance = if rmse { expected.abs() * 0.01 } else { 0.01 };
        Ok(compare(config, metric, expected, best, tolerance))
    };
    Ok(evaluate().unwrap_or_else(|error| Row::new(config, "fail", metric, error.to_string())))
}

fn g6(path: &Path, scm: Option<&Path>, root: Option<&Path>) -> GateResult<Vec<Row>> {
    let source = fs::read_to_string(path)?;
    let baseline: Value = serde_json::from_str(&source)?;
    let config = field(&baseline, "config_id")?;
    let metric = field(&baseline, "primary_metric")?;
    let skip = |reason| Ok(vec![Row::new(config, "skip", metric, reason)]);
    let entries = root.and_then(|path| fs::read_dir(path.join("embeddings")).ok());
    let entries = entries.into_iter().flatten();
    let specs = entries
        .filter_map(Result::ok)
        .map(|entry| entry.path().join("spec.json"));
    let mut specs: Vec<_> = specs.filter(|path| path.exists()).collect();
    specs.sort();
    let Some(root) = root.filter(|_| !specs.is_empty()) else {
        return skip("no frozen embedding cache");
    };
    let Some(scm) = scm else {
        return skip("no Rust CLI (--scm)");
    };
    let dataset = root.join("dataset");
    let required = ["splits/splits.json", "items.parquet", "dataset.json"];
    if !required.iter().all(|name| dataset.join(name).is_file()) {
        return skip("no frozen G6 dataset and CV manifest");
    }
    let evaluate = || -> GateResult<Vec<Row>> {
        let cv = &read_json(&dataset.join(required[0]))?["splits"]["cv"];
        if cv["k"].as_f64() != Some(5.0) || cv["seed"].as_f64() != Some(0.0) {
            return Err("expected the frozen five-fold G6 split with seed 0".into());
        }
        let mut matches = Vec::new();
        for path in &specs {
            let spec = read_json(path)?;
            if field(&spec, "name")? == "dinov2-small" && field(&spec, "pooling")? == "pooler" {
                matches.push((path.parent().unwrap(), spec));
            }
        }
        let Some((origin, mut spec)) = matches.pop() else {
            return skip("no frozen DINOv2 pooler cache");
        };
        if !matches.is_empty() {
            return Err("expected one frozen DINOv2 pooler cache".into());
        }
        let work = tempfile::Builder::new().prefix("scm-g6-").tempdir()?;
        let cache = work.path().join("embeddings");
        let staged = cache.join(origin.file_name().unwrap());
        copy_tree(origin, &staged)?;
        if spec["onnx"].as_object().is_some_and(|onnx| {
            onnx.len() == 2 && onnx.contains_key("repo") && onnx.contains_key("sha256")
        }) {
            spec.as_object_mut().unwrap().remove("onnx");
            fs::write(staged.join("spec.json"), serde_json::to_vec(&spec)?)?;
        }
        let out = work.path().join("rust");
        let mut cmd = sweep_command(scm, &dataset, &out, &cache)?;
        let (trials, winner) = sweep(cmd.args(["--split", "cv"]), &out, metric)?;
        let by_family: BTreeMap<_, _> = trials
            .values()
            .map(|trial| Ok((field(&trial["config"], "family")?, trial)))
            .collect::<GateResult<_>>()?;
        let frozen = &baseline["families"];
        let frozen = frozen.as_object().ok_or("missing frozen families")?;
        let ids = frozen.keys().map(String::as_str);
        let same_families = by_family.keys().copied().eq(ids);
        if by_family.len() != trials.len() || !same_families {
            return Err("expected exactly one trial per frozen family".into());
        }
        // Preserve the baseline's family order, which Value's map does not retain.
        let raw: BTreeMap<String, &RawValue> = serde_json::from_str(&source)?;
        let mut families: Vec<_> = frozen.iter().collect();
        let order = raw["families"].get();
        families.sort_by_key(|(name, _)| order.find(&serde_json::to_string(name).unwrap()));
        let mut rows = Vec::new();
        let spread = &baseline["spread_families"];
        let spread = spread.as_object().ok_or("missing spread_families")?;
        for (family, expected) in families {
            let tolerance = number(&spread.get(family).unwrap_or(&baseline)["tolerance"])?;
            let config = format!("{config}/{family}");
            let actual = score(by_family[family.as_str()], metric);
            let expected = number(expected)?;
            rows.push(compare(&config, metric, expected, actual, tolerance));
        }
        let expected = field(&baseline, "best_family")?;
        let status = verdict(winner == expected);
        let reason = format!("Rust winner {winner}, expected {expected}");
        rows.push(Row::new(&format!("{config}/best"), status, metric, reason));
        Ok(rows)
    };
    let failure = |error: Box<dyn Error>| vec![Row::new(config, "fail", metric, error.to_string())];
    Ok(evaluate().unwrap_or_else(failure))
}

fn copy_tree(source: &Path, destination: &Path) -> std::io::Result<()> {
    fs::create_dir_all(destination)?;
    for entry in fs::read_dir(source)? {
        let entry = entry?;
        let target = destination.join(entry.file_name());
        if entry.path().is_dir() {
            copy_tree(&entry.path(), &target)?;
        } else {
            fs::copy(entry.path(), target)?;
        }
    }
    Ok(())
}

/// Evaluate the gates using CLI options and explicit baseline and repository paths.
pub fn run(args: &[String], baselines: &Path, repo: &Path) -> GateResult<(Vec<Row>, u8)> {
    let names = "scm g6-root eurosat-embeddings flowers102-embeddings";
    let flags = names.split_whitespace().chain(G10.split_whitespace());
    let options = Cli::new("validate")
        .about("Validate local Rust sweeps against frozen Python scores")
        .args(flags.map(|name| Arg::new(name).long(name).value_name("PATH")))
        .mut_arg("g6-root", |arg| arg.visible_alias("root"))
        .try_get_matches_from(std::iter::once("validate").chain(args.iter().map(String::as_str)))?;
    let path = |name: &str| options.get_one::<String>(name).map(Path::new);
    let scm = path("scm");
    let baseline = |name: &str| baselines.join(name.replace('-', "_")).join("baseline.json");
    let mut rows = Vec::new();
    for name in G10.split_whitespace() {
        let embeddings = matches!(name, "eurosat" | "flowers102")
            .then(|| path(&format!("{name}-embeddings")))
            .flatten();
        let frozen = read_json(&baseline(name))?;
        rows.push(g10(&frozen, scm, path(name), embeddings)?);
    }
    let mut covered: HashSet<_> = rows.iter().map(|row| row.config_id.clone()).collect();
    let smoke = fs::read_to_string(repo.join("benchmarks/configs/suites/smoke.yaml"))?;
    let members = smoke.lines().filter_map(|line| line.strip_prefix("- id: "));
    for config in members.chain(EXTRA.split_whitespace()) {
        if covered.insert(config.into()) {
            rows.push(Row::new(config, "skip", "-", "no frozen baseline"));
        }
    }
    rows.extend(g6(&baseline("g6_oxford_pets"), scm, path("g6-root"))?);
    let code = u8::from(rows.iter().any(|row| row.status == "fail"));
    Ok((rows, code))
}

fn report(rows: &[Row]) {
    println!("| config_id | status | metric | delta | reason |\n|---|---|---|---:|---|");
    for row in rows {
        let delta = row.delta.map_or("-".into(), |delta| format!("{delta:+.6}"));
        let reason = row.reason.lines().collect::<Vec<_>>().join(" ");
        let reason = reason.replace('|', "\\|");
        let (config_id, status, metric) = (&row.config_id, row.status, &row.metric);
        println!("| {config_id} | {status} | {metric} | {delta} | {reason} |");
    }
}

fn main() -> GateResult<ExitCode> {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let args: Vec<_> = std::env::args().skip(1).collect();
    let result = run(&args, &repo.join("benchmarks/results"), &repo);
    let (rows, code) = result.map_err(|error| match error.downcast::<clap::Error>() {
        Ok(error) => error.exit(),
        Err(error) => error,
    })?;
    report(&rows);
    Ok(ExitCode::from(code))
}
