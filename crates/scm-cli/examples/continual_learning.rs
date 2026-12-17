//! Refit disposable CPU heads on a frozen embedding cache. See docs/continual-learning.md.
use clap::Parser;
use scm_cache::EmbeddingCache;
use scm_core::{EncoderSpec, TaskType, random::SplitMix64};
use scm_data::dataset;
use scm_models::{LinearHead, LogregTrainer, Sample, Trainer};
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Refit logistic regression on successive groups of cached classes.
#[derive(Parser)]
pub struct Args {
    /// Imported classification dataset
    #[arg(long)]
    dataset: PathBuf,
    /// Cache root from scm embed containing one encoder
    #[arg(long)]
    cache: PathBuf,
    #[arg(long, default_value_t = 10)]
    rounds: usize,
    #[arg(long, default_value_t = 20)]
    labels_per_class: usize,
    #[arg(long, default_value_t = 0)]
    seed: u64,
    #[arg(long)]
    out: PathBuf,
    /// Evidence run: shuffle class arrival order with the seed (shipped example sorts names)
    #[arg(long)]
    shuffle_classes: bool,
    /// Evidence run: comma-separated labels-per-class sweep, evaluated at the final round
    #[arg(long, value_delimiter = ',')]
    sweep: Vec<usize>,
}

#[derive(Default)]
struct Class {
    train: Vec<Vec<f32>>,
    test: Vec<Vec<f32>>,
}

fn encoder(root: &Path) -> Result<EncoderSpec> {
    let mut specs = Vec::new();
    for entry in fs::read_dir(root)? {
        let path = entry?.path().join("spec.json");
        if path.is_file() {
            specs.push(path);
        }
    }
    let [path] = specs.as_slice() else {
        return Err("use a dedicated --cache root with one encoder from scm embed".into());
    };
    Ok(serde_json::from_slice(&fs::read(path)?)?)
}

fn load(args: &Args, cache: &EmbeddingCache) -> Result<BTreeMap<String, Class>> {
    let dir = &args.dataset;
    let spec = dataset::read_spec(dir).map_err(|e| e.message)?;
    if spec.task.task_type != TaskType::Classification {
        return Err("expected a classification dataset".into());
    }
    let table = dataset::read_items_table(dir).map_err(|e| e.message)?;
    let excluded: HashSet<_> = dataset::read_excluded(dir)
        .map_err(|e| e.message)?
        .into_iter()
        .collect();
    let labels = table.text_column("label").ok_or("missing label")?;
    let hashes = table
        .text_column("content_sha256")
        .ok_or("missing content hashes")?;
    let split = table.text_column("split");
    let holdout = dir.join("splits/holdout.parquet");
    let mut roles = HashMap::new();
    let saved = split.is_none() && holdout.is_file();
    if saved {
        for row in dataset::read_parquet_rows(&holdout).map_err(|e| e.message)? {
            let field = |key: &str| {
                row.get(key)
                    .and_then(Value::as_str)
                    .ok_or("invalid holdout row")
            };
            let (id, role) = (field("item_id")?, field("split")?);
            if roles.insert(id.to_owned(), role.to_owned()).is_some() {
                return Err(format!("duplicate holdout ID {id}").into());
            }
        }
    }
    let mut rows = Vec::new();
    let mut keys = Vec::new();
    for (i, id) in table.item_ids().iter().enumerate() {
        if excluded.contains(id) {
            continue;
        }
        let role = split
            .map(|s| s[i].as_str())
            .or_else(|| roles.get(id).map(String::as_str));
        match role {
            Some("val") => continue,
            Some("train" | "test") => {}
            None if !saved => {}
            _ => return Err(format!("invalid or missing split for {id}").into()),
        }
        rows.push((i, role == Some("test")));
        keys.push(hashes[i].as_str());
    }
    let mut classes = BTreeMap::<String, Class>::new();
    for ((i, test), vector) in rows.into_iter().zip(cache.get_many(&keys)?) {
        let vector = vector.ok_or_else(|| format!("missing embedding for {}", hashes[i]))?;
        let class = classes.entry(labels[i].clone()).or_default();
        if test {
            class.test.push(vector);
        } else {
            class.train.push(vector);
        }
    }
    let mut rng = SplitMix64::new(args.seed);
    for (label, class) in &mut classes {
        rng.shuffle(&mut class.train);
        if split.is_none() && !saved {
            let n = class.train.len();
            class.test = class.train.split_off(n - n.div_ceil(5));
        }
        if class.train.len() < args.labels_per_class || class.test.is_empty() {
            return Err(format!(
                "{label:?} needs at least {} train items and one test item",
                args.labels_per_class
            )
            .into());
        }
    }
    Ok(classes)
}

#[derive(Serialize)]
struct Round {
    round: usize,
    new_classes: Vec<String>,
    labels_added: usize,
    total_labels: usize,
    refit_seconds: f64,
    acc_current_group: f64,
    acc_earlier_groups: Option<f64>,
    acc_seen: f64,
    baseline_never_retrained_acc_seen: f64,
    baseline_full_retrain_acc_seen: f64,
    baseline_full_retrain_labels: usize,
    baseline_full_retrain_refit_seconds: f64,
}

fn empty_sample(width: usize) -> Sample {
    Sample {
        width,
        classes: vec![],
        x: vec![],
        y: vec![],
        val_x: vec![],
        val_y: vec![],
    }
}

fn fit(sample: &Sample, seed: u64) -> Result<(Option<LinearHead>, f64)> {
    // With a single possible label there is no decision boundary to fit.
    if sample.classes.len() == 1 {
        return Ok((None, 0.0));
    }
    let trainer = LogregTrainer::default();
    let start = Instant::now();
    let head = trainer.fit(sample, seed as i64)?;
    Ok((Some(head), start.elapsed().as_secs_f64()))
}

fn predict(head: Option<&LinearHead>, x: &[f32]) -> usize {
    let Some(head) = head else { return 0 };
    // Binary SCM heads store only the positive-class logit. Ties go to class zero.
    let binary = head.intercept.len() == 1;
    let mut best = 0;
    let mut max = if binary { 0.0 } else { f64::NEG_INFINITY };
    for (i, (weights, bias)) in head
        .coef
        .chunks_exact(x.len())
        .zip(&head.intercept)
        .enumerate()
    {
        let score = weights.iter().zip(x).fold(f64::from(*bias), |s, (&w, &v)| {
            s + f64::from(w) * f64::from(v)
        });
        if score > max {
            max = score;
            best = i + usize::from(binary);
        }
    }
    best
}

fn correct(head: Option<&LinearHead>, test: &[(usize, Vec<f32>)]) -> usize {
    test.iter()
        .filter(|(label, x)| predict(head, x) == *label)
        .count()
}

/// Run the class-incremental experiment and write its log, machine details and plot.
pub fn run(args: Args) -> Result<()> {
    if args.rounds == 0 || args.labels_per_class == 0 {
        return Err("--rounds and --labels-per-class must be positive".into());
    }
    let spec = encoder(&args.cache)?;
    let cache = EmbeddingCache::open(&args.cache, &spec.fingerprint()?)?;
    let classes = load(&args, &cache)?;
    if classes.is_empty() || classes.len() % args.rounds != 0 {
        return Err(format!(
            "--rounds must evenly divide {} nonempty classes",
            classes.len()
        )
        .into());
    }
    let group = classes.len() / args.rounds;
    let mut order: Vec<(String, Class)> = classes.into_iter().collect();
    if args.shuffle_classes {
        SplitMix64::new(args.seed ^ 0x5eed_c1a5_5000_0001).shuffle(&mut order);
    }
    let stored: Vec<(String, Vec<Vec<f32>>)> = order
        .iter()
        .map(|(l, c)| (l.clone(), c.train.clone()))
        .collect();
    let mut classes = order.into_iter();
    let mut small = empty_sample(spec.dim as usize);
    let mut full = empty_sample(spec.dim as usize);
    let mut test = Vec::new();
    let mut first_correct = 0;
    let mut rounds = Vec::new();
    fs::create_dir_all(&args.out)?;
    fs::write(
        args.out.join("machine.json"),
        serde_json::to_vec_pretty(&machine(&spec.name))?,
    )?;
    let mut log = fs::File::create(args.out.join("rounds.jsonl"))?;
    for round in 1..=args.rounds {
        let earlier = test.len();
        let old_classes = small.classes.len();
        for (label, class) in classes.by_ref().take(group) {
            let code = small.classes.len();
            for (sample, count) in [
                (&mut small, args.labels_per_class),
                (&mut full, class.train.len()),
            ] {
                sample.classes.push(label.clone());
                for x in &class.train[..count] {
                    sample.x.extend(x.iter().copied().map(f64::from));
                    sample.y.push(code);
                }
            }
            test.extend(class.test.into_iter().map(|x| (code, x)));
        }
        let (head, refit_seconds) = fit(&small, args.seed)?;
        let (baseline, full_seconds) = fit(&full, args.seed)?;
        let old = correct(head.as_ref(), &test[..earlier]);
        let new = correct(head.as_ref(), &test[earlier..]);
        // The first head can never correctly classify a later class. Its hits stay fixed.
        if round == 1 {
            first_correct = new;
        }
        let seen = test.len() as f64;
        let result = Round {
            round,
            new_classes: small.classes[old_classes..].to_vec(),
            labels_added: group * args.labels_per_class,
            total_labels: small.y.len(),
            refit_seconds,
            acc_current_group: new as f64 / (test.len() - earlier) as f64,
            acc_earlier_groups: (earlier > 0).then(|| old as f64 / earlier as f64),
            acc_seen: (old + new) as f64 / seen,
            baseline_never_retrained_acc_seen: first_correct as f64 / seen,
            baseline_full_retrain_acc_seen: correct(baseline.as_ref(), &test) as f64 / seen,
            baseline_full_retrain_labels: full.y.len(),
            baseline_full_retrain_refit_seconds: full_seconds,
        };
        writeln!(log, "{}", serde_json::to_string(&result)?)?;
        rounds.push(result);
    }
    fs::write(args.out.join("plot.svg"), plot(&rounds))?;
    if !args.sweep.is_empty() {
        let width = spec.dim as usize;
        let mut f = fs::File::create(args.out.join("sweep.jsonl"))?;
        for &k in &args.sweep {
            let mut sample = empty_sample(width);
            for (code, (label, train)) in stored.iter().enumerate() {
                if train.len() < k {
                    return Err(format!("{label:?} has fewer than {k} train items").into());
                }
                sample.classes.push(label.clone());
                for x in &train[..k] {
                    sample.x.extend(x.iter().copied().map(f64::from));
                    sample.y.push(code);
                }
            }
            let (head, seconds) = fit(&sample, args.seed)?;
            let acc = correct(head.as_ref(), &test) as f64 / test.len() as f64;
            writeln!(
                f,
                "{}",
                json!({"seed": args.seed, "labels_per_class": k, "labels": sample.y.len(),
                       "acc_all": acc, "refit_seconds": seconds, "shuffle_classes": args.shuffle_classes})
            )?;
        }
    }
    Ok(())
}

#[cfg(not(test))]
fn main() -> Result<()> {
    run(Args::parse())
}

fn machine(encoder: &str) -> Value {
    let (cpu, cores, ram) = if cfg!(target_os = "macos") {
        let sysctl = |key| {
            let out = std::process::Command::new("/usr/sbin/sysctl")
                .args(["-n", key])
                .output()
                .ok()?;
            out.status
                .success()
                .then(|| String::from_utf8_lossy(&out.stdout).trim().to_owned())
        };
        (
            sysctl("machdep.cpu.brand_string"),
            sysctl("hw.logicalcpu").and_then(|s| s.parse::<usize>().ok()),
            sysctl("hw.memsize").and_then(|s| s.parse::<u64>().ok()),
        )
    } else {
        let info = fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
        let memory = fs::read_to_string("/proc/meminfo").unwrap_or_default();
        let field = |text: &str, name| {
            text.lines()
                .filter_map(|s| s.split_once(':'))
                .find(|(k, _)| k.trim() == name)
                .map(|(_, v)| v.trim().to_owned())
        };
        let cores = info.lines().filter(|s| s.starts_with("processor")).count();
        (
            field(&info, "model name").or_else(|| field(&info, "Hardware")),
            (cores > 0).then_some(cores),
            field(&memory, "MemTotal").and_then(|s| {
                s.split_whitespace()
                    .next()?
                    .parse::<u64>()
                    .ok()?
                    .checked_mul(1024)
            }),
        )
    };
    json!({
        "os": std::env::consts::OS, "arch": std::env::consts::ARCH,
        "cpu_model": cpu.as_deref().unwrap_or("unknown"),
        "logical_cores": cores.map_or(json!("unknown"), |n| json!(n)),
        "total_ram_bytes": ram.map_or(json!("unknown"), |n| json!(n)),
        "scm_version": env!("CARGO_PKG_VERSION"), "encoder": encoder,
    })
}

fn plot(rounds: &[Round]) -> String {
    let span = (rounds.len() - 1).max(1);
    let width = (span * 86).max(620) + 200;
    let x = |r: &Round| 140 + (width - 200) * (r.round - 1) / span;
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} 436" font-family="sans-serif" font-size="13" fill="#223047">
<rect width="100%" height="100%" fill="white"/>
<text x="22" y="30" font-size="18" font-weight="bold">Accuracy on seen classes</text>
<g text-anchor="end"><text x="104" y="346">Round</text>
<text x="104" y="381" fill="#006f65">Disposable (s)</text>
<text x="104" y="407" fill="#5854ae">Full refit (s)</text></g>"##
    );
    for pct in [0, 25, 50, 75, 100] {
        let y = 310.0 - f64::from(pct) * 2.5;
        svg.push_str(&format!(
            r##"<path d="M120 {y} H{}" stroke="#d6dee6"/>
<text x="104" y="{}" text-anchor="end">{pct}%</text>"##,
            width - 40,
            y + 4.0
        ));
    }
    for r in rounds {
        svg.push_str(&format!(
            r##"<g transform="translate({},0)" text-anchor="middle"><text y="346">{}</text>
<text y="381" fill="#006f65">{:.6}</text><text y="407" fill="#5854ae">{:.6}</text></g>"##,
            x(r),
            r.round,
            r.refit_seconds,
            r.baseline_full_retrain_refit_seconds
        ));
    }
    let mut line =
        |name: &str, color: &str, dash: &str, offset: usize, accuracy: fn(&Round) -> f64| {
            let mut points = String::new();
            for r in rounds {
                let (x, y) = (x(r), 310.0 - 250.0 * accuracy(r));
                points.push_str(&format!("{x},{y:.2} "));
                svg.push_str(&format!(
                    r#"<circle cx="{x}" cy="{y:.2}" r="3" fill="{color}"/>"#
                ));
            }
            svg.push_str(&format!(
                r#"<g fill="none" stroke="{color}" stroke-width="3" stroke-dasharray="{dash}">
<path d="M{offset} 25 h36"/><polyline points="{points}"/></g>
<text x="{}" y="30" fill="{color}">{name}</text>"#,
                offset + 44
            ));
        };
    line("Disposable K", "#006f65", "none", 300, |r| r.acc_seen);
    line("Never retrained", "#b74717", "3 5", 460, |r| {
        r.baseline_never_retrained_acc_seen
    });
    line("Full retrain", "#5854ae", "10 6", 640, |r| {
        r.baseline_full_retrain_acc_seen
    });
    svg + "</svg>"
}
