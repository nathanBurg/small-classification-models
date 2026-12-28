use std::path::{Path, PathBuf};

use scm_core::CliError;
use serde_json::{Value, json};

#[derive(clap::Args)]
pub struct Args {
    /// Source model directory
    model: PathBuf,
    /// Imported SCM dataset directory
    dataset: PathBuf,
    /// Samples per class, repeatable (defaults to 1, 2, 4, and 8)
    #[arg(long, allow_negative_numbers = true)]
    n: Vec<i64>,
    /// Subset and refit seed
    #[arg(long, default_value_t = 0)]
    seed: u64,
    /// Embedding cache root (defaults to the source model's sibling cache)
    #[arg(long)]
    cache: Option<PathBuf>,
}

pub fn run(args: &Args, json_mode: bool) -> Result<Value, CliError> {
    require_dir(
        &args.model,
        "Model",
        "Pass a directory that contains manifest.json",
    )?;
    let manifest = scm_models::verify_artifact(&args.model).map_err(crate::predict::model_err)?;
    scm_sweep::learning_curve::validate_refit(&manifest)?;
    if manifest.task.task_type == scm_core::TaskType::Segmentation {
        return Err(CliError::not_implemented(
            "learning-curve for segmentation models",
        ));
    }
    let [encoder] = manifest.encoders.as_slice() else {
        return Err(invalid("refit supports exactly one encoder"));
    };
    require_dir(
        &args.dataset,
        "Dataset",
        "Check that the path exists and is readable",
    )?;
    let root = match &args.cache {
        Some(root) => root.clone(),
        None => default_cache_root(
            &args.model,
            &encoder.fingerprint,
            stub_marker(&args.model),
            None,
        )?,
    };
    let table =
        crate::sweep_embed::for_fingerprint(&args.dataset, &root, &encoder.fingerprint, false)?;
    let counts = if args.n.is_empty() {
        &[1, 2, 4, 8]
    } else {
        args.n.as_slice()
    };
    crate::sweep_cmd::checkpoint()?;
    let curve = scm_sweep::learning_curve::compute(table, &manifest, counts, args.seed)?;
    crate::sweep_cmd::checkpoint()?;
    let data = json!({
        "command": "learning-curve",
        "model_dir": args.model,
        "dataset_dir": args.dataset,
        "seed": args.seed,
        "curve": curve,
    });
    if json_mode {
        println!("{}", json!({"success": true, "data": data}));
    } else {
        for point in curve {
            println!("n={} metric={}", point.n, point.metric);
        }
    }
    Ok(data)
}

pub(crate) fn stub_marker(model: &Path) -> bool {
    std::fs::read_to_string(model.join("scm-cli.json"))
        .ok()
        .and_then(|text| serde_json::from_str::<Value>(&text).ok())
        .is_some_and(|marker| marker.get("stub_encoder") == Some(&Value::Bool(true)))
}

pub(crate) fn default_cache_root(
    model: &Path,
    fingerprint: &str,
    stub: bool,
    fallback: Option<&Path>,
) -> Result<PathBuf, CliError> {
    let resolved = model.canonicalize().ok();
    let model = resolved.as_deref().unwrap_or(model);
    let name = if stub {
        "embeddings-stub"
    } else {
        "embeddings"
    };
    let mut root = model.parent().unwrap_or_else(|| Path::new("")).join(name);
    if let Some(out) = fallback.filter(|_| !root.is_dir()) {
        root = out.join(name);
    }
    resolve_fingerprint_root(root, fingerprint)
}

pub(crate) fn resolve_fingerprint_root(
    root: PathBuf,
    fingerprint: &str,
) -> Result<PathBuf, CliError> {
    if root.join(fingerprint).is_dir() {
        return Ok(root);
    }
    let mut matches = std::fs::read_dir(&root)
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.join(fingerprint).is_dir());
    let cache = matches.next();
    if matches.next().is_some() {
        return Err(invalid(format!(
            "several embedding caches under {} match encoder fingerprint {fingerprint}; pass --cache",
            root.display()
        )));
    }
    Ok(cache.unwrap_or(root))
}

pub(crate) fn require_dir(path: &Path, name: &str, hint: &str) -> Result<(), CliError> {
    if path.is_dir() {
        Ok(())
    } else if path.exists() {
        Err(invalid(format!("{name} is not a directory: {}", path.display())).with_hint(hint))
    } else {
        Err(
            CliError::new("NOT_FOUND", format!("{name} not found: {}", path.display()))
                .with_hint(hint),
        )
    }
}

fn invalid(message: impl Into<String>) -> CliError {
    CliError::new("INVALID_INPUT", message.into())
}
