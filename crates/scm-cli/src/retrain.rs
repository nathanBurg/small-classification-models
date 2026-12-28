use std::path::{Component, Path, PathBuf};

use scm_core::{CliError, TaskType};
use serde_json::{Value, json};

use crate::learning_curve::{default_cache_root, require_dir, stub_marker};

#[derive(clap::Args)]
pub struct Args {
    /// Source model directory
    model: PathBuf,
    /// Folder with one subdirectory per class
    dataset_dir: PathBuf,
    /// Output directory (defaults to retrain)
    #[arg(long, value_parser = crate::out_path())]
    out: Option<PathBuf>,
    /// Embedding cache from the original training run
    #[arg(long)]
    cache: Option<PathBuf>,
    /// Reuse the hashed-pixel encoder cache
    #[arg(long)]
    stub_encoder: bool,
    /// CV and learning-curve seed
    #[arg(long, default_value_t = 0, allow_negative_numbers = true)]
    seed: i64,
    /// Add a few-shot learning curve
    #[arg(long)]
    curve: bool,
}

pub fn run(args: &Args, json_mode: bool) -> Result<Value, CliError> {
    let seed =
        u64::try_from(args.seed).map_err(|_| CliError::new("USAGE", "--seed must be >= 0"))?;
    let source = &args.dataset_dir;
    require_dir(source, "Dataset", "Check that the path exists").map_err(|mut err| {
        if err.code == "INVALID_INPUT" {
            err.hint = None;
        }
        err
    })?;
    if !args.model.is_dir() || !args.model.join("manifest.json").is_file() {
        return Err(CliError::new(
            "NOT_FOUND",
            format!("Model not found: {}", args.model.display()),
        )
        .with_hint("Pass a model directory or a registered id"));
    }
    let model = args.model.canonicalize().map_err(input_error)?;
    let manifest = scm_models::verify_artifact(&model).map_err(crate::predict::model_err)?;
    scm_sweep::learning_curve::validate_refit(&manifest)?;
    if manifest.task.task_type == TaskType::Segmentation {
        return Err(CliError::not_implemented("retrain for segmentation models"));
    }
    if manifest.task.task_type != TaskType::Classification {
        return Err(CliError::not_implemented(
            "retrain for non-classification tasks",
        ));
    }
    let [encoder] = manifest.encoders.as_slice() else {
        return Err(train_failed("refit supports exactly one encoder"));
    };
    if encoder.state.is_some() {
        return Err(CliError::not_implemented(
            "retrain with fitted encoder state",
        ));
    }
    let stub = args.stub_encoder || stub_marker(&model);
    let out = args.out.as_deref().unwrap_or_else(|| Path::new("retrain"));
    let model_out = out.join(if stub { "model-stub" } else { "model" });
    let dataset_dir = out.join("dataset");
    for path in [&model_out, &dataset_dir] {
        let absolute = std::path::absolute(path)
            .and_then(|path| resolve(&path))
            .map_err(input_error)?;
        if absolute.starts_with(&model) || model.starts_with(&absolute) {
            return Err(input_error(format!(
                "refusing to overwrite the source model {}",
                model.display()
            ))
            .with_hint("Pass a new --out directory"));
        }
    }
    crate::train_cmd::destination::model(out, stub)?;
    let source_path = source
        .to_str()
        .ok_or_else(|| input_error("dataset path must be UTF-8"))?;
    let resolved_out = std::path::absolute(out)
        .and_then(|path| resolve(&path))
        .map_err(input_error)?;
    if resolved_out.starts_with(source.canonicalize().map_err(input_error)?) {
        return Err(input_error("retrain output is inside the import source"));
    }
    let stage = scm_sweep::Staged::new(&resolved_out, false, &[])?;
    let staged_dataset = stage.path().join("dataset");
    scm_data::dataset::import_class_folder(source_path, &staged_dataset, &crate::embed::utc_now())?;
    let spec = scm_data::dataset::read_spec(&staged_dataset)?;
    if spec
        .task
        .classes
        .as_ref()
        .is_none_or(|classes| classes.len() < 2)
    {
        return Err(input_error(format!(
            "{} needs at least two class folders",
            source.display()
        ))
        .with_hint("Put images in one folder per class"));
    }

    let root = match &args.cache {
        Some(root) => root.clone(),
        None => default_cache_root(&model, &encoder.fingerprint, stub, Some(out))?,
    };
    let table =
        crate::sweep_embed::for_fingerprint(&staged_dataset, &root, &encoder.fingerprint, true)
            .map_err(|mut err| {
                if err.code != "NOT_IMPLEMENTED" {
                    err.code = "TRAIN_FAILED".into();
                }
                err
            })?;
    if table.width != encoder.dim as usize {
        return Err(train_failed("cached vector dim does not match"));
    }
    let n_items = table.labels.len();
    let staged_model = stage
        .path()
        .join(model_out.file_name().expect("model directory name"));
    crate::sweep_cmd::checkpoint()?;
    let curve = scm_sweep::retrain::write(
        table,
        &manifest,
        spec,
        &staged_model,
        seed,
        stub,
        args.curve,
    )?;
    let written = scm_models::verify_artifact(&staged_model).map_err(crate::predict::model_err)?;
    crate::sweep_cmd::checkpoint()?;
    stage.publish()?;
    let registration = crate::registry::register(
        &model_out,
        &crate::registry::home(),
        Some(&manifest.artifact_id),
    );
    let warning = registration
        .err()
        .map(|error| format!("model not registered: {error}"));
    let mut data = json!({
        "command": "retrain", "model_dir": model_out, "parent_id": manifest.artifact_id,
        "id": written.artifact_id, "encoder": encoder.name, "dataset_dir": dataset_dir,
        "source_dir": source, "n_items": n_items, "n_embedded": 0, "n_skipped": n_items,
        "n_failed": 0, "registered": warning.is_none(),
    });
    if let Some(curve) = &curve {
        data["curve"] = json!(curve);
    }
    let redactor = scm_core::redact::Redactor::from_env();
    let warning = warning.map(|warning| redactor.text(&warning, !json_mode));
    if json_mode {
        let mut envelope = json!({"success": true, "data": redactor.data(data.clone(), true)});
        if let Some(warning) = &warning {
            envelope["warnings"] = json!([warning]);
        }
        println!("{envelope}");
    } else {
        println!(
            "retrained {} parent {}",
            written.artifact_id, manifest.artifact_id
        );
        println!("embedded 0 skipped {n_items}");
        for point in curve.into_iter().flatten() {
            println!("n={} metric={:?}", point.n, point.metric);
        }
        let model = model_out.to_string_lossy();
        println!("model: {}", redactor.text(&model, true));
    }
    if let Some(warning) = warning {
        eprintln!("warning: {warning}");
    }
    Ok(data)
}

// Resolve existing ancestors even if the final output directory does not exist yet.
fn resolve(path: &Path) -> std::io::Result<PathBuf> {
    match path.canonicalize() {
        Ok(path) => Ok(path),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            let mut parts = path.components();
            let component = parts.next_back().ok_or(err)?;
            let mut parent = resolve(parts.as_path())?;
            match component {
                Component::ParentDir => {
                    parent.pop();
                }
                Component::Normal(name) => parent.push(name),
                _ => {}
            }
            Ok(parent)
        }
        Err(err) => Err(err),
    }
}

fn input_error(message: impl ToString) -> CliError {
    CliError::new("INVALID_INPUT", message.to_string())
}

fn train_failed(message: &str) -> CliError {
    CliError::new("TRAIN_FAILED", message)
}
