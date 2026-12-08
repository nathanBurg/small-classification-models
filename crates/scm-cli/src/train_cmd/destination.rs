use std::fs;
use std::path::Path;

use scm_core::CliError;
use scm_core::types::{SplitEntry, SplitStrategy, SplitsManifest};
use scm_data::dataset;
use serde_json::Value;

use super::{NEW_OUT, invalid};

fn refuse(message: String) -> CliError {
    invalid(message).with_hint(NEW_OUT)
}

fn empty(path: &Path) -> bool {
    fs::read_dir(path).is_ok_and(|mut entries| entries.next().is_none())
}

pub(crate) fn model(out: &Path, stub: bool) -> Result<(), CliError> {
    let path = out.join(if stub { "model-stub" } else { "model" });
    if path.is_symlink() {
        return Err(refuse(format!(
            "refusing to replace a symlinked {}",
            path.display()
        )));
    }
    if !path.exists() || empty(&path) || is_model(&path) {
        return Ok(());
    }
    Err(refuse(format!(
        "{} exists and is not a model directory",
        path.display()
    )))
}

fn is_model(path: &Path) -> bool {
    path.join("manifest.json").is_file()
        && (path.join("head.safetensors").is_file() || path.join("pipeline.skops").is_file())
}

pub(super) fn mode(out: &Path, stage: &Path, stub: bool) -> Result<Option<Value>, CliError> {
    let path = out.join("train.json");
    if !path.exists() {
        return Ok(None);
    }
    let marker = read_json::<Value>(&path);
    let Some(recorded) = marker
        .as_ref()
        .and_then(|value| value["stub_encoder"].as_bool())
    else {
        return Err(refuse(format!(
            "{} does not record stub_encoder",
            stage.join("train.json").display()
        )));
    };
    if recorded != stub {
        let recorded = if recorded { "True" } else { "False" };
        return Err(refuse(format!(
            "{} was trained with stub_encoder={recorded}",
            stage.display()
        )));
    }
    Ok(marker)
}

pub(super) fn splits(
    out: &Path,
    stage: &Path,
    marker: Option<&Value>,
    requested: (i64, i64, SplitStrategy),
) -> Result<(), CliError> {
    let strategy = serde_json::to_value(requested.2).expect("split strategy");
    let requested = (
        requested.0,
        requested.1,
        strategy.as_str().expect("strategy string"),
    );
    let compare = |recorded: (i64, i64, &str)| {
        if recorded == requested {
            return Ok(());
        }
        let (folds, seed, strategy) = recorded;
        Err(refuse(format!(
            "{} was trained with folds={folds}, seed={seed}, strategy={strategy}",
            stage.display()
        )))
    };
    if let Some(marker) = marker.filter(|value| {
        ["folds", "seed", "strategy"]
            .iter()
            .any(|key| value.get(key).is_some())
    }) {
        let recorded = (
            marker["folds"].as_i64(),
            marker["seed"].as_i64(),
            marker["strategy"]
                .as_str()
                .filter(|value| !value.is_empty()),
        );
        match recorded {
            (Some(folds), Some(seed), Some(strategy)) => compare((folds, seed, strategy))?,
            _ => {
                return Err(refuse(format!(
                    "{} does not record folds, seed, and strategy",
                    stage.join("train.json").display()
                )));
            }
        }
    }
    let relative = "dataset/splits/splits.json";
    let path = out.join(relative);
    if !path.is_file() {
        return Ok(());
    }
    let stage_path = stage.join(relative);
    let manifest = read_json::<SplitsManifest>(&path)
        .ok_or_else(|| refuse(format!("could not read {}", stage_path.display())))?;
    match manifest.splits.get("cv") {
        Some(SplitEntry::KFold(entry)) => {
            let strategy = serde_json::to_value(entry.strategy).expect("split strategy");
            compare((
                entry.k.into(),
                entry.seed as i64,
                strategy.as_str().expect("strategy string"),
            ))
        }
        Some(SplitEntry::Holdout(_)) => Err(refuse(format!(
            "{} does not record a k-fold split 'cv'",
            stage_path.display()
        ))),
        None => Err(refuse(format!("could not read {}", stage_path.display()))),
    }
}

pub(super) fn dataset(out: &Path, stage: &Path) -> Result<(), CliError> {
    let path = out.join("dataset");
    if !path.exists() || empty(&path) {
        return Ok(());
    }
    if path
        .to_str()
        .is_some_and(|path| dataset::inspect(path).is_ok())
    {
        return Ok(());
    }
    Err(refuse(format!(
        "{} exists and is not an scm dataset",
        stage.join("dataset").display()
    )))
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Option<T> {
    serde_json::from_slice(&fs::read(path).ok()?).ok()
}
