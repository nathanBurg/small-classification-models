//! `scm export` copies a §7.4 artifact into a portable directory.

use scm_core::CliError;
use scm_models::Model;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

const MODEL_HINT: &str = "Pass a directory that contains manifest.json";
const REPLACE_HINT: &str = "Pass --force to replace it";
const NEW_OUT: &str = "Pass a new --out directory";
const OVERLAP: &str = "Pass a --out that does not contain the model and is not inside it";
const BUNDLE: &str = "Pass a new directory, an empty directory, or a previous export";
const ARTIFACTS: [&str; 5] = [
    "manifest.json",
    "features.safetensors",
    "head.safetensors",
    "scm-cli.json",
    "README.md",
];

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

pub fn run(model: &str, out: &str, force: bool, json_mode: bool) -> Result<(), CliError> {
    let source = resolve(Path::new(model))?;
    Model::load(&source).map_err(model_err)?;
    let dest = expand(out);
    if is_link(&dest) {
        return Err(invalid(format!(
            "refusing to replace a symlinked {}",
            dest.display()
        ))
        .with_hint(NEW_OUT));
    }
    refuse_overlap(&source, &dest)?;
    if dest.exists() && !force {
        return Err(invalid(format!("{} already exists", dest.display())).with_hint(REPLACE_HINT));
    }
    if dest.exists() && !dest.is_dir() {
        return Err(failed("--out exists and is not a directory"));
    }
    if force && dest.exists() && !can_replace(&dest) {
        return Err(invalid(format!(
            "{} exists and is not a model export",
            dest.display()
        ))
        .with_hint(BUNDLE));
    }
    let parent = dest
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    std::fs::create_dir_all(parent).map_err(|err| failed(err.to_string()))?;
    let name = dest
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| invalid("refusing to replace this path").with_hint(NEW_OUT))?;
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let work = parent.join(format!(".{name}.{nanos}"));
    std::fs::create_dir(&work).map_err(|err| failed(err.to_string()))?;
    let _scratch = Scratch(work.clone());
    let mut files = copy_files(&source, &work, Path::new(""))?;
    files.sort_by(|left, right| {
        left["name"]
            .as_str()
            .unwrap_or("")
            .cmp(right["name"].as_str().unwrap_or(""))
    });
    if !files.iter().any(|item| item["name"] == "manifest.json") {
        return Err(invalid("model bundle is missing manifest.json").with_hint(NEW_OUT));
    }
    Model::load(&work).map_err(model_err)?;
    publish(&work, &dest)?;
    let out_dir = std::fs::canonicalize(&dest).unwrap_or(dest);
    let data = json!({
        "command": "export",
        "model_dir": source.display().to_string(),
        "out": out_dir.display().to_string(),
        "files": files,
    });
    let data = scm_core::redact::Redactor::from_env().data(data, json_mode);
    if json_mode {
        let text = serde_json::to_string_pretty(&json!({"success": true, "data": data}))
            .map_err(|err| CliError::new("INTERNAL", err.to_string()))?;
        println!("{text}");
        return Ok(());
    }
    println!(
        "exported {} -> {}",
        data["model_dir"].as_str().unwrap_or(""),
        data["out"].as_str().unwrap_or("")
    );
    for item in data["files"].as_array().into_iter().flatten() {
        println!(
            "{}\t{}\t{}",
            item["name"].as_str().unwrap_or(""),
            item["sha256"].as_str().unwrap_or(""),
            item["bytes"]
        );
    }
    Ok(())
}

fn copy_files(source: &Path, dest: &Path, rel: &Path) -> Result<Vec<Value>, CliError> {
    let mut names = std::fs::read_dir(source)
        .map_err(|err| failed(err.to_string()))?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|err| failed(err.to_string()))?;
    names.sort_by_key(|entry| entry.file_name());
    let mut files = Vec::new();
    for entry in names {
        let name = entry.file_name();
        let text = name.to_string_lossy();
        if text.starts_with('.') {
            continue;
        }
        let kind = entry.file_type().map_err(|err| failed(err.to_string()))?;
        if kind.is_symlink() {
            continue;
        }
        let child = rel.join(&name);
        if kind.is_dir() {
            std::fs::create_dir_all(dest.join(&child)).map_err(|err| failed(err.to_string()))?;
            files.extend(copy_files(&entry.path(), dest, &child)?);
        } else if kind.is_file() {
            let target = dest.join(&child);
            if let Some(parent) = target.parent() {
                std::fs::create_dir_all(parent).map_err(|err| failed(err.to_string()))?;
            }
            std::fs::copy(entry.path(), &target).map_err(|err| failed(err.to_string()))?;
            let bytes = std::fs::read(&target).map_err(|err| failed(err.to_string()))?;
            files.push(json!({
                "name": posix(&child),
                "sha256": scm_core::content_hash_bytes(&bytes),
                "bytes": bytes.len(),
            }));
        }
    }
    Ok(files)
}

fn publish(work: &Path, dest: &Path) -> Result<(), CliError> {
    if !dest.exists() {
        return std::fs::rename(work, dest).map_err(|err| failed(err.to_string()));
    }
    if !dest.is_dir() {
        return Err(failed("--out exists and is not a directory"));
    }
    let stamp = dest
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("out");
    let backup = dest.with_file_name(format!(".{stamp}.replacing-{}", std::process::id()));
    std::fs::rename(dest, &backup).map_err(|err| failed(err.to_string()))?;
    if let Err(err) = std::fs::rename(work, dest) {
        if !dest.exists() && backup.exists() {
            let _ = std::fs::rename(&backup, dest);
        }
        return Err(failed(err.to_string()));
    }
    let _ = std::fs::remove_dir_all(backup);
    Ok(())
}

fn can_replace(path: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(path) else {
        return false;
    };
    let children = entries.flatten().collect::<Vec<_>>();
    if children.is_empty() {
        return true;
    }
    let allowed = children.iter().all(|entry| {
        let name = entry.file_name();
        ARTIFACTS.contains(&name.to_string_lossy().as_ref())
            && entry.file_type().is_ok_and(|kind| kind.is_file())
    });
    allowed && Model::load(path).is_ok()
}

fn refuse_overlap(source: &Path, dest: &Path) -> Result<(), CliError> {
    let left = real(source);
    let right = real(dest);
    if left.starts_with(&right) || right.starts_with(&left) {
        return Err(invalid("refusing to overwrite the source model").with_hint(OVERLAP));
    }
    Ok(())
}

fn real(path: &Path) -> PathBuf {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().unwrap_or_default().join(path)
    };
    let mut logical = PathBuf::new();
    for part in abs.components() {
        match part {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                logical.pop();
            }
            other => logical.push(other),
        }
    }
    if let Ok(found) = std::fs::canonicalize(&logical) {
        return found;
    }
    let mut rest = Vec::new();
    let mut cursor = logical;
    while std::fs::canonicalize(&cursor).is_err() {
        let Some(name) = cursor.file_name().map(|name| name.to_os_string()) else {
            break;
        };
        rest.push(name);
        if !cursor.pop() {
            break;
        }
    }
    let mut found = std::fs::canonicalize(&cursor).unwrap_or(cursor);
    for name in rest.into_iter().rev() {
        found.push(name);
    }
    found
}

fn resolve(path: &Path) -> Result<PathBuf, CliError> {
    let path = expand(path.to_string_lossy().as_ref());
    if !path.exists() {
        return Err(
            CliError::new("NOT_FOUND", format!("Model not found: {}", path.display()))
                .with_hint(MODEL_HINT),
        );
    }
    if !path.is_dir() {
        return Err(invalid("Model is not a directory").with_hint(MODEL_HINT));
    }
    if path.join("manifest.json").is_file() {
        return std::fs::canonicalize(&path).map_err(|err| invalid(err.to_string()));
    }
    if let Some(found) = nested(&path) {
        return std::fs::canonicalize(&found).map_err(|err| invalid(err.to_string()));
    }
    if path.join("sweep.json").is_file() {
        if let Some(parent) = path.parent() {
            if let Some(found) = nested(parent) {
                return std::fs::canonicalize(&found).map_err(|err| invalid(err.to_string()));
            }
        }
    }
    Err(
        CliError::new("NOT_FOUND", format!("Model not found: {}", path.display()))
            .with_hint(MODEL_HINT),
    )
}

fn nested(parent: &Path) -> Option<PathBuf> {
    ["model", "model-stub"]
        .into_iter()
        .map(|name| parent.join(name))
        .find(|path| path.join("manifest.json").is_file())
}

fn expand(path: &str) -> PathBuf {
    if path == "~" || path.starts_with("~/") {
        if let Some(home) = std::env::var_os("HOME") {
            return PathBuf::from(home).join(path.trim_start_matches('~').trim_start_matches('/'));
        }
    }
    PathBuf::from(path)
}

fn posix(path: &Path) -> String {
    path.components()
        .map(|part| part.as_os_str().to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join("/")
}

fn is_link(path: &Path) -> bool {
    std::fs::symlink_metadata(path).is_ok_and(|meta| meta.file_type().is_symlink())
}

fn model_err(err: scm_models::Error) -> CliError {
    match err {
        scm_models::Error::Unsupported(message) => CliError::new("NOT_IMPLEMENTED", message),
        other => invalid(other.to_string()),
    }
}

fn invalid(message: impl Into<String>) -> CliError {
    CliError::new("INVALID_INPUT", message)
}

fn failed(message: impl Into<String>) -> CliError {
    CliError::new("TRAIN_FAILED", message)
}
