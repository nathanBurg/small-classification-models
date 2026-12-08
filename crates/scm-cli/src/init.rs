//! `scm init` writes `scm.yaml` for a new project.

use std::fs;
use std::path::{Path, PathBuf};

use scm_core::CliError;
use serde_json::{Value, json};

pub fn run(path: &str, json_mode: bool) -> Result<(), CliError> {
    let target = PathBuf::from(path);
    if target
        .symlink_metadata()
        .is_ok_and(|meta| meta.file_type().is_file())
    {
        return Err(CliError::new(
            "INVALID_INPUT",
            format!("{path} is a file, not a project directory"),
        ));
    }
    fs::create_dir_all(&target)
        .map_err(|err| CliError::new("INVALID_INPUT", format!("could not create {path}: {err}")))?;
    let config = target.join("scm.yaml");
    if config.exists() {
        return Err(
            CliError::new("INVALID_INPUT", format!("{path} is already initialized"))
                .with_hint("Remove scm.yaml or choose a new directory"),
        );
    }
    let project = project_name(&target)?;
    let body = format!(
        "schema_version: 1\nruntime: auto\nproject: {}\n",
        yaml_string(&project)
    );
    fs::write(&config, body).map_err(|err| {
        CliError::new(
            "INVALID_INPUT",
            format!("could not write {}: {err}", config.display()),
        )
    })?;
    let data = json!({
        "command": "init",
        "path": absolute(&target),
        "project": project,
        "config": absolute(&config),
    });
    emit(&data, json_mode, &["project", "path", "config"])
}

fn absolute(path: &Path) -> String {
    fs::canonicalize(path)
        .or_else(|_| std::path::absolute(path))
        .unwrap_or_else(|_| path.to_path_buf())
        .display()
        .to_string()
}

fn project_name(path: &Path) -> Result<String, CliError> {
    let resolved = if path == Path::new(".") {
        std::env::current_dir().map_err(|err| CliError::new("INTERNAL", err.to_string()))?
    } else {
        path.to_path_buf()
    };
    let name = resolved
        .file_name()
        .and_then(|value| value.to_str())
        .filter(|value| !value.is_empty() && *value != ".")
        .unwrap_or("scm");
    if name.contains(['\n', '\r']) {
        return Err(CliError::new(
            "INVALID_INPUT",
            "project name must be a single line",
        ));
    }
    Ok(name.to_string())
}

fn yaml_string(name: &str) -> String {
    let plain = !name.is_empty()
        && name
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || ch == '-' || ch == '_');
    if plain {
        name.to_string()
    } else {
        format!("\"{}\"", name.replace('\\', "\\\\").replace('"', "\\\""))
    }
}

fn scalar(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Null => "none".to_string(),
        other => other.to_string(),
    }
}

fn emit(data: &Value, json_mode: bool, fields: &[&str]) -> Result<(), CliError> {
    if json_mode {
        let text = serde_json::to_string_pretty(&json!({"success": true, "data": data}))
            .map_err(|err| CliError::new("INTERNAL", err.to_string()))?;
        println!("{text}");
        return Ok(());
    }
    for field in fields {
        println!("{field}\t{}", scalar(&data[*field]));
    }
    Ok(())
}
