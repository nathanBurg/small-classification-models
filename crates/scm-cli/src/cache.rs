//! `scm cache stats` / `scm cache prune`.

#[rustfmt::skip]
mod glue {
use scm_core::CliError;
use serde_json::{Value, json};

pub fn stats(json_mode: bool) -> Result<(), CliError> {
    let mut data = scm_cache::cache_stats(&scm_cache::default_cache_root()).map_err(invalid)?;
    data["command"] = json!("cache.stats");
    emit(&data, json_mode)
}

pub fn prune(older_than: Option<&str>, max_size: Option<&str>, encoder: Option<&str>, fingerprint: Option<&str>, yes: bool, dry_run: bool, json_mode: bool) -> Result<(), CliError> {
    if !dry_run && !yes {
        return Err(CliError::new("INVALID_INPUT", "cache prune refuses to delete without --yes")
            .with_hint("Pass --yes to delete, or --dry-run to preview"));
    }
    if older_than.is_none() && max_size.is_none() && encoder.is_none() && fingerprint.is_none() {
        return Err(CliError::new("INVALID_INPUT", "cache prune needs --older-than, --max-size, --encoder, or --fingerprint"));
    }
    let mut data = scm_cache::cache_prune(&scm_cache::default_cache_root(), older_than, max_size, encoder, fingerprint, dry_run).map_err(invalid)?;
    data["command"] = json!("cache.prune");
    if data["skipped"].as_array().is_some_and(|rows| !rows.is_empty()) {
        let mut err = CliError::new("TRAIN_FAILED", "cache prune could not delete matched entries")
            .with_hint("See skipped for each fingerprint");
        err.details = data.as_object().cloned();
        return Err(err);
    }
    emit(&data, json_mode)
}

fn emit(data: &Value, json_mode: bool) -> Result<(), CliError> {
    let data = &crate::REDACTOR.data(data.clone(), json_mode);
    if json_mode {
        println!("{}", serde_json::to_string_pretty(&json!({"success": true, "data": data})).map_err(|err| CliError::new("INTERNAL", err.to_string()))?);
        return Ok(());
    }
    for line in lines(data) {
        println!("{line}");
    }
    Ok(())
}

fn lines(data: &Value) -> Vec<String> {
    if data.get("command").and_then(Value::as_str) == Some("cache.prune") {
        let verb = if data["dry_run"].as_bool().unwrap_or(false) { "would_remove" } else { "removed" };
        return vec![format!("{verb}\tfingerprints\t{}\tbytes\t{}", data["n_removed"], data["bytes_removed"])];
    }
    let mut out = vec![
        format!("entries\t{}", data["n_entries"]), format!("bytes\t{}", data["size_bytes"]),
        format!("fingerprints\t{}", data["n_fingerprints"]), format!("oldest_access\t{}", show(&data["oldest_access"])),
        format!("newest_access\t{}", show(&data["newest_access"])), format!("max_size_bytes\t{}", data["max_size_bytes"]),
    ];
    if let Some(rows) = data["fingerprints"].as_array() {
        for row in rows {
            out.push(format!("{}\t{}\t{}\t{}\t{}", row["fingerprint"].as_str().unwrap_or(""), show(&row["encoder"]), row["n_entries"], row["size_bytes"], show(&row["last_access"])));
        }
    }
    out
}

fn show(value: &Value) -> String {
    match value {
        Value::Null => "None".to_string(),
        Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

fn invalid(err: scm_cache::Error) -> CliError {
    CliError::new("INVALID_INPUT", err.to_string())
}
}
pub use glue::{prune, stats};
