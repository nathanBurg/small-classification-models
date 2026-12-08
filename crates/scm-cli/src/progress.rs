use std::io::{self, IsTerminal, Write};

use scm_core::{CliError, ProgressEvent};
use serde_json::json;

pub(crate) fn emit(
    json_mode: bool,
    job_id: &str,
    stage: &str,
    done: usize,
    total: usize,
    message: Option<&str>,
) -> io::Result<()> {
    crate::jobs::progress(json!({
        "stage": stage, "done": done, "total": total, "message": message,
    }))?;
    let stderr = io::stderr();
    if json_mode {
        let event = ProgressEvent {
            event: "progress".into(),
            job_id: job_id.into(),
            stage: stage.into(),
            done: Some(done as u64),
            total: Some(total as u64),
            message: message.map(str::to_owned),
            timestamp: Some(crate::embed::utc_now()),
        };
        writeln!(stderr.lock(), "{}", serde_json::to_string(&event)?)?;
    } else if stderr.is_terminal() {
        let mut stderr = stderr.lock();
        let suffix = message.map_or(String::new(), |message| format!(" {message}"));
        writeln!(stderr, "{stage}: {done}/{total}{suffix}")?;
    }
    Ok(())
}

pub(crate) fn embed(
    json: bool,
    id: &str,
    done: usize,
    total: usize,
    message: &str,
) -> Result<(), CliError> {
    emit(json, id, "embed", done, total, Some(message))
        .map_err(|err| CliError::new("INTERNAL", err.to_string()))
}
