//! File-based job records under `$SCM_HOME/jobs` (default `~/.scm/jobs`).

use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};

use scm_core::CliError;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

const WORKER: &str = "SCM_INTERNAL_JOB_ID";

/// Field 22 (`starttime`) is the 20th token after the final `)` in `/proc/<pid>/stat`.
#[cfg(target_os = "linux")]
const STARTTIME_AFTER_COMM: usize = 19;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Job {
    pub id: String,
    pub command: String,
    pub state: String,
    pub started: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pid: Option<u32>,
    /// Linux `/proc/<pid>/stat` starttime. Required before `cancel` will signal.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pid_start: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub progress: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<Value>,
}

pub fn list(json_mode: bool) -> Result<(), CliError> {
    let jobs = list_jobs(&scm_home())?;
    emit(
        &json!({"command": "jobs.list", "jobs": jobs}),
        json_mode,
        |data| {
            println!("id\tcommand\tstate\tstarted");
            for job in data["jobs"].as_array().into_iter().flatten() {
                println!(
                    "{}\t{}\t{}\t{}",
                    job["id"].as_str().unwrap_or(""),
                    job["command"].as_str().unwrap_or(""),
                    job["state"].as_str().unwrap_or(""),
                    job["started"].as_str().unwrap_or("")
                );
            }
        },
    )
}

pub fn status(id: &str, json_mode: bool) -> Result<(), CliError> {
    emit(
        &json!({"command": "jobs.status", "job": read_job(&scm_home(), id)?}),
        json_mode,
        print_job,
    )
}

pub fn cancel(id: &str, json_mode: bool) -> Result<(), CliError> {
    let (job, signaled) = cancel_job(&scm_home(), id)?;
    emit(
        &json!({"command": "jobs.cancel", "job": job, "signaled": signaled}),
        json_mode,
        |data| {
            print_job(data);
            println!("signaled: {}", data["signaled"]);
        },
    )
}

pub fn scm_home() -> PathBuf {
    let home = match std::env::var_os("HOME") {
        Some(value) if !value.is_empty() => PathBuf::from(value),
        _ => PathBuf::from("/"),
    };
    match std::env::var("SCM_HOME") {
        Ok(value) if !value.trim().is_empty() => expand_home(value.trim(), &home),
        _ => home.join(".scm"),
    }
}

pub fn list_jobs(home: &Path) -> Result<Vec<Job>, CliError> {
    let dir = home.join("jobs");
    if !dir.exists() {
        return Ok(Vec::new());
    }
    if !dir.is_dir() {
        return Err(CliError::new(
            "INVALID_INPUT",
            "jobs path is not a directory",
        ));
    }
    let mut jobs = Vec::new();
    for entry in fs::read_dir(&dir).map_err(|err| io_err(&dir, err))? {
        let entry = entry.map_err(|err| io_err(&dir, err))?;
        let name = entry.file_name();
        let Some(id) = name.to_str().and_then(|name| name.strip_suffix(".json")) else {
            continue;
        };
        if !id.starts_with('.') && entry.path().is_file() {
            jobs.push(read_job(home, id)?);
        }
    }
    jobs.sort_by(|a, b| a.started.cmp(&b.started).then(a.id.cmp(&b.id)));
    Ok(jobs)
}

pub fn cancel_job(home: &Path, id: &str) -> Result<(Job, bool), CliError> {
    let mut job = read_job(home, id)?;
    if job.state != "running" {
        return Err(not_running(&job));
    }
    let signaled = signal_if_alive(job.pid, job.pid_start);
    // A live detached worker owns its record through completion. If it is gone
    // (killed or crashed), fall through and mark the stale record cancelled.
    if signaled && home.join("jobs").join(format!("{id}.out")).is_file() {
        return Ok((read_job(home, id)?, signaled));
    }
    job.state = "cancelled".into();
    write_job(home, &job)?;
    Ok((job, signaled))
}

pub fn write_job(home: &Path, job: &Job) -> Result<(), CliError> {
    check_id(&job.id)?;
    let path = home.join("jobs").join(format!("{}.json", job.id));
    let text = serde_json::to_string_pretty(job)
        .map_err(|err| CliError::new("INTERNAL", err.to_string()))?;
    scm_core::durable::atomic_replace_text(path, &format!("{text}\n"))
        .map_err(|err| CliError::new("INTERNAL", err.to_string()))
}

fn read_job(home: &Path, id: &str) -> Result<Job, CliError> {
    check_id(id)?;
    let path = home.join("jobs").join(format!("{id}.json"));
    if !path.is_file() {
        return Err(CliError::new("NOT_FOUND", format!("job not found: {id}"))
            .with_hint("Run jobs list to see recorded ids"));
    }
    serde_json::from_str(&fs::read_to_string(&path).map_err(|err| io_err(&path, err))?)
        .map_err(|_| CliError::new("INVALID_INPUT", format!("job file is not valid JSON: {id}")))
}

fn check_id(id: &str) -> Result<(), CliError> {
    let bytes = id.as_bytes();
    if !bytes.is_empty()
        && bytes.len() <= 80
        && bytes[0].is_ascii_alphanumeric()
        && bytes
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    {
        Ok(())
    } else {
        Err(CliError::new(
            "INVALID_INPUT",
            format!("invalid job id: {id}"),
        ))
    }
}

fn not_running(job: &Job) -> CliError {
    CliError::new(
        "INVALID_INPUT",
        format!("job {} is {} and cannot be cancelled", job.id, job.state),
    )
    .with_hint("Only a running job can be cancelled")
}

fn signal_if_alive(pid: Option<u32>, pid_start: Option<u64>) -> bool {
    let (Some(pid), Some(expected)) = (pid, pid_start) else {
        return false;
    };
    // `kill` takes a signed pid. Above `i32::MAX` the value can wrap to -1.
    if pid <= 1 || pid > i32::MAX as u32 || pid == std::process::id() {
        return false;
    }
    #[cfg(target_os = "linux")]
    {
        let Ok(live) = proc_starttime(pid) else {
            return false;
        };
        if live != expected {
            return false;
        }
        // SAFETY: `pid` is a positive process id, not this process, and SIGTERM is a valid signal.
        unsafe { libc::kill(pid as libc::pid_t, libc::SIGTERM) == 0 }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (pid, expected);
        false
    }
}

#[cfg(target_os = "linux")]
fn proc_starttime(pid: u32) -> io::Result<u64> {
    let text = fs::read_to_string(format!("/proc/{pid}/stat"))?;
    let Some((_, rest)) = text.rsplit_once(')') else {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "stat comm"));
    };
    let Some(field) = rest.split_whitespace().nth(STARTTIME_AFTER_COMM) else {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "stat starttime"));
    };
    field
        .parse()
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "stat starttime"))
}

fn expand_home(value: &str, home: &Path) -> PathBuf {
    if value == "~" {
        home.to_path_buf()
    } else if let Some(rest) = value.strip_prefix("~/") {
        home.join(rest)
    } else {
        PathBuf::from(value)
    }
}

fn emit(data: &Value, json_mode: bool, human: impl Fn(&Value)) -> Result<(), CliError> {
    if json_mode {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({"success": true, "data": data}))
                .map_err(|err| CliError::new("INTERNAL", err.to_string()))?
        );
    } else {
        human(data);
    }
    Ok(())
}

fn print_job(data: &Value) {
    let job = if data.get("job").is_some() {
        &data["job"]
    } else {
        data
    };
    println!("id: {}", job["id"].as_str().unwrap_or(""));
    println!("command: {}", job["command"].as_str().unwrap_or(""));
    println!("state: {}", job["state"].as_str().unwrap_or(""));
    println!("started: {}", job["started"].as_str().unwrap_or(""));
    if let Some(pid) = job["pid"].as_u64() {
        println!("pid: {pid}");
    }
    if let Some(pid_start) = job["pid_start"].as_u64() {
        println!("pid_start: {pid_start}");
    }
    for key in ["progress", "result", "error"] {
        if let Some(value) = job.get(key) {
            println!("{key}: {value}");
        }
    }
}

fn io_err(path: &Path, err: io::Error) -> CliError {
    CliError::new(
        "INTERNAL",
        format!("could not access {}: {err}", path.display()),
    )
}

#[cfg(target_os = "linux")]
pub fn detach(command: &str, json_mode: bool) -> Result<(), CliError> {
    use std::os::unix::process::CommandExt;
    use std::process::{Command, Stdio};
    use std::time::{SystemTime, UNIX_EPOCH};

    let home = scm_home();
    let dir = home.join("jobs");
    let internal = |err| io_err(&dir, err);
    fs::create_dir_all(&dir).map_err(internal)?;
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let id = format!("j-{:x}-{:x}", now.as_nanos(), std::process::id());
    let log = |ext| fs::File::create_new(dir.join(format!("{id}.{ext}"))).map_err(internal);
    let mut options = true;
    let args = std::env::args_os().skip(1).filter(|arg| {
        if arg == "--" {
            options = false;
        }
        !options || arg != "--detach"
    });
    let mut cmd = Command::new(std::env::current_exe().map_err(internal)?);
    cmd.args(args)
        .env(WORKER, &id)
        .stdin(Stdio::null())
        .stdout(log("out")?)
        .stderr(log("err")?);
    // SAFETY: setsid is async-signal-safe and only changes the new child's session.
    unsafe {
        cmd.pre_exec(|| {
            (libc::setsid() != -1)
                .then_some(())
                .ok_or_else(io::Error::last_os_error)
        });
    }
    let mut child = cmd.spawn().map_err(internal)?;
    let ready = dir.join(format!(".{id}.ready"));
    let started = (|| {
        wait_for(|| {
            if child.try_wait()?.is_some() {
                return Err(io::Error::other("job exited during startup"));
            }
            Ok(ready.is_file())
        })
        .map_err(internal)?;
        let pid = child.id();
        write_job(
            &home,
            &Job {
                id: id.clone(),
                command: command.into(),
                state: "running".into(),
                started: crate::embed::utc_now(),
                pid: Some(pid),
                pid_start: Some(proc_starttime(pid).map_err(internal)?),
                progress: None,
                result: None,
                error: None,
            },
        )
    })();
    if started.is_err() {
        let _ = child.kill();
        let _ = child.wait();
    }
    let _ = fs::remove_file(ready);
    started?;
    emit(
        &json!({"command": command, "job_id": id, "state": "running"}),
        json_mode,
        |_| println!("job {id} started"),
    )
}

#[cfg(not(target_os = "linux"))]
pub fn detach(_command: &str, _json_mode: bool) -> Result<(), CliError> {
    Err(CliError::not_implemented("--detach on this platform"))
}

fn wait_for(mut ready: impl FnMut() -> io::Result<bool>) -> io::Result<()> {
    use std::time::{Duration, Instant};

    let deadline = Instant::now() + Duration::from_secs(10);
    while !ready()? {
        if Instant::now() >= deadline {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "job startup timed out",
            ));
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    Ok(())
}

pub fn begin() -> Result<Option<String>, CliError> {
    let Ok(id) = std::env::var(WORKER) else {
        return Ok(None);
    };
    check_id(&id)?;
    let home = scm_home();
    let dir = home.join("jobs");
    let ready = dir.join(format!(".{id}.ready"));
    // Acknowledge that the interrupt handler is installed before the parent
    // publishes a record that another process can use to cancel this worker.
    fs::File::create_new(&ready).map_err(|err| io_err(&ready, err))?;
    wait_for(|| Ok(dir.join(format!("{id}.json")).is_file())).map_err(|err| io_err(&dir, err))?;
    (read_job(&home, &id)?.pid == Some(std::process::id()))
        .then_some(Some(id))
        .ok_or_else(|| CliError::new("INTERNAL", "job record does not identify this worker"))
}

pub fn progress(mut progress: Value) -> io::Result<()> {
    if let Ok(id) = std::env::var(WORKER) {
        let home = scm_home();
        let io = |err: CliError| io::Error::other(err.message);
        let mut job = read_job(&home, &id).map_err(io)?;
        if let Some(message) = progress["message"].as_str() {
            progress["message"] = crate::REDACTOR.text(message, false).into();
        }
        job.progress = Some(progress);
        write_job(&home, &job).map_err(io)?;
    }
    Ok(())
}

pub fn finish(id: &str, result: Result<Value, &CliError>) -> Result<(), CliError> {
    let home = scm_home();
    let mut job = read_job(&home, id)?;
    let redactor = &crate::REDACTOR;
    job.state = match result {
        Ok(data) => {
            job.result = Some(redactor.data(data, true));
            "succeeded"
        }
        Err(err) if err.code == "INTERRUPTED" => "cancelled",
        Err(err) => {
            let mut err = err.clone();
            crate::redact_error(&mut err);
            job.error = Some(json!(err));
            "failed"
        }
    }
    .into();
    // A worker killed with -9 never reaches finish, so its .err is not rewritten.
    let path = home.join("jobs").join(format!("{id}.err"));
    match fs::symlink_metadata(&path) {
        Ok(metadata) if metadata.is_symlink() => {
            let name = path.file_name().unwrap_or_default().to_string_lossy();
            let message = redactor.text(&format!("refusing to replace a symlinked {name}"), true);
            return Err(CliError::new("INTERNAL", message));
        }
        Ok(_) => {
            let mut options = fs::OpenOptions::new();
            options.read(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                options.custom_flags(libc::O_NOFOLLOW);
            }
            let mut text = String::new();
            options
                .open(&path)
                .and_then(|mut log| log.read_to_string(&mut text))
                .map_err(|err| io_err(&path, err))?;
            scm_core::durable::atomic_replace_text(path, &redactor.text(&text, true))
                .map_err(|err| CliError::new("INTERNAL", err.to_string()))?;
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => {}
        Err(err) => return Err(io_err(&path, err)),
    }
    write_job(&home, &job)
}
