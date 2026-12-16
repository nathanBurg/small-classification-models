//! `scm jobs` against files under `SCM_HOME`.

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::Value;

fn home(label: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "scm-jobs-cli-{label}-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&path).unwrap();
    path
}

fn run(home: &str, args: &[&str]) -> (i32, String, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_scm"))
        .args(args)
        .env("SCM_HOME", home)
        .output()
        .unwrap();
    (
        output.status.code().unwrap_or(1),
        String::from_utf8(output.stdout).unwrap(),
        String::from_utf8(output.stderr).unwrap(),
    )
}

#[cfg(target_os = "linux")]
struct Reap(Option<std::process::Child>);
#[cfg(target_os = "linux")]
impl Drop for Reap {
    fn drop(&mut self) {
        if let Some(child) = self.0.as_mut() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

#[cfg(target_os = "linux")]
fn proc_start(pid: u32) -> u64 {
    let text = fs::read_to_string(format!("/proc/{pid}/stat")).unwrap();
    text.rsplit_once(')')
        .unwrap()
        .1
        .split_whitespace()
        .nth(19)
        .unwrap()
        .parse()
        .unwrap()
}

#[test]
fn list_status_cancel_and_signal() {
    let dir = home("files");
    fs::create_dir_all(dir.join("jobs")).unwrap();
    fs::write(
        dir.join("jobs/early.json"),
        r#"{"id":"early","command":"embed","state":"running","started":"2026-01-01T00:00:00Z","pid":2147483647}"#,
    )
    .unwrap();
    fs::write(
        dir.join("jobs/late.json"),
        r#"{"id":"late","command":"sweep","state":"succeeded","started":"2026-01-02T00:00:00Z"}"#,
    )
    .unwrap();
    let root = dir.display().to_string();
    let (code, stdout, stderr) = run(&root, &["jobs", "list"]);
    assert_eq!(code, 0, "{stderr}{stdout}");
    assert!(
        stdout.starts_with("id\tcommand\tstate\tstarted\n")
            && stdout.contains("early\tembed\trunning\t2026-01-01T00:00:00Z"),
        "{stdout}"
    );
    let (code, stdout, stderr) = run(&root, &["--json", "jobs"]);
    assert_eq!(code, 0, "{stderr}{stdout}");
    let body: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(body["data"]["command"], "jobs.list");
    assert_eq!(body["data"]["jobs"][0]["id"], "early");
    assert_eq!(body["data"]["jobs"][1]["state"], "succeeded");
    let (code, stdout, stderr) = run(&root, &["--json", "jobs", "status", "missing"]);
    assert_eq!(code, 4, "{stderr}{stdout}");
    let err = &serde_json::from_str::<Value>(&stdout).unwrap()["error"];
    assert_eq!(err["code"], "NOT_FOUND");
    assert!(err["hint"].is_string());
    let (code, stdout, stderr) = run(&root, &["--json", "jobs", "cancel", "late"]);
    assert_eq!(code, 5, "{stderr}{stdout}");
    assert_eq!(
        serde_json::from_str::<Value>(&stdout).unwrap()["error"]["code"],
        "INVALID_INPUT"
    );
    let (code, stdout, stderr) = run(&root, &["--json", "jobs", "cancel", "early"]);
    assert_eq!(code, 0, "{stderr}{stdout}");
    let data = &serde_json::from_str::<Value>(&stdout).unwrap()["data"];
    assert_eq!(data["job"]["state"], "cancelled");
    assert_eq!(data["signaled"], false);

    #[cfg(target_os = "linux")]
    {
        use serde_json::json;

        let mut wrong = Reap(Some(Command::new("sleep").arg("30").spawn().unwrap()));
        let wrong_pid = wrong.0.as_ref().unwrap().id();
        let wrong_start = proc_start(wrong_pid).wrapping_add(1);
        fs::write(
            dir.join("jobs/wrong.json"),
            serde_json::to_vec(&json!({
                "id": "wrong",
                "command": "embed",
                "state": "running",
                "started": "2026-01-15T12:00:00Z",
                "pid": wrong_pid,
                "pid_start": wrong_start
            }))
            .unwrap(),
        )
        .unwrap();
        let (code, stdout, stderr) = run(&root, &["--json", "jobs", "cancel", "wrong"]);
        assert_eq!(code, 0, "{stderr}{stdout}");
        let data = &serde_json::from_str::<Value>(&stdout).unwrap()["data"];
        assert_eq!(data["signaled"], false);
        assert_eq!(data["job"]["state"], "cancelled");
        assert!(
            wrong.0.as_mut().unwrap().try_wait().unwrap().is_none(),
            "wrong pid_start must leave the child alive"
        );

        let mut live = Reap(Some(Command::new("sleep").arg("30").spawn().unwrap()));
        let pid = live.0.as_ref().unwrap().id();
        fs::write(
            dir.join("jobs/live1.json"),
            serde_json::to_vec(&json!({
                "id": "live1",
                "command": "embed",
                "state": "running",
                "started": "2026-01-15T12:00:01Z",
                "pid": pid,
                "pid_start": proc_start(pid)
            }))
            .unwrap(),
        )
        .unwrap();
        let (code, stdout, stderr) = run(&root, &["--json", "jobs", "cancel", "live1"]);
        assert_eq!(code, 0, "{stderr}{stdout}");
        let data = &serde_json::from_str::<Value>(&stdout).unwrap()["data"];
        assert_eq!(data["signaled"], true);
        assert_eq!(data["job"]["state"], "cancelled");
        assert!(!live.0.take().unwrap().wait().unwrap().success());
    }
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn cancel_marks_a_dead_detached_worker_cancelled() {
    let dir = home("dead-worker");
    fs::create_dir_all(dir.join("jobs")).unwrap();
    fs::write(
        dir.join("jobs/gone.json"),
        r#"{"id":"gone","command":"train","state":"running","started":"2026-01-01T00:00:00Z","pid":2147483647,"pid_start":1}"#,
    )
    .unwrap();
    fs::write(dir.join("jobs/gone.out"), "").unwrap();
    let root = dir.display().to_string();
    let (code, stdout, stderr) = run(&root, &["--json", "jobs", "cancel", "gone"]);
    assert_eq!(code, 0, "{stderr}{stdout}");
    let data = &serde_json::from_str::<Value>(&stdout).unwrap()["data"];
    assert_eq!(
        (&data["job"]["state"], &data["signaled"]),
        (&"cancelled".into(), &false.into())
    );
}
