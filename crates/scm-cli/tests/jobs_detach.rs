#![cfg(target_os = "linux")]

use serde_json::Value;
use std::fs;
use std::path::Path;
use std::process::Command;
use std::time::{Duration, Instant};

fn cli(root: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_scm"));
    cmd.current_dir(root).env("SCM_HOME", root);
    cmd
}

fn data(cmd: &mut Command) -> Value {
    let out = cmd.arg("--json").output().unwrap();
    assert!(out.status.success(), "{out:?}");
    serde_json::from_slice::<Value>(&out.stdout).unwrap()["data"].clone()
}

fn poll(root: &Path, id: &str, ready: impl Fn(&Value) -> bool) -> Value {
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        let job = data(cli(root).args(["jobs", "status", id]))["job"].clone();
        if ready(&job) {
            return job;
        }
        assert!(Instant::now() < deadline, "timed out: {job}");
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn detached_train_lifecycle() {
    let scratch = tempfile::tempdir().unwrap();
    let root = scratch.path();
    fs::write(
        root.join("tiny.csv"),
        "x,label\n0,a\n1,a\n2,a\n8,b\n9,b\n10,b\n",
    )
    .unwrap();
    let train = [
        "train",
        "tiny.csv",
        "--folds",
        "2",
        "--max-trials",
        "1",
        "--out",
    ];
    let foreground = data(cli(root).args(train).arg("foreground"));
    let started = data(cli(root).args(train).args(["background", "--detach"]));
    assert_eq!(started["command"], "train");
    assert_eq!(started["state"], "running");
    let id = started["job_id"].as_str().unwrap();
    let job = poll(root, id, |job| job["state"] != "running");
    assert_eq!(job["state"], "succeeded", "{job}");
    for key in [
        "command",
        "task",
        "n_items",
        "n_classes",
        "encoder",
        "best_trial_id",
        "primary_metric",
    ] {
        assert_eq!(job["result"][key], foreground[key], "{key}");
    }
    assert_eq!(
        job["progress"],
        serde_json::json!({"stage": "sweep", "done": 1, "total": 1, "message": null})
    );
    let stderr = fs::read_to_string(root.join("jobs").join(format!("{id}.err"))).unwrap();
    assert_eq!(stderr.lines().count(), 3, "{stderr}");

    let secret = "hf_testsecret123";
    let path = root.join(format!("{secret}.csv"));
    let mut cmd = cli(root);
    cmd.envs([("HOME", root.to_str().unwrap()), ("HF_TOKEN", secret)]);
    let failed = cmd.args(["train", "--detach"]).arg(path).output().unwrap();
    let stdout = String::from_utf8(failed.stdout).unwrap();
    let id = stdout.split_whitespace().nth(1).unwrap();
    let job = poll(root, id, |job| job["state"] != "running");
    assert_eq!(job["state"], "failed", "{job}");
    assert_eq!(job["error"]["code"], "NOT_FOUND");
    assert!(job["error"]["hint"].is_string());
    let stderr = fs::read_to_string(root.join("jobs").join(format!("{id}.err"))).unwrap();
    for text in [job["error"].to_string(), stderr] {
        assert!(!text.contains(secret) && !text.contains(root.to_str().unwrap()));
        assert!(text.contains("~/[redacted].csv"));
    }

    // The sweep test hook stops the worker after a trial in its staged output.
    let started = data(
        cli(root)
            .env("SCM_TEST_STOP_AFTER_TRIAL", "1")
            .args(train)
            .args(["cancelled", "--detach"]),
    );
    let id = started["job_id"].as_str().unwrap();
    let job = poll(root, id, |job| {
        let stat = fs::read_to_string(format!("/proc/{}/stat", job["pid"])).unwrap_or_default();
        stat.rsplit_once(')')
            .is_some_and(|(_, rest)| rest.starts_with(" T "))
            && job["progress"]["stage"] == "sweep"
    });
    let pid = job["pid"].as_i64().unwrap() as libc::pid_t;
    let cancelled = data(cli(root).args(["jobs", "cancel", id]));
    assert_eq!(cancelled["signaled"], true);
    // SAFETY: the positive pid belongs to the worker started above.
    assert_eq!(unsafe { libc::kill(pid, libc::SIGCONT) }, 0);
    let job = poll(root, id, |job| job["state"] != "running");
    assert_eq!(job["state"], "cancelled", "{job}");
    assert!(!root.join("cancelled").exists());
}
