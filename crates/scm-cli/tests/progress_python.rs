#[path = "support/schema.rs"]
mod schema;

use serde_json::Value;
use std::{fs, path::Path, process::Command};

const TRAIN: &[&str] = &["train", "tiny.csv", "--folds=2", "--max-trials=1", "--out"];

fn command(cwd: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_scm"));
    cmd.current_dir(cwd)
        .env("SCM_HOME", cwd.join("registry"))
        .env("SCM_CACHE_DIR", cwd.join("cache"))
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("OMP_NUM_THREADS", "1")
        .arg("--json");
    cmd
}

#[test]
fn progress_and_interrupt_match_golden() {
    let golden: Value =
        serde_json::from_str(include_str!("fixtures/oracle/progress.json")).unwrap();
    let contract =
        serde_json::from_str(include_str!("../../../contracts/cli/progress.json")).unwrap();
    let scratch = tempfile::tempdir().unwrap();
    let cwd = scratch.path();
    fs::write(
        cwd.join("tiny.csv"),
        "x,label\n0,a\n1,a\n2,a\n8,b\n9,b\n10,b\n",
    )
    .unwrap();

    let run = |cmd: &mut Command| {
        let out = cmd.output().unwrap();
        assert!(out.status.success(), "{out:?}");
        events(&out.stderr, &contract)
    };
    assert_eq!(run(command(cwd).args(TRAIN).arg("rust")), golden["train"]);
    let args = ["evaluate", "rust", "tiny.csv"];
    assert_eq!(run(command(cwd).args(args)), golden["evaluate"]);

    #[cfg(target_os = "linux")]
    interrupt(cwd, &contract, &golden["interrupt"]);
}

fn events(stderr: &[u8], contract: &Value) -> Value {
    std::str::from_utf8(stderr)
        .unwrap()
        .lines()
        .map(|line| {
            let mut event: Value = serde_json::from_str(line).unwrap();
            schema::validate(contract, &event).unwrap_or_else(|err| panic!("{line}: {err}"));
            // The schema helper checks the type. Check the format and calendar before stripping it.
            let stamp = event.as_object_mut().unwrap().remove("timestamp").unwrap();
            validate_timestamp(stamp.as_str().unwrap());
            event
        })
        .collect()
}

fn validate_timestamp(stamp: &str) {
    let shape = "0000-00-00T00:00:00Z";
    assert_eq!(stamp.len(), shape.len(), "{stamp}");
    for (byte, pattern) in stamp.bytes().zip(shape.bytes()) {
        let valid = if pattern == b'0' {
            byte.is_ascii_digit()
        } else {
            byte == pattern
        };
        assert!(valid, "{stamp}");
    }
    let number = |start, end| stamp[start..end].parse::<u32>().unwrap();
    let (year, month, day) = (number(0, 4), number(5, 7), number(8, 10));
    assert!(year > 0 && (1..=12).contains(&month), "{stamp}");
    let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    let days = match month {
        2 => 28 + u32::from(leap),
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    };
    assert!((1..=days).contains(&day), "{stamp}");
    assert!(
        number(11, 13) < 24 && number(14, 16) < 60 && number(17, 19) < 60,
        "{stamp}"
    );
}

#[cfg(target_os = "linux")]
fn interrupt(cwd: &Path, contract: &Value, expected: &Value) {
    use std::time::Duration;
    use std::{process::Stdio, time::Instant};

    let mut child = command(cwd)
        .args(TRAIN)
        .arg("rs-interrupted")
        .env("SCM_TEST_STOP_AFTER_TRIAL", "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let pid = child.id();
    let deadline = Instant::now() + Duration::from_secs(30);
    let stat = format!("/proc/{pid}/stat");
    loop {
        if child.try_wait().unwrap().is_some() || Instant::now() >= deadline {
            let _ = child.kill();
            let out = child.wait_with_output().unwrap();
            panic!("train did not stop after the sweep event: {out:?}");
        }
        let state = fs::read_to_string(&stat).unwrap();
        if state.rsplit_once(')').unwrap().1.split_whitespace().next() == Some("T") {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    for signal in [libc::SIGINT, libc::SIGCONT] {
        // SAFETY: pid identifies this unreaped child, and both signals are valid.
        if unsafe { libc::kill(pid as libc::pid_t, signal) } != 0 {
            let error = std::io::Error::last_os_error();
            let _ = child.kill();
            child.wait().unwrap();
            panic!("failed to send signal {signal}: {error}");
        }
    }
    let deadline = Instant::now() + Duration::from_secs(30);
    while child.try_wait().unwrap().is_none() {
        if Instant::now() >= deadline {
            let _ = child.kill();
            child.wait().unwrap();
            panic!("train did not exit after SIGINT");
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    let out = child.wait_with_output().unwrap();
    assert_eq!(out.status.code().map(i64::from), expected["exit"].as_i64());
    assert_eq!(out.stdout, expected["stdout"].as_str().unwrap().as_bytes());
    assert_eq!(events(&out.stderr, contract), expected["events"]);
    assert!(!cwd.join("rs-interrupted").exists());
}
