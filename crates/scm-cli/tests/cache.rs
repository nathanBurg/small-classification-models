//! `scm cache stats` and `scm cache prune`.

#[rustfmt::skip]
mod tests {
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use serde_json::Value;

const NEED: &str = "cache prune needs --older-than, --max-size, --encoder, or --fingerprint";

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../scm-cache/tests/fixtures/cache")
}

fn run(line: &str, root: Option<&Path>, extra: &[(&str, &str)]) -> (i32, String, String) {
    let args: Vec<&str> = line.split_whitespace().collect();
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_scm"));
    cmd.args(&args).env_remove("SCM_CACHE_MAX_SIZE");
    if let Some(path) = root { cmd.env("SCM_CACHE_DIR", path); } else { cmd.env_remove("SCM_CACHE_DIR"); }
    for (key, value) in extra { cmd.env(key, value); }
    let output = cmd.output().unwrap();
    (output.status.code().unwrap_or(1), String::from_utf8(output.stdout).unwrap(), String::from_utf8(output.stderr).unwrap())
}

fn data(line: &str, root: &Path) -> Value {
    let (code, stdout, stderr) = run(line, Some(root), &[]);
    assert_eq!(code, 0, "{stderr}{stdout}");
    serde_json::from_str::<Value>(&stdout).unwrap()["data"].clone()
}

fn err(line: &str, root: &Path) -> (i32, Value) {
    let (code, stdout, stderr) = run(line, Some(root), &[]);
    assert_ne!(code, 0, "{stderr}{stdout}");
    (code, serde_json::from_str(&stdout).unwrap())
}

fn plant(root: &Path, name: &str, encoder: &str, stamp: &str) -> PathBuf {
    let dir = root.join(name);
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("spec.json"), format!(r#"{{"name":"{encoder}"}}"#)).unwrap();
    fs::write(dir.join("access.json"), format!(r#"{{"last_access":"{stamp}"}}"#)).unwrap();
    dir
}

fn temp(label: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!("scm-cli-cache-{label}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).unwrap();
    root
}

#[test]
fn stats_json_and_human_match_the_fixture() {
    let root = fixture();
    let stats = data("--json cache stats", &root);
    let row = &stats["fingerprints"][0];
    assert_eq!(stats["command"], "cache.stats");
    assert_eq!(stats["n_entries"], 2);
    assert_eq!(stats["n_fingerprints"], 1);
    assert!(stats["size_bytes"].as_u64().unwrap() > 0);
    assert_eq!(stats["max_size_bytes"], 10 * 1024u64.pow(3));
    assert_eq!(stats["oldest_access"], "2026-01-15T12:00:00Z");
    assert_eq!(stats["newest_access"], stats["oldest_access"]);
    assert_eq!(row["encoder"], "b1a-cache");
    assert_eq!(row["dim"], 2);
    assert_eq!(row["last_access"], "2026-01-15T12:00:00Z");
    let fp = row["fingerprint"].as_str().unwrap();
    let (code, human, stderr) = run("cache stats", Some(&root), &[]);
    assert_eq!(code, 0, "{stderr}{human}");
    assert!(human.starts_with("entries\t2\n") && human.contains("fingerprints\t1\n"), "{human}");
    assert!(human.contains("max_size_bytes\t10737418240\n"), "{human}");
    assert!(human.contains(&format!("{fp}\tb1a-cache\t2\t")), "{human}");
    let (code, stdout, stderr) = run("--json cache stats", Some(&root), &[("SCM_CACHE_MAX_SIZE", "12KiB")]);
    assert_eq!(code, 0, "{stderr}{stdout}");
    assert_eq!(serde_json::from_str::<Value>(&stdout).unwrap()["data"]["max_size_bytes"], 12 << 10);
}

#[test]
fn prune_filters_refusal_and_no_filter() {
    let root = temp("filters");
    let old = "ab".repeat(32);
    let new = "cd".repeat(32);
    plant(&root, &old, "old", "2000-01-01T00:00:00Z");
    plant(&root, &new, "new", "2099-01-01T00:00:00Z");
    let (code, body) = err("--json cache prune --older-than 1d", &root);
    assert_eq!(code, 5);
    assert_eq!(body["error"]["message"], "cache prune refuses to delete without --yes");
    assert_eq!(body["error"]["hint"], "Pass --yes to delete, or --dry-run to preview");
    let preview = data("--json cache prune --older-than 1d --dry-run", &root);
    assert_eq!(preview["command"], "cache.prune");
    assert_eq!(preview["dry_run"], true);
    assert_eq!(preview["removed"][0]["fingerprint"], old);
    assert_eq!(preview["removed"][0]["encoder"], "old");
    assert!(root.join(&old).is_dir() && root.join(&new).is_dir());
    let (code, human, stderr) = run("cache prune --older-than 1d --dry-run", Some(&root), &[]);
    assert_eq!(code, 0, "{stderr}{human}");
    assert!(human.starts_with("would_remove\tfingerprints\t1\tbytes\t0\n"), "{human}");
    let deleted = data("--json cache prune --older-than 1d --yes", &root);
    assert_eq!(deleted["dry_run"], false);
    assert_eq!(deleted["n_removed"], 1);
    assert!(!root.join(&old).exists() && root.join(&new).is_dir());
    plant(&root, &old, "old", "2000-01-01T00:00:00Z");
    assert_eq!(data("--json cache prune --encoder new --yes", &root)["removed"][0]["encoder"], "new");
    assert!(!root.join(&new).exists() && root.join(&old).is_dir());
    let by_fp = data(&format!("--json cache prune --fingerprint {old} --yes"), &root);
    assert_eq!(by_fp["removed"][0]["fingerprint"], old);
    assert!(!root.join(&old).exists());
    let fixture = fixture();
    let sized = data("--json cache prune --max-size 0 --dry-run", &fixture);
    assert!(sized["n_removed"].as_u64().unwrap() == 1 && sized["bytes_removed"].as_u64().unwrap() > 0);
    assert!(fixture.join(sized["removed"][0]["fingerprint"].as_str().unwrap()).is_dir());
    assert_eq!(data("--json cache prune --max-size 10GiB --dry-run", &fixture)["n_removed"], 0);
    for line in ["--json cache prune --yes", "--json cache prune --dry-run"] {
        let (code, body) = err(line, &root);
        assert_eq!(code, 5, "{body}");
        assert_eq!(body["error"]["message"], NEED);
        assert!(body["error"].get("hint").is_none());
    }
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn stats_json_matches_python_golden() {
    let root = fixture();
    let golden: Value = serde_json::from_slice(include_bytes!("fixtures/oracle/cache.json")).unwrap();
    assert_eq!(golden["status"], 0);
    let mut expected = golden["data"].clone();
    assert_eq!(expected["cache_root"], "{cache_fixture}");
    expected["cache_root"] = serde_json::json!(root.canonicalize().unwrap());
    // The fixture supplies this fixed access time.
    for field in ["oldest_access", "newest_access"] {
        assert_eq!(expected[field], "{fixture_access}");
        expected[field] = serde_json::json!("2026-01-15T12:00:00Z");
    }
    for row in expected["fingerprints"].as_array_mut().unwrap() {
        assert_eq!(row["last_access"], "{fixture_access}");
        row["last_access"] = serde_json::json!("2026-01-15T12:00:00Z");
    }
    assert_eq!(data("--json cache stats", &root), expected);
}

#[test]
fn empty_home_uses_root_cache() {
    let path = Path::new("/.cache/scm/embeddings");
    if path.exists() {
        eprintln!("skip: {path:?} already exists");
        return;
    }
    let (code, stdout, stderr) = run("--json cache stats", None, &[("HOME", "")]);
    assert_eq!(code, 0, "{stderr}{stdout}");
    let body: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(body["data"]["cache_root"], "/.cache/scm/embeddings");
    assert_eq!(body["data"]["n_entries"], 0);
    assert_eq!(body["data"]["oldest_access"], Value::Null);
    assert!(!path.exists(), "stats must not create the default cache");
    let (code, human, stderr) = run("cache stats", None, &[("HOME", "")]);
    assert_eq!(code, 0, "{stderr}{human}");
    assert!(human.contains("oldest_access\tNone\n") && human.contains("newest_access\tNone\n"), "{human}");
}

#[cfg(unix)]
#[test]
fn readonly_fingerprint_is_exit_7() {
    unsafe extern "C" { fn geteuid() -> u32; }
    if unsafe { geteuid() } == 0 {
        eprintln!("skip: root ignores directory mode");
        return;
    }
    let root = temp("ro");
    let dir = plant(&root, &"ef".repeat(32), "ro", "2000-01-01T00:00:00Z");
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(&dir, fs::Permissions::from_mode(0o555)).unwrap();
    let (code, stdout, stderr) = run("--json cache prune --encoder ro --yes", Some(&root), &[]);
    let body: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(code, 7, "{stderr}{stdout}");
    assert_eq!(body["error"]["code"], "TRAIN_FAILED");
    assert_eq!(body["error"]["message"], "cache prune could not delete matched entries");
    assert_eq!(body["error"]["hint"], "See skipped for each fingerprint");
    assert_eq!(body["error"]["details"]["command"], "cache.prune");
    assert_eq!(body["error"]["details"]["n_removed"], 0);
    assert_eq!(body["error"]["details"]["skipped"][0]["reason"], "EACCES");
    assert!(dir.is_dir());
    let _ = fs::set_permissions(&dir, fs::Permissions::from_mode(0o755));
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn evicting_file_is_enotdir_exit_7() {
    let root = temp("enotdir");
    let name = "ab".repeat(32);
    plant(&root, &name, "old", "2000-01-01T00:00:00Z");
    fs::write(root.join(format!(".evicting-{name}")), b"x").unwrap();
    let (code, stdout, stderr) = run(&format!("--json cache prune --fingerprint {name} --yes"), Some(&root), &[]);
    let body: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(code, 7, "{stderr}{stdout}");
    assert_eq!(body["error"]["details"]["n_removed"], 0);
    assert_eq!(body["error"]["details"]["skipped"][0]["reason"], "ENOTDIR");
    assert_eq!(body["error"]["details"]["skipped"][0]["fingerprint"], name);
    assert!(root.join(&name).is_dir());
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn overflow_size_and_duration_keep_dirs() {
    let root = temp("ovf");
    let (old, new) = ("ab".repeat(32), "cd".repeat(32));
    plant(&root, &old, "old", "2000-01-01T00:00:00Z"); plant(&root, &new, "new", "2099-01-01T00:00:00Z");
    let cases = [
        ("--json cache prune --max-size 17179869184GiB --yes", "", 5), ("--json cache prune --max-size 17179869185GiB --dry-run", "", 5),
        ("--json cache stats", "17179869184GiB", 5), ("--json cache stats", "17179869185GiB", 5),
        ("--json cache prune --older-than 1d --dry-run", "17179869184GiB", 0), ("--json cache prune --older-than 1d --dry-run", "17179869185GiB", 0),
        ("--json cache prune --older-than 99999999999999999999d --yes", "", 5), ("--json cache prune --older-than 18446744073709551615w --dry-run", "", 5),
        ("--json cache prune --older-than 18446744073709551615d --yes", "", 5), ("--json cache prune --older-than 213503982334601d --dry-run", "", 0),
    ];
    for (line, env, expect) in cases {
        let pair = [("SCM_CACHE_MAX_SIZE", env)];
        let (code, stdout, stderr) = run(line, Some(&root), if env.is_empty() { &[] } else { &pair });
        assert_eq!(code, expect, "{line} {env} {stderr}{stdout}");
        if expect == 5 {
            let token = if env.is_empty() { line.split_whitespace().nth(4).unwrap() } else { env };
            let kind = if token.ends_with('d') || token.ends_with('w') { "duration" } else { "size" };
            assert_eq!(serde_json::from_str::<Value>(&stdout).unwrap()["error"]["message"], format!("invalid {kind} '{token}'"));
        } else {
            assert_eq!(serde_json::from_str::<Value>(&stdout).unwrap()["data"]["n_removed"], if env.is_empty() { 0 } else { 1 });
        }
        assert!(root.join(&old).is_dir() && root.join(&new).is_dir(), "{line}");
    }
    let _ = fs::remove_dir_all(&root);
}
}
