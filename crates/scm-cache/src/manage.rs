//! Cache-root inventory and prune. Selection matches `cache_stats` / `cache_prune`.

use crate::{EmbeddingCache, Error, Usage, created_at_ok, hex64, python_strip};
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::fs;
#[cfg(unix)]
use std::fs::OpenOptions;
#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;
#[cfg(unix)]
use std::os::unix::io::AsRawFd;
use std::path::Path;
const DEFAULT_MAX_BYTES: u64 = 10 * 1024 * 1024 * 1024;
#[cfg(unix)]
const LOCK_EX: i32 = 2;
#[cfg(unix)]
const LOCK_NB: i32 = 4;
#[cfg(unix)]
const LOCK_UN: i32 = 8;
#[cfg(unix)]
unsafe extern "C" {
    fn flock(fd: i32, operation: i32) -> i32;
}
#[derive(Clone, Serialize)]
struct Row {
    fingerprint: String,
    encoder: Option<String>,
    n_entries: u64,
    n_shards: u64,
    size_bytes: u64,
    dim: Option<u32>,
    last_access: Option<String>,
}

pub fn parse_size(text: &str) -> Result<u64, Error> {
    let trimmed = python_strip(text);
    let (digits, shift) = split_size(trimmed).ok_or_else(|| invalid_size(text))?;
    let number: u64 = digits.parse().map_err(|_| invalid_size(text))?;
    number.checked_mul(1u64 << shift).ok_or_else(|| invalid_size(text))
}
pub fn parse_duration(text: &str) -> Result<u64, Error> {
    let trimmed = python_strip(text);
    let bytes = trimmed.as_bytes();
    if bytes.len() < 2 || !bytes[..bytes.len() - 1].iter().all(|byte| byte.is_ascii_digit()) {
        return Err(invalid_duration(text));
    }
    let number: u64 = trimmed[..trimmed.len() - 1].parse().map_err(|_| invalid_duration(text))?;
    let scale = match bytes[bytes.len() - 1] {
        b's' => 1,
        b'm' => 60,
        b'h' => 3600,
        b'd' => 86_400,
        _ => return Err(invalid_duration(text)),
    };
    number.checked_mul(scale).ok_or_else(|| invalid_duration(text))
}
pub fn cache_max_bytes() -> Result<u64, Error> {
    match std::env::var("SCM_CACHE_MAX_SIZE") {
        Ok(value) if !python_strip(&value).is_empty() => parse_size(&value),
        _ => Ok(DEFAULT_MAX_BYTES),
    }
}
pub fn cache_stats(root: &Path) -> Result<Value, Error> {
    let rows = inventory(root)?;
    let stamps: Vec<&str> = rows.iter().filter_map(|row| row.last_access.as_deref()).collect();
    let body = json!({
        "cache_root": absolute(root),
        "n_entries": rows.iter().map(|row| row.n_entries).sum::<u64>(),
        "n_fingerprints": rows.len() as u64,
        "size_bytes": rows.iter().map(|row| row.size_bytes).sum::<u64>(),
        "oldest_access": stamps.iter().min().copied(),
        "newest_access": stamps.iter().max().copied(),
        "max_size_bytes": cache_max_bytes()?,
        "fingerprints": rows,
    });
    Ok(body)
}

pub fn cache_prune(
    root: &Path,
    older_than: Option<&str>,
    max_size: Option<&str>,
    encoder: Option<&str>,
    fingerprint: Option<&str>,
    dry_run: bool,
) -> Result<Value, Error> {
    if older_than.is_none() && max_size.is_none() && encoder.is_none() && fingerprint.is_none() {
        return Err(Error::invalid("prune needs --older-than, --max-size, --encoder, or --fingerprint"));
    }
    if encoder.is_some_and(|name| python_strip(name).is_empty()) {
        return Err(Error::invalid("encoder must be a non-empty string"));
    }
    let rows = inventory(root)?;
    let total = rows.iter().map(|row| row.size_bytes).sum::<u64>();
    let cutoff = match older_than {
        Some(text) => Some(cutoff_stamp(parse_duration(text)?)?),
        None => None,
    };
    let limit = max_size.map(parse_size).transpose()?;
    let fingerprint = fingerprint.map(|value| hex64(value, "fingerprint")).transpose()?;
    let victims = select(&rows, encoder, fingerprint.as_deref(), cutoff.as_deref(), limit, total);
    let mut removed = Vec::new();
    let mut skipped = Vec::new();
    for row in victims {
        if dry_run {
            removed.push(row);
            continue;
        }
        match evict(root, &row.fingerprint).as_str() {
            "ok" => removed.push(row),
            "locked" | "miss" => {}
            reason => skipped.push(json!({"fingerprint": row.fingerprint, "reason": reason})),
        }
    }
    Ok(json!({
        "cache_root": absolute(root),
        "dry_run": dry_run,
        "n_removed": removed.len() as u64,
        "bytes_removed": removed.iter().map(|row| row.size_bytes).sum::<u64>(),
        "n_entries_removed": removed.iter().map(|row| row.n_entries).sum::<u64>(),
        "removed": removed,
        "skipped": skipped,
    }))
}
fn split_size(text: &str) -> Option<(&str, u32)> {
    let bytes = text.as_bytes();
    let digits = bytes.iter().take_while(|byte| byte.is_ascii_digit()).count();
    if digits == 0 {
        return None;
    }
    let rest = &text[digits..];
    if rest.is_empty() {
        return Some((&text[..digits], 0));
    }
    let shift = match rest.as_bytes().first()?.to_ascii_lowercase() {
        b'k' => 10,
        b'm' => 20,
        b'g' => 30,
        b't' => 40,
        _ => return None,
    };
    let suffix = &rest[1..];
    if suffix.eq_ignore_ascii_case("ib") || suffix.eq_ignore_ascii_case("b") {
        return Some((&text[..digits], shift));
    }
    None
}
fn invalid_size(text: &str) -> Error {
    Error::invalid(format!("invalid size '{text}'"))
}
fn invalid_duration(text: &str) -> Error {
    Error::invalid(format!("invalid duration '{text}'"))
}

fn inventory(root: &Path) -> Result<Vec<Row>, Error> {
    clear_evicting(root);
    if !root.is_dir() {
        return Ok(Vec::new());
    }
    let mut names = Vec::new();
    for entry in fs::read_dir(root).map_err(|err| Error::io(root, &err))? {
        let entry = entry.map_err(|err| Error::io(root, &err))?;
        if fingerprint_entry(&entry.path()) {
            if let Some(name) = entry.file_name().to_str().map(str::to_string) {
                names.push(name);
            }
        }
    }
    names.sort();
    let mut rows = Vec::with_capacity(names.len());
    for name in names {
        let dir = root.join(&name);
        let usage = EmbeddingCache::open(root, &name).ok().and_then(|cache| cache.usage().ok());
        let Usage {
            n_entries,
            n_shards,
            size_bytes,
            dim,
        } = usage.unwrap_or(Usage {
            n_entries: 0,
            n_shards: 0,
            size_bytes: 0,
            dim: None,
        });
        rows.push(Row {
            fingerprint: name,
            encoder: encoder_of(&dir),
            n_entries,
            n_shards,
            size_bytes,
            dim,
            last_access: read_access(&dir),
        });
    }
    Ok(rows)
}
fn fingerprint_entry(path: &Path) -> bool {
    let Ok(meta) = fs::symlink_metadata(path) else {
        return false;
    };
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return false;
    }
    let Some(name) = path.file_name().and_then(|text| text.to_str()) else {
        return false;
    };
    name.len() == 64
        && name.bytes().all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
        && (path.join("spec.json").is_file() || path.join("shards").is_dir())
}
fn encoder_of(dir: &Path) -> Option<String> {
    let text = fs::read_to_string(dir.join("spec.json")).ok()?;
    let value: Value = serde_json::from_str(&text).ok()?;
    value.get("name")?.as_str().filter(|name| !name.is_empty()).map(str::to_string)
}
fn read_access(dir: &Path) -> Option<String> {
    let mut file = fs::File::open(dir.join("access.json")).ok()?;
    let mut buf = [0u8; 256];
    let n = std::io::Read::read(&mut file, &mut buf).ok()?;
    let text = std::str::from_utf8(&buf[..n]).ok()?;
    let value: Value = serde_json::from_str(text).ok()?;
    let stamp = value.get("last_access")?.as_str()?;
    created_at_ok(stamp).ok()?;
    Some(stamp.to_string())
}
fn select(
    rows: &[Row],
    encoder: Option<&str>,
    fingerprint: Option<&str>,
    cutoff: Option<&str>,
    max_size: Option<u64>,
    total: u64,
) -> Vec<Row> {
    let pool: Vec<&Row> = rows
        .iter()
        .filter(|row| fingerprint.is_none_or(|fp| row.fingerprint == fp))
        .filter(|row| encoder.is_none_or(|name| row.encoder.as_deref() == Some(name)))
        .collect();
    if cutoff.is_none() && max_size.is_none() {
        let mut chosen: Vec<Row> = pool.into_iter().cloned().collect();
        chosen.sort_by(by_age);
        return chosen;
    }
    let mut chosen = Vec::new();
    let mut seen = BTreeSet::new();
    if let Some(cutoff) = cutoff {
        for row in &pool {
            if row.last_access.as_deref().unwrap_or("") < cutoff {
                seen.insert(row.fingerprint.clone());
                chosen.push((*row).clone());
            }
        }
    }
    if let Some(limit) = max_size {
        let mut removed = chosen.iter().map(|row| row.size_bytes).sum::<u64>();
        let mut ordered = pool;
        ordered.sort_by(|left, right| by_age(left, right));
        for row in ordered {
            if total.saturating_sub(removed) <= limit {
                break;
            }
            if !seen.insert(row.fingerprint.clone()) {
                continue;
            }
            removed += row.size_bytes;
            chosen.push(row.clone());
        }
    }
    chosen.sort_by(by_age);
    chosen
}
fn by_age(left: &Row, right: &Row) -> std::cmp::Ordering {
    (left.last_access.as_deref().unwrap_or(""), left.fingerprint.as_str())
        .cmp(&(right.last_access.as_deref().unwrap_or(""), right.fingerprint.as_str()))
}
fn cutoff_stamp(seconds: u64) -> Result<String, Error> {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    Ok(match now.checked_sub(seconds) {
        Some(secs) => format_utc(secs),
        None => "0000-01-01T00:00:00Z".to_string(),
    })
}
fn format_utc(secs: u64) -> String {
    let z = secs / 86_400 + 719_468;
    let era = z / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if month <= 2 { y + 1 } else { y };
    let clock = secs % 86_400;
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        clock / 3600,
        (clock % 3600) / 60,
        clock % 60
    )
}
fn absolute(path: &Path) -> String {
    fs::canonicalize(path)
        .or_else(|_| std::path::absolute(path))
        .unwrap_or_else(|_| path.to_path_buf())
        .display()
        .to_string()
}
fn clear_evicting(root: &Path) {
    let Ok(entries) = fs::read_dir(root) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        if name.starts_with(".evicting-") && path.is_dir() && !path.symlink_metadata().is_ok_and(|m| m.file_type().is_symlink()) {
            let _ = fs::remove_dir_all(path);
        }
    }
}

fn evict(root: &Path, name: &str) -> String {
    let dir = root.join(name);
    if !dir.is_dir() {
        return "miss".to_string();
    }
    #[cfg(unix)]
    let outcome = evict_unix(root, &dir, name);
    #[cfg(not(unix))]
    let outcome = match fs::remove_dir_all(&dir) {
        Ok(()) => "ok".to_string(),
        Err(err) => keep_reason(&err),
    };
    outcome
}
#[cfg(unix)]
fn evict_unix(root: &Path, dir: &Path, name: &str) -> String {
    let file = match OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .mode(0o600)
        .open(dir.join(".lock"))
    {
        Ok(file) => file,
        Err(err) => return keep_reason(&err),
    };
    if unsafe { flock(file.as_raw_fd(), LOCK_EX | LOCK_NB) } != 0 {
        return keep_reason(&std::io::Error::last_os_error());
    }
    let trash = root.join(format!(".evicting-{name}"));
    let renamed = fs::rename(dir, &trash);
    unsafe { flock(file.as_raw_fd(), LOCK_UN) };
    if let Err(err) = renamed {
        return keep_reason(&err);
    }
    let _ = fs::remove_dir_all(trash);
    "ok".to_string()
}
// ENOENT (2) is `miss`. EAGAIN is `locked` (Linux 11, macOS 35). Linux 35 is EDEADLK.
#[cfg(any(target_os = "linux", target_os = "macos"))]
#[rustfmt::skip]
const ERRNO_NAMES: &[(i32, &str)] = &[
    (1, "EPERM"), (5, "EIO"), (13, "EACCES"), (16, "EBUSY"), (17, "EEXIST"), (18, "EXDEV"),
    (20, "ENOTDIR"), (21, "EISDIR"), (22, "EINVAL"), (28, "ENOSPC"), (30, "EROFS"),
    #[cfg(target_os = "linux")] (36, "ENAMETOOLONG"), #[cfg(target_os = "linux")] (39, "ENOTEMPTY"),
    #[cfg(target_os = "linux")] (40, "ELOOP"), #[cfg(target_os = "linux")] (122, "EDQUOT"),
    #[cfg(target_os = "macos")] (62, "ELOOP"), #[cfg(target_os = "macos")] (63, "ENAMETOOLONG"),
    #[cfg(target_os = "macos")] (66, "ENOTEMPTY"), #[cfg(target_os = "macos")] (69, "EDQUOT"),
];
#[cfg(not(any(target_os = "linux", target_os = "macos")))]
const ERRNO_NAMES: &[(i32, &str)] = &[];

fn keep_reason(err: &std::io::Error) -> String {
    match err.raw_os_error() {
        Some(2) => "miss",
        #[cfg(target_os = "linux")]
        Some(11) => "locked",
        #[cfg(target_os = "macos")]
        Some(35) => "locked",
        Some(code) => errno_name(code),
        None => "EIO",
    }
    .to_string()
}

fn errno_name(code: i32) -> &'static str {
    ERRNO_NAMES.iter().find(|row| row.0 == code).map(|row| row.1).unwrap_or("EIO")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    #[test]
    fn size_duration_and_fixture_stats() {
        assert_eq!(parse_size("10GiB").unwrap(), 10 * 1024u64.pow(3));
        assert_eq!(parse_size("10GB").unwrap(), parse_size("10KiB").unwrap() << 20);
        assert_eq!(parse_size("12").unwrap(), 12);
        assert!(parse_size("nope").unwrap_err().to_string().contains("invalid size 'nope'"));
        assert!(parse_size("17179869184GiB").is_err());
        assert_eq!(parse_duration("7d").unwrap(), 7 * 86_400);
        assert!(parse_duration("30S").is_err());
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/cache");
        let stats = cache_stats(&root).unwrap();
        assert_eq!(stats["n_entries"], 2);
        assert_eq!(stats["fingerprints"][0]["encoder"], "b1a-cache");
        assert_eq!(stats["fingerprints"][0]["last_access"], "2026-01-15T12:00:00Z");
        assert_eq!(stats["max_size_bytes"], DEFAULT_MAX_BYTES);
    }
    #[test]
    fn prune_orders_older_than_before_newer() {
        let root = std::env::temp_dir().join(format!("scm-prune-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        plant(&root, &"ab".repeat(32), "old", "2000-01-01T00:00:00Z");
        plant(&root, &"cd".repeat(32), "new", "2099-01-01T00:00:00Z");
        let preview = cache_prune(&root, Some("1d"), None, None, None, true).unwrap();
        assert_eq!(preview["n_removed"], 1);
        assert_eq!(preview["removed"][0]["encoder"], "old");
        assert!(root.join("ab".repeat(32)).is_dir());
        let _ = fs::remove_dir_all(&root);
    }
    #[test]
    fn errno_table_names_and_linux_deadlock() {
        let reason = |code| keep_reason(&std::io::Error::from_raw_os_error(code));
        assert_eq!(reason(2), "miss");
        assert_eq!(keep_reason(&std::io::Error::new(std::io::ErrorKind::Other, "none")), "EIO");
        for (code, name) in ERRNO_NAMES {
            assert_eq!(reason(*code), *name, "{code}");
        }
        #[cfg(target_os = "linux")]
        assert_eq!([reason(11), reason(35)], [String::from("locked"), String::from("EIO")]);
        #[cfg(target_os = "macos")]
        assert_eq!(reason(35), "locked");
    }
    fn plant(root: &Path, name: &str, encoder: &str, stamp: &str) {
        let dir = root.join(name);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("spec.json"), format!(r#"{{"name":"{encoder}"}}"#)).unwrap();
        fs::write(dir.join("access.json"), format!(r#"{{"last_access":"{stamp}"}}"#)).unwrap();
    }
}
