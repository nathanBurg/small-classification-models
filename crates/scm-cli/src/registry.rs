use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Component, Path, PathBuf};

use serde::{Serialize, Serializer, ser::SerializeMap};
use serde_json::{Value, json};

const INDEX: &str = "registry.json";
const CORRUPT: &str = "model index is corrupt";
const READ: &str = "could not read the model index";
const WRITE: &str = "could not write the model index";

pub const FIELDS: [&str; 8] = [
    "id",
    "path",
    "task",
    "encoder",
    "metrics",
    "dataset_fingerprint",
    "created_at",
    "parent",
];

#[derive(Serialize)]
pub struct Record {
    pub id: String,
    pub path: String,
    task: String,
    encoder: String,
    #[serde(serialize_with = "serialize_metrics")]
    metrics: BTreeMap<String, f64>,
    dataset_fingerprint: String,
    created_at: String,
    parent: Option<String>,
}

pub fn home() -> PathBuf {
    let raw = std::env::var_os("SCM_HOME");
    match raw.as_deref().map(std::ffi::OsStr::to_str) {
        Some(None) => PathBuf::from(raw.unwrap()),
        Some(Some(raw)) if !raw.trim_matches(python_space).is_empty() => {
            let mut parts = raw.splitn(2, '/');
            let first = parts.next().unwrap_or_default();
            if let Some(user) = first.strip_prefix('~') {
                if let Some(root) = user_home(user) {
                    return root.join(parts.next().unwrap_or_default().trim_start_matches('/'));
                }
            }
            PathBuf::from(raw)
        }
        _ => user_home("")
            .unwrap_or_else(|| PathBuf::from("/"))
            .join(".scm"),
    }
}

fn user_home(user: &str) -> Option<PathBuf> {
    if user.is_empty() {
        #[allow(deprecated)] // Matches HOME with a passwd fallback on Unix.
        return std::env::home_dir();
    }
    #[cfg(unix)]
    {
        use std::ffi::{CStr, CString, OsStr};
        use std::os::unix::ffi::OsStrExt;

        let name = CString::new(user).ok()?;
        // SAFETY: the CLI calls this on its main thread. Copy the passwd entry immediately.
        unsafe {
            let entry = libc::getpwnam(name.as_ptr()).as_ref()?;
            let directory = CStr::from_ptr(entry.pw_dir);
            Some(PathBuf::from(OsStr::from_bytes(directory.to_bytes())))
        }
    }
    #[cfg(not(unix))]
    None
}

pub fn has_index(home: &Path) -> Result<bool, &'static str> {
    match fs::symlink_metadata(home.join(INDEX)) {
        Ok(meta) if meta.is_symlink() => Err(CORRUPT),
        Ok(_) => Ok(true),
        Err(err) if is_missing(&err) => Ok(false),
        Err(_) => Err(READ),
    }
}

pub fn lock(home: &Path) -> io::Result<File> {
    fs::create_dir_all(home)?;
    let mut options = OpenOptions::new();
    options.read(true).write(true).create(true).truncate(false);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let file = options.open(home.join("registry.lock"))?;
    lock_file(&file)?;
    Ok(file)
}

#[cfg(unix)]
fn lock_file(file: &File) -> io::Result<()> {
    use std::os::fd::AsRawFd;
    loop {
        // SAFETY: the descriptor is kept open by the caller until the operation finishes.
        if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX) } == 0 {
            return Ok(());
        }
        let error = io::Error::last_os_error();
        if error.kind() != io::ErrorKind::Interrupted {
            return Err(error);
        }
    }
}

#[cfg(not(unix))]
fn lock_file(_: &File) -> io::Result<()> {
    Err(io::Error::from(io::ErrorKind::Unsupported))
}

pub fn read(home: &Path) -> Result<Vec<Record>, &'static str> {
    if !has_index(home)? {
        return Ok(Vec::new());
    }
    let index = home.join(INDEX);
    let body = read_text(&index).map_err(|_| if index.is_symlink() { CORRUPT } else { READ })?;
    let value: Value = serde_json::from_str(&body).map_err(|_| CORRUPT)?;
    let schema = &value["schema_version"];
    if schema.as_f64() != Some(1.0) && schema.as_bool() != Some(true) {
        return Err(CORRUPT);
    }
    let mut seen = HashSet::new();
    let mut rows = Vec::new();
    for item in value["models"].as_array().ok_or(CORRUPT)? {
        let row = record(item).map_err(|_| CORRUPT)?;
        if !seen.insert(row.id.clone()) {
            return Err(CORRUPT);
        }
        rows.push(row);
    }
    sort_rows(&mut rows);
    Ok(rows)
}

fn sort_rows(rows: &mut [Record]) {
    rows.sort_unstable_by(|a, b| (&a.created_at, &a.id).cmp(&(&b.created_at, &b.id)));
}

fn record(value: &Value) -> Result<Record, &'static str> {
    let id = value["id"]
        .as_str()
        .filter(|s| valid_id(s))
        .ok_or("manifest artifact_id is missing or invalid")?;
    let path = value["path"]
        .as_str()
        .filter(|s| resolved_path(s))
        .ok_or("manifest path is missing or invalid")?;
    let field = |key: &str| {
        value[key]
            .as_str()
            .filter(|s| valid_text(s))
            .map(str::to_owned)
            .ok_or("manifest task, encoder, or dataset version is missing or invalid")
    };
    let (task, encoder, dataset_fingerprint) = (
        field("task")?,
        field("encoder")?,
        field("dataset_fingerprint")?,
    );
    let created_at = value["created_at"]
        .as_str()
        .filter(|s| scm_cache::created_at_ok(s).is_ok())
        .ok_or("manifest created_at is invalid")?;
    let invalid_metrics = "manifest metrics.val is invalid";
    let mut metrics = BTreeMap::new();
    for (key, value) in value["metrics"].as_object().ok_or(invalid_metrics)? {
        let number = value
            .as_f64()
            .filter(|n| n.is_finite() && valid_text(key))
            .ok_or(invalid_metrics)?;
        metrics.insert(key.clone(), number);
    }
    let parent = match &value["parent"] {
        Value::Null => None,
        Value::String(s) if valid_id(s) => Some(s.clone()),
        _ => return Err("parent id is invalid"),
    };
    Ok(Record {
        id: id.into(),
        path: path.into(),
        task,
        encoder,
        metrics,
        dataset_fingerprint,
        created_at: created_at.into(),
        parent,
    })
}

fn valid_id(s: &str) -> bool {
    s.len() <= 201
        && s.as_bytes().first().is_some_and(u8::is_ascii_alphanumeric)
        && s.bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c))
}

fn python_space(c: char) -> bool {
    c.is_whitespace() || ('\x1c'..='\x1f').contains(&c)
}

fn valid_text(s: &str) -> bool {
    !s.trim_matches(python_space).is_empty() && s.chars().count() <= 200 && !s.contains('\0')
}

fn resolved_path(s: &str) -> bool {
    let path = Path::new(s);
    path.is_absolute()
        && !s.contains('\0')
        && (!cfg!(unix) || !s.starts_with("//") || s.starts_with("///"))
        && resolve(path, 0).is_ok_and(|resolved| resolved == path)
}

// Resolve links and '..' even when the model directory has disappeared.
fn resolve(path: &Path, links: u8) -> io::Result<PathBuf> {
    if links == 40 {
        return Err(io::Error::from(io::ErrorKind::InvalidInput));
    }
    let mut resolved = PathBuf::new();
    for part in path.components() {
        match part {
            Component::ParentDir => {
                resolved.pop();
            }
            Component::Normal(name) => {
                resolved.push(name);
                match fs::read_link(&resolved) {
                    Ok(target) => {
                        resolved.pop();
                        resolved = resolve(&resolved.join(target), links + 1)?;
                    }
                    Err(err) if is_missing(&err) || err.kind() == io::ErrorKind::InvalidInput => {}
                    Err(err) => return Err(err),
                }
            }
            _ => resolved.push(part),
        }
    }
    Ok(resolved)
}

pub fn register(directory: &Path, home: &Path, parent: Option<&str>) -> Result<(), &'static str> {
    let directory: PathBuf = directory.components().collect();
    if directory.is_symlink() || !directory.is_dir() {
        return Err("model directory is missing");
    }
    let manifest = directory.join("manifest.json");
    if manifest.is_symlink() || !manifest.is_file() {
        return Err("manifest.json not found in the model directory");
    }
    let message = "could not read manifest.json";
    let payload: Value =
        serde_json::from_str(&read_text(&manifest).map_err(|_| message)?).map_err(|_| message)?;
    if !payload.is_object() {
        return Err("manifest.json must be an object");
    }
    if payload["created_at"]
        .as_str()
        .is_none_or(|s| scm_cache::created_at_ok(s).is_err())
    {
        return Err("manifest created_at is invalid");
    }
    let path = directory
        .canonicalize()
        .map_err(|_| "manifest path is missing or invalid")?;
    let path = path.to_str().ok_or("manifest path is missing or invalid")?;
    let row = record(&json!({
        "id": payload["artifact_id"], "path": path, "task": payload["task"]["type"],
        "encoder": payload["encoders"][0]["name"], "metrics": payload["metrics"]["val"],
        "dataset_fingerprint": payload["dataset"]["version"], "created_at": payload["created_at"], "parent": parent,
    }))?;
    let _lock = lock(home).map_err(|_| WRITE)?;
    let mut rows = read(home)?;
    rows.retain(|old| old.id != row.id);
    rows.push(row);
    write(home, &mut rows)
}

pub fn float_repr(number: f64) -> String {
    let mut buffer = ryu::Buffer::new();
    let text = buffer.format_finite(number);
    if let Some((mantissa, exponent)) = text.split_once('e') {
        let exponent: i32 = exponent.parse().expect("Ryu emits a decimal exponent");
        return format!("{mantissa}e{exponent:+03}");
    }
    // Ryu keeps exponent -5 in fixed notation, while Python uses scientific notation.
    let unsigned = text.trim_start_matches('-');
    if let Some(digits) = unsigned.strip_prefix("0.0000") {
        if let Some(first) = digits.as_bytes().first().filter(|&&c| c != b'0') {
            let sign = if number.is_sign_negative() { "-" } else { "" };
            let tail = &digits[1..];
            let dot = if tail.is_empty() { "" } else { "." };
            return format!("{sign}{}{dot}{tail}e-05", char::from(*first));
        }
    }
    text.into()
}

fn serialize_metrics<S: Serializer>(
    metrics: &BTreeMap<String, f64>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    let mut map = serializer.serialize_map(Some(metrics.len()))?;
    for (key, &number) in metrics {
        let value = serde_json::value::RawValue::from_string(float_repr(number))
            .map_err(serde::ser::Error::custom)?;
        map.serialize_entry(key, &value)?;
    }
    map.end()
}

pub fn write(home: &Path, rows: &mut [Record]) -> Result<(), &'static str> {
    sort_rows(rows);
    #[derive(Serialize)]
    struct Index<'a> {
        schema_version: u8,
        models: &'a [Record],
    }
    let text = serde_json::to_string_pretty(&Index {
        schema_version: 1,
        models: rows,
    })
    .map_err(|_| WRITE)?;
    let mut body = Vec::with_capacity(text.len() + 1);
    for unit in text.encode_utf16() {
        if unit >= 0x7f {
            write!(body, "\\u{unit:04x}").map_err(|_| WRITE)?;
        } else {
            body.push(unit as u8);
        }
    }
    body.push(b'\n');
    scm_core::durable::atomic_replace_bytes(home.join(INDEX), &body).map_err(|_| WRITE)
}

fn read_text(path: &Path) -> io::Result<String> {
    let mut text = String::new();
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW);
    }
    options.open(path)?.read_to_string(&mut text)?;
    Ok(text)
}

fn is_missing(err: &io::Error) -> bool {
    matches!(
        err.kind(),
        io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
    )
}

pub fn delete_tree(home: &Path, record: &Record) -> Result<(), &'static str> {
    const WRONG_MODEL: &str = "refusing to delete a path that is not this model";
    const WRONG_DIR: &str = "refusing to delete a path that is not a model directory";
    const SYMLINK: &str = "refusing to delete a symlinked model directory";
    const DELETE: &str = "could not delete the model directory";
    let normalized: PathBuf = Path::new(&record.path).components().collect();
    let path = normalized.as_path();
    if !resolved_path(&record.path) {
        return Err(WRONG_MODEL);
    }
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.is_symlink() => return Err(SYMLINK),
        Ok(meta) if !meta.is_dir() => return Err(WRONG_DIR),
        Ok(_) => {}
        Err(err) if is_missing(&err) => return Ok(()),
        Err(_) => return Err(DELETE),
    }
    let index_home = home.canonicalize().map_err(|_| DELETE)?;
    let user_home = user_home("").and_then(|home| home.canonicalize().ok());
    if path.parent().is_none() || path == index_home || user_home.as_deref() == Some(path) {
        return Err("refusing to delete the home directory");
    }
    if index_home.starts_with(path) {
        return Err("refusing to delete a directory that contains the model index");
    }
    let manifest = path.join("manifest.json");
    if manifest.is_symlink() || !manifest.is_file() {
        return Err(WRONG_DIR);
    }
    let text = read_text(&manifest).map_err(|_| WRONG_MODEL)?;
    let model = scm_models::load_manifest(&text).map_err(|_| WRONG_MODEL)?;
    if model.artifact_id != record.id {
        return Err(WRONG_MODEL);
    }
    if path.is_symlink() {
        return Err(SYMLINK);
    }
    // remove_dir_all does not follow symbolic links in the directory tree.
    fs::remove_dir_all(path).map_err(|_| DELETE)
}
