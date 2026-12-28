//! Content-addressed embedding cache. Layout matches `python/scm/embeddings/cache.py`.
//!
//! Readers scan `shards/part-<ULID>.safetensors` and ignore `index.json`. The earliest
//! shard name wins. `keys` are raw `content_sha256` bytes; the embedding key is not stored.

mod error;
mod manage;
mod shard;

use crate::error::inv;
pub use error::Error;
pub use manage::{cache_prune, cache_stats, parse_duration, parse_size};
use scm_core::{EncoderSpec, python_strip};
pub use scm_core::{cache_key as embedding_key, content_hash_bytes as hash_bytes, content_hash_text as hash_text};
pub use shard::encode as encode_shard;
use shard::{read_keys, read_vector};
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;
#[cfg(unix)]
use std::os::unix::io::AsRawFd;
#[cfg(windows)]
use std::os::windows::io::AsRawHandle;

const ULID: &[u8] = b"0123456789ABCDEFGHJKMNPQRSTVWXYZ";
#[cfg(unix)]
const LOCK_SH: i32 = 1;
#[cfg(unix)]
const LOCK_UN: i32 = 8;
const SCAN_ATTEMPTS: u32 = 8;
/// High dword of Python's `_WIN32_LOCK_BYTES` (`-0x10000`). The low dword is 0, so the
/// locked length is `0xFFFF0000_00000000` bytes, matching pywin32 and portalocker.
#[cfg(windows)]
const WIN_LOCK_HIGH: u32 = 0xFFFF_0000;
static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);
static NEXT_ULID: Mutex<u128> = Mutex::new(0);

#[cfg(unix)]
unsafe extern "C" {
    fn flock(fd: i32, operation: i32) -> i32;
}

#[cfg(not(any(unix, windows)))]
compile_error!("scm-cache locks are implemented for unix and windows");

pub struct Put<'a> {
    pub backend: &'a str,
    pub backend_version: &'a str,
    pub created_at: &'a str,
    pub shard_id: Option<&'a str>,
}

/// One fingerprint directory under a cache root (`<root>/<fingerprint>/`).
pub struct EmbeddingCache {
    root: PathBuf,
    fingerprint: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Usage {
    pub n_entries: u64,
    pub n_shards: u64,
    pub size_bytes: u64,
    pub dim: Option<u32>,
}

type Key = [u8; 32];
type Located = HashMap<Key, (usize, usize)>;
type Fresh = Vec<(Key, Vec<f32>)>;

struct Listing {
    names: Vec<String>,
    views: Vec<shard::View>,
    rows: Located,
}

pub fn default_cache_root() -> PathBuf {
    match std::env::var("SCM_CACHE_DIR") {
        Ok(value) if !value.is_empty() => expand_home(&value),
        _ => home_dir().join(".cache/scm/embeddings"),
    }
}

pub fn cache_root(value: &str) -> PathBuf {
    if value.is_empty() {
        default_cache_root()
    } else {
        expand_home(value)
    }
}

impl EmbeddingCache {
    /// `cache_root` is the parent of `<fingerprint>/`, the same `root` Python takes.
    pub fn open(cache_root: &Path, fingerprint: &str) -> Result<Self, Error> {
        let fingerprint = hex64(fingerprint, "fingerprint")?;
        Ok(Self {
            root: cache_root.join(&fingerprint),
            fingerprint,
        })
    }

    pub fn fingerprint(&self) -> &str {
        &self.fingerprint
    }

    /// Unique vectors, shard count, shard-file bytes, and vector dim.
    /// `dim` is `None` when the directory has no shards.
    pub fn usage(&self) -> Result<Usage, Error> {
        let listing = self.locate()?;
        let mut size_bytes = 0u64;
        for name in &listing.names {
            let path = self.shard(name);
            size_bytes += path.metadata().map(|meta| meta.len()).unwrap_or(0);
        }
        Ok(Usage {
            n_entries: listing.rows.len() as u64,
            n_shards: listing.names.len() as u64,
            size_bytes,
            dim: listing.views.first().map(|view| view.dim as u32),
        })
    }

    /// Vectors in request order. A missing key is `None`. Repeated keys repeat the row.
    pub fn get_many(&self, keys: &[&str]) -> Result<Vec<Option<Vec<f32>>>, Error> {
        let wanted = keys.iter().map(|key| decode_hex(key)).collect::<Result<Vec<_>, _>>()?;
        retry(|| {
            let listing = self.locate()?;
            let mut open: HashMap<usize, File> = HashMap::new();
            let mut out = Vec::with_capacity(wanted.len());
            for key in &wanted {
                let Some(&(index, row)) = listing.rows.get(key) else {
                    out.push(None);
                    continue;
                };
                if let Entry::Vacant(slot) = open.entry(index) {
                    let path = self.shard(&listing.names[index]);
                    slot.insert(File::open(&path).map_err(|err| Error::io(&path, &err))?);
                }
                let path = self.shard(&listing.names[index]);
                out.push(Some(read_vector(open.get_mut(&index).unwrap(), &path, &listing.views[index], row)?));
            }
            Ok(out)
        })
    }

    pub fn put_many(&self, items: &[(&str, &[f32])], put: &Put<'_>) -> Result<Option<PathBuf>, Error> {
        if items.is_empty() {
            return Ok(None);
        }
        if put.backend.is_empty() || put.backend_version.is_empty() {
            inv!("backend and backend_version are required");
        }
        let _lock = Lock::shared(&self.root)?;
        let dim = self
            .spec_dim()?
            .ok_or_else(|| Error::invalid("put_many requires an EncoderSpec or spec.json"))?;
        let listing = retry(|| self.locate())?;
        let fresh = fresh_rows(items, dim, &listing.rows)?;
        if fresh.is_empty() {
            return Ok(None);
        }
        let mut keys = Vec::with_capacity(fresh.len());
        let mut flat = Vec::with_capacity(fresh.len() * dim);
        for (key, vector) in &fresh {
            keys.push(*key);
            flat.extend(vector);
        }
        let bytes = encode_shard(
            &self.fingerprint,
            put.backend,
            put.backend_version,
            put.created_at,
            dim,
            &keys,
            &flat,
        )?;
        let path = self.publish_shard(put.shard_id, &bytes)?;
        if let Err(err) = write_index(&self.root, &self.fingerprint) {
            eprintln!("scm-cache: could not rewrite index.json ({err}); scanning shards instead");
        }
        Ok(Some(path))
    }

    fn publish_shard(&self, shard_id: Option<&str>, bytes: &[u8]) -> Result<PathBuf, Error> {
        let mut explicit = None;
        if let Some(id) = shard_id {
            if !shard_id_ok(id) {
                inv!("shard_id must be a 26-character ULID starting with 0-7");
            }
            explicit = Some(id.to_string());
        }
        let mut last = None;
        for _ in 0..5 {
            let id = match &explicit {
                Some(id) => id.clone(),
                None => fresh_ulid()?,
            };
            let path = self.shard(&format!("part-{id}.safetensors"));
            match publish_shard(&path, bytes) {
                Ok(()) => return Ok(path),
                Err(err) if explicit.is_some() => return Err(err),
                Err(err) => last = Some(err),
            }
        }
        Err(last.unwrap_or_else(|| Error::invalid("could not allocate a shard id")))
    }

    fn shard(&self, name: &str) -> PathBuf {
        self.root.join("shards").join(name)
    }

    fn locate(&self) -> Result<Listing, Error> {
        #[cfg(test)]
        LOCATE_CALLS.with(|cell| cell.set(cell.get() + 1));
        let mut listing = Listing {
            names: Vec::new(),
            views: Vec::new(),
            rows: HashMap::new(),
        };
        let spec_dim = self.spec_dim()?;
        let mut seen = spec_dim;
        for path in shard_paths(&self.root)? {
            let (view, keys) = read_keys(&path)?;
            #[cfg(test)]
            maybe_drop_shard(&path);
            let label = path.file_name().unwrap().to_string_lossy();
            if view.metadata.get("fingerprint").map(String::as_str) != Some(self.fingerprint.as_str()) {
                inv!("{label} fingerprint does not match this cache");
            }
            if let Some(expected) = seen {
                if view.dim != expected {
                    let kind = if spec_dim.is_some() { "spec.dim" } else { "vector dim" };
                    inv!("{label} vector dim {} does not match {kind} {expected}", view.dim);
                }
            } else {
                seen = Some(view.dim);
            }
            let index = listing.names.len();
            for (row, key) in keys.iter().enumerate() {
                listing.rows.entry(*key).or_insert((index, row));
            }
            listing.names.push(label.into_owned());
            listing.views.push(view);
        }
        Ok(listing)
    }

    fn spec_dim(&self) -> Result<Option<usize>, Error> {
        Ok(self.spec()?.map(|spec| spec.dim as usize))
    }

    /// Read the recorded encoder spec, checking it against this cache's fingerprint.
    pub fn spec(&self) -> Result<Option<EncoderSpec>, Error> {
        let path = self.root.join("spec.json");
        let text = match fs::read_to_string(&path) {
            Ok(text) => text,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(err) => return Err(Error::io(&path, &err)),
        };
        let spec: EncoderSpec = serde_json::from_str(&text).map_err(|_| Error::invalid("spec.json is invalid"))?;
        if spec.fingerprint().map_err(|err| Error::invalid(err.to_string()))? != self.fingerprint {
            inv!("spec.json fingerprint does not match this cache");
        }
        Ok(Some(spec))
    }
}

fn fresh_rows(items: &[(&str, &[f32])], dim: usize, have: &Located) -> Result<Fresh, Error> {
    let mut batch: HashMap<Key, Vec<u32>> = HashMap::new();
    let mut out = Vec::new();
    for (raw, vector) in items {
        let key = decode_hex(raw)?;
        if vector.len() != dim {
            inv!("vector dim {} does not match spec.dim {dim}", vector.len());
        }
        if vector.iter().any(|value| !value.is_finite()) {
            inv!("vector must be finite");
        }
        let bits: Vec<u32> = vector.iter().map(|value| value.to_bits()).collect();
        if let Some(prior) = batch.get(&key) {
            if prior != &bits {
                inv!("duplicate content_sha256 in put_many differs: {}", hex::encode(key));
            }
            continue;
        }
        batch.insert(key, bits);
        if !have.contains_key(&key) {
            out.push((key, (*vector).to_vec()));
        }
    }
    Ok(out)
}

fn retry<T>(mut op: impl FnMut() -> Result<T, Error>) -> Result<T, Error> {
    for attempt in 0..SCAN_ATTEMPTS {
        match op() {
            Err(err) if err.not_found() => {
                std::thread::sleep(Duration::from_millis(2 * u64::from(attempt + 1)));
            }
            other => return other,
        }
    }
    Err(Error::invalid("shard disappeared while scanning the cache"))
}

fn write_index(root: &Path, fingerprint: &str) -> Result<(), Error> {
    let paths = shard_paths(root)?;
    let mut rows = Vec::new();
    for path in &paths {
        let (view, _) = read_keys(path)?;
        let size = path.metadata().map_err(|err| Error::io(path, &err))?.len();
        let name = path.file_name().and_then(|text| text.to_str()).unwrap_or("shard");
        rows.push(format!(
            "    \"{name}\": {{\n      \"count\": {},\n      \"size_bytes\": {size}\n    }}",
            view.count
        ));
    }
    let shards = if rows.is_empty() {
        "{}".to_string()
    } else {
        format!("{{\n{}\n  }}", rows.join(",\n"))
    };
    let body = format!("{{\n  \"schema_version\": 1,\n  \"fingerprint\": \"{fingerprint}\",\n  \"shards\": {shards}\n}}\n");
    scm_core::durable::atomic_replace_text(root.join("index.json"), &body).map_err(|err| {
        if err.io {
            Error::Io {
                kind: std::io::ErrorKind::Other,
                message: err.to_string(),
            }
        } else {
            Error::invalid(err.to_string())
        }
    })
}

fn publish_shard(path: &Path, bytes: &[u8]) -> Result<(), Error> {
    let dir = path.parent().ok_or_else(|| Error::invalid("path has no directory"))?;
    fs::create_dir_all(dir).map_err(|err| Error::io(dir, &err))?;
    let name = path.file_name().and_then(|text| text.to_str()).unwrap_or("shard");
    let tmp = dir.join(format!(
        ".{name}.{}.{}.tmp",
        std::process::id(),
        TEMP_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let result = (|| -> Result<(), Error> {
        let mut file = open_new(&tmp)?;
        file.write_all(bytes).map_err(|err| Error::io(&tmp, &err))?;
        file.sync_all().map_err(|err| Error::io(&tmp, &err))?;
        drop(file);
        fs::hard_link(&tmp, path).map_err(|err| {
            if err.kind() == std::io::ErrorKind::AlreadyExists {
                Error::invalid(format!("shard {name} already exists").replace(".safetensors", ""))
            } else {
                Error::io(path, &err)
            }
        })?;
        fsync_dir(dir)
    })();
    let _ = fs::remove_file(&tmp);
    result
}

fn open_new(path: &Path) -> Result<File, Error> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    options.mode(0o600);
    options.open(path).map_err(|err| Error::io(path, &err))
}

fn fsync_dir(dir: &Path) -> Result<(), Error> {
    // Shard bytes are already `sync_all`'d. Windows `File::open` on a directory fails, so the
    // directory entry itself is not fsynced there; the hard link is still durable.
    #[cfg(windows)]
    {
        let _ = dir;
        Ok(())
    }
    #[cfg(unix)]
    {
        let file = File::open(dir).map_err(|_| Error::invalid(format!("could not open {} for fsync", dir.display())))?;
        file.sync_all()
            .map_err(|_| Error::invalid(format!("could not fsync {}", dir.display())))
    }
}

struct Lock {
    file: File,
    #[cfg(windows)]
    overlapped: windows_sys::Win32::System::IO::OVERLAPPED,
}

impl Lock {
    fn shared(dir: &Path) -> Result<Self, Error> {
        fs::create_dir_all(dir).map_err(|err| Error::io(dir, &err))?;
        let path = dir.join(".lock");
        let mut options = OpenOptions::new();
        // Keep existing lock bytes. Python opens with O_RDWR|O_CREAT and does not truncate.
        options.create(true).truncate(false).read(true).write(true);
        #[cfg(unix)]
        options.mode(0o600);
        let file = options.open(&path).map_err(|err| Error::io(&path, &err))?;
        #[cfg(unix)]
        {
            // SAFETY: `file` owns this descriptor. LOCK_SH blocks until the hold is granted.
            flock_wait(file.as_raw_fd(), LOCK_SH).map_err(|_| Error::invalid("could not lock the cache"))?;
            Ok(Self { file })
        }
        #[cfg(windows)]
        {
            // SAFETY: OVERLAPPED is a plain Win32 struct. All-zero is a valid offset-0 lock.
            let mut overlapped = unsafe { std::mem::zeroed() };
            // SAFETY: `file` owns the handle. Flags 0 is a shared blocking lock. The length is
            // low dword 0 and high dword `0xFFFF0000`, the same range Python locks.
            let ok = unsafe {
                windows_sys::Win32::Storage::FileSystem::LockFileEx(file.as_raw_handle(), 0, 0, 0, WIN_LOCK_HIGH, &mut overlapped)
            };
            if ok == 0 {
                inv!("could not lock the cache");
            }
            Ok(Self { file, overlapped })
        }
    }
}

impl Drop for Lock {
    fn drop(&mut self) {
        #[cfg(unix)]
        {
            // SAFETY: unlocks the descriptor acquired in `shared`. `flock_wait` retries EINTR.
            // A remaining error is ignored because `Drop` cannot report it.
            let _ = flock_wait(self.file.as_raw_fd(), LOCK_UN);
        }
        #[cfg(windows)]
        {
            // SAFETY: unlocks the handle and byte range acquired in `shared` (low 0, high `0xFFFF0000`).
            unsafe {
                windows_sys::Win32::Storage::FileSystem::UnlockFileEx(self.file.as_raw_handle(), 0, 0, WIN_LOCK_HIGH, &mut self.overlapped);
            }
        }
    }
}

#[cfg(unix)]
fn flock_wait(fd: i32, operation: i32) -> std::io::Result<()> {
    loop {
        // SAFETY: `fd` is a live file descriptor owned by `Lock`.
        if unsafe { flock(fd, operation) } == 0 {
            return Ok(());
        }
        let err = std::io::Error::last_os_error();
        if err.kind() != std::io::ErrorKind::Interrupted {
            return Err(err);
        }
    }
}

fn fresh_ulid() -> Result<String, Error> {
    let mut rand = [0u8; 10];
    random_bytes(&mut rand)?;
    let millis = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| elapsed.as_millis() as u64)
        .unwrap_or(0)
        & ((1u64 << 48) - 1);
    let mut raw = [0u8; 16];
    raw[..6].copy_from_slice(&millis.to_be_bytes()[2..]);
    raw[6..].copy_from_slice(&rand);
    let mut next = u128::from_be_bytes(raw);
    let mut guard = NEXT_ULID.lock().unwrap_or_else(|err| err.into_inner());
    if next <= *guard {
        next = guard.saturating_add(1);
    }
    *guard = next;
    drop(guard);
    let mut chars = [0u8; 26];
    for slot in chars.iter_mut().rev() {
        *slot = ULID[(next & 31) as usize];
        next >>= 5;
    }
    let id = String::from_utf8(chars.to_vec()).unwrap_or_default();
    if !shard_id_ok(&id) {
        inv!("generated shard id is not a ULID");
    }
    Ok(id)
}

fn random_bytes(buf: &mut [u8]) -> Result<(), Error> {
    #[cfg(unix)]
    {
        use std::io::Read;
        File::open("/dev/urandom")
            .and_then(|mut file| file.read_exact(buf))
            .map_err(|err| Error::io(Path::new("/dev/urandom"), &err))
    }
    #[cfg(windows)]
    {
        // SAFETY: `BCRYPT_USE_SYSTEM_PREFERRED_RNG` allows a null algorithm handle.
        // `buf` is a live writable slice of `buf.len()` bytes.
        let status = unsafe {
            windows_sys::Win32::Security::Cryptography::BCryptGenRandom(
                std::ptr::null_mut(),
                buf.as_mut_ptr(),
                buf.len() as u32,
                windows_sys::Win32::Security::Cryptography::BCRYPT_USE_SYSTEM_PREFERRED_RNG,
            )
        };
        if status != 0 {
            inv!("could not read random bytes");
        }
        Ok(())
    }
}

fn shard_paths(root: &Path) -> Result<Vec<PathBuf>, Error> {
    let dir = root.join("shards");
    let entries = match fs::read_dir(&dir) {
        Ok(entries) => entries,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(err) => return Err(Error::io(&dir, &err)),
    };
    let mut paths = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|err| Error::io(&dir, &err))?;
        let Some(name) = entry.file_name().to_str().map(str::to_string) else {
            continue;
        };
        if shard_file(&name) && entry.file_type().is_ok_and(|kind| kind.is_file()) {
            paths.push(entry.path());
        }
    }
    paths.sort();
    Ok(paths)
}

fn shard_file(name: &str) -> bool {
    name.strip_prefix("part-")
        .and_then(|rest| rest.strip_suffix(".safetensors"))
        .is_some_and(shard_id_ok)
}

fn shard_id_ok(id: &str) -> bool {
    let bytes = id.as_bytes();
    bytes.len() == 26 && (b'0'..=b'7').contains(&bytes[0]) && bytes[1..].iter().all(|byte| ULID.contains(byte))
}

fn decode_hex(value: &str) -> Result<[u8; 32], Error> {
    let text = hex64(value, "content_sha256")?;
    let mut out = [0u8; 32];
    hex::decode_to_slice(text, &mut out).map_err(|_| Error::invalid("content_sha256 must be 64 hex characters"))?;
    Ok(out)
}

pub(crate) fn hex64(value: &str, label: &str) -> Result<String, Error> {
    let text = python_strip(value).to_ascii_lowercase();
    if text.len() != 64 || !text.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        inv!("{label} must be 64 hex characters");
    }
    Ok(text)
}

/// Validate a UTC timestamp in the shared SCM created-at format.
pub fn created_at_ok(value: &str) -> Result<(), Error> {
    let bytes = value.as_bytes();
    let piece = |range: std::ops::Range<usize>| -> Option<usize> {
        let part = bytes.get(range)?;
        part.iter()
            .all(|c| c.is_ascii_digit())
            .then(|| part.iter().fold(0, |acc, byte| acc * 10 + usize::from(byte - b'0')))
    };
    let year = piece(0..4);
    let month = piece(5..7);
    let day = piece(8..10);
    let leap = year.is_some_and(|year| year % 4 == 0 && (year % 100 != 0 || year % 400 == 0));
    let days = [0, 31, if leap { 29 } else { 28 }, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
    let date = matches!((year, month, day), (Some(y), Some(m), Some(d)) if (1..=9999).contains(&y) && (1..days.len()).contains(&m) && (1..=days[m]).contains(&d));
    let clock = piece(11..13).is_some_and(|h| h <= 23) && piece(14..16).is_some_and(|m| m <= 59) && piece(17..19).is_some_and(|s| s <= 59);
    let marks = bytes.len() == 20
        && bytes[4] == b'-'
        && bytes[7] == b'-'
        && bytes[10] == b'T'
        && bytes[13] == b':'
        && bytes[16] == b':'
        && bytes[19] == b'Z';
    if marks && date && clock {
        return Ok(());
    }
    inv!("created_at must be YYYY-MM-DDTHH:MM:SSZ, got '{value}'");
}

fn expand_home(value: &str) -> PathBuf {
    if value == "~" {
        home_dir()
    } else if let Some(rest) = value.strip_prefix("~/") {
        home_dir().join(rest)
    } else {
        PathBuf::from(value)
    }
}

fn home_dir() -> PathBuf {
    match std::env::var_os("HOME") {
        Some(value) if !value.is_empty() => PathBuf::from(value),
        _ => PathBuf::from("/"),
    }
}

#[cfg(test)]
std::thread_local! {
    static DROP_SHARD_READS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    static LOCATE_CALLS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn maybe_drop_shard(path: &Path) {
    DROP_SHARD_READS.with(|cell| {
        let left = cell.get();
        if left > 0 {
            cell.set(left - 1);
            let _ = fs::remove_file(path);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::retry;

    fn missing() -> super::Error {
        super::Error::io(
            std::path::Path::new("shard"),
            &std::io::Error::new(std::io::ErrorKind::NotFound, "gone"),
        )
    }

    #[test]
    fn not_found_retries_eight_times() {
        let mut calls = 0u32;
        let err = retry(|| {
            calls += 1;
            Err::<(), _>(missing())
        })
        .unwrap_err();
        assert_eq!(calls, 8);
        assert!(
            err.to_string().contains("shard disappeared while scanning the cache") && !err.not_found(),
            "{err}"
        );
        calls = 0;
        let value = retry(|| {
            calls += 1;
            if calls < 3 { Err(missing()) } else { Ok(1) }
        })
        .unwrap();
        assert_eq!((calls, value), (3, 1));
        assert!(
            retry(|| Err::<(), _>(super::Error::invalid("other")))
                .unwrap_err()
                .to_string()
                .contains("other")
        );
    }

    #[test]
    fn deleted_shard_mid_read_retries() {
        let fingerprint = "cd".repeat(32);
        let tmp = std::env::temp_dir().join(format!("scm-cache-drop-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let dir = tmp.join(&fingerprint).join("shards");
        std::fs::create_dir_all(&dir).unwrap();
        let key = [9u8; 32];
        let name = "part-01KF0RDQG0248H248H248H248H.safetensors";
        std::fs::write(
            dir.join(name),
            super::encode_shard(&fingerprint, "b", "1", "2026-01-15T12:00:00Z", 1, &[key], &[1.0]).unwrap(),
        )
        .unwrap();
        let cache = super::EmbeddingCache::open(&tmp, &fingerprint).unwrap();
        super::DROP_SHARD_READS.with(|cell| cell.set(1));
        super::LOCATE_CALLS.with(|cell| cell.set(0));
        let got = cache.get_many(&[&hex::encode(key)]).unwrap();
        assert!(got[0].is_none(), "the vanished row must miss after the retry");
        assert!(!dir.join(name).exists());
        assert_eq!(super::LOCATE_CALLS.with(std::cell::Cell::get), 2, "NotFound must scan again");
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
