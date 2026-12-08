//! Durable, same-directory replacement of whole-file artifacts.

use std::ffi::OsString;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

/// An artifact write failed or was refused. Only the redacted file name is exposed.
#[derive(Debug, thiserror::Error)]
#[error("{message}")]
pub struct DurableWriteError {
    message: String,
    /// True for I/O failures (Python's EIO), false for refusals.
    pub io: bool,
}

impl DurableWriteError {
    fn new(message: String, io: bool) -> Self {
        Self {
            message: crate::redact::redact(&message),
            io,
        }
    }
}

/// Replace an artifact with UTF-8 text.
pub fn atomic_replace_text(path: impl AsRef<Path>, text: &str) -> Result<(), DurableWriteError> {
    atomic_replace_bytes(path, text.as_bytes())
}

/// Replace an artifact with synced bytes, refusing a symlink at the destination.
///
/// On Unix the containing directory is synced after the rename. If that sync fails,
/// the replacement remains in place and an I/O error is returned.
pub fn atomic_replace_bytes(path: impl AsRef<Path>, bytes: &[u8]) -> Result<(), DurableWriteError> {
    let path = path.as_ref();
    let name = path.file_name().unwrap_or_default();
    let failure =
        || DurableWriteError::new(format!("could not write {}", name.to_string_lossy()), true);
    let check_target = || match fs::symlink_metadata(path) {
        Ok(meta) if meta.is_symlink() => Err(DurableWriteError::new(
            format!("refusing to replace a symlinked {}", name.to_string_lossy()),
            false,
        )),
        Ok(_) => Ok(()),
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(_) => Err(failure()),
    };
    check_target()?;
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent).map_err(|_| failure())?;

    let ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|_| failure())?
        .as_nanos();
    let mut temp_name = OsString::from(".");
    temp_name.push(name);
    temp_name.push(format!(".{}.{ns}.tmp", std::process::id()));
    let temp = parent.join(temp_name);
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o644).custom_flags(libc::O_NOFOLLOW);
    }
    let mut file = options.open(&temp).map_err(|_| failure())?;
    let written = file.write_all(bytes).and_then(|()| file.sync_all());
    drop(file);
    let replaced = written
        .map_err(|_| failure())
        .and_then(|()| check_target())
        .and_then(|()| fs::rename(&temp, path).map_err(|_| failure()));
    if replaced.is_err() {
        let _ = fs::remove_file(&temp);
    }
    replaced?;

    #[cfg(unix)]
    fs::File::open(parent)
        .and_then(|dir| dir.sync_all())
        .map_err(|_| {
            DurableWriteError::new(
                format!(
                    "could not fsync the directory of {}",
                    name.to_string_lossy()
                ),
                true,
            )
        })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_bytes_and_creates_parents() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path().join("nested");
        let path = dir.join("artifact");
        atomic_replace_bytes(&path, b"\x00\xff").unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"\x00\xff");
        assert_eq!(fs::read_dir(dir).unwrap().count(), 1);
    }

    #[test]
    fn replaces_existing_content_without_leaving_a_temp_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("artifact");
        fs::write(&path, "old content").unwrap();
        atomic_replace_text(&path, "é").unwrap();
        assert_eq!(fs::read_to_string(&path).unwrap(), "é");
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    #[cfg(unix)]
    #[test]
    fn refuses_symlink_without_touching_link_or_target() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("private-target");
        fs::write(&target, "original").unwrap();
        let link = dir.path().join("artifact");
        std::os::unix::fs::symlink(&target, &link).unwrap();

        let err = atomic_replace_text(&link, "replacement").unwrap_err();
        assert!(!err.io);
        assert_eq!(err.to_string(), "refusing to replace a symlinked artifact");
        assert_eq!(fs::read_link(&link).unwrap(), target);
        assert_eq!(fs::read_to_string(&target).unwrap(), "original");
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 2);
    }

    #[test]
    fn failure_with_a_file_as_parent_leaves_no_temp_file() {
        let dir = tempfile::tempdir().unwrap();
        let parent = dir.path().join("parent");
        fs::write(&parent, "original").unwrap();
        let err = atomic_replace_text(parent.join("artifact"), "replacement").unwrap_err();
        assert!(err.io);
        assert_eq!(err.to_string(), "could not write artifact");
        assert_eq!(fs::read_to_string(&parent).unwrap(), "original");
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    #[test]
    fn failed_rename_cleans_up_the_temp_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("artifact");
        fs::create_dir(&path).unwrap();
        let err = atomic_replace_text(&path, "replacement").unwrap_err();
        assert!(err.io);
        assert!(path.is_dir());
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    #[test]
    fn error_redacts_secret_in_artifact_name() {
        const KEY: &str = "SCM_DURABLE_TEST_TOKEN";
        const SECRET: &str = "durable_fake_secret_42";
        if std::env::var(KEY).as_deref() != Ok(SECRET) {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "durable::tests::error_redacts_secret_in_artifact_name",
                ])
                .env(KEY, SECRET)
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stdout)
            );
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(format!("{SECRET}.json"));
        fs::create_dir(&path).unwrap();
        let err = atomic_replace_text(&path, "replacement").unwrap_err();
        assert_eq!(err.to_string(), "could not write [redacted].json");
    }
}
