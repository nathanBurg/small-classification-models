use crate::{Error, error::invalid};
use std::{
    ffi::{OsStr, OsString},
    fs::{self, File},
    io::{self, Write},
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

pub(crate) fn write_model(directory: &Path, write_files: impl FnOnce(&Path) -> Result<(), Error>) -> Result<(), Error> {
    restore_dead_backup(directory)?;
    for path in dead_siblings(directory, true).map_err(|err| recover_failure(directory, err))? {
        remove_tree(&path, false);
    }
    refuse_occupied(directory)?;
    let parent = parent(directory);
    fs::create_dir_all(parent).map_err(|err| write_failure(err, Some(parent)))?;
    let temporary = sibling(directory, "tmp");
    let builder = &mut fs::DirBuilder::new();
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(builder, 0o700);
    builder.create(&temporary).map_err(|err| write_failure(err, Some(&temporary)))?;
    let result = write_files(&temporary)
        .and_then(|()| sync_directory(&temporary).map_err(|err| write_failure(err, Some(&temporary))))
        .and_then(|()| target_mode(&temporary, directory).map_err(|err| write_failure(err, Some(&temporary))))
        .and_then(|()| publish_directory(&temporary, directory));
    if result.is_err() {
        remove_tree(&temporary, false);
    }
    result
}

/// Staging is 0700; before the swap take the old model's mode or the umask default.
#[cfg_attr(not(unix), allow(unused_variables))]
fn target_mode(temporary: &Path, directory: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = match fs::symlink_metadata(directory) {
            Ok(meta) => meta.permissions().mode() & 0o7777,
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                // SAFETY: umask touches no memory; reading it sets it, so restore at once.
                let old = unsafe { libc::umask(0o077) };
                unsafe { libc::umask(old) };
                0o777 & !old as u32
            }
            Err(err) => return Err(err),
        };
        fs::set_permissions(temporary, fs::Permissions::from_mode(mode))?;
    }
    Ok(())
}

pub fn write_artifact_with(
    dir: &Path,
    files: &[(String, Vec<u8>)],
    patch: impl FnOnce(&mut scm_core::ModelManifest),
    write: impl FnOnce(&Path) -> Result<(), Error>,
) -> Result<(), Error> {
    write_model(dir, |staged| {
        write(staged)?;
        for (name, bytes) in files {
            let path = staged.join(name);
            if matches!(name.as_str(), "scm-cli.json" | "tabular.safetensors") {
                write_file(&path, bytes)?;
            } else {
                write_new_file(&path, bytes)?;
            }
        }
        let path = staged.join("manifest.json");
        let mut manifest = crate::manifest::load_manifest(&fs::read_to_string(&path).map_err(|err| write_failure(err, Some(&path)))?)?;
        patch(&mut manifest);
        let text = serde_json::to_string_pretty(&manifest).map_err(|err| invalid(err.to_string()))? + "\n";
        write_file(&path, text.as_bytes())
    })
}

pub(crate) fn write_file(path: &Path, bytes: &[u8]) -> Result<(), Error> {
    scm_core::durable::atomic_replace_bytes(path, bytes).map_err(|err| invalid(err.to_string()))
}

fn write_new_file(path: &Path, bytes: &[u8]) -> Result<(), Error> {
    let write = || {
        let mut options = File::options();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o644);
        }
        let mut file = options.open(path)?;
        file.write_all(bytes)?;
        file.sync_all()
    };
    write().map_err(|err| write_failure(err, Some(path)))
}

fn refuse_occupied(directory: &Path) -> Result<(), Error> {
    refuse_symlink(directory, "replace")?;
    if !directory.exists() || is_model_directory(directory) {
        return Ok(());
    }
    if directory.is_dir() {
        let mut entries = fs::read_dir(directory).map_err(|err| write_failure(err, Some(directory)))?;
        if entries
            .next()
            .transpose()
            .map_err(|err| write_failure(err, Some(directory)))?
            .is_none()
        {
            return Ok(());
        }
    }
    Err(invalid(format!(
        "refusing to replace {}: directory is not a model",
        name(directory).to_string_lossy()
    )))
}

fn is_model_directory(path: &Path) -> bool {
    !path.is_symlink()
        && path.join("manifest.json").is_file()
        && (path.join("head.safetensors").is_file() || path.join("pipeline.skops").is_file())
}

fn publish_directory(temporary: &Path, directory: &Path) -> Result<(), Error> {
    refuse_symlink(directory, "replace")?;
    if directory.exists() && exchange_directories(temporary, directory).map_err(|err| write_failure(err, None))? {
        remove_tree(temporary, true);
    } else if directory.exists() {
        let backup = sibling(directory, "bak");
        rename(directory, &backup)?;
        if let Err(err) = rename(temporary, directory) {
            rename(&backup, directory)?;
            return Err(err);
        }
        remove_tree(&backup, true);
    } else {
        rename(temporary, directory)?;
    }
    if sync_directory(parent(directory)).is_err() {
        eprintln!(
            "warning: [Errno 5] could not fsync the directory of {}",
            name(directory).to_string_lossy()
        );
    }
    Ok(())
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn exchange_directories(source: &Path, dest: &Path) -> io::Result<bool> {
    use std::{ffi::CString, os::unix::ffi::OsStrExt};

    // Python falls back when the C library does not export renameat2.
    // SAFETY: The symbol name is NUL-terminated and we use the default symbol scope.
    let symbol = unsafe { libc::dlsym(libc::RTLD_DEFAULT, c"renameat2".as_ptr()) };
    if symbol.is_null() {
        return Ok(false);
    }
    type Rename = unsafe extern "C" fn(libc::c_int, *const libc::c_char, libc::c_int, *const libc::c_char, libc::c_uint) -> libc::c_int;
    // SAFETY: renameat2 has the C signature above and both paths are valid C strings.
    let rename: Rename = unsafe { std::mem::transmute(symbol) };
    let source = CString::new(source.as_os_str().as_bytes())?;
    let dest = CString::new(dest.as_os_str().as_bytes())?;
    let result = unsafe {
        rename(
            libc::AT_FDCWD,
            source.as_ptr(),
            libc::AT_FDCWD,
            dest.as_ptr(),
            libc::RENAME_EXCHANGE,
        )
    };
    if result == 0 {
        return Ok(true);
    }
    let err = io::Error::last_os_error();
    match err.raw_os_error() {
        Some(code) if [libc::ENOSYS, libc::EINVAL, libc::EPERM, libc::EOPNOTSUPP, libc::ENOTSUP].contains(&code) => Ok(false),
        _ => Err(err),
    }
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
fn exchange_directories(_: &Path, _: &Path) -> io::Result<bool> {
    Ok(false)
}

#[cfg(unix)]
fn pid_alive(pid: i32) -> bool {
    // SAFETY: Signal zero checks existence without delivering a signal.
    unsafe { libc::kill(pid, 0) == 0 || io::Error::last_os_error().raw_os_error() != Some(libc::ESRCH) }
}

#[cfg(windows)]
fn pid_alive(pid: i32) -> bool {
    use windows_sys::Win32::{
        Foundation::{CloseHandle, ERROR_INVALID_PARAMETER, WAIT_OBJECT_0},
        System::Threading::{OpenProcess, PROCESS_SYNCHRONIZE, WaitForSingleObject},
    };
    // SAFETY: OpenProcess returns an owned handle on success. Waiting with zero
    // timeout checks whether it has exited, and we close the handle once.
    unsafe {
        let handle = OpenProcess(PROCESS_SYNCHRONIZE, 0, pid as u32);
        if handle.is_null() {
            return pid == 0 || io::Error::last_os_error().raw_os_error() != Some(ERROR_INVALID_PARAMETER as i32);
        }
        let state = WaitForSingleObject(handle, 0);
        CloseHandle(handle);
        state != WAIT_OBJECT_0
    }
}

#[cfg(not(any(unix, windows)))]
fn pid_alive(_: i32) -> bool {
    true
}

fn sibling_prefix(directory: &Path) -> OsString {
    let mut prefix = OsString::from(".");
    prefix.push(name(directory));
    prefix.push(".");
    prefix
}

fn sibling(directory: &Path, suffix: &str) -> PathBuf {
    let ns = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos();
    let mut filename = sibling_prefix(directory);
    filename.push(format!("{}.{ns}.{suffix}", std::process::id()));
    parent(directory).join(filename)
}

fn sibling_pid(prefix: &OsStr, filename: &OsStr) -> Option<i32> {
    let rest = filename.as_encoded_bytes().strip_prefix(prefix.as_encoded_bytes())?;
    let rest = rest.strip_suffix(b".bak").or_else(|| rest.strip_suffix(b".tmp"))?;
    let (pid, ns) = std::str::from_utf8(rest).ok()?.split_once('.')?;
    let digits = |text: &str| !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit());
    if !digits(pid) || !digits(ns) {
        return None;
    }
    pid.parse().ok()
}

fn dead_siblings(directory: &Path, include_self: bool) -> io::Result<Vec<PathBuf>> {
    let entries = match fs::read_dir(parent(directory)) {
        Ok(entries) => entries,
        Err(err) if matches!(err.kind(), io::ErrorKind::NotFound | io::ErrorKind::NotADirectory) => return Ok(Vec::new()),
        Err(err) => return Err(err),
    };
    let prefix = sibling_prefix(directory);
    let mut dead = Vec::new();
    for entry in entries {
        let entry = entry?;
        if let Some(pid) = sibling_pid(&prefix, &entry.file_name()) {
            if (include_self || pid as u32 != std::process::id()) && !pid_alive(pid) {
                dead.push(entry.path());
            }
        }
    }
    Ok(dead)
}

pub(crate) fn restore_dead_backup(directory: &Path) -> Result<(), Error> {
    if directory.exists() || directory.is_symlink() {
        return Ok(());
    }
    let restore = || {
        let mut newest = None;
        for path in dead_siblings(directory, false)? {
            if path.extension() != Some(OsStr::new("bak")) || path.is_symlink() || !path.is_dir() {
                continue;
            }
            let modified = path.metadata()?.modified()?;
            if newest.as_ref().is_none_or(|(time, _)| modified > *time) {
                newest = Some((modified, path));
            }
        }
        if let Some((_, backup)) = newest {
            fs::rename(backup, directory)?;
            for path in dead_siblings(directory, false).unwrap_or_default() {
                if path.extension() == Some(OsStr::new("tmp")) {
                    remove_tree(&path, false);
                }
            }
        }
        Ok(())
    };
    restore().map_err(|err| recover_failure(directory, err))
}

fn remove_tree(path: &Path, warn: bool) {
    #[cfg(windows)]
    use std::os::windows::fs::FileTypeExt;

    let remove = || {
        let kind = path.symlink_metadata()?.file_type();
        #[cfg(windows)]
        if kind.is_symlink_dir() {
            return fs::remove_dir(path);
        }
        if kind.is_dir() {
            fs::remove_dir_all(path)
        } else {
            fs::remove_file(path)
        }
    };
    if let Err(err) = remove() {
        if warn && err.kind() != io::ErrorKind::NotFound {
            eprintln!(
                "warning: published model kept; could not remove {}: {}",
                name(path).to_string_lossy(),
                os_reason(&err)
            );
        }
    }
}

pub(crate) fn refuse_symlink(path: &Path, operation: &str) -> Result<(), Error> {
    if path.is_symlink() {
        if operation == "read" {
            return Err(Error::Symlink(path.display().to_string()));
        }
        return Err(invalid(format!("refusing to replace a symlinked {}", path.display())));
    }
    Ok(())
}

fn parent(directory: &Path) -> &Path {
    directory.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."))
}

fn name(path: &Path) -> &OsStr {
    path.file_name().unwrap_or_default()
}

#[cfg(unix)]
fn sync_directory(path: &Path) -> io::Result<()> {
    File::open(path)?.sync_all()
}

#[cfg(not(unix))]
fn sync_directory(_: &Path) -> io::Result<()> {
    Ok(())
}

fn os_reason(err: &io::Error) -> String {
    let text = err.to_string();
    match err.raw_os_error() {
        Some(code) => text.strip_suffix(&format!(" (os error {code})")).unwrap_or(&text).to_owned(),
        None => text,
    }
}

fn recover_failure(directory: &Path, err: io::Error) -> Error {
    invalid(format!(
        "could not recover {}: {}",
        name(directory).to_string_lossy(),
        os_reason(&err)
    ))
}

fn write_failure(err: io::Error, path: Option<&Path>) -> Error {
    let mut message = "could not write model files: ".to_owned();
    if let Some(code) = err.raw_os_error() {
        message.push_str(&format!("[Errno {code}] "));
    }
    message.push_str(&os_reason(&err));
    if let Some(path) = path {
        message.push_str(&format!(": {}", crate::error::python_repr(&path.to_string_lossy())));
    }
    invalid(message)
}

fn rename(from: &Path, to: &Path) -> Result<(), Error> {
    fs::rename(from, to).map_err(|err| {
        let error = write_failure(err, Some(from));
        invalid(format!("{error} -> {}", crate::error::python_repr(&to.to_string_lossy())))
    })
}
