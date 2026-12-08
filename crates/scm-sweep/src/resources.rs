//! The CLI applies an address-space cap around the sweep. SDK fits have no process cap.

use scm_core::CliError;

#[cfg(all(target_pointer_width = "64", any(target_os = "linux", target_os = "macos")))]
mod address_space {
    use std::ffi::c_int;

    use super::CliError;

    #[cfg(all(target_os = "linux", not(any(target_arch = "mips64", target_arch = "mips64r6"))))]
    const RLIMIT_AS: c_int = 9;
    #[cfg(all(target_os = "linux", any(target_arch = "mips64", target_arch = "mips64r6")))]
    const RLIMIT_AS: c_int = 6;
    #[cfg(target_os = "macos")]
    const RLIMIT_AS: c_int = 5;

    #[repr(C)]
    struct Limits {
        soft: u64,
        hard: u64,
    }

    unsafe extern "C" {
        fn getrlimit(resource: c_int, limit: *mut Limits) -> c_int;
        fn setrlimit(resource: c_int, limit: *const Limits) -> c_int;
    }

    pub(crate) struct MemoryLimit(Limits);

    impl MemoryLimit {
        pub(crate) fn apply(mib: Option<u64>) -> Result<Option<Self>, CliError> {
            let Some(mib) = mib else { return Ok(None) };
            let mut previous = Limits { soft: 0, hard: 0 };
            // SAFETY: on these targets rlimit is a C struct of two 64-bit
            // integers, and previous is writable for the duration of the call.
            if unsafe { getrlimit(RLIMIT_AS, &mut previous) } != 0 {
                return Err(limit_error());
            }
            let cap = mib.checked_mul(1024 * 1024).filter(|cap| *cap <= previous.hard);
            let Some(cap) = cap else {
                return Err(CliError::new("INVALID_INPUT", format!("--max-memory {mib} MiB is above the process hard limit")));
            };
            #[cfg(target_os = "linux")]
            if virtual_kib().is_some_and(|current| current >= cap / 1024) {
                return Err(
                    CliError::new("TRAIN_FAILED", "process virtual address space already exceeds the --max-memory cap").with_hint("`--max-memory` caps virtual address space (RLIMIT_AS); raise it")
                );
            }
            // SAFETY: the live C struct has the platform's layout. The hard
            // limit remains unchanged so the original soft limit can be restored.
            if unsafe { setrlimit(RLIMIT_AS, &Limits { soft: cap, hard: previous.hard }) } != 0 {
                return Err(limit_error());
            }
            Ok(Some(Self(previous)))
        }
    }

    impl Drop for MemoryLimit {
        fn drop(&mut self) {
            // SAFETY: the saved limits have the platform's layout and are live.
            unsafe { setrlimit(RLIMIT_AS, &self.0) };
        }
    }

    fn limit_error() -> CliError {
        let error = std::io::Error::last_os_error();
        CliError::new("INVALID_INPUT", format!("--max-memory could not be applied: {error}"))
    }

    #[cfg(target_os = "linux")]
    fn virtual_kib() -> Option<u64> {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        status.lines().find_map(|line| line.strip_prefix("VmSize:"))?.split_whitespace().next()?.parse().ok()
    }
}

#[cfg(all(target_pointer_width = "64", any(target_os = "linux", target_os = "macos")))]
pub(crate) use address_space::MemoryLimit;

#[cfg(not(all(target_pointer_width = "64", any(target_os = "linux", target_os = "macos"))))]
pub(crate) struct MemoryLimit;

#[cfg(not(all(target_pointer_width = "64", any(target_os = "linux", target_os = "macos"))))]
impl MemoryLimit {
    pub(crate) fn apply(mib: Option<u64>) -> Result<Option<Self>, CliError> {
        if mib.is_some() {
            return Err(CliError::new("INVALID_INPUT", "--max-memory could not be applied: RLIMIT_AS is unavailable"));
        }
        Ok(None)
    }
}
