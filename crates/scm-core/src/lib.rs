//! SCM Core - Core types and utilities
//!
//! This crate provides the foundational types that match the language-neutral
//! JSON Schema contracts defined in `contracts/schemas/`.

pub mod durable;
pub mod error;
pub mod fingerprint;
pub mod random;
pub mod redact;
pub mod types;

pub use error::{CliError, CliOutput, Error, ProgressEvent, Result};
pub use fingerprint::{
    FingerprintError, cache_key, config_hash, config_hash_json, content_hash_bytes,
    content_hash_text, dataset_version, dataset_version_json, fingerprint, fingerprint_json_str,
    reject_unsafe_integer_literals,
};
pub use types::*;

/// Trim the whitespace recognized by CPython's `str.strip()`.
pub fn python_strip(value: &str) -> &str {
    value.trim_matches(python_space)
}

fn python_space(ch: char) -> bool {
    // CPython `str.strip`: U+001C..=U+001F count, U+200E and U+200F do not.
    let n = u32::from(ch);
    matches!(n, 0x9..=0x0d | 0x1c..=0x1f | 0x20 | 0x85 | 0xa0 | 0x1680 | 0x2000..=0x200a | 0x2028..=0x2029 | 0x202f | 0x205f | 0x3000)
}
