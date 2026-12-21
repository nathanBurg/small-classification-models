//! ONNX Runtime text and DINOv2 image encoders.
//!
//! The default `ort` feature enables the backend on non-Windows targets.
//! Stub builds still support registry lookups and return
//! [`scm_core::Error::NotImplemented`] from `load_encoder`.

pub mod audio;
pub mod grid;
mod hf;
pub mod image;
pub mod mel;
mod pull;
mod registry;

pub use hf::{
    HfRef, Snapshot, StConfigs, entry_from_snapshot, entry_name, entry_with_external_data,
    external_data_paths, parse_hf_spec, preflight, upsert_encoder,
};

pub use grid::{PatchGrid, PatchLayout, patch_layout};
pub use pull::{RemoteFile, files_for, redact_token, write_files};

#[cfg(scm_ort_backend)]
mod backend;
#[cfg(not(scm_ort_backend))]
mod stub;

pub use registry::*;

#[cfg(scm_ort_backend)]
pub use backend::{LoadedEncoder, load_encoder, load_text_encoder};
#[cfg(not(scm_ort_backend))]
pub use stub::{LoadedEncoder, load_encoder};

/// Initialize the ONNX Runtime environment without loading a model.
#[cfg(scm_ort_backend)]
pub fn ort_runtime_available() -> bool {
    ort::environment::get_environment().is_ok()
}
