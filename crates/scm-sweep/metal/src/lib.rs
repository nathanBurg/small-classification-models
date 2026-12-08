//! macOS sidecar that opts candle into Metal.
//!
//! `scm-sweep`'s `metal` feature depends on this crate only on macOS. Cargo
//! then builds `candle-core` with its `metal` feature. Linux builds do not
//! link this crate, including `cargo --all-features`.

/// Whether this build of candle includes the Metal backend.
pub fn available() -> bool {
    candle_core::utils::metal_is_available()
}
