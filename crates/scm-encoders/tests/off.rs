//! Registry stays real when the ONNX backend is not built.

#![cfg(not(scm_ort_backend))]

use std::path::Path;

use scm_core::{Error, Modality};
use scm_encoders::{encoder_info, load_encoder, load_registry, lookup_encoder};

#[test]
fn registry_works_and_load_encoder_is_not_implemented() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../contracts/encoders.json");
    let specs = load_registry(&path).unwrap();
    let mini = lookup_encoder(&specs, "minilm-l6").unwrap();
    assert_eq!(mini.dim, 384);
    assert_eq!(mini.modality, Modality::Text);
    let info = encoder_info(mini);
    assert_eq!(info.backend, "ort");
    assert_eq!(info.backend_version, "1.22");
    let err = load_encoder(mini, Path::new(".")).unwrap_err();
    assert!(matches!(err, Error::NotImplemented(_)), "{err}");
    assert_eq!(
        err.to_string(),
        "Not implemented: ONNX Runtime encoders are not built on this target / without the `ort` feature"
    );
}
