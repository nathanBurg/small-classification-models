use std::sync::OnceLock;

use scm_core::{EncoderSpec, ModelManifest};

use crate::{Error, error::invalid};

pub(crate) fn check_fingerprints(manifest: &ModelManifest) -> Result<(), Error> {
    static REGISTRY: OnceLock<Vec<EncoderSpec>> = OnceLock::new();
    let registry = REGISTRY.get_or_init(|| {
        let mut value: serde_json::Value =
            serde_json::from_str(include_str!("../../../contracts/encoders.json")).expect("bundled encoder registry is JSON");
        serde_json::from_value(value["encoders"].take()).expect("bundled encoder registry has valid specs")
    });
    for reference in &manifest.encoders {
        let Some(mut spec) = registry.iter().find(|spec| spec.name == reference.name).cloned() else {
            continue;
        };
        // Python applies pooling as a spec override and recomputes dim.
        // Dim is absent from EncoderSpec's fingerprint fields.
        spec.pooling = reference.pooling.clone();
        let live = spec.fingerprint().map_err(|err| invalid(err.to_string()))?;
        if live != reference.fingerprint {
            return Err(invalid(format!(
                "encoder fingerprint mismatch for {}: manifest has {}, registry has {live}",
                reference.name, reference.fingerprint,
            )));
        }
    }
    Ok(())
}
