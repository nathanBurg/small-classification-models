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
        // Segmentation embed also hashes extra.segmentation_embed; rebuild it the same way.
        if manifest.task.task_type == scm_core::TaskType::Segmentation && reference.pooling == scm_core::Pooling::PatchGrid {
            crate::segment::configure_encoder(&mut spec);
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    // crates/scm-models/tests/fusion/logreg/manifest.json, inlined so the Docker build context stays unchanged.
    const CLASSIFICATION_MANIFEST: &str = r#"{"schema_version":1,"artifact_id":"scm-model-01M6VCY169SXJMJHA7SW5FQYTA","created_at":"2026-11-07T16:19:42Z","producer":{"name":"scm","version":"0.1.0","runtime":"python"},"portable":true,"task":{"type":"classification","target":"label","classes":["class-00","class-01"],"primary_metric":"accuracy"},"encoders":[{"name":"dinov2-small","fingerprint":"d848696b6344ec278a7d1309e7cdbcc84c6b0cb6e7791de2596f323c733c5c67","model_id":"facebook/dinov2-small","revision":"ed25f3a31f01632728cabb09d1542f84ab7b0056","pooling":"pooler","dim":384,"license":"apache-2.0","gated":false},{"name":"minilm-l6","fingerprint":"7c055d9049157fbb417fc031e06fc10529c24ee3b95b018bc476aa5ce18aee1e","model_id":"sentence-transformers/all-MiniLM-L6-v2","revision":"1110a243fdf4706b3f48f1d95db1a4f5529b4d41","pooling":"mean","dim":384,"license":"apache-2.0","gated":false}],"features":[],"head":{"family":"logreg","layout":"linear","params":{"C":1.0,"classes":["class-00","class-01"]},"file":"head.safetensors","sha256":"85342aae8e56d05154211b1114e2a5a0f7d0eac5bce5c84d0615aaf72be3b75f"},"dataset":{"name":"rows","version":"sha256:36025b35b5825dd88a7b1a350875fffc56bf416c11e0bf396d3311c77a84760e","n_train":4,"split":"cv"},"metrics":{"primary":"accuracy","val":{"accuracy":1.0,"balanced_accuracy":1.0,"mcc":1.0,"cohen_kappa":1.0,"macro_precision":1.0,"macro_recall":1.0,"macro_f1":1.0,"micro_precision":1.0,"micro_recall":1.0,"micro_f1":1.0,"weighted_precision":1.0,"weighted_recall":1.0,"weighted_f1":1.0,"log_loss":0.678786040175746,"ece":0.49276162683963776,"roc_auc":1.0}},"performance":{"head_bytes":3484,"head_ms_p50":0.0986149999562258,"head_ms_p95":0.1349157499760167,"runtime":"python"},"inference":{"modes":["embedding","raw"],"input_modality":"multimodal","devices_tested":["cpu"]},"sweep":{"sweep_id":"sweep-stub","trial_id":"t-0000"}}"#;

    fn registry_spec(name: &str) -> EncoderSpec {
        let mut value: serde_json::Value = serde_json::from_str(include_str!("../../../contracts/encoders.json")).unwrap();
        let specs: Vec<EncoderSpec> = serde_json::from_value(value["encoders"].take()).unwrap();
        specs.into_iter().find(|spec| spec.name == name).unwrap()
    }

    #[test]
    fn classification_fingerprints_are_unchanged() {
        let manifest: ModelManifest = serde_json::from_str(CLASSIFICATION_MANIFEST).unwrap();
        assert_eq!(manifest.task.task_type, scm_core::TaskType::Classification);
        check_fingerprints(&manifest).unwrap();
        let mut spec = registry_spec("dinov2-small");
        spec.pooling = scm_core::Pooling::Pooler;
        assert_eq!(
            spec.fingerprint().unwrap(),
            "d848696b6344ec278a7d1309e7cdbcc84c6b0cb6e7791de2596f323c733c5c67"
        );
        let mut spec = registry_spec("minilm-l6");
        spec.pooling = scm_core::Pooling::Mean;
        assert_eq!(
            spec.fingerprint().unwrap(),
            "7c055d9049157fbb417fc031e06fc10529c24ee3b95b018bc476aa5ce18aee1e"
        );
    }

    #[test]
    fn segmentation_grid_fingerprint_differs_from_pooling_only() {
        let mut spec = registry_spec("dinov2-small");
        spec.pooling = scm_core::Pooling::PatchGrid;
        let pooling_only = spec.fingerprint().unwrap();
        spec.apply_segmentation_grid();
        assert_ne!(spec.fingerprint().unwrap(), pooling_only);
    }
}
