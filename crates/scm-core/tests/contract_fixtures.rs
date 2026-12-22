//! Deserialize committed fixtures with the Rust contract types.

use scm_core::{
    BenchmarkConfig, BenchmarkSuite, CacheIndex, CacheShard, CliOutput, DatasetSpec, EncoderSpec,
    GoldenSet, HoldoutSource, KFoldSplit, MaxItems, MetricsRegistry, MetricsReport, ModelManifest,
    ProjectConfig, RoleCap, SplitEntry, SplitPool, SplitStrategy, SplitsManifest, SweepSummary,
    TaskType, TrialResult,
};
use serde_json::Value;
use std::path::PathBuf;

fn contracts_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../contracts")
}

fn load(relative: &str) -> Value {
    let path = contracts_dir().join(relative);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("read {path:?}: {err}"));
    serde_json::from_str(&text).unwrap_or_else(|err| panic!("parse {path:?}: {err}"))
}

#[test]
fn segmentation_fixtures_round_trip() {
    let dataset_json = load("fixtures/valid/dataset_spec_segmentation.json");
    let dataset: DatasetSpec = serde_json::from_value(dataset_json.clone()).unwrap();
    assert_eq!(dataset.task.task_type, TaskType::Segmentation);
    assert!(!dataset.task.task_type.is_ranking());
    let labels = dataset.task.segmentation.as_ref().unwrap();
    assert_eq!(labels.class_map[&1], "pet");
    assert_eq!(labels.ignore_index, None);
    assert_eq!(serde_json::to_value(&dataset).unwrap(), dataset_json);

    let model_json = load("fixtures/valid/model_manifest_segmentation.json");
    let model: ModelManifest = serde_json::from_value(model_json.clone()).unwrap();
    assert_eq!(model.task.task_type, TaskType::Segmentation);
    assert_eq!(
        model.task.segmentation.as_ref().unwrap().ignore_index,
        Some(255)
    );
    assert_eq!(model.encoders[0].pooling, scm_core::Pooling::PatchGrid);
    assert_eq!(model.inference.segmentation.as_ref().unwrap().grid_h, 16);
    assert_eq!(serde_json::to_value(&model).unwrap(), model_json);

    let bad = load("fixtures/invalid/model_manifest_segmentation_unknown_field.json");
    let error = serde_json::from_value::<ModelManifest>(bad).unwrap_err();
    assert!(
        error.to_string().contains("unknown field `extra`"),
        "{error}"
    );
}

#[test]
fn existing_spec_and_manifest_serialization_is_unchanged() {
    // Hashes of the compact Rust serialization captured before adding segmentation.
    fn check(value: &impl serde::Serialize, expected: &str) {
        let bytes = serde_json::to_vec(value).unwrap();
        assert_eq!(scm_core::content_hash_bytes(&bytes), expected);
    }

    let dataset: DatasetSpec =
        serde_json::from_value(load("fixtures/valid/dataset_spec.json")).unwrap();
    check(
        &dataset,
        "b695b939a6b74c08a19cda6cef9dc4cd0a7d5facd67a2cd9f3258af89e4801d1",
    );
    assert_eq!(
        scm_core::fingerprint(&serde_json::to_value(&dataset).unwrap()).unwrap(),
        "3d5a826f1504db2e38ebbb33ccd5be9f78ddc798ae68a5a1d1d33125e6bf15a1"
    );

    let manifest: ModelManifest =
        serde_json::from_value(load("fixtures/valid/model_manifest.json")).unwrap();
    // The manifest contains HashMaps whose key order varies between runs.
    assert_eq!(
        scm_core::fingerprint(&serde_json::to_value(&manifest).unwrap()).unwrap(),
        "0313cb15fc592a7f67a21f0aea806d08bc9d2268eb5cf110f12fa5ddfa186676"
    );

    for (name, bytes_hash, fingerprint) in [
        (
            "encoder_spec_image",
            "e0588d9f27e62cc4ef798d1d8a26fdb6152598a0cadddeaf03b95e716ae0682e",
            "1c06a8cc1a44504698320cebe8a86a7bd87df36ba2e277d4265b482855fd6826",
        ),
        (
            "encoder_spec_text",
            "a16c2b4c152fbac9cdb9da6c7593f4afa8a2dfcdb3014cfa4625f325e8526872",
            "5923153160c2a799f8dbed4e78d88e58a4c03e2725f8752173b9d21678ba9086",
        ),
    ] {
        let spec: EncoderSpec =
            serde_json::from_value(load(&format!("fixtures/valid/{name}.json"))).unwrap();
        check(&spec, bytes_hash);
        assert_eq!(spec.fingerprint().unwrap(), fingerprint, "{name}");
    }
}

#[test]
fn encoder_spec_onnx_outputs_round_trip() {
    let mut fixture = load("fixtures/valid/encoder_spec_image.json");
    let original: EncoderSpec = serde_json::from_value(fixture.clone()).unwrap();
    assert_eq!(
        serde_json::to_value(&original).unwrap()["onnx"],
        fixture["onnx"]
    );
    fixture["onnx"]["outputs"] = serde_json::json!(["last_hidden_state", "pooler_output"]);
    let spec: EncoderSpec = serde_json::from_value(fixture.clone()).unwrap();
    assert_eq!(
        serde_json::to_value(&spec).unwrap()["onnx"],
        fixture["onnx"]
    );
    assert_eq!(spec.fingerprint().unwrap(), original.fingerprint().unwrap());
}

#[test]
fn valid_fixtures_deserialize() {
    let _: DatasetSpec = serde_json::from_value(load("fixtures/valid/dataset_spec.json")).unwrap();
    let _: DatasetSpec =
        serde_json::from_value(load("fixtures/valid/dataset_spec_multilabel.json")).unwrap();
    let manifest: ModelManifest =
        serde_json::from_value(load("fixtures/valid/model_manifest.json")).unwrap();
    assert_eq!(
        manifest
            .head
            .kernel_svm_tensors
            .as_ref()
            .and_then(|tensors| tensors.prob_a.clone())
            .as_deref(),
        Some("prob_a")
    );
    assert_eq!(
        manifest
            .head
            .kernel_svm_tensors
            .as_ref()
            .and_then(|tensors| tensors.prob_b.clone())
            .as_deref(),
        Some("prob_b")
    );
    let _: SweepSummary = serde_json::from_value(load("fixtures/valid/sweep.json")).unwrap();
    let _: ProjectConfig = serde_json::from_value(load("fixtures/valid/project.json")).unwrap();
    let _: GoldenSet = serde_json::from_value(load("fixtures/valid/golden_set.json")).unwrap();
    let _: CacheShard = serde_json::from_value(load("fixtures/valid/cache_shard.json")).unwrap();
    let index: CacheIndex = serde_json::from_value(load("fixtures/valid/index.json")).unwrap();
    assert_eq!(index.schema_version, 1);
    assert!(
        index
            .shards
            .get("part-01ARZ3NDEKTSV4RRFFQ69G5FB0.safetensors")
            .unwrap()
            .size_bytes
            .is_none()
    );
    let _: EncoderSpec =
        serde_json::from_value(load("fixtures/valid/encoder_spec_image.json")).unwrap();
    let absent: TrialResult =
        serde_json::from_value(load("fixtures/valid/trial_result.json")).unwrap();
    assert!(absent.cv_metrics_n_folds.is_none());
    assert!(
        serde_json::to_value(&absent)
            .unwrap()
            .get("cv_metrics_n_folds")
            .is_none()
    );
    let present: TrialResult =
        serde_json::from_value(load("fixtures/valid/trial_result_cv_metrics_n_folds.json"))
            .unwrap();
    let folds = present.cv_metrics_n_folds.expect("fold counts");
    assert_eq!(folds.get("accuracy"), Some(&5));
    assert_eq!(folds.get("macro_f1"), Some(&4));
    let capped: TrialResult = serde_json::from_value(load(
        "fixtures/valid/trial_result_cv_metrics_n_folds_max.json",
    ))
    .unwrap();
    assert_eq!(
        capped
            .cv_metrics_n_folds
            .expect("max fold counts")
            .get("accuracy"),
        Some(&2_147_483_647)
    );
    let _: TrialResult = serde_json::from_value(load("fixtures/valid/trial_result.json")).unwrap();
    for name in [
        "fixtures/valid/benchmark_config.json",
        "fixtures/valid/benchmark_config_regression.json",
        "fixtures/valid/benchmark_config_reranking.json",
        "fixtures/valid/benchmark_config_cv_folds.json",
        "fixtures/valid/benchmark_config_u64_seed.json",
        "fixtures/valid/benchmark_config_json_safe_seed.json",
        "fixtures/valid/benchmark_config_json_safe_bounds.json",
        "fixtures/valid/benchmark_config_max_items_mapping.json",
        "fixtures/valid/benchmark_config_baseline_null_source.json",
    ] {
        let config: BenchmarkConfig = serde_json::from_value(load(name)).unwrap();
        if name.ends_with("benchmark_config_baseline_null_source.json") {
            assert!(config.baselines[0].value.is_none());
            assert!(config.baselines[0].source.is_none());
        }
        if name.ends_with("benchmark_config_json_safe_seed.json") {
            assert_eq!(config.sweep.seed, 9_007_199_254_740_991);
            assert_eq!(
                config.tiers.as_ref().unwrap().smoke.as_ref().unwrap().seed,
                9_007_199_254_740_991
            );
            assert_eq!(
                config.fewshot.as_ref().unwrap().seeds,
                vec![9_007_199_254_740_991]
            );
            assert_eq!(
                config.g6.as_ref().unwrap().seeds.as_ref().unwrap(),
                &vec![9_007_199_254_740_991]
            );
        }
        if name.ends_with("benchmark_config_json_safe_bounds.json") {
            assert_eq!(config.sweep.budget.max_trials, 9_007_199_254_740_991);
            assert_eq!(config.hardware.threads, vec![4_294_967_296]);
            assert_eq!(
                config
                    .tiers
                    .as_ref()
                    .unwrap()
                    .smoke
                    .as_ref()
                    .unwrap()
                    .max_items,
                Some(MaxItems::Total(9_007_199_254_740_991))
            );
            assert_eq!(config.fewshot.as_ref().unwrap().k, vec![4_294_967_296]);
            let g6 = config.g6.as_ref().unwrap();
            assert_eq!(g6.train_per_class, Some(9_007_199_254_740_991));
            assert_eq!(g6.size.artifact_bytes, 9_007_199_254_740_991);
            match &config.dataset.split {
                scm_core::SplitSpec::CvFolds(split) => {
                    assert_eq!(split.folds, 9_007_199_254_740_991);
                }
                other => panic!("expected cv_folds, got {other:?}"),
            }
        }
        if name.ends_with("benchmark_config.json") {
            let max_items = config
                .tiers
                .as_ref()
                .unwrap()
                .smoke
                .as_ref()
                .unwrap()
                .max_items
                .clone();
            assert_eq!(max_items, Some(MaxItems::Total(100)));
            assert_eq!(
                serde_json::to_value(&max_items).unwrap(),
                serde_json::json!(100)
            );
        }
        if name.ends_with("benchmark_config_max_items_mapping.json") {
            let max_items = config
                .tiers
                .as_ref()
                .unwrap()
                .smoke
                .as_ref()
                .unwrap()
                .max_items
                .clone();
            let mut expected = std::collections::BTreeMap::new();
            expected.insert("train".to_string(), RoleCap::Count(2000));
            expected.insert("test".to_string(), RoleCap::PerClass { per_class: 10 });
            assert_eq!(max_items, Some(MaxItems::ByRole(expected)));
            let dumped = serde_json::to_value(max_items).unwrap();
            assert_eq!(dumped["train"], 2000);
            assert_eq!(dumped["test"]["per_class"], 10);
            assert!(dumped.as_object().unwrap().len() == 2);
        }
        if name.ends_with("benchmark_config_u64_seed.json") {
            assert_eq!(config.sweep.seed, 4_294_967_296);
            assert_eq!(
                config.tiers.as_ref().unwrap().smoke.as_ref().unwrap().seed,
                4_294_967_296
            );
            assert!(
                config
                    .fewshot
                    .as_ref()
                    .unwrap()
                    .seeds
                    .contains(&4_294_967_296)
            );
        }
    }
    let _: BenchmarkSuite =
        serde_json::from_value(load("fixtures/valid/benchmark_suite.json")).unwrap();
    for fixture in [
        "fixtures/valid/splits_manifest.json",
        "fixtures/valid/splits_manifest_group.json",
        "fixtures/valid/splits_manifest_items_column.json",
    ] {
        let value = load(fixture);
        let parsed: SplitsManifest = serde_json::from_value(value).unwrap_or_else(|err| {
            panic!("{fixture} did not deserialize: {err}");
        });
        let again: SplitsManifest =
            serde_json::from_str(&serde_json::to_string(&parsed).unwrap()).unwrap();
        assert_eq!(parsed, again, "{fixture} did not round-trip");
    }
    let manifest: SplitsManifest =
        serde_json::from_value(load("fixtures/valid/splits_manifest.json")).unwrap();
    match manifest.splits.get("holdout") {
        Some(SplitEntry::Holdout(split)) => {
            assert_eq!(split.source, HoldoutSource::Generated);
            assert_eq!(split.strategy, Some(SplitStrategy::Stratified));
            assert_eq!(split.test_fraction.as_deref(), Some("0.2"));
            assert_eq!(split.seed, Some(42));
        }
        other => panic!("expected holdout entry, got {other:?}"),
    }
    match manifest.splits.get("cv5") {
        Some(SplitEntry::KFold(KFoldSplit {
            k: 5,
            strategy: SplitStrategy::Stratified,
            seed: 42,
            pool: SplitPool::HoldoutTrain,
            group_column: None,
            ..
        })) => {}
        other => panic!("expected cv5 entry, got {other:?}"),
    }
    let _: MetricsReport =
        serde_json::from_value(load("fixtures/valid/metrics_report.json")).unwrap();
    let _: MetricsRegistry =
        serde_json::from_value(load("fixtures/valid/metrics_registry.json")).unwrap();
    let zero: MetricsReport =
        serde_json::from_value(load("fixtures/valid/metrics_report_zero_counts.json")).unwrap();
    assert_eq!(zero.per_class["a"].support, 0);
    assert_eq!(zero.confusion_matrix.counts, vec![vec![0]]);
}

#[test]
fn metrics_invalid_fixtures_are_rejected() {
    let dir = contracts_dir().join("fixtures/invalid");
    let mut seen = 0;
    for entry in std::fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        let text = std::fs::read_to_string(&path).unwrap();
        if let Some(rest) = name.strip_prefix("metrics_registry_") {
            if !rest.ends_with(".json") {
                continue;
            }
            seen += 1;
            assert!(
                serde_json::from_str::<MetricsRegistry>(&text).is_err(),
                "{name} was accepted"
            );
        } else if let Some(rest) = name.strip_prefix("metrics_report_") {
            if !rest.ends_with(".json") {
                continue;
            }
            seen += 1;
            assert!(
                serde_json::from_str::<MetricsReport>(&text).is_err(),
                "{name} was accepted"
            );
        }
    }
    assert!(
        seen >= 20,
        "expected the metrics invalid fixtures, saw {seen}"
    );
}

#[test]
fn trial_result_n_folds_invalid_fixtures_are_rejected() {
    let dir = contracts_dir().join("fixtures/invalid");
    let mut seen = 0;
    for entry in std::fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        if !name.starts_with("trial_result_n_folds_") || !name.ends_with(".json") {
            continue;
        }
        seen += 1;
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(
            serde_json::from_str::<TrialResult>(&text).is_err(),
            "{name} was accepted"
        );
    }
    assert!(
        seen >= 13,
        "expected the n_folds invalid fixtures, saw {seen}"
    );
}

#[test]
fn n_folds_requires_cv_metrics_object() {
    for name in [
        "trial_result_n_folds_missing_cv_metrics.json",
        "trial_result_n_folds_empty_without_cv_metrics.json",
        "trial_result_n_folds_null_cv_metrics.json",
    ] {
        let path = contracts_dir().join("fixtures/invalid").join(name);
        let text = std::fs::read_to_string(&path).unwrap();
        let err = serde_json::from_str::<TrialResult>(&text).expect_err(name);
        let message = err.to_string();
        assert!(
            message.contains("cv_metrics_n_folds requires cv_metrics"),
            "{name} failed for another reason: {message}"
        );
    }
}

#[test]
fn trial_result_serde_dumps_omit_null_n_folds() {
    let valid = contracts_dir().join("fixtures/valid");
    let out = contracts_dir().join("../target/trial_result_dumps");
    std::fs::create_dir_all(&out).unwrap();
    let mut seen = 0;
    for entry in std::fs::read_dir(&valid).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        if !name.starts_with("trial_result") || !name.ends_with(".json") {
            continue;
        }
        seen += 1;
        let parsed: TrialResult =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let dumped = serde_json::to_value(&parsed).unwrap();
        match &parsed.cv_metrics_n_folds {
            None => assert!(
                dumped.get("cv_metrics_n_folds").is_none(),
                "{name} serialized null fold counts"
            ),
            Some(counts) => {
                let dumped_counts = dumped
                    .get("cv_metrics_n_folds")
                    .and_then(|value| value.as_object())
                    .unwrap_or_else(|| panic!("{name} omitted fold counts"));
                assert_eq!(dumped_counts.len(), counts.len(), "{name}");
                for (key, count) in counts {
                    assert_eq!(
                        dumped_counts.get(key).and_then(|value| value.as_u64()),
                        Some(u64::from(*count)),
                        "{name} {key}"
                    );
                }
            }
        }
        std::fs::write(out.join(&name), serde_json::to_string(&dumped).unwrap()).unwrap();
    }
    assert!(seen >= 3, "expected trial result fixtures, saw {seen}");
}

#[test]
fn task_enum_default_primary_and_variants_agree() {
    let schema = load("schemas/metrics_registry.json");
    let mut schema_tasks: Vec<String> = schema["$defs"]["task"]["enum"]
        .as_array()
        .expect("task enum")
        .iter()
        .map(|value| value.as_str().expect("task name").to_string())
        .collect();
    schema_tasks.sort();
    let mut primary_keys: Vec<String> = load("metrics.json")["default_primary"]
        .as_object()
        .expect("default_primary")
        .keys()
        .cloned()
        .collect();
    primary_keys.sort();
    let variants = [
        TaskType::Classification,
        TaskType::Multilabel,
        TaskType::Regression,
        TaskType::Reranking,
        TaskType::RelevanceScoring,
        TaskType::QualityScoring,
        TaskType::AnomalyDetection,
        TaskType::Similarity,
        TaskType::Segmentation,
    ];
    let mut variant_names: Vec<String> = variants
        .iter()
        .cloned()
        .map(TaskType::name)
        .map(str::to_string)
        .collect();
    variant_names.sort();
    assert_eq!(
        schema_tasks
            .iter()
            .filter(|name| *name != "segmentation")
            .collect::<Vec<_>>(),
        primary_keys.iter().collect::<Vec<_>>()
    );
    assert_eq!(schema_tasks, variant_names);
    for name in &schema_tasks {
        let parsed: TaskType = serde_json::from_str(&format!("\"{name}\"")).unwrap();
        assert_eq!(parsed.name(), name);
    }
}

#[test]
fn metrics_json_loads_in_serde() {
    let registry: MetricsRegistry = serde_json::from_value(load("metrics.json")).unwrap();
    assert_eq!(registry.schema_version, 1);
    assert!(
        registry
            .schema
            .as_deref()
            .unwrap()
            .contains("json-schema.org")
    );
    assert!(
        registry
            .id
            .as_deref()
            .unwrap()
            .ends_with("contracts/metrics.json")
    );
    assert_eq!(registry.title.as_deref(), Some("MetricsRegistry"));
    let log_loss = registry
        .metrics
        .iter()
        .find(|metric| metric.name == "log_loss")
        .unwrap();
    assert_eq!(log_loss.range, (Some(0.0), None));
    let r2 = registry
        .metrics
        .iter()
        .find(|metric| metric.name == "r2")
        .unwrap();
    assert_eq!(r2.range, (None, Some(1.0)));
    let roc_auc = registry
        .metrics
        .iter()
        .find(|metric| metric.name == "roc_auc")
        .unwrap();
    assert!(
        roc_auc.needs_proba,
        "multiclass roc_auc needs probabilities"
    );
    assert!(roc_auc.needs_scores);
    let roc_auc_ovo = registry
        .metrics
        .iter()
        .find(|metric| metric.name == "roc_auc_ovo")
        .unwrap();
    assert!(roc_auc_ovo.needs_proba);
    let names: std::collections::HashSet<_> = registry
        .metrics
        .iter()
        .map(|metric| metric.name.as_str())
        .collect();
    assert_eq!(
        registry.optimize_for_aliases["mean_per_class_accuracy"],
        vec!["balanced_accuracy".to_string()]
    );
    assert!(!names.contains("mean_per_class_accuracy"));
    let primaries = [
        (
            TaskType::Classification,
            registry.default_primary.classification.as_str(),
        ),
        (
            TaskType::Regression,
            registry.default_primary.regression.as_str(),
        ),
        (
            TaskType::Reranking,
            registry.default_primary.reranking.as_str(),
        ),
        (
            TaskType::RelevanceScoring,
            registry.default_primary.relevance_scoring.as_str(),
        ),
        (
            TaskType::QualityScoring,
            registry.default_primary.quality_scoring.as_str(),
        ),
        (
            TaskType::AnomalyDetection,
            registry.default_primary.anomaly_detection.as_str(),
        ),
        (
            TaskType::Similarity,
            registry.default_primary.similarity.as_str(),
        ),
    ];
    for (task, primary) in primaries {
        let metric = registry
            .metrics
            .iter()
            .find(|item| item.name == primary)
            .unwrap_or_else(|| panic!("{primary} is not registered"));
        assert!(
            metric.tasks.contains(&task),
            "{primary} is not a {task:?} metric"
        );
    }
}

#[test]
fn sweep_records_only_resolved_pixel_features() {
    let mut value = load("fixtures/valid/sweep.json");
    value["task"] = load("fixtures/valid/dataset_spec_segmentation.json")["task"].clone();
    for mode in ["patch", "filters", "filters+dinov2"] {
        value["pixel_features"] = Value::from(mode);
        let summary: SweepSummary = serde_json::from_value(value.clone()).unwrap();
        assert_eq!(
            serde_json::to_value(summary).unwrap()["pixel_features"],
            mode
        );
    }
    value["pixel_features"] = Value::from("auto");
    assert!(serde_json::from_value::<SweepSummary>(value).is_err());
}

#[test]
fn invalid_trial_status_is_rejected() {
    let value = load("fixtures/invalid/trial_result_invalid_status.json");
    let parsed = serde_json::from_value::<TrialResult>(value);
    assert!(parsed.is_err());
}

fn rejects_nested_typo(path: &str, value: Value) -> bool {
    match path {
        "fixtures/invalid/dataset_spec_nested_typo.json" => {
            serde_json::from_value::<DatasetSpec>(value).is_err()
        }
        "fixtures/invalid/model_manifest_nested_typo.json" => {
            serde_json::from_value::<ModelManifest>(value).is_err()
        }
        "fixtures/invalid/sweep_nested_typo.json" => {
            serde_json::from_value::<SweepSummary>(value).is_err()
        }
        "fixtures/invalid/project_nested_typo.json" => {
            serde_json::from_value::<ProjectConfig>(value).is_err()
        }
        "fixtures/invalid/golden_set_nested_typo.json" => {
            serde_json::from_value::<GoldenSet>(value).is_err()
        }
        "fixtures/invalid/cache_shard_nested_typo.json" => {
            serde_json::from_value::<CacheShard>(value).is_err()
        }
        "fixtures/invalid/index_nested_typo.json" => {
            serde_json::from_value::<CacheIndex>(value).is_err()
        }
        "fixtures/invalid/trial_result_nested_typo.json" => {
            serde_json::from_value::<TrialResult>(value).is_err()
        }
        "fixtures/invalid/cli_output_nested_typo.json" => {
            serde_json::from_value::<CliOutput>(value).is_err()
        }
        "fixtures/invalid/benchmark_config_nested_typo.json" => {
            serde_json::from_value::<BenchmarkConfig>(value).is_err()
        }
        "fixtures/invalid/splits_manifest_nested_typo.json" => {
            serde_json::from_value::<SplitsManifest>(value).is_err()
        }
        "fixtures/invalid/metrics_registry_nested_typo.json" => {
            serde_json::from_value::<MetricsRegistry>(value).is_err()
        }
        "fixtures/invalid/metrics_report_nested_typo.json" => {
            serde_json::from_value::<MetricsReport>(value).is_err()
        }
        other => panic!("no contract type for {other}"),
    }
}

#[test]
fn nested_typos_are_rejected() {
    let cases = [
        ("fixtures/invalid/dataset_spec_nested_typo.json", "revison"),
        (
            "fixtures/invalid/model_manifest_nested_typo.json",
            "pooling_mode",
        ),
        ("fixtures/invalid/sweep_nested_typo.json", "split"),
        ("fixtures/invalid/project_nested_typo.json", "formatt"),
        ("fixtures/invalid/golden_set_nested_typo.json", "item_idd"),
        (
            "fixtures/invalid/cache_shard_nested_typo.json",
            "fingerprnt",
        ),
        ("fixtures/invalid/index_nested_typo.json", "counnt"),
        (
            "fixtures/invalid/trial_result_nested_typo.json",
            "max_thread",
        ),
        ("fixtures/invalid/cli_output_nested_typo.json", "hintt"),
        ("fixtures/invalid/splits_manifest_nested_typo.json", "seeed"),
        (
            "fixtures/invalid/benchmark_config_nested_typo.json",
            "licensse",
        ),
        (
            "fixtures/invalid/metrics_registry_nested_typo.json",
            "direcion",
        ),
        (
            "fixtures/invalid/metrics_report_nested_typo.json",
            "precison",
        ),
    ];
    for (path, needle) in cases {
        let value = load(path);
        assert!(
            value.to_string().contains(needle),
            "{path} fixture missing {needle}"
        );
        assert!(rejects_nested_typo(path, value), "{path} was accepted");
    }
}

#[test]
fn benchmark_layer_mismatches_are_rejected() {
    for name in [
        "fixtures/invalid/benchmark_config_missing_baseline_value.json",
        "fixtures/invalid/benchmark_config_baseline_bool.json",
        "fixtures/invalid/benchmark_config_empty_string.json",
        "fixtures/invalid/benchmark_config_duplicate_threads.json",
        "fixtures/invalid/benchmark_config_missing_schema_version.json",
        "fixtures/invalid/benchmark_config_baseline_whitespace_source.json",
        "fixtures/invalid/benchmark_config_baseline_empty_source.json",
        "fixtures/invalid/benchmark_config_split_trailing_newline.json",
        "fixtures/invalid/benchmark_config_seed_above_json_safe.json",
        "fixtures/invalid/benchmark_config_tier_seed_above_json_safe.json",
        "fixtures/invalid/benchmark_config_fewshot_seed_above_json_safe.json",
        "fixtures/invalid/benchmark_config_g6_seed_above_json_safe.json",
        "fixtures/invalid/benchmark_config_threads_bool.json",
        "fixtures/invalid/benchmark_config_threads_float.json",
        "fixtures/invalid/benchmark_config_k_bool.json",
        "fixtures/invalid/benchmark_config_k_float.json",
        "fixtures/invalid/benchmark_config_seed_bool.json",
        "fixtures/invalid/benchmark_config_seed_float.json",
        "fixtures/invalid/benchmark_config_pending_empty.json",
        "fixtures/invalid/benchmark_config_split_map_empty_key.json",
        "fixtures/invalid/benchmark_config_columns_empty_key.json",
        "fixtures/invalid/benchmark_config_max_trials_bool.json",
        "fixtures/invalid/benchmark_config_max_trials_string.json",
        "fixtures/invalid/benchmark_config_max_trials_float.json",
        "fixtures/invalid/benchmark_config_max_items_bool.json",
        "fixtures/invalid/benchmark_config_max_items_string.json",
        "fixtures/invalid/benchmark_config_max_items_float.json",
        "fixtures/invalid/benchmark_config_folds_bool.json",
        "fixtures/invalid/benchmark_config_folds_string.json",
        "fixtures/invalid/benchmark_config_folds_float.json",
        "fixtures/invalid/benchmark_config_train_per_class_bool.json",
        "fixtures/invalid/benchmark_config_train_per_class_string.json",
        "fixtures/invalid/benchmark_config_train_per_class_float.json",
        "fixtures/invalid/benchmark_config_test_per_class_bool.json",
        "fixtures/invalid/benchmark_config_test_per_class_string.json",
        "fixtures/invalid/benchmark_config_test_per_class_float.json",
        "fixtures/invalid/benchmark_config_repeats_bool.json",
        "fixtures/invalid/benchmark_config_repeats_string.json",
        "fixtures/invalid/benchmark_config_repeats_float.json",
        "fixtures/invalid/benchmark_config_head_bytes_kb_bool.json",
        "fixtures/invalid/benchmark_config_head_bytes_kb_string.json",
        "fixtures/invalid/benchmark_config_head_bytes_kb_float.json",
        "fixtures/invalid/benchmark_config_head_bytes_kib_bool.json",
        "fixtures/invalid/benchmark_config_head_bytes_kib_string.json",
        "fixtures/invalid/benchmark_config_head_bytes_kib_float.json",
        "fixtures/invalid/benchmark_config_artifact_bytes_bool.json",
        "fixtures/invalid/benchmark_config_artifact_bytes_string.json",
        "fixtures/invalid/benchmark_config_artifact_bytes_float.json",
        "fixtures/invalid/benchmark_config_schema_version_bool.json",
        "fixtures/invalid/benchmark_config_schema_version_string.json",
        "fixtures/invalid/benchmark_config_schema_version_float.json",
        "fixtures/invalid/benchmark_config_max_trials_above_json_safe.json",
        "fixtures/invalid/benchmark_config_max_items_above_json_safe.json",
        "fixtures/invalid/benchmark_config_max_items_empty_mapping.json",
        "fixtures/invalid/benchmark_config_max_items_empty_role.json",
        "fixtures/invalid/benchmark_config_max_items_role_null.json",
        "fixtures/invalid/benchmark_config_max_items_role_zero.json",
        "fixtures/invalid/benchmark_config_max_items_per_class_empty.json",
        "fixtures/invalid/benchmark_config_max_items_per_class_unknown.json",
        "fixtures/invalid/benchmark_config_max_items_unknown_role.json",
        "fixtures/invalid/benchmark_config_folds_above_json_safe.json",
        "fixtures/invalid/benchmark_config_threads_above_json_safe.json",
        "fixtures/invalid/benchmark_config_k_above_json_safe.json",
        "fixtures/invalid/benchmark_config_train_per_class_above_json_safe.json",
        "fixtures/invalid/benchmark_config_test_per_class_above_json_safe.json",
        "fixtures/invalid/benchmark_config_repeats_above_json_safe.json",
        "fixtures/invalid/benchmark_config_head_bytes_kb_above_json_safe.json",
        "fixtures/invalid/benchmark_config_head_bytes_kib_above_json_safe.json",
        "fixtures/invalid/benchmark_config_artifact_bytes_above_json_safe.json",
        "fixtures/invalid/benchmark_config_checksums_empty_key.json",
        "fixtures/invalid/benchmark_config_runtime_pins_empty_key.json",
        "fixtures/invalid/benchmark_config_bytes_per_kb_bool.json",
        "fixtures/invalid/benchmark_config_bytes_per_kb_string.json",
        "fixtures/invalid/benchmark_config_bytes_per_kb_float.json",
        "fixtures/invalid/benchmark_config_bytes_per_kib_bool.json",
        "fixtures/invalid/benchmark_config_bytes_per_kib_string.json",
        "fixtures/invalid/benchmark_config_bytes_per_kib_float.json",
        "fixtures/invalid/benchmark_config_verified_int.json",
        "fixtures/invalid/benchmark_config_verified_string.json",
        "fixtures/invalid/benchmark_config_gated_int.json",
        "fixtures/invalid/benchmark_config_gated_string.json",
        "fixtures/invalid/benchmark_config_benchmark_only_int.json",
        "fixtures/invalid/benchmark_config_benchmark_only_string.json",
        "fixtures/invalid/benchmark_config_empty_tiers.json",
        "fixtures/invalid/benchmark_config_empty_secondary_metrics.json",
        "fixtures/invalid/benchmark_config_duplicate_compare.json",
        "fixtures/invalid/benchmark_config_pending_encoders_null.json",
        "fixtures/invalid/benchmark_config_tiers_null.json",
        "fixtures/invalid/benchmark_config_fewshot_null.json",
        "fixtures/invalid/benchmark_config_tier_null.json",
        "fixtures/invalid/benchmark_config_secondary_metrics_null.json",
        "fixtures/invalid/benchmark_config_g6_seeds_null.json",
        "fixtures/invalid/benchmark_config_max_items_null.json",
        "fixtures/invalid/benchmark_config_baseline_notes_null.json",
    ] {
        let parsed = serde_json::from_value::<BenchmarkConfig>(load(name));
        assert!(parsed.is_err(), "{name} was accepted: {parsed:?}");
    }
}

#[test]
fn index_rejects_bad_filename_and_zero_count() {
    for path in [
        "fixtures/invalid/index_bad_filename.json",
        "fixtures/invalid/index_zero_count.json",
    ] {
        let value = load(path);
        assert!(
            serde_json::from_value::<CacheIndex>(value).is_err(),
            "{path} was accepted"
        );
    }
}

#[test]
fn benchmark_suite_followups_are_rejected() {
    for name in [
        "fixtures/invalid/benchmark_suite_schema_version_bool.json",
        "fixtures/invalid/benchmark_suite_schema_version_string.json",
        "fixtures/invalid/benchmark_suite_schema_version_float.json",
        "fixtures/invalid/benchmark_suite_description_null.json",
    ] {
        let parsed = serde_json::from_value::<BenchmarkSuite>(load(name));
        assert!(parsed.is_err(), "{name} was accepted: {parsed:?}");
    }
}

#[test]
fn pending_encoders_must_be_subset() {
    let value = load("fixtures/invalid/benchmark_config_pending_not_subset.json");
    let parsed = serde_json::from_value::<BenchmarkConfig>(value);
    let message = format!("{parsed:?}");
    assert!(parsed.is_err(), "{message}");
    assert!(message.contains("subset of encoders"), "{message}");
}

#[test]
fn baseline_value_without_source_is_rejected() {
    let value = load("fixtures/invalid/benchmark_config_baseline_missing_source.json");
    let parsed = serde_json::from_value::<BenchmarkConfig>(value);
    let message = format!("{parsed:?}");
    assert!(parsed.is_err(), "{message}");
    assert!(message.contains("source"), "{message}");
}

#[test]
fn invalid_splits_manifests_are_rejected() {
    let cases = [
        "fixtures/invalid/splits_manifest_top_level_typo.json",
        "fixtures/invalid/splits_manifest_nested_typo.json",
        "fixtures/invalid/splits_manifest_unknown_strategy.json",
        "fixtures/invalid/splits_manifest_test_fraction_number.json",
        "fixtures/invalid/splits_manifest_test_fraction_trailing_zero.json",
        "fixtures/invalid/splits_manifest_test_fraction_newline.json",
        "fixtures/invalid/splits_manifest_name_newline.json",
        "fixtures/invalid/splits_manifest_dataset_version_newline.json",
        "fixtures/invalid/splits_manifest_pool_without_holdout.json",
        "fixtures/invalid/splits_manifest_k_type.json",
        "fixtures/invalid/splits_manifest_explicit_null.json",
    ];
    for path in cases {
        let value = load(path);
        let err = serde_json::from_value::<SplitsManifest>(value).unwrap_err();
        if path.ends_with("splits_manifest_pool_without_holdout.json") {
            assert!(
                err.to_string().contains("split.manifest_mismatch"),
                "{path}: {err}"
            );
        }
    }
}

#[test]
fn splits_manifest_dumps_omit_null() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/splits-dumps");
    std::fs::create_dir_all(&dir).unwrap();
    for fixture in [
        "fixtures/valid/splits_manifest.json",
        "fixtures/valid/splits_manifest_group.json",
        "fixtures/valid/splits_manifest_items_column.json",
    ] {
        let parsed: SplitsManifest = serde_json::from_value(load(fixture)).unwrap();
        let dumped = serde_json::to_string(&parsed).unwrap();
        assert!(
            !dumped.contains("null"),
            "{fixture} dump contains null: {dumped}"
        );
        let again: SplitsManifest = serde_json::from_str(&dumped).unwrap();
        assert_eq!(parsed, again, "{fixture} dump did not round-trip");
        let name = std::path::Path::new(fixture)
            .file_name()
            .unwrap()
            .to_str()
            .unwrap();
        std::fs::write(dir.join(name), &dumped).unwrap();
    }
}

#[test]
fn encoder_spec_fingerprints_match() {
    let fixture = load("fixtures/fingerprint/encoder_spec_fingerprints.json");
    let encoders = fixture["encoders"].as_array().expect("encoders");
    assert!(!encoders.is_empty());
    for encoder in encoders {
        let fields = &encoder["fingerprint_fields"];
        let expected = encoder["fingerprint"].as_str().unwrap();
        let actual = scm_core::fingerprint::fingerprint(fields).unwrap();
        assert_eq!(actual, expected, "{}", encoder["name"]);
    }
}
