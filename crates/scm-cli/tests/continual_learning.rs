#[path = "../examples/continual_learning.rs"]
mod continual_learning;

use clap::Parser;
use continual_learning::{Args, run};
use scm_cache::{EmbeddingCache, Put};
use scm_core::EncoderSpec;
use scm_data::dataset::{JsonlColumns, import_with_columns};
use serde_json::{Value, json};
use std::fs;

#[test]
fn continual_learning_three_rounds() {
    let temp = tempfile::tempdir().unwrap();
    let source = temp.path().join("items.jsonl");
    let dataset = temp.path().join("dataset");
    let cache = temp.path().join("cache");
    let out = temp.path().join("out");
    let mut lines = String::new();
    let mut items = Vec::new();
    for class in (0..6).rev() {
        // Larger holdout in the first group distinguishes item accuracy from a group mean.
        let test_count = if class < 2 { 2 } else { 1 };
        for i in 0..4 + test_count {
            let text = format!("item {class} {i}");
            let split = if i < test_count { "test" } else { "train" };
            let row = json!({"text": text, "label": format!("c{class}"), "split": split});
            lines.push_str(&format!("{row}\n"));
            let mut vector = [0.0; 6];
            // One held-out item from the second group looks like class 0.
            let feature = if (class, i) == (2, 0) { 0 } else { class };
            vector[feature] = 1.0 + i as f32 / 100.0;
            items.push((scm_cache::hash_text(&text), vector));
        }
    }
    fs::write(&source, lines).unwrap();
    let stamp = "2026-01-01T00:00:00Z";
    let columns = JsonlColumns {
        split: Some("split".into()),
        ..Default::default()
    };
    import_with_columns(
        source.to_str().unwrap(),
        dataset.to_str().unwrap(),
        "classification",
        stamp,
        &columns,
    )
    .unwrap();

    let spec: EncoderSpec = serde_json::from_value(json!({
        "schema_version": 1, "name": "synthetic", "modality": "text",
        "model_id": "scm/synthetic", "revision": "a".repeat(40), "pooling": "mean",
        "dim": 6, "dtype": "float32", "backends": ["ort"], "license": "apache-2.0", "gated": false
    }))
    .unwrap();
    let fp = spec.fingerprint().unwrap();
    let dir = cache.join(&fp);
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("spec.json"), serde_json::to_vec(&spec).unwrap()).unwrap();
    let put = Put {
        backend: "synthetic",
        backend_version: "1",
        created_at: stamp,
        shard_id: None,
    };
    let pairs: Vec<_> = items
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_slice()))
        .collect();
    EmbeddingCache::open(&cache, &fp)
        .unwrap()
        .put_many(&pairs, &put)
        .unwrap();

    let args = Args::parse_from([
        "continual_learning",
        "--dataset",
        dataset.to_str().unwrap(),
        "--cache",
        cache.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
        "--rounds=3",
        "--labels-per-class=2",
        "--seed=7",
    ]);
    run(args).unwrap();
    let log = fs::read_to_string(out.join("rounds.jsonl")).unwrap();
    assert_eq!(log.lines().count(), 3);
    for (i, line) in log.lines().enumerate() {
        let row: Value = serde_json::from_str(line).unwrap();
        let r = i + 1;
        assert_eq!(row.as_object().unwrap().len(), 12);
        assert_eq!(row["round"], r);
        assert_eq!(
            row["new_classes"],
            json!([format!("c{}", i * 2), format!("c{}", i * 2 + 1)])
        );
        assert_eq!(row["labels_added"], 4);
        assert_eq!(row["total_labels"], r * 4);
        assert_eq!(row["baseline_full_retrain_labels"], r * 8);
        let seen = [1.0, 5.0 / 6.0, 7.0 / 8.0];
        assert_eq!(
            row.get("acc_earlier_groups"),
            Some(&json!(i.checked_sub(1).map(|j| seen[j])))
        );
        assert_eq!(row["acc_current_group"], [1.0, 0.5, 1.0][i]);
        assert_eq!(row["acc_seen"], seen[i]);
        assert_eq!(row["baseline_full_retrain_acc_seen"], seen[i]);
        assert_eq!(
            row["baseline_never_retrained_acc_seen"],
            4.0 / (4 + 2 * i) as f64
        );
        for field in ["refit_seconds", "baseline_full_retrain_refit_seconds"] {
            assert!(row[field].as_f64().unwrap() >= 0.0);
        }
    }
    let svg = fs::read_to_string(out.join("plot.svg")).unwrap();
    assert_eq!(svg.matches("<polyline").count(), 3);
    let machine: Value =
        serde_json::from_slice(&fs::read(out.join("machine.json")).unwrap()).unwrap();
    assert_eq!(machine["encoder"], spec.name);
}
