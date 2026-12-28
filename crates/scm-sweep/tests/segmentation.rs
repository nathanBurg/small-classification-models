use scm_cache::{EmbeddingCache, Put};
use scm_core::{EncoderSpec, Error, Result, TrialStatus, fingerprint};
use scm_data::{Column, ColumnValues, ItemsTable, write_items};
use scm_models::{RidgeTrainer, Sample, Trainer};
use scm_sweep::{Family, Head, Labels, SweepConfig, Sweeper, Task, segmentation::*};
use serde_json::{Value, json};
use std::{
    collections::BTreeSet,
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
};

const DATE: &str = "2026-01-01T00:00:00Z";
const LABEL_FORMAT: &str = "scm-seg-labels-v1";

fn write_json(path: &Path, value: &Value) {
    fs::write(path, serde_json::to_vec(value).unwrap()).unwrap();
}

struct Fixture {
    root: PathBuf,
    grid: PathBuf,
    sidecar: PathBuf,
    version: String,
    items: Value,
    spec: Value,
    h: usize,
    w: usize,
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

impl Fixture {
    fn new(h: usize, w: usize, patch_size: usize) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let root = std::env::temp_dir().join(format!("scm-seg-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        fs::create_dir(&root).unwrap();
        let version = format!("sha256:{}", "a".repeat(64));
        let spec = json!({
            "schema_version":1, "name":"test-encoder", "modality":"image", "model_id":"fixture",
            "revision":"fixture", "pooling":"patch_grid", "dim":h*w*2, "dtype":"f32",
            "backends":["test"], "license":"MIT",
            "extra":{"segmentation_embed":{"format":"scm-seg-grid-v1", "resize":"squash", "input_size":224, "storage":"flat_grid_f32"}}
        });
        let fp = serde_json::from_value::<EncoderSpec>(spec.clone()).unwrap().fingerprint().unwrap();
        let grid = root.join(fp);
        let sidecar = grid.join("segmentation").join(&version[7..]);
        fs::create_dir_all(&sidecar).unwrap();
        let items = json!(
            (0..4)
                .map(|i| json!({
                    "item_id":format!("image{i}"), "content_sha256":format!("{i:064x}"), "mask_sha256":"f".repeat(64)
                }))
                .collect::<Vec<_>>()
        );
        let fixture = Self {
            root,
            grid,
            sidecar,
            version,
            items,
            spec,
            h,
            w,
        };
        write_json(
            &fixture.root.join("dataset.json"),
            &json!({
                "schema_version":1, "name":"test-set", "version":fixture.version, "created_at":DATE,
                "modalities":{"image":"image"}, "task":{"type":"segmentation","target":"label",
                    "segmentation":{"class_map":{"0":"zero","2":"two","5":"five"}, "ignore_index":255, "mask_format":"png_indexed"}}
            }),
        );
        let column = |name: &str, key: &str| Column {
            name: name.into(),
            values: ColumnValues::Text(fixture.items.as_array().unwrap().iter().map(|item| item[key].as_str().unwrap().into()).collect()),
        };
        write_items(
            &fixture.root.join("items.parquet"),
            &ItemsTable {
                columns: vec![
                    column("item_id", "item_id"),
                    column("content_sha256", "content_sha256"),
                    column("image", "item_id"),
                    column("mask", "item_id"),
                    column("label", "mask_sha256"),
                ],
            },
        )
        .unwrap();
        write_json(
            &fixture.grid.join("segmentation.json"),
            &json!({
                "format":"scm-seg-grid-v1", "encoder":"test-encoder", "patch_dim":2,
                "row_layout":"flat_patch_row_major", "ignore_index":255, "label_rule":"majority_non_ignore_tie_lowest_index", "mask_resize":"nearest",
                "inference":{"grid_h":h,"grid_w":w,"patch_size":patch_size,"prefix_tokens":1,"input_size":224,"resize":"squash","upsample":"bilinear"}
            }),
        );
        fixture.sidecar(&fixture.items, "items_sha256", None, 0);
        fixture.cache_rows(4, h * w * 2);
        fixture
    }

    fn fp(&self) -> &str {
        self.grid.file_name().unwrap().to_str().unwrap()
    }

    fn sidecar(&self, items: &Value, metadata_key: &str, override_value: Option<&str>, first_label: u8) {
        write_json(
            &self.sidecar.join("items.json"),
            &json!({
                "format":LABEL_FORMAT,"dataset_version":self.version,"encoder":"test-encoder","encoder_fingerprint":self.fp(),"items":items
            }),
        );
        let count = items.as_array().unwrap().len();
        let patches = self.h * self.w;
        let n = count * patches;
        let mut metadata = json!({
            "format":LABEL_FORMAT,"dataset_version":self.version,"encoder_fingerprint":self.fp(),
            "n_items":count.to_string(),"grid_h":self.h.to_string(),"grid_w":self.w.to_string(),
            "patch_dim":"2","ignore_index":"255","items_sha256":fingerprint(items).unwrap()
        });
        if let Some(value) = override_value {
            metadata[metadata_key] = json!(value);
        }
        let mut header = serde_json::to_vec(&json!({
            "__metadata__":metadata,
            "labels":{"dtype":"U8","shape":[count, patches],"data_offsets":[0,n]},
            "majority_share":{"dtype":"F32","shape":[count, patches],"data_offsets":[n,5*n]}
        }))
        .unwrap();
        header.resize(header.len().next_multiple_of(8), b' ');
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header);
        bytes.extend((0..n).map(|i| [first_label, 255, 5, 2][i % patches % 4]));
        for _ in 0..n {
            bytes.extend(0.75_f32.to_le_bytes());
        }
        fs::write(self.sidecar.join("labels.safetensors"), bytes).unwrap();
    }

    fn cache_rows(&self, count: usize, dim: usize) {
        let spec_path = self.grid.join("spec.json");
        let mut spec = self.spec.clone();
        spec["dim"] = json!(dim);
        write_json(&spec_path, &spec);
        let shards = self.grid.join("shards");
        if shards.exists() {
            fs::remove_dir_all(shards).unwrap();
        }
        let row: Vec<_> = (0..dim).map(|i| i as f32).collect();
        let rows: Vec<_> = self.items.as_array().unwrap()[..count]
            .iter()
            .map(|item| (item["content_sha256"].as_str().unwrap(), row.as_slice()))
            .collect();
        EmbeddingCache::open(&self.root, self.fp())
            .unwrap()
            .put_many(
                &rows,
                &Put {
                    backend: "test",
                    backend_version: "1",
                    created_at: DATE,
                    shard_id: None,
                },
            )
            .unwrap();
        write_json(&spec_path, &self.spec);
    }

    fn load(&self) -> Result<PatchTable> {
        load_patch_table(&self.grid, &self.root)
    }
}

fn invalid<T: std::fmt::Debug>(result: Result<T>, expected: &str) {
    let Err(Error::InvalidInput(message)) = result else {
        panic!("expected InvalidInput, got {result:?}");
    };
    assert!(message.contains(expected), "{message}");
}

#[test]
fn round_trip_and_grouped_trainer() {
    let fixture = Fixture::new(2, 2, 14);
    assert_eq!(find_grid_cache(&fixture.root, &fixture.root).unwrap(), fixture.grid);
    let table = fixture.load().unwrap();
    assert_eq!(table.grid, (2, 2));
    assert_eq!(table.patch_dim, 2);
    assert_eq!(table.class_indices, [0, 2, 5]);
    assert_eq!(table.class_names, ["zero", "two", "five"]);
    assert_eq!(table.y, [0, 2, 1].repeat(4));
    assert_eq!(table.x, [0., 1., 4., 5., 6., 7.].repeat(4));
    assert_eq!(table.share, [0.75; 12]);
    assert_eq!(table.image, [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]);
    let folds = grouped_folds(&table, 2, 12).unwrap();
    assert_eq!(folds, grouped_folds(&table, 2, 12).unwrap());
    assert!((0..12).any(|seed| grouped_folds(&table, 2, seed).unwrap() != folds));
    let mut seen = Vec::new();
    for (train, val) in &folds {
        assert!(val.iter().all(|&v| train.iter().all(|&t| table.image[v] != table.image[t])));
        seen.extend_from_slice(val);
    }
    seen.sort_unstable();
    assert_eq!(seen, (0..12).collect::<Vec<_>>());
    invalid(grouped_folds(&table, 5, 12), "nonempty images");
    invalid(grouped_folds(&table, 1, 12), "at least two folds");

    let data = table.to_dataset();
    assert_eq!(data.width, 2);
    assert_eq!(
        data.labels,
        Labels::Class {
            y: table.y.clone(),
            names: table.class_names.clone()
        }
    );
    let result = Sweeper::new(SweepConfig {
        task: Task::Classification,
        families: vec![Family::Logreg { c: vec![1.0] }],
        n_splits: 2,
        max_trials: Some(1),
        time_budget: None,
        max_minutes: None,
        seed: 12,
        folds: Some(folds),
        metric: None,
    })
    .fit(&data)
    .unwrap();
    assert_eq!(result.predict(&data.x, data.width).unwrap().len(), 12);
}

#[test]
fn dinov3_geometry_and_training_sampling() {
    let fixture = Fixture::new(14, 14, 16);
    let mut table = fixture.load().unwrap();
    assert_eq!((table.grid, table.patch_size), ((14, 14), 16));
    assert_eq!(table.y.len(), 4 * 147);
    for (train, val) in grouped_folds(&table, 2, 12).unwrap() {
        assert_eq!(train.len(), 2 * MAX_PATCHES_PER_IMAGE);
        assert_eq!(val.len(), 2 * 147);
    }
    let rows: Vec<_> = (0..147).collect();
    let sample = subsample_train(&table, &rows, 12, 0);
    assert_eq!(sample.len(), MAX_PATCHES_PER_IMAGE);
    assert_eq!(sample, subsample_train(&table, &rows, 12, 0));
    assert!(sample.windows(2).all(|pair| pair[0] < pair[1]));
    assert_eq!(sample.iter().map(|&row| table.y[row]).collect::<BTreeSet<_>>(), BTreeSet::from([0, 1, 2]));

    table.image = (0..MAX_TRAIN_PATCHES + 3).map(|row| row / MAX_PATCHES_PER_IMAGE).collect();
    table.y = (0..table.image.len()).map(|row| row % 3).collect();
    table.item_ids = (0..=table.image.last().copied().unwrap()).map(|i| i.to_string()).collect();
    let all: Vec<_> = (0..table.image.len()).collect();
    assert_eq!(subsample_train(&table, &all, 12, 2).len(), MAX_TRAIN_PATCHES);
}

#[test]
fn filters_subsample_keeps_more_than_64_pixels() {
    let n = 80;
    let (gray, mask) = (vec![0.2; n * n], vec![1u8; n * n]);
    let table = pixel_table(
        &[PixelSource {
            id: "a",
            gray: &gray,
            mask: &mask,
            width: n,
            height: n,
        }],
        vec![1],
        vec!["m".into()],
        1,
    )
    .unwrap();
    let rows: Vec<_> = (0..table.y.len()).collect();
    assert_eq!(subsample_train(&table, &rows, 1, 0).len(), MAX_PIXELS_PER_IMAGE);
}

#[test]
fn rejects_inconsistent_sidecars_and_cache_rows() {
    let fixture = Fixture::new(2, 2, 14);
    for key in ["items_sha256", "dataset_version"] {
        fixture.sidecar(&fixture.items, key, Some("wrong"), 0);
        invalid(fixture.load(), key);
    }
    let index_path = fixture.sidecar.join("items.json");
    let mut index: Value = serde_json::from_slice(&fs::read(&index_path).unwrap()).unwrap();
    index["dataset_version"] = json!("sha256:other");
    write_json(&index_path, &index);
    invalid(fixture.load(), "items.json");

    let mut changed = fixture.items.clone();
    changed.as_array_mut().unwrap().pop();
    fixture.sidecar(&changed, "", None, 0);
    invalid(fixture.load(), "missing dataset item image3");
    changed = fixture.items.clone();
    changed[0]["content_sha256"] = json!("e".repeat(64));
    fixture.sidecar(&changed, "", None, 0);
    invalid(fixture.load(), "binding mismatch for item image0");
    fixture.sidecar(&fixture.items, "", None, 3);
    invalid(fixture.load(), "unknown label 3 for item image0");
    let labels = fixture.sidecar.join("labels.safetensors");
    let mut bytes = fs::read(&labels).unwrap();
    bytes.pop();
    fs::write(&labels, bytes).unwrap();
    invalid(fixture.load(), "truncated safetensors");
    fixture.sidecar(&fixture.items, "", None, 0);
    let mut bytes = fs::read(&labels).unwrap();
    let offset = bytes.windows(6).position(|part| part == b"[0,16]").unwrap();
    bytes[offset + 1] = b'1';
    fs::write(&labels, bytes).unwrap();
    invalid(fixture.load(), "safetensors header or payload");
    fixture.sidecar(&fixture.items, "", None, 0);

    let mut spec = fixture.spec.clone();
    spec["dim"] = json!(7);
    write_json(&fixture.grid.join("spec.json"), &spec);
    invalid(fixture.load(), "expected patch_grid pooling and dim");
    fixture.cache_rows(3, 8);
    invalid(fixture.load(), "cache miss for item image3");
    fixture.cache_rows(4, 7);
    invalid(fixture.load(), "vector dim 7");
}

#[test]
fn excludes_dataset_items_before_binding() {
    let fixture = Fixture::new(2, 2, 14);
    fs::write(fixture.root.join("excluded.txt"), "image3\n").unwrap();
    invalid(fixture.load(), "binding mismatch for item image3");
    let mut items = fixture.items.clone();
    items.as_array_mut().unwrap().pop();
    fixture.sidecar(&items, "", None, 0);
    assert_eq!(fixture.load().unwrap().item_ids, ["image0", "image1", "image2"]);
}

#[test]
fn requires_one_grid_cache_candidate() {
    let fixture = Fixture::new(2, 2, 14);
    invalid(find_grid_cache(&fixture.root.join("absent"), &fixture.root), "run scm embed first");
    let other_id = "b".repeat(64);
    let other = fixture.root.join(&other_id);
    let other_sidecar = other.join(fixture.sidecar.strip_prefix(&fixture.grid).unwrap());
    fs::create_dir_all(&other_sidecar).unwrap();
    fs::copy(fixture.grid.join("segmentation.json"), other.join("segmentation.json")).unwrap();
    for name in ["items.json", "labels.safetensors"] {
        fs::copy(fixture.sidecar.join(name), other_sidecar.join(name)).unwrap();
    }
    invalid(
        find_grid_cache(&fixture.root, &fixture.root),
        &format!(
            "more than one segmentation encoder cache matches this dataset: {}",
            [fixture.fp(), &other_id].into_iter().min().unwrap()
        ),
    );
}

fn segmentation_config(table: &PatchTable) -> SweepConfig {
    SweepConfig {
        task: Task::Segmentation,
        families: vec![
            Family::Logreg { c: vec![1.0] },
            Family::Ridge { alpha: vec![1.0] },
            Family::Rf {
                n_estimators: vec![4],
                max_depth: vec![3],
            },
        ],
        n_splits: 2,
        max_trials: None,
        time_budget: None,
        max_minutes: None,
        seed: 12,
        folds: Some(grouped_folds(table, 2, 12).unwrap()),
        metric: Some("accuracy"),
    }
}

#[test]
fn segmentation_sweep_scores_original_indices_and_ranks_by_miou() {
    let table = Fixture::new(2, 2, 14).load().unwrap();
    let config = segmentation_config(&table);
    let folds = config.folds.clone().unwrap();
    let all_rows: Vec<_> = (0..table.y.len()).collect();
    let refit = subsample_train(&table, &all_rows, config.seed, config.n_splits);
    let result = Sweeper::new(config)
        .with_segmentation(table.class_indices.clone(), refit)
        .with_full_metrics()
        .fit(&table.to_dataset())
        .unwrap();
    assert_eq!(result.folds, folds);
    assert_eq!(result.trials.len(), 3);
    for trial in &result.trials {
        assert_eq!(trial.status, TrialStatus::Ok, "{:?}", trial.error);
        assert_eq!(trial.cv.as_ref().unwrap().splits, "image_grouped");
        assert!(trial.holdout_metrics.is_none());
        assert!(trial.head_bytes.is_some());
        let metrics = trial.cv_metrics.as_ref().unwrap();
        for name in ["miou", "pixel_accuracy", "mean_class_accuracy", "iou_0", "iou_2", "iou_5"] {
            assert!((0.0..=1.0).contains(&metrics[name]));
            assert_eq!(trial.cv_metrics_n_folds.as_ref().unwrap()[name], folds.len() as u32);
        }
        assert!(!metrics.contains_key("iou_1"));
        let mut keys: Vec<_> = metrics.keys().map(String::as_str).collect();
        keys.sort_unstable();
        assert_eq!(keys, ["iou_0", "iou_2", "iou_5", "mean_class_accuracy", "miou", "pixel_accuracy"]);
    }
    let winner = &result.leaderboard[0];
    let mut scores: Vec<_> = result.trials.iter().map(|trial| trial.cv_metrics.as_ref().unwrap()["miou"]).collect();
    scores.sort_by(|a, b| b.total_cmp(a));
    assert_eq!(result.leaderboard.iter().map(|row| row.score).collect::<Vec<_>>(), scores);
    let summary = result.summary.unwrap();
    assert_eq!(summary.best_trial_id, winner.trial_id);
    assert_eq!(summary.task.task_type, Task::Segmentation);
    assert_eq!(summary.task.primary_metric.as_deref(), Some("miou"));
    assert_eq!(summary.task.classes.as_ref(), Some(&table.class_names));
    assert_eq!(summary.search.cv.splits, "image_grouped");
    assert_eq!(summary.objectives["miou"], 1.0);
}

#[test]
fn segmentation_sweep_refits_on_supplied_rows() {
    let table = Fixture::new(2, 2, 14).load().unwrap();
    let mut config = segmentation_config(&table);
    config.families = vec![Family::Ridge { alpha: vec![1.0] }];
    let refit: Vec<_> = (0..table.y.len()).filter(|&row| table.y[row] != 2).collect();
    let result = Sweeper::new(config)
        .with_segmentation(table.class_indices.clone(), refit.clone())
        .with_full_metrics()
        .fit(&table.to_dataset())
        .unwrap();
    let Some(Head::Linear(head)) = result.best else {
        panic!("expected a refit ridge head, got {:?}", result.trials);
    };
    assert_eq!(head.n_train, refit.len());
    let expected = RidgeTrainer { alpha: 1.0 }
        .fit(
            &Sample {
                x: refit.iter().flat_map(|&row| table.x[row * table.width..][..table.width].iter().copied()).collect(),
                y: refit.iter().map(|&row| table.y[row]).collect(),
                width: table.width,
                classes: table.class_names.clone(),
                val_x: Vec::new(),
                val_y: Vec::new(),
            },
            result.trials[0].seed as i64,
        )
        .unwrap();
    assert_eq!(head.coef, expected.coef);
    assert_eq!(head.intercept, expected.intercept);
}

#[test]
fn segmentation_sweep_validates_mode_inputs() {
    let table = Fixture::new(2, 2, 14).load().unwrap();
    let data = table.to_dataset();
    assert!(matches!(
        Sweeper::new(segmentation_config(&table)).fit(&data),
        Err(Error::NotImplemented(message)) if message == "segmentation is not implemented yet"
    ));

    let mut config = segmentation_config(&table);
    config.folds = None;
    invalid(
        Sweeper::new(config).with_segmentation(table.class_indices.clone(), vec![0]).fit(&data),
        "segmentation sweep needs image-grouped folds",
    );

    for indices in [vec![0, 2], vec![0, 5, 2], vec![0, 2, 2], vec![0, 2, 255], vec![0, 2, u32::MAX]] {
        invalid(Sweeper::new(segmentation_config(&table)).with_segmentation(indices, vec![0]).fit(&data), "segmentation class ind");
    }
    for rows in [vec![], vec![0, 0], vec![table.y.len()]] {
        invalid(
            Sweeper::new(segmentation_config(&table)).with_segmentation(table.class_indices.clone(), rows).fit(&data),
            "segmentation refit rows",
        );
    }

    let mut config = segmentation_config(&table);
    config.families = vec![Family::LinearSvr { c: vec![1.0] }];
    invalid(
        Sweeper::new(config).with_segmentation(table.class_indices.clone(), vec![0]).fit(&data),
        "linear_svr does not support classification",
    );
}

#[test]
fn segmentation_sweep_excludes_svc_when_refit_rows_exceed_kernel_cache() {
    use scm_sweep::SweepArgs;
    let mut table = Fixture::new(2, 2, 14).load().unwrap();
    // 160 images x 64 patches = 10,240 rows, above the 7,240-row SVC kernel cache limit,
    // while each 2-fold training half stays below it.
    let (images, patches) = (160, 64);
    let rows = images * patches;
    table.width = 2;
    table.x = (0..rows)
        .flat_map(|row| {
            let class = (row % 3) as f64;
            [class * 3.0 + (row % 7) as f64 * 0.1, class * -2.0 + (row % 5) as f64 * 0.1]
        })
        .collect();
    table.y = (0..rows).map(|row| [0, 1, 2][row % 3]).collect();
    table.image = (0..rows).map(|row| row / patches).collect();
    table.item_ids = (0..images).map(|i| format!("image{i}")).collect();
    table.share = vec![1.0; rows];
    let progress = |_: usize, _: usize| Ok(());
    let args = SweepArgs {
        dataset: "unused",
        preset: "app_baseline",
        out: "unused",
        stub_encoder: false,
        folds: 2,
        task: "segmentation",
        seed: 12,
        batch_size: 32,
        device: "cpu",
        modality: None,
        time_budget: "5m",
        max_trials: None,
        max_minutes: None,
        deep_mlp: false,
        cancelled: || false,
        progress: &progress,
        max_threads: None,
        max_memory: None,
        feature_ops: None,
        objectives: None,
        threshold_target: None,
    };
    let all: Vec<_> = (0..rows).collect();
    assert!(subsample_train(&table, &all, 12, 2).len() > SVC_KERNEL_MAX_ROWS);

    let (result, _) = scm_sweep::segmentation::fit(&args, &table).expect("sweep refits without TRAIN_FAILED");
    assert!(result.best.is_some());
    assert!(result.trials.iter().filter(|t| t.status == TrialStatus::Ok).all(|t| t.config.family != scm_core::ModelFamily::Svc));
    let excluded: Vec<_> = result.trials.iter().filter(|t| t.status == TrialStatus::Pruned).collect();
    assert_eq!(excluded.len(), 1);
    assert_eq!(excluded[0].config.family, scm_core::ModelFamily::Svc);
    assert!(excluded[0].error.as_deref().unwrap().starts_with("svc excluded"));
    assert!(!result.leaderboard.iter().any(|row| row.trial_id == excluded[0].trial_id));

    // Below the limit SVC stays a candidate and no exclusion is logged.
    let small = Fixture::new(2, 2, 14).load().unwrap();
    let (result, _) = scm_sweep::segmentation::fit(&args, &small).unwrap();
    assert!(result.trials.iter().all(|t| t.status != TrialStatus::Pruned));
    assert!(result.trials.iter().any(|t| t.config.family == scm_core::ModelFamily::Svc));
}
