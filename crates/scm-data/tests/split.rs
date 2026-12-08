use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::record::RowAccessor;
use scm_core::{dataset_version, types::SplitStrategy::*};
use scm_data::{
    dataset,
    split::{Partition, read_cv, write},
};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
};

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target").join(format!("scm-data-split-{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        let result = Self(root);
        let src = result.0.join("input.jsonl");
        fs::write(
            &src,
            (0..61)
                .map(|i| {
                    json!({"id": format!("{i:02}"), "label": if i < 30 { "a" } else { "b" },
                "group": format!("g{}", i % 15), "text": format!("text {i}")})
                    .to_string()
                        + "\n"
                })
                .collect::<String>(),
        )
        .unwrap();
        let dir = result.dir();
        dataset::import_with_columns(
            src.to_str().unwrap(),
            dir.to_str().unwrap(),
            "classification",
            "2026-01-01T00:00:00Z",
            &dataset::JsonlColumns {
                group: Some("group".into()),
                ..Default::default()
            },
        )
        .unwrap();
        let items = dataset::read_items_table(&dir).unwrap();
        let rows: Vec<_> = (0..60)
            .map(|i| {
                json!({
                    "item_id": items.item_ids()[i], "content_sha256": items.text_column("content_sha256").unwrap()[i],
                    "label": items.text_column("label").unwrap()[i],
                })
            })
            .collect();
        fs::write(dir.join("excluded.txt"), "60\n").unwrap();
        let spec = dir.join("dataset.json");
        let mut meta: Value = serde_json::from_slice(&fs::read(&spec).unwrap()).unwrap();
        meta["version"] = dataset_version(&rows).unwrap().into();
        fs::write(spec, meta.to_string()).unwrap();
        result
    }

    fn dir(&self) -> PathBuf {
        self.0.join("data")
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

#[test]
fn partition_properties() {
    let fixture = Fixture::new();
    let dir = fixture.dir();
    let path = dir.to_str().unwrap();
    let parquet = |name| SerializedFileReader::new(fs::File::open(dir.join("splits").join(name)).unwrap()).unwrap();
    for strategy in [Random, Stratified, Group, StratifiedGroup] {
        for k in [2, 3, 5, 7] {
            let split = |seed| {
                write(path, Partition::Folds { strategy, k }, seed).unwrap();
                parquet("cv.parquet")
                    .get_row_iter(None)
                    .unwrap()
                    .map(|row| {
                        let row = row.unwrap();
                        (row.get_string(0).unwrap().parse::<usize>().unwrap(), row.get_int(1).unwrap())
                    })
                    .collect::<Vec<_>>()
            };
            let rows = split(42);
            assert_eq!(rows, split(42));
            assert_ne!(rows, split(43));
            assert_eq!(rows.iter().map(|&(id, _)| id).collect::<Vec<_>>(), (0..60).collect::<Vec<_>>());
            assert_eq!(rows.iter().map(|&(_, fold)| fold).collect::<BTreeSet<_>>(), (0..k as i32).collect());
            let mut groups = BTreeMap::new();
            for &(id, fold) in &rows {
                if matches!(strategy, Group | StratifiedGroup) {
                    assert_eq!(*groups.entry(id % 15).or_insert(fold), fold);
                }
            }
            if matches!(strategy, Stratified | StratifiedGroup) {
                // Each fixture group contributes two rows of each class.
                let tolerance = if strategy == Stratified { 1.0 } else { 2.0 };
                for fold in 0..k as i32 {
                    for class in 0..2 {
                        let n = rows.iter().filter(|&&(id, f)| f == fold && id / 30 == class).count();
                        assert!((n as f64 - 30.0 / f64::from(k)).abs() <= tolerance);
                    }
                }
            }
        }
    }
    for (strategy, k, expected) in [
        (Random, 61, "cannot split 60 rows into 61 folds"),
        (Group, 16, "cannot split 15 groups into 16 folds"),
        (Stratified, 31, "cannot stratify into 31 folds: a has 30, b has 30"),
    ] {
        assert_eq!(write(path, Partition::Folds { strategy, k }, 42).err().unwrap().message, expected);
    }
    let holdout = |seed| {
        write(path, Partition::Holdout { test_fraction: "0.20" }, seed).unwrap();
        parquet("holdout.parquet")
            .get_row_iter(None)
            .unwrap()
            .map(|row| {
                let row = row.unwrap();
                (row.get_string(0).unwrap().parse::<usize>().unwrap(), row.get_string(1).unwrap().clone())
            })
            .collect::<Vec<_>>()
    };
    let roles = holdout(42);
    assert_eq!(roles, holdout(42));
    assert_ne!(roles, holdout(43));
    assert_eq!(roles.iter().map(|(id, _)| *id).collect::<Vec<_>>(), (0..60).collect::<Vec<_>>());
    assert_eq!(roles.iter().filter(|(_, role)| role == "test").count(), 12);
    assert_eq!(roles.iter().filter(|(_, role)| role == "train").count(), 48);
    assert!(!dir.join("splits/cv.parquet").exists());

    write(path, Partition::Folds { strategy: StratifiedGroup, k: 5 }, 42).unwrap();
    assert!(!dir.join("splits/holdout.parquet").exists());
    let expected: Value = serde_json::from_slice(include_bytes!("fixtures/oracle/split.json")).unwrap();
    let manifest: Value = serde_json::from_slice(&fs::read(dir.join("splits/splits.json")).unwrap()).unwrap();
    assert_eq!(manifest, expected["manifest"]);
    dataset::inspect(path).unwrap();
    let recorded = read_cv(&dir, "cv");
    assert_eq!(json!(recorded.is_ok()), expected["pool_valid"]);
    let folds = recorded.unwrap().folds;
    assert_eq!(json!(folds), expected["folds"]);
    let mut test_ids: Vec<_> = folds.into_iter().flat_map(|(_, test)| test).collect();
    test_ids.sort_unstable();
    assert_eq!(json!(test_ids), expected["sorted_test_ids"]);
    assert_eq!(test_ids, (0..60).collect::<Vec<_>>());
}

#[test]
#[ignore = "exports the Rust-written dataset for oracle regeneration"]
fn dump_split_oracle() {
    let output = PathBuf::from(std::env::var_os("SCM_SPLIT_ORACLE_DIR").unwrap());
    let fixture = Fixture::new();
    let dir = fixture.dir();
    write(dir.to_str().unwrap(), Partition::Folds { strategy: StratifiedGroup, k: 5 }, 42).unwrap();
    fs::create_dir(&output).unwrap();
    fs::create_dir(output.join("splits")).unwrap();
    for name in ["dataset.json", "items.parquet", "excluded.txt", "splits/splits.json", "splits/cv.parquet"] {
        fs::copy(dir.join(name), output.join(name)).unwrap();
    }
}
