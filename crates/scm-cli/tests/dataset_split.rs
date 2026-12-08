use parquet::file::reader::{FileReader, SerializedFileReader};
use scm_core::types::SplitsManifest;
use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

struct Scratch(PathBuf);

impl Scratch {
    fn new(case: &str) -> Self {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target")
            .join(format!("scm-cli-split-{}-{case}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

#[test]
fn split_errors_use_dataset_exit_codes() {
    let root = Scratch::new("errors");
    for (flags, code, kind) in [
        (vec![], 4, "NOT_FOUND"),
        (vec!["--seed", "-1"], 5, "INVALID_INPUT"),
        (vec!["--strategy", "unknown"], 5, "INVALID_INPUT"),
        (vec!["--k", "-1"], 5, "INVALID_INPUT"),
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_scm"))
            .args(["--json", "dataset", "split"])
            .arg(root.0.join("missing"))
            .args(flags)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(code));
        let payload: Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(payload["error"]["code"], kind);
    }
}

#[test]
fn g2_split_matches_python_golden() {
    let scratch = Scratch::new("parity");
    let oracle: Value =
        serde_json::from_slice(include_bytes!("fixtures/oracle/dataset_split.json")).unwrap();
    for case in ["classification", "regression", "assigned"] {
        let expected = &oracle[case];
        let source = scratch.0.join(format!("{case}.jsonl"));
        let root = scratch.0.join(case);
        fs::write(&source, expected["source"].as_str().unwrap()).unwrap();
        let root_arg = root.to_str().unwrap();
        let mut args = vec![
            "import",
            source.to_str().unwrap(),
            "--out",
            root_arg,
            "--group-column",
            "group",
        ];
        if case == "assigned" {
            args.extend(["--split-column", "role"]);
        }
        dataset(&args);
        if case == "assigned" {
            let path = root.join("dataset.json");
            let mut spec: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
            spec["version"] = expected["version"].clone();
            fs::write(path, spec.to_string()).unwrap();
            fs::write(root.join("excluded.txt"), "00\n").unwrap();
        }

        let original = ["dataset.json", "items.parquet", "excluded.txt"]
            .map(|name| (root.join(name), fs::read(root.join(name)).unwrap()));
        for strategy in [
            "kfold",
            "stratified",
            "group",
            "stratified_group",
            "holdout",
        ] {
            let golden = &expected["strategies"][strategy];
            dataset(&[
                "split",
                root_arg,
                "--strategy",
                strategy,
                "--k",
                "3",
                "--seed",
                "17",
            ]);
            let splits = root.join("splits");
            let mut names: Vec<_> = fs::read_dir(&splits)
                .unwrap()
                .map(|entry| entry.unwrap().file_name().into_string().unwrap())
                .collect();
            names.sort();
            assert_eq!(serde_json::json!(names), golden["files"]);
            let manifest = fs::read(splits.join("splits.json")).unwrap();
            serde_json::from_slice::<SplitsManifest>(&manifest).unwrap();
            assert_eq!(manifest, golden["manifest"].as_str().unwrap().as_bytes());
            assert_eq!(dataset(&["inspect", root_arg])["splits"], golden["inspect"]);
            for (path, bytes) in &original {
                assert_eq!(&fs::read(path).unwrap(), bytes);
            }
            check_partitions(&root, &names, &golden["tables"], case == "assigned");
        }
    }
}

fn dataset(args: &[&str]) -> Value {
    let output = Command::new(env!("CARGO_BIN_EXE_scm"))
        .args(["--json", "dataset"])
        .args(args)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{args:?}: {}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice::<Value>(&output.stdout).unwrap()["data"].clone()
}

fn check_partitions(root: &Path, files: &[String], tables: &Value, assigned: bool) {
    use scm_data::dataset::{read_items_table, read_parquet_rows};
    use std::collections::{BTreeMap, BTreeSet};

    let tables = tables.as_object().unwrap();
    let parquet_files = files.iter().filter_map(|f| f.strip_suffix(".parquet"));
    assert!(parquet_files.eq(tables.keys().map(String::as_str)));
    let items = read_items_table(root).unwrap();
    let eligible: BTreeSet<_> = items
        .item_ids()
        .iter()
        .map(String::as_str)
        .filter(|id| !assigned || *id != "00")
        .collect();
    let mut pool: BTreeSet<String> = eligible.iter().copied().map(str::to_owned).collect();
    for (name, golden) in tables {
        let path = root.join("splits").join(format!("{name}.parquet"));
        let reader = SerializedFileReader::new(fs::File::open(&path).unwrap()).unwrap();
        let metadata = reader.metadata().file_metadata();
        let columns = metadata.schema_descr().columns();
        let expected = golden["schema"]["columns"].as_array().unwrap();
        assert_eq!(columns.len(), expected.len(), "{path:?}");
        for (column, field) in columns.iter().zip(expected) {
            let info = column.self_type().get_basic_info();
            let converted = column.converted_type().to_string();
            // PyArrow exposes legacy UTF8 as the String logical type.
            let utf8 = converted == "UTF8";
            let legacy = if utf8 { "String" } else { "None" };
            let logical = column
                .logical_type_ref()
                .map_or_else(|| legacy.to_owned(), |kind| format!("{kind:?}"));
            let actual = [
                column.path().string(),
                column.physical_type().to_string(),
                logical,
                converted,
                info.repetition().to_string(),
            ];
            let keys = ["name", "physical", "logical", "converted", "repetition"];
            assert_eq!(
                actual,
                keys.map(|key| field[key].as_str().unwrap()),
                "{path:?}"
            );
        }
        let key_values: BTreeMap<_, _> = metadata
            .key_value_metadata()
            .into_iter()
            .flatten()
            .map(|entry| (&entry.key, &entry.value))
            .collect();
        let file_metadata = &golden["schema"]["file_metadata"];
        assert_eq!(&serde_json::json!(key_values), file_metadata, "{path:?}");
        let rows = read_parquet_rows(&path).unwrap();
        let ids: Vec<_> = rows.iter().map(|row| &row["item_id"]).collect();
        assert_eq!(
            &ids,
            &golden["item_ids"]
                .as_array()
                .unwrap()
                .iter()
                .collect::<Vec<_>>()
        );
        assert!(rows.iter().all(|row| row.len() == 2));
        if name == "holdout" {
            let by_role = |role: &str| -> BTreeSet<_> {
                rows.iter()
                    .filter(|row| row["split"] == role)
                    .map(|row| row["item_id"].as_str().unwrap())
                    .collect()
            };
            let train = by_role("train");
            let test = by_role("test");
            assert!(train.is_disjoint(&test));
            assert_eq!(
                train.union(&test).copied().collect::<BTreeSet<_>>(),
                eligible
            );
            assert_eq!(serde_json::json!(test.len()), golden["test_count"]);
            if assigned {
                let roles = items.text_column("split").unwrap();
                let expected: BTreeSet<_> = items
                    .item_ids()
                    .iter()
                    .zip(roles)
                    .filter(|(_, role)| *role == "test")
                    .map(|(id, _)| id.as_str())
                    .collect();
                assert_eq!(test, expected);
            }
            pool = train.into_iter().map(str::to_owned).collect();
        }
    }
    if tables.contains_key("cv") {
        let cv = scm_data::split::read_cv(root, "cv").unwrap();
        let ids: Vec<_> = eligible.into_iter().collect();
        let mut validation = Vec::new();
        let pool: BTreeSet<_> = pool.iter().map(String::as_str).collect();
        assert_eq!(cv.folds.len(), 3);
        for (train, val) in cv.folds {
            let train: BTreeSet<_> = train.into_iter().map(|row| ids[row]).collect();
            let val: BTreeSet<_> = val.into_iter().map(|row| ids[row]).collect();
            assert!(train.is_disjoint(&val));
            assert_eq!(train.union(&val).copied().collect::<BTreeSet<_>>(), pool);
            validation.extend(val);
        }
        validation.sort_unstable();
        assert!(validation.into_iter().eq(pool));
    }
}
