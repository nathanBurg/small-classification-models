//! Seeded dataset partitions and the shared Python/Rust split file format.

use crate::ColumnValues;
use crate::dataset::{self, Report};
use parquet::data_type::{ByteArray, ByteArrayType, Int32Type};
use parquet::file::writer::SerializedFileWriter;
use parquet::schema::parser::parse_message_type;
use scm_core::random::SplitMix64;
use scm_core::types::{HoldoutKind, HoldoutSource, HoldoutSplit, KFoldKind, KFoldSplit, SplitEntry, SplitPool, SplitStrategy, SplitsManifest};
use scm_core::{CliError, DatasetSpec, dataset_version};
use serde_json::json;
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::Path;
use std::sync::Arc;

mod read;
pub use read::{RecordedCv, read_cv};

/// Respect explicit train/val/test roles and never silently discard a saved holdout.
pub fn multilabel_cv<'a>(dir: &Path, name: Option<&'a str>) -> Result<Option<(&'a str, RecordedCv)>, CliError> {
    let name = name.or_else(|| dir.join("splits/splits.json").is_file().then_some("cv"));
    let table = dataset::read_items_table(dir)?;
    let mut test = Vec::new();
    if let Some(roles) = table.text_column("split") {
        let spec = dataset::read_spec(dir)?;
        let excluded = dataset::read_excluded(dir)?.into_iter().collect();
        let (rows, version) = versioned_rows(&spec, &table, &excluded)?;
        let (mut train, mut val) = (Vec::new(), Vec::new());
        for (index, row) in rows.into_iter().enumerate() {
            match roles[row].as_str() {
                "train" => train.push(index),
                "val" => val.push(index),
                "test" => test.push(index),
                _ => return Err(invalid("unknown split role")),
            }
        }
        if !val.is_empty() {
            if name.is_some() {
                return Err(invalid("explicit validation rows cannot be combined with CV splits"));
            }
            return Ok(Some((
                "items.split",
                RecordedCv {
                    dataset_name: spec.name,
                    version,
                    strategy: SplitStrategy::Random,
                    folds: vec![(train.clone(), val)],
                    holdout_train: Some(train),
                    holdout_test: Some(test),
                },
            )));
        }
    }
    let recorded = name.map(|name| read_cv(dir, name).map(|cv| (name, cv))).transpose()?;
    if !test.is_empty() {
        let reserved: HashSet<_> = recorded.as_ref().and_then(|(_, cv)| cv.holdout_test.as_ref()).into_iter().flatten().collect();
        if test.iter().any(|row| !reserved.contains(row)) {
            return Err(invalid("create CV folds with scm dataset split to reserve all test rows"));
        }
    }
    Ok(recorded)
}

/// A cross-validation partition or a standalone holdout.
pub enum Partition<'a> {
    Folds { strategy: SplitStrategy, k: u32 },
    Holdout { test_fraction: &'a str },
}

fn invalid(message: impl ToString) -> CliError {
    CliError::new("INVALID_INPUT", message.to_string())
}

fn buckets<'a>(rows: &[usize], column: Option<&'a [String]>) -> BTreeMap<&'a str, Vec<usize>> {
    let mut buckets = BTreeMap::<_, Vec<_>>::new();
    for &row in rows {
        buckets.entry(column.map_or("", |values| values[row].as_str())).or_default().push(row);
    }
    buckets
}

fn folds(pool: &[usize], k: usize, labels: Option<&[String]>, groups: Option<&[String]>, rng: &mut SplitMix64) -> Result<BTreeMap<usize, i32>, CliError> {
    let classes = buckets(pool, labels);
    if labels.is_some() {
        let short: Vec<_> = classes.iter().filter(|(_, rows)| rows.len() < k).map(|(label, rows)| format!("{label} has {}", rows.len())).collect();
        if !short.is_empty() {
            return Err(invalid(format!("cannot stratify into {k} folds: {}", short.join(", "))));
        }
    }
    if pool.len() < k {
        return Err(invalid(format!("cannot split {} rows into {k} folds", pool.len())));
    }
    if let Some(groups) = groups {
        return grouped_folds(pool, k, labels, groups, &classes, rng);
    }

    let mut offset = 0;
    let mut assigned = BTreeMap::new();
    for mut rows in classes.into_values() {
        rng.shuffle(&mut rows);
        for row in rows {
            assigned.insert(row, offset as i32);
            offset = (offset + 1) % k;
        }
    }
    Ok(assigned)
}

/// Assign each row to a seeded stratified fold, in input row order.
pub fn stratified_assignments(labels: &[String], k: usize, seed: u64) -> Result<Vec<i32>, CliError> {
    if !(2..=i32::MAX as usize).contains(&k) {
        return Err(invalid("k must be an integer from 2 through 2147483647"));
    }
    let rows: Vec<_> = (0..labels.len()).collect();
    Ok(folds(&rows, k, Some(labels), None, &mut SplitMix64::new(seed))?.into_values().collect())
}

fn grouped_folds(pool: &[usize], k: usize, labels: Option<&[String]>, groups: &[String], classes: &BTreeMap<&str, Vec<usize>>, rng: &mut SplitMix64) -> Result<BTreeMap<usize, i32>, CliError> {
    let mut groups: Vec<_> = buckets(pool, Some(groups)).into_values().collect();
    if groups.len() < k {
        return Err(invalid(format!("cannot split {} groups into {k} folds", groups.len())));
    }
    rng.shuffle(&mut groups);
    groups.sort_by_key(|rows| std::cmp::Reverse(rows.len()));
    let mut order: Vec<_> = (0..k).collect();
    rng.shuffle(&mut order);
    let mut counts = vec![BTreeMap::<&str, usize>::new(); k];
    let mut sizes = vec![0; k];
    let mut assigned = BTreeMap::new();
    for (index, rows) in groups.into_iter().enumerate() {
        let histogram = buckets(&rows, labels);
        // Seed each fold, then minimize the increase in squared class shares.
        // With a single bucket this also balances ordinary group folds by size.
        let score = |fold: usize| {
            histogram
                .iter()
                .map(|(label, members)| {
                    let n = members.len() as f64;
                    let count = *counts[fold].get(label).unwrap_or(&0) as f64;
                    n * (2.0 * count + n) / (classes[label].len() as f64).powi(2)
                })
                .sum::<f64>()
        };
        let fold = if index < k {
            order[index]
        } else {
            order.iter().copied().min_by(|&a, &b| score(a).total_cmp(&score(b)).then(sizes[a].cmp(&sizes[b]))).unwrap()
        };
        sizes[fold] += rows.len();
        for (label, members) in histogram {
            *counts[fold].entry(label).or_default() += members.len();
            assigned.extend(members.into_iter().map(|row| (row, fold as i32)));
        }
    }
    Ok(assigned)
}

fn generated_holdout(rows: &[usize], fraction: &str, rng: &mut SplitMix64) -> Result<(HashSet<usize>, String), CliError> {
    let digits = fraction.strip_prefix("0.").unwrap_or("").trim_end_matches('0');
    if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(invalid("test_fraction must be a decimal string in (0, 1)"));
    }
    let fraction = format!("0.{digits}");
    let size = (fraction.parse::<f64>().unwrap() * rows.len() as f64).ceil() as usize;
    if size == 0 || size >= rows.len() {
        return Err(invalid("test_fraction would leave an empty train or test split"));
    }
    let mut shuffled = rows.to_vec();
    rng.shuffle(&mut shuffled);
    Ok((shuffled.into_iter().take(size).collect(), fraction))
}

/// Write a partition bound to the dataset version, replacing the previous SCM split.
pub fn write(path: &str, partition: Partition<'_>, seed: u32) -> Result<Report, CliError> {
    let dir = Path::new(path);
    if !dir.exists() {
        return Err(CliError::new("NOT_FOUND", format!("Dataset not found: {path}")));
    }
    if !dir.is_dir() {
        return Err(invalid(format!("Dataset is not a directory: {path}")));
    }
    let spec: DatasetSpec = serde_json::from_slice(&fs::read(dir.join("dataset.json")).map_err(invalid)?).map_err(invalid)?;
    let table = dataset::read_items_table(dir)?;
    let ids = table.item_ids();
    let excluded: HashSet<_> = dataset::read_excluded(dir)?.into_iter().collect();
    let (rows, version) = versioned_rows(&spec, &table, &excluded)?;
    let labels = &table.column("label").ok_or_else(|| invalid("missing label column"))?.values;
    let roles = table.text_column("split");
    let mut test: HashSet<_> = rows.iter().copied().filter(|&row| roles.is_some_and(|roles| roles[row] == "test")).collect();
    let mut rng = SplitMix64::new(u64::from(seed));
    let mut entries = BTreeMap::new();
    let mut holdout = HoldoutSplit {
        kind: HoldoutKind::Holdout,
        source: HoldoutSource::ItemsSplitColumn,
        strategy: None,
        test_fraction: None,
        seed: None,
        group_column: None,
    };
    let mut assignments = BTreeMap::new();
    match partition {
        Partition::Folds { strategy, k } => {
            if !(2..=i32::MAX as u32).contains(&k) {
                return Err(invalid("k must be an integer from 2 through 2147483647"));
            }
            let pool: Vec<_> = rows.iter().copied().filter(|row| !test.contains(row)).collect();
            let numeric_labels;
            let labels = if matches!(strategy, SplitStrategy::Stratified | SplitStrategy::StratifiedGroup) {
                Some(match labels {
                    ColumnValues::Text(values) => values.as_slice(),
                    ColumnValues::Float(values) => {
                        numeric_labels = values.iter().map(|value| format!("{value:?}")).collect::<Vec<_>>();
                        numeric_labels.as_slice()
                    }
                })
            } else {
                None
            };
            let groups = match strategy {
                SplitStrategy::Group | SplitStrategy::StratifiedGroup => Some(table.text_column("group_id").ok_or_else(|| invalid("split.bad_column: group split requires a group_id column"))?),
                _ => None,
            };
            assignments = folds(&pool, k as usize, labels, groups, &mut rng)?;
            entries.insert(
                "cv".into(),
                SplitEntry::KFold(KFoldSplit {
                    kind: KFoldKind::KFold,
                    k,
                    strategy,
                    seed: seed.into(),
                    pool: if test.is_empty() { SplitPool::All } else { SplitPool::HoldoutTrain },
                    group_column: None,
                }),
            );
        }
        Partition::Holdout { test_fraction } => {
            if roles.is_none() {
                let (generated, fraction) = generated_holdout(&rows, test_fraction, &mut rng)?;
                test = generated;
                holdout.source = HoldoutSource::Generated;
                holdout.strategy = Some(SplitStrategy::Random);
                holdout.test_fraction = Some(fraction);
                holdout.seed = Some(seed.into());
            }
        }
    }
    if assignments.is_empty() || !test.is_empty() {
        entries.insert("holdout".into(), SplitEntry::Holdout(holdout));
    }
    let result = (|| -> Result<_, Box<dyn std::error::Error>> {
        let manifest = SplitsManifest {
            schema_version: 1,
            dataset_version: version,
            splits: entries,
        };
        publish(dir, |stage| {
            if !assignments.is_empty() {
                write_table(
                    stage,
                    "cv",
                    assignments.keys().map(|&row| ids[row].as_str()),
                    SplitValues::Fold(assignments.values().copied().collect()),
                )?;
            }
            if manifest.splits.contains_key("holdout") {
                write_table(
                    stage,
                    "holdout",
                    rows.iter().map(|&row| ids[row].as_str()),
                    SplitValues::Role(rows.iter().map(|row| if test.contains(row) { "test" } else { "train" }).collect()),
                )?;
            }
            scm_core::durable::atomic_replace_text(stage.join("splits.json"), &(serde_json::to_string_pretty(&manifest)? + "\n"))?;
            Ok(())
        })?;
        Ok(manifest)
    })()
    .map_err(invalid)?;
    let absolute = fs::canonicalize(dir).map_err(invalid)?;
    Ok(Report {
        data: json!({"command": "dataset.split", "dataset_dir": absolute, "splits": result.splits}),
        text: format!("Wrote splits to {}", dir.join("splits").display()),
        warnings: Vec::new(),
    })
}

type WriteResult = Result<(), Box<dyn std::error::Error>>;

fn publish(dir: &Path, write_files: impl FnOnce(&Path) -> WriteResult) -> WriteResult {
    let stage = dir.join(".scm-split-stage");
    fs::create_dir(&stage)?;
    let splits = dir.join("splits");
    let next = stage.join("next");
    let previous = stage.join("previous");
    let result = (|| -> WriteResult {
        fs::create_dir(&next)?;
        write_files(&next)?;
        if let Ok(metadata) = fs::symlink_metadata(&splits) {
            if !metadata.is_dir() {
                return Err("splits is not a directory".into());
            }
            for entry in fs::read_dir(&splits)? {
                let entry = entry?;
                if !entry.file_type()?.is_file() || !matches!(entry.file_name().to_str(), Some("cv.parquet" | "holdout.parquet" | "splits.json")) {
                    return Err(format!("cannot replace splits directory containing {}", entry.path().display()).into());
                }
            }
            fs::rename(&splits, &previous)?;
        }
        if let Err(error) = fs::rename(&next, &splits) {
            if previous.exists() {
                fs::rename(&previous, &splits)?;
            }
            return Err(error.into());
        }
        Ok(())
    })();
    if result.is_ok() || !previous.exists() {
        fs::remove_dir_all(stage)?;
    }
    result
}

enum SplitValues {
    Fold(Vec<i32>),
    Role(Vec<&'static str>),
}

fn write_table<'a>(dir: &Path, name: &str, ids: impl Iterator<Item = &'a str>, values: SplitValues) -> WriteResult {
    let field = match values {
        SplitValues::Fold(_) => "REQUIRED INT32 fold;",
        SplitValues::Role(_) => "REQUIRED BINARY split (UTF8);",
    };
    let schema = parse_message_type(&format!("message schema {{ REQUIRED BINARY item_id (UTF8); {field} }}"))?;
    let file = fs::File::create(dir.join(format!("{name}.parquet")))?;
    let mut writer = SerializedFileWriter::new(file, Arc::new(schema), Default::default())?;
    let mut group = writer.next_row_group()?;
    let mut column = group.next_column()?.unwrap();
    let bytes = |value: &str| ByteArray::from(value.as_bytes().to_vec());
    column.typed::<ByteArrayType>().write_batch(&ids.map(bytes).collect::<Vec<_>>(), None, None)?;
    column.close()?;
    let mut column = group.next_column()?.unwrap();
    match values {
        SplitValues::Fold(values) => column.typed::<Int32Type>().write_batch(&values, None, None)?,
        SplitValues::Role(values) => column.typed::<ByteArrayType>().write_batch(&values.into_iter().map(bytes).collect::<Vec<_>>(), None, None)?,
    };
    column.close()?;
    group.close()?;
    writer.close()?;
    Ok(())
}

fn versioned_rows(spec: &DatasetSpec, table: &crate::ItemsTable, excluded: &HashSet<String>) -> Result<(Vec<usize>, String), CliError> {
    let ids = table.item_ids();
    if let Some(id) = excluded.iter().filter(|id| ids.binary_search(id).is_err()).min() {
        return Err(invalid(format!("excluded item_id not in dataset: {id}")));
    }
    let rows: Vec<_> = (0..ids.len()).filter(|&row| !excluded.contains(&ids[row])).collect();
    if rows.is_empty() {
        return Err(invalid("dataset has no non-excluded items"));
    }
    let hashes = table.text_column("content_sha256").ok_or_else(|| invalid("missing content_sha256 column"))?;
    let labels = &table.column("label").ok_or_else(|| invalid("missing label column"))?.values;
    let version_rows: Vec<_> = rows
        .iter()
        .map(|&row| {
            let label = match labels {
                ColumnValues::Text(values) => json!(values[row]),
                ColumnValues::Float(values) => json!(values[row]),
            };
            json!({"item_id": ids[row], "content_sha256": hashes[row], "label": label})
        })
        .collect();
    let version = dataset_version(&version_rows).map_err(invalid)?;
    if version != spec.version {
        return Err(invalid(format!("dataset version mismatch: file has {}, items hash to {version}", spec.version)));
    }
    Ok((rows, version))
}
