use super::*;
use parquet::basic::{ConvertedType, LogicalType, Repetition, Type};
use parquet::file::reader::{FileReader, SerializedFileReader};
use scm_core::types::KFoldSplit;
use std::collections::{BTreeSet, HashMap};

type Fold = (Vec<usize>, Vec<usize>);

/// Recorded folds indexed in non-excluded items.parquet row order.
pub struct RecordedCv {
    pub dataset_name: String,
    pub version: String,
    pub strategy: SplitStrategy,
    pub folds: Vec<Fold>,
    pub holdout_train: Option<Vec<usize>>,
    pub holdout_test: Option<Vec<usize>>,
}

fn error(code: &str, message: impl std::fmt::Display) -> CliError {
    invalid(format!("split.{code}: {message}"))
}

fn repr(text: &str) -> String {
    dataset::python_id_repr(text)
}

fn list_repr<'a>(items: impl IntoIterator<Item = &'a str>) -> String {
    format!("[{}]", items.into_iter().map(repr).collect::<Vec<_>>().join(", "))
}

/// Load validated partitions using the same item ordering as the embedding cache.
pub fn read_cv(dir: &Path, name: &str) -> Result<RecordedCv, CliError> {
    if name.is_empty() || matches!(name, "holdout" | "splits") {
        return Err(invalid("cv must be a non-empty split name"));
    }
    let root = dir.join("splits");
    let path = root.join("splits.json");
    if !path.is_file() {
        return Err(error("manifest_mismatch", "missing splits.json"));
    }
    let raw: serde_json::Value = serde_json::from_slice(&fs::read(&path).map_err(invalid)?).map_err(|_| error("manifest_invalid", "splits.json is not valid JSON"))?;
    let manifest: SplitsManifest = serde_json::from_value(raw).map_err(|err| {
        if err.to_string().contains("pool holdout.train requires a holdout entry") {
            error("manifest_mismatch", "pool is holdout.train but holdout is missing")
        } else {
            error("manifest_invalid", "splits.json does not match the manifest schema")
        }
    })?;
    let spec = dataset::read_spec(dir)?;
    let table = dataset::read_items_table(dir)?;
    let excluded: HashSet<_> = dataset::read_excluded(dir)?.into_iter().collect();
    let (rows, version) = super::versioned_rows(&spec, &table, &excluded)?;
    if manifest.dataset_version != version {
        return Err(error(
            "stale_dataset_version",
            format!("splits.json dataset_version {} does not match dataset {version}", repr(&manifest.dataset_version)),
        ));
    }
    let paths = fs::read_dir(&root).map_err(invalid)?.collect::<Result<Vec<_>, _>>().map_err(invalid)?;
    let files: BTreeSet<_> = paths
        .iter()
        .map(fs::DirEntry::path)
        .filter(|path| path.is_file() && path.extension().is_some_and(|ext| ext == "parquet"))
        .filter_map(|path| path.file_stem().map(|stem| stem.to_string_lossy().into_owned()))
        .collect();
    let keys: BTreeSet<_> = manifest.splits.keys().cloned().collect();
    if keys != files {
        return Err(error(
            "manifest_mismatch",
            format!(
                "manifest keys {} do not match parquet files {}",
                list_repr(keys.iter().map(String::as_str)),
                list_repr(files.iter().map(String::as_str))
            ),
        ));
    }
    let index = rows.iter().enumerate().map(|(position, &row)| (table.item_ids()[row].as_str(), position)).collect();
    let reader = Reader {
        root: &root,
        index,
        excluded: &excluded,
        table: &table,
        rows: &rows,
        spec: &spec,
    };
    let mut holdout = None;
    if let Some(SplitEntry::Holdout(entry)) = manifest.splits.get("holdout") {
        let (train, test) = reader.holdout()?;
        if let Some(groups) = reader.groups(entry.strategy, entry.group_column.as_deref())? {
            let train_groups: BTreeSet<_> = train.iter().map(|&row| groups[rows[row]].as_str()).collect();
            let test_groups: BTreeSet<_> = test.iter().map(|&row| groups[rows[row]].as_str()).collect();
            let shared: Vec<_> = train_groups.intersection(&test_groups).take(3).copied().collect();
            if !shared.is_empty() {
                return Err(error("holdout_conflict", format!("group_id shared by holdout train and test: {}", list_repr(shared))));
            }
        }
        holdout = Some((train, test));
    }
    let mut selected = None;
    for (key, entry) in &manifest.splits {
        if let SplitEntry::KFold(entry) = entry {
            let folds = reader.folds(key, entry, holdout.as_ref())?;
            if key == name {
                selected = Some((folds, entry.strategy));
            }
        }
    }
    let (folds, strategy) = selected.ok_or_else(|| error("manifest_mismatch", format!("manifest has no entry for {name}")))?;
    let (holdout_train, holdout_test) = holdout.unzip();
    Ok(RecordedCv {
        dataset_name: spec.name,
        version,
        strategy,
        folds,
        holdout_train,
        holdout_test,
    })
}

struct Reader<'a> {
    root: &'a Path,
    index: HashMap<&'a str, usize>,
    excluded: &'a HashSet<String>,
    table: &'a crate::ItemsTable,
    rows: &'a [usize],
    spec: &'a DatasetSpec,
}

impl Reader<'_> {
    fn read<V>(&self, name: &str, column: &str, value: impl Fn(&parquet::record::Row, usize) -> parquet::errors::Result<V>) -> Result<Vec<(usize, V)>, CliError> {
        use parquet::record::RowAccessor;
        let file = format!("{name}.parquet");
        let input = fs::File::open(self.root.join(&file)).map_err(|err| {
            if err.kind() == std::io::ErrorKind::NotFound {
                error("manifest_mismatch", format!("missing {file}"))
            } else {
                invalid(err)
            }
        })?;
        let reader = SerializedFileReader::new(input).map_err(invalid)?;
        let fields = reader.metadata().file_metadata().schema().get_fields();
        let names: Vec<_> = fields.iter().map(|field| field.name()).collect();
        if names.len() != 2 || !names.contains(&"item_id") || !names.contains(&column) {
            return Err(error("bad_column", format!("{file} columns {} != {}", list_repr(names), list_repr(["item_id", column]))));
        }
        for field in fields {
            let info = field.get_basic_info();
            let string = field.name() != "fold";
            let valid = field.is_primitive()
                && info.repetition() == Repetition::REQUIRED
                && if string {
                    field.get_physical_type() == Type::BYTE_ARRAY && matches!((info.logical_type_ref(), info.converted_type()), (Some(LogicalType::String), _) | (None, ConvertedType::UTF8))
                } else {
                    field.get_physical_type() == Type::INT32
                        && match info.logical_type_ref() {
                            Some(LogicalType::Integer(int)) => int.bit_width == 32 && int.is_signed,
                            None => matches!(info.converted_type(), ConvertedType::NONE | ConvertedType::INT_32),
                            _ => false,
                        }
                };
            if !valid {
                let expected = if string { "string" } else { "int32" };
                return Err(error("bad_column", format!("{file} field {} must be non-nullable {expected}", field.name())));
            }
        }
        let id_column = usize::from(names[0] != "item_id");
        let mut records = Vec::new();
        let mut seen = HashSet::new();
        let mut previous = String::new();
        let mut sorted = true;
        for row in reader.get_row_iter(None).map_err(invalid)? {
            let row = row.map_err(invalid)?;
            let id = row.get_string(id_column).map_err(invalid)?;
            if !seen.insert(id.clone()) {
                return Err(error("duplicate_item", format!("{file} has a duplicate item_id")));
            }
            sorted &= previous <= *id;
            previous.clone_from(id);
            records.push((id.clone(), value(&row, 1 - id_column).map_err(invalid)?));
        }
        if !sorted {
            return Err(error("unsorted", format!("{file} rows are not sorted by item_id (UTF-8 bytewise)")));
        }
        records
            .into_iter()
            .map(|(id, value)| {
                if self.excluded.contains(&id) {
                    return Err(error("excluded_item", format!("{file} contains excluded item {id}")));
                }
                let position = self.index.get(id.as_str()).ok_or_else(|| error("unknown_item", format!("{file} references unknown item {id}")))?;
                Ok((*position, value))
            })
            .collect()
    }

    fn holdout(&self) -> Result<Fold, CliError> {
        use parquet::record::RowAccessor;
        let mut train = Vec::new();
        let mut test = Vec::new();
        for (row, role) in self.read("holdout", "split", |row, column| row.get_string(column).cloned())? {
            match role.as_str() {
                "train" => train.push(row),
                "test" => test.push(row),
                _ => return Err(error("bad_split_value", format!("holdout.parquet has split {}; expected 'train' or 'test'", repr(&role)))),
            }
        }
        Ok((train, test))
    }

    fn groups(&self, strategy: Option<SplitStrategy>, column: Option<&str>) -> Result<Option<&[String]>, CliError> {
        if matches!(strategy, Some(SplitStrategy::Group | SplitStrategy::StratifiedGroup)) {
            let name = column.unwrap_or("group_id");
            let reserved = matches!(name, "item_id" | "label" | "content_sha256" | "split" | "weight" | "meta")
                || self.spec.modalities.values().any(|column| column == name)
                || name.starts_with("content_sha256__");
            return self
                .table
                .text_column(name)
                .filter(|_| name == "group_id" || !reserved)
                .map(Some)
                .ok_or_else(|| error("bad_column", format!("items are missing group column {name}")));
        }
        Ok(None)
    }

    fn folds(&self, name: &str, entry: &KFoldSplit, holdout: Option<&Fold>) -> Result<Vec<Fold>, CliError> {
        use parquet::record::RowAccessor;
        let assignments = self.read(name, "fold", parquet::record::Row::get_int)?;
        let mut buckets = BTreeMap::<_, Vec<_>>::new();
        for &(row, fold) in &assignments {
            if fold < 0 || fold as u32 >= entry.k {
                return Err(error("k_mismatch", format!("{name}.parquet fold ids are outside 0..{}", entry.k - 1)));
            }
            buckets.entry(fold).or_default().push(row);
        }
        let highest = buckets.keys().next_back().copied().unwrap_or(-1);
        if buckets.len() != entry.k as usize {
            let holes: Vec<_> = (0..highest).filter(|fold| !buckets.contains_key(fold)).collect();
            if !holes.is_empty() {
                return Err(error("empty_fold", format!("{name}.parquet is missing fold(s) {holes:?}")));
            }
            return Err(error("k_mismatch", format!("{name}.parquet has folds 0..{highest} but the manifest k is {}", entry.k)));
        }
        if entry.pool == SplitPool::HoldoutTrain {
            let (train, test) = holdout.ok_or_else(|| error("manifest_mismatch", "pool is holdout.train but holdout is missing"))?;
            if assignments.iter().any(|(row, _)| test.binary_search(row).is_ok()) {
                return Err(error("holdout_conflict", "CV fold file contains a holdout test item"));
            }
            if !assignments.iter().map(|&(row, _)| row).eq(train.iter().copied()) {
                return Err(error("holdout_conflict", "CV fold file is not the holdout train pool"));
            }
        }
        if let Some(groups) = self.groups(Some(entry.strategy), entry.group_column.as_deref())? {
            let mut seen = HashMap::new();
            for (&fold, members) in &buckets {
                for &row in members {
                    let group = groups[self.rows[row]].as_str();
                    if let Some(previous) = seen.insert(group, fold).filter(|&previous| previous != fold) {
                        return Err(error("group_leak", format!("group_id {} appears in folds {previous} and {fold}", repr(group))));
                    }
                }
            }
        }
        Ok(buckets
            .into_iter()
            .map(|(held, val)| {
                let train = assignments.iter().filter_map(|&(row, fold)| (fold != held).then_some(row)).collect();
                (train, val)
            })
            .collect())
    }
}
