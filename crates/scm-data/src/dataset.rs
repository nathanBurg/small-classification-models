//! Class-folder, CSV, JSONL, and Parquet `dataset import`, plus `dataset inspect`.
//! Writes `dataset.json` and `items.parquet`.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use parquet::basic::{ConvertedType, LogicalType, Repetition, Type as PhysicalType};
use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::record::Field;
use parquet::schema::types::{Type, TypePtr};
use scm_core::{
    CliError, DatasetSpec, Error, TaskType, content_hash_bytes, content_hash_text, dataset_version,
};
use scm_core::fingerprint::canonical_json;
use serde_json::{Map, Value, json};
use unicode_normalization::UnicodeNormalization;

use crate::{Column, ColumnValues, ItemsTable};

mod segmentation;
pub mod segmentation_labels;
mod split_duplicates;

#[derive(Default)]
struct Item {
    id: String,
    hash: String,
    label: String,
    numeric_label: Option<f64>,
    column: String,
    value: String,
    rel: String,
    cells: BTreeMap<String, (String, String)>,
    group: Option<String>,
    split: Option<String>,
    weight: Option<f64>,
    meta: Option<String>,
    mask: Option<String>,
}
struct Loaded {
    items: Vec<Item>,
    modality: String,
    modalities: BTreeMap<String, String>,
    root: PathBuf,
    name: String,
    auto: bool,
    task: String,
    primary: String,
    source_kind: String,
    warnings: Vec<String>,
    group_alias: Option<String>,
    sdk_task: bool,
    segmentation: Option<scm_core::types::SegmentationSpec>,
}

/// The structured data, warnings, and text produced by a dataset operation.
pub struct Report {
    /// The dataset details for structured output.
    pub data: Value,
    /// Warnings encountered during the operation.
    pub warnings: Vec<String>,
    /// The text output, excluding the final newline.
    pub text: String,
}

/// Column mappings for a JSONL or Parquet source.
#[derive(Default)]
pub struct JsonlColumns {
    /// Target column, defaulting to `label`.
    pub label: Option<String>,
    /// Item ID column, defaulting to `id` if present or the row index.
    pub id: Option<String>,
    /// Group identifier column.
    pub group: Option<String>,
    /// Split column containing train, val, or test.
    pub split: Option<String>,
    /// Positive sample weight column.
    pub weight: Option<String>,
    /// Modality-to-column pairs, with an empty list requesting auto-detection.
    pub modalities: Vec<(String, String)>,
}

/// Import a class folder, CSV, JSONL, or Parquet source with default column mappings.
pub fn import(source: &str, out: &str, task: &str, created_at: &str) -> Result<Report, CliError> {
    import_with_columns(source, out, task, created_at, &JsonlColumns::default())
}

/// Import an image class folder, allowing replacement of a validated SCM dataset.
pub fn import_class_folder(source: &str, dest: &Path, created_at: &str) -> Result<Report, CliError> {
    let src = Path::new(source);
    reject_nested(src, dest)?;
    let loaded = load_folder(source, src, Some(TaskType::Classification), Some("image"))?;
    finish_import(source, dest, loaded, created_at, true)
}

/// Import a dataset with optional JSONL or Parquet column mappings.
pub fn import_with_columns(
    source: &str,
    out: &str,
    task: &str,
    created_at: &str,
    columns: &JsonlColumns,
) -> Result<Report, CliError> {
    let requested = parse_task(task)?;
    let src = Path::new(source);
    if requested == Some(TaskType::Segmentation) {
        return segmentation::import(source, src, Path::new(out), created_at, columns);
    }
    if !src.exists() {
        return Err(missing(source));
    }
    if src.is_file() && src.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("jsonl")) {
        let dest = Path::new(out);
        reject_nested(src, dest)?;
        return finish(source, dest, load_jsonl(src, requested, columns)?, created_at);
    }
    let mapped = [&columns.label, &columns.id, &columns.group, &columns.split, &columns.weight]
        .iter().any(|column| column.is_some()) || !columns.modalities.is_empty();
    let parquet = src.is_file() && has_extension(src, "parquet");
    if mapped && !parquet {
        return Err(invalid("column mapping flags are only supported for JSONL and Parquet sources"));
    }
    let dest = Path::new(out);
    if parquet {
        reject_nested(src, dest)?;
        let loaded = load_parquet(source, src, requested, mapped.then_some(columns))?;
        return finish(source, dest, loaded, created_at);
    }
    if src.is_file() {
        if !has_extension(src, "csv") {
            return Err(invalid(format!(
                "{source} is a file; Rust dataset import reads class folders and CSV, JSONL, and Parquet files"
            )));
        }
        reject_nested(src, dest)?;
        return finish(source, dest, load_csv(source, src, requested)?, created_at);
    }
    if !src.is_dir() {
        return Err(invalid(format!(
            "folder source {source} is not a directory"
        )));
    }
    reject_nested(src, dest)?;
    if let Some(path) = parquet_in_folder(src)? {
        return finish(source, dest, load_parquet(source, &path, requested, None)?, created_at);
    }
    let loaded = load_folder(source, src, requested, None)?;
    finish(source, dest, loaded, created_at)
}

/// Import a table for training, collapsing duplicate CSV content as Python train does.
pub fn import_train_table(path: &Path, dest: &Path, task: &str, created_at: &str) -> Result<Report, CliError> {
    let source = path.to_str().ok_or_else(|| invalid("table path must be UTF-8"))?;
    let requested = parse_task(task)?;
    if requested == Some(TaskType::Segmentation) {
        return Err(segmentation::folder_required(path));
    }
    reject_nested(path, dest)?;
    let loaded = if has_extension(path, "parquet") {
        load_parquet(source, path, requested, None)?
    } else {
        let mut loaded = load_csv(source, path, requested)?;
        loaded.items = collapse_items(loaded.items, &mut loaded.warnings, true)?;
        loaded
    };
    finish(source, dest, loaded, created_at)
}

fn load_csv(source: &str, path: &Path, requested: Option<TaskType>) -> Result<Loaded, CliError> {
    let (header, rows) = read_csv_table(source, path)?;
    let rows = rows.into_iter().map(|row| header.iter().cloned().zip(row.into_iter().map(Value::String)).collect()).collect();
    load_tabular(source, path, requested, rows, false)
}

/// Validate a dataset directory and report its contents.
pub fn inspect(path: &str) -> Result<Report, CliError> {
    let dir = Path::new(path);
    if !dir.exists() {
        return Err(missing(path));
    }
    if !dir.is_dir() {
        return Err(invalid(format!("Dataset is not a directory: {path}")));
    }
    let spec = read_spec(dir)?;
    if spec.task.task_type == TaskType::Segmentation {
        segmentation::validate_spec(&spec, dir)?;
    }
    let exclusions = read_excluded(dir)?;
    let items = read_items(dir, &spec)?;
    let excluded = exclusions.iter().map(String::as_str).collect();
    if items.is_empty() {
        return Err(invalid("dataset has no items"));
    }
    let version = dataset_version(&version_rows(&items, &excluded))
        .map_err(|err| invalid(err.to_string()))?;
    if version != spec.version {
        return Err(invalid(format!(
            "dataset version mismatch: file has {}, items hash to {version}",
            spec.version
        )));
    }
    let modality = modality_of(dir, &spec)?;
    let (cli, default_primary) = task_bits(&spec.task.task_type)?;
    let primary = spec
        .task
        .primary_metric
        .clone()
        .unwrap_or_else(|| default_primary.to_string());
    let labels = labels_of(&spec, &items);
    let splits = read_splits(dir)?;
    let shown = labels.join(", ");
    let split_text = match &splits {
        None => "none".to_string(),
        Some(Value::Object(map)) if map.is_empty() => "none".to_string(),
        Some(other) => serde_json::to_string(other).unwrap_or_else(|_| "none".to_string()),
    };
    let mut data = json!({
        "command": "dataset.inspect",
        "dataset_dir": absolute(dir),
        "name": spec.name,
        "modality": modality,
        "n_rows": items.len(),
        "labels": labels,
        "task": cli,
        "task_auto": true,
        "target": spec.task.target,
        "primary_metric": primary,
        "splits": splits,
    });
    if spec.task.task_type == TaskType::Segmentation {
        let segmentation = spec.task.segmentation.as_ref().expect("validated segmentation spec");
        data["ignore_index"] = json!(segmentation.ignore_index.unwrap_or(255));
        data["n_classes"] = json!(segmentation.class_map.len());
    }
    let mut text = format!(
        "modality\t{modality}\nrows\t{}\ntask\t{cli}\ntask_auto\ttrue\ntarget\t{}\nlabels\t{shown}\nsplits\t{split_text}",
        items.len(),
        spec.task.target
    );
    let mut warnings = Vec::new();
    if matches!(spec.task.task_type, TaskType::Classification | TaskType::Multilabel)
        && items.iter().any(|item| item.split.as_deref() == Some("test"))
    {
        let mut training = BTreeSet::new();
        for item in items.iter().filter(|item| item.split.as_deref() != Some("test")) {
            if spec.task.task_type == TaskType::Multilabel {
                training.extend(multilabel(&item.label)?);
            } else {
                training.insert(item.label.clone());
            }
        }
        let test_only: Vec<_> = labels.iter().filter(|label| !training.contains(*label))
            .map(String::as_str).collect();
        if !test_only.is_empty() {
            let train_labels: Vec<_> = training.into_iter().collect();
            data["train_labels"] = json!(train_labels);
            data["test_only_labels"] = json!(test_only);
            text.push_str(&format!("\ntrain_labels\t{}", train_labels.join(", ")));
            warnings.push(format!(
                "test-only labels excluded from the trained model vocabulary: {}", test_only.join(", ")
            ));
        }
    }
    Ok(Report { data, warnings, text })
}

fn load_folder(source: &str, root: &Path, requested: Option<TaskType>, modality: Option<&'static str>) -> Result<Loaded, CliError> {
    let mut found = Vec::new();
    let base = fs::canonicalize(root).or_io("resolve", root.display())?;
    let mut root_files = Vec::new();
    let mut paths = Vec::new();
    let modality = match modality {
        Some(modality) => modality,
        None => {
            collect_folder_paths(root, &mut paths);
            choose_modality(source, paths.iter().filter_map(|path| class_file_kind(root, path)))?
        }
    };
    let auto = folder_task(source, requested)?;
    let mut items = Vec::new();
    let mut push = |id: String, rel: String, hash: String, value: String| {
        items.push(Item {
            id: id.clone(),
            hash,
            label: id.split('/').next().unwrap_or(&id).to_string(),
            numeric_label: None,
            column: modality.to_string(),
            value,
            rel,
            ..Item::default()
        });
    };
    if modality == "image" {
        walk(root, &base, root, &mut Vec::new(), &mut HashMap::new(), &mut found, &mut root_files)?;
        let mut ids = BTreeMap::new();
        for disk in &found {
            let id: String = disk.nfc().collect();
            if let Some(previous) = ids.insert(id.clone(), disk.as_str()) {
                return Err(nfc_collision(&id, previous, disk));
            }
        }
        for (index, (id, disk)) in ids.into_iter().enumerate() {
            let label = id.split('/').next().expect("folder class");
            reject_controls(label, &format!("row {index} item {id} label"))?;
            require_id(&id)?;
            push(id, disk.into(), hash_content_file(&base, disk)?, disk.into());
        }
    } else {
        let mut paths = paths.into_iter().map(|path| {
            Ok((disk_path(path.strip_prefix(root).expect("inside logical root"))?, path))
        }).collect::<Result<Vec<_>, CliError>>()?;
        paths.sort_unstable_by(|left, right| left.0.cmp(&right.0));
        for (disk, path) in paths {
            if path.is_symlink() {
                return Err(invalid(format!("refusing symlink {disk}")));
            }
            if class_file_kind(root, &path) != Some(modality) {
                continue;
            }
            let id: String = disk.nfc().collect();
            let (hash, value) = if modality == "text" {
                let text = read_text(&path)?;
                (content_hash_text(&text), text)
            } else {
                (content_hash_bytes(&fs::read(&path).or_io("read", path.display())?), id.clone())
            };
            push(id, disk, hash, value);
        }
        items.iter().try_for_each(|item| require_id(&item.id).map(|_| ()))?;
        let mut ids = HashSet::new();
        if let Some(item) = items.iter().find(|item| !ids.insert(&item.id)) {
            return Err(invalid(format!("duplicate item_id {}", python_id_repr(&item.id))));
        }
        let mut hashes = HashMap::new();
        for item in &items {
            if let Some(previous) = hashes.insert(&item.hash, &item.id) {
                return Err(invalid(format!("duplicate content_sha256 {}: {} and {}",
                    item.hash, python_id_repr(previous), python_id_repr(&item.id))));
            }
        }
    }
    if items.is_empty() {
        return Err(invalid(format!("{source} has no {modality} files")));
    }
    Ok(Loaded {
        items,
        modality: modality.into(),
        modalities: BTreeMap::new(),
        root: base,
        name: source_name(root),
        auto,
        task: "classification".into(),
        primary: "accuracy".into(),
        source_kind: "folder".into(),
        warnings: if root_files.is_empty() { Vec::new() } else {
            vec![format!("ignored files in the dataset root: [{}]", root_files.join(", "))]
        },
        group_alias: None,
        sdk_task: false,
        segmentation: None,
    })
}

fn finish(source: &str, dest: &Path, loaded: Loaded, created_at: &str) -> Result<Report, CliError> {
    finish_import(source, dest, loaded, created_at, false)
}

fn finish_import(source: &str, dest: &Path, loaded: Loaded, created_at: &str, replace: bool) -> Result<Report, CliError> {
    let Loaded {
        mut items,
        modality,
        modalities,
        root,
        name,
        auto,
        task,
        primary,
        source_kind,
        warnings,
        group_alias,
        sdk_task,
        segmentation,
    } = loaded;
    items.sort_by(|left, right| left.id.as_bytes().cmp(right.id.as_bytes()));
    if let Some(pair) = items.windows(2).find(|pair| pair[0].id == pair[1].id) {
        return Err(nfc_collision(&pair[0].id, &pair[0].rel, &pair[1].rel));
    }
    let version = dataset_version(&version_rows(&items, &HashSet::new())).map_err(|err| invalid(err.to_string()))?;
    let modalities = if modalities.is_empty() {
        BTreeMap::from([(modality.clone(), items[0].column.clone())])
    } else {
        modalities
    };
    let target = if segmentation.is_some() { "mask" } else { "label" };
    let mut task_body = json!({"type": task.replace('-', "_"), "target": target});
    if let Some(segmentation) = segmentation {
        task_body["segmentation"] = json!(segmentation);
    }
    if task == "classification" {
        task_body["classes"] = json!(class_list(&items));
    } else if task == "multilabel" {
        let classes: BTreeSet<_> = items.iter()
            .flat_map(|item| item.label.split('|')).filter(|name| !name.is_empty()).collect();
        task_body["classes"] = json!(classes);
    }
    if !sdk_task || task == "multilabel" {
        task_body["primary_metric"] = json!(primary);
    }
    let uri = if sdk_task || matches!(source_kind.as_str(), "parquet" | "folder") { file_uri(&root) } else { format!("file://{}", absolute(&root)) };
    let spec: DatasetSpec = serde_json::from_value(json!({
        "schema_version": 1,
        "name": name,
        "version": version,
        "task": task_body,
        "modalities": modalities,
        "source": {"kind": source_kind, "uri": uri},
        "created_at": created_at,
    }))
    .map_err(|err| invalid(err.to_string()))?;
    let table = items_table(&items, &modalities, group_alias.as_deref());
    publish(dest, replace, |dir| {
        write_json(&dir.join("dataset.json"), &spec)?;
        crate::write_items(&dir.join("items.parquet"), &table).map_err(items_error)?;
        fs::write(dir.join("excluded.txt"), "").or_io("write", "excluded.txt")
    })?;
    let data = json!({
        "command": "dataset.import",
        "source_dir": source,
        "dataset_dir": absolute(dest),
        "name": spec.name,
        "modality": modality,
        "n_rows": items.len(),
        "task": task,
        "task_auto": auto,
        "target": target,
        "primary_metric": primary,
    });
    let text = format!(
        "dataset\t{}\nmodality\t{modality}\nrows\t{}\ntask\t{task}",
        data["dataset_dir"].as_str().unwrap_or(""),
        items.len()
    );
    Ok(Report {
        data,
        warnings,
        text,
    })
}

fn publish(dest: &Path, replace: bool, write: impl FnOnce(&Path) -> Result<(), CliError>) -> Result<(), CliError> {
    let occupied = dest_taken(dest)?;
    if occupied && replace && (dest.is_symlink() || dest.to_str().is_none_or(|path| inspect(path).is_err())) {
        return Err(invalid(format!("{} exists and is not an scm dataset", dest.display())).with_hint("Pass a new --out directory"));
    }
    if occupied && !replace {
        return Err(
            invalid(format!("destination {} is not empty", absolute(dest)))
                .with_hint("Pass a new --out directory"),
        );
    }
    let parent = dest
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let name = dest
        .file_name()
        .and_then(|value| value.to_str())
        .unwrap_or("dataset");
    let tmp = parent.join(format!(".{name}.{}.tmp", std::process::id()));
    fs::create_dir_all(&tmp).or_io("stage", "import")?;
    if let Err(err) = write(&tmp) {
        let _ = fs::remove_dir_all(&tmp);
        return Err(err);
    }
    if occupied {
        let backup = tmp.with_extension("bak");
        if backup.exists() {
            let _ = fs::remove_dir_all(&tmp);
            return Err(invalid(format!("dataset backup already exists: {}", backup.display())));
        }
        if let Err(err) = fs::rename(dest, &backup).or_io("back up", dest.display()) {
            let _ = fs::remove_dir_all(&tmp);
            return Err(err);
        }
        if let Err(err) = fs::rename(&tmp, dest).or_io("publish", dest.display()) {
            let _ = fs::remove_dir_all(&tmp);
            fs::rename(&backup, dest).or_io("restore", backup.display())?;
            return Err(err);
        }
        let _ = fs::remove_dir_all(&backup);
        return Ok(());
    }
    if dest.exists() {
        fs::remove_dir_all(dest).or_io("replace", dest.display())?;
    } else if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent).or_io("create", parent.display())?;
    }
    fs::rename(&tmp, dest).map_err(|err| {
        let _ = fs::remove_dir_all(&tmp);
        invalid(format!("could not publish {}: {err}", dest.display()))
    })
}
fn dest_taken(dest: &Path) -> Result<bool, CliError> {
    match dest.symlink_metadata() {
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(err) => Err(invalid(format!("could not read {}: {err}", dest.display()))),
        Ok(meta) if !meta.is_dir() => Ok(true),
        Ok(_) => Ok(fs::read_dir(dest)
            .or_io("read", dest.display())?
            .next()
            .is_some()),
    }
}
fn walk(
    root: &Path, base: &Path, dir: &Path, ancestors: &mut Vec<PathBuf>,
    seen: &mut HashMap<PathBuf, String>, found: &mut Vec<String>, root_files: &mut Vec<String>,
) -> Result<(), CliError> {
    let real = fs::canonicalize(dir).or_io("resolve", dir.display())?;
    if !real.starts_with(base) {
        return Err(escapes_root(&dir.to_string_lossy()));
    }
    if ancestors.contains(&real) {
        return Ok(());
    }
    let logical = disk_path(dir.strip_prefix(root).expect("inside logical root"))?;
    if let Some(previous) = seen.get(&real) {
        let (alias, target) = if dir.is_symlink() {
            (&logical, disk_path(real.strip_prefix(base).expect("inside resolved root"))?)
        } else {
            (previous, logical)
        };
        return Err(invalid(format!("directory {} is an alias of {}",
            python_id_repr(alias), python_id_repr(&target))));
    }
    seen.insert(real.clone(), logical);
    ancestors.push(real);
    let mut paths = fs::read_dir(dir).and_then(|entries| {
        entries.map(|entry| entry.map(|entry| entry.path())).collect::<std::io::Result<Vec<_>>>()
    }).or_io("read", dir.display())?;
    paths.sort_unstable_by(|left, right| left.as_os_str().as_encoded_bytes().cmp(right.as_os_str().as_encoded_bytes()));
    let mut dirs = Vec::new();
    for path in paths {
        if path.file_name().expect("directory entry").as_encoded_bytes().starts_with(b".") {
            continue;
        }
        if path.is_dir() {
            dirs.push(path);
            continue;
        }
        let rel = disk_path(path.strip_prefix(root).expect("inside logical root"))?;
        if file_kind(&path) == Some("image") {
            if !path.is_file() {
                if path.is_symlink() {
                    return Err(invalid(format!("missing file {rel}")));
                }
            } else if dir == root {
                root_files.push(python_id_repr(&rel));
            } else {
                found.push(rel);
            }
        }
    }
    for path in dirs {
        walk(root, base, &path, ancestors, seen, found, root_files)?;
    }
    ancestors.pop();
    Ok(())
}

fn disk_path(path: &Path) -> Result<String, CliError> {
    let bytes = path.iter().map(|part| part.as_encoded_bytes()).collect::<Vec<_>>().join(&b'/');
    String::from_utf8(bytes).map_err(|err| {
        let chars = err.as_bytes().utf8_chunks().flat_map(|chunk| {
            chunk.valid().chars().map(u32::from)
                .chain(chunk.invalid().iter().map(|byte| 0xdc00 + u32::from(*byte)))
        }).collect::<Vec<_>>();
        invalid(format!("path {} is not valid Unicode", python_repr(chars.iter().copied())))
    })
}

fn escapes_root(path: &str) -> CliError {
    invalid(format!("path {} escapes the content root", python_id_repr(path)))
}

fn nfc_collision(id: &str, first: &str, second: &str) -> CliError {
    invalid(format!("item_id {} collides after Unicode NFC: {} and {}",
        python_id_repr(id), python_id_repr(first), python_id_repr(second)))
}
fn file_kind(path: &Path) -> Option<&'static str> {
    match path.extension()?.to_str()?.to_ascii_lowercase().as_str() {
        "bmp" | "gif" | "jpeg" | "jpg" | "png" | "tif" | "tiff" | "webp" => Some("image"),
        "txt" | "md" | "text" => Some("text"),
        "wav" => Some("audio"),
        _ => None,
    }
}

fn collect_folder_paths(dir: &Path, paths: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).into_iter().flatten().flatten() {
        if entry.file_type().is_ok_and(|kind| kind.is_dir()) {
            collect_folder_paths(&entry.path(), paths);
        }
        paths.push(entry.path());
    }
}
fn class_file_kind(root: &Path, path: &Path) -> Option<&'static str> {
    let relative = path.strip_prefix(root).expect("inside logical root");
    if path.parent() == Some(root) || relative.iter().any(|part| part.as_encoded_bytes().starts_with(b".")) {
        return None;
    }
    file_kind(path).filter(|_| path.is_file())
}
fn choose_modality(source: &str, kinds: impl Iterator<Item = &'static str>) -> Result<&'static str, CliError> {
    let present: HashSet<_> = kinds.collect();
    let has = |kind: &str| present.contains(kind);
    if has("image") {
        return Ok("image");
    }
    if has("text") && has("audio") {
        return Err(
            invalid(format!("{source} mixes audio, text; pass --modality"))
                .with_hint("Modality must be image, text, audio, or tabular"),
        );
    }
    Ok(match (has("text"), has("audio")) {
        (true, _) => "text",
        (_, true) => "audio",
        _ => "image",
    })
}
fn folder_task(source: &str, requested: Option<TaskType>) -> Result<bool, CliError> {
    match requested {
        None => Ok(true),
        Some(TaskType::Classification) => Ok(false),
        Some(kind) => {
            let cli = task_bits(&kind)?.0;
            Err(invalid(format!(
                "--task {cli} does not match class-folder labels in {source}"
            ))
            .with_hint(
                "Class folders are classification; omit --task or pass --task classification",
            ))
        }
    }
}
fn parse_task(task: &str) -> Result<Option<TaskType>, CliError> {
    match task {
        "auto" => Ok(None),
        "classification" => Ok(Some(TaskType::Classification)),
        "multilabel" => Ok(Some(TaskType::Multilabel)),
        "regression" => Ok(Some(TaskType::Regression)),
        "similarity" => Ok(Some(TaskType::Similarity)),
        "quality-scoring" => Ok(Some(TaskType::QualityScoring)),
        "segmentation" => Ok(Some(TaskType::Segmentation)),
        other => Err(invalid(format!("unknown task '{other}'"))
            .with_hint("Pass auto, classification, multilabel, regression, similarity, quality-scoring, or segmentation")),
    }
}
fn task_bits(kind: &TaskType) -> Result<(&'static str, &'static str), CliError> {
    match kind {
        TaskType::Classification => Ok(("classification", "accuracy")),
        TaskType::Multilabel => Ok(("multilabel", "micro_f1")),
        TaskType::Regression => Ok(("regression", "rmse")),
        TaskType::QualityScoring => Ok(("quality-scoring", "rmse")),
        TaskType::Segmentation => Ok(("segmentation", "miou")),
        _ => Err(invalid("task is not supported by scm dataset")),
    }
}
fn class_list(items: &[Item]) -> Vec<String> {
    let mut labels: Vec<String> = items.iter().map(|item| item.label.clone()).collect();
    labels.sort_by(|left, right| left.as_bytes().cmp(right.as_bytes()));
    labels.dedup();
    labels
}
fn items_table(items: &[Item], modalities: &BTreeMap<String, String>, group_alias: Option<&str>) -> ItemsTable {
    let text = |name: &str, field: fn(&Item) -> &String| Column {
        name: name.into(),
        values: ColumnValues::Text(items.iter().map(|item| field(item).clone()).collect()),
    };
    let label = if items[0].numeric_label.is_some() {
        Column {
            name: "label".into(),
            values: ColumnValues::Float(items.iter().map(|item| {
                item.numeric_label.expect("all labels in a numeric task are numeric")
            }).collect()),
        }
    } else {
        text("label", |item| &item.label)
    };
    let first = &items[0];
    let mut columns = vec![
        text("item_id", |item| &item.id),
        text("content_sha256", |item| &item.hash),
    ];
    if first.cells.is_empty() {
        columns.push(text(&first.column, |item| &item.value));
    } else {
        if first.cells.len() > 1 {
            for modality in modalities.keys() {
                columns.push(Column {
                    name: format!("content_sha256__{modality}"),
                    values: ColumnValues::Text(items.iter().map(|item| item.cells[modality].0.clone()).collect()),
                });
            }
        }
        for (modality, name) in modalities {
            columns.push(Column {
                name: name.clone(),
                values: ColumnValues::Text(items.iter().map(|item| item.cells[modality].1.clone()).collect()),
            });
        }
    }
    if first.mask.is_some() {
        columns.push(text("mask", |item| item.mask.as_ref().expect("paired mask")));
    }
    columns.push(label);
    if first.group.is_some() {
        columns.push(text("group_id", |item| item.group.as_ref().expect("mapped group")));
    }
    if first.split.is_some() {
        columns.push(text("split", |item| item.split.as_ref().expect("mapped split")));
    }
    if first.weight.is_some() {
        columns.push(Column {
            name: "weight".into(),
            values: ColumnValues::Float(items.iter().map(|item| item.weight.expect("mapped weight")).collect()),
        });
    }
    if let Some(name) = group_alias {
        columns.push(text(name, |item| item.group.as_ref().expect("mapped group")));
    }
    if items.iter().any(|item| item.meta.is_some()) {
        columns.push(Column {
            name: "meta".into(),
            values: ColumnValues::Text(items.iter().map(|item| item.meta.as_deref().unwrap_or("{}").into()).collect()),
        });
    }
    ItemsTable { columns }
}
fn version_rows(items: &[Item], excluded: &HashSet<&str>) -> Vec<Value> {
    items
        .iter()
        .filter(|item| !excluded.contains(item.id.as_str()))
        .map(|item| {
            let label = match item.numeric_label {
                Some(value) => json!(value),
                None => json!(item.label),
            };
            json!({"item_id": item.id, "content_sha256": item.hash, "label": label})
        })
        .collect()
}
/// Read the dataset contract, including the version that binds embeddings and splits.
pub fn read_spec(dir: &Path) -> Result<DatasetSpec, CliError> {
    let path = dir.join("dataset.json");
    let text = fs::read_to_string(&path).or_io("read", path.display())?;
    serde_json::from_str(&text).map_err(|err| invalid(format!("invalid dataset spec: {err}")))
}
/// Read and validate the optional LF-delimited dataset exclusions.
pub fn read_excluded(dir: &Path) -> Result<Vec<String>, CliError> {
    let text = match fs::read_to_string(dir.join("excluded.txt")) {
        Ok(text) => text,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(err) => return Err(invalid(format!("could not read excluded.txt: {err}"))),
    };
    let text = text.replace("\r\n", "\n").replace('\r', "\n");
    let lines: Vec<_> = text.split('\n').filter(|line| !line.is_empty()).collect();
    if lines.iter().collect::<HashSet<_>>().len() != lines.len() {
        return Err(invalid("excluded.txt has duplicate item ids"));
    }
    if lines.windows(2).any(|pair| pair[0] > pair[1]) {
        return Err(invalid("excluded.txt is not sorted by item_id"));
    }
    lines.into_iter().map(|id| require_id(id).map(str::to_owned)).collect()
}

/// Read and validate the Parquet item table in a dataset directory.
pub fn read_items_table(dir: &Path) -> Result<ItemsTable, CliError> {
    let path = items_path(dir)?;
    let spec = read_spec(dir)?;
    read_excluded(dir)?;
    read_items_for_spec(&path, &spec)
}

fn read_items_for_spec(path: &Path, spec: &DatasetSpec) -> Result<ItemsTable, CliError> {
    let float_label = matches!(spec.task.task_type,
        TaskType::QualityScoring | TaskType::Regression | TaskType::RelevanceScoring | TaskType::Similarity);
    let segmentation = spec.task.task_type == TaskType::Segmentation;
    let mut modalities: Vec<_> = spec.modalities.iter().collect();
    modalities.sort_unstable_by_key(|(key, _)| *key);
    let mut strings = vec!["item_id".to_owned(), "content_sha256".to_owned()];
    if !float_label {
        strings.push("label".into());
    }
    if segmentation {
        strings.push("mask".into());
    }
    strings.extend(modalities.iter().map(|(_, column)| (*column).clone()));
    if modalities.len() > 1 {
        strings.extend(modalities.iter().map(|(key, _)| format!("content_sha256__{key}")));
    }

    let mut allowed = HashSet::new();
    let table = crate::read_items_with_schema(path, |fields| {
        let field = |name: &str| fields.iter().find(|field| field.name() == name);
        for name in &strings {
            if allowed.insert(name.as_str()) {
                require_field(field(name), name, "string")?;
            }
        }
        if float_label {
            require_field(field("label"), "label", "double")?;
            allowed.insert("label");
        }
        for (name, expected) in [("group_id", "string"), ("split", "string"),
            ("weight", "double"), ("meta", "string")] {
            if let Some(found) = field(name) {
                require_field(Some(found), name, expected)?;
                allowed.insert(name);
            }
        }
        for field in fields.iter().filter(|field| !allowed.contains(field.name())) {
            if !allowed.contains("group_id") || field_type(field) != "string"
                || field.get_basic_info().repetition() != Repetition::REQUIRED
            {
                return Err(crate::invalid(format!("has unknown column '{}'", field.name())));
            }
        }
        Ok(())
    }).map_err(items_error)?;

    let groups = table.text_column("group_id");
    for column in &table.columns {
        if !allowed.contains(column.name.as_str()) && table.text_column(&column.name) != groups {
            return Err(invalid(format!("items.parquet has unknown column '{}'", column.name)));
        }
    }
    let content = table.text_column("content_sha256")
        .ok_or_else(|| invalid("items.parquet is missing column 'content_sha256'"))?;
    let hashes: Vec<_> = modalities.iter().map(|(key, _)| {
        let values = if modalities.len() == 1 {
            content
        } else {
            let name = format!("content_sha256__{key}");
            table.text_column(&name)
                .ok_or_else(|| invalid(format!("items.parquet is missing column '{name}'")))?
        };
        Ok((*key, values))
    }).collect::<Result<_, CliError>>()?;
    let labels = table.text_column("label");
    let numeric_labels = float_column(&table, "label");
    let splits = table.text_column("split");
    let weights = float_column(&table, "weight");
    for (index, id) in table.item_ids().iter().enumerate() {
        require_id(id)?;
        let where_ = format!("row {index} item {id}");
        for (modality, values) in &hashes {
            require_stored_hash(&values[index], &format!("{where_} {modality} hash"))?;
        }
        require_stored_hash(&content[index], &format!("{where_} content_sha256"))?;
        if hashes.len() > 1 {
            let digests: Map<_, _> = hashes.iter()
                .map(|(key, values)| ((*key).clone(), json!(values[index])))
                .collect();
            let combined = scm_core::fingerprint(&Value::Object(digests))
                .map_err(|err| invalid(err.to_string()))?;
            if content[index] != combined {
                return Err(invalid(format!(
                    "item {} content_sha256 does not match its hashes", python_id_repr(id)
                )));
            }
        }
        if numeric_labels.is_some_and(|values| !values[index].is_finite()) {
            return Err(invalid(format!("{where_} label is not a finite number")));
        }
        if let Some(labels) = labels {
            let what = format!("{where_} label");
            if segmentation {
                require_stored_hash(&labels[index], &what)?;
            }
            if spec.task.task_type == TaskType::Multilabel {
                if multilabel(&labels[index])?.join("|") != labels[index] {
                    return Err(invalid(format!("{what} is not a canonical label set")));
                }
            } else {
                validate_label(&labels[index], &what)?;
            }
            reject_non_nfc(&labels[index], &what)?;
            if let Some(classes) = &spec.task.classes {
                for class in classes {
                    reject_controls(class, "class")?;
                    reject_non_nfc(class, "class")?;
                }
            }
        }
        for (name, values) in [("group_id", groups), ("split", splits)] {
            if let Some(values) = values {
                let what = format!("{where_} {name}");
                reject_controls(&values[index], &what)?;
                reject_non_nfc(&values[index], &what)?;
            }
        }
        if let Some(splits) = splits {
            require_split(&splits[index], &where_)?;
        }
        if let Some(weights) = weights {
            let weight = weights[index];
            if !weight.is_finite() {
                return Err(invalid(format!("{where_} weight is not a finite number")));
            }
            if weight <= 0.0 {
                return Err(invalid(format!("{where_} weight must be greater than 0")));
            }
        }
    }
    table.validate_ids().map_err(items_error)?;
    Ok(table)
}

fn float_column<'a>(table: &'a ItemsTable, name: &str) -> Option<&'a [f64]> {
    match &table.column(name)?.values {
        ColumnValues::Float(values) => Some(values),
        ColumnValues::Text(_) => None,
    }
}

fn require_stored_hash(digest: &str, what: &str) -> Result<(), CliError> {
    // Python's str.strip also removes the four ASCII information separators.
    let trimmed = digest.trim_matches(|ch: char| {
        ch.is_whitespace() || matches!(ch, '\u{1c}'..='\u{1f}')
    });
    if trimmed.len() != 64 || !trimmed.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(invalid(format!("{what} must be 64 hex characters")));
    }
    if trimmed != digest || digest.bytes().any(|byte| byte.is_ascii_uppercase()) {
        return Err(invalid(format!("{what} must be 64 lowercase hex characters")));
    }
    Ok(())
}

fn require_field(field: Option<&TypePtr>, name: &str, expected: &str) -> Result<(), Error> {
    let field = field.ok_or_else(|| crate::invalid(format!("is missing column '{name}'")))?;
    let actual = field_type(field);
    if actual != expected {
        return Err(crate::invalid(format!("column '{name}' has type {actual}, expected {expected}")));
    }
    if field.get_basic_info().repetition() != Repetition::REQUIRED {
        return Err(crate::invalid(format!("column '{name}' must be non-nullable")));
    }
    Ok(())
}

fn field_type(field: &Type) -> String {
    let Type::PrimitiveType { physical_type, type_length, .. } = field else {
        return "nested".into();
    };
    let info = field.get_basic_info();
    let name = match info.logical_type_ref() {
        Some(LogicalType::String) => "string",
        Some(LogicalType::Integer(int)) => {
            return format!("{}int{}", if int.is_signed { "" } else { "u" }, int.bit_width);
        }
        Some(LogicalType::Date) => "date32[day]",
        Some(LogicalType::Float16) => "halffloat",
        Some(LogicalType::Unknown) => "null",
        None if info.converted_type() == ConvertedType::UTF8 => "string",
        _ => match physical_type {
            PhysicalType::BOOLEAN => "bool",
            PhysicalType::INT32 => "int32",
            PhysicalType::INT64 => "int64",
            PhysicalType::INT96 => "timestamp[ns]",
            PhysicalType::FLOAT => "float",
            PhysicalType::DOUBLE => "double",
            PhysicalType::BYTE_ARRAY => "binary",
            PhysicalType::FIXED_LEN_BYTE_ARRAY => {
                return format!("fixed_size_binary[{type_length}]");
            }
        },
    };
    name.into()
}

fn items_path(dir: &Path) -> Result<PathBuf, CliError> {
    let path = dir.join("items.parquet");
    if !path.exists() && dir.join("items.json").is_file() {
        return Err(invalid("items.json is the old dataset format")
            .with_hint("Re-run scm dataset import"));
    }
    Ok(path)
}

fn items_error(err: Error) -> CliError {
    match err {
        Error::InvalidInput(message) => invalid(message),
        other => invalid(other.to_string()),
    }
}

fn read_items(dir: &Path, spec: &DatasetSpec) -> Result<Vec<Item>, CliError> {
    let table = read_items_for_spec(&items_path(dir)?, spec)?;
    let splits = table.text_column("split");
    let hashes = table.text_column("content_sha256").expect("validated digest column");
    let labels = &table.column("label").expect("validated label column").values;
    table.item_ids().iter().zip(hashes).enumerate().map(|(index, (id, hash))| {
        let (label, numeric_label) = match labels {
            ColumnValues::Text(values) => (values[index].clone(), None),
            ColumnValues::Float(values) => {
                let value = values[index];
                (python_float_repr(value), Some(value))
            }
        };
        Ok(Item {
            id: id.clone(),
            hash: hash.clone(),
            label,
            numeric_label,
            split: splits.map(|values| values[index].clone()),
            ..Item::default()
        })
    }).collect()
}
/// Render a finite float as Python does for prediction labels.
pub fn python_float_repr(value: f64) -> String {
    let shortest = format!("{value:e}");
    let (mantissa, exponent) = shortest.split_once('e').expect("scientific notation");
    let exponent: i32 = exponent.parse().expect("decimal exponent");
    let decimals = mantissa.split_once('.').map_or(0, |(_, digits)| digits.len());

    // Explicit precision rounds ties to even. Near powers of two, the
    // nearest decimal can lie outside the float's rounding interval.
    let rounded = format!("{value:.decimals$e}");
    let rounds_back = rounded.parse::<f64>() == Ok(value);
    if (-4..16).contains(&exponent) {
        let precision = (decimals as i32 - exponent).max(1) as usize;
        if rounds_back {
            format!("{value:.precision$}")
        } else {
            value.to_string()
        }
    } else {
        let scientific = if rounds_back { &rounded } else { &shortest };
        let (mantissa, _) = scientific.split_once('e').expect("scientific notation");
        format!("{mantissa}e{exponent:+03}")
    }
}

fn labels_of(spec: &DatasetSpec, items: &[Item]) -> Vec<String> {
    if spec.task.task_type == TaskType::Multilabel {
        return spec.task.classes.clone().unwrap_or_default();
    }
    if spec.task.task_type == TaskType::Segmentation {
        return spec.task.segmentation.iter().flat_map(|spec| spec.class_map.values().cloned()).collect();
    }
    spec.task
        .classes
        .clone()
        .filter(|classes| !classes.is_empty())
        .unwrap_or_else(|| class_list(items))
}
fn modality_of(dir: &Path, spec: &DatasetSpec) -> Result<String, CliError> {
    let mut names: Vec<&str> = spec.modalities.keys().map(String::as_str).collect();
    names.sort_unstable();
    match names.as_slice() {
        [name] => Ok((*name).to_string()),
        [] => Err(invalid("dataset.json has no modalities")),
        _ if spec.source.as_ref().is_some_and(|source| matches!(source.kind.as_str(), "jsonl" | "parquet")) => {
            let names = names.iter().map(|name| python_id_repr(name)).collect::<Vec<_>>().join(", ");
            Err(invalid(format!("{} has modalities [{names}]; pass --modality", dir.join("dataset.json").display()))
                .with_hint("Modality must be image, text, audio, or tabular"))
        }
        _ => Ok("fusion".into()),
    }
}
fn read_splits(dir: &Path) -> Result<Option<Value>, CliError> {
    let path = dir.join("splits/splits.json");
    if !path.is_file() {
        return Ok(None);
    }
    let payload: Value =
        serde_json::from_str(&fs::read_to_string(&path).or_io("read", path.display())?)
            .map_err(|err| invalid(format!("{}: {err}", path.display())))?;
    let obj = payload
        .as_object()
        .ok_or_else(|| invalid(format!("{} is not an object", path.display())))?;
    Ok(obj.get("splits").cloned().filter(Value::is_object))
}

fn read_text(path: &Path) -> Result<String, CliError> {
    let bytes = fs::read(path).or_io("read", path.display())?;
    if bytes.contains(&0) {
        return Err(invalid(format!("{} is a binary file", path.display()))
            .with_hint("Pass UTF-8 text files"));
    }
    let text = String::from_utf8(bytes).map_err(|_| {
        invalid(format!("{} is not valid UTF-8", path.display())).with_hint("Pass UTF-8 text files")
    })?;
    Ok(text.nfc().collect())
}
fn source_name(path: &Path) -> String {
    path.file_name()
        .and_then(|value| value.to_str())
        .filter(|value| !value.is_empty())
        .unwrap_or("dataset")
        .to_string()
}
fn reject_nested(source: &Path, dest: &Path) -> Result<(), CliError> {
    let src = std::path::absolute(source).unwrap_or_else(|_| source.to_path_buf());
    let dst = std::path::absolute(dest).unwrap_or_else(|_| dest.to_path_buf());
    if dst == src || dst.starts_with(&src) {
        return Err(invalid(format!(
            "destination {} is inside the import source",
            dest.display()
        )));
    }
    Ok(())
}

const INTEGER_LABELS: &str =
    "inferred classification from integer labels; pass task= for regression";

fn has_extension(path: &Path, extension: &str) -> bool {
    path.extension().is_some_and(|ext| ext.eq_ignore_ascii_case(extension))
}

/// Infer the encoder modality from class-folder suffixes.
pub fn folder_modality(root: &Path) -> Result<&'static str, CliError> {
    let mut paths = Vec::new();
    collect_folder_paths(root, &mut paths);
    choose_modality(&root.to_string_lossy(), paths.iter().filter_map(|path| class_file_kind(root, path)))
}

fn parquet_in_folder(path: &Path) -> Result<Option<PathBuf>, CliError> {
    let mut tables = Vec::new();
    for entry in fs::read_dir(path).or_io("read", path.display())? {
        let child = entry.or_io("read", path.display())?.path();
        if child.file_name().is_some_and(|name| name.to_string_lossy().starts_with('.')) {
            continue;
        }
        if child.is_dir() {
            return Ok(None);
        }
        if child.is_file() && (has_extension(&child, "csv") || has_extension(&child, "parquet")) {
            tables.push(child);
        }
    }
    if !tables.iter().any(|table| has_extension(table, "parquet")) {
        return Ok(None);
    }
    if tables.len() != 1 {
        return Err(invalid(format!("{} has {} tables; pass one CSV or Parquet file",
            path.display(), tables.len())));
    }
    Ok(tables.pop())
}

fn load_parquet(
    source: &str, path: &Path, requested: Option<TaskType>, options: Option<&JsonlColumns>,
) -> Result<Loaded, CliError> {
    if requested == Some(TaskType::Similarity) {
        return Err(unsupported_table_task("similarity", "Parquet"));
    }
    let label = options.and_then(|columns| columns.label.as_deref()).unwrap_or("label");
    let rows = read_parquet_table(path, (requested == Some(TaskType::Multilabel)).then_some(label), parquet_value)?;
    if rows.is_empty() {
        return Err(if options.is_some() {
            invalid(format!("parquet source {} has no rows", path.display()))
        } else {
            invalid(format!("{source} has no rows")).with_hint("Add a header and at least one row")
        });
    }
    if let Some(options) = options {
        return load_mapped(path, requested, options, rows, "parquet");
    }
    let modalities: Vec<(String, String)> = MODALITIES.into_iter().filter(|name| rows[0].contains_key(*name))
        .map(|name| (name.into(), name.into())).collect();
    if modalities.len() < 2 {
        return load_tabular(source, path, requested, rows, true);
    }
    let (kind, auto) = resolve_parquet_task(source, &rows, requested, true)?;
    for (index, row) in rows.iter().enumerate() {
        for (_, column) in &modalities {
            let cell = &row[column];
            if cell.is_null() || cell.as_str().is_some_and(|text| text.trim().is_empty()) {
                return Err(invalid(format!("row {index} column {column} is empty")));
            }
        }
    }
    let mut loaded = load_mapped(path, Some(kind), &JsonlColumns { modalities, ..Default::default() }, rows, "parquet")?;
    loaded.auto = auto;
    loaded.sdk_task = false;
    Ok(loaded)
}

/// Read scalar Parquet rows, allowing UTF-8 string lists only in `label`.
pub fn read_parquet_rows(path: &Path) -> Result<Vec<Map<String, Value>>, CliError> {
    read_parquet_rows_with_list_label(path, Some("label"))
}

/// Read raw rows with an optional multilabel target. Non-finite floats become JSON null.
pub fn read_parquet_rows_with_list_label(path: &Path, list_label: Option<&str>) -> Result<Vec<Map<String, Value>>, CliError> {
    read_parquet_table(path, list_label, |field| match field {
        Field::Float(n) => json!(f64::from(n)),
        Field::Double(n) => json!(n),
        other => parquet_value(other),
    })
}

fn read_parquet_table(
    path: &Path, list_label: Option<&str>, decode: impl Fn(Field) -> Value,
) -> Result<Vec<Map<String, Value>>, CliError> {
    let read_error = |err: &dyn std::fmt::Display| invalid(format!("could not read {}: {err}", path.display()));
    let file = fs::File::open(path).map_err(|err| read_error(&err))?;
    let reader = SerializedFileReader::new(file).map_err(|err| read_error(&err))?;
    let fields = reader.metadata().file_metadata().schema_descr().root_schema().get_fields();
    if fields.is_empty() {
        return Err(invalid(format!("parquet source {} has no columns", path.display())));
    }
    let mut names = HashSet::new();
    for field in fields {
        if !names.insert(field.name()) {
            return Err(invalid(format!("duplicate Parquet column {:?}", field.name())));
        }
        if !(parquet_scalar(field) || list_label == Some(field.name()) && parquet_string_list(field)) {
            return Err(invalid(format!("unsupported Parquet type for column {:?}", field.name())));
        }
    }
    reader.get_row_iter(None).map_err(|err| read_error(&err))?.map(|row| {
        Ok(row.map_err(|err| read_error(&err))?.into_columns().into_iter()
            .map(|(name, field)| (name, decode(field))).collect())
    }).collect()
}

fn parquet_string_list(field: &Type) -> bool {
    let info = field.get_basic_info();
    if field.is_primitive() || info.repetition() == Repetition::REPEATED
        || !(matches!(info.logical_type_ref(), Some(LogicalType::List)) || info.converted_type() == ConvertedType::LIST)
    {
        return false;
    }
    let [repeated] = field.get_fields() else { return false };
    if repeated.get_basic_info().repetition() != Repetition::REPEATED {
        return false;
    }
    let leaf = if repeated.is_primitive() {
        repeated
    } else {
        // Legacy LIST encodings use these group names for struct elements.
        if repeated.name() == "array" || repeated.name().ends_with("_tuple")
            || repeated.get_basic_info().converted_type() != ConvertedType::NONE
        {
            return false;
        }
        let [element] = repeated.get_fields() else { return false };
        if element.get_basic_info().repetition() == Repetition::REPEATED {
            return false;
        }
        element
    };
    let info = leaf.get_basic_info();
    leaf.is_primitive() && leaf.get_physical_type() == PhysicalType::BYTE_ARRAY
        && (matches!(info.logical_type_ref(), Some(LogicalType::String)) || info.converted_type() == ConvertedType::UTF8)
}

fn parquet_scalar(field: &Type) -> bool {
    let info = field.get_basic_info();
    if !field.is_primitive() || info.repetition() == Repetition::REPEATED {
        return false;
    }
    use ConvertedType as C;
    use PhysicalType as P;
    let physical = field.get_physical_type();
    match info.logical_type_ref() {
        Some(LogicalType::Unknown) => true,
        Some(LogicalType::String) => physical == P::BYTE_ARRAY,
        Some(LogicalType::Integer(_)) => matches!(physical, P::INT32 | P::INT64),
        Some(_) => false,
        None => matches!((physical, info.converted_type()),
            (P::BOOLEAN | P::FLOAT | P::DOUBLE, C::NONE)
            | (P::INT32, C::NONE | C::INT_8 | C::INT_16 | C::INT_32 | C::UINT_8 | C::UINT_16 | C::UINT_32)
            | (P::INT64, C::NONE | C::INT_64 | C::UINT_64)
            | (P::BYTE_ARRAY, C::UTF8)),
    }
}

fn parquet_value(field: Field) -> Value {
    match field {
        Field::Null => Value::Null,
        Field::Bool(n) => json!(n),
        Field::Str(n) => Value::String(n),
        Field::Byte(n) => json!(n),
        Field::Short(n) => json!(n),
        Field::Int(n) => json!(n),
        Field::Long(n) => json!(n),
        Field::UByte(n) => json!(n),
        Field::UShort(n) => json!(n),
        Field::UInt(n) => json!(n),
        Field::ULong(n) => json!(n),
        Field::Float(n) => parquet_float(f64::from(n)),
        Field::Double(n) => parquet_float(n),
        Field::ListInternal(list) => {
            // The record reader wraps a two-level LIST's repeated primitive
            // in a second list. Schema validation rules out actual nested lists.
            let elements = match list.elements() {
                [Field::ListInternal(inner)] => inner.elements(),
                elements => elements,
            };
            Value::Array(elements.iter().cloned().map(parquet_value).collect())
        }
        _ => unreachable!("validated scalar or string-list Parquet schema"),
    }
}

fn parquet_float(number: f64) -> Value {
    if number.is_finite() { json!(number) } else { non_finite_marker() }
}

// Parquet objects are unsupported. Reserve one to distinguish non-finite
// floats from null and empty lists until their column role is known.
fn non_finite_marker() -> Value {
    Value::Object(Map::new())
}

// Only use this on cells from the Parquet reader or scalar CSV cells.
fn is_non_finite(value: &Value) -> bool {
    matches!(value, Value::Object(map) if map.is_empty())
}

const MODALITIES: [&str; 4] = ["audio", "image", "tabular", "text"];

fn load_jsonl(path: &Path, requested: Option<TaskType>, options: &JsonlColumns) -> Result<Loaded, CliError> {
    let source = path.display();
    if requested == Some(TaskType::Similarity) {
        return Err(invalid("--task similarity is not supported for JSONL import"));
    }
    let input = fs::read_to_string(path).or_io("read", &source)?.replace("\r\n", "\n");
    let mut rows = Vec::new();
    for (index, line) in input.split_terminator(['\n', '\r', '\x0b', '\x0c', '\x1c', '\x1d', '\x1e', '\u{85}', '\u{2028}', '\u{2029}']).enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let row: Value = serde_json::from_str(line)
            .map_err(|_| invalid(format!("jsonl line {} is not JSON", index + 1)))?;
        if let Value::Object(row) = row {
            rows.push(row);
        } else {
            return Err(invalid(format!("jsonl line {} is not an object", index + 1)));
        }
    }
    if rows.is_empty() {
        return Err(invalid(format!("jsonl source {source} has no rows")));
    }
    load_mapped(path, requested, options, rows, "jsonl")
}

fn load_mapped(
    path: &Path, requested: Option<TaskType>, options: &JsonlColumns,
    rows: Vec<Map<String, Value>>, source_kind: &str,
) -> Result<Loaded, CliError> {
    let source = path.display();
    let parquet = source_kind == "parquet";
    let headers: HashSet<&str> = rows.iter().flat_map(|row| row.keys().map(String::as_str)).collect();
    let modalities = jsonl_modalities(&headers, &options.modalities)?;
    let label = options.label.as_deref().unwrap_or("label");
    let id = options.id.as_deref().or_else(|| headers.contains("id").then_some("id"));
    let roles = [
        ("label", Some(label)), ("id", id), ("group", options.group.as_deref()),
        ("split", options.split.as_deref()), ("weight", options.weight.as_deref()),
    ];
    let mut used: HashSet<&str> = modalities.values().map(String::as_str).collect();
    if requested == Some(TaskType::Multilabel) && (used.contains(label) || options.split.as_deref().is_some_and(|name| used.contains(name))) {
        return Err(invalid("multilabel targets and split roles cannot be input features"));
    }
    for (role, column) in roles {
        if let Some(column) = column {
            if !headers.contains(column) {
                return Err(invalid(format!("{role} column {column:?} is missing from {source}")));
            }
            used.insert(column);
        }
    }
    let root = path.parent().filter(|parent| !parent.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let root = fs::canonicalize(root).or_io("resolve", root.display())?;
    let auto = requested.is_none();
    let all_numeric = rows.iter().all(|row| row.get(label).and_then(jsonl_number).is_some());
    let fractional = rows.iter().any(|row| row.get(label).and_then(jsonl_number).is_some_and(|n| n.fract() != 0.0));
    let kind = requested.unwrap_or(if all_numeric && fractional { TaskType::Regression } else { TaskType::Classification });
    let (task, primary) = task_bits(&kind)?;
    let mut warnings = Vec::new();
    if auto && all_numeric && !fractional {
        warnings.push(INTEGER_LABELS.into());
    }
    let mut items = Vec::new();
    let mut ids = HashSet::new();
    for (index, mut row) in rows.into_iter().enumerate() {
        let mut item = jsonl_item(&row, index, id, label, task, &root, &modalities, options, parquet)?;
        if !ids.insert(item.id.clone()) {
            return Err(invalid(format!("duplicate item_id {}", python_id_repr(&item.id))));
        }
        row.retain(|key, _| !used.contains(key.as_str()));
        if let Some(nested) = row.remove("meta") {
            let (false, Value::Object(mut nested)) = (parquet, nested) else {
                let where_ = if parquet { format!("row {index} item {}", item.id) } else { format!("row {index}") };
                return Err(invalid(format!("{where_} meta column must be a JSON object")));
            };
            nested.extend(row);
            row = nested;
        }
        if parquet && row.values().any(is_non_finite) {
            return Err(invalid("meta value is not finite"));
        }
        if !row.is_empty() {
            item.meta = Some(canonical_json(&Value::Object(row)).map_err(|err| invalid(format!("row {index} meta is not JSON: {err}")))?);
        }
        items.push(item);
    }
    if options.split.is_some() {
        split_duplicates::check(&items, kind == TaskType::Multilabel, modalities.contains_key("text"))?;
    }
    let items = collapse_items(items, &mut warnings, parquet)?;
    let modality = if modalities.len() == 1 {
        modalities.keys().next().expect("nonempty modalities").clone()
    } else {
        "fusion".into()
    };
    Ok(Loaded {
        items, modality, modalities, root, auto, warnings,
        name: file_stem(path), task: task.into(), primary: primary.into(),
        source_kind: source_kind.into(),
        sdk_task: true,
        segmentation: None,
        group_alias: options.group.clone().filter(|name| name != "group_id"),
    })
}

fn collapse_items(
    items: Vec<Item>, warnings: &mut Vec<String>, parquet: bool,
) -> Result<Vec<Item>, CliError> {
    let mut groups: Vec<Vec<Item>> = Vec::new();
    let mut hashes = HashMap::new();
    for item in items {
        let group = *hashes.entry(item.hash.clone()).or_insert_with(|| {
            groups.push(Vec::new());
            groups.len() - 1
        });
        groups[group].push(item);
    }
    let mut items = Vec::new();
    for mut group in groups {
        group.sort_by(|left, right| left.id.cmp(&right.id));
        let mut group = group.into_iter();
        let first = group.next().expect("nonempty content group");
        if parquet && group.as_slice().iter().any(|item| item.label != first.label) {
            let rest = group.map(|item| item.label).collect::<Vec<_>>().join(", ");
            return Err(invalid(format!("duplicate content hash {}: labels differ: {} (kept), {rest}",
                first.hash, first.label)));
        }
        let mut dropped = Vec::new();
        for item in group {
            if item.label != first.label {
                return Err(invalid(format!("duplicate content hash {}: labels differ", first.hash)));
            }
            dropped.push(item.id);
        }
        if !dropped.is_empty() {
            warnings.push(format!("collapsed duplicate content hash {}: kept {}, dropped [{}]",
                first.hash, python_id_repr(&first.id),
                dropped.iter().map(|id| python_id_repr(id)).collect::<Vec<_>>().join(", ")));
        }
        items.push(first);
    }
    if parquet {
        warnings.sort();
    }
    Ok(items)
}

fn jsonl_modalities(headers: &HashSet<&str>, mappings: &[(String, String)]) -> Result<BTreeMap<String, String>, CliError> {
    if mappings.is_empty() {
        let found: Vec<_> = MODALITIES.into_iter().filter(|name| headers.contains(name)).collect();
        if let [name] = found.as_slice() {
            return Ok(BTreeMap::from([(name.to_string(), name.to_string())]));
        }
        return Err(invalid("pass --modality MODALITY=COLUMN to map source columns"));
    }
    let mut mapped = BTreeMap::new();
    let mut columns = HashSet::new();
    for (modality, column) in mappings {
        if !MODALITIES.contains(&modality.as_str()) {
            return Err(invalid(format!("unsupported modality {modality:?}")));
        }
        if column.is_empty() || ["content_sha256", "group_id", "item_id", "label", "meta", "split", "weight"]
            .contains(&column.as_str()) || column.starts_with("content_sha256__")
        {
            return Err(invalid(format!("invalid or reserved modality column {column:?}")));
        }
        if !columns.insert(column) || mapped.insert(modality.clone(), column.clone()).is_some() {
            return Err(invalid(format!("duplicate modality or column in {modality}={column}")));
        }
    }
    Ok(mapped)
}

#[allow(clippy::too_many_arguments)]
fn jsonl_item(
    row: &Map<String, Value>, index: usize, id: Option<&str>, label: &str, task: &str,
    root: &Path, modalities: &BTreeMap<String, String>, options: &JsonlColumns, parquet: bool,
) -> Result<Item, CliError> {
    let raw_id = match id {
        Some(column) => jsonl_text(row.get(column).unwrap_or(&Value::Null))
            .ok_or_else(|| invalid(format!("row {index} id must be a string or number")))?,
        None => index.to_string(),
    };
    let id: String = raw_id.nfc().collect();
    require_id(&id)?;
    let where_ = format!("row {index} item {id}");
    let mut item = Item { id, rel: raw_id, ..Item::default() };
    for (modality, column) in modalities {
        let cell = row.get(column).filter(|value| !value.is_null())
            .ok_or_else(|| invalid(format!("{where_} is missing {modality} column {column:?}")))?;
        if parquet && modality == "tabular" && is_non_finite(cell) {
            return Err(invalid(format!("{where_} tabular content must be a JSON object")));
        }
        item.cells.insert(modality.clone(), jsonl_cell(modality, cell, root, &where_)?);
    }
    item.hash = if item.cells.len() == 1 {
        item.cells.values().next().expect("nonempty cells").0.clone()
    } else {
        let hashes: Map<_, _> = item.cells.iter().map(|(name, (hash, _))| (name.clone(), json!(hash))).collect();
        scm_core::fingerprint(&Value::Object(hashes)).map_err(|err| invalid(err.to_string()))?
    };
    let raw = row.get(label).filter(|value| !value.is_null())
        .ok_or_else(|| invalid(format!("{where_} is missing label column {label:?}")))?;
    if parquet && is_non_finite(raw) {
        return Err(non_finite_label(task, &where_));
    }
    if task == "multilabel" {
        item.label = multilabel_cell(raw, &where_)?;
    } else if task == "classification" {
        let text = classification_label(raw).ok_or_else(|| invalid(format!("{where_} unsupported label type")))?;
        validate_label(&text, &format!("{where_} label"))?;
        item.label = text.nfc().collect();
    } else {
        let number = jsonl_number(raw).ok_or_else(|| invalid(format!("{where_} {task} labels must be finite numbers")))?;
        item.numeric_label = Some(number);
        item.label = python_float_repr(number);
    }
    let optional = |column: &str, role: &str| {
        let raw = row.get(column).unwrap_or(&Value::Null);
        if raw.is_null() || raw.as_str() == Some("") {
            return Err(invalid(format!("{where_} is missing {role}")));
        }
        let text: String = jsonl_text(raw)
            .ok_or_else(|| invalid(format!("{where_} {role} must be a string")))?
            .nfc().collect();
        reject_controls(&text, &format!("{where_} {role}"))?;
        Ok(text)
    };
    if let Some(column) = &options.group {
        item.group = Some(optional(column, "group")?);
    }
    if let Some(column) = &options.split {
        let split = optional(column, "split")?;
        require_split(&split, &where_)?;
        item.split = Some(split);
    }
    if let Some(column) = &options.weight {
        if parquet && row.get(column).is_some_and(is_non_finite) {
            return Err(invalid(format!("{where_} weight is not a finite number")));
        }
        item.weight = Some(row.get(column).and_then(jsonl_number).filter(|number| *number > 0.0)
            .ok_or_else(|| invalid(format!("{where_} weight must be a positive finite number")))?);
    }
    Ok(item)
}

fn classification_label(raw: &Value) -> Option<String> {
    match raw {
        Value::Bool(value) => Some(value.to_string()),
        Value::Number(value) if value.is_f64() && value.as_f64().is_some_and(|n| n.fract() != 0.0) =>
            value.as_f64().map(python_float_repr),
        _ => jsonl_text(raw),
    }
}

fn jsonl_number(value: &Value) -> Option<f64> {
    value.as_f64().filter(|n| n.is_finite()).or_else(|| value.as_str().and_then(finite_label))
}

fn jsonl_text(value: &Value) -> Option<String> {
    match value {
        Value::String(text) => Some(text.clone()),
        Value::Number(number) if !number.is_f64() => Some(number.to_string()),
        Value::Number(number) => number.as_f64().filter(|n| n.fract() == 0.0)
            .map(|n| if n == 0.0 { "0".into() } else { format!("{n:.0}") }),
        _ => None,
    }
}

fn jsonl_cell(modality: &str, cell: &Value, root: &Path, where_: &str) -> Result<(String, String), CliError> {
    if modality == "tabular" {
        let parsed;
        let cell = if let Some(text) = cell.as_str() {
            parsed = serde_json::from_str(text).map_err(|_| invalid(format!("{where_} tabular cell is not a JSON object")))?;
            &parsed
        } else {
            cell
        };
        if !cell.is_object() {
            return Err(invalid(format!("{where_} tabular content must be a JSON object")));
        }
        let text = canonical_json(cell).map_err(|err| invalid(format!("{where_} {err}")))?;
        return Ok((content_hash_bytes(text.as_bytes()), text));
    }
    if modality == "text" {
        let text = cell.as_str().ok_or_else(|| invalid(format!("{where_} text cells must be strings")))?;
        return Ok((content_hash_text(text), text.into()));
    }
    let text = cell.as_str().ok_or_else(|| invalid(format!("{where_} {modality} cells must be relative paths")))?;
    if text.is_empty() {
        return Err(invalid(format!("{where_} {modality} cell is empty")));
    }
    if text.starts_with('/') || text.contains('\\') {
        return Err(invalid(format!("path {} must be a relative POSIX path", python_id_repr(text))));
    }
    let parts: Vec<_> = text.split('/').filter(|part| !matches!(*part, "" | ".")).collect();
    if parts.is_empty() || parts.contains(&"..") {
        return Err(escapes_root(text));
    }
    let relative = parts.join("/");
    Ok((hash_content_file(root, &relative)?, relative))
}

fn resolve_content_file(root: &Path, relative: &str) -> Result<PathBuf, CliError> {
    // Join components as names, including on platforms that recognize drive prefixes.
    let path = root.join(format!("./{relative}"));
    let resolved = match fs::canonicalize(&path) {
        Ok(path) => path,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Err(invalid(format!("missing file {relative}")));
        }
        Err(err) => return Err(invalid(format!("could not resolve {}: {err}", path.display()))),
    };
    if !resolved.starts_with(root) {
        return Err(escapes_root(relative));
    }
    if !resolved.is_file() {
        return Err(invalid(format!("missing file {relative}")));
    }
    Ok(resolved)
}

fn hash_content_file(root: &Path, relative: &str) -> Result<String, CliError> {
    let path = resolve_content_file(root, relative)?;
    let bytes = fs::read(&path).or_io("read", path.display())?;
    Ok(content_hash_bytes(&bytes))
}

fn file_uri(path: &Path) -> String {
    let path = path.to_string_lossy();
    let mut uri = String::from("file://");
    let path = if cfg!(windows) {
        let path = path.strip_prefix(r"\\?\").unwrap_or(&path).replace('\\', "/");
        if !path.starts_with('/') {
            uri.push('/');
        }
        path
    } else {
        path.into_owned()
    };
    for byte in path.bytes() {
        if byte.is_ascii_alphanumeric() || b"-._~/".contains(&byte) || (cfg!(windows) && byte == b':') {
            uri.push(char::from(byte));
        } else {
            uri.push_str(&format!("%{byte:02X}"));
        }
    }
    uri
}

pub(super) fn python_id_repr(text: &str) -> String {
    python_repr(text.chars().map(u32::from))
}

fn python_repr(chars: impl Iterator<Item = u32> + Clone) -> String {
    use std::fmt::Write;

    let quote = if chars.clone().any(|ch| ch == 39) && !chars.clone().any(|ch| ch == 34) { '"' } else { '\'' };
    let mut repr = String::from(quote);
    for code in chars {
        match char::from_u32(code) {
            Some('\t') => repr.push_str(r"\t"),
            Some('\n') => repr.push_str(r"\n"),
            Some('\r') => repr.push_str(r"\r"),
            Some(ch) if ch == quote || ch == '\\' => {
                repr.push('\\');
                repr.push(ch);
            }
            Some(ch) if matches!(ch, '\'' | '"') || python_printable(ch) => repr.push(ch),
            _ if code < 256 => write!(repr, "\\x{code:02x}").unwrap(),
            _ if code <= 0xffff => write!(repr, "\\u{code:04x}").unwrap(),
            _ => write!(repr, "\\U{code:08x}").unwrap(),
        }
    }
    repr.push(quote);
    repr
}

fn python_printable(ch: char) -> bool {
    // The leading space keeps escape_debug from escaping a combining mark at the start.
    let mut bytes = [b' '; 5];
    let len = ch.encode_utf8(&mut bytes[1..]).len();
    std::str::from_utf8(&bytes[..=len]).unwrap().escape_debug().eq([' ', ch])
}

fn resolve_parquet_task(
    source: &str, rows: &[Map<String, Value>], requested: Option<TaskType>, fusion: bool,
) -> Result<(TaskType, bool), CliError> {
    if !rows[0].contains_key("label") {
        return Err(invalid(format!("{source} is missing a label column"))
            .with_hint("Name the target column label"));
    }
    let numeric = rows.iter().all(|row| jsonl_number(&row["label"]).is_some());
    let fractional = numeric && rows.iter().any(|row| {
        jsonl_number(&row["label"]).is_some_and(|n| n.fract() != 0.0)
    });
    let kind = requested.unwrap_or(if fractional { TaskType::Regression } else { TaskType::Classification });
    if kind != TaskType::Classification {
        if let Some((index, row)) = rows.iter().enumerate().find(|(_, row)| jsonl_number(&row["label"]).is_none()) {
            if is_non_finite(&row["label"]) {
                let id = row.get("id").filter(|_| fusion).and_then(jsonl_text).unwrap_or_else(|| index.to_string());
                return Err(non_finite_label(task_bits(&kind)?.0, &format!("row {index} item {id}")));
            }
        }
    }
    match kind {
        TaskType::Regression if !numeric => Err(non_numeric_labels(source, "regression")),
        TaskType::QualityScoring if !numeric => Err(non_numeric_labels(source, "quality-scoring")),
        _ => Ok((kind, requested.is_none())),
    }
}

fn load_tabular(
    source: &str, path: &Path, requested: Option<TaskType>, rows: Vec<Map<String, Value>>, parquet: bool,
) -> Result<Loaded, CliError> {
    let (task, primary, auto, mut warnings) = if requested == Some(TaskType::Multilabel) {
        if !rows[0].contains_key("label") {
            return Err(invalid(format!("{source} is missing a label column")));
        }
        ("multilabel", "micro_f1", false, Vec::new())
    } else if parquet {
        let (kind, auto) = resolve_parquet_task(source, &rows, requested, false)?;
        let (task, primary) = task_bits(&kind)?;
        (task, primary, auto, Vec::new())
    } else {
        if !rows[0].contains_key("label") {
            return Err(invalid(format!("{source} is missing label column 'label'"))
                .with_hint("Name the target column label"));
        }
        if rows[0].len() == 1 {
            return Err(invalid("row 0 has no feature columns"));
        }
        let labels = rows.iter().enumerate().map(|(index, row)| {
            tabular_label(&row["label"], &format!("row {index} item {index}"))
        }).collect::<Result<Vec<_>, _>>()?;
        let resolved = resolve_csv_task(source, &labels, requested)?;
        (resolved.task, resolved.primary, resolved.auto, resolved.warnings)
    };
    let mut items = Vec::with_capacity(rows.len());
    for (index, mut features) in rows.into_iter().enumerate() {
        let raw = features.remove("label").expect("validated label column");
        if features.is_empty() {
            return Err(invalid(format!("row {index} has no feature columns")));
        }
        let id = index.to_string();
        let rel = id.clone();
        let where_ = format!("row {index} item {id}");
        let numeric_label = (!matches!(task, "classification" | "multilabel")).then(|| jsonl_number(&raw)).flatten();
        let label = if task == "multilabel" {
            multilabel_cell(&raw, &where_)?
        } else if raw.is_null() {
            return Err(invalid(format!("{where_} is missing label column 'label'")));
        } else if let Some(number) = numeric_label.filter(|_| parquet) {
            python_float_repr(number)
        } else {
            tabular_label(&raw, &where_)?
        };
        for value in features.values_mut().filter(|value| is_non_finite(value)) {
            *value = Value::Null;
        }
        let canonical = canonical_json(&Value::Object(features)).map_err(|err| invalid(err.to_string()))?;
        items.push(Item {
            id, hash: content_hash_bytes(canonical.as_bytes()), label, numeric_label,
            column: "features".into(), value: canonical, rel, ..Item::default()
        });
    }
    if parquet {
        items = collapse_items(items, &mut warnings, true)?;
    }
    let root = path.parent().filter(|parent| !parent.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let root = if parquet { fs::canonicalize(root).or_io("resolve", root.display())? } else { root.to_path_buf() };
    Ok(Loaded {
        items,
        modality: "tabular".into(),
        modalities: BTreeMap::new(),
        root,
        name: file_stem(path),
        auto,
        task: task.into(),
        primary: primary.into(),
        source_kind: if parquet { "parquet" } else { "csv" }.into(),
        warnings,
        group_alias: None,
        sdk_task: false,
        segmentation: None,
    })
}

/// Parse a pipe-delimited label set. Only a blank cell denotes no labels.
pub fn multilabel(text: &str) -> Result<Vec<String>, CliError> {
    reject_controls(text, "multilabel target")?;
    if text.trim().is_empty() {
        return Ok(Vec::new());
    }
    let mut labels = text.split('|').map(|label| label.trim().nfc().collect::<String>()).collect::<Vec<_>>();
    if labels.iter().any(String::is_empty) {
        return Err(invalid("empty label between or beside '|' separators"));
    }
    labels.sort_unstable();
    labels.dedup();
    Ok(labels)
}

/// Encode a label set against the sorted training vocabulary.
pub fn label_indicators(names: &[String], labels: &[String]) -> Result<Vec<bool>, CliError> {
    let mut row = vec![false; names.len()];
    for label in labels {
        let index = names.binary_search(label).map_err(|_| invalid(format!("label not in training vocabulary: {label}")))?;
        row[index] = true;
    }
    Ok(row)
}

/// Normalize table targets before hashing or scoring.
pub fn multilabel_cell(raw: &Value, location: &str) -> Result<String, CliError> {
    match raw {
        Value::String(text) => Ok(multilabel(text)?.join("|")),
        Value::Array(items) => {
            let mut labels = Vec::with_capacity(items.len());
            for (index, item) in items.iter().enumerate() {
                let what = format!("{location} multilabel element {index}");
                let text = item.as_str().ok_or_else(|| invalid(format!("{what} must be a string")))?;
                reject_controls(text, &what)?;
                if text.contains('|') {
                    return Err(invalid(format!("{what} must not contain '|'")));
                }
                let label: String = text.trim().nfc().collect();
                if label.is_empty() {
                    return Err(invalid(format!("{what} is empty")));
                }
                labels.push(label);
            }
            labels.sort_unstable();
            labels.dedup();
            Ok(labels.join("|"))
        }
        _ => Err(invalid(format!("{location} multilabel target must be a string or an array of strings"))),
    }
}

/// Normalize a classification target read from a tabular source.
pub fn tabular_label(raw: &Value, where_: &str) -> Result<String, CliError> {
    if is_non_finite(raw) {
        return Err(non_finite_label("classification", where_));
    }
    let label: String = classification_label(raw)
        .ok_or_else(|| invalid("unsupported label type"))?
        .nfc().collect();
    validate_label(&label, &format!("{where_} label"))?;
    Ok(label)
}

fn non_finite_label(task: &str, where_: &str) -> CliError {
    if task == "classification" {
        invalid("unsupported label type float")
    } else {
        invalid(format!("{where_} label is not a finite number"))
    }
}

struct CsvTask {
    task: &'static str,
    primary: &'static str,
    auto: bool,
    warnings: Vec<String>,
}

fn resolve_csv_task(
    source: &str,
    labels: &[String],
    requested: Option<TaskType>,
) -> Result<CsvTask, CliError> {
    let numbers: Vec<Option<f64>> = labels.iter().map(|label| finite_label(label)).collect();
    let all_finite = numbers.iter().all(Option::is_some);
    let fractional = all_finite && numbers.iter().flatten().any(|number| number.fract() != 0.0);
    let integers = all_finite && !fractional;
    match requested {
        Some(TaskType::Similarity) => Err(unsupported_table_task("similarity", "CSV")),
        Some(TaskType::QualityScoring) => Err(unsupported_table_task("quality-scoring", "CSV")),
        Some(TaskType::Regression) if !all_finite => Err(non_numeric_labels(source, "regression")),
        Some(TaskType::Regression) => Ok(CsvTask {
            task: "regression",
            primary: "rmse",
            auto: false,
            warnings: Vec::new(),
        }),
        // Fractional labels are the regression inference. Explicit classification
        // contradicts that; integer and class-name labels stay classification.
        Some(TaskType::Classification) if fractional => Err(invalid(format!(
            "--task classification does not match fractional labels in {source}"
        ))
        .with_hint("These labels are regression; omit --task or pass --task regression")),
        Some(TaskType::Classification) => Ok(CsvTask {
            task: "classification",
            primary: "accuracy",
            auto: false,
            warnings: Vec::new(),
        }),
        None if fractional => Ok(CsvTask {
            task: "regression",
            primary: "rmse",
            auto: true,
            warnings: Vec::new(),
        }),
        None => {
            let mut warnings = Vec::new();
            if integers {
                warnings.push(INTEGER_LABELS.to_string());
            }
            Ok(CsvTask {
                task: "classification",
                primary: "accuracy",
                auto: true,
                warnings,
            })
        }
        Some(_) => Err(invalid("task is not supported by scm dataset")),
    }
}

fn unsupported_table_task(name: &str, format: &str) -> CliError {
    invalid(format!("--task {name} is not supported for {format} import"))
        .with_hint("Use Python scm dataset import")
}

fn non_numeric_labels(source: &str, name: &str) -> CliError {
    invalid(format!(
        "--task {name} needs finite numeric labels; {source} has non-numeric labels"
    ))
    .with_hint("Pass numeric targets, or use --task classification")
}

fn finite_label(text: &str) -> Option<f64> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    let number = trimmed.parse::<f64>().ok()?;
    number.is_finite().then_some(number)
}

fn require_id(id: &str) -> Result<&str, CliError> {
    let bad_id = || invalid(format!("invalid item_id {}", python_id_repr(id)));
    if id.is_empty() || has_control(id) || id.trim() != id {
        return Err(bad_id());
    }
    reject_non_nfc(id, "item_id")?;
    let bytes = id.as_bytes();
    if id.contains('\\') || id.split('/').any(|part| matches!(part, "" | "." | ".."))
        || (bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':')
    {
        return Err(bad_id());
    }
    Ok(id)
}

fn reject_controls(text: &str, what: &str) -> Result<(), CliError> {
    if has_control(text) {
        return Err(invalid(format!("{what} contains a control character: {}", python_id_repr(text))));
    }
    Ok(())
}

fn reject_non_nfc(text: &str, what: &str) -> Result<(), CliError> {
    if !unicode_normalization::is_nfc(text) {
        return Err(invalid(format!("{what} is not Unicode NFC: {}", python_id_repr(text))));
    }
    Ok(())
}

fn validate_label(text: &str, what: &str) -> Result<(), CliError> {
    if text.is_empty() {
        return Err(invalid(format!("{what} is empty")));
    }
    reject_controls(text, what)
}

fn require_split(split: &str, where_: &str) -> Result<(), CliError> {
    if !matches!(split, "train" | "val" | "test") {
        return Err(invalid(format!("{where_} split {} is not one of train, val, test", python_id_repr(split))));
    }
    Ok(())
}

fn has_control(text: &str) -> bool {
    text.chars()
        .any(|ch| ch.is_control() || ch == '\u{2028}' || ch == '\u{2029}')
}

fn file_stem(path: &Path) -> String {
    path.file_stem()
        .and_then(|value| value.to_str())
        .filter(|value| !value.is_empty())
        .unwrap_or("dataset")
        .to_string()
}

/// Read CSV cells as strings, using the first record as the DictReader header.
pub fn read_csv_rows(path: &Path) -> Result<Vec<Map<String, Value>>, CliError> {
    let text = fs::read_to_string(path).map_err(|err| invalid(format!("could not read {}: {err}", path.display())))?;
    let mut records = parse_csv(text.strip_prefix('\u{feff}').unwrap_or(&text)).into_iter();
    let Some((_, header)) = records.next() else {
        return Ok(Vec::new());
    };
    Ok(records.filter(|(_, row)| !row.is_empty()).map(|(_, row)| {
        let mut cells = row.into_iter().map(Value::String);
        header.iter().map(|name| (name.clone(), cells.next().unwrap_or(Value::Null))).collect()
    }).collect())
}

fn read_csv_table(source: &str, path: &Path) -> Result<(Vec<String>, Vec<Vec<String>>), CliError> {
    let bytes = fs::read(path).or_io("read", source)?;
    let bytes = bytes.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(&bytes);
    let text = String::from_utf8(bytes.to_vec()).map_err(|_| {
        invalid(format!("{source} is not valid UTF-8")).with_hint("Pass UTF-8 text files")
    })?;
    let records = parse_csv(&text);
    let (header, rest) = records
        .split_first()
        .ok_or_else(|| invalid(format!("csv source {source} has no header")))?;
    if header.1.is_empty() {
        return Err(invalid(format!("csv source {source} has no header")));
    }
    let fields = &header.1;
    if fields.iter().any(String::is_empty) || {
        let mut seen = HashSet::new();
        fields.iter().any(|name| !seen.insert(name.as_str()))
    } {
        return Err(invalid(format!(
            "csv source {source} has a missing or duplicate header"
        )));
    }
    let width = fields.len();
    let mut rows = Vec::new();
    for (line, record) in rest {
        if record.is_empty() {
            continue;
        }
        if record.len() != width {
            return Err(invalid(format!(
                "csv row {line} has {} fields, header has {width}",
                record.len()
            )));
        }
        rows.push(record.clone());
    }
    if rows.is_empty() {
        return Err(invalid(format!("csv source {source} has no rows")));
    }
    Ok((fields.clone(), rows))
}

fn parse_csv(text: &str) -> Vec<(usize, Vec<String>)> {
    let chars: Vec<char> = text.chars().collect();
    let mut records = Vec::new();
    let mut record = Vec::new();
    let mut field = String::new();
    let mut in_quotes = false;
    let mut started = false;
    let mut line = 1usize;
    let mut index = 0;
    while index < chars.len() {
        let ch = chars[index];
        if in_quotes {
            if ch == '"' {
                if index + 1 < chars.len() && chars[index + 1] == '"' {
                    field.push('"');
                    index += 2;
                    continue;
                }
                in_quotes = false;
                index += 1;
                continue;
            }
            field.push(ch);
            index += 1;
            if ch == '\r' && index < chars.len() && chars[index] == '\n' {
                field.push('\n');
                index += 1;
                line += 1;
            } else if ch == '\n' || ch == '\r' {
                line += 1;
            }
            continue;
        }
        if ch == '"' && !started {
            in_quotes = true;
            started = true;
            index += 1;
            continue;
        }
        if ch == ',' {
            record.push(std::mem::take(&mut field));
            started = false;
            index += 1;
            continue;
        }
        if ch == '\n' || ch == '\r' {
            if ch == '\r' && index + 1 < chars.len() && chars[index + 1] == '\n' {
                index += 2;
            } else {
                index += 1;
            }
            push_record(&mut records, &mut record, &mut field, started, line);
            started = false;
            line += 1;
            continue;
        }
        field.push(ch);
        started = true;
        index += 1;
    }
    if started || !field.is_empty() || !record.is_empty() || in_quotes {
        push_record(&mut records, &mut record, &mut field, true, line);
    }
    records
}

fn push_record(
    records: &mut Vec<(usize, Vec<String>)>,
    record: &mut Vec<String>,
    field: &mut String,
    started: bool,
    line: usize,
) {
    if started || !field.is_empty() || !record.is_empty() {
        record.push(std::mem::take(field));
        records.push((line, std::mem::take(record)));
    } else {
        records.push((line, Vec::new()));
    }
}

fn missing(path: &str) -> CliError {
    CliError::new("NOT_FOUND", format!("Dataset not found: {path}"))
        .with_hint("Check that the path exists and is readable")
}
fn invalid(message: impl Into<String>) -> CliError {
    CliError::new("INVALID_INPUT", message)
}
trait IoResult<T> {
    fn or_io(self, verb: &str, target: impl std::fmt::Display) -> Result<T, CliError>;
}
impl<T> IoResult<T> for std::io::Result<T> {
    fn or_io(self, verb: &str, target: impl std::fmt::Display) -> Result<T, CliError> {
        self.map_err(|err| invalid(format!("could not {verb} {target}: {err}")))
    }
}
fn absolute(path: &Path) -> String {
    fs::canonicalize(path)
        .or_else(|_| std::path::absolute(path))
        .unwrap_or_else(|_| path.to_path_buf())
        .display()
        .to_string()
}

fn write_json(path: &Path, value: &impl serde::Serialize) -> Result<(), CliError> {
    let mut body = serde_json::to_vec_pretty(value)
        .map_err(|err| CliError::new("INTERNAL", err.to_string()))?;
    body.push(b'\n');
    fs::write(path, body).or_io("write", path.display())
}

#[cfg(test)]
mod tests {
    use super::{is_non_finite, multilabel_cell, parquet_string_list, parquet_value, python_float_repr};
    use parquet::record::Field;
    use parquet::schema::parser::parse_message_type;
    use serde_json::json;

    #[test]
    fn multilabel_arrays_share_the_string_encoding() {
        let encode = |raw| multilabel_cell(&raw, "row 2").unwrap();
        assert_eq!(encode(json!([])), encode(json!("")));
        assert_eq!(encode(json!([" urgent ", "bug", "bug"])), encode(json!("bug|urgent")));
        assert_eq!(encode(json!(["é", " e\u{301} "])), "é");
        for item in [json!(1), json!(null), json!(["a"]), json!({}), json!(true),
            json!(""), json!("  "), json!("\ta"), json!("a|b")]
        {
            let err = multilabel_cell(&json!(["valid", item]), "row 2").unwrap_err();
            assert!(err.message.contains("row 2 multilabel element 1"), "{}", err.message);
        }
    }

    #[test]
    fn parquet_non_finite_marker_is_distinct_from_empty_lists_and_nulls() {
        for n in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for field in [Field::Double(n), Field::Float(n as f32)] {
                let marker = parquet_value(field);
                assert!(is_non_finite(&marker));
                assert!(multilabel_cell(&marker, "row 0").is_err());
            }
        }
        for value in [json!([]), json!(null), json!(0.0)] {
            assert!(!is_non_finite(&value));
        }
    }

    #[test]
    fn parquet_rejects_other_nested_types() {
        for field in [
            "REPEATED BINARY label (UTF8);",
            "REQUIRED GROUP label { REQUIRED BINARY name (UTF8); }",
            "OPTIONAL GROUP label (LIST) { REPEATED DOUBLE element; }",
            "OPTIONAL GROUP label (LIST) { REPEATED GROUP list { REQUIRED GROUP element { REQUIRED BINARY name (UTF8); } } }",
            "OPTIONAL GROUP label (MAP) { REPEATED GROUP key_value { REQUIRED BINARY key (UTF8); OPTIONAL INT32 value; } }",
        ] {
            let schema = parse_message_type(&format!("message schema {{ {field} }}")).unwrap();
            let column = &schema.get_fields()[0];
            assert!(!super::parquet_scalar(column) && !parquet_string_list(column), "{field}");
        }
    }

    #[test]
    fn float_labels_match_python_repr() {
        for (value, expected) in [
            (2.5, "2.5"),
            (3.0, "3.0"),
            (10.0, "10.0"),
            (-0.125, "-0.125"),
            (0.0001, "0.0001"),
            (1e-05, "1e-05"),
            (1e16, "1e+16"),
            (1.5e20, "1.5e+20"),
            (123456789.0, "123456789.0"),
            (-0.0, "-0.0"),
            (1_000_000_000_000_000.0 + 0.25, "1000000000000000.2"),
            (f64::from_bits(1), "5e-324"),
            (7.120236347223045e-307, "7.120236347223045e-307"),
        ] {
            assert_eq!(python_float_repr(value), expected);
        }
    }
}
