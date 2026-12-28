//! CLI output for dataset import and inspection.

use clap::Args;
use scm_core::CliError;
use scm_data::dataset::{self, JsonlColumns, Report};
use serde_json::{Value, json};

#[derive(Args)]
pub struct ImportColumns {
    /// JSONL label column (default: label)
    #[arg(long, value_name = "NAME")]
    label_column: Option<String>,
    /// JSONL ID column (default: id when present, otherwise row index)
    #[arg(long, value_name = "NAME")]
    id_column: Option<String>,
    /// JSONL group column
    #[arg(long, value_name = "NAME")]
    group_column: Option<String>,
    /// Split role column for mapped JSONL or Parquet imports (train, val, or test)
    #[arg(long, value_name = "NAME")]
    split_column: Option<String>,
    /// JSONL sample weight column
    #[arg(long, value_name = "NAME")]
    weight_column: Option<String>,
    /// JSONL modality mapping (repeatable, defaults to auto-detection)
    #[arg(long, value_name = "MODALITY=COLUMN", value_parser = parse_modality)]
    modality: Vec<(String, String)>,
}

fn parse_modality(value: &str) -> Result<(String, String), String> {
    value
        .split_once('=')
        .filter(|(name, column)| !name.is_empty() && !column.is_empty())
        .map(|(name, column)| (name.into(), column.into()))
        .ok_or_else(|| "expected MODALITY=COLUMN".into())
}

pub fn import(
    source: &str,
    out: &str,
    task: &str,
    columns: &ImportColumns,
    json_mode: bool,
) -> Result<(), CliError> {
    let columns = JsonlColumns {
        label: columns.label_column.clone(),
        id: columns.id_column.clone(),
        group: columns.group_column.clone(),
        split: columns.split_column.clone(),
        weight: columns.weight_column.clone(),
        modalities: columns.modality.clone(),
    };
    let report =
        dataset::import_with_columns(source, out, task, &crate::embed::utc_now(), &columns)?;
    print_report(report, json_mode)
}

pub fn inspect(path: &str, json_mode: bool) -> Result<(), CliError> {
    let report = dataset::inspect(path)?;
    print_report(report, json_mode)
}

fn print_report(report: Report, json_mode: bool) -> Result<(), CliError> {
    if json_mode {
        return print_json(&report.data, &report.warnings);
    }
    let redactor = scm_core::redact::Redactor::from_env();
    println!("{}", redactor.text(&report.text, true));
    for note in &report.warnings {
        eprintln!("warning: {}", redactor.text(note, true));
    }
    Ok(())
}

fn print_json(data: &Value, warnings: &[String]) -> Result<(), CliError> {
    let redactor = scm_core::redact::Redactor::from_env();
    let mut payload = json!({"success": true, "data": redactor.data(data.clone(), true)});
    if !warnings.is_empty() {
        payload["warnings"] = redactor.data(json!(warnings), true);
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&payload)
            .map_err(|err| CliError::new("INTERNAL", err.to_string()))?
    );
    Ok(())
}

#[derive(Args)]
pub struct SplitArgs {
    /// Imported dataset directory
    dataset_dir: String,
    /// kfold, stratified, group, stratified_group, or holdout
    #[arg(long, default_value = "kfold")]
    strategy: String,
    /// Number of CV folds
    #[arg(
        long,
        visible_alias = "k",
        default_value = "5",
        allow_negative_numbers = true
    )]
    folds: String,
    /// Seed in the unsigned 32-bit range
    #[arg(long, default_value = "42", allow_negative_numbers = true)]
    seed: String,
    /// Fraction for a generated holdout
    #[arg(long, default_value = "0.2", allow_negative_numbers = true)]
    test_fraction: String,
}

pub fn split(args: &SplitArgs, json_mode: bool) -> Result<(), CliError> {
    use scm_core::types::SplitStrategy;
    use scm_data::split::Partition;

    let invalid = |message| CliError::new("INVALID_INPUT", message);
    let seed = args
        .seed
        .parse()
        .map_err(|_| invalid("--seed must be an unsigned 32-bit integer"))?;
    let partition = if args.strategy == "holdout" {
        Partition::Holdout {
            test_fraction: &args.test_fraction,
        }
    } else {
        let strategy = match args.strategy.as_str() {
            "kfold" | "random" => SplitStrategy::Random,
            "stratified" => SplitStrategy::Stratified,
            "group" => SplitStrategy::Group,
            "stratified_group" => SplitStrategy::StratifiedGroup,
            _ => return Err(invalid("unknown split strategy")),
        };
        let k = args
            .folds
            .parse()
            .map_err(|_| invalid("--folds must be an integer from 2 through 2147483647"))?;
        Partition::Folds { strategy, k }
    };
    print_report(
        scm_data::split::write(&args.dataset_dir, partition, seed)?,
        json_mode,
    )
}
