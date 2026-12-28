//! Refit a saved classifier and measure accuracy on the new dataset.

use super::{
    Labels, class_sample, fit_features,
    learning_curve::{Point, Refit, classification_data, compute_classification},
    score_fold, transform_rows, write_head,
};
use scm_core::{CliError, DatasetSpec, ModelManifest, SweepRef, TaskType};
use scm_models::ArtifactStamp;
use std::path::Path;

use crate::FeatureTable;

/// Fit and publish a classifier using the source configuration and new vectors.
pub fn write(table: FeatureTable, source: &ModelManifest, dataset: DatasetSpec, out: &Path, seed: u64, stub: bool, curve: bool) -> Result<Option<Vec<Point>>, CliError> {
    let mut task = source.task.clone();
    if task.task_type != TaskType::Classification {
        return Err(CliError::not_implemented("retrain for non-classification tasks"));
    }
    let [encoder] = source.encoders.as_slice() else {
        return Err(failed("refit supports exactly one encoder"));
    };
    let refit = Refit::new(&source.head)?;
    let labels = table.labels.clone();
    let data = classification_data(table).map_err(|error| failed(error.message))?;
    let Labels::Class { y, names } = &data.labels else { unreachable!() };
    let rows: Vec<_> = (0..y.len()).collect();
    let mut counts = vec![0; names.len()];
    for &code in y {
        counts[code] += 1;
    }
    let train = |rows: &[usize], n_score| {
        let features = fit_features(&source.features, &data, rows).map_err(failed)?;
        let (x, width) = transform_rows(&data, rows, features.as_ref()).map_err(failed)?;
        let sample = class_sample(&data, rows, x, width).map_err(failed)?;
        let head = refit.fit(&sample, seed, n_score).map_err(|error| failed(error.message))?;
        Ok::<_, CliError>((head, features))
    };
    let accuracy = |head: &super::Head, rows: &[usize], features: Option<&scm_models::Pipeline>| {
        score_fold(head, &data, rows, (TaskType::Classification, "accuracy"), features)
            .map(|scores| scores["accuracy"])
            .map_err(failed)
    };
    let held_out = if counts.len() >= 2 && counts.iter().all(|&n| n >= 2) {
        let assignments = scm_data::split::stratified_assignments(&labels, 2, seed).map_err(|error| failed(error.message))?;
        let mut total = 0.0;
        for fold in 0..2 {
            let (val, fit_rows): (Vec<_>, Vec<_>) = rows.iter().copied().partition(|&row| assignments[row] == fold);
            let (head, features) = train(&fit_rows, val.len())?;
            total += accuracy(&head, &val, features.as_ref())?;
        }
        Some(total / 2.0)
    } else {
        None
    };
    let (head, features) = train(&rows, rows.len())?;
    let (primary, metric) = match held_out {
        Some(score) => ("accuracy", score),
        None => ("train_accuracy", accuracy(&head, &rows, features.as_ref())?),
    };
    task.classes = Some(names.clone());
    task.primary_metric = Some(primary.into());
    let stamp = ArtifactStamp {
        created_at: dataset.created_at,
        fingerprint: encoder.fingerprint.clone(),
        dataset: dataset.name,
        version: dataset.version,
    };
    let files = if stub { vec![("scm-cli.json".into(), b"{\"stub_encoder\": true}\n".to_vec())] } else { vec![] };
    scm_models::with_encoder_mode(stub, || {
        scm_models::write_artifact_with(
            out,
            &files,
            |manifest| {
                manifest.encoders.clone_from(&source.encoders);
                manifest.inference.input_modality.clone_from(&source.inference.input_modality);
                manifest.metrics.primary = primary.into();
                manifest.metrics.val = [(primary.into(), metric)].into();
                manifest.sweep = Some(SweepRef {
                    sweep_id: "refit".into(),
                    trial_id: "t-0000".into(),
                });
            },
            |dir| write_head(dir, &head, &stamp, features.as_ref().map(|pipeline| (pipeline, data.width)), Some(&task), None),
        )
    })
    .map_err(failed)?;
    curve
        .then(|| compute_classification(&data, source, &[1, 2, 4, 8], seed).map_err(|error| failed(error.message)))
        .transpose()
}

fn failed(message: impl ToString) -> CliError {
    CliError::new("TRAIN_FAILED", message.to_string())
}
