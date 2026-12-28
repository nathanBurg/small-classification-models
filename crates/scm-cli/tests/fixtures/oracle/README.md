# Frozen Python CLI oracles

These goldens were generated from the Python reference at main `a12309a3`.
They cover hub dry-runs, redaction, progress, tabular evaluate and predict, and serve.
The Rust tests consume the JSON directly. Progress timestamps are validated
before removal, and `{scratch}` stands for the temporary directory in redaction.
The model generators use a built Rust CLI and preserve the Python artifacts with fixed metadata.

An earlier Python implementation generated these fixtures. The committed fixtures are the source of truth.

Models and retrain were captured at `9f3879db`. Retrain
regeneration checks that Python loads a Rust retrain artifact.
Train regeneration uses the built CLI for cross-writer resume.
Dataset split regeneration checks the split file schema and validates the manifests.
Learning curve regeneration freezes the models, dataset, and embedding cache.

Sweep split regeneration uses scikit-learn, LightGBM 4.6.0, and xgboost-cpu 3.4.1.
The split mutations are defined in `sweep_split_cases.json`.

Sweep features and continuous tasks use the Python sweep dependencies. Continuous
task regeneration also uses the built Rust CLI to verify the original parity checks.

Sweep objectives regeneration uses scikit-learn. It replays latency-dependent
rankings with synthetic probe times.

`dataset_rows` records Python's inspect responses for stored split and weight
validation, together with the case data and Parquet schemas.

Sweep streaming regeneration uses the built Rust CLI, scikit-learn, LightGBM
4.6.0, and xgboost-cpu 3.4.1.

The file import fixtures include snapshots and typed inputs.

Sweep zoo regeneration captures tabular classification and regression, SVC and
random-forest winner exports, and invalid presets. It needs scikit-learn,
LightGBM 4.6.0, and xgboost-cpu 3.4.1 in the reference Python environment.

The folder import and path validation snapshots cover Unicode filenames and symlinks.

Text and fusion sweep parity and MLP and booster winner exports use the built
Rust CLI, scikit-learn, LightGBM 4.6.0, and xgboost-cpu 3.4.1.

The full-zoo sweep cases use at least 50 training rows. Size-dependent metrics,
rankings, and tensor headers for the enlarged cases in `sweep_objectives`,
`sweep_stream`, `sweep_zoo`, `sweep_zoo_text`, and `sweep_split.zoo_runs`
were captured with the pre-guard Rust CLI at `edcfa05`. The split fixture
also checks refit predictions against scikit-learn ridge after standardization
and whitened PCA. Its original twelve-row Python booster scores are exercised
with explicit families. The LightGBM export cases retain their original Python
prediction vectors. Train plan fingerprints include the guarded family names.
Completing the single ridge candidate exhausts the small regression grid.
