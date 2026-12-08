# `scm bench parity`

Compare Python and Rust on one cached embedding matrix for every head
family the Rust runtime serves: `linear` (classification `logreg`, layout
`linear`), `svc` (`kernel_svm`), `knn`, `prototype`, `mlp`, and `rf`
(`trees`).

```text
scm bench parity --cache DIR --keys FILE --out DIR
    --model linear=DIR --model svc=DIR --model knn=DIR
    --model prototype=DIR --model mlp=DIR --model rf=DIR
    [--rust-bin PATH] [--tolerance FLOAT] [--json]
```

`--cache` is the embeddings root, the parent of `<encoder fingerprint>/`.
Vectors must already be stored there (`EmbeddingCache.put_many`, the same
layout `scm embed` writes). `--keys` is one `content_sha256` per line.
Blank lines are ignored. Python calls `Model.predict` and
`Model.predict_proba` on that matrix, which is what `scm predict` does
after embedding. The Python CLI has no `--cache` flag, so this command
does not re-encode and does not download encoder weights. Rust runs:

```text
scm predict --model DIR --cache DIR --keys FILE --json
```

The binary is `--rust-bin`, then `SCM_RUST_BIN`, then `scm` on `PATH`.
That `PATH` entry must be the Rust binary, not the Python console script.
A missing file exits 4 (`NOT_FOUND`). The hint names `--rust-bin` or
`SCM_RUST_BIN`.

The default tolerance is `1e-5` absolute on every class probability. A
family passes only when the max absolute difference is within
`--tolerance` and the label agreement rate is 1. A head with no class
probabilities is `INVALID_INPUT` and writes nothing. A tolerance miss
still writes the report and exits 7 (`TRAIN_FAILED`).

`--out/parity.json` uses two-space indents. `command` is `bench.parity`.
`python` is `scm.models.Model.predict`. `rust` is `scm predict --cache
--keys`. `embedding_sha256` is the sha256 of the normalized key lines
joined by `\n`, with no trailing newline. `rust_bin` is the binary's file
name. Each `families[]` row has `family`, `layout`, `model_id`,
`encoder_fingerprint`, `rows`, `max_abs_diff`, `label_agreement`, and
`passed`. `passed` is true when every family passed. `parity.md` is that
table plus `PASS` or `FAIL`. `--json` prints the report on success. A
tolerance miss returns `TRAIN_FAILED`; the files keep the record.

## `--mode train`

```text
scm bench parity --mode train --out DIR [--json]
```

Predict stays the default. Train ignores `--cache`, `--keys`, `--model`,
`--rust-bin`, and `--tolerance`. The cache stores hashes, not labels, so
train uses a fixed synthetic matrix: 32 rows, 4 columns, two blobs on the
first column, seed 0, shuffled into 20 train rows and 12 test rows.
Regression targets are a linear function of the first two columns plus
noise from that same generator.

Python fits the sklearn trainers in `scm.sweep.backends` (`LogregTrainer`,
`RidgeTrainer`, `KnnTrainer`, `PrototypeTrainer`, `LinearSvcTrainer`,
`LinearSvrTrainer`) with `C=1` or `alpha=1`, `n_neighbors=3`, and seed 0.
Rust calls `scm._core.fit` with those same parameters. Held-out rows are
scored with `Model.load` on the artifact `fit` returns. Linear decision
values are the loaded `coef` and `intercept`, which is what
`Model.predict` applies. kNN compares `predict_proba`. Prototype compares
squared distance to the centroids. `coef_max_abs` is the coefficient gap
for linear heads and the centroid gap for prototype. kNN has no
coefficient; that field is null and is not gated.

| family | task | max abs score | coef | label agreement | accuracy / macro-F1 | R2 / MAE |
| --- | --- | --- | --- | --- | --- | --- |
| logreg | classification | 1e-2 | 1e-2 | 1 | 0 | |
| ridge | classification | 1e-5 | 1e-5 | 1 | 0 | |
| ridge | regression | 1e-5 | 1e-5 | | | 1e-5 |
| knn | classification | 1e-8 | | 1 | 0 | |
| prototype | classification | 1e-5 | 1e-5 | 1 | 0 | |
| linear_svc | classification | 1e-5 | 1e-5 | 1 | 0 | |
| linear_svr | regression | 1e-5 | 1e-5 | | | 1e-5 |

`ridge` matches a closed form. `knn` and `prototype` store the training
rows or class means, so they agree to float32. The sklearn oracles for
`logreg`, `linear_svc`, and `linear_svr` use `tol=1e-10` and
`max_iter=1_000_000`. Those keys go only to sklearn. `scm._core.fit`
rejects them. A converged liblinear oracle matches the Rust linear SVM
trainers to about 1e-8, so `linear_svc` and `linear_svr` use 1e-5 on the
score, the coefficients, and (for `linear_svr`) R2 and MAE. Default
`LinearSVR` (`tol=1e-4`, `max_iter=1000`) hits that iteration cap and
warns; the tight settings converge and do not. `logreg` stays at 1e-2.
The Rust Newton solver stops at gradient tolerance 1e-4, and the gap
against the tight sklearn oracle is about 1.4e-3 on scores and 6e-4 on
coefficients. A miss still writes `parity.json` and `parity.md` and
exits 7. An extension without `fit` is `NOT_FOUND` (exit 4) and writes
nothing.
