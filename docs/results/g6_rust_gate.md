# G6 Rust sweep gate

The gate script came from an earlier Python implementation (not included).
It used a prebuilt Rust `scm` binary and the Python sweep dependencies,
including LightGBM 4.6.0 and `xgboost-cpu==3.4.1`. Its `--root` option pointed
to a frozen G6 directory produced by an earlier Python implementation
(not included) through the folds stage or later.

Both sweeps use the cached embeddings and the recorded five-fold `cv` split.
The script stages the matching encoder cache and writes both runs to a fresh
directory under `target/`. It sets `SCM_CACHE_DIR` to the staged cache for
`scm --json sweep <dataset> --split cv --preset app_baseline`. The run uses
local files and needs no network or credentials. For older caches, the
staged spec drops the legacy ONNX metadata while retaining the fingerprint.

The table reports CV accuracy and the tolerance for logreg, ridge, kNN,
prototype, rf, mlp, svc, lightgbm, and xgboost. The gate requires matching
trial IDs, families, and parameters, the same winning family, and
schema-valid Rust sweep artifacts.
Any failed check yields a nonzero exit.

The tolerance is 0.005 for each family except rf and mlp. LightGBM and
XGBoost are deterministic with the preset defaults. RF uses different
random streams for bootstrap rows and split features. MLP uses different
random streams to initialize its weights. For each of these families, the gate
repeats the Python trial with sweep seeds 1 through 5 on the same frozen folds.
Its tolerance is the larger of 0.005 and the range of CV accuracy across the
repeats and the baseline Python trial. The gate prints both ranges and
tolerances before comparing the Rust results.

On the frozen Oxford-IIIT Pet cache, the six Python rf runs ranged from
0.338587 to 0.387500, and the six Python MLP runs ranged from
0.148641 to 0.211685. The release gate passed with SVC winning in both
engines.

| Family | Python CV accuracy | Rust CV accuracy | Abs. diff | Tolerance | Best |
|---|---:|---:|---:|---:|---|
| logreg | 0.950543 | 0.950272 | 0.000272 | 0.005000 |  |
| ridge | 0.942663 | 0.942663 | 0.000000 | 0.005000 |  |
| knn | 0.930435 | 0.930435 | 0.000000 | 0.005000 |  |
| prototype | 0.924185 | 0.924185 | 0.000000 | 0.005000 |  |
| rf | 0.344293 | 0.335326 | 0.008967 | 0.048913 |  |
| mlp | 0.169022 | 0.201087 | 0.032065 | 0.063043 |  |
| svc | 0.964402 | 0.964402 | 0.000000 | 0.005000 | Python / Rust |
| lightgbm | 0.697554 | 0.694565 | 0.002989 | 0.005000 |  |
| xgboost | 0.783967 | 0.783967 | 0.000000 | 0.005000 |  |

## Frozen baseline gate

Run `cargo run -p scm-cli --example validate -- --g6-root /path/to/frozen/g6 --scm target/release/scm`.
This runs only the Rust sweep and compares five-fold CV accuracy against the
committed Python values and tolerances above. SVC must win. The gate skips when
the frozen cache is absent. The historical gate script from an earlier
Python implementation (not included) ran both engines and checked full artifact
schemas.
