# Frozen benchmark validation

Run `cargo run -p scm-cli --example validate` for the offline status table. Only
failures exit 1.

To run G10 locally, build `scm` and pass `--scm target/release/scm` plus one or more of
`--tabular-adult DATASET`, `--california-housing DATASET`, `--eurosat DATASET`,
or `--flowers102 DATASET`, after `--`. Use the same training pool and feature
protocol as the frozen Python result. Supply numeric features in `data.csv`,
target last. Image runs also need `--eurosat-embeddings MATRIX` or
`--flowers102-embeddings MATRIX` with row-aligned NPY or safetensors vectors.
G10 compares the best complete five-fold CV score with the frozen Python best.
The absolute delta limit is 0.01 for accuracy and 1% of the frozen RMSE for
regression.

Benchmarks without a frozen baseline, including reranking, are skipped. The Rust
`validate` example is the gate. See the [G6 instructions](../docs/results/g6_rust_gate.md).
