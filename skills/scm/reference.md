# SCM command reference

Use the Rust binary. Run `scm --help` or append `--help` to a command for its current flags. See [docs/cli.md](../../docs/cli.md) for flag-level details and [SKILL.md](SKILL.md) for the tabular workflow.

```text
scm train DATASET --out DIR
scm sweep DATASET --out DIR
scm dataset import SOURCE --out DIR
scm dataset split DATASET_DIR
scm dataset inspect DATASET_DIR
scm leaderboard SWEEP
scm evaluate MODEL DATA
scm export MODEL --out DIR
scm learning-curve MODEL DATASET
scm retrain MODEL DATASET_DIR
scm predict --model DIR FILE
scm predict --model DIR --embeddings MATRIX
scm predict --model DIR --left LEFT --right RIGHT
scm predict --model DIR --cache CACHE --keys FILE
scm embed DATASET --model-dir DIR --registry FILE
scm serve MODEL
scm init PATH
scm jobs list
scm jobs status JOB_ID
scm jobs cancel JOB_ID
scm encoders list --registry FILE
scm encoders pull NAME --registry FILE
scm models list
scm models show ID
scm models rm ID --yes
scm cache stats
scm cache prune --older-than 30d --dry-run
scm doctor
scm hub publish MODEL_DIR --repo NAMESPACE/NAME
scm hub pull REPO_ID --out DIR
```

- `scm serve` serves a saved model over local HTTP. `scm init` initializes a project directory.
- `scm jobs` manages background jobs started with the global detach flag.
- `scm encoders pull` prefetches encoder files. Registry entries can include encoders awaiting a Rust port.
- `scm embed` requires a build with the Cargo feature `ort` and a local directory with the ONNX model and tokenizer. Supply the encoder registry explicitly or use the default registry lookup.
- `scm predict --model DIR --cache DIR` scores vectors from an embedding cache using input items or keys.
- `scm hub` groups the Hugging Face model transfer commands.

```rust-commands
serve
init
dataset
embed
train
sweep
leaderboard
evaluate
models
learning-curve
retrain
predict
export
hub
jobs
doctor
encoders
cache
help
```

```rust-subcommands
dataset import
dataset split
dataset inspect
dataset help
models list
models show
models rm
models help
hub publish
hub pull
hub help
jobs list
jobs status
jobs cancel
jobs help
encoders list
encoders pull
encoders help
cache stats
cache prune
cache help
```
