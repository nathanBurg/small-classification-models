# Rust CLI

Build the Rust binary from the repository root:

```bash
cargo build --locked -p scm-cli
target/debug/scm --help
```

The examples use `scm` for the Rust binary at `target/debug/scm`.
The historical benchmark commands below come from an earlier Python implementation.
The Rust binary has no benchmark subcommand.

Tabular passthrough supports CSV and Parquet. Standalone `scm embed`
provides CPU text and DINOv2 image embedding with ONNX Runtime. The binary
includes the built-in encoder registry and can fetch pinned weights on first use.
Raw image training and sweeps, general raw-text training with MiniLM or E5,
audio/CLAP, and fusion encoding are planned. Raw image and audio prediction
without cached or supplied embeddings returns `NOT_IMPLEMENTED`.

## Command synopsis

Each line starts with a subcommand to pass to the Rust binary. Use
`target/debug/scm <command> --help` for command-specific options.
All commands that accept `--out` treat `./out/x` and `out/x` identically.

```text
serve MODEL                 Serve one saved model over local HTTP
init [PATH]                 Initialize a project
dataset import SOURCE       Import dataset files
dataset split DATASET_DIR   Write folds or a holdout
dataset inspect DATASET_DIR Inspect an imported dataset
embed DATASET               Cache text embeddings with ONNX Runtime
train DATASET               Import and train from a tabular source
sweep DATASET               Run an automated model sweep
leaderboard SWEEP           Rank trials from a sweep
evaluate MODEL DATA         Score labeled data
models list                 List registered models
models show ID              Show a registered model
models rm ID --yes          Remove a registered model
learning-curve MODEL DATASET  Measure accuracy by training count
retrain MODEL DATASET_DIR    Refit a saved classifier
predict --model MODEL INPUT...  Score text or tabular input
export MODEL --out OUT      Export a model bundle
hub publish MODEL_DIR --repo REPO  Publish privately by default
hub pull REPO_ID --out OUT   Pull a model bundle
jobs [list]                 List jobs
jobs status JOB_ID          Show job status
jobs cancel JOB_ID          Cancel a job
doctor                      Check local configuration
encoders list               List registry entries
encoders show NAME          Show one encoder and its file pins
encoders pull NAME          Fetch encoder files
encoders add SPEC           Resolve an hf: encoder into the user registry
cache stats                 Show cache statistics
cache prune                 Remove matching cache entries
help [COMMAND]              Show help
```

The Rust help also lists global `--json`, `--detach`, `--help` (`-h`),
and `--version` (`-V`). The [jobs section](#rust-jobs) lists the commands
that support detaching.

## Rust `scm predict` on raw tabular files

```text
scm --json predict --model DIR INPUT.csv INPUT.parquet
```

Use `--model DIR` with an artifact directory, a run containing `model/` or
`model-stub/`, or its `sweep/` directory. Rust reads CSV and flat Parquet for
a fitted `tabular-passthrough` encoder.
Prediction output is always JSON. [Multilabel](#multi-label-classification)
rows contain `input`, `labels` (possibly `[]`), and a `probabilities` object keyed by label. Classification rows contain `input`, `label`,
and `probabilities` when the model supplies them. For classification with
embedding matrices or cache entries, each row also includes a `scores` array.
Pass `--output FILE` to also write the output to a new file. Pass
`--embeddings FILE` for one matrix, or `--left FILE --right FILE` for a pair
model. Matrices use NumPy `.npy` (f32 or f64) or safetensors.
Help lists the global `--detach` flag, but prediction rejects it with exit 2.
When the manifest stores a met `decision_threshold`, labels use that
positive-class probability cut and the response still includes `probabilities`.
A model without the field, or one whose target was not met, keeps today's labels.

For a single-encoder text model, pass strings directly with
`scm predict --model DIR "first text" "second text"`. Each string produces one
row. See [Hub models](hub.md) for automatic encoder downloads. For a built-in
text encoder, predict fetches missing or mismatched pinned files into the same
local encoder cache as `scm encoders pull NAME`.

## Rust `scm predict --cache`

```text
scm predict --model DIR --cache [ROOT] (--keys FILE | INPUT...)
```

`ROOT` defaults to `SCM_CACHE_DIR` when that variable is non-empty, otherwise
`~/.cache/scm/embeddings`. `--cache` with no directory uses that default, and
so does `--cache ""`. A value immediately after `--cache` is the root.
Use `scm predict --model DIR --cache -- "first text" "second text"` to keep
all positional items with the default root. `~` and `~/` expand. `~user` is
left as a relative path.

`--keys FILE` is one hex `content_sha256` per line. `-` reads stdin. Blank
lines are skipped. Without `--keys`, each `INPUT` is hashed like Python
`content_sha256(modality, item)`. Modality is the manifest
`inference.input_modality`:

- `image` and `audio`: SHA-256 of the file bytes
- `text`: SHA-256 of the UTF-8 NFC text
- `tabular`: SHA-256 of JCS (RFC 8785) of the JSON object
- a text `INPUT` is the literal string, not a path
- an image or audio `INPUT` is one file, and a directory is rejected

The command calls `get_many` and scores only those keys, in request order.
Vectors stored for other keys, including another dataset under the same
encoder fingerprint, are not scored. Each row has the usual `input` and
`label` (plus `scores`, `value`, or `probabilities` when that task already
emits them) and `content_sha256`. For `--keys`, `input` is the hash. For
`INPUT`, `input` is the item.

A missing key is exit 5 (`INVALID_INPUT`). Human stderr is `scm: cache miss`
and then every missing key, one per line. `--json` puts that same text in
`error.message`.

### Segmentation masks

```sh
scm predict --model run/model --cache ./cache --out masks
```

For a segmentation sweep, this scores the embedded images from the model's
dataset version. `--pixel-features filters` trains on a fixed per-pixel filter
bank instead; the default is `patch`. See [Thin structures](segmentation.md#thin-structures).
Predict for a filters model takes image files and does not need `--cache`.
A `filters+dinov2` model needs both the image files and their cached grids.
For example, run `scm predict --model run/model --cache ./cache --out masks image.png`.
After an `auto` sweep, check `pixel_features` in `run/sweep/sweep.json` for the winning mode.
To select images for a patch model, pass `--keys FILE` or append image paths.
The mask ID is the dataset item ID, the requested hash, or the file stem,
respectively. Patch images must already be cached. For caches without original
dimensions, pass image paths or rerun `scm embed` to record the dimensions.

`--out` must be a new or empty directory, and the path itself must not be a
symlink. After stripping a leading `./`, SCM rejects any remaining `.` or
`..` path component with exit 5 (`INVALID_INPUT`) before touching the filesystem.
For example, `--out new/../occupied` does not reach `occupied`. Absolute paths
are allowed. Symlinks in ancestor directories are allowed, as in normal Unix
behavior (macOS `/tmp` is a symlink), so `--out lnk/masks` writes into the
symlink target. The path rules, duplicate ids, and every input are checked
before any file is written, so a rejected run leaves nothing behind. Each
`<out>/masks/<id>.png` is an original-size 8-bit grayscale mask with the
original class indices. `<out>/predictions.json` contains the model's
`class_map` and one entry in `rows` per image with `id`, `width`, `height`,
relative `mask` path (`masks/<id>.png`), and `class_fractions` by index.
Mask paths are compared case-insensitively: ids that differ only by case, or
where one mask path is a directory of another, are rejected. Output is staged
in a temporary sibling directory and moved into `--out` only when complete, so
a failure never leaves partial output.

## Rust `scm embed`

```text
scm embed DATASET [--encoder NAME] [--model-dir DIR] [--cache [ROOT]] [--batch-size N] [--threads N] [--device auto|cpu] [--registry FILE] [--json] [--detach]
```

Embed reads `dataset.json` and `items.parquet` and
writes to the embedding cache. The encoder defaults to `minilm-l6`, the
batch size defaults to 32, and `--device auto` (the default) uses CPU.
`--threads N` sets ONNX intra-op threads for bulk text embedding. `N` must
be an integer of at least 1. When the flag is omitted, the count is the
number of available CPUs. Image embedding stays on one intra-op thread.
Pending text rows are sorted by token length before batching, then each
cache key is written with its own vector in dataset order.
JSON `data` may include `items_per_second` (dataset rows divided by the
embed pass). Existing fields are unchanged.
For a built-in encoder, `scm embed ./images --encoder dinov2-small` needs
neither `--registry` nor `--model-dir`. It verifies the pinned files in
`~/.cache/scm/encoders/dinov2-small` (or `$SCM_ENCODERS_DIR/dinov2-small`)
and downloads missing or mismatched files. Use `--model-dir DIR` to load local
weights directly, or prefetch the default cache with `scm encoders pull dinov2-small`.
`--encoder hf:<repo_id>` or `--encoder hf:<repo_id>@<revision>` resolves a
sentence-transformers text encoder or an image encoder on first use and
writes the pinned entry to `$SCM_HOME/encoders.json`. With an `hf:` reference,
omit `--model-dir` to use the downloaded files in the encoder cache.

```text
scm dataset import ./photos --out ./images
scm embed ./images --encoder hf:<owner>/<vision-repo>
```

Exit 6: no `ort` feature, a non-CPU device, an unsupported encoder, text pairs,
or a dataset whose modalities do not match the encoder. Exit 4: missing dataset, model directory, or registry.
Exit 5: bad `items.parquet`, bad `content_sha256`, or an invalid Hub export. Exit 7
(`TRAIN_FAILED`): encoder load, a batch, cache I/O, or `spec.json`.

`items.parquet` has `item_id`, `content_sha256` (SHA-256 of UTF-8 NFC), the
text column, and `label`. A local text model directory contains the ONNX model and `tokenizer.json`.
For images, use paths relative to `source.uri` and hash the raw file bytes.
`--cache` matches `scm predict --cache`. Stdout `data` uses absolute `dataset_dir` and
`cache_root`, plus `modality` (`text` or `image`), `task` from `dataset.json`, and
`task_auto` (`false`).

## Rust `scm dataset`

```text
scm dataset import SRC [--out DIR] [--task auto|classification|multilabel|regression|similarity|quality-scoring] [--json]
scm dataset inspect DIR [--json]
scm dataset split DIR [--strategy kfold|stratified|group|stratified_group|holdout]
                      [--folds N] [--seed N] [--test-fraction FRACTION] [--json]
```

`split` defaults to `kfold` (Python manifest strategy `random`). `--folds`
(alias `--k`) defaults to 5 and supplies Python's `k`. `--seed` defaults to
42 and accepts the same unsigned 32-bit range as Python. Group strategies
keep each `group_id` in one fold. Stratified strategies use `label`.
Rust uses a seeded shuffle with different membership than sklearn.

Excluded rows are omitted. Preassigned `test` rows go in the holdout and
stay outside the CV pool. Preassigned `val` rows count as `train` in the
holdout, as in Python. Standalone `holdout` uses the `split` column when
present, otherwise it generates a random test set using `--test-fraction`
(default `0.2`). The shared holdout format stores two roles, `train` and `test`.

The split directory contains `splits.json` bound to the version in
`dataset.json`, plus `cv.parquet`, `holdout.parquet`, or both. Rerunning
replaces the previous SCM split files. A split directory containing custom
files is rejected. JSON output and `dataset inspect`
include the manifest's `splits` map. A missing directory is exit 4
(`NOT_FOUND`), and invalid data or split parameters are exit 5 (`INVALID_INPUT`).
When present, stored `split` values must be `train`, `val`, or `test` and
stored `weight` values must be finite and greater than zero.

`import` writes `dataset.json`, `items.parquet`, and an empty `excluded.txt`
from a class folder or a CSV, JSONL, or Parquet file. `--out` defaults to `./scm-dataset`. The
directory is staged beside the destination and renamed into place. A missing
`SRC` is exit 4 (`NOT_FOUND`). CSV and Parquet support tabular import. Parquet
also supports fusion when the table contains two or more modality columns. `--task auto` infers
regression when every label is a finite number and at least one is
fractional; otherwise classification. Integer-only numeric labels stay
classification. CSV and mapped imports warn about integer-only numeric labels.
Unsupported file and column types are exit 5 (`INVALID_INPUT`). A bad task or a source this importer rejects is exit 5.
A non-empty `--out` is exit 5 and the hint is `Pass a new --out directory`.

JSONL and Parquet support `--label-column NAME` (default `label`), `--id-column NAME`
(default `id` when present, otherwise the row index), `--group-column NAME`,
`--split-column NAME` (`train`, `val`, or `test`), and `--weight-column NAME`.
Repeat `--modality MODALITY=COLUMN` to map content columns. When omitted,
exactly one of `audio`, `image`, `tabular`, or `text` must be present.
Image and audio paths are relative to the source file's directory. Unmapped
columns are stored in `meta` and take precedence over keys in a `meta`
object column. Parquet uses these mappings when any mapping flag is passed.
With `--split-column`, import rejects identical `content_sha256` values across roles
(exit 5, `INVALID_INPUT`). For text, including mapped text in multimodal rows,
it also rejects equal nonempty text after folding case, stripping Unicode
punctuation, and collapsing whitespace. For texts with at least 32 distinct
five-character substrings, import checks up to 256 candidates per row in each
compared role and rejects pairs with Jaccard similarity of at least 0.85. This limit can
miss similar pairs in highly repetitive datasets. These checks compare different
roles only. Image, audio, and tabular inputs use the exact whole-item hash.
Plain tabular CSV and unmapped Parquet inputs have no split role column.

For classification and multilabel datasets, `dataset inspect` lists all
labels, including those seen only in `test` rows. If `--split-column` identifies
any test-only labels, inspect warns that the trained model excludes them and
shows `train_labels` (the sorted labels from `train` and `val` rows). In this
case `--json` includes both `train_labels` and `test_only_labels` in `data`.

The Rust importer rejects `--task similarity` for CSV, JSONL, and Parquet.
Parquet columns can contain UTF-8 strings, integers, floats, booleans, and nulls.
Multilabel targets can also contain lists of UTF-8 strings.
Default tabular import stores typed feature values and converts non-finite
float features to null. Inspect requires a single modality for JSONL and
Parquet datasets, matching Python.

Class folders are classification. Image suffixes win over text and audio.
A text and audio mix is exit 5. Dotfiles and root files are skipped. Image imports
warn about root-level image files and follow symlinks within the source root,
skip links to ancestor directories, and reject directory aliases and links
to content outside the root. Text and audio imports refuse symlinks throughout
the tree. Folder IDs and labels use Unicode NFC, as do text cells and audio
paths. Image cells keep the on-disk path. Images and audio are hashed as file
bytes. `--json` import `data` matches
Python (`command` `dataset.import`, `source_dir` as passed, absolute
`dataset_dir`, `name`, `modality`, `n_rows`, `task`, `task_auto`, `target`,
`primary_metric`).

`inspect` reads that layout. `--json` `data` is `dataset.inspect` plus
`labels` and `splits` (`null` when `splits/splits.json` is absent).
`task_auto` is true. Human output is the Python table (`modality`,
`rows`, `task`, `task_auto`, `target`, `labels`, `splits`). A missing
directory is exit 4. A bad `dataset.json` or `items.parquet` is exit 5.
Python and Rust use the same `items.parquet` layout. CSV feature cells
contain compact JSON text. The items schema requires string IDs, hashes, and
modality columns, with a separate hash per modality for multimodal datasets.
Labels are doubles for regression, quality scoring, relevance scoring, and
similarity, and strings for other tasks. Optional `group_id`, `split`, and
`meta` columns are strings, and optional `weight` is a double. Additional
columns are allowed only as string aliases whose values match `group_id`.
For a legacy dataset with only `items.json`, inspect and embed return exit 5
with the hint `Re-run scm dataset import`.

## Rust `scm encoders list`

```text
scm encoders list [--modality MODALITY] [--json] [--registry FILE]
scm encoders show NAME [--json] [--registry FILE]
```

For `list`, human output is
`name`, `modality`, `dim`. An unknown modality is exit 5 (`INVALID_INPUT`).
`show` prints the full registry entry, including ONNX file pins when available.

Registry lookup uses `--registry FILE` first, then a nonempty `SCM_ENCODERS_JSON`.
A missing explicit file is an error. With neither override, SCM searches the current
directory and its ancestors for `contracts/encoders.json` or `encoders/registry.json`,
then falls back to the built-in copy. It also includes entries from
`$SCM_HOME/encoders.json` whose names are absent from the default registry.
Listing and showing encoders work without the `ort` feature.

## Rust `scm encoders pull`

```text
scm encoders pull NAME [--out DIR] [--registry FILE] [--json]
```

Looks the name up in the same registry as `scm encoders list`. An unknown
name is exit 5 (`INVALID_INPUT`). `scm/` model ids (`tabular-passthrough`,
`fusion`) write nothing and set `downloaded` false. Text rows copy
`tokenizer.json` from `model_id` at `revision`. A row with ONNX pins instead fetches every
`onnx.files` path from `onnx.repo` at the pinned `onnx.revision`. Pull
checks each byte count and SHA-256 before publishing the files. A mismatch
returns exit 5 and preserves existing files. Hub requests send a bearer
token only when `HF_TOKEN` is nonblank. A gated row requires that variable.
Hub and encoder requests send tokens over plain HTTP only to loopback hosts
(`localhost`, `127.0.0.1`, or `[::1]`).
`--json` `data`
is `command` (`encoders.pull`), `name`, `model_id`, `revision`, `dest`
(absolute), `downloaded`, and `files`. Human output is `encoder`, `dest`,
and `files` (the count).

`SCM_ENCODER_SRC` copies those filenames from a local directory and does
not contact the Hub. Without that directory the command fetches the same
files from the Hub. A missing file in `SCM_ENCODER_SRC` is exit 5
(`INVALID_INPUT`). `scm encoders add` uses the same copy-or-fetch rule for
the files it pins.

## Rust `scm encoders add`

```text
scm encoders add hf:<repo_id>[@revision] [--registry FILE] [--json]
```

Resolves a Hugging Face encoder into the user registry
(`--registry`, or `$SCM_HOME/encoders.json`). Each entry pins the commit,
file hashes and ONNX input and output names. Sentence-transformers text
entries use mean or CLS pooling and L2 normalization when a Normalize module
is present. For the sequence length, SCM checks `sentence_bert_config.json`
(`max_seq_length`) first, then `tokenizer_config.json` (`model_max_length`),
then `config.json` (`max_position_embeddings`). It uses the first whole
number from 1 through 1,000,000 and defaults to 512 tokens if none qualifies.

For ViT, DINOv2, DINOv3 ViT, SigLIP and SigLIP2, SCM reads `config.json`
and `preprocessor_config.json`. Multimodal models can supply dimensions and
image size in `vision_config`, with top-level values filling missing fields.
SCM applies the configured resize, center crop and RGB normalization.
A fixed square size resizes the entire image.
`shortest_edge` preserves the aspect ratio. By default SCM uses
`pooler_output` or `image_embeds` when available. With only
`last_hidden_state`, it takes CLS for ViT and DINO or averages the patches
for SigLIP. Explicit mean pooling skips CLS and register tokens.

SCM caches matching external weights such as `model.onnx_data` and
`model.onnx_data_0` beside the selected text or image graph. Each file has
its own SHA-256 and size pin. Re-run `encoders add` to record external weights
for a previously registered graph.

Use an ONNX vision tower with one float32 NCHW pixel input.
SCM prefers `vision_model.onnx` or `vision_encoder.onnx` over `model.onnx`
in `onnx/` or the repo root. A single image graph can also use a custom path.
Unknown image architectures and multi-input graphs are rejected. A repo
without ONNX exits with code 5 (`INVALID_INPUT`) and includes
`optimum-cli export onnx --model <repo_id>`. `--json` `data` is `command`
(`encoders.add`), `name`, `model_id`, `revision`, `fingerprint`, `dim`,
`unchanged`, and absolute `registry`. A second run with the same commit and
file pins reuses the registry entry. `scm encoders list` includes the entry unless `--registry`
or `SCM_ENCODERS_JSON` selects a file explicitly.

## Rust init

```text
scm init [PATH] [--json]
```

The Rust binary's init subcommand creates `PATH` (default `.`) and writes
`scm.yaml` (`schema_version`, `runtime: auto`, `project`). A second run,
or an existing `scm.yaml`, is exit 5 (`INVALID_INPUT`) and the message
contains `already initialized`. A file path is exit 5. `--json` `data` is
`command` (`init`), absolute `path`, `project`, and absolute `config`.
Human output is `project`, `path`, and `config`.

## Rust `scm doctor`

```text
scm doctor [--registry FILE] [--json]
```

Exits 0. `--json` `data` is `command` (`doctor`), `scm`, `implementation`
(`rust`), `ort` (whether that feature was compiled in), `cache_dir`,
`cache_writable`, `os`, `arch`, and `tokens`. `cache_dir` matches
`scm predict --cache` (`SCM_CACHE_DIR` or `~/.cache/scm/embeddings`).
`cache_writable` is a probe file; failure is still exit 0. `tokens` names
`HF_TOKEN` and `HUGGING_FACE_HUB_TOKEN` as `present` or `absent` (blank is
absent). Values are never printed. Rust omits Python's `python`, `torch`, and `extras` fields.
`ort_runtime` reports `available` and a `reason` (null on success, `not compiled` or `initialization failed` otherwise).
`encoders` maps registry names to true when all pinned files match their sizes, false when a check fails, and null when there are no pins.
It uses the same registry lookup as `encoders list` and the default `encoders pull` directory, including `SCM_ENCODERS_DIR`.
An unavailable or invalid registry gives an empty `encoders` object.

## Rust `scm cache`

```text
scm cache stats [--json]
scm cache prune [--older-than DUR] [--max-size SIZE] [--encoder NAME]
    [--fingerprint HEX] [--yes] [--dry-run] [--json]
```

Rust `scm cache stats` and `scm cache prune` match Python's flags, exit
codes, and `--json` shapes. The cache root is `SCM_CACHE_DIR` or
`~/.cache/scm/embeddings`. An empty `HOME` is unset, so the default root
is `/.cache/scm/embeddings`.

## Rust hub publish and pull

```text
scm hub publish MODEL_DIR --repo NAMESPACE/NAME [--private | --public] [--leaderboard SWEEP.json] [--benchmark FILE] [--dry-run] [--json]
scm hub pull REPO_ID --out DIR [--revision REV] [--json]
```

Publish requires a token and defaults to private. Pass `--public` for a
public repo. Existing visibility must match. Safetensors use Git LFS.
`--dry-run` previews files and the [card](hub.md) offline. A local
`README.md` takes precedence. Otherwise `--benchmark FILE` generates a benchmark card, or
`benchmark.json`, `repro.json`, and `results.json` are searched in order in
the model directory and then its parent. A missing explicit file is
`NOT_FOUND`. Invalid benchmark JSON is `INVALID_INPUT`.

Pull works anonymously for public repos. Set `HF_TOKEN` for private or gated repos.
Rust pull downloads `manifest.json`, `features.safetensors`,
`head.safetensors`, `scm-cli.json`, and `README.md` into `--out` and checks
the directory with `Model.load`. A listed path that is absolute or contains
`..` is refused before a file is written, including a path on a later tree
page. `--out` must be a new or empty directory and must not be a symlink. A
missing repo is exit 4 (`NOT_FOUND`). A bad repo id, revision, or artifact
is exit 5 (`INVALID_INPUT`). `--json` data is `command` (`hub.pull`),
`repo_id`, `revision` (null when omitted), `model_dir`, and `artifact_id`.
Human output shows `repo`, `artifact_id`, and the model path. One redirect is
followed when the target is the Hub endpoint or a `huggingface.co` / `hf.co`
host. A Git LFS pointer is replaced by the batch download. The token is a
header and is never printed. Tests use mock Hub responses.

## Rust jobs

```text
scm jobs [list] [--json]
jobs status JOB_ID [--json]
jobs cancel JOB_ID [--json]
```

On Linux, `scm train DATA.csv [--detach] [--json]` can launch a background job.
Rust sweep, embed, evaluate, retrain and learning-curve also accept `--detach`.
It returns `command`, `job_id` and `state: "running"` or prints `job ID started`.
Python has neither CLI jobs nor `--detach`.

JSON files under `$SCM_HOME/jobs` (`SCM_HOME`, or `~/.scm/jobs`). `list` prints
id, command, state, and started. `status` prints one record. Detached jobs log to
`ID.out` and `ID.err` and record UTC start time, PID and PID start time.
State is running, succeeded, failed or cancelled. Status includes available
`progress` (stage, done, total, message), `result` (command data), or `error`
(code, message, optional hint and details).
Job records and completed `.err` logs are redacted like CLI output.
Cancel checks the Linux process start time before sending SIGTERM. The worker
records cancellation at its next checkpoint.

## Progress and interrupts

With `--json`, both CLIs automatically emit [progress JSONL](../contracts/cli/progress.json)
on stderr with `event`, `job_id`, `stage`, `done`, `total`, UTC `timestamp` and
optional `message`. Human output is `stage: done/total message` on a stderr TTY.
Rust emits embedding events for train, embed and raw evaluate, and trial events
for train and sweep. Python sweep also emits embedding events.
Interrupts exit 130 at Rust checkpoints (SIGINT/SIGTERM on Unix, Ctrl-C/Ctrl-Break
on Windows) or on Python KeyboardInterrupt.

## Rust `scm train`

```text
scm train DATASET [--preset NAME] [--out DIR] [--folds N] [--seed N]
    [--batch-size N] [--device NAME] [--modality NAME] [--task TASK]
    [--time-budget DUR] [--max-trials N] [--max-threads N] [--max-memory SIZE] [--deep-mlp]
    [--threshold-target fpr<=NUMBER|precision>=NUMBER] [--json] [--detach]
```

Pass a labeled CSV or Parquet file, such as `data.csv`. Train imports the
file under `--out/dataset`, fits tabular passthrough and a head, and writes
the model under `--out/model`. For an already imported dataset or a directory
of precomputed features in `data.csv`, see [sweep](#rust-scm-sweep).
`--out` defaults to `sweeps/<preset>`.

Train shares the [row-count guard and family grids](#rust-scm-sweep) of the
`app_baseline` preset with sweep. Defaults are 5 folds,
seed 42, batch size 16, device `auto`, and task `auto`. The task parser
accepts `auto`, `classification`, `multilabel`, `regression`, `similarity`, and
`quality-scoring`. Similarity reaches the unimplemented text-pair
encoding path. Anomaly detection is rejected during task validation.
Help lists `--stub-encoder`, which tabular training rejects.
The resume fingerprint includes the resolved family grid. To retrain a
pre-guard run with fewer than 50 training rows, use a fresh `--out` directory.

### Multi-label classification

Use `--task multilabel` explicitly. CSV, JSONL and Parquet imports accept a
pipe-delimited string such as `bug|urgent` in `label` (or the mapped label column).
JSONL also accepts arrays such as `["bug", "urgent"]`, and Parquet accepts
`LIST` columns of UTF-8 strings. Each element must be a nonblank string
without `|`. An empty list (`[]`) or blank string means no active labels.
Nulls, control characters and empty components such as `a||b` are invalid.
SCM trims each name, normalizes it to Unicode NFC, removes duplicates and
stores the names in sorted order.

```csv
x,y,label
-2,-2,
-2,2,b
2,-2,a
2,2,a|b
```

```sh
scm train train.csv --task multilabel --folds 2 --out run
scm predict --model run/model test.csv
scm evaluate run test.csv --json
```

Use finite numeric features for raw tabular training. SCM fits standardization
on each training fold. For frozen vectors, use `scm sweep` with a target-last
`data.csv`, or import a dataset and pass `--embeddings` in non-excluded item
order. A target-last `data.csv` has no split role column. Keep its test rows
in a separate dataset. Mapped JSONL and Parquet imports can use
`--split-column` to supply explicit `train`, `val` and optional `test` roles.
Sweep then fits and refits only on `train` and selects thresholds on `val`.
For train/test roles without `val`, first run `scm dataset split DIR --strategy kfold`.
Sweep honors recorded CV and excludes test rows from fitting and selection.

Each trial fits one binary logistic head per training label over the same
features, with a shared `C` of 1, 0.1 or 10. A single-outcome fold predicts
that outcome constantly. At least one training label is required. Validation
and evaluation labels must belong to the training vocabulary. By default,
each threshold maximizes its label's F1 over positive validation probabilities
capped at 0.99, pooling out-of-fold predictions for CV. Ties favor the larger
cut. The fallback is 0.5 when no positive F1 is attainable. CV refits use
the full training pool.

Both `scm train` and `scm sweep` accept `--threshold-target`. For example,
`--threshold-target 'precision>=0.9'` selects a separate threshold for each
label to achieve at least 90% precision on validation predictions. If no
threshold meets the target for a label, SCM uses 0.5 for that label and
keeps the chosen thresholds for the others. SCM warns and lists the affected
labels in `sweep/sweep.json` under `unmet_labels` and in the `--json` result
under `data.unmet_labels`. Both lists describe the winning trial and are
omitted when no label needs this fallback. Use a fresh `--out` directory
when changing the multilabel target on a training run.

Trials store `label_thresholds` and mean fold metrics. In the winning manifest,
`task.classes` orders the linear coefficient rows, intercepts and
`head.params.thresholds`. Each label is active when its independent sigmoid
probability meets or exceeds its threshold. `metrics.val` includes
`micro_f1` (default ranking), `macro_f1`, `subset_accuracy` (exact set match),
and `precision/NAME`, `recall/NAME` and `f1/NAME`. Undefined ratios count as zero.
`evaluate --json` uses the saved cuts and reports aggregate `metrics`,
`per_label` scores with support, and the same `rows` format as prediction.

## Rust `scm sweep`

```text
scm sweep DATASET_DIR [--preset NAME] [--out DIR] [--folds N] [--detach]
    [--task auto|classification|multilabel|regression|quality-scoring|anomaly-detection|
            similarity] [--seed N] [--batch-size N]
    [--device NAME] [--modality tabular|text|image|audio|fusion] [--time-budget DUR]
    [--max-trials N] [--max-minutes N] [--max-threads N] [--max-memory SIZE]
    [--optimize-for OBJECTIVE] [--threshold-target fpr<=NUMBER|precision>=NUMBER]
    [--embeddings FILE] [--right-embeddings FILE] [--split NAME] [--feature-ops JSON]
    [--pixel-features patch|filters|filters+dinov2|auto] [--deep-mlp] [--json]
```

For segmentation, `patch` is the default. `filters+dinov2` appends bilinearly
upsampled DINOv2 embeddings to the 14 filter channels. `auto` compares all
three [feature sets](segmentation.md#choosing-features) using held-out images.
Both options require a DINOv2 segmentation cache and the source images and masks.

`DATASET_DIR` holds `data.csv` (the last column is the target) or an
imported dataset (`items.parquet`). `--task auto` is regression when every
target is finite and at least one is fractional, and classification otherwise,
including integer labels. The default and only preset, `app_baseline`, uses
grid search. With **fewer than 50 training rows**, classification tries only
`logreg`, `ridge`, `knn`, `prototype`, and `svc`. Regression, similarity,
quality scoring, and anomaly detection try only `ridge`. The count excludes
held-out rows. With few labels, a tree or MLP can win cross-validation by
chance and score poorly on unseen data. Multi-label always uses `logreg`.
Explicit family lists in Rust sweep configurations take precedence over the preset.

At **50 or more training rows**, classification tries `logreg`, `ridge`, `knn`, `prototype`, `rf`,
`mlp`, `svc`, `lightgbm`, and `xgboost` in that order. The preset uses the Python SVC point
(`C=10`, `probability=true`). If any two classes
together exceed 7,240 training rows in a fold or the final refit, the sweep
records SVC as `pruned` before fitting and logs the 200 MiB kernel-cache limit.
SVC uses Platt scaling for probability metrics and exports calibrated probabilities for
`scm predict`. Ridge and `linear_svc` classification heads export the same
binary sigmoid or multiclass softmax of their decision scores. kNN probability
metrics use neighbor vote fractions, and prototype metrics use a softmax of the
class scores. Regression, similarity,
quality scoring, and anomaly detection try `ridge`, `rf`, `mlp`, `lightgbm`, and
`xgboost`. The Rust kNN trainer supports classification.
LightGBM uses four boosting rounds, up to four leaves per tree, and at least
one sample per leaf. XGBoost uses four boosting rounds and a maximum tree
depth of three.
MLP uses four ReLU units per hidden layer and 20 full-batch training epochs at learning
rate 0.2. From 50 through 1,999 training rows the preset uses one hidden layer.
At 2,000 or more training rows, it tries depths 1, 2, and 3. Pass `--deep-mlp`
to `train` or `sweep` to try all three depths whenever the preset includes MLP.
As in Python's sweep, a classification training fold with only one class fails the trial with `single-class training
fold`; the sweep records it as failed and continues with the other trials.
MLP, LightGBM, and XGBoost winners export probabilities for classification
and scalar scores for regression.
An unknown preset is exit 5 (`INVALID_INPUT`) with
`unknown sweep preset 'NAME'; expected one of app_baseline`.

Folds come from `scm-sweep` (`stratified`, or `kfold`
for regression). The primary metric is classification `accuracy` and
regression `rmse`. `--max-threads` (1 to 1024) sets `OMP_NUM_THREADS`,
`OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `NUMEXPR_NUM_THREADS`, and
`VECLIB_MAXIMUM_THREADS` during the fit. `--max-memory` sets training memory
estimate caps for RF, MLP, LightGBM, and XGBoost during folds and refits,
and caps process virtual address space on supported platforms. These trainers default to 1 GiB.
The MLP estimate covers input copies, activations, residuals, and weights.
`--out` defaults to `./scm-models` and `--time-budget` defaults to `5m`.
`--max-minutes` stops launching trials after the given number of minutes.
`--optimize-for` takes an objective preset or a JSON mapping of signed weights.
Presets are `accuracy`, `latency`, `size`, `resources`, `balanced`, `log_loss`,
`roc_auc`, and `ece`. A preset applies the metric direction from the registry:
`log_loss` and `ece` are minimized (weight `-1`) and `roc_auc` is maximized
(weight `1`). Omitting the flag still ranks classification by accuracy.
A JSON object keeps the signs you write. A positive weight ranks larger values
first, so minimizing log loss in JSON is `{"log_loss": -1}`.
For binary classification and multilabel tasks, `scm sweep` and `scm train`
accept `--threshold-target 'fpr<=0.02'` or `--threshold-target 'precision>=0.9'`.
Quote the target in the shell. The number must be finite and between 0 and 1
inclusive. Invalid targets and use with multiclass classification, regression,
or segmentation exit with code 5 (`INVALID_INPUT`).

A prediction is positive at `p >= t`. Among cuts that meet the target, SCM
prefers higher recall, then lower false-positive rate, then higher precision,
then the higher threshold. Undefined precision cannot satisfy a precision
target.

For binary classification, SCM uses the winning trial's out-of-fold
probabilities for the second class (`params.classes[1]`) without an extra
holdout. The `decision_threshold` object in `sweep.json` and
`head.decision_threshold` in the model manifest record the chosen cut,
precision, recall, and false-positive rate. If no cut qualifies, they record
`met: false` and a `note`. In that case `scm predict` keeps the model's usual
decision rule. It still returns probabilities when applying a chosen cut.

For multilabel tasks, each trial applies the target independently to each
label's pooled validation probabilities. The winning cuts are saved in
`head.params.thresholds` in `task.classes` order. Only labels that cannot
meet the target fall back to 0.5. SCM names them in a warning, in
`sweep.json` under `unmet_labels`, and in the `--json` result under
`data.unmet_labels`. Each trial in `trials.jsonl` also records its own
`unmet_labels` when it uses this fallback.

By default the best trial is refit on every row
and written as a §7.4 artifact in `model_dir` (`manifest.json`,
`features.safetensors`, `head.safetensors`). `best.json` is not written;
`manifest.sweep` holds the trial id and `head.family` the family. The
encoder name stays `precomputed` for `data.csv` and `--embeddings`, with a
content-hash fingerprint. A cached `scm embed` run records that encoder's
name and fingerprint. Without `data.csv`, vectors come from the
embeddings cache (`SCM_CACHE_DIR`, otherwise `~/.cache/scm/embeddings`) when
one encoder fingerprint contains every item `content_sha256`, in `item_id`
order. A matching cache must contain its encoder's `spec.json` or the sweep
returns `INVALID_INPUT`. `--embeddings FILE` is an `.npy` or safetensors matrix aligned with
`data.csv` rows or with `items.parquet`. A raw modality with neither a cache nor
`--embeddings` is exit 6 (`NOT_IMPLEMENTED`); run `scm embed` first. `--json`
is one `output.json` document with the Python train data keys (`source_dir`
as passed; `dataset_dir`, `sweep_dir`, `sweep_json`, and `model_dir`
absolute). Progress is `progress.json` NDJSON on stderr. Human stdout is the
leaderboard table, then `sweep.json: <path>` and `model: <path>`.

Quality scoring uses numeric labels and RMSE. Anomaly detection uses numeric
labels (positive values indicate anomalies), stratified folds, and AUROC.
This sweep path was verified with a numeric-label `data.csv`.
Similarity uses Spearman correlation. Supply left and right matrices using
`--embeddings` and `--right-embeddings`, or use cached side hashes from a
similarity dataset. The preset has no families for reranking and relevance
scoring, which return exit 5 (`INVALID_INPUT`).

Pass `--split cv` to use the fold assignments written by `scm dataset split`.
The named entry in `splits/splits.json` supplies the fold count and membership.
This mode uses cached embeddings or `--embeddings` in non-excluded
`items.parquet` order. With a holdout, the best trial is refit on the
holdout training rows. Each trial also scores the holdout test rows and records
`holdout_metrics` in `trials.jsonl`.

The preset defaults to L2 normalization for non-tabular, non-fusion inputs.
Override the preset with an ordered feature chain using
`--feature-ops '[{"op":"zscore"},{"op":"pca","n_components":4,"whiten":true}]'`.
Each trial uses the chain under `config.features.ops`. Supported ops are
`l2_normalize` (alias `l2`), `zscore`, `select`, and `pca`.
Each fold fits on its training rows. The output model stores the fitted
chain from the final refit and applies it during prediction.

## Rust `scm evaluate`

```text
scm evaluate MODEL DATA [--max-threads N] [--latency]
    [--model-dir DIR] [--cache [DIR]] [--registry FILE] [--json] [--detach]
```

`MODEL` is a directory with `manifest.json`, a directory that contains
`model/` or `model-stub/` (the first wins), or a sweep directory
(`sweep.json`) whose parent contains that model. A missing path is exit 4
(`Model not found: ...`, hint `Pass a directory that contains
manifest.json`). A path that exists and is not a directory is exit 5
(`Model is not a directory`). Any other directory is exit 4 with the same
hint.

`DATA` accepts an embeddings directory with `data.csv` (target last), or,
with fitted tabular state, a labeled CSV/Parquet file (`label` column) or
an imported dataset (`dataset.json` and `items.parquet` with `features`).
Parquet supports Snappy, LZ4 (raw and Hadoop), Brotli, and gzip; Zstandard is not
enabled in Rust yet (its C build breaks the Windows cross-check).
For tabular data, Rust uses the saved transform and fresh-cache counts. Python refits on
`DATA`, which can change scores, and reports actual cache writes and skips.
Models without a fitted tabular encoder also accept the embeddings file `data.csv` directly.

For an imported image, text, audio, or multimodal dataset, evaluate reads
vectors from the embedding cache using the model's encoder fingerprint and
each item's `content_sha256`. It scores rows in dataset order, omitting IDs
in `excluded.txt`. The dataset task and vector width must match the model.
Metrics match evaluation on the same vectors in `data.csv`. Cache hits count
toward `n_skipped` because they need no encoding.

`--cache DIR` selects the cache root. The default is `SCM_CACHE_DIR` or
`~/.cache/scm/embeddings`. For fused vectors, evaluate also recognizes a
single matching fingerprint in a fit-specific subdirectory.

For an imported text dataset, a text model encodes missing rows live into the
selected cache root. For these rows and for text `--latency`, evaluate uses the
registry and verified encoder cache described under `scm embed`. An explicit
`--model-dir` supplies local weights and prefers the cached `spec.json`.

For other imported non-tabular datasets (image, audio, fusion), an explicit
`--cache DIR` (or bare `--cache` for the default root) requires a hit for
every included item and returns exit 5 (`INVALID_INPUT`) if the fingerprint
or an item is missing. With `--cache` omitted, a miss returns exit 6
(`NOT_IMPLEMENTED`) with a hint to run `scm embed` first or pass `--cache DIR`.

Classification uses `scm-eval`. `metrics` includes `accuracy` and
`macro_f1`. `per_class` maps each label to `precision`, `recall`, `f1`, and
`support`. `confusion_matrix` has `labels`, `counts`, `normalized_true`,
`normalized_pred`, and `normalized_all`. A label outside the model is exit
5 (`labels not in the model: ...`, hint `Pass data whose labels are a
subset of the model`). Regression reports the `scm-eval` regression map,
including `rmse` and `mae`, and omits `per_class` and `confusion_matrix`.
Multilabel reports `metrics`, `per_label`, and prediction `rows`. Other tasks
are exit 6 (`evaluate does not score <task> yet`, hint `Pass a
classification model`). More than one manifest encoder is exit 6
(`evaluate supports exactly one encoder`).

`--max-threads` is 1 to 1024 and sets `OMP_NUM_THREADS`,
`OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `NUMEXPR_NUM_THREADS`, and
`VECLIB_MAXIMUM_THREADS` for the score. A bad value is exit 5. Human stdout
is `task:`, `rows:`, one `name: value` line per metric (`accuracy` and
`macro_f1` first, then `rmse` and `mae` when present), the label table, and
`confusion`. `--json` data is `command` (`evaluate`), absolute `model_dir`,
`dataset` as passed, `task`, `n_rows`, `n_embedded`, `n_skipped`,
`schema_version` 1, and `metrics`, plus `per_class` and `confusion_matrix`
for classification.

Rust-only `--latency` reports `threads` (`--max-threads` or 1), `hardware_profile` (`local`), and
`encoder_ms_p50`, `encoder_ms_p95`, `head_ms_p50`, `head_ms_p95` (batch size 1, 20 warm-ups, 200 measurements).
On raw tabular data it times the fitted tabular encoder and the head. On an
imported text dataset it times one item's text encoder and the head. Embeddings
`data.csv` and cached-only modalities reject `--latency` with exit 5.

## Rust `scm export`

```text
scm export MODEL --out PATH [--force] [--json]
```

Help lists the global `--detach` flag. Export rejects it with exit 2.
`MODEL` resolves the same way as Rust `scm evaluate`. The bundle copies
that directory's regular files, skipping dotfiles and symlinks:
`manifest.json`, `features.safetensors`, and `head.safetensors`. The copy
is staged in a sibling temp directory, checked with `Model::load`, and
renamed into `PATH`. A returned error removes the temp directory and leaves
an existing `PATH` in place. `scm predict` and `scm evaluate` read the
bundle the same way they read the source. There is no ONNX or skops target.

If `PATH` is the model, contains it, or is inside it, export is exit 5:
`refusing to overwrite the source model`, hint `Pass a --out that does not
contain the model and is not inside it`. A symlinked `PATH` is refused even
with `--force` (`refusing to replace a symlinked <path>`, hint `Pass a new
--out directory`). An existing `PATH` without `--force` is exit 5 (`<path>
already exists`, hint `Pass --force to replace it`). With `--force`, `PATH`
may be empty or a previous export: `Model::load` succeeds, and every child
is a regular file named `manifest.json`, `features.safetensors`,
`head.safetensors`, `scm-cli.json`, or `README.md`. Any other tree is exit
5 (`<path> exists and is not a model export`, hint `Pass a new directory,
an empty directory, or a previous export`) and is left intact. A `PATH`
that exists and is not a directory, or a parent that cannot be created, is
exit 7. The non-directory message is `--out exists and is not a directory`.

Human stdout is `exported <model_dir> -> <out>` plus one `name`, `sha256`,
`bytes` line per file. `--json` data is `command` (`export`), absolute
`model_dir`, absolute `out`, and `files` sorted by relative path. Each file
is `name`, `sha256` (64 lowercase hex), and `bytes`. `manifest.json` is
always present. A corrupt model is exit 5, the same load path as `scm
predict`.

## Rust serve

```text
scm serve MODEL [--host HOST] [--allow-remote] [--port PORT] [--max-body-bytes N] [--json]
```

This command is Rust-only. Python has no HTTP server. `MODEL` resolves like Rust
`scm evaluate` and is verified before binding. The default is `127.0.0.1:8000`.
Port `0` picks a free port. A host that resolves to a non-loopback address is
refused with `INVALID_INPUT` unless you pass `--allow-remote`. A non-loopback
bind prints a warning because the server has no authentication or TLS. Startup prints
`serving MODEL_DIR on http://HOST:PORT` or a JSON success envelope with
`data.url` and `data.model_dir`. Routes return `application/json`.
Every request must have exactly one `Host` header. Unless `--allow-remote` is set,
its value must match the bound IP literal, `localhost`, or the exact `--host` value,
with an optional port matching the bound port. If present, `Origin` must match
`http://` followed by the request's `Host` value, even with `--allow-remote`.
Both checks are case-insensitive.

The server handles up to 16 concurrent connections and one request per connection,
with separate 10-second deadlines for reading the whole request and writing the
whole response. Request heads are limited to 16 KiB and 32 headers. Responses
411, 413, and 431 close the connection without reading the body. Excess connections
receive 503.

| Route | Request and response |
| --- | --- |
| `GET /health` | `{"status":"ok"}` |
| `GET /model/info` | `model_dir`, `task`, `input_modality`, `encoders` (names), `head_family`, `schema_version`, and `labels` for classification and multilabel |
| `POST /predict` | Send `{"row":{"column":"value"}}` for a fitted tabular model or `{"embedding":[0.1,0.2]}` for a single-encoder model. Returns `{"model_dir":"...","prediction":{...}}`. |
| `POST /predict/batch` | Send `{"rows":[{"column":"value"}]}` for a fitted tabular model or `{"embeddings":[[0.1,0.2]]}` for a single-encoder model. Returns `{"model_dir": "...", "predictions": [...]}`. |

Send exactly one input key. Arrays must be non-empty. Tabular cells accept strings,
numbers, booleans, and null (an empty CSV cell). Multilabel rows use `labels` and
`probabilities`. Classification rows mirror Python
`scm predict --json` (`input`, `label`, optional `probabilities`). Single-input IDs are
`row:0` and `embedding:0`. Batch IDs start at `rows:0` or `embeddings:0`.

| HTTP status | Error code | Condition |
| --- | --- | --- |
| 400 | `INVALID_INPUT` | Malformed head or JSON, missing or duplicate Host, or other invalid input |
| 403 | `INVALID_INPUT` | Host is disallowed or Origin does not match |
| 404 | `NOT_FOUND` | Unknown route |
| 405 | `INVALID_INPUT` | Method unsupported by the route |
| 411 | `INVALID_INPUT` | POST requires Content-Length |
| 413 | `INVALID_INPUT` | Body exceeds `--max-body-bytes` (16 MiB by default) |
| 431 | `INVALID_INPUT` | Request head exceeds 16 KiB or 32 headers |
| 501 | `NOT_IMPLEMENTED` | Raw input without fitted tabular state, or an unsupported model operation |
| 500 | `INTERNAL` | Other server errors |
| 503 | `INTERNAL` | Server is busy |

Errors use `{"error":{"code":"CODE","message":"MSG"}}`.

### Container

Use the [published image](install.md#container-image) or build from the
repository root and mount a model directory read-only.

```bash
docker build -t scm-serve .
docker run --rm -p 127.0.0.1:8000:8000 -v "$PWD/model:/model:ro" scm-serve
```

Inside the container, the server binds to `0.0.0.0:8000` with `--allow-remote`.
Publish the port on `127.0.0.1` on the host because the server has no authentication
or TLS. The Origin check still applies.
`scripts/docker_context_check.sh` (run by `scripts/ci.sh`, no Docker needed) checks that `.dockerignore`
keeps every build input and that the builder-stage `COPY` lines cover them; `--build` assembles only those
`COPY` sources and runs the release build there.

## Rust `scm leaderboard`

```text
scm leaderboard SWEEP_DIR [--json]
```

`SWEEP_DIR` is a sweep directory or a `sweep.json` path, same as Python.
The command reads `sweep.json` and `trials.jsonl` and uses the same
min-max ranking as an earlier Python implementation. Human stdout is

```text
rank	trial_id	score	primary	family
```

followed by `sweep.json: <path>`. `--json` is one `output.json` document
whose `data` contains `command`,
`sweep_dir`, `sweep_json`, `best_trial_id`, `primary_metric`, `objectives`,
`rows`, and `task` / `task_auto` when `train.json` beside the sweep records
them. A missing sweep is exit 4 (`NOT_FOUND`). Rust `scm sweep` is
documented above.

## Model directory

A portable model directory holds `manifest.json`, `features.safetensors`,
and `head.safetensors`. Rust `scm predict` takes the directory via
`--model DIR` and can score supplied embeddings from a stub artifact.
The `--stub-encoder` flag on retrain selects the stub cache.
Prediction output includes `integrity`. A head with `encoder_mode` set
to `stub` or `real` is `current`. A head without the key is `legacy`.

Predict checks the manifest head sha256 before it parses
`head.safetensors`. A changed byte is `head file sha256 mismatch`. A head
whose metadata `layout` is not the manifest layout is refused by
`Model.load` and by predict.

Symlinks are refused. Train refuses a model directory that is itself a
symlink before anything under `<out>` is rewritten. Load refuses a
symlinked `manifest.json`, `head.safetensors`, or `features.safetensors`
inside the directory. The error names that path.

Publish leaves `.<name>.<pid>.<ns>.bak` when a replace is killed and
`renameat2` exchange is unavailable. The next `Model.load`, `scm predict`,
or `scm train` moves that backup back only when the model directory is
missing and `pid` is not running on this host. A live pid's `.bak` or
`.tmp` stays put. After a restore, dead-pid `.tmp` siblings are removed.
A pid above the signed 32-bit range is ignored. If the backup cannot be
renamed, the error is `could not recover <name>` with the directory name
only, and predict reports `INVALID_INPUT`. A missing directory with no
dead backup is still `NOT_FOUND`.

## Models

`scm models` reads `$SCM_HOME/registry.json`. `SCM_HOME` is that
directory when set and non-blank, otherwise `~/.scm`. `scm train`
registers the exported model after writing it. If the index cannot be
written, train still exits 0: `data.registered` is false, and stderr
plus the JSON `warnings` array say `model not registered:`.
`scm models` with no subcommand exits 2 with clap usage text.

List, show, and `--json` use one field order: `id`, `path`, `task`,
`encoder`, `metrics`, `dataset_fingerprint`, `created_at`, `parent`. `id` is the
manifest `artifact_id`. `task` is `task.type`. `encoder` is the first
encoder name. `metrics` is `metrics.val` (human lines join `name=value`
in sorted key order). `dataset_fingerprint` is `dataset.version`.
`created_at` is the manifest timestamp. `parent` is the artifact id this
model was retrained from, or empty. `list` prints that header even
when the index is missing, and does not create `SCM_HOME`. `--json`
data is `command` (`models.list`, `models.show`, or `models.rm`) plus
`models`, `model`, or `id` and `path`.

`scm models show ID` prints one `field: value` line per column. An
unknown id is `NOT_FOUND`. `scm models rm ID` without `--yes` is
`USAGE` (`scm models rm requires --yes`) and deletes nothing, including
when the id is unknown. Stored paths are absolute and already resolved.
With `--yes`, deletion removes that real directory only when
`manifest.json` is an SCM model manifest whose `artifact_id` is the id
being removed. A relative path, another model's directory, or any other
manifest is `INVALID_INPUT` and the row stays. Siblings and the sweep
stay. A symlink is not followed. A missing directory is only dropped
from the index.

Writers lock `$SCM_HOME/registry.lock` and replace `registry.json`
atomically. Concurrent registration does not drop a row. A corrupt
index is `INVALID_INPUT` and is not rewritten.

The Rust CLI shares this index format and supports list, show, and rm on Unix.
Rust tabular train and retrain register their exported models. Clap formats
argument errors as text. Rust emits compact JSON with sorted object keys and
displays stored strings directly. Python applies secret and human path redaction.
Rust treats dangling index symlinks as corrupt and uses its own I/O error
mapping. Its decoder rejects nonstandard constants, lone surrogate escapes,
and out-of-range numbers. It reads a bare JSON `-0` as negative zero.
Rust validates removal manifests with its typed loader. Python uses Pydantic.

## `learning-curve` (Rust CLI)

The Rust-only subcommand `scm learning-curve MODEL DATASET [--n N]... [--seed S] [--cache DIR] [--json] [--detach]`
reports holdout accuracy for an imported classification dataset using cached
embeddings. Defaults are 1, 2, 4, and 8 samples per class and seed 0. A count is
omitted if any class has no holdout rows. The default cache is `embeddings`
next to the model directory, or `embeddings-stub` for a model with a stub sidecar.
If the fingerprint directory is absent at that root, the command resolves a
single nested `<cache_key>/<fingerprint>` match. Python defaults to `SCM_CACHE_DIR`.
LightGBM runs in Rust and has no Python parity reference. Regression returns
`NOT_IMPLEMENTED`. Before refitting, the command verifies the model artifact
read-only, checking SHA-256 digests, symlinks, and the encoder registry.

## `retrain` (Rust CLI)

`scm retrain MODEL DATASET_DIR [--out DIR] [--cache DIR] [--stub-encoder] [--seed S] [--curve] [--json] [--detach]`
refits a single-encoder classifier on a folder-per-class image dataset. Rust
requires a model directory. It registers the refit with the source artifact ID as its parent.
Non-classification tasks and fitted encoder state return `NOT_IMPLEMENTED`.
`--out` defaults to `retrain` and `--seed` defaults to 0.
Both `retrain` and `learning-curve` reject invalid saved MLP parameters with
exit 5 (`INVALID_INPUT`) before fitting. MLP training failures return exit 7
(`TRAIN_FAILED`).

Populate the embedding cache first. Cache misses return `NOT_IMPLEMENTED`.
The default cache is `embeddings` or `embeddings-stub` next to the source model,
falling back to `--out`. Default lookup supports one nested cache key.

Rust uses its stratified dataset splitter for 2-fold CV (D2), so accuracy can
differ from sklearn's `StratifiedKFold`. As in Python, the manifest records the
score in `metrics.val`, with `train_accuracy` when a class has just one item,
and records sweep and trial IDs `refit` and `t-0000`. CV split counts and
per-metric fold counts belong to Python's internal trial metadata and are absent
from both model manifests. IDs and fitted heads follow the Rust writers. A stub
retrain writes the `scm-cli.json` sidecar and head `encoder_mode` `stub`, so
Python `Model.load` accepts it.

## Audio waveforms

Raw audio waveform encoding with CLAP is planned for Rust. Models with an
audio encoder can score supplied or cached embeddings.

## Leaderboard columns

`scm train` and `scm leaderboard` print a human table:

```text
rank	trial_id	score	primary	family
```

`primary` is the raw value of the task primary metric. For `scm train`
that metric follows `--task` with classification `accuracy`, multilabel `micro_f1`, regression and
quality-scoring `rmse`, similarity `spearman`. `score` is not that metric. Each objective
axis is min-max normalized over the ok trials that have a finite value
on every axis, then combined as the sum of `weight * normalized`. A
higher score ranks first. Positive weights maximize and negative weights
minimize.

An axis with no spread normalizes to 0.0. That is a single ok trial, or
every ok trial sharing the same value on that axis. A one-trial or
otherwise degenerate run can therefore show `score` 0.0 while `primary`
is the real metric, including a perfect 1.0. The 0.0 is the normalized
rank key, not a failed trial and not the primary metric.

## Historical bench report

This command is unavailable in the current Rust CLI.

`python -m scm.cli bench report` renders `benchmarks/docs/REPORT_TEMPLATE.md` from a
benchmark config, `sweep.json`, and `trials.jsonl`. It does not download
models or datasets. `--out` writes the same text the command shows. Human
output is fully redacted. `--json` drops secrets and keeps absolute paths,
and that string is both the file and `data.markdown`.

## Historical bench run

This command is unavailable in the current Rust CLI.

`python -m scm.cli bench run CONFIG.yaml --tier smoke|nightly|full` resolves that config,
embeds the first registered encoder that is not pending, sweeps the families
that have a local trainer, writes a latency sidecar, and renders
`<sweep>/report.md`. That file is fully redacted, the same way as human
`bench report --out`. `--out` defaults to `benchmarks/runs/<run_id>/`. The
run id is `bench-<utc>-<sha7>`. Without `--git-sha`, the sha is
`git rev-parse HEAD`; if that fails, the command exits `USAGE`. A non-image
dataset and a config whose encoders are all pending exit `NOT_IMPLEMENTED`.
Smoke runs cap trials at `min(budget, 4)` and record that cap in `run.json`.
An unknown `--tier` is `USAGE`. Only sampled images are written.

Runs use the local CPU. An existing `<out>/run.json` is `INVALID_INPUT`
before the dataset is resolved. The
hint is `use a new --out`. The record is created with an exclusive create
(`open` mode `x`) so a second run cannot replace it. The same refusal
covers two default runs that share a UTC second and a git sha.

A suite file runs its members in order on the single-config path. Member
configs are `benchmarks/configs/<id>.yaml` when the suite lives in
`suites/`. Each member uses its own tier. `--tier` is stored on the suite
record and does not override that tier. One `run_id` and git sha are shared.
`sweep_id` is `<run_id>--<id with / replaced by _>`. Each member is written
under `<out>/<id with / replaced by _>/`. `<out>/run.json` lists every
member in `configs` (`config_id`, `sweep_id`, `status`, `reason`, `report`,
`exit_code`, `started_at`). Each member's `started_at` is the
time that member started. Status is `ok` or `failed`; `skipped` is reserved.
A member failure does not stop the rest.
The process status is the worst member. Severity, highest
first: `INTERNAL` (1), `TRAIN_FAILED` (7), `NOT_IMPLEMENTED` (6),
`INVALID_INPUT` (5), `NOT_FOUND` (4), `UNKNOWN_COMMAND` (3), `USAGE` (2),
then success (0). `INTERNAL` outranks `TRAIN_FAILED` even though its exit
code is 1.

## Historical bench parity

This command is unavailable in the current Rust CLI.

`python -m scm.cli bench parity` defaults to `--mode predict`. That mode scores one
cached embedding matrix with Python `Model.predict` /
`Model.predict_proba` and the Rust `scm predict --cache --keys` binary.
`--cache`, `--keys`, and `--model FAMILY=DIR` are required for `linear`
(`logreg`), `svc`, `knn`, `prototype`, `mlp`, and `rf`. A missing Rust
binary is `NOT_FOUND` (exit 4). The default tolerance is `1e-5`. A family
passes when every probability is within tolerance and every label matches.
A miss still writes `parity.json` and `parity.md` and exits 7.

`--mode train` fits the Python sklearn trainers and `scm._core.fit` on
one built-in synthetic split. It does not read `--cache`. A build without
`scm._core.fit` is `NOT_FOUND` (exit 4). A gate miss still writes the
report and exits 7. Families, tolerances, and why `logreg` stays at
1e-2 are `docs/bench-parity.md`.

## Historical bench repro

This command is unavailable in the current Rust CLI.

`python -m scm.cli bench repro CONFIG_OR_SUITE.yaml --tier smoke|nightly|full` scores frozen
embeddings on CPU. It does not go through `Sweeper`. Supported suites are the
DINOv2 Table 8 probe and the M4 text MTEB suite.

The DINOv2 suite (Oquab et al. 2023, arXiv 2304.07193) drives
`scm.bench.dinov2_probe`: resolve, embed, probe, report. `python -m scm.cli bench run` on
the same configs stays the ordinary SCM logreg sweep. The recipe, including
class token versus CLS concatenated with average-pooled patch tokens, the C
grid, and the defaults the paper does not state, is `scm.bench.dinov2_probe`.
Paper accuracy is copied from the config baseline whose name contains
`ViT-S/14`. Pass/fail is the band of 1.0 accuracy point. A miss of
that band with no member errors exits 7 (`TRAIN_FAILED`). A member error
still wins: the exit stays the worst member code, and the band miss sets 7
only when every member itself succeeded. Each C logs `C`, validation
accuracy, and elapsed time through the progress event (`evaluate` on stderr;
NDJSON when `--json` is set). `predictions_sha256` on `run.json` and
`repro.json` is sha256 of the test class codes in resolved-table order,
encoded as contiguous little-endian int64. The reference suite is
`benchmarks/configs/suites/dinov2_reference.yaml` (CIFAR-10 test, Oxford-IIIT
Pets test, DTD split 1). An earlier Python implementation ran the full suite
with this command.

```text
python -m scm.cli bench repro benchmarks/configs/suites/dinov2_reference.yaml --tier full
```

The M4 text suite is `benchmarks/configs/suites/m4_text_mteb.yaml`.
Classification and STS rows use `scm.bench.mteb_probe` (logistic undersample
and cosine Spearman). `minilm-l6` and `e5-small-v2` are scored;
`bge-small-en-v1.5` stays pending. Banking77, Emotion, IMDB, and STS-B are
gated at plus or minus 1.0 point. AG News and SST-2 are report-only.
This command also comes from an earlier Python implementation.

```text
python -m scm.cli bench repro benchmarks/configs/suites/m4_text_mteb.yaml --tier full
```

If any of `<out>/run.json`, `<out>/repro_report.md`,
or `<out>/repro.json` already exists, one `INVALID_INPUT` names every file
that is present (`<paths> already exists; use a new --out`). The hint is
`use a new --out`.
`run.json` records `summary`, `n_member_errors`,
`n_band_miss`, and `wall_clock`. `summary` is
`N member error(s), M band miss(es), verdict pass|fail`.
`n_member_errors` counts members that failed with an error. A malformed
suite-member YAML does not abort the suite. `bench run` and `bench repro`
both record that member with `status: failed`. On `bench repro` the row
counts in `n_member_errors`. The CLI summary names that member file, plus
the line and column when the parser reported them
(`1 of 1 members failed (INVALID_INPUT): ~/qa/image/bad.yaml: line 2, column 4`).
A band miss is not a member error. `n_band_miss` counts fits outside the
1.0-point band.
`wall_clock` is elapsed time as `Ns`, `NmNs`, or `NhNmNs` (`11h34m46s` for
41686 seconds; a whole minute is `1m0s`). Each config row still has
`predictions_sha256`. A suite member uses the tier on that member. `--tier`
is stored on the record.

Best-accuracy is the `accuracy` leaderboard winner (the task primary
metric). Pareto-balanced is the `balanced` leaderboard winner (primary
metric, `head_ms_p50`, and `head_bytes`). Published numbers are copied from
`baselines` in the config. Each number is tagged `[cfg:...]` or `[src:...]`.
A missing measurement is `n/a (reason)`.

`--check` fails when a number has no tag, and when a published row's number
has no `[src:...]`. `--check REPORT.md` checks that file and does not render.
A file with no `[cfg:...]` or `[src:...]` tag is rejected. `--check SWEEP_DIR`
checks the directory itself: `sweep.json` must be a sweep summary, and its
trials file must be non-empty and well formed. A non-sweep directory, or a
missing, empty, malformed, or wrong-shaped results file, exits non-zero.
The error goes through the usual redacted CLI path and does not print a
traceback. `--git-sha` stamps a checkout the sweep file cannot record. `--tier` selects
a config tier the sweep file cannot record. `--json` puts the markdown in
the usual success envelope.

## `--json`

| Stream | `--json` | human |
| --- | --- | --- |
| stdout | one `output.json` document | text |
| stderr | `progress.json` NDJSON (`embed`, `sweep`, `evaluate`) | `scm:`, optional `hint:`, optional `details:` |

Python `--json` disables tqdm and Hugging Face progress bars. Rust
progress events are newline-delimited JSON on stderr. Stderr can also
carry warnings. `predict` emits one progress event when fetching a missing encoder.

A failure is `{"success": false, "error": {"code", "message", "hint"?, "details"?}}`.
When `error.details` is a non-empty object, `--json` keeps it. The error
object stays valid against `contracts/cli/error.json`. A failing Python benchmark suite
keeps that code. Its hint is `see run.json under --out`, and `error.details`
is the suite result with `exit_code` removed: `command`, `run_id`,
`git_sha`, `tier`, `out`, `started_at`, `finished_at`, and
`configs`. Each `configs` row is
`config_id`, `sweep_id`, `status`, `reason`, `report`, `exit_code`,
and `started_at`. The process status is that code:

| exit | code | when |
| --- | --- | --- |
| 0 |  | success, help, version |
| 1 | `INTERNAL` | unexpected failure |
| 2 | `USAGE` | bad flags or missing arguments, including unknown commands in Rust |
| 3 | `UNKNOWN_COMMAND` | unknown command in Python |
| 4 | `NOT_FOUND` | dataset, sweep, model, or input path missing |
| 5 | `INVALID_INPUT` | dataset, preset, modality, sweep, split, model, input, `--out`, time budget, trial cap, thread count, or memory cap rejected; `evaluate` label set outside the model; `export` when `--out` exists without `--force`, when `--force` targets a tree that is not empty and not a previous SCM export, or when `--out` is the model, contains it, or is inside it |
| 6 | `NOT_IMPLEMENTED` | `bench run` with a non-image dataset or only pending encoders; `evaluate` on a task other than classification, multilabel, or regression, a multi-encoder model, or raw input for an unavailable encoder |
| 7 | `TRAIN_FAILED` | embed, sweep, model export, or predict encoder load failed, a non-directory `--out`, a `--max-memory` cap the process cannot satisfy, a `bench repro` band miss with no member errors, or a `bench parity` tolerance miss; `evaluate` embed failure; `export` I/O (`--out` not a directory, or the parent cannot be created) |
| 130 | | interrupt at a Rust checkpoint or Python `KeyboardInterrupt` |

Human stderr is the redacted message (`scm: ...`), then `hint: ...` when
there is a hint, then one `details:` line when `error.details` is
non-empty. Human mode omits that `hint:` line when the redacted message
already ends with the redacted hint, so a refused `--out` prints
`use a new --out` once. `--json` still includes `hint`.
Rust argument parsing errors use clap's text diagnostics, even with `--json`.

A one-member Python benchmark suite that fails before the sweep prints this shape. `out` is
redacted with the other detail strings:

```text
scm: 1 of 1 members failed (NOT_IMPLEMENTED)
hint: see run.json under --out
details: {"command": "bench.run", "run_id": "bench-20260101T000000Z-0123456", "git_sha": "0123456789abcdef", "tier": "smoke", "out": "~/qa/benchout", "started_at": "2026-01-01T00:00:00Z", "finished_at": "2026-01-01T00:00:01Z", "configs": [{"config_id": "text/a", "sweep_id": "bench-20260101T000000Z-0123456--text_a", "status": "failed", "reason": "non-image datasets are not run in this revision", "report": null, "exit_code": 6, "started_at": "2026-01-01T00:00:00Z"}]}
```

The message, the hint, and every string in `details`, dict keys included,
are redacted in both modes. Human success text is redacted the same way, so
a home path shows as `~` and a secret becomes `[redacted]`. `--json` success
data hides those secrets and keeps absolute paths, so `model_dir` and
`sweep_dir` can be passed back to the CLI. On `train` and `sweep` those
fields, plus `dataset_dir` and `sweep_json`, are absolute even when
`--out` was relative. `source_dir` stays the argument as passed. A secret
that is the whole
`model_dir` string is still redacted when that value is not an existing
absolute path. A directory name that is a digit-bearing token is still
redacted. In the Python CLI, the `datasets` library can print absolute paths on its own
stderr; those lines are not CLI progress events and are not redacted.
Python progress lines and `huggingface_hub` retry warnings also bypass
that redaction. In error text
and in human success text, a home path becomes `~`. `HF_HOME`,
`HUGGINGFACE_HUB_CACHE`, `HF_HUB_CACHE`,
`TRANSFORMERS_CACHE`, and `XDG_CACHE_HOME` become `$HF_HOME`,
`$HUGGINGFACE_HUB_CACHE`,
`$HF_HUB_CACHE`, `$TRANSFORMERS_CACHE`, and `$XDG_CACHE_HOME`. An
environment value whose name contains `token`, `secret`, `password`,
`authorization`, or `api_key`, and is at least 8 characters, becomes
`[redacted]`. An existing absolute path is exempt, including a `~` path
that expands to one. A relative value under one of those names is masked,
including `*_PATH`, `*_FILE`, and `*_DIR`, so pass absolute paths there.
Only a purely alphabetic value (letters, no digits or other characters)
is matched as a whole token. For that value, `_` and `-` continue a word,
and a segment between separators stays, so `huggingface` does not rewrite
`/home/u/.cache/huggingface/hub`. That same alphabetic value is still
masked standing alone or as `NAME=value`. Any other secret is replaced
everywhere it occurs, including next to `_`, `-`, a letter, or a digit
(`/tmp/run-<token>/model`, `x<token>`, `<token>9`, `%3D<token>`, and
`input_value='<token>x'`). `--json` success output uses that secret pass
only, so absolute paths remain. Human output then rewrites home and cache
paths.
`bench run` writes `<sweep>/report.md` with the full human redaction, and
`bench report --out` writes the text for the mode it is in. In Python a value that
is not JSON-native, such as a path, is
stringified and then redacted. Non-finite floats are the JSON strings
`"nan"`, `"inf"`, and `"-inf"`. Finite numbers, booleans, and null stay
JSON values.

`--json` may appear before or after the command, and only before a `--`.
After `--` it is an operand (`scm predict --model DIR -- --json` reads a path
named `--json`). Rust help and version output stay text with `--json`.
