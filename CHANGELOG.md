# Changelog

## 0.3.5 - 2026-12-27

### Added
- MLP heads can have more than one hidden layer. The MLP head, the portable artifact format, the size and memory estimators, learning-curve retrain, and the sweep family grid accept a variable hidden-layer depth (`hidden_layers`); the default stays one hidden layer, and one-layer models are unchanged. Multi-layer MLPs are trained in batches grouped by (depth, width) with successive halving. The default `app_baseline` preset tries 1, 2 and 3 hidden layers at 2,000 or more training rows and keeps one hidden layer from 50 through 1,999 rows. `--deep-mlp` on `scm train` and `scm sweep` tries all three depths whenever the preset includes MLP.
- Multi-label sweeps accept `--threshold-target` (`fpr<=NUMBER` or `precision>=NUMBER`) and pick a per-label decision threshold from out-of-fold probabilities, restricted to [0, 1]. Labels that can't meet the target fall back to 0.5, are named in a warning, and are recorded in `unmet_labels`. Binary `decision_threshold` behavior is unchanged. `scm train` takes `--threshold-target` too, and `unmet_labels` is also recorded per trial and in `--json` output.
- Cross-split leakage checks on mapped JSONL and Parquet imports that use `--split-column`: import rejects identical `content_sha256` values across split roles for every task, rejects text (including mapped text in multimodal rows) that is equal after folding case, stripping Unicode punctuation and collapsing whitespace, and rejects near-duplicate text pairs whose 5-character shingle Jaccard similarity is at least 0.85 (checked for texts with at least 32 distinct shingles, up to 256 candidates per row in each compared role). Conflicts exit 5 (`INVALID_INPUT`).
- Multi-label targets accept JSONL arrays of strings (for example `["bug", "urgent"]`) and Parquet `LIST` columns of UTF-8 strings, in addition to pipe-delimited strings.
- `scm dataset inspect` warns when test rows carry labels that no `train` or `val` row has, and reports `train_labels` and `test_only_labels`.

### Changed
- Logistic regression (`logreg`) training is about 39–51x faster on large multi-class embedding matrices, using blocked GEMM, deterministic multi-threading, and a single-pass Armijo line search, with the same optimization objective, identical accuracy, and no new dependencies. On real CLINC150 embeddings (12,000 rows, 150 classes) a fit went from 35.1 s to 0.69 s with identical test accuracy (0.96867); on 100,000 rows and 100 classes, from 57.3 s to 1.49 s with bit-identical coefficients.
- With fewer than 50 training rows (held-out rows not counted), the default `app_baseline` preset of `scm sweep` and `scm train` tries only low-variance families: `logreg`, `ridge`, `knn`, `prototype` and `svc` for classification, and `ridge` for regression, similarity, quality scoring and anomaly detection. Runs with 50 or more training rows, explicit family lists, and multi-label are unchanged.
- `scm evaluate` scores imported image, audio and fusion datasets (classification, multi-label and regression) from cached embeddings keyed by the model's encoder fingerprint and each item's `content_sha256`, omitting IDs in `excluded.txt`. Imported text datasets still encode missing rows live. For other imported non-tabular datasets, a cache miss exits 5 (`INVALID_INPUT`) when `--cache` is given and exits 6 (`NOT_IMPLEMENTED`) with a hint when it is omitted.
- Multi-label cross-validation scores each fold with thresholds tuned on the other folds, so reported CV metrics are less optimistic. The deployed thresholds are still tuned on all validation predictions. With a single validation split, scoring uses that split's own thresholds.
- Multi-label F1 threshold tuning caps candidate thresholds at 0.99, so a rare label no longer gets a threshold of 1.0 that it almost never reaches.
- Empty text labels are accepted only for multi-label tasks; single-label classification rejects them with `INVALID_INPUT`.
- `scm retrain` checks saved MLP parameters before refitting and exits 5 (`INVALID_INPUT`) on invalid values such as zero hidden units or a negative learning rate (previously 7). A fit that diverges exits 7 (`TRAIN_FAILED`) from both `scm retrain` and `scm learning-curve`; learning-curve previously exited 5.
- Every `--out` flag drops leading `./` segments, so `--out ./run` records `run` in output paths; `--out ./` means the current directory. Absolute and `..` paths are kept as given.
- A cached `scm sweep` whose matching embedding cache is missing the encoder's `spec.json` now returns `INVALID_INPUT` instead of treating the vectors as `precomputed` with mean pooling. Legacy retrain caches still work.
- The release workflow tags the multi-arch GHCR image `:latest` only for release tags without a prerelease suffix, so a tag such as `v0.4.0-rc1` no longer moves `:latest`.
- `scripts/install.sh` requires TLS 1.2 or newer for HTTPS downloads.
- `scripts/docker_context_check.sh` reads declared Cargo targets from `cargo metadata` and Python `tomllib` instead of parsing manifests with awk. Offline regression tests for the release workflow, the Docker context check, and the installer now run in `scripts/ci.sh`.

### Fixed
- `scm sweep` on cached embeddings keeps the encoder's actual pooling and provenance (`model_id`, `revision`, `pooling`, `license`, `gated`, `dim`) from the cache's `spec.json` in trial configs and the winning model manifest, instead of recording mean pooling. Models swept from `dinov2-small` and other pooler-based or CLS encoders now pass artifact verification in `scm predict --cache`, `scm evaluate`, `scm export`, `scm retrain` and `scm serve`.
- `scm retrain` and `scm learning-curve` work when the winning head is an MLP (previously `unknown mlp parameter 'activations'`) and on calibrated SVC heads.

### Documentation
- `skills/scm/SKILL.md` leads its Install section with the prebuilt-binary installer and keeps the source build as the fallback.
- `docs/cli.md` documents the `--split-column` scope (mapped JSONL and Parquet imports only), the 0.99 multi-label threshold cap, the small-dataset family guard, MLP depth, the cache `spec.json` requirement, and cached evaluation of imported datasets.

## 0.3.4 - 2026-12-22
### Fixed
- The Docker image build failed in v0.3.3 because the build context left out a declared test file, so v0.3.3 published release binaries but no container image. This release fixes that build.

### Changed
- The release workflow now builds the Docker image for Linux amd64 and arm64 before publishing the GitHub Release or pushing the image. A manual Release workflow run builds the image for both architectures without publishing it.

## 0.3.3 - 2026-12-22
### Added
- Multi-label classification (`--task multilabel`) with pipe-delimited label sets across CSV, JSONL, and Parquet. Each label gets its own one-vs-rest binary logistic head over the shared frozen embeddings, with a per-label decision threshold tuned on validation F1 only. Train, evaluate, predict, and serve report micro F1, macro F1, and subset accuracy; predict and serve return `{"labels": [...], "probabilities": {...}}`.
- Prebuilt release binaries for Linux (x86_64 and arm64, glibc) and macOS (arm64), published with `SHA256SUMS` on GitHub Releases. The one-line installer (`curl -fsSL https://raw.githubusercontent.com/nathanBurg/small-classification-models/main/scripts/install.sh | sh`) picks the matching archive from the latest release and verifies its SHA-256 before installing.
- A multi-arch Docker image for Linux amd64 and arm64, published to `ghcr.io/nathanburg/small-classification-models` on public release tags.

### Changed
- Standalone binaries now ship with the built-in encoder registry embedded, share the verified encoder cache across `encoders pull`, `embed`, `evaluate`, and raw-text `predict` without `--registry` or `--model-dir`, and add `scm encoders show <name>`.
- `scm encoders pull` now pings each encoder repo's `config.json` so Hugging Face download counts work.
- Release archives continue to include the license files alongside the `scm` binary.

## 0.3.2 - 2026-12-21
### Added
- Hugging Face `hf:` encoders with external ONNX weight files (`*.onnx_data` / `*.onnx_data_*`) are now supported: the weights are pinned and staged alongside the graph, and cached same-commit entries missing those pins are upgraded on the next add or embed.

### Changed
- `scm hub publish` always uploads a `config.json` query file (preserving an existing file or generating one with `library_name`, `format`, and `encoder`) so Hugging Face counts model downloads; `scm hub pull` ignores `config.json`.
- `scm hub publish` sends each file's 512-byte base64 `sample` on Hugging Face preupload and notes when a newly created repo is left empty after a later upload failure.
- Classification sweeps check the final SVC refit against the 200 MiB kernel-cache cap before fitting, and segmentation sweeps record schema-valid excluded-SVC trial rows with accurate `n_trials.pruned` counts.
- `hf:` encoder setup falls back per field between `vision_config` and top-level `config.json` for SigLIP/SigLIP2 encoders, and resolves text `max_length` from `sentence_bert_config.json`, `tokenizer_config.json` (`model_max_length`), or `config.json`, defaulting to 512 tokens.

### Fixed
- Rejected or failed `hf:` encoder adds clean up staged downloads, lock files, and newly created empty cache directories, and roll back if the registry write fails.

## 0.3.1 - 2026-12-16
### Added
- Two-command Hub run flow: `scm hub pull` (anonymous for public repos) followed by raw-text `scm predict --model <dir> "text"`. `hf:` encoders are fetched and pinned on first use, and the pin is saved only after the encoder fingerprint check. `scm hub publish --public` creates or updates a public repo, keeps an existing README.md, card license and metrics, and refuses a model card that contains an HF token.
- Continual-learning example (`cargo run --release -p scm-cli --example continual_learning`) and docs showing disposable heads refit each round on embeddings fetched by ID, compared with a full retrain and a head that is never retrained. One run on CIFAR-100 with frozen dinov2-small: 77.1% with 2,000 labels and a 5.4 s refit, vs 81.6% for a full retrain on 10,000 labels. See docs/continual-learning.md.

### Changed
- Portable `scm` binary: on Linux and macOS, Hub HTTPS uses rustls with the system trust store (OS and corporate CAs, `SSL_CERT_FILE`), so the binary no longer links libssl/libcrypto. Windows keeps native-tls (Schannel). The Docker runtime image no longer installs libssl3.
- Adds `scripts/package_release.sh` for Linux GNU release archives and its test, and documents the prebuilt binary and container image in docs/install.md. Nothing is published to a registry.

## 0.3.0 - 2026-12-15
### Added
- Bring your own Hugging Face encoders: `scm encoders add hf:<org>/<model>[@revision]` resolves a Hub snapshot, pins its commit and file hashes in `$SCM_HOME/encoders.json` (or `--registry`), and `scm embed --encoder hf:<org>/<model>` uses it. Text: sentence-transformers repos with an ONNX export, mean or CLS pooling, and optional L2 normalization. Images: ViT, DINOv2/v3 and SigLIP/SigLIP2 single-input ONNX vision towers, with preprocessing and pooling detected from the repo. Repos without an ONNX export exit 5 with export guidance.
- Probability objectives: `--optimize-for log_loss`, `roc_auc` and `ece`. Ridge and `linear_svc` heads now return probabilities (sigmoid or softmax of their margins) in cross-validation and in `scm predict`.
- Decision thresholds: binary sweeps can pick a threshold at a target false-positive rate or precision (`--threshold-target fpr<=0.02` or `precision>=0.9`) from out-of-fold probabilities. The threshold is stored as an optional field in `sweep.json` and the model manifest, and `scm predict` labels with it when the target was met.
- `scm evaluate MODEL DATA` scores imported text datasets, reusing the embedding cache, and `--latency` reports encoder and head p50/p95 timings.
- Segmentation pixel features for thin structures: `--pixel-features filters` trains on a fixed 14-channel per-pixel filter bank, `filters+dinov2` adds bilinearly upsampled DINOv2 patch features, and `auto` picks among `patch`, `filters` and `filters+dinov2` by held-out score. Segmentation sweeps also accept `--optimize-for pixel_accuracy` and `mean_class_accuracy`, and report boundary F1. See docs/segmentation.md.

### Changed
- Bulk text `scm embed` is faster: ONNX intra-op threads (default: available CPUs, override with `--threads N`) and length-sorted batching. The summary and `--json` output include `items_per_second`.

### Fixed
- Hugging Face image encoders whose ONNX output names do not match the encoder schema are rejected at `scm encoders add` instead of being registered.
- Classification sweeps prune SVC above the kernel-cache row limit instead of failing; `scm predict --model` accepts run and sweep directories.

### Security
- Hub downloads send `HF_TOKEN` only to the original scheme and host; a cross-origin redirect drops the token, and URLs that embed the token are refused.

## 0.2.0 - 2026-12-12
### Added
- Segmentation preview: `scm dataset import --task segmentation`, patch-grid `scm embed`, `scm sweep` with image-grouped folds and mIoU ranking, and `scm predict --out` mask PNGs. See docs/segmentation.md.
- Segmentation example on an Oxford-IIIT Pet foreground/background sample (111 training images, 74 held-out images, frozen `dinov2-small`, CPU only): 0.959 held-out mIoU, with preview images in docs/segmentation.md and the README.

### Fixed
- Segmentation sweeps no longer fail with `TRAIN_FAILED` at the final refit when SVC wins cross-validation on a training set whose refit rows exceed the 200 MiB SVC kernel cache (about 7,240 patch rows, roughly 113 images at 64 rows per image). SVC is left out of the candidates in that case, and the sweep log records why.

### Documentation
- docs/segmentation.md uses `--out masks`, which the `--out` path rule accepts.
- Third-party notices, citations, and dataset attribution (`licenses/`, `docs/citations.md`), including the Oxford-IIIT Pet Dataset credit (CC BY-SA 4.0, Parkhi et al., CVPR 2012).
- `docs/install.md` lists the license files that release archives must include.
- README: first-person motivation line, GitHits index badge, segmentation preview section with two preview images, and license and citation notes.

## 0.1.1 - 2026-12-08
### Fixed
- Public GitHub Actions CI: gitleaks false positives on pinned tokenizer revisions, RustSec advisories RUSTSEC-2026-0595, -0649, -0650 and -0659 (parquet 59.3.3, serde_json 1.0.157), and tests that depended on the checkout being outside $HOME.
### Documentation
- README lists the supported modalities, encoders, and model families.

## 0.1.0 (2026-12-08)

Initial public release.

- Rust `scm` CLI, built from source with the pinned Rust toolchain. `scripts/install.sh --binary` can install a local release archive after checking its SHA-256.
- Dataset tools: `scm dataset import` builds a dataset from a class folder or a CSV, JSONL, or Parquet file; `scm dataset inspect` summarizes it; `scm dataset split` writes k-fold, stratified, group, or holdout splits.
- Embeddings: `scm embed` runs CPU text and image encoders with ONNX Runtime on local model files and caches the vectors. The default text encoder is `minilm-l6`; the default image encoder is `dinov2-small`. DINOv3 (`dinov3-vits16`) is opt-in and its weights fall under the DINOv3 License, not Apache-2.0. `scm encoders list` and `scm encoders pull` show and fetch the registry's pinned encoder files.
- Automated sweeps: `scm train` and `scm sweep` compare classical model families with cross-validation and refit the best trial. Classification tries logistic regression, ridge, kNN, prototype, random forest, MLP, SVC, LightGBM-style, and XGBoost-style models; regression, similarity, quality scoring, and anomaly detection try ridge, random forest, MLP, LightGBM-style, and XGBoost-style models. The random-forest and gradient-boosting trainers are written in Rust.
- `scm leaderboard` ranks sweep trials, and `scm learning-curve` and `scm retrain` measure and refit saved classifiers.
- `scm evaluate` scores a saved model on labeled data, `scm predict` scores new tabular input or cached embeddings, and `scm export` writes a checked, portable model bundle. `scm models` lists, shows, and removes registered models.
- `scm serve` serves one saved model over local HTTP (`/health`, `/model/info`, `/predict`, `/predict/batch`), bound to localhost by default. The repository `Dockerfile` builds a local serving container.
- `scm hub publish` and `scm hub pull` upload and download model bundles on the Hugging Face Hub. Publish always uses private repos.
- An agent skill in `skills/scm/` explains the core training loop and command reference for coding agents.
