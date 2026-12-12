# Changelog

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
