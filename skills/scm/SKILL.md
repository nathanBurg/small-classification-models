---
name: scm
description: >
  Train small models for classification, regression, or image
  segmentation (preview) on frozen foundation-model embeddings. Use when
  training, evaluating, or scoring with the Rust SCM CLI.
---

# SCM

Use SCM for tasks such as routing, intent classification, or document tagging when you have labeled examples for a fixed label set. Start with tabular features in CSV or Parquet. The last column of the training table supplies the label.

## Install

Install the prebuilt Rust CLI and add `~/.local/bin` to your PATH.

```bash
curl -fsSL https://raw.githubusercontent.com/nathanBurg/small-classification-models/main/scripts/install.sh | sh
```

To build from source, run `cargo build --locked -p scm-cli` from the repository root. Put `target/debug` on your PATH so `scm --help` shows the Rust commands. See [installation notes](../../docs/install.md) and the [command reference](reference.md).

## Core loop

From a directory containing `data.csv`, set `OUT` and `BUNDLE` to fresh output paths. The two-fold, one-trial run is a smoke check. Give each class enough examples for the folds and use separate labeled data for a holdout evaluation.

```scm
scm doctor
scm train ./data.csv --out "$OUT" --folds 2 --max-trials 1 --task classification
scm leaderboard "$OUT/sweep"
scm evaluate "$OUT" ./data.csv
scm export "$OUT" --out "$BUNDLE"
scm predict --model "$OUT/model" ./data.csv
```

Training writes the sweep summary to `sweep/sweep.json` and the winning artifact to `model/`. Prediction takes a model artifact directory and accepts CSV or Parquet inputs with matching features.

## Encoder availability

Tabular passthrough works locally.

Rust `scm embed` supports image datasets with DINOv2. The default image encoder
is `dinov2-small`, selected with `--encoder dinov2-small`. The registry's
`dinov3-vits16` encoder is opt-in. Choosing it means you accept Meta's DINOv3
license. For text embeddings, `scm embed` defaults to `minilm-l6`.
See [encoder documentation](../../docs/encoders.md).
