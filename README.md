# Small Classification Models (SCM)

SCM uses the Rust `scm` CLI to train and run small classical models. The local tabular workflow trains on CSV or Parquet, ranks candidate heads, and saves a portable model for evaluation and prediction.

**Status:** Under development (v0.1.0, alpha).

Coding agents: [skills/scm/SKILL.md](skills/scm/SKILL.md).

## Motivation

In 2023, the DINOv2 paper showed that a frozen foundation model can produce general-purpose features that work with a simple downstream classifier, without finetuning the backbone. That result is what led Nathan Burg to start this project the same year.

> These models could greatly simplify the use of images in any system by producing general-purpose visual features, i.e., features that work across image distributions and tasks without finetuning.

— Oquab et al., “DINOv2: Learning Robust Visual Features without Supervision,” *TMLR* (January 2024), [arXiv:2304.07193](https://arxiv.org/abs/2304.07193), abstract, p. 1.

> We evaluate the quality of features by training a simple classifier over a frozen backbone, and do not perform finetuning of the backbone weights. Following previous work, we use a linear model for simplicity, ensuring a reproducible evaluation, despite the fact that classes may not be linearly separable.

— Same paper, §7.1 ImageNet Classification, p. 11.

## Install

From the repository root, build with the toolchain pinned in `rust-toolchain.toml`:

```bash
cargo build --locked -p scm-cli
export PATH="$PWD/target/debug:$PATH"
scm --help
```

See [installation notes](docs/install.md) and the [development setup](CONTRIBUTING.md).

## Usage

### CLI

Use a CSV or Parquet table with feature columns followed by a label column. Evaluate on a separate labeled table with the same schema. Predict on files with matching feature columns.

```bash
scm train ./data.csv --out ./run --task classification
scm leaderboard ./run/sweep
scm evaluate ./run ./held-out.csv
scm predict --model ./run/model ./new.csv
```

See the [command reference](skills/scm/reference.md) and [CLI guide](docs/cli.md). The built binary's help reflects the current Rust flags.

## Architecture

```mermaid
flowchart LR
  Data[CSV or Parquet] --> Features[Tabular features]
  Features --> Sweep[Automated sweeper]
  Sweep --> Model[Small portable model]
  Model --> CLI[Rust scm CLI]
```

Rust `scm embed` supports image datasets with DINOv2. The default image encoder
is `dinov2-small`, selected with `--encoder dinov2-small`. The registry's
`dinov3-vits16` encoder is opt-in. Its weights are distributed under the
[DINOv3 License](licenses/DINOv3-LICENSE.md). Those weights are not covered by the repository's
Apache-2.0 license, which applies to the source code.
For text embeddings, `scm embed` defaults to `minilm-l6`.
See [encoder documentation](docs/encoders.md).

## Benchmarks

These historical local CPU runs cover encoder paths from before the Rust port.

DINOv2-small linear probe (L-BFGS logistic regression on the official test split, seed 0), from [`benchmarks/results/dinov2_reference/REPORT.md`](benchmarks/results/dinov2_reference/REPORT.md):

| Dataset | SCM | Paper (ViT-S/14) | Delta |
| --- | ---: | ---: | ---: |
| CIFAR-10 | 97.06% | 97.7% | −0.64 pt |
| Oxford-IIIT Pets | 94.90% | 95.1% | −0.20 pt |
| DTD | 80.45% | 80.6% | −0.15 pt |

Paper figures are DINOv2 Table 8 (Oquab et al., 2024). All three rows pass the suite's ±1.0 point band. DTD is research-only: the report publishes the accuracy and does not publish a head trained on it.

A committed MTEB-protocol text result is AskUbuntu reranking in [`benchmarks/results/rerank_askubuntu/REPORT.md`](benchmarks/results/rerank_askubuntu/REPORT.md): `minilm-l6` MAP matches the published MTEB 1.12.75 figure exactly (0.6348); `e5-small-v2` is within the same ±1.0 point band. MTEB classification suites (Banking77, Emotion, and others) are configured under `benchmarks/configs/` but their results are not in this revision.

## Contributing

Contributions are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md) and the [Code of Conduct](CODE_OF_CONDUCT.md) before you open a pull request.

## License

Apache-2.0. See [LICENSE](LICENSE).
