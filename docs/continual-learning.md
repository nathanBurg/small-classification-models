# Continual learning with disposable heads

## What it shows

Your agent relabels examples as new classes appear, refits a small classifier on CPU,
and can swap it in after checking held-out accuracy. The encoder stays frozen.
SCM keys embeddings by content, so changing a label lets your agent reuse the
same vector. Only new content needs another encoder pass.

This example simulates arrivals by revealing labels in rounds. It sorts class
names, divides them into equal groups, and introduces one group per round.
Your agent keeps K randomly selected training items per new class and fits
SCM's logistic regression head from scratch on all labels kept so far.
Each round compares this disposable head with the original head and a fresh
head trained on every training item from the classes seen so far.

## Prepare the dataset and cache

From the repository root, put your labeled text in `messages.jsonl` with string
fields `text`, `label`, and `split` (`train` or `test`). Keep duplicate content
on the same side of the split. Place `minilm-l6.onnx` and `tokenizer.json` in
`./minilm-l6` as described in [Encoders](encoders.md). Use a fresh cache root
for this encoder.

```bash
cargo build --offline --locked -p scm-cli
export PATH="$PWD/target/debug:$PATH"
scm dataset import ./messages.jsonl --task classification --split-column split --out ./dataset
scm embed ./dataset --encoder minilm-l6 --model-dir ./minilm-l6 --device cpu --cache ./cache
```

The example joins `items.parquet` to the single encoder under `--cache` by
`content_sha256`. It skips excluded items and validation rows. Without an
imported `split` column it uses `splits/holdout.parquet` if present. Otherwise
it reserves a seeded fifth of each class (rounded up) for testing once, before
sampling labels. Each class needs at least K training items and one test item.

## Run

Choose a round count that evenly divides the class count. The command shows
the defaults for rounds, K and seed. With only one class in the first round,
both heads predict that class and record zero fit time.

```bash
cargo run --release --offline --locked -p scm-cli --example continual_learning -- \
  --dataset ./dataset --cache ./cache --rounds 10 --labels-per-class 20 --seed 0 --out ./continual
```

## JSON log

`rounds.jsonl` contains one object per round. Accuracies are fractions of
held-out items classified correctly. Times measure wall-clock seconds inside
the CPU trainer, excluding cache reads, sample preparation and holdout scoring.

| Field | Meaning |
| --- | --- |
| `round` | Round number starting at 1 |
| `new_classes` | Array of class names introduced this round |
| `labels_added` | Training labels added to the disposable head this round |
| `total_labels` | Cumulative training labels for the disposable head |
| `refit_seconds` | Disposable head fit time |
| `acc_current_group` | Disposable head accuracy on the new classes |
| `acc_earlier_groups` | Accuracy on all earlier classes, null in round 1 |
| `acc_seen` | Accuracy on all classes introduced through this round |
| `baseline_never_retrained_acc_seen` | Round-1 disposable head accuracy on all seen classes |
| `baseline_full_retrain_acc_seen` | Full retrain accuracy on all seen classes |
| `baseline_full_retrain_labels` | All training items from seen classes |
| `baseline_full_retrain_refit_seconds` | Full head fit time |

`machine.json` records OS, architecture, CPU model, logical cores, total RAM
in bytes, SCM version and encoder name. Unavailable hardware fields read `unknown`.

## Read the plot

In `plot.svg`, compare the solid disposable line with the dashed full retrain
line and the fit times beneath each round. The dotted line shows the cost of
keeping a head that can only predict the first group. Before swapping heads,
compare this round's `acc_earlier_groups` with the previous round's `acc_seen`.
A drop means accuracy fell on the same held-out items.

The head adapts only to drift the frozen encoder can represent. If the encoder
maps distinct classes to indistinguishable vectors, refitting cannot separate them.

## Results (one CPU run on CIFAR-100)

These results come from one run on CIFAR-100 (single seed, `--seed 0`).

CIFAR-100 (Hugging Face `uoft-cs/cifar100`), class-incremental over its 100 fine classes,
10 classes per round. Subsample: 100 of the 500 official training images per class
(10,000 train images) and 50 of the 100 official test images per class, drawn per class
with `random.Random(0).shuffle`. The official training split is `train` and the official
test split is `test` (held out, never trained on). One held-out image was byte-identical
to a training image and was dropped, leaving 4,999 held-out images. Encoder:
`dinov2-small` (frozen, 384-d), embedded on CPU. Settings: `--rounds 10 --labels-per-class 20 --seed 0`,
so the disposable head uses 20 labels per seen class.

Machine (`machine.json`): Intel(R) Xeon(R) Processor, 8 logical cores, 16 GB RAM
(16,779,681,792 bytes), Linux x86_64 (Debian 13).

In a deployed system, each example is embedded once, when it is ingested, and its
vector is stored by ID. The learning loop never touches the encoder: each round
fetches the vectors for the labeled IDs and refits a small disposable head. That is
the only cost the refit times below measure. (For this benchmark the 14,999 images
were embedded in one batch up front, at 8.6 images/s on CPU.)

| Round | Total labels | Refit (s) | Disposable acc_seen | Never retrained acc_seen | Full retrain acc_seen | Full retrain labels | Full retrain refit (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 200 | 0.04 | 95.2% | 95.2% | 96.2% | 1000 | 0.29 |
| 2 | 400 | 0.21 | 89.8% | 47.5% | 92.6% | 2000 | 0.99 |
| 3 | 600 | 0.46 | 87.9% | 31.7% | 90.5% | 3000 | 2.74 |
| 4 | 800 | 0.68 | 84.8% | 23.8% | 88.6% | 4000 | 5.75 |
| 5 | 1000 | 1.08 | 84.0% | 19.0% | 87.3% | 5000 | 8.50 |
| 6 | 1200 | 1.85 | 81.7% | 15.8% | 85.3% | 6000 | 21.06 |
| 7 | 1400 | 2.21 | 80.3% | 13.6% | 83.7% | 7000 | 24.60 |
| 8 | 1600 | 2.93 | 78.3% | 11.9% | 82.4% | 8000 | 41.70 |
| 9 | 1800 | 3.73 | 78.3% | 10.6% | 82.4% | 9000 | 51.38 |
| 10 | 2000 | 5.40 | 77.1% | 9.5% | 81.6% | 10000 | 65.78 |

![Accuracy on seen classes per round, with disposable and full refit times](continual-learning-plot.svg)

After all 10 rounds, your agent has a head over all 100 classes trained on 2,000
labels that scores 77.1% on the held-out images, against 81.6% for a head refit on
all 10,000 training images of those classes, and 9.5% for the head that was never
retrained. The disposable head refit in 5.4 s versus 65.8 s for the full retrain.
The encoder stays frozen; each round replaces the small head with a new disposable
model in seconds on CPU.
