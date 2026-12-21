# Continual learning with disposable heads

## What it shows

Your agent labels new examples as new classes appear, refits a small classifier on
CPU, and can swap it in after checking held-out accuracy. The encoder stays frozen.
Each example is embedded once, when it is ingested, and its vector is stored by ID.
SCM keys embeddings by content, so changing a label lets your agent reuse the same
vector. The learning side only fetches stored vectors by ID and refits the head.

SCM models are disposable: a head is cheap enough to throw away and refit whenever
new labels arrive. This example simulates arrivals by revealing labels in rounds.
It sorts class names, divides them into equal groups, and introduces one group per
round. Your agent keeps K randomly selected training items per new class and fits
SCM's logistic regression head from scratch on all labels kept so far.
Each round compares this disposable head with the original head and a fresh
head trained on every training item from the classes seen so far.

Across 5 seeds, a disposable head refit on 20 labels per class ends within about
4 points of a full retrain on CIFAR-100 and within about 2.5 points on CLINC150,
in seconds on CPU. At the same number of labels, the disposable head and a full
retrain match, so the remaining gap comes from label count.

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

Two optional flags support the multi-seed study below. Without them the example
behaves exactly as before.

- `--shuffle-classes` shuffles the class arrival order with the seed, instead of
  sorting class names.
- `--sweep 5,10,20,50,100` refits a head on the final round's classes with each
  listed number of labels per class and writes `sweep.jsonl` (`labels_per_class`,
  `labels`, `acc_all`, `refit_seconds`).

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

## Results over 5 seeds (CPU)

Every number below is a mean ± sd over 5 seeds (seeds 0–4). In a deployed system,
each example is embedded once, when it is ingested, and its vector is stored by ID.
The learning loop never touches the encoder: each round fetches the vectors for the
labeled IDs and refits a small disposable head. The refit times measure only that
head fit. Timings are approximate, because other jobs shared the machine.

Machine (`machine.json`): Intel(R) Xeon(R) Processor, 8 logical cores, 16 GB RAM
(16,779,681,792 bytes), Linux x86_64.

### Datasets

| Setup | Dataset | Encoder | Classes | Rounds | Train | Test (scored) | Validation (unused) | Class order |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| CIFAR-100, sorted | `uoft-cs/cifar100` @ `aadb3af7` | `dinov2-small` (frozen, 384-d) | 100 | 10 | 10,000 | 4,997 | none | sorted by name, as shipped |
| CIFAR-100, shuffled | same | `dinov2-small` | 100 | 10 | 10,000 | 4,997 | none | shuffled per seed |
| CLINC150, sorted | `clinc/clinc_oos`, config `plus`, @ `155b9c71` | `minilm-l6` (frozen, 384-d) | 150 | 15 | 15,000 | 4,288 | 2,877 | sorted by name |

- **CIFAR-100** license: the Hugging Face dataset card lists the license as unknown.
  The subsample keeps 100 of the 500 official training images and 50 of the 100
  official test images per class, drawn per class with `random.Random(0).shuffle`.
  The official training split is `train` and the official test split is `test`.
- **CLINC150** license: CC BY 3.0. The `oos` (out-of-scope) class is excluded,
  leaving the 150 intent classes, 10 new classes per round.

The shipped example sorts class names, so the seed changes only which 20 labels
per class are kept. The shuffled setup also varies the order in which classes arrive.

### Final round

| Setup | Disposable head, 20 labels/class | Full retrain, all labels | Never retrained | Full − disposable | Disposable refit | Full refit |
| --- | --- | --- | --- | --- | --- | --- |
| CIFAR-100, sorted (round 10) | 77.55 ± 0.52% (2,000 labels) | 81.56 ± 0.03% (10,000 labels) | 9.53 ± 0.07% | 4.01 ± 0.51 pts | 5.5 ± 0.6 s | 66.7 ± 0.8 s |
| CIFAR-100, shuffled (round 10) | 77.55 ± 0.52% (2,000 labels) | 81.57 ± 0.02% (10,000 labels) | 9.46 ± 0.36% | 4.02 ± 0.51 pts | 6.0 ± 0.8 s | 68.2 ± 1.6 s |
| CLINC150, sorted (round 15) | 92.66 ± 0.38% (3,000 labels) | 95.03 ± 0.00% (15,000 labels) | 6.67 ± 0.02% | 2.37 ± 0.38 pts | 8.7 ± 1.2 s | 51.7 ± 2.9 s |

Per-seed final disposable accuracy: CIFAR-100 77.07, 77.69, 76.97, 77.89, 78.17
(the same for sorted and shuffled order, because the final round has seen every
class); CLINC150 92.23, 92.35, 92.68, 92.91, 93.14.

The earlier single run (CIFAR-100, seed 0, before the near-duplicate check below,
4,999 test images) scored 77.1% for the disposable head and 81.6% for the full
retrain. It still reproduces with the default flags.

![Accuracy on seen classes by round, mean of 5 seeds with ±1 sd bands](assets/continual-learning-5seed.png)

### Refit time

Final-round refit times are approximate (mean ± sd over 5 seeds on a shared Linux
machine with an Intel Xeon, 8 logical cores and 16 GB RAM).

| Setup | Disposable head refit (s) | Full retrain (s) | Speedup |
| --- | --- | --- | --- |
| CIFAR-100 sorted, round 10 | 5.54 ± 0.56 | 66.74 ± 0.83 | 12.0x |
| CIFAR-100 shuffled, round 10 | 6.04 ± 0.78 | 68.18 ± 1.60 | 11.3x |
| CLINC150, round 15 | 8.72 ± 1.15 | 51.71 ± 2.93 | 5.9x |

![Accuracy and refit time per round](assets/continual-learning-accuracy-and-time.png)

Top row: accuracy per round. Bottom row: refit time per round (log scale). Bands show ±1 sd over 5 seeds.

SCM embeds each example once at ingestion. Refits use only the stored embeddings
fetched by ID, and fetching takes under 0.1% of fit time. On an Apple M5 Max,
fitting the logistic-regression head took about 1 s at 1,000 vectors, 16–25 s at
10,000 and 141–226 s at 100,000 (mean of 3 runs). Refits are fast up to roughly
10,000 labeled vectors today. Work on faster fits for larger sets is underway.

### Equal label budget

The disposable head and the full retrain use the same trainer: SCM's logistic
regression, fit from scratch on the stored embeddings of the labeled rows. They
differ only in how many labels they use, 20 per class versus every training row.
A full retrain on the same 20 labels per class is therefore the same fit as the
disposable head. The sweep confirms it: at 20 labels per class, the sweep accuracy
equals the final-round disposable accuracy exactly, for every seed in every setup.

**At the same labels, the disposable head and a full retrain match (gap 0.00
points).** The gap to a full retrain on all labels (about 4 points on CIFAR-100,
about 2.4 on CLINC150) comes from label count, not from refitting versus
retraining. The disposable head's advantage is refit speed and cost: at the final
round it refits in about 6 s versus about 67 s on CIFAR-100, and about 9 s versus
about 52 s on CLINC150.

### Label-count sweep at the final round

| Labels per class | CIFAR-100 labels | CIFAR-100, sorted | CIFAR-100, shuffled | CLINC150 labels | CLINC150 |
| ---: | ---: | --- | --- | ---: | --- |
| 5 | 500 | 69.11 ± 0.55% | 69.11 ± 0.55% | 750 | 86.60 ± 1.29% |
| 10 | 1,000 | 74.06 ± 0.63% | 74.06 ± 0.63% | 1,500 | 90.29 ± 0.51% |
| 20 | 2,000 | 77.55 ± 0.52% | 77.55 ± 0.52% | 3,000 | 92.66 ± 0.38% |
| 50 | 5,000 | 80.28 ± 0.49% | 80.28 ± 0.49% | 7,500 | 94.39 ± 0.24% |
| 100 (all) | 10,000 | 81.56 ± 0.03% | 81.57 ± 0.02% | 15,000 | 95.03 ± 0.00% |

Accuracy rises steadily with labels per class and reaches the full retrain when
every training row is labeled. On CIFAR-100, going from 20 to 50 labels per class
recovers about 2.7 of the 4.0 point gap.

### Per round

CIFAR-100, sorted class order:

| Round | Disposable labels | Disposable acc | Full retrain labels | Full retrain acc | Never retrained acc | Disposable refit (s) | Full refit (s) |
| ---: | ---: | --- | ---: | --- | --- | --- | --- |
| 1 | 200 | 95.62 ± 0.66 | 1000 | 96.18 ± 0.00 | 95.62 ± 0.66 | 0.05 ± 0.01 | 0.31 ± 0.01 |
| 2 | 400 | 91.10 ± 0.85 | 2000 | 92.59 ± 0.00 | 47.72 ± 0.33 | 0.22 ± 0.05 | 1.17 ± 0.34 |
| 3 | 600 | 87.92 ± 0.32 | 3000 | 90.45 ± 0.00 | 31.79 ± 0.22 | 0.49 ± 0.23 | 3.46 ± 1.80 |
| 4 | 800 | 85.70 ± 0.79 | 4000 | 88.59 ± 0.00 | 23.83 ± 0.16 | 0.75 ± 0.32 | 6.78 ± 2.45 |
| 5 | 1000 | 84.32 ± 0.41 | 5000 | 87.27 ± 0.00 | 19.06 ± 0.13 | 0.99 ± 0.11 | 9.76 ± 2.83 |
| 6 | 1200 | 82.18 ± 0.48 | 6000 | 85.25 ± 0.00 | 15.89 ± 0.11 | 2.11 ± 0.38 | 21.65 ± 1.18 |
| 7 | 1400 | 80.87 ± 0.46 | 7000 | 83.67 ± 0.00 | 13.62 ± 0.09 | 2.59 ± 0.44 | 27.61 ± 4.25 |
| 8 | 1600 | 78.86 ± 0.42 | 8000 | 82.39 ± 0.00 | 11.91 ± 0.08 | 3.54 ± 0.99 | 46.78 ± 12.66 |
| 9 | 1800 | 78.73 ± 0.47 | 9000 | 82.43 ± 0.00 | 10.59 ± 0.07 | 5.12 ± 2.06 | 57.07 ± 6.13 |
| 10 | 2000 | 77.55 ± 0.52 | 10000 | 81.56 ± 0.03 | 9.53 ± 0.07 | 5.54 ± 0.56 | 66.74 ± 0.83 |

CIFAR-100, shuffled class order:

| Round | Disposable labels | Disposable acc | Full retrain labels | Full retrain acc | Never retrained acc | Disposable refit (s) | Full refit (s) |
| ---: | ---: | --- | ---: | --- | --- | --- | --- |
| 1 | 200 | 94.59 ± 3.56 | 1000 | 95.03 ± 3.24 | 94.59 ± 3.56 | 0.07 ± 0.02 | 0.40 ± 0.17 |
| 2 | 400 | 91.30 ± 1.76 | 2000 | 92.96 ± 2.00 | 47.28 ± 1.80 | 0.27 ± 0.10 | 1.47 ± 0.49 |
| 3 | 600 | 89.90 ± 1.11 | 3000 | 91.37 ± 1.07 | 31.53 ± 1.21 | 0.61 ± 0.46 | 4.68 ± 2.88 |
| 4 | 800 | 87.41 ± 0.91 | 4000 | 89.67 ± 1.25 | 23.65 ± 0.91 | 1.09 ± 0.68 | 9.30 ± 7.00 |
| 5 | 1000 | 85.02 ± 1.47 | 5000 | 87.87 ± 1.34 | 18.91 ± 0.73 | 1.83 ± 1.28 | 16.81 ± 11.06 |
| 6 | 1200 | 83.27 ± 1.24 | 6000 | 86.59 ± 1.07 | 15.76 ± 0.60 | 2.60 ± 1.18 | 25.30 ± 12.85 |
| 7 | 1400 | 82.03 ± 1.35 | 7000 | 85.47 ± 1.09 | 13.51 ± 0.52 | 3.50 ± 1.98 | 37.80 ± 23.34 |
| 8 | 1600 | 80.30 ± 1.08 | 8000 | 83.91 ± 0.93 | 11.82 ± 0.45 | 3.36 ± 1.24 | 44.71 ± 15.20 |
| 9 | 1800 | 78.93 ± 1.01 | 9000 | 82.64 ± 0.86 | 10.51 ± 0.40 | 4.40 ± 1.06 | 50.56 ± 7.54 |
| 10 | 2000 | 77.55 ± 0.52 | 10000 | 81.57 ± 0.02 | 9.46 ± 0.36 | 6.04 ± 0.78 | 68.18 ± 1.60 |

CLINC150, sorted class order:

| Round | Disposable labels | Disposable acc | Full retrain labels | Full retrain acc | Never retrained acc | Disposable refit (s) | Full refit (s) |
| ---: | ---: | --- | ---: | --- | --- | --- | --- |
| 1 | 200 | 98.96 ± 0.24 | 1000 | 98.62 ± 0.00 | 98.96 ± 0.24 | 0.03 ± 0.00 | 0.21 ± 0.00 |
| 2 | 400 | 97.43 ± 0.50 | 2000 | 98.11 ± 0.00 | 49.06 ± 0.12 | 0.15 ± 0.01 | 0.81 ± 0.01 |
| 3 | 600 | 94.50 ± 0.64 | 3000 | 97.38 ± 0.00 | 32.61 ± 0.08 | 0.39 ± 0.03 | 1.96 ± 0.33 |
| 4 | 800 | 95.02 ± 0.77 | 4000 | 97.48 ± 0.00 | 24.80 ± 0.06 | 0.77 ± 0.14 | 4.07 ± 0.61 |
| 5 | 1000 | 95.22 ± 0.53 | 5000 | 97.27 ± 0.00 | 19.99 ± 0.05 | 1.06 ± 0.07 | 5.10 ± 0.08 |
| 6 | 1200 | 95.15 ± 0.51 | 6000 | 97.19 ± 0.00 | 16.73 ± 0.04 | 1.59 ± 0.11 | 7.90 ± 0.25 |
| 7 | 1400 | 95.28 ± 0.44 | 7000 | 97.19 ± 0.00 | 14.36 ± 0.04 | 2.05 ± 0.08 | 10.81 ± 1.53 |
| 8 | 1600 | 95.50 ± 0.32 | 8000 | 97.13 ± 0.00 | 12.62 ± 0.03 | 2.84 ± 0.49 | 11.59 ± 0.80 |
| 9 | 1800 | 95.12 ± 0.36 | 9000 | 96.68 ± 0.00 | 11.18 ± 0.03 | 3.13 ± 0.16 | 15.29 ± 2.11 |
| 10 | 2000 | 94.28 ± 0.37 | 10000 | 95.95 ± 0.00 | 10.08 ± 0.02 | 4.28 ± 0.45 | 17.15 ± 0.49 |
| 11 | 2200 | 93.82 ± 0.38 | 11000 | 95.59 ± 0.00 | 9.15 ± 0.02 | 4.48 ± 0.31 | 25.85 ± 0.93 |
| 12 | 2400 | 93.50 ± 0.20 | 12000 | 95.73 ± 0.00 | 8.36 ± 0.02 | 5.29 ± 0.46 | 31.58 ± 0.86 |
| 13 | 2600 | 93.12 ± 0.33 | 13000 | 95.47 ± 0.00 | 7.72 ± 0.02 | 6.37 ± 1.15 | 39.67 ± 2.07 |
| 14 | 2800 | 93.14 ± 0.26 | 14000 | 95.60 ± 0.00 | 7.14 ± 0.02 | 7.07 ± 0.42 | 45.82 ± 1.39 |
| 15 | 3000 | 92.66 ± 0.38 | 15000 | 95.03 ± 0.00 | 6.67 ± 0.02 | 8.72 ± 1.15 | 51.71 ± 2.93 |

Accuracies are percentages, mean ± sd over 5 seeds.

### Split and near-duplicate checks

Train, validation and test were checked for overlap by exact content hash, by
decoded pixels (CIFAR-100) or normalized text (CLINC150), and by embedding cosine
similarity above 0.98. Overlapping rows were dropped from the later split, and the
checks were repeated afterwards.

- **CIFAR-100.** One held-out image byte-identical to a training image had already
  been removed, leaving 4,999 test images. The new check found 0 exact overlaps by
  content hash or decoded pixels, but 2 test images with cosine above 0.98 to a
  training image. Both were dropped, leaving 4,997 test images.
- **CLINC150.** Before import, 5 exact-duplicate rows crossed splits (3 validation,
  2 test); they were dropped, keeping the training copy. After import, 210 test rows
  and 120 validation rows were dropped for normalized-text or cosine overlap with an
  earlier split. This left 15,000 training, 2,877 validation and 4,288 test rows.
- After dropping, every check found 0 overlaps between train and test, train and
  validation, and validation and test. Validation rows are never trained or scored on.

### Reproduce

Build the example, then run each seed. Replace the dataset and cache paths with
your imported dataset and its embedding cache.

```bash
cargo build --release --offline --locked -p scm-cli --example continual_learning
EX=./target/release/examples/continual_learning

# CIFAR-100, sorted class order (the shipped default)
for s in 0 1 2 3 4; do
  $EX --dataset ./cifar100-dataset --cache ./cifar100-cache --rounds 10 \
    --labels-per-class 20 --seed $s --sweep 5,10,20,50,100 --out ./cl/cifar-sorted-seed$s
done

# CIFAR-100, shuffled class order
for s in 0 1 2 3 4; do
  $EX --dataset ./cifar100-dataset --cache ./cifar100-cache --rounds 10 \
    --labels-per-class 20 --seed $s --sweep 5,10,20,50,100 --shuffle-classes \
    --out ./cl/cifar-shuffled-seed$s
done

# CLINC150, sorted class order
for s in 0 1 2 3 4; do
  $EX --dataset ./clinc150-dataset --cache ./clinc150-cache --rounds 15 \
    --labels-per-class 20 --seed $s --sweep 5,10,20,50,100 --out ./cl/clinc-sorted-seed$s
done
```

Rows dropped by the overlap checks are listed in the dataset's `excluded.txt`,
which the example skips. The original single run is the CIFAR-100 sorted command
with `--seed 0` and no `--sweep`, on the dataset before the two near-duplicate
test images were dropped.

### Limitations

- One encoder per modality (`dinov2-small` for images, `minilm-l6` for text).
- One protocol: class-incremental, with fixed groups of 10 new classes per round.
- CIFAR-100 is a subsample: 100 training and about 50 test images per class.
- Only 5 seeds.
- The CLINC150 cosine filter is strict: it removed about 4.7% of test rows,
  including paraphrases such as "set a 4 minute timer" and "set a 5 minute timer",
  which may make that test set slightly easier.
- No comparison with other continual-learning methods.
