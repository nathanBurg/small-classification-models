# G6 baseline stand-in

Status: sweep finished on CPU.

Public stand-in. The stated G6 target is about 93% accuracy,
a ~255 KB head, and ~31 ms CPU (recorded in
`benchmarks/configs/reference/g6_oxford_pets_500.yaml`). That 93% is a
different deployment and not this dataset.

## Dataset

- Hugging Face: `timm/oxford-iiit-pet` @ `089695c834a7deb60505b7cc506672db1c31a6aa`
- Classes: 37 (Oxford-IIIT Pets has 37)
- Images in this run: 7349 (train 3680 / test 3669)
- Official card sizes: train 3680 / test 3669
- Selection: `official`
- Holdout split: the official Hugging Face train/test assignment, stored in
  `holdout.json` and written to `splits/holdout.parquet`. It is not a
  generated fraction. CV is 5 stratified folds on the official train pool
  (`SeededStratifiedFolds`, shuffle, seed 0). The manifest source
  for the holdout is `items_split_column`.
- Licence: CC BY-SA 4.0 (`cc-by-sa-4.0` on the dataset card). Local benchmark
  use is allowed. Attribution: O. M. Parkhi, A. Vedaldi, A. Zisserman,
  C. V. Jawahar, "Cats and Dogs", CVPR 2012. Share-alike applies if the
  images or a derivative dataset are redistributed. Images are not committed.
- The VGG upstream page was not re-checked (Wave 1 fetch was blocked).
  This note follows the Hugging Face dataset card.

## Encoder

- Name: `dinov2-small`
- Model: `facebook/dinov2-small` @ `ed25f3a31f01632728cabb09d1542f84ab7b0056`
- Pooling: `pooler` (the `app_baseline` preset's pooling, passed to `get_encoder`). Dim 384.
- Cache / encoder fingerprint: `d848696b6344ec278a7d1309e7cdbcc84c6b0cb6e7791de2596f323c733c5c67`
- `Sweeper.from_preset('app_baseline')` was called with no `fingerprints=`
  argument. The sweeper derived the digest with
  `get_encoder(encoder_id, pooling=pooling).spec.fingerprint()`, the same
  call `encoders/golden.py` makes. An explicit `fingerprints=` map still
  wins. More than one encoder and no fingerprint still raises.

## Recipe

- Import: `import_folder` on the class folders. Embed: `embed_dataset`.
- Folds: `SeededStratifiedFolds`, `5` splits, seed 0, shuffle on,
  train pool only. The old app used `StratifiedKFold(5)` without shuffle.
- Sweep: `Sweeper.from_preset('app_baseline').fit` with `data`, `folds`, and
  `metrics` omitted, then the same preset with `l2=False`. The preset is one
  SVC point (`C=10`, `probability=True`, `l2_normalize` on by default). That
  is not the 90-combo grid from the former Wave 1 research notes. scikit-learn 1.9 warns that
  `SVC(probability=True)` is deprecated and scheduled for removal in 1.11.
  The project cap is still `<1.11`.
- CV accuracy is the mean across folds. The ± value is `cv_metrics_std`
  (population std, ddof=0). `n_folds` is `cv_metrics_n_folds['accuracy']`.
  Holdout accuracy is the official test split.

## Targets

| metric | target |
| --- | --- |
| accuracy | 0.93 (~93%) |
| head bytes (KB = 1000) | 255000 |
| head bytes (KiB = 1024) | 261120 |
| end-to-end CPU latency | 31 ms p50 |

## Results

G6's ~93% is the comparison column. It is a different deployment.

| run | l2 | CV accuracy (mean ± std) | n_folds | holdout accuracy | holdout − 0.93 |
| --- | --- | --- | --- | --- | --- |
| app_baseline | true | 0.9644 ± 0.0063 | 5 | 0.9542 | +0.0242 |
| app_baseline, l2 off | false | 0.9652 ± 0.0062 | 5 | 0.9548 | +0.0248 |

Against 0.93: l2 on CV +0.0344, holdout +0.0242; l2 off CV +0.0352, holdout +0.0248.

## Leaderboard

Each table is `SweepResult.leaderboard`. Score is min-max over that
sweep's objectives. One trial has span 0, so its score is 0. Primary
is the CV metric.

### app_baseline

Primary metric: `accuracy`. Best trial: `t-0000`.

| rank | trial_id | status | score | primary | primary_std | pareto | family | accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | t-0000 | ok | 0.0 | 0.9644021739130435 | 0.006337991190049236 | true | svc | 0.9644021739130435 |

### app_baseline, l2 off

Primary metric: `accuracy`. Best trial: `t-0000`.

| rank | trial_id | status | score | primary | primary_std | pareto | family | accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | t-0000 | ok | 0.0 | 0.9652173913043478 | 0.006232252685423758 | true | svc | 0.9652173913043478 |

## Wall clock

| stage | seconds |
| --- | --- |
| fetch | 18.16 |
| import_folder | 2.66 |
| embed | 192.36 |
| folds | 0.20 |
| sweep l2 on | 28.07 |
| sweep l2 off | 23.87 |

Embed rate: 26.2 ms/image, including weight load.

18.16s is the span from the first image file to holdout.json (7349 files). The same process indexed the train and test parquet shards before the first image; that prefix was not timed separately.

## Reproduce

An earlier Python implementation (not included) ran this benchmark.

The benchmark ran on CPU. Data, embeddings, and sweep logs stay outside the repo.
