# Segmentation (preview)

SCM can train and run a small semantic segmentation model on top of frozen image encoders.
Each image goes through a frozen DINOv2 encoder once. The encoder's 16 x 16 grid of patch
embeddings is cached, and the usual sweep trains a small classical head (logistic
regression, ridge, kNN, SVC, trees, ...) that labels every patch. `scm predict` then turns
the patch scores into a full-size mask PNG. Nothing in the encoder is fine-tuned.

This is a preview. The command surface is limited to import, embed, sweep and predict:
`scm evaluate`, `scm export`, `scm serve`, `scm retrain` and `scm learning-curve` report
`NOT_IMPLEMENTED` for segmentation models.

## Four commands

Run from the repository root (the encoder registry defaults to `contracts/encoders.json`).
The dataset folder has `images/<id>.jpg|png`, `masks/<id>.png` and a `classes.json`.
Mask pixels hold the class index; 255 means "ignore".

```bash
scm encoders pull dinov2-small
scm dataset import ./pets_train --task segmentation --out ./ds
scm embed ./ds --encoder dinov2-small --model-dir ~/.cache/scm/encoders/dinov2-small
scm sweep ./ds --out ./run --folds 3
scm predict --model ./run/model --cache ~/.cache/scm/embeddings --out ./masks
```

(`scm encoders pull` is a one-time download; the other four are the pipeline.)

- `scm dataset import --task segmentation` reads the folder and records `class_map` and
  `ignore_index` in `dataset.json`.
- `scm embed` stores one flattened patch grid per image in the embedding cache
  (`SCM_CACHE_DIR`, otherwise `~/.cache/scm/embeddings`) and a label row per image.
- `scm sweep` uses image-grouped folds, so all patches of one image stay in the same fold,
  and ranks trials by mean IoU (`--optimize-for miou` is the only objective). It writes
  `run/sweep/` and `run/model/`.
- `scm predict` writes `masks/masks/<id>.png` (8-bit grayscale, original image size, pixel
  value = original class index) and `masks/predictions.json` with per-image class fractions.
  To score images that were not in the sweep, embed them (any dataset folder works) and
  pass `--keys FILE` with their `content_sha256` values. See the
  [CLI guide](cli.md#segmentation-masks) for the exact `--out` rules.

## Known limitation

The SVC head's kernel cache is capped at 200 MiB (about 7,240 patch rows). With the
16 x 16 grid reduced to 64 training rows per image, a training set above roughly 113 images
can make the final SVC refit fail with `TRAIN_FAILED` even when SVC wins cross-validation.
Until this is fixed, keep segmentation training sets at about 110 images or fewer.

## Example: Oxford-IIIT Pet foreground / background

Previews of held-out images (left to right: image, ground-truth trimap, `scm predict` mask):

![Abyssinian cat](assets/segmentation/pets_preview_1.png)
![Pug](assets/segmentation/pets_preview_2.png)
![Great Pyrenees](assets/segmentation/pets_preview_3.png)
![Abyssinian cat](assets/segmentation/pets_preview_4.png)

The four images are at the 12th, 40th, 65th and 92nd percentile of per-image pet IoU on the
held-out set, not hand-picked best cases.

Setup: trimap value 1 (pet) became class 1, 2 (background) became class 0, and 3
(the unlabeled border) became 255 (ignored). 111 training images (3 per breed, 37 breeds)
and 74 held-out images (2 per breed), sampled with a fixed seed, no overlap.

| Measurement | Value |
| --- | --- |
| Encoder | `dinov2-small`, frozen, 16 x 16 patch grid |
| Winning head | SVC, chosen by 3-fold image-grouped CV |
| CV mIoU (training set, 16 x 16 patch labels) | 0.889 |
| Held-out mIoU (74 images, original pixels, border ignored) | 0.959 (background 0.974, pet 0.945) |
| Held-out pixel accuracy | 0.982 |
| `embed` (111 images) | 13 s |
| `sweep` (9 model families, 3 folds) | 88 s |
| `predict` (74 images) | 6 s |
| Head size (`model/head.safetensors`) | 2.2 MB |

All timings are CPU only (8-core Intel Xeon, no GPU), release build, warm encoder cache.
The CV number is scored on the coarse patch grid, so it is lower than the held-out number
measured on full-resolution pixels. It is a small sample, not a benchmark.

Dataset: [The Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/),
O. M. Parkhi, A. Vedaldi, A. Zisserman and C. V. Jawahar, *Cats and Dogs*, IEEE Conference
on Computer Vision and Pattern Recognition, 2012. The dataset is available under the
[Creative Commons Attribution-ShareAlike 4.0 International License](https://creativecommons.org/licenses/by-sa/4.0/);
the copyright of the images remains with their original owners. The preview images in
`docs/assets/segmentation/` contain Oxford-IIIT Pet photos and trimaps and are shared under
the same CC BY-SA 4.0 license. The SCM source code remains Apache-2.0.
