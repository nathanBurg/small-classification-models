# DINOv2 linear probe

Frozen class token and L-BFGS logistic regression, via `scm.bench.dinov2_probe` directly. The recipe, the C grid, and the defaults the paper does not state are there. Paper accuracy is copied from the config baseline. The test-prediction hash is `predictions_sha256` on the run record.

Pass/fail uses [plus or minus 1.0 accuracy point].


| dataset | ours | paper | delta_pt | result |
| --- | --- | --- | --- | --- |
| `reference/dinov2_cifar10` | 0.9706 [cfg:reference/dinov2_cifar10@db205edf9bc3b2bc2828e2a4f90ccbf700144d51 · run:bench-20261029T053905Z-db205ed--reference_dinov2_cifar10 · trial:lbfgs] | 0.977 [src:arXiv 2304.07193 (DINOv2, TMLR 01/2024) Table 8 (C10)] | -0.64 [cfg:reference/dinov2_cifar10@db205edf9bc3b2bc2828e2a4f90ccbf700144d51 · run:bench-20261029T053905Z-db205ed--reference_dinov2_cifar10 · trial:lbfgs] | pass [cfg:reference/dinov2_cifar10@db205edf9bc3b2bc2828e2a4f90ccbf700144d51 · run:bench-20261029T053905Z-db205ed--reference_dinov2_cifar10 · trial:lbfgs] |
| `reference/dinov2_oxford_pets` | 0.9490 [cfg:reference/dinov2_oxford_pets@db205edf9bc3b2bc2828e2a4f90ccbf700144d51 · run:bench-20261029T053905Z-db205ed--reference_dinov2_oxford_pets · trial:lbfgs] | 0.951 [src:arXiv 2304.07193 (DINOv2, TMLR 01/2024) Table 8 (Pets)] | -0.20 [cfg:reference/dinov2_oxford_pets@db205edf9bc3b2bc2828e2a4f90ccbf700144d51 · run:bench-20261029T053905Z-db205ed--reference_dinov2_oxford_pets · trial:lbfgs] | pass [cfg:reference/dinov2_oxford_pets@db205edf9bc3b2bc2828e2a4f90ccbf700144d51 · run:bench-20261029T053905Z-db205ed--reference_dinov2_oxford_pets · trial:lbfgs] |
| `reference/dinov2_dtd` | 0.8045 [cfg:reference/dinov2_dtd@db205edf9bc3b2bc2828e2a4f90ccbf700144d51 · run:bench-20261029T053905Z-db205ed--reference_dinov2_dtd · trial:lbfgs] | 0.806 [src:arXiv 2304.07193 (DINOv2, TMLR 01/2024) Table 8 (DTD)] | -0.15 [cfg:reference/dinov2_dtd@db205edf9bc3b2bc2828e2a4f90ccbf700144d51 · run:bench-20261029T053905Z-db205ed--reference_dinov2_dtd · trial:lbfgs] | pass [cfg:reference/dinov2_dtd@db205edf9bc3b2bc2828e2a4f90ccbf700144d51 · run:bench-20261029T053905Z-db205ed--reference_dinov2_dtd · trial:lbfgs] |
