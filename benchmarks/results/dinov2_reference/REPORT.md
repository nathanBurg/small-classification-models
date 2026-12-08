# SCM Benchmark Report — `dinov2_reference`

Every number below is inside a provenance tag, an `n/a (...)` reason, or inline code.
The machine table the runner wrote is `repro_report.md`. This file adds the digests, the
C values, the row counts, and the runtime notes that table left on the JSON record.

## 0. Run metadata

| field | value |
| --- | --- |
| Command | `scm bench repro benchmarks/configs/suites/dinov2_reference.yaml --tier full` |
| Git sha | `db205edf9bc3b2bc2828e2a4f90ccbf700144d51` |
| Run id | `bench-20261029T053905Z-db205ed` |
| Started | `2026-10-29T05:39:05Z` |
| Finished | `2026-10-29T17:13:51Z` |
| Wall clock | `11h35m` |
| Hardware | `box-8vcpu-x86_64`, `Intel(R) Xeon(R) Processor`, `x86_64`, `8` vCPU, `15 GB` RAM |
| Threads | `OMP_NUM_THREADS=8` `MKL_NUM_THREADS=8` `OPENBLAS_NUM_THREADS=8` `RAYON_NUM_THREADS=8` |
| Python | `3.12.15` |
| torch | `2.15.0+cpu` CPU wheel. The lockfile default is the CUDA wheel. |
| scikit-learn | `1.9.1` |
| transformers | `5.21.0` |
| numpy | `2.5.4` |
| Encoder | `dinov2-small` `facebook/dinov2-small` @ `ed25f3a31f01632728cabb09d1542f84ab7b0056` |
| Feature | `pooler` class token, L2 normalize off, seed `0` |
| Exit | `0` |
| Band | [plus or minus 1.0 accuracy point] |
| Published paths | `benchmarks/results/dinov2_reference` and `benchmarks/results/dinov2_reference/repro_report.md` |

## 1. Headline: SCM vs published

Primary metric is accuracy on the official test split. One seed (`0`). Encoder
`ViT-S/14` via `dinov2-small`, head L-BFGS logistic regression.

| dataset | ours | paper | delta_pt | result | best_c | predictions_sha256 |
| --- | --- | --- | --- | --- | --- | --- |
| `reference/dinov2_cifar10` | 0.9706 [cfg:reference/dinov2_cifar10@db205edf9bc3b2bc2828e2a4f90ccbf700144d51 · run:bench-20261029T053905Z-db205ed--reference_dinov2_cifar10 · trial:lbfgs] | 0.977 [src:arXiv 2304.07193 (DINOv2, TMLR 01/2024) Table 8 (C10)] | -0.64 [cfg:reference/dinov2_cifar10@db205edf9bc3b2bc2828e2a4f90ccbf700144d51 · run:bench-20261029T053905Z-db205ed--reference_dinov2_cifar10 · trial:lbfgs] | pass [cfg:reference/dinov2_cifar10@db205edf9bc3b2bc2828e2a4f90ccbf700144d51 · run:bench-20261029T053905Z-db205ed--reference_dinov2_cifar10 · trial:lbfgs] | `0.0005623413251903491` | `0a39b4d3d7bb03f50daa3da1562844eabbf59a621c94a655d8e330d419fdc719` |
| `reference/dinov2_oxford_pets` | 0.9490 [cfg:reference/dinov2_oxford_pets@db205edf9bc3b2bc2828e2a4f90ccbf700144d51 · run:bench-20261029T053905Z-db205ed--reference_dinov2_oxford_pets · trial:lbfgs] | 0.951 [src:arXiv 2304.07193 (DINOv2, TMLR 01/2024) Table 8 (Pets)] | -0.20 [cfg:reference/dinov2_oxford_pets@db205edf9bc3b2bc2828e2a4f90ccbf700144d51 · run:bench-20261029T053905Z-db205ed--reference_dinov2_oxford_pets · trial:lbfgs] | pass [cfg:reference/dinov2_oxford_pets@db205edf9bc3b2bc2828e2a4f90ccbf700144d51 · run:bench-20261029T053905Z-db205ed--reference_dinov2_oxford_pets · trial:lbfgs] | `10.0` | `ec9fb36b37cd77df2a76ec368ad1c932f97bd5c77d0570c5291d3ca39e563fc3` |
| `reference/dinov2_dtd` | 0.8045 [cfg:reference/dinov2_dtd@db205edf9bc3b2bc2828e2a4f90ccbf700144d51 · run:bench-20261029T053905Z-db205ed--reference_dinov2_dtd · trial:lbfgs] | 0.806 [src:arXiv 2304.07193 (DINOv2, TMLR 01/2024) Table 8 (DTD)] | -0.15 [cfg:reference/dinov2_dtd@db205edf9bc3b2bc2828e2a4f90ccbf700144d51 · run:bench-20261029T053905Z-db205ed--reference_dinov2_dtd · trial:lbfgs] | pass [cfg:reference/dinov2_dtd@db205edf9bc3b2bc2828e2a4f90ccbf700144d51 · run:bench-20261029T053905Z-db205ed--reference_dinov2_dtd · trial:lbfgs] | `0.001` | `54786fb587e5e3d8c52501b11e1b132a56c7d8bfb8226fcff0069a26fbcc9876` |

Full stored accuracies are `0.9706`, `0.9490324339056964`, and `0.8044752264251465`.
The table cells round the last two to `0.9490` and `0.8045`.

| dataset | n_train | n_val | n_test |
| --- | --- | --- | --- |
| `reference/dinov2_cifar10` | 50000 [cfg:reference/dinov2_cifar10@db205edf9bc3b2bc2828e2a4f90ccbf700144d51 · run:bench-20261029T053905Z-db205ed--reference_dinov2_cifar10 · trial:lbfgs] | 5000 [cfg:reference/dinov2_cifar10@db205edf9bc3b2bc2828e2a4f90ccbf700144d51 · run:bench-20261029T053905Z-db205ed--reference_dinov2_cifar10 · trial:lbfgs] | 10000 [cfg:reference/dinov2_cifar10@db205edf9bc3b2bc2828e2a4f90ccbf700144d51 · run:bench-20261029T053905Z-db205ed--reference_dinov2_cifar10 · trial:lbfgs] |
| `reference/dinov2_oxford_pets` | 3680 [cfg:reference/dinov2_oxford_pets@db205edf9bc3b2bc2828e2a4f90ccbf700144d51 · run:bench-20261029T053905Z-db205ed--reference_dinov2_oxford_pets · trial:lbfgs] | 368 [cfg:reference/dinov2_oxford_pets@db205edf9bc3b2bc2828e2a4f90ccbf700144d51 · run:bench-20261029T053905Z-db205ed--reference_dinov2_oxford_pets · trial:lbfgs] | 3669 [cfg:reference/dinov2_oxford_pets@db205edf9bc3b2bc2828e2a4f90ccbf700144d51 · run:bench-20261029T053905Z-db205ed--reference_dinov2_oxford_pets · trial:lbfgs] |
| `reference/dinov2_dtd` | 3746 [cfg:reference/dinov2_dtd@db205edf9bc3b2bc2828e2a4f90ccbf700144d51 · run:bench-20261029T053905Z-db205ed--reference_dinov2_dtd · trial:lbfgs] | 374 [cfg:reference/dinov2_dtd@db205edf9bc3b2bc2828e2a4f90ccbf700144d51 · run:bench-20261029T053905Z-db205ed--reference_dinov2_dtd · trial:lbfgs] | 1877 [cfg:reference/dinov2_dtd@db205edf9bc3b2bc2828e2a4f90ccbf700144d51 · run:bench-20261029T053905Z-db205ed--reference_dinov2_dtd · trial:lbfgs] |

Latency columns from the template are n/a (not measured).

## 2. Pareto front

n/a (not measured). This probe fits one L-BFGS head per dataset.

## 3. Latency

n/a (not measured). Threads were pinned for the fit. No encoder or head latency pass was recorded.

## 4. Size

n/a (not measured).

## 5. Few-shot curves

n/a (not measured).

## 6. Python vs Rust parity

n/a (not measured). The head is scikit-learn L-BFGS.

## 7. Regression / reranking

n/a (classification probe).

## 8. Reproduction

```bash
scm bench repro benchmarks/configs/suites/dinov2_reference.yaml --tier full
```

Install was `uv export --extra dev --extra bench --extra reference`, then the torch
wheel swapped onto the CPU index, then `maturin develop --release`. The torch build
used for the run is `2.15.0+cpu`.

`run.json` and `repro.json` in this directory are that run. `repro_report.md` is the
markdown the runner wrote. The progress log is omitted.

## 9. Licensing

`CIFAR-10` stays `unknown` with `benchmark_only` false. Oxford Pets is `permissive`
(`cc-by-sa-4.0`). DTD is `research_only` with `benchmark_only` true, so this report
publishes the accuracy and does not publish a head trained on it.

## 10. Caveats

The box was suspended overnight. Wall clock from `2026-10-29T05:39:05Z` to
`2026-10-29T17:13:51Z` is `11h35m` and includes that suspension. Compute time is the
evaluate windows below.

`CIFAR-10` C sweep: `45` evaluate events from `2026-10-29T14:52:42Z` to
`2026-10-29T16:52:56Z`. The longest gap is `73.7` min, between done `21` at
`2026-10-29T14:56:31Z` and done `22` at `2026-10-29T16:10:14Z`. About `35` min of
process time had accumulated on that member by `16:48Z`.

Oxford Pets started at `2026-10-29T16:53:06Z`. Evaluate events run from
`2026-10-29T16:57:01Z` to `2026-10-29T17:02:41Z` (max gap `0.3` min). Member wall
until DTD started is about `9.7` min.

DTD started at `2026-10-29T17:02:46Z` and the suite finished at
`2026-10-29T17:13:51Z` (about `11.1` min of member wall). Evaluate events run from
`2026-10-29T17:04:59Z` to `2026-10-29T17:13:21Z` (max gap `0.5` min).

The validation carve is `n_train // 10` from a numpy Generator at seed `0`. Ties on
that carve are common. The probe keeps the smallest C when validation accuracy ties
(strict greater-than).

The headline counts are the resolved counts stored on the run. The runner's `out`
and `report` fields were absolute paths. This copy stores
`benchmarks/results/dinov2_reference` and `benchmarks/results/dinov2_reference/repro_report.md`.

`repro_report.md` names `predictions_sha256` and does not print the digest. The digests
are in the headline table and in `repro.json`.
