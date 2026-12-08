# SCM Benchmark Report — `{{suite}}` / `{{config.id}}`

> Template rendered by `scm bench report` from `sweep.json` + `trials.jsonl` (§7.5) + the benchmark config (§7.7).
> **Rule:** every number in this report carries a provenance tag `[cfg:<path>@<git-sha> · run:<run_id> · trial:<trial_id>]` or, for published numbers, `[src:<arXiv id> Table N]`. A cell without a tag is a rendering bug and fails CI (`scm bench report --check`).

## 0. Run metadata
| field | value |
|---|---|
| Config | `{{config.path}}` @ commit `{{git.sha}}` (`[cfg:…]`) |
| Dataset | `{{dataset.hf_id}}` @ `{{dataset.revision}}` · license `{{dataset.license}}` · class `{{dataset.license_class}}` · benchmark-only: `{{dataset.benchmark_only}}` |
| Data checksums | `{{data.sha256_manifest}}` (sha256 per resolved file) |
| Subset / tier | `{{tier}}` — `{{subset.description}}` · sampling seed `{{subset.seed}}` · n_train `{{n_train}}` · n_test `{{n_test}}` |
| SCM version | `{{scm.version}}` (`{{scm.git_sha}}`) · runtime(s): python `{{py.version}}` / rust `{{rs.version}}` |
| Run ids | sweep `{{sweep_id}}` · started `{{started_at}}` (PT) · finished `{{finished_at}}` (PT) |
| Hardware | embed `{{hardware.embed}}` · latency profile `{{hardware.latency}}` (CPU model, cores, RAM, OS, BLAS) |

## 1. Headline: SCM vs published
Primary metric: **{{task.primary_metric}}** on the official test split (mean ± std over `{{n_seeds}}` seeds where applicable).

| system | encoder | head | {{primary}} | Δ vs best published frozen probe | encoder ms p50 (1 thr) | head ms p50 (1 thr) | head bytes | provenance |
|---|---|---|---|---|---|---|---|---|
| **SCM best-accuracy** | {{best.encoder}} | {{best.family}} ({{best.params}}) | {{best.metric}} ± {{best.std}} | {{best.delta}} | {{best.enc_ms_p50_t1}} | {{best.head_ms_p50_t1}} | {{best.head_bytes}} | `[cfg · run · trial]` |
| **SCM Pareto-balanced** | {{pareto.encoder}} | {{pareto.family}} | {{pareto.metric}} | {{pareto.delta}} | … | … | … | `[cfg · run · trial]` |
| SCM old-app-baseline (G6 preset, if applicable) | dinov2-small | svc grid (§8.5) | … | … | … | … | … | `[cfg · run · trial]` |
| (a) Published frozen-feature probe — same encoder family | e.g. DINOv2 ViT-S/14 | linear (L-BFGS) | {{value}} | — | n/r | n/r | n/r | `[src:arXiv 2304.07193 Table 8]` |
| (a) Published frozen-feature probe — strongest | e.g. DINOv3 ViT-7B/16 | linear | … | … | n/r | n/r | n/r | `[src:arXiv 2508.10104 Table 22]` |
| (b) Fine-tuned / SOTA | e.g. ViT-H/14 JFT | full FT | … | … | n/r | n/r | n/r | `[src:…]` |
| (c) Zero-shot | e.g. CLIP ViT-B/16 | — | … | … | n/r | — | — | `[src:arXiv 2103.00020 Table 11]` |

Notes on comparability (auto-filled from config `baselines[].notes`): protocol differences (MTEB undersampling; resolution 224 vs 448/512; mean-per-class vs accuracy; split differences).
For published baselines latency is not reported (`n/r`); we list **params / GFLOPs** from the source, and **measure** latency ourselves when the weights are public (row suffix "(measured by SCM)").

## 2. Pareto front (accuracy vs latency vs size)
- Plot: `{{artifacts}}/pareto_{{id}}.png` — x = encoder+head ms p50 (1 thread), y = primary metric, marker size = head bytes. Every point links to its trial id.
- Table of all Pareto trials:

| trial | encoder | pooling | features | family | params | {{primary}} (CV) | {{primary}} (test) | enc ms p50 t1 / t8 | head ms p50 t1 / t8 | head bytes | fit s | provenance |
|---|---|---|---|---|---|---|---|---|---|---|---|---|

## 3. Latency (one documented CPU profile; §8.3)
Measured separately for encoder, head, and end-to-end (decode + preprocess + encode + head). Do not collapse those into one number. Batch size 1, after warm-up (≥ 20 warm-up calls, ≥ 200 timed calls), p50/p90/p99. Threads controlled via `OMP_NUM_THREADS`/`RAYON_NUM_THREADS`/`torch.set_num_threads`. The report keys are `encoder_ms_p50`, `head_ms_p50`, and `end_to_end_ms_p50`.

| component | model | threads | p50 ms | p90 ms | p99 ms | items/s (batch 32) | runtime | provenance |
|---|---|---|---|---|---|---|---|---|
| encoder | {{enc}} | 1 | | | | | python | |
| encoder | {{enc}} | 8 | | | | | python | |
| encoder | {{enc}} | 1 | | | | | rust (`ort`/candle) | |
| encoder | {{enc}} | 8 | | | | | rust | |
| head | {{family}} | 1 | | | | | python (sklearn) | |
| head | {{family}} | 8 | | | | | python | |
| head | {{family}} | 1 | | | | | rust | |
| head | {{family}} | 8 | | | | | rust | |
| end-to-end (decode+preprocess+encode+head) | | 1 | | | | | python / rust | |

## 4. Size
| item | bytes | notes | provenance |
|---|---|---|---|
| head artifact (`model/` safetensors + manifest, §7.4) | | G6 stated target ~255 KB, recorded exactly as 255000 bytes (KB = 1000) and 261120 bytes (KiB = 1024). `artifact_bytes` is the exact integer, not a rounded KB string. | |
| head as sklearn joblib (old-app comparison) | | | |
| encoder params / weights bytes (fp32; fp16 if used) | | | |
| `scm` binary (release, stripped) | | Phase B | |
| binary + artifact on disk | | | |

## 5. Few-shot curves (k = 1, 5, 10, 50 per class)
Datasets: 2–3 image (e.g. Oxford Pets, CIFAR-10, Flowers-102 / CUB) and 2–3 text (Banking77, Emotion, SST-2). k-shot train sets sampled from the official train split, stratified, **5 seeds** (0–4); test = full official test. Report mean ± std.

| dataset | encoder | family | k=1 | k=5 | k=10 | k=50 | full train | MTEB-protocol point (8 or 16/label, text only) | provenance |
|---|---|---|---|---|---|---|---|---|---|

Plot: `{{artifacts}}/fewshot_{{dataset}}.png`.

## 6. Python (Phase A) vs Rust (Phase B) — runtime comparison + parity (§3.4, §8.3)
| family / component | metric (py) | metric (rs) | Δ | label agreement | max |Δ score| | head ms p50 py / rs (t1) | head bytes py / rs | fit s py / rs | gate | provenance |
|---|---|---|---|---|---|---|---|---|---|---|
| ridge | | | | | | | | | PASS/FAIL | `[parity run id]` |
| logreg | | | | | | | | | | |
| linear_svc | | | | | | | | | | |
| knn | | | | | | | | | | |
| encoder {{enc}} (cos ≥ 0.9999, max-abs ≤ 1e-4) | | | | | | enc ms py / rs | | | | |
Gate rule (B4): primary ≥ sklearn − max(0.5 pt, 1 CV std) on **every** smoke+full dataset **and** (head p50 ≤ 0.5× sklearn **or** bytes ≤ sklearn) with no >10% regression in either; fit ≤ 2× sklearn.

## 7. Regression / reranking specifics (when `task.type` ≠ classification)
- Regression: RMSE, MAE, R², Spearman, Pearson; residual plot; for STS-B also the zero-shot cosine baseline row.
- Reranking: nDCG@10, MAP, MRR@10, Recall@100 of the first stage; candidate generator (BM25 params / dense top-k) recorded; per-query latency for scoring 100 candidates (ms p50) vs cross-encoder and an LLM reranker.

## 8. Reproduction
```bash
scm bench run {{config.path}} --tier {{tier}} --seed {{seed}}   # exact command
git checkout {{git.sha}}
```
Environment lock: `{{lockfile}}`. Raw outputs: `sweeps/{{sweep_id}}/` (sweep.json, trials.jsonl), latency logs, parity report.

## 9. Licensing & publication
- Dataset license class `{{dataset.license_class}}`; `benchmark_only: true` (always for research-only, non-commercial, and restricted) → **no Hub publication** of models trained on it. Otherwise best model published privately to `nathanb1/{{repo}}` with model card (D27).
- Encoder licenses (DINOv3 License notice when a DINOv3/timm-DINOv3 encoder is used).

## 10. Caveats
Auto-list: protocol mismatches, subsets vs full, split differences, UNVERIFIED baselines omitted, failed trials count, anything that deviated from the config.
