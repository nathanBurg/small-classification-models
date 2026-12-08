# AskUbuntu reranking, full tier

Every number is inside a provenance tag, an `n/a (...)` reason, or inline code.
The machine table is the runner's rerank report. This file records the full-tier
rows, the MTEB gate, and what each latency number measures.

## 0. Run metadata

| field | value |
| --- | --- |
| Command | `scm bench repro benchmarks/configs/reranking/askubuntu.yaml --tier full` |
| Git sha | `d61bda23f89664bc050904f1c10aa4d2d2049692` |
| Run id | `bench-20261101T000952Z-d61bda2` |
| Started | `2026-11-01T00:09:52Z` |
| Finished | `2026-11-01T00:11:52Z` |
| Wall clock | `2m0s` |
| Device | `cpu`, `x86_64`, `4` cpu, threads `1` |
| Python | `3.12.16` |
| torch | `2.15.0+cpu` |
| transformers | `5.22.1` |
| numpy | `2.5.4` |
| Dataset | `mteb/askubuntudupquestions-reranking` @ `2000358ca161889fa9c082cb41daa8dcfb161a54` |
| Queries | `361` eligible, `14` skipped (no positives or no negatives) |
| Gate | [plus or minus 1.0 point] on MAP for `minilm-l6` and `e5-small-v2` |
| Results | `benchmarks/results/rerank_askubuntu/results.json` |

## 1. Headline: SCM vs published

Primary metric is MAP on the eligible test queries. `minilm-l6` and `e5-small-v2`
are gated. BM25 and the cross-encoder are report-only.

| row | map | paper | delta_pt | result | predictions_sha256 |
| --- | --- | --- | --- | --- | --- |
| `bm25` | `0.5042585260440581` | n/a (report-only) | n/a (report-only) | report-only [src:Robertson and Zaragoza 2009, The Probabilistic Relevance Framework: BM25 and Beyond] | `eddab35c6deb963d3f35f7aaa0d43c0421f7aa31e862fb6342c90672d95de6d2` |
| `minilm-l6` | `0.634768168123733` | `0.634768168123733` [src:MTEB results repo github.com/embeddings-benchmark/results results/sentence-transformers__all-MiniLM-L6-v2/8b3219a92973c328a8e22fadcfa821b5dc75636a/AskUbuntuDupQuestions.json (mteb 1.12.75) map] | `0.0` | pass | `c454ab38d632da44001ff918dba31037bd181929e8bb1f632a987d75d95049b6` |
| `e5-small-v2` | `0.5747865380848413` | `0.5810811337308168` [src:MTEB results repo github.com/embeddings-benchmark/results results/intfloat__e5-small-v2/external/AskUbuntuDupQuestions.json at 6dc609bacf737ea0ddb3799008116f775df12eda map] | `-0.6294595645975565` | pass | `ac381e9db781a0ea40df495c4af78e9fa2a73207adffcbae7859421ed49f46f1` |
| `ms-marco-MiniLM-L-6-v2` | `0.5551766880441348` | n/a (report-only) | n/a (report-only) | report-only [src:cross-encoder/ms-marco-MiniLM-L-6-v2 at 233902d25c440f23af6f7d6e94d2946bac0bee0a, MS MARCO MiniLM cross-encoder, Bajaj et al. arXiv:1611.09268] | `0e3559a455c4841817833eece5dbe18e53fa9b239258ef22a54bb791eedea22b` |
| `bge-small-en-v1.5` | n/a (pending) | `0.6259` [src:https://github.com/embeddings-benchmark/results/blob/6dc609bacf737ea0ddb3799008116f775df12eda/results/BAAI__bge-small-en-v1.5/external/AskUbuntuDupQuestions.json] | n/a (pending) | pending | n/a (pending) |

`minilm-l6` MAP equals the `mteb 1.12.75` JSON `map` field. `e5-small-v2` is
`0.6294595645975565` points below its cited `map` and inside the `1.0` point
band. That file is the external result, not an `mteb 1.12.75` run. The encoder
still uses the `query: ` and `passage: ` prefixes from that MTEB E5 wrapper.
Nothing was tuned to the band.

`minilm-l6` `mrr@10` is `0.7708657608934617`, the same value as that JSON's
`mrr` field. In `mteb 1.12.75` the reranking evaluator's `mrr` is MRR at `10`.

## 2. Pareto front

n/a (not measured). One score per method.

## 3. Latency

`latency_ms_p50` and `latency_ms_p95` are per-query milliseconds at `1` thread.
BM25 times scoring only; IDF is precomputed. Bi-encoders time query encoding
plus the cosine, not passage encoding. The cross-encoder times scoring every
query-passage pair for that query, including tokenization, in batches of `32`.
Each eligible query has `20` pairs, so one batch covers the query. Model load
is outside that timer. `wall_s` is the row wall clock and includes model load.

| row | ms p50 | ms p95 | wall_s |
| --- | --- | --- | --- |
| `bm25` | `0.057934999858844094` | `0.07091600036801537` | `0.047` |
| `minilm-l6` | `6.170730000121694` | `7.103422000000137` | `29.333` |
| `e5-small-v2` | `11.761547999412869` | `13.656996999998228` | `54.959` |
| `ms-marco-MiniLM-L-6-v2` | `92.78185600032884` | `133.20399100030045` | `35.128` |
| `bge-small-en-v1.5` | n/a (pending) | n/a (pending) | `0.0` |

## 4. Size

n/a (not measured).

## 5. Few-shot curves

n/a (not measured).

## 6. Python vs Rust parity

n/a (not measured). Scoring ran in Python.

## 7. Regression / reranking

| row | map | mrr | ndcg@10 | mrr@10 | predictions_sha256 |
| --- | --- | --- | --- | --- | --- |
| `bm25` | `0.5042585260440581` | `0.6409407244366465` | `0.5487931052837208` | `0.6361462867695554` | `eddab35c6deb963d3f35f7aaa0d43c0421f7aa31e862fb6342c90672d95de6d2` |
| `minilm-l6` | `0.634768168123733` | `0.7724586789561533` | `0.6950870859095775` | `0.7708657608934617` | `c454ab38d632da44001ff918dba31037bd181929e8bb1f632a987d75d95049b6` |
| `e5-small-v2` | `0.5747865380848413` | `0.7100140363501941` | `0.6267192607908786` | `0.7074627357868355` | `ac381e9db781a0ea40df495c4af78e9fa2a73207adffcbae7859421ed49f46f1` |
| `ms-marco-MiniLM-L-6-v2` | `0.5551766880441348` | `0.6812564944282181` | `0.6026787248125482` | `0.6776326781866948` | `0e3559a455c4841817833eece5dbe18e53fa9b239258ef22a54bb791eedea22b` |
| `bge-small-en-v1.5` | n/a (pending) | n/a (pending) | n/a (pending) | n/a (pending) | n/a (pending) |

Ties use `lexsort((rel, -scores))`: higher score first, and on a tie a negative
ranks before a positive. Empty sides are dropped before the prefix.

## 8. Reproduction

```bash
scm bench repro benchmarks/configs/reranking/askubuntu.yaml --tier full --git-sha d61bda23f89664bc050904f1c10aa4d2d2049692
```

CPU only. No `--remote`.

## 9. Licensing

Dataset license class is `permissive` on the benchmark config. No model was published.

## 10. Caveats

`bge-small-en-v1.5` is pending, so it has no SCM MAP. The paper cell cites the
YAML baseline. The raw runner also copies the suite `elapsed_s`
onto every row; `wall_s` above is the per-row clock. BM25 scores depend on the
corpus of the `361` chosen queries.
