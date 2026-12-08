# SCM benchmarks

Wave 1 benchmark configs, suite manifests, and frozen results.
The on-disk shape is `contracts/schemas/benchmark_config.json` for a dataset config and
`contracts/schemas/benchmark_suite.json` for a suite. Both have matching Pydantic models
(`BenchmarkConfig`, `BenchmarkSuite`) and serde types. Later benchmark-runner changes load these files;
this directory does not download data or run a sweep.

## Layout

```
benchmarks/
├── configs/
│   ├── <modality>/<name>.yaml    # one BenchmarkConfig; id is "<modality>/<name>"
│   ├── reference/g6_*.yaml       # three G6 old-app reference runs
│   ├── reference/dinov2_*.yaml   # Table 8 dinov2-small linear probes
│   └── suites/
│       ├── smoke.yaml            # PR CI
│       ├── nightly.yaml          # smoke plus larger CPU downloads
│       ├── full.yaml             # verified configs, G6, and the DINOv2 references
│       ├── dinov2_reference.yaml # Table 8 dinov2-small trio
│       ├── mteb.yaml             # MTEB protocol variants, not full probes
│       └── m4_text_mteb.yaml     # runnable M4 text slice
├── results/
│   └── dinov2_reference/         # published Table 8 CPU run (REPORT.md, repro_report.md)
└── docs/
    └── REPORT_TEMPLATE.md        # report skeleton used by `scm bench report`
```

`protocol` is `full` or `mteb`. A full probe and its MTEB variant are separate files
(`text/banking77.yaml` and `text/banking77_mteb.yaml`) so the numbers are not mixed.
MTEB variants are listed in `suites/mteb.yaml`. `suites/m4_text_mteb.yaml` is the
runnable text slice (`suites/m4_text_mteb.yaml`).

Grinsztajn is two configs, `tabular/grinsztajn_classification` and
`tabular/grinsztajn_regression`, because one config has one task type. OpenML-CC18 is
deferred. It isn't hosted on Hugging Face, so it doesn't fit the
HF-pinned resolver (pinned revision + sha256). Grinsztajn
(`inria-soda/tabular-benchmark`) and Adult cover tabular classification meanwhile.

ImageNet-1k is `configs/image/imagenet1k.yaml` only. It is gated, the Hugging Face
terms are not accepted, and `suites/full.yaml` lists it under `optional`. It is not a
suite member.

## License policy

`dataset.license_class` is `permissive`, `research_only`, `non_commercial`, `restricted`,
or `unknown`.

`research_only`, `non_commercial`, and `restricted` datasets set `benchmark_only: true`.
Aggregate numbers may be reported. Models trained on them are never published to the
Hub, including private repos. `unknown` keeps the research decision: most unclear
licenses are benchmark-only; CIFAR is the exception and stays `benchmark_only: false`.

The smoke and nightly suites are ungated and exclude `restricted`. Emotion is
research-only and benchmark-only and is still in smoke, because it is ungated and
CPU-sized. Hateful Memes is restricted and full-suite only.

## What a config records

- Hugging Face id, 40-character revision, optional config name, and `extra_files` for a
  second pinned repo (KonIQ metainfo). MM-IMDb joins plot and poster from the Arevalo
  archive named in that config's notes. The schema has no archive URL field.
- `split.kind`: `official` (default) or `cv_folds` (`fold_column`, `folds`). ESC-50 uses
  `cv_folds`. `split_map` values are Hugging Face split expressions: one hub split
  name, or several concatenated with `+` (datasets syntax). Aircraft uses `train+val`
  and Flowers uses `train+validation`. A value is not a Python list and not a column
  filter. AskUbuntuDupQuestions at `2000358ca1` has only `test` (columns
  `query`/`positive`/`negative`, no `fold` column). A seeded carve of that split is
  not an expression the schema can name, so the config maps `test` and is not in
  the smoke suite. StackOverflowDupQuestions (`e185fbe320`, `train` and `test`) is
  the smoke reranking set.
- `columns` is an open map of role to a name or a list of names. Single-table
  reranking sets (AskUbuntu, StackOverflow, SciDocs) list real columns:
  `query`, `positive`, `negative`. `label: (lists)` means those fields are lists of
  texts, not a class id. BEIR-style bundles (SciFact, FiQA, NFCorpus) use the same
  map for data files (`queries`, `corpus`), which are not Hub configs and not
  columns of one split. The loader passes those paths as `data_files`. `label`
  names the qrels score field (`qrels.score`). A row filter that
  is a column, not a split, also goes here. KonIQ-10k's pinned file is a tarball,
  not a datasets zip (`BadZipFile` if a loader treats it as one). It has no hub
  splits. `columns.split` is `official_split` in the metainfo CSV, and
  `split_map` `train`/`validation`/`test` names the SCM roles that filter produces
  (file values `train`/`val`/`test`, 7,058 / 1,000 / 2,015). `checksums` is an open
  map of file name to sha256, filled in when a later PR downloads the data.
- `encoders` uses ids from `contracts/encoders.json` (`all-minilm-l6-v2` is
  `minilm-l6`). An id that is not registered yet is repeated in `pending_encoders`
  so the encoder registry can pick it up. `balanced_accuracy` is the canonical mean-per-class metric
  and a row in `contracts/metrics.json`. `mean_per_class_accuracy` is an alias of
  that row in `optimize_for_aliases`, not its own registry row.
- `tiers` (`smoke`, `nightly`, `full`) carry `sampling` and `seed`. `max_items` records
  the size the note describes, including smoke. Smoke stays at the research size, and
  at most 5,000 items when the note does not name a smaller subset.
- `fewshot.k` and `fewshot.seeds` where the research defined a k-shot curve.
- `hardware.threads` is `[1, 8]`. Reports list `encoder_ms_p50`, `head_ms_p50`, and
  `end_to_end_ms_p50` separately, plus `artifact_bytes` and `head_bytes`.
- `baselines[].value` is required and nullable. A null value is unverified and the
  notes contain `UNVERIFIED`. `source` is a non-blank string, or null/absent only
  when `value` is null. A non-null value requires a non-blank `source`. Quality
  metrics are stored in the registry range (a published 91.2% is `0.912`). The
  citation on `source` is unchanged. Byte and latency baselines are not scaled.
  Nothing in these files is a number that was not in the Wave 1 research.
  FiQA, NFCorpus, and SciFact `e5-small-v2` and `bge-small-en-v1.5` ndcg@10
  baselines, including each `_mteb` twin, are the test-split `ndcg_at_10` for
  `hf_subset` `default` in `embeddings-benchmark/results` at commit
  `6dc609bacf737ea0ddb3799008116f775df12eda`. Round that JSON number with
  Python `round(x, 4)` on the parsed float. The `source` is the GitHub blob
  URL at that commit. The raw numbers are FiQA e5 `0.37433999999999995` →
  `0.3743`, FiQA bge `0.40343` → `0.4034`, NFCorpus e5 `0.32449` → `0.3245`,
  NFCorpus bge `0.34305` → `0.3431`, SciFact e5 `0.68854` → `0.6885`, SciFact
  bge `0.7127500000000001` → `0.7128`. A decimal-string half-even rule would
  give 0.3430 for the exact tie 0.34305; the parsed float 0.34305 is slightly
  above the tie, so `round()` gives 0.3431. The protocol file and its `_mteb`
  twin carry the same value and the same source URL.

### G6 reference

The three reference configs report both prediction modes, `predict` and `argmax_proba`.
The headline mode is `predict`. The stated ~255 KB head-size target is stored as exact
byte counts: 255000 when KB means 1000, and 261120 when KiB means 1024. `artifact_bytes`
is 255000, the KB=1000 reading as an integer, not a rounded "255 KB" string. The stated
~31 ms figure is the end-to-end target. Encoder and head latency were not published
separately, so those baselines stay null.

## Dataset resolver

`scm.bench.data.resolve_dataset(config, tier, loader=...)` turns one of these configs
into an SCM dataset. The version is `scm.datasets.write_dataset`. Content digests are
`scm.embeddings.content_sha256`. Text and labels are NFC. `split_map` values are
Hugging Face split expressions (`train+validation` concatenates left to right).
`tiers.*.max_items` is one total cap drawn with that tier's seed. Notes are not filters.

Duplicate item ids in one split are rejected before dedup. Mapping one source
split onto two roles is rejected with `write_dataset`'s duplicate content-hash
error. Other duplicate content is handled on the full mapped splits, before the
tier cap and before `write_dataset`. Within a split, the same label
collapses to the bytewise-smallest item id. Across splits, the same content drops the
train copy and keeps one eval copy. Conflicting labels drop every train copy. Eval
copies follow `drop` (the default), `keep`, or `error`, from `EVAL_CONFLICT_BY_CONFIG`
(keyed by config id) or the `eval_conflict` argument. That choice is not a field on
the benchmark config. Each drop and collapse is on `duplicates.records`, with
per-reason counts.

This revision reads rows from a loader. `LocalFixtureLoader` is the offline one.
The Hugging Face dataset loader is not included yet. `dataset.checksums` maps a file in that repo to
sha256, and `extra_files` pins a file in another repo (`sha256` optional).
`resolve_dataset` fetches each pin and hashes it before loading rows. A mismatch
or a missing file raises `DatasetResolveError` and names the file, the expected
hash, and the actual hash (`missing` when there is no file). `dataset.gated`
raises `no_access` before any fetch unless the caller passes `access=True`.
`access` is not a config field. KonIQ's tarball loader is not this check.
Few-shot curves and `cv_folds` are not resolved here.

## Adding a dataset

1. Add `benchmarks/configs/<modality>/<name>.yaml` with `id: <modality>/<name>`.
2. Pin `dataset.revision` to a 40-hex Hugging Face commit. Set `license`, `license_class`,
   `benchmark_only`, and `gated` from the dataset card and upstream terms. If the license
   was not checked, leave `license_class: unknown` and say the config is unverified.
3. Set `split` to `official` or `cv_folds`. Do not add a column-join spec.
4. Copy published baselines from a table you opened. If you cannot confirm a number,
   set `value: null`, `verified: false`, and put `UNVERIFIED` in `notes`. Do not estimate.
5. Keep `encoder_ms_p50`, `head_ms_p50`, `end_to_end_ms_p50`, `artifact_bytes`, and
   `head_bytes` in `report.compare`.
6. Add the id to `suites/full.yaml`. Add it to `smoke.yaml` only when it is ungated, not
   restricted, and CPU-sized. Put an MTEB-protocol twin in its own file with
   `protocol: mteb` and list that id only in `suites/mteb.yaml`.
7. Run `cargo test -p scm-core` for Rust contract checks against the committed
   fixtures under `contracts/fixtures/`.
