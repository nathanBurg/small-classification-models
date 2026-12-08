# Hub cards and offline reproduce

`scm hub publish` writes a model card and, unless `--dry-run` is set, uploads
the artifact. Run with `--dry-run` first and review the card before a real
upload. This repository does not publish, does not call the Hugging Face Hub, and does not read
`HF_TOKEN`.

## Card fields

When a benchmark result is available, the card is rendered from that JSON
instead of the manifest. Pass `--benchmark PATH`, or place `benchmark.json`,
`repro.json`, or `results.json` in the model directory or its parent.
`benchmarks/hub_card_map.json` names the metric keys, the reproduce-command
templates, and the family used when a probe records `best_c`.

A result wins over a sweep leaderboard. With no result, the card stays the
manifest card.

Sections, in order:

1. Dataset (`dataset`, or `config_id` on a probe or results row)
2. Encoder
3. Family (`family`, `method`, or `linear` when `best_c` is set)
4. Metrics, each with split and n
5. Version (`scm_version`, otherwise the installed SCM version)
6. Reproduce (the result's `reproduce` string, otherwise
   `scm bench repro --tier TIER` for `repro.json` or
   `scm bench run --tier TIER` for `results.json`)

`repro.json` rows come from `probes`. `results.json` rows come from `rows`.
A metric is `accuracy`, `macro_f1`, `f1`, `map`, `mrr`, `ndcg@10`, `rmse`,
or `spearman`, or an object in `metrics` with `name`, `value`, `split`, and
`n`. Split defaults to `test` when `n_test` or `n_queries` is present, else
`val` when `n_val` is present. n is the first of `n`, `n_test`, `n_queries`,
`n_val`, and `n_train`.

A missing dataset, encoder, family, metric table, or reproduce command is
the word `missing` in that section and a bullet under `## Missing`. The same
inputs always render the same text. An `hf_` token is replaced with
`[redacted]`. The card builder does not read `HF_TOKEN`.

## Offline Hub tests

`hub_publish_dry_run_matches_golden` in `crates/scm-cli/tests/hub_python.rs`
checks the publish dry-run output against a fixture.
`pull_hub_downloads_pinned_file_with_token` in `crates/scm-cli/tests/encoders.rs`
checks a pinned encoder file download against a local mock Hub server.
