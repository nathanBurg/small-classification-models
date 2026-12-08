# SCM Contracts

This directory contains the language-neutral contracts that define the SCM data formats
and ensure cross-language compatibility between Python and Rust implementations.

## Directory Structure

```
contracts/
├── schemas/          # JSON Schema definitions (Draft 2020-12)
├── fixtures/         # Test fixtures for validation
│   ├── valid/        # Valid instances that must parse
│   ├── invalid/      # Invalid instances that must be rejected
│   ├── fingerprint/  # Fingerprint/hash test vectors
│   ├── cache/        # Golden embedding-cache shards (WS2; see cache/README.md)
│   └── embed_ops/    # Embedding-op oracles (not schema instances)
├── encoders.json     # Registry of supported encoders
├── metrics.json      # Registry of supported metrics
└── cli/              # CLI output format schemas
```

## Contract Rules

### Fingerprint Computation (RFC 8785 JCS + SHA-256)

Fingerprints use RFC 8785 JSON Canonicalization Scheme (JCS) followed by SHA-256:

1. **Key ordering**: Object keys are sorted by UTF-16 code unit order
2. **Number formatting**: Uses ES6 `Number::toString` rules
3. **No whitespace**: Compact JSON with no spaces or newlines
4. **UTF-8 encoding**: The canonical JSON is UTF-8 encoded before hashing

### Omit-Null Rule

**Contract rule: fingerprint, cache-key, and config-hash inputs omit `null`/`None` fields.**

Those hashes are defined on the object after null fields are dropped, so Python and
Rust produce identical digests. Documents whose schema allows null may still contain
null. When building a fingerprint, cache key, or config hash, omit the field instead
of setting it to null. Both languages use `skip_serializing_if` (Rust/serde) and
`exclude_none=True` (Python/Pydantic) for those hash inputs.

Example - CORRECT:
```json
{"model_id": "facebook/dinov2-small", "revision": "abc123", "pooling": "pooler"}
```

Example - INCORRECT (do not include explicit nulls):
```json
{"model_id": "facebook/dinov2-small", "revision": "abc123", "pooling": "pooler", "extra": null}
```

### Closed Objects

Every fixed-shape object rejects unknown fields in the JSON Schema
(`additionalProperties: false`), Pydantic (`extra='forbid'`), and serde
(`deny_unknown_fields`). Adding a field later is a breaking change.

These maps stay open:

- `extra` on an encoder spec
- `params` on a trial config and a model head
- metric maps (`cv_metrics`, `cv_metrics_std`, `cv_metrics_n_folds`, `holdout_metrics`, `metrics.val`, `objectives`, `optimize_for`). `cv_metrics_n_folds` is optional and counts folds where each metric was defined (D45). Values are integers from 1 through 2147483647. Omit the field instead of writing null. If the field is present, even as `{}`, `cv_metrics` must be present and must be an object; null does not count. Its keys must be a subset of that object.
- `modalities`, tensor-name maps, and project `sweep.backends`
- CLI `error.details`
- benchmark dataset `split_map` (split role to Hugging Face split name)
- benchmark dataset `checksums` (file name to sha256)
- benchmark dataset `columns` (column role to a name or a list of names)
- `g6.runtime_pins` (package name to version)
- `tiers.*.max_items` when it is a map of split role to a count or `{per_class: N}`. The `{per_class}` object is closed. An integer `max_items` is still a total.

### Integer Bounds

Integers with `|n| > 2^53 - 1` (9007199254740991) are rejected. This matches the
JavaScript/JSON safe integer range and ensures consistent representation across
all implementations. Benchmark configs and benchmark suite manifests go through
`BenchmarkIntegerValidator`, which also rejects booleans and JSON numbers parsed
as floats (`1.0`). Suite and config `schema_version` is the integer 1, so
`true`, `"1"`, and `1.0` are rejected. The G6 constants `g6.size.bytes_per_kb`
(1000) and `g6.size.bytes_per_kib` (1024) follow the same rule: `true`, `"5"`,
`5.0`, `1000.0`, and `1024.0` are not integers. A stock Draft 2020-12 validator
still treats `1.0` as an integer; `BenchmarkIntegerValidator` is authoritative
for those two schemas. The same fields are capped at 2^53-1 in the schema,
Pydantic (`StrictInt` or an exact-int check), and serde. Metrics and the splits
manifest keep the ordinary JSON Schema integer rule, so `1.0` is still an
integer there, and splits seeds stay in the sklearn range 0 through 2^32-1.

`dataset.gated`, `dataset.benchmark_only`, and baseline `verified` are strict
booleans in all three layers. `1`, `0`, `"true"`, and `"false"` are rejected.

Published FiQA, NFCorpus, and SciFact ndcg@10 baselines use Python
`round(x, 4)` on the parsed float. A decimal-string half-even rule would give
0.3430 for the exact tie 0.34305; the parsed float 0.34305 is slightly above
the tie, so `round()` gives 0.3431. NFCorpus bge-small-en-v1.5 stays 0.3431.

Benchmark config and suite optional fields follow the schema's omit-null rule:
absence is valid, explicit `null` is not. The schema's exceptions stay valid:
baseline `value` may be null, and baseline `source` may be null when `value` is
null. `tiers` must name smoke, nightly, or full (`{}` is invalid).
`max_items` is either a positive integer total (unchanged: largest-remainder split
across roles) or a non-empty map `{role: count | {per_class: count}}`. Empty
maps, empty role keys, nulls, non-positive ints, and an empty `{}` per-class
object are rejected. A role key that is not in `split_map` is rejected by
pydantic and serde; JSON Schema cannot see `split_map` from inside the tier.
`task.secondary_metrics`, when present, is a non-empty list. `report.compare`
entries are unique.

### Float Formatting (ES6 Number::toString)

Floats are formatted according to ES6 `Number::toString` rules:

| Value | Formatted |
|-------|-----------|
| `1e-6` | `0.000001` |
| `1.5e-5` | `0.000015` |
| `1e16` | `10000000000000000` |
| `1e20` | `100000000000000000000` |
| `1e21` | `1e+21` |
| `0.1` | `0.1` |
| `10.0` | `10` |
| `-0.0` | `0` |

## Default primary metrics

Undefined evaluation metrics are omitted from a metrics report. They are never encoded as NaN or Infinity (D45).

`contracts/metrics.json` `default_primary` names the metric the sweeper uses when a task does not set `primary_metric`. Each value is a registered metric for that task:

| Task | Primary |
| --- | --- |
| classification | `macro_f1` |
| regression | `rmse` |
| reranking | `ndcg@10` |
| relevance_scoring | `ndcg@10` |
| quality_scoring | `rmse` |
| anomaly_detection | `auroc` |
| similarity | `spearman` |

`mean_per_class_accuracy` is an `optimize_for` alias of `balanced_accuracy`, not a second metric.

## `needs_proba` and `needs_scores`

Every task metric and system metric sets both flags.

- `needs_proba`: the metric is defined on class probabilities. Each row must sum to 1. Hard labels and raw decision scores are not accepted. Multiclass ROC AUC sets this: `roc_auc` when it is one-vs-rest macro, and `roc_auc_ovo` (one-vs-one, multiclass by definition).
- `needs_scores`: the metric needs continuous scores or a ranking. Hard labels are not enough. Binary `roc_auc`, `top_k_accuracy`, the ranking metrics, `auroc`, and `spearman` set this.
- Neither flag: the metric uses hard predictions, or regression targets and predictions (`accuracy`, F1, precision, recall, `balanced_accuracy`, `mcc`, `cohen_kappa`, and the regression errors).

`roc_auc` sets both flags. Its binary form accepts decision scores. Its multiclass one-vs-rest form requires probabilities. `roc_auc_ovo` also sets both, and probabilities are required: unbounded decision scores do not qualify. When `needs_proba` is true, probabilities are mandatory even if `needs_scores` is also true.

`log_loss` and `ece` set `needs_proba` only. System metrics set neither flag.

## Registry cross-references

The archived validator checks `contracts/metrics.json` after schema validation:

- names in `metrics` and `system_metrics` are unique across both lists
- every `optimize_for_aliases` target is a metric, a system metric, or another alias
- an alias key may match a concrete name only when it maps to that name alone (`accuracy` → `accuracy`); any other collision shadows that name
- alias hops do not cycle (a target that is already a concrete metric resolves there, so `accuracy` → `accuracy` is not a cycle)
- each `default_primary` value is a registered metric whose `tasks` include that task
- `range` low ≤ high wherever both endpoints are set

JSON Schema, pydantic, and serde do not enforce those links. The script does, on the committed file and on `contracts/fixtures/metrics_xref/`.

## Schema Validation

All schemas use JSON Schema Draft 2020-12. Validation must use `Draft202012Validator`
from the `jsonschema` library with proper `$ref` resolution.

## Fixture Generation

The fingerprint fixtures contain golden fingerprint test vectors.

An earlier Python implementation generated these fixtures. The committed fixtures are the source of truth.

## Embedding op fixtures

`contracts/fixtures/embed_ops/` holds deterministic float32 oracles for `scm-embed`.
They are not JSON Schema documents. The generator used fixed inputs (seed 53).

Each tensor is `{"shape": [...], "hex": "..."}`. `hex` is the IEEE-754 binary32 bit
pattern of each element in C order, 8 lowercase hex digits per value (`1.0` is
`3f800000`). The encoding is lossless and does not depend on host endianness.
Reductions accumulate in float64 and cast back to float32 once. Op definitions,
including the D43 pooling rules and the PCA sign convention, live in the generator
docstring and the `scm-embed` crate docs.

Pooling follows decision D43: `mean` is the masked mean of CLS plus content
(registers excluded), `gap` is content only, and `cls+mean` is `concat(cls, gap)`.
`last4` concatenates the CLS of the last four layers after the model's final layer
norm. `last4_mean` is not a contract pooling.

Rust compares pool, L2, prototypes, fusion, and cosine to these fixtures with
`to_bits` (0 ULP). A flipped hex nibble fails `cargo test`. PCA and z-score use
`atol + rtol·|expected|` (`1e-6`, `1e-6`) and still fail when either side is
non-finite and the bits differ.
