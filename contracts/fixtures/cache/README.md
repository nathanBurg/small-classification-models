# Golden embedding cache

Python-written cache directory for the Rust core reader.

An earlier Python implementation generated these fixtures. The committed fixtures are the source of truth.

`expected.json` documents the shards. It is not part of the cache format.
The cache directory is `<fingerprint>/`:

- `spec.json` — `EncoderSpec` whose fingerprint is the directory name
- `shards/part-<ulid>.safetensors` — two shards, fixed ULIDs and `created_at`
- `index.json` — optional accelerator (`contracts/schemas/index.json`)

## Shard bytes

- `vectors`: little-endian float32, shape `[n, dim]`, raw and un-normalized
- `keys`: uint8, shape `[n, 32]`, the raw `content_sha256` bytes

`content_sha256` is SHA-256 of the file bytes (image/audio), UTF-8 NFC text, or
JCS(row) for tabular. Both shards use `created_at = 2026-01-15T12:00:00Z`.

`__metadata__` is `{schema_version: "1", fingerprint, backend, backend_version, created_at}`.
`created_at` is RFC 3339 UTC ending in `Z` and is not part of any key (D2).

```text
embedding_key = sha256("scm-cache-v1|" + fingerprint + "|" + content_sha256)
```

That key is derived and is not stored (D1). Labels are not stored.

`index.json` maps each shard filename to `{count, size_bytes}`. Delete it and
rebuild by scanning `keys`; the counts in `expected.json` are that scan.

## Rust

`scm-cache::EmbeddingCache` is still a stub. `crates/scm-cache` only checks that
the `safetensors` crate can read these shards. The bidirectional cache
round-trip stays with the Rust core.
