# scm-encoders

Text and DINOv2 image encoders through ONNX Runtime. The `ort` feature is on by default here
and in `scm-cli`. Tabular encoders return
`NotImplemented` until the fitted
`tabular.json` / `tabular.safetensors` state exists.

The default build enables `ort` **2.0.0-rc.10** (ONNX Runtime 1.22) with
`download-binaries` and `copy-dylibs`. rc.11 needs
Rust 1.88. On Linux, the `ort-sys` build script uses native-tls to download
ONNX Runtime, which requires OpenSSL headers and `pkg-config` at build time.
Linking ONNX Runtime also needs the C++ development libraries (`g++`).
On Linux and macOS, the `scm` binary uses rustls with the system trust store for
Hub HTTPS and does not link OpenSSL.
`load-dynamic` is the preferred runtime mode later; it is not a feature yet,
because `--all-features` would combine it with `download-binaries`.

`tokenizers` 0.21.4 uses `fancy-regex` only (`onig`, `esaxx_fast`, and
`http` are off).

On Windows, or with `--no-default-features`, `load_registry`,
`lookup_encoder`, and `encoder_info` still run. `load_encoder` returns
`NotImplemented`. `ort` and `tokenizers` are optional dependencies of
non-Windows targets, so `cargo check --target x86_64-pc-windows-gnu
-p scm-encoders` compiles that stub.

`load_registry` reads `{ "encoders": [...] }`. `lookup_encoder` errors on an
unknown id. `load_encoder(spec, model_dir)` reads that directory only. Text
and image encoders look for `model.onnx` first and then `{name}.onnx`.
Text encoders also need `tokenizer.json`. `encoder_info` is id, modality,
dim, backend, backend_version (`ort` / `1.22`, or `tabular` / `1` for a
metadata lookup). `HF_TOKEN` is not read. `onnx.sha256` is not checked.

`embed_batch` is the query path: prepend `preprocess.prefix`, truncate to
`preprocess.max_length` or `spec.max_length`, pad to the longest row, pool
through `scm-embed`, return un-normalized f32.

For `dinov2-small`, `dinov2-small-reg`, and `dinov2-base`, use
`embed_images` for encoded PNG or JPEG bytes or `embed_pixels` for a
preprocessed float32 NCHW batch. Both return un-normalized float32 with
`spec.dim` columns. Set `dim` to the pooled width when overriding pooling
(two hidden widths for `cls+mean`, one per selected layer for `last4`).
The export must provide `last_hidden_state`, `pooler_output`, and
`hidden_states_normed_last4`. Register validation uses static ORT shapes
and DINOv2's 14×14 patch size. It skips symbolic dimensions and other model
families, with no ONNX Conv inspection or dummy inference.

An earlier Python implementation generated these fixtures. The committed fixtures are the source of truth.

The parity generator wrote `tests/fixtures/tiny.onnx`,
`tiny-fixed.onnx`, and `expected.json` (`texts`, `mean`, and `cls` for
`hello world` and `hello`). It builds those vectors with its own `VOCAB`
and `tokenize()` helper. It does not read or write `tokenizer.json`. That
file is a committed WordLevel tokenizer the encode tests load.
