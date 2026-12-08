# Export DINOv2 encoder graphs

An earlier Python implementation generated these fixtures. The committed fixtures are the source of truth.

Use each manifest’s file pins and the commit SHA of the files published on the
Hugging Face Hub under nathanb1 to populate the registry.

## Export MiniLM and E5 graphs

Each text export contains `model.onnx`, `tokenizer.json`, and a manifest with
pins for both files.

## Build Python reference text goldens

Run the G4 gate with the exported graphs:

```bash
SCM_MINILM_L6_DIR="$PWD"/target/encoder-exports/minilm-l6 \
SCM_E5_SMALL_V2_DIR="$PWD"/target/encoder-exports/e5-small-v2 \
  cargo test -p scm-encoders --test text_ort -- --nocapture
```

## Export SigLIP2 and build the G3 goldens

```bash
SCM_SIGLIP2_BASE_DIR="$PWD/target/encoder-exports/siglip2-base" \
  cargo test -p scm-encoders --test siglip2_ort -- --nocapture
```

Use a fresh export directory. The export contains one `model.onnx` with
dynamic batch size and fixed 224×224 input. Its manifest records file pins
and CPU parity for the unnormalized pooler output. The Hub commit SHA
of the published files and the manifest's file pins are needed for the registry pin.

## Export DINOv3 and build the G3 goldens

The pinned DINOv3 Hub snapshot must contain `model.safetensors` and `LICENSE.md`.

```bash
SCM_DINOV3_VITS16_DIR="$PWD/target/encoder-exports/dinov3-vits16" \
  cargo test -p scm-encoders --test dinov3_ort -- --nocapture
```

The export contains a dynamic-batch, fixed 224×224 graph and the DINOv3
license. Upload the export directory, then pin the uploaded revision and
the manifest's files, set `onnx.outputs` to
`["last_hidden_state", "pooler_output"]`, and add the `ort` backend before
running the Rust test.

## Export CLAP

The export contains one `model.onnx` with dynamic batch size and fixed
1001-frame, 64-bin mel input. The manifest records the processor settings,
file pin, and CPU parity for the unnormalized 512-dimensional projection.

### CLAP G5 goldens

The goldens contain synthetic WAVs, processor features, and unnormalized projections.

Run the mel comparison with `cargo test -p scm-encoders --test clap_mel -- --nocapture`.
Set `SCM_CLAP_HTSAT_DIR` to the directory holding the pinned `model.onnx` and
run `cargo test -p scm-encoders --test clap_ort -- --nocapture` to check ONNX parity.
