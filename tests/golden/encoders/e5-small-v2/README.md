# e5-small-v2 G4 golden set

`golden_set.json` holds ten synthetic UTF-8 texts in fixture order. The last
text exceeds the registry token limit.

An earlier Python implementation generated these fixtures. The committed fixtures are the source of truth.

The builder wrote:

- `tokens.json` with ragged `input_ids` and `attention_mask` arrays in fixture
  order, with right padding removed.
- `embeddings.bin` with row-major, un-normalized little-endian float32 values.
- `golden_manifest.json` with the encoder and tokenizer revisions, dependency
  versions, embedding shape, and pad token ID. The image golden schema requires
  image-specific fields, so this directory uses this smaller manifest.

Set `SCM_E5_SMALL_V2_DIR` to the export directory containing `model.onnx` and
`tokenizer.json` to run the corresponding Rust G4 test.
