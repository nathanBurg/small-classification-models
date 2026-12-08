# Encoders

## Tabular training

The Rust CLI supports CSV and Parquet training with `tabular-passthrough`.
The table supplies the features directly and its last column supplies the
training label. There are no model weights to fetch. See the
[SCM skill](../skills/scm/SKILL.md) for the tabular workflow.

## Text embeddings with ONNX Runtime

Rust `scm embed` is a separate CPU path for a text dataset directory with
`dataset.json` and `items.parquet`. Default Linux and macOS builds include
ONNX Runtime; Windows and `--no-default-features` builds are stubs.

```bash
cargo build --locked -p scm-cli
scm embed ./dataset --model-dir ./local-model --registry contracts/encoders.json
```

The default text encoder is `minilm-l6`. The model directory must contain
`{name}.onnx` and `tokenizer.json`, such as `minilm-l6.onnx` and
`tokenizer.json` for the default. The command uses the local files and
writes embeddings to the embedding cache.

Supply the registry with `--registry`, or let the CLI use
`SCM_ENCODERS_JSON` and then `contracts/encoders.json` as the fallback.
`--device auto` runs on CPU, as does `--device cpu`. Non-CPU devices
and audio encoders return `NOT_IMPLEMENTED`.

## Registry ids and modalities

Use `scm encoders list` to inspect entries in the
[encoder registry](../contracts/encoders.json). The optional `--modality`
flag filters the list. Registry entries include encoders awaiting a Rust port.

```bash
scm encoders list --registry contracts/encoders.json --modality text
```

## Prefetch encoder files

`scm encoders pull NAME` fetches the files specified by a registry entry.
The list and pull commands use the same `--registry` and fallback paths as
`scm embed`. Use `--out` to choose the destination. The default is
`SCM_ENCODERS_DIR/<name>` or `~/.cache/scm/encoders/<name>`.

Pull downloads from the Hugging Face Hub over HTTPS using Rust. Set
`HF_TOKEN` for private or gated repos and `HF_ENDPOINT` to override the Hub
URL. Pull verifies the registry SHA-256 and size pins when present and writes
the files atomically. Python is unnecessary.

Set `SCM_ENCODER_SRC` to a directory containing the expected filenames to
copy files locally without contacting the Hugging Face Hub. For example,
use a directory that already contains the pinned MiniLM tokenizer.

```bash
SCM_ENCODER_SRC=./local-files scm encoders pull minilm-l6 --out ./local-model
```

The current MiniLM entry pulls only `tokenizer.json`. Supply the ONNX
model separately before running `scm embed`. Some DINOv2 entries pin ONNX artifacts
published on the Hugging Face Hub under nathanb1 by revision, size, and SHA-256. Pull uses files
from the supplied registry and does not publish a model catalog.

## Image embeddings in Rust

`scm embed` supports image datasets with DINOv2. The default image encoder
is `dinov2-small`. Pass `--encoder dinov2-small` for image datasets because
the CLI flag defaults to the text encoder `minilm-l6`. The registry's
`dinov3-vits16` encoder is opt-in. Its weights are distributed under the
[DINOv3 License](../licenses/DINOv3-LICENSE.md). Those weights are not covered by the repository's
Apache-2.0 license, which applies to the source code.

The `scm-encoders` library supports local ONNX exports for DINOv2 small,
small with registers, and base. Use `LoadedEncoder::embed_images` for PNG
or JPEG files and `LoadedEncoder::embed_pixels` for preprocessed float32
NCHW tensors.
