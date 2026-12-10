# Third-party notices

SCM's own source code is licensed under the Apache License 2.0 (see [LICENSE](../LICENSE)).
This directory collects license texts and notices for third-party components that SCM
redistributes or statically links. See [docs/citations.md](../docs/citations.md) for the
full list of upstream models, datasets and papers, with citations.

| File | What it covers | License |
| --- | --- | --- |
| [DINOv3-LICENSE.md](DINOv3-LICENSE.md) | DINOv3 ViT-S/16 weights (opt-in encoder `dinov3-vits16`), copied unchanged from [`timm/vit_small_patch16_dinov3.lvd1689m`](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m) | DINOv3 License (Meta) |
| [onnxruntime/LICENSE](onnxruntime/LICENSE) | ONNX Runtime 1.22.0, statically linked into the `scm` binary through the `ort`/`ort-sys` crates (2.0.0-rc.10) | MIT (Microsoft) |
| [onnxruntime/ThirdPartyNotices.txt](onnxruntime/ThirdPartyNotices.txt) | Third-party components inside ONNX Runtime 1.22.0, from the [ONNX Runtime v1.22.0 tag](https://github.com/microsoft/onnxruntime/blob/v1.22.0/ThirdPartyNotices.txt) | Various |
| [parquet-NOTICE.txt](parquet-NOTICE.txt) | NOTICE file of the `parquet` crate 59.3.3 (Apache Arrow), which SCM uses to read and write Parquet | Apache-2.0 |

The encoder weights themselves are not bundled in the repository, release archives, or
Docker image. `scm encoders pull` downloads them from the ONNX exports under
[nathanb1](https://huggingface.co/nathanb1) on the Hugging Face Hub, where each export
carries its license.

Other Rust dependencies are recorded in `Cargo.lock`. Their licenses are checked with the
policy in [`deny.toml`](../deny.toml).
