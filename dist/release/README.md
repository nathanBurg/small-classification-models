# Release binaries

This directory holds release archives named `scm-<version>-<target>.tar.gz`
(`scm-<version>-<target>.zip` for Windows targets). The accompanying
`SHA256SUMS` file uses `sha256sum` format (64 hex digits, two spaces, filename).

Build output in this directory is gitignored.

Each archive must contain the `scm` binary (top-level member) and the license
files `LICENSE`, `licenses/THIRD_PARTY_NOTICES.md`, `licenses/DINOv3-LICENSE.md`,
`licenses/onnxruntime/LICENSE`, `licenses/onnxruntime/ThirdPartyNotices.txt`, and
`licenses/parquet-NOTICE.txt`. Include only regular files, not directory entries.
See [docs/install.md](../../docs/install.md#release-binary).
