# Install

## Prebuilt binaries

Install the latest [GitHub release](https://github.com/nathanBurg/small-classification-models/releases)
on Linux (x86_64 or aarch64, glibc) or macOS (arm64).
The older v0.1.1 release has only the Linux x86_64 archive.

```bash
curl -fsSL https://raw.githubusercontent.com/nathanBurg/small-classification-models/main/scripts/install.sh | sh
```

The installer checks the archive against the release's `SHA256SUMS` using
`sha256sum` or `shasum -a 256` before extracting `scm` into `~/.local/bin`.
Add that directory to your `PATH` and run `scm --version`. Prebuilt binaries
require neither Rust nor OpenSSL development tools.

When piped to `sh`, the installer selects the matching archive from the latest
release. In a checkout, `scripts/install.sh` defaults to the workspace version
in `Cargo.toml`. Set `SCM_VERSION` without the leading `v` to pin a version,
or `SCM_TARGET` to override platform detection. For example, to check a
release from a checkout without installing it, run `scripts/install.sh --dry-run`.

Use `--prefix DIR` or `SCM_PREFIX` to change the destination. Use `--source`
or `SCM_RELEASE_BASE` to select a local directory, `file://` directory or HTTPS
release URL. Command-line options take precedence. The installer rejects
HTTP downloads, unsafe archive paths and links. It replaces an existing
`scm` symlink without following it.

## Build the Rust CLI

From the repository root, use the toolchain pinned in `rust-toolchain.toml`.

```bash
cargo build --locked -p scm-cli
# or a release build
cargo build --release --locked -p scm-cli
```

Run `target/debug/scm` (or `target/release/scm` for a release build). Put
the corresponding directory first on your PATH to run it as `scm`.

```bash
target/debug/scm --help
target/debug/scm doctor --json
```

For Rust `scm train`, start with tabular features in CSV or Parquet.
Raw image and text folders are outside that training path. See the
[encoder guide](encoders.md) for the separate Rust text embedding command.

The default CPU encoder backend uses `ort` 2.0.0-rc.10. On a cold build, `ort-sys`
downloads and verifies a SHA-256-pinned ONNX Runtime 1.22 archive from
`cdn.pyke.io`. On Linux it reuses the extracted runtime in
`~/.cache/ort.pyke.io`. Only the `ort-sys` build script uses
native-tls for that download. Install `libssl-dev` and `pkg-config` for the
downloader and `g++` for linking ONNX Runtime on Debian or Ubuntu.

The runtime is linked during the build. Plan for roughly 20–30 MB of
additional release binary size. Running the CLI does not download the
runtime. `scm embed` takes local encoder files via `--model-dir`.

The Linux and macOS `scm` binary does not link OpenSSL. Hub HTTPS uses rustls with
the system trust store on both platforms.
Windows builds keep the system TLS stack (Schannel) so they need no C compiler for TLS.

Windows builds use the encoder stub. To build the stub on other platforms,
run `cargo build -p scm-cli --no-default-features`.

## Package a release binary

Run the command for the build host. macOS packaging uses Xcode Command
Line Tools and Python 3. Linux cross-builds require the Rust target, Zig
and `cargo-zigbuild`.

```bash
scripts/package_release.sh --target x86_64-unknown-linux-gnu
scripts/package_release.sh --target aarch64-unknown-linux-gnu
scripts/package_release.sh --target aarch64-apple-darwin
```

Pass `--binary PATH` to package an existing binary. The packager writes
`scm-<version>-<target>.tar.gz` and updates `SHA256SUMS` in `dist/release/`.
To install from that directory, run `scripts/install.sh --binary --source dist/release`.

Each release archive contains the `scm` binary (top-level member) and the
license files `LICENSE`, `licenses/THIRD_PARTY_NOTICES.md`,
`licenses/DINOv3-LICENSE.md`, `licenses/onnxruntime/LICENSE`,
`licenses/onnxruntime/ThirdPartyNotices.txt`, and
`licenses/parquet-NOTICE.txt`, as regular files only (no directory entries).

Pushing a tag matching the workspace version (`v<version>`) to the public
repository builds and smoke-tests each native binary, attaches the three
archives and combined checksums to the GitHub release, and publishes the
container image. A manual Release workflow run builds and tests the
binary artifacts and builds the container image for both architectures, without
publishing anything.

## Container image

The GHCR image supports Linux amd64 and arm64. Use `latest` or the release
version without the leading `v`. Mount a saved model directory readable by
UID 10001 at `/model`. The entrypoint runs `scm serve` on port 8000. Keep the
host port on loopback because the server has no authentication or TLS.

```bash
docker run --rm -p 127.0.0.1:8000:8000 -v "$PWD/model:/model:ro" ghcr.io/nathanburg/small-classification-models:latest
```

To build locally, run `docker build -t scm-serve .` from the repository root
and substitute `scm-serve` for the image above.

## Install smoke

`scripts/install_smoke.sh --dist DIR` installs from the archive and
`SHA256SUMS` in `DIR/release` into a temporary prefix. It runs
`scm --version` and `scm doctor --json` on the installed binary.
With `--sweep`, it also runs `scm sweep` and `scm predict` on a small
tabular dataset. The smoke check works offline.

```bash
scripts/install_smoke.sh --dist dist
scripts/install_smoke.sh --dist dist --sweep
```
