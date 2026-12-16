# Install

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

Release archives are published on the GitHub Releases page as
`scm-<version>-<target>.tar.gz` with a `SHA256SUMS` file. For 0.3.1, the
x86_64 Linux archive is provided. For other platforms, build from source.

## Rust CLI build

Build with Rust 1.85 or newer using `cargo build -p scm-cli`. The default
CPU encoder backend uses `ort` 2.0.0-rc.10. On a cold build, `ort-sys`
downloads and verifies a SHA-256-pinned ONNX Runtime 1.22 archive from
`cdn.pyke.io`. On Linux it reuses the extracted runtime in
`~/.cache/ort.pyke.io`. On Linux, only the `ort-sys` build script uses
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

## Prebuilt Linux binary

From a checkout of the matching release, install the published archive with
`scripts/install.sh --binary`. To install from locally packaged archives,
run `scripts/install.sh --binary --source dist/release`.

To build and package either Linux GNU target, run the corresponding command
on Linux (Cargo downloads dependencies unless CARGO_NET_OFFLINE is set).
Cross-compiling also requires the Rust target, Zig, and `cargo-zigbuild`.

```bash
scripts/package_release.sh --target x86_64-unknown-linux-gnu
scripts/package_release.sh --target aarch64-unknown-linux-gnu
```

The packager writes the archive and updates `dist/release/SHA256SUMS`.
Pass `--binary PATH` to package an existing binary for the selected target.
Maintainers publish the archives and checksums to GitHub Releases separately.

## Release binary

Build the release CLI with `cargo build --release --locked -p scm-cli`.
For a local release source, package the binary as the top-level `scm` member
of `scm-<version>-<target>.tar.gz`. For Windows, use a `.zip` archive with
`scm.exe`. Include the license files alongside the binary: `LICENSE`,
`licenses/THIRD_PARTY_NOTICES.md`, `licenses/DINOv3-LICENSE.md`,
`licenses/onnxruntime/LICENSE`, `licenses/onnxruntime/ThirdPartyNotices.txt`,
and `licenses/parquet-NOTICE.txt`. Add only regular files, not directory
entries, because the installer rejects archives that contain directories or
other non-file members. For example:

```sh
tar --owner=0 --group=0 --numeric-owner -czf dist/release/scm-<version>-<target>.tar.gz \
  scm LICENSE licenses/THIRD_PARTY_NOTICES.md licenses/DINOv3-LICENSE.md \
  licenses/onnxruntime/LICENSE licenses/onnxruntime/ThirdPartyNotices.txt \
  licenses/parquet-NOTICE.txt
```

Put the archive in `dist/release/` with a `SHA256SUMS` file in
`sha256sum` format (64 hex digits, two spaces, then the filename).
The installer reads `workspace.package.version` from `Cargo.toml` unless
`SCM_VERSION` is set.

The installer detects `x86_64-unknown-linux-gnu`, `aarch64-unknown-linux-gnu`,
`aarch64-apple-darwin`, `x86_64-apple-darwin`, and `x86_64-pc-windows-msvc`.
Set `SCM_TARGET` to override detection.

`scripts/install.sh --binary` checks the matching SHA-256 entry before
extracting. The default prefix is `$HOME/.local/bin`. Override it with
`--prefix` or `SCM_PREFIX`. With `--dry-run`, the installer checks the checksum
and prints the plan without writing to the prefix.

`--source` overrides `SCM_RELEASE_BASE`. The default is the GitHub release download
URL for `v0.3.1`. HTTPS downloads require
`curl --proto '=https' --proto-redir '=https'`. The installer refuses
`http://` and copies files directly from `file://` and local directories.

The installer lists members with `tar` or `unzip` and refuses absolute
paths, parent traversal, and non-regular members, including links and
directories. It extracts only `scm` or `scm.exe`, sets the staged file to
mode `755`, and renames it over the destination. This replaces an existing
symlink. The installer removes temporary files on exit.

```bash
scripts/install.sh --binary --source dist/release --prefix "$HOME/.local/bin"
```

The installer uses `sha256sum` when available and `shasum -a 256` otherwise.

## Container image

Build the serving image from the repository root with the provided Dockerfile.

```bash
docker build -t scm-serve .
```

The project does not publish container images to any registry.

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
