# Contributing to SCM

Thank you for your interest in contributing to Small Classification Models.
By participating, you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).
By contributing, you also agree that your contributions are licensed under the
Apache License 2.0.

## Getting started

### Prerequisites

Use the Rust toolchain pinned in `rust-toolchain.toml`, including rustfmt
and clippy.

### Setup

```bash
git clone https://github.com/nathanBurg/small-classification-models.git
cd small-classification-models
cargo build --locked -p scm-cli
```

## Development workflow

1. Open an issue for a bug or a substantial change when you can. Small fixes
   can go straight to a pull request.
2. Create a branch from the current `main`.
3. Make a focused change, with tests for new behavior or a regression.
4. Run the checks below and open a pull request against `main`.

Please keep pull requests reviewable. Conventional commit messages are
appreciated. Changes are squash-merged.

## Running checks

The local CI entry point is [`scripts/ci.sh`](scripts/ci.sh). After the
setup above:

```bash
bash scripts/ci.sh
```

That script checks Rust formatting, builds the workspace, and runs clippy and
workspace tests, including the docs check. It also cross-checks Windows when
the target is available and runs
`scripts/docker_context_check.sh`.
The default Rust checks use ONNX Runtime on supported non-Windows targets.
Cargo downloads the pinned runtime on a cold build. To run the native Rust
checks with the stub backend, use:

```bash
SCM_CI_ORT=0 bash scripts/ci.sh
```

You can also run pieces yourself:

```bash
cargo fmt --all --check
cargo build --workspace --all-features
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace
# Run the cross-checks when the Windows target is installed.
cargo check --target x86_64-pc-windows-gnu -p scm-cache
cargo check --target x86_64-pc-windows-gnu -p scm-encoders -p scm-cli
scripts/docker_context_check.sh
```

## Code style

- **Rust:** `cargo fmt`, no `clippy` warnings, document public APIs, and
  justify any `unsafe` blocks.
- Do not commit secrets, tokens, or credentials. Do not print them in logs
  or test output.

## Contracts

`contracts/` is the source of truth for shared JSON schemas. It is the only
copy in git. A change under
`contracts/` should:

- Prefer additive updates over breaking ones
- Bump `schema_version` when the change is breaking
- Update fixtures
- Update the Rust implementation

## Documentation

If you change a user-facing command, flag, encoder, or install step, update
the matching page under `docs/` (and the README if the quickstart is
affected). `docs/cli.md` is the Rust CLI guide. The docs check
(`cargo test -p scm-cli --test docs_check`) verifies relative links and anchors
and checks that the page names every subcommand listed by `scm --help`.

## Reporting issues

Please include the command you ran, the version from `scm --version`, your
OS, and a minimal way to reproduce the problem. Do not
attach secrets, private datasets, or credentials.

Security-sensitive reports should follow the private path in
[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md#enforcement) rather than a public
issue. A dedicated `SECURITY.md` is a planned follow-up.

## Questions

Open a GitHub issue for design questions or proposed features. Please browse
existing issues and discussions first.
