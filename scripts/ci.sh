#!/usr/bin/env bash
# Local CI steps:
#   cargo fmt --all --check
#   cargo build --workspace --all-features
#   cargo clippy --workspace --all-targets --all-features -- -D warnings
#   cargo test --workspace
#   With SCM_CI_ORT=0, run native clippy and tests with --no-default-features.
#   cargo check --target x86_64-pc-windows-gnu -p scm-encoders -p scm-cli
#   scripts/docker_context_check.sh
# The Windows check is skipped when rustup is missing or the target cannot be added.
set -euo pipefail
cd "$(dirname "$0")/.."

cargo fmt --all --check
scripts/package_release_test.sh
python3 scripts/install_test.py
scripts/release_workflow_test.sh
scripts/docker_context_test.sh
# Default tests exercise the hash-pinned ONNX Runtime. Keep the all-features
# build and lint checks for optional backends such as Metal.
if [[ "${SCM_CI_ORT:-1}" == 0 ]]; then
  cargo clippy --all-targets --no-default-features -- -D warnings
  cargo test --workspace --no-default-features
else
  cargo build --workspace --all-features
  cargo clippy --workspace --all-targets --all-features -- -D warnings
  cargo test --workspace
fi

if ! command -v rustup >/dev/null 2>&1; then
  echo "skip: windows target unavailable" >&2
elif rustup target list --installed 2>/dev/null | grep -qx 'x86_64-pc-windows-gnu' \
  || rustup target add x86_64-pc-windows-gnu; then
  cargo check --target x86_64-pc-windows-gnu -p scm-cache
  cargo check --target x86_64-pc-windows-gnu -p scm-encoders -p scm-cli
else
  echo "skip: windows target unavailable" >&2
fi

# No Docker needed: checks the filtered build context (and lints if hadolint exists).
scripts/docker_context_check.sh
