#!/usr/bin/env bash
# A filtered context must report each explicitly declared target Cargo can resolve.
set -euo pipefail
cd "$(dirname "$0")/.."
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
mkdir "$work/scripts"
cp scripts/docker_context_check.sh "$work/scripts/"
cp rust-toolchain.toml "$work/"
cd "$work"

cat > Cargo.toml <<'TOML'
[workspace]
members = ["crates/*"]
resolver = "2"
TOML
for crate in scm-cli other; do
  mkdir -p "crates/$crate/src"
  touch "crates/$crate/src/lib.rs"
done
cat > crates/scm-cli/Cargo.toml <<'TOML'
[package]
name = "scm-cli"
version = "0.1.0"
edition = "2024"
[[test]]
name = "plain"
[["test"]]
name = "quoted"
[[bench]]
name = "speed"
[[example]]
name = "usage"
TOML
cat > crates/other/Cargo.toml <<'TOML'
test = [{ name = "inline", path = "custom tests/inline.rs" }]
[package]
name = "other"
version = "0.1.0"
edition = "2024"
TOML
targets=(crates/scm-cli/{tests/plain.rs,tests/quoted/main.rs,benches/speed.rs,examples/usage.rs}
         "crates/other/custom tests/inline.rs")
for path in "${targets[@]}"; do
  mkdir -p "${path%/*}"
  touch "$path"
done
printf '%s\n' "${targets[@]}" > .dockerignore
cat > Dockerfile <<'DOCKER'
FROM scratch
WORKDIR /src
COPY Cargo.toml Cargo.lock rust-toolchain.toml ./
COPY crates/ ./crates/
DOCKER
cargo generate-lockfile --offline
if scripts/docker_context_check.sh > result 2>&1; then
  echo 'docker context accepted excluded target files' >&2
  exit 1
fi
for path in "${targets[@]}"; do
  grep -Fq "'$path'" result || { cat result >&2; exit 1; }
done
: > .dockerignore
scripts/docker_context_check.sh
