#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C

usage() {
  echo 'Usage: package_release.sh [--target TRIPLE] [--version V] [--out DIR] [--binary PATH]'
}

die() {
  printf 'package_release.sh: %s\n' "$*" >&2
  exit 1
}

root=$(cd "$(dirname "$0")/.." && pwd)
target=''
version=''
binary=''
out=$root/dist/release

while (( $# )); do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --target|--version|--out|--binary)
      [[ -n ${2:-} && $2 != --* ]] || die "missing value for $1"
      case "$1" in
        --target) target=$2 ;;
        --version) version=$2 ;;
        --out) out=$2 ;;
        --binary) binary=$2 ;;
      esac
      shift 2
      ;;
    *) usage >&2; die "unknown argument: $1" ;;
  esac
done

if [[ -z $target || -z $binary ]]; then
  host=$(cd "$root" && rustc -vV | awk '$1 == "host:" {print $2}')
  target=${target:-$host}
fi
case "$target" in
  x86_64-unknown-linux-gnu|aarch64-unknown-linux-gnu) ;;
  *) die "unsupported target '$target' (expected x86_64-unknown-linux-gnu or aarch64-unknown-linux-gnu)" ;;
esac

if [[ -z $version ]]; then
  version=$(awk -F '"' '
    /^\[/ { workspace = ($0 ~ /^\[workspace\.package\]/) }
    workspace && /^version[[:space:]]*=/ { print $2; exit }
  ' "$root/Cargo.toml")
fi
[[ $version =~ ^[[:alnum:]][[:alnum:].+-]*$ ]] || die "invalid version '$version'"

if [[ -z $binary ]]; then
  target_dir=${CARGO_TARGET_DIR:-$root/target}
  build=(build)
  binary=$target_dir/release/scm
  if [[ $target != "$host" ]]; then
    command -v cargo-zigbuild >/dev/null || die "cross-building for $target requires cargo-zigbuild"
    build=(zigbuild --target "$target")
    binary=$target_dir/$target/release/scm
  fi
  (cd "$root" && cargo "${build[@]}" --release --locked -p scm-cli --target-dir "$target_dir")
  [[ $binary == /* ]] || binary=$root/$binary
fi
[[ -f $binary ]] || die "binary not found: $binary"

mkdir -p -- "$out"
stage=$(mktemp -d -- "$out/.package.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
install -m 755 -- "$binary" "$stage/scm"

# Public release archives also carry the license texts and third-party notices,
# as regular files only (no directory entries), matching docs/install.md.
licenses=(
  LICENSE
  licenses/THIRD_PARTY_NOTICES.md
  licenses/DINOv3-LICENSE.md
  licenses/onnxruntime/LICENSE
  licenses/onnxruntime/ThirdPartyNotices.txt
  licenses/parquet-NOTICE.txt
)
for file in "${licenses[@]}"; do
  [[ -f $root/$file ]] || die "missing license file $file"
  mkdir -p -- "$stage/$(dirname -- "$file")"
  install -m 644 -- "$root/$file" "$stage/$file"
done

# Inspect the staged ELF without executing it, including for cross builds.
if command -v readelf >/dev/null; then
  readelf -d -- "$stage/scm" > "$stage/dynamic"
elif command -v objdump >/dev/null; then
  objdump -p -- "$stage/scm" > "$stage/dynamic"
else
  die 'need readelf or objdump to inspect ELF dependencies'
fi
if awk '
  ($1 == "NEEDED" || $2 == "(NEEDED)") && $NF ~ /(^|\[|\/)lib(ssl|crypto)\.so(\.|\]|$)/ {
    print
    found = 1
  }
  END { exit !found }
' "$stage/dynamic" >&2; then
  die 'refusing to package a binary with an OpenSSL runtime dependency'
fi

archive="scm-$version-$target.tar.gz"
tar --sort=name --owner=0 --group=0 --numeric-owner --mtime="@${SOURCE_DATE_EPOCH:-0}" \
  --no-recursion -C "$stage" -cf - scm "${licenses[@]}" | gzip -n > "$stage/$archive"
checksum=$(cd "$stage" && sha256sum -- "$archive")

# Serialize manifest updates when different targets finish together.
exec 9<"$out"
flock -x 9
if [[ -f $out/SHA256SUMS ]]; then
  awk -v name="$archive" '$2 != name && $2 != "*" name' "$out/SHA256SUMS" > "$stage/SHA256SUMS"
fi
printf '%s\n' "$checksum" >> "$stage/SHA256SUMS"
mv -fT -- "$stage/$archive" "$out/$archive"
mv -fT -- "$stage/SHA256SUMS" "$out/SHA256SUMS"

printf '%s  %s\n' "${checksum%% *}" "$out/$archive"
