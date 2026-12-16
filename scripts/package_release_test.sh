#!/usr/bin/env bash
set -euo pipefail

scripts=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT

fail() {
  printf 'package_release_test.sh: %s\n' "$*" >&2
  exit 1
}

reject() {
  local expected=$1
  shift
  if "$@" > "$work/error" 2>&1; then
    fail "expected rejection: $expected"
  fi
  grep -Fq -- "$expected" "$work/error" || { cat "$work/error" >&2; fail "expected: $expected"; }
}

x86=x86_64-unknown-linux-gnu
arm=aarch64-unknown-linux-gnu
version=1.2.3-test
out="$work/release archives"
binary="$work/input binary"
cp /bin/true "$binary"
package=("$scripts/package_release.sh" --binary "$binary" --version "$version" --out "$out")
archive=scm-$version-$x86.tar.gz
export SOURCE_DATE_EPOCH=946684800

"${package[@]}" --target "$x86"
expected_members=$'scm\nLICENSE\nlicenses/THIRD_PARTY_NOTICES.md\nlicenses/DINOv3-LICENSE.md\nlicenses/onnxruntime/LICENSE\nlicenses/onnxruntime/ThirdPartyNotices.txt\nlicenses/parquet-NOTICE.txt'
[[ $(tar -tzf "$out/$archive") == "$expected_members" ]] || fail 'expected scm plus the license files, with no directory entries'
tar -tvzf "$out/$archive" | awk '$1 !~ /^-/ { bad = 1 } END { exit bad }' || fail 'expected only regular files'
root=$(cd "$scripts/.." && pwd)
while IFS= read -r member; do
  tar -xOzf "$out/$archive" "$member" | cmp - "$root/$member" || fail "archive member $member differs from the repository file"
done <<< "${expected_members#scm?}"
tar -xOzf "$out/$archive" scm | cmp - "$binary"
(cd "$out" && sha256sum -- "$archive" | cmp - SHA256SUMS && sha256sum -c SHA256SUMS)
cp "$out/$archive" "$work/first.tar.gz"

"${package[@]}" --target "$arm"
touch -d @1 "$binary"
"${package[@]}" --target "$x86"
cmp "$work/first.tar.gz" "$out/$archive"

# Change the input without affecting its ELF headers. Repacking must replace
# the old hash and retain the other target's entry.
printf '\0' >> "$binary"
"${package[@]}" --target "$x86"
(cd "$out" && sha256sum -c SHA256SUMS &&
  diff -u <(sha256sum -- "$archive" "scm-$version-$arm.tar.gz" | sort) <(sort SHA256SUMS))

SCM_TARGET=$x86 SCM_VERSION=$version "$scripts/install.sh" --binary --source "$out" --dry-run

for unsupported in x86_64-pc-windows-msvc aarch64-apple-darwin x86_64-unknown-linux-musl; do
  reject 'unsupported target' "${package[@]}" --target "$unsupported"
done

mkdir "$work/tools"
cat > "$work/tools/readelf" <<'STUB'
#!/bin/sh
printf ' 0x0000000000000001 (NEEDED)             Shared library: [%s]\n' "$TEST_SONAME"
STUB
chmod +x "$work/tools/readelf"
for soname in libssl.so.3 libcrypto.so.1.1; do
  reject 'OpenSSL runtime dependency' env PATH="$work/tools:$PATH" TEST_SONAME="$soname" \
    "${package[@]}" --target "$x86"
done

echo 'package_release_test.sh: ok'
