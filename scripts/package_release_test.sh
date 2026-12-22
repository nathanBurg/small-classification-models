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
mac=aarch64-apple-darwin
version=1.2.3-test
out="$work/release archives"
binary="$work/input binary"
cp /usr/bin/true "$binary"
package=("$scripts/package_release.sh" --binary "$binary" --version "$version" --out "$out")
targets=("$x86" "$arm")
hash=(sha256sum)
mkdir "$work/tools"
if [[ $(uname -s) == Darwin ]]; then
  targets=("$mac" "$x86" "$arm")
  hash=(shasum -a 256)
  # Use the host binary as a fixture for Linux archive and installer tests.
  # Only the Mach-O inspection runs against real headers here.
  printf '#!/bin/sh\nexit 0\n' > "$work/tools/readelf"
  chmod +x "$work/tools/readelf"
  export PATH="$work/tools:$PATH"
else
  reject 'requires macOS' "${package[@]}" --target "$mac"
fi
target=${targets[0]}
archive=scm-$version-$target.tar.gz
export SOURCE_DATE_EPOCH=946684800
unset SCM_VERSION

"${package[@]}" --target "$target"
expected_members=$'scm\nLICENSE\nlicenses/THIRD_PARTY_NOTICES.md\nlicenses/DINOv3-LICENSE.md\nlicenses/onnxruntime/LICENSE\nlicenses/onnxruntime/ThirdPartyNotices.txt\nlicenses/parquet-NOTICE.txt'
[[ $(tar -tzf "$out/$archive") == "$expected_members" ]] || fail 'expected scm plus the license files, with no directory entries'
tar -tvzf "$out/$archive" | awk '$1 !~ /^-/ { bad = 1 } END { exit bad }' || fail 'expected only regular files'
root=$(cd "$scripts/.." && pwd)
while IFS= read -r member; do
  tar -xOzf "$out/$archive" "$member" | cmp - "$root/$member" || fail "archive member $member differs from the repository file"
done <<< "${expected_members#scm?}"
tar -xOzf "$out/$archive" scm | cmp - "$binary"
(cd "$out" && "${hash[@]}" "$archive" | cmp - SHA256SUMS && "${hash[@]}" -c SHA256SUMS)
cp "$out/$archive" "$work/first.tar.gz"

for other in "${targets[@]:1}"; do
  "${package[@]}" --target "$other"
done
touch -t 200101010101 "$binary"
"${package[@]}" --target "$target"
cmp "$work/first.tar.gz" "$out/$archive"

# Exercise a plain piped install without a checkout or version override.
SCM_RELEASE_BASE="$out" SCM_PREFIX="$work/bin" SCM_TARGET=$target sh < "$scripts/install.sh"
cmp "$binary" "$work/bin/scm"
printf 'corrupt' >> "$out/$archive"
reject 'checksum mismatch' env SCM_TARGET=$target sh -s -- --source "$out" --dry-run < "$scripts/install.sh"

# Repacking must replace the old hash and retain the other entries.
printf '\0' >> "$binary"
"${package[@]}" --target "$target"
(cd "$out" && "${hash[@]}" -c SHA256SUMS &&
  diff -u <("${hash[@]}" scm-*.tar.gz | sort) <(sort SHA256SUMS))

for triple in "${targets[@]}"; do
  SCM_TARGET=$triple SCM_VERSION=$version "$scripts/install.sh" --binary --source "$out" --dry-run
done

# A directory can contain more than one release. Never guess between them.
"${package[@]}" --target "$target" --version 1.2.4
reject 'expected one archive' env SCM_TARGET=$target sh -s -- --source "$out" --dry-run < "$scripts/install.sh"
SCM_TARGET=$target SCM_VERSION=1.2.4 sh -s -- --source "$out" --dry-run < "$scripts/install.sh"

for unsupported in x86_64-pc-windows-msvc x86_64-apple-darwin x86_64-unknown-linux-musl; do
  reject 'unsupported target' "${package[@]}" --target "$unsupported"
done

if [[ $(uname -s) == Darwin ]]; then
  reject 'cannot inspect Mach-O dependencies' "${package[@]}" --target "$mac" --binary "$scripts/install.sh"
  cat > "$work/tools/otool" <<'STUB'
#!/bin/sh
printf '\t@rpath/%s (compatibility version 3.0.0, current version 3.0.0)\n' "$TEST_SONAME"
STUB
  chmod +x "$work/tools/otool"
  for soname in libssl.3.dylib libcrypto.dylib; do
    reject 'OpenSSL runtime dependency' env TEST_SONAME="$soname" "${package[@]}" --target "$mac"
  done
fi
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
