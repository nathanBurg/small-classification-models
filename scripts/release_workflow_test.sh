#!/usr/bin/env bash
# Check the release job dependencies and exercise the actual manifest command offline.
set -euo pipefail
cd "$(dirname "$0")/.."
workflow=.github/workflows/release.yml

job() {
  awk -v key="$1:" '/^  [a-zA-Z0-9_-]+:/ { selected = ($1 == key) } selected' "$workflow"
}

needs() {
  if ! job "$1" | awk -F '[][ ,]+' -v dependency="$2" '
    { sub(/#.*/, "") }
    /^    needs:/ { for (i = 3; i <= NF; i++) if ($i == dependency) found = 1 }
    /^    if:/ && /(always|failure|cancelled)\(/ { overrides_success = 1 }
    END { exit (!found || overrides_success) }
  '; then
    echo "release workflow: $1 must require $2 to succeed" >&2
    exit 1
  fi
}
needs release image-validate
needs image release
needs manifest image

work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
job manifest | awk '
  /^      - / { publish = ($0 == "      - name: Publish multi-architecture image") }
  /^        run: \|$/ && publish { body = 1; next }
  body && /^          / { print substr($0, 11); next }
  NF { body = 0 }
' > "$work/publish"
cd "$work"
export IMAGE=registry.invalid/scm
printf '%s\n' "$IMAGE@amd64" > amd64.txt
printf '%s\n' "$IMAGE@arm64" > arm64.txt

# Capture argv. Only the fixture files and shim are needed by the publish step.
ln -s "$(command -v cat)" cat
printf '#!/bin/sh\nprintf "%%s\\n" "$@" >> actual\n' > docker
chmod +x docker
for tag in v0.3.5 v0.4.0-rc1; do
  : > actual
  GITHUB_REF_NAME=$tag PATH="$work" "$BASH" -eu publish
  expected=(buildx imagetools create --tag "$IMAGE:${tag#v}")
  if [[ $tag == v0.3.5 ]]; then expected+=(--tag "$IMAGE:latest"); fi
  printf '%s\n' "${expected[@]}" "$IMAGE@amd64" "$IMAGE@arm64" | diff -u - actual
done
echo 'release workflow: ok'
