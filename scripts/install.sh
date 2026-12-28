#!/bin/sh
# Install the SCM release binary.
# Refuses a missing SHA256SUMS entry or a mismatched sha256. POSIX sh.
set -eu

tmpdir=''
stage=''
cleanup() {
  if [ -n "$tmpdir" ]; then
    rm -rf "$tmpdir"
  fi
  if [ -n "$stage" ]; then
    rm -f "$stage"
  fi
}
trap cleanup 0
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

usage() {
  cat <<'EOF'
Usage: install.sh [--binary] [--prefix DIR] [--source DIR|URL] [--dry-run]
       install.sh --help

Verify the archive against SHA256SUMS and install scm (or scm.exe).
The prefix defaults to $HOME/.local/bin or $SCM_PREFIX.
--dry-run verifies the checksum and prints the plan without writing the prefix.
Sources may be a local directory, file:// directory, or https:// URL.
HTTPS requires curl. SCM_RELEASE_BASE overrides the default release URL.
SCM_VERSION overrides the checkout version or the latest release when piped.
SCM_TARGET overrides OS and CPU detection.
EOF
}

die() {
  printf 'install.sh: %s\n' "$1" >&2
  exit 1
}

lookup_hash() {
  _name=$1
  _sums=$2
  awk -v name="$_name" '
    BEGIN { found = 0 }
    {
      line = $0
      gsub(/\r/, "", line)
      sub(/^[ \t]+/, "", line)
      if (line == "" || substr(line, 1, 1) == "#") next
      n = split(line, f, /[ \t]+/)
      if (n < 2) next
      hash = f[1]
      file = f[2]
      sub(/^\*/, "", file)
      sub(/.*\//, "", file)
      if (file == name) {
        print hash
        found = 1
        exit 0
      }
    }
    END { if (found == 0) exit 1 }
  ' "$_sums"
}

hash_file() {
  _target=$1
  if command -v sha256sum >/dev/null 2>&1; then
    _sum=$(sha256sum "$_target") || die "sha256sum failed"
  elif command -v shasum >/dev/null 2>&1; then
    _sum=$(shasum -a 256 "$_target") || die "shasum failed"
  else
    die "need sha256sum or shasum"
  fi
  printf '%s\n' "$_sum" | awk '{print $1}'
}

normalize_hash() {
  _raw=$(printf '%s' "$1" | tr 'A-F' 'a-f')
  case $_raw in
    *[!0-9a-f]*) die "SHA256SUMS entry for $2 is not 64 hex digits" ;;
  esac
  if [ "${#_raw}" -ne 64 ]; then
    die "SHA256SUMS entry for $2 is not 64 hex digits"
  fi
  printf '%s\n' "$_raw"
}

require_entry() {
  if ! _found=$(lookup_hash "$1" "$2"); then
    die "no SHA256SUMS entry for $1"
  fi
  normalize_hash "$_found" "$1"
}

verify_file() {
  _base=$1
  _file=$2
  _sums=$3
  _expected=$(require_entry "$_base" "$_sums")
  _actual=$(hash_file "$_file")
  _actual=$(normalize_hash "$_actual" "$_base")
  if [ "$_actual" != "$_expected" ]; then
    die "checksum mismatch for $_base"
  fi
  printf 'install.sh: checksum ok for %s\n' "$_base"
}

download_https() {
  command -v curl >/dev/null 2>&1 || die "need curl to download over HTTPS"
  curl --proto '=https' --proto-redir '=https' --tlsv1.2 -fsSL --output "$2" "$1"
}

detect_target() {
  if [ -n "${SCM_TARGET:-}" ]; then
    printf '%s\n' "$SCM_TARGET"
    return
  fi
  _os=$(uname -s)
  _arch=$(uname -m)
  case "$_os:$_arch" in
    Linux:x86_64) printf '%s\n' x86_64-unknown-linux-gnu ;;
    Linux:aarch64|Linux:arm64) printf '%s\n' aarch64-unknown-linux-gnu ;;
    Darwin:arm64) printf '%s\n' aarch64-apple-darwin ;;
    Darwin:x86_64) printf '%s\n' x86_64-apple-darwin ;;
    MINGW*:x86_64|MSYS*:x86_64|CYGWIN*:x86_64) printf '%s\n' x86_64-pc-windows-msvc ;;
    *) die "unsupported platform: $_os $_arch" ;;
  esac
}

release_version() {
  if [ "${SCM_VERSION+x}" = x ]; then
    [ -n "$SCM_VERSION" ] || return 1
    printf '%s\n' "$SCM_VERSION"
    return
  fi
  # When piped to sh there is no checkout. Ignore the caller's Cargo.toml.
  case ${0##*/} in sh|bash|dash|zsh) return 0 ;; esac
  _root=$(CDPATH='' cd "$(dirname "$0")/.." && pwd)
  [ -f "$_root/Cargo.toml" ] || return 0
  awk '
    /^[[:space:]]*\[/ {
      workspace = ($0 ~ /^[[:space:]]*\[workspace\.package\][[:space:]]*(#.*)?$/)
    }
    workspace && /^[[:space:]]*version[[:space:]]*=[[:space:]]*"[^"]+"/ {
      split($0, fields, "\"")
      print fields[2]
      found = 1
      exit
    }
    END { if (!found) exit 1 }
  ' "$_root/Cargo.toml"
}

unpack_archive() (
  kind=$1
  archive=$2
  dest=$3
  member=$4
  export LC_ALL=C
  unset TAR_OPTIONS UNZIP UNZIPOPT ZIPINFO ZIPINFOOPT
  mkdir -p "$dest"
  if [ "$kind" = zip ]; then
    unzip -Z -1 "$archive" > "$dest/names" || die "refusing archive"
    unzip -Z -v "$archive" > "$dest/types" || die "refusing archive"
  else
    tar -Ptzf "$archive" > "$dest/names" || die "refusing archive"
    tar -Ptvzf "$archive" > "$dest/types" || die "refusing archive"
  fi
  found=0
  while IFS= read -r name; do
    path=$name
    case "$path" in
      *\\*) path=$(printf '%s' "$path" | tr '\\' '/') ;;
    esac
    case "$path" in
      /*|?:*|*..*) die "archive member $name escapes the archive" ;;
      */) die "archive member $name is not a regular file" ;;
    esac
    if [ "$name" = "$member" ]; then
      found=$((found + 1))
    fi
  done < "$dest/names"
  if ! awk -v kind="$kind" -v count="$(wc -l < "$dest/names")" '
    # ZIP permissions can omit the Unix type bits. Check the raw attributes
    # to distinguish mode-only entries from unrecognized special file types.
    kind == "zip" {
      if (/file attributes \([0-7]+ octal\):/) {
        mode = $0
        sub(/^.*\(/, "", mode)
        if (mode !~ /^(00|10)[0-7][0-7][0-7][0-7] octal\)/) bad = 1
        entries++
      } else if (/^[[:space:]]*non-MSDOS external file attributes:/) {
        if ($(NF - 1) !~ /^[08][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f]$/) bad = 1
        entries++
      } else if (/MS-DOS file attributes \([13579BbDdFf][0-9A-Fa-f] hex\)|MS-DOS file attributes \([0-9A-Fa-f][89A-Fa-f] hex\)/) {
        bad = 1
      }
      next
    }
    { entries++; if ($1 !~ /^-/) bad = 1 }
    END {
      if (bad) {
        print "archive member is not a regular file"
        exit 1
      }
      if (entries != count) exit 1
    }
  ' "$dest/types" > "$dest/error"; then
    die "$(cat "$dest/error"; [ -s "$dest/error" ] || printf 'refusing archive')"
  fi
  [ "$found" -gt 0 ] || die "archive is missing $member"
  [ "$found" -eq 1 ] || die "refusing archive with duplicate $member members"
  # Stream the selected member into a regular file under the private directory.
  if [ "$kind" = zip ]; then
    unzip -p "$archive" "$member" > "$dest/$member" || die "refusing archive"
  else
    tar -xOzf "$archive" "$member" > "$dest/$member" || die "refusing archive"
  fi
)

install_staged() {
  _src=$1
  _dest_dir=$2
  _name=$3
  mkdir -p "$_dest_dir"
  stage=$(mktemp "$_dest_dir/.scm.XXXXXX") || die "could not stage $_name"
  if ! cp -- "$_src" "$stage"; then
    rm -f "$stage"
    stage=''
    die "could not copy $_name"
  fi
  if ! chmod 755 "$stage"; then
    rm -f "$stage"
    stage=''
    die "could not chmod $_name"
  fi
  _destination=$_dest_dir/$_name
  if [ -L "$_destination" ] && [ -d "$_destination" ]; then
    # GNU and BSD mv use different flags for a symlink to a directory.
    mv -fT "$stage" "$_destination" 2>/dev/null ||
      mv -fh "$stage" "$_destination" || die "could not install $_name"
  elif [ -d "$_destination" ] || ! mv -f "$stage" "$_destination"; then
    rm -f "$stage"
    stage=''
    die "could not install $_name"
  fi
  stage=''
}

install_binary() {
  _given=$1
  _prefix=$2
  _version=$(release_version) || die "set SCM_VERSION"
  if [ -z "$_given" ]; then
    _given=https://github.com/nathanBurg/small-classification-models/releases
    if [ -n "$_version" ]; then
      _given=$_given/download/v$_version
    else
      _given=$_given/latest/download
    fi
  fi
  _remote=0
  case "$_given" in
    [Hh][Tt][Tt][Pp]://*) die "refusing http URL" ;;
    https://*) _remote=1; _source=$_given ;;
    file://*) _source=${_given#file://} ;;
    *) _source=$_given ;;
  esac
  _target=$(detect_target)
  case "$_target" in
    *windows*) _ext=zip; _member=scm.exe ;;
    *) _ext=tar.gz; _member=scm ;;
  esac
  tmpdir=$(mktemp -d)
  _sums=$tmpdir/SHA256SUMS
  if [ "$_remote" -eq 1 ]; then
    download_https "${_source%/}/SHA256SUMS" "$_sums" || die "could not download SHA256SUMS"
  else
    [ -d "$_source" ] || die "release source not found"
    [ -f "$_source/SHA256SUMS" ] || die "checksum file not found"
    cp -- "$_source/SHA256SUMS" "$_sums"
  fi
  if [ -z "$_version" ]; then
    # Accept exactly one safe version for this platform in the release.
    _version=$(awk -v suffix="-$_target.$_ext" '
      {
        file = $2
        sub(/\r$/, "", file)
        sub(/^\*/, "", file)
        pos = length(file) - length(suffix) + 1
        if (pos <= 5 || substr(file, pos) != suffix || file !~ /^scm-/) next
        version = substr(file, 5, pos - 5)
        if (version ~ /^[a-zA-Z0-9][a-zA-Z0-9.+-]*$/) { print version; matches++ }
      }
      END { if (matches != 1) exit 1 }
    ' "$_sums") || die "expected one archive for $_target in SHA256SUMS; set SCM_VERSION"
  fi
  _name="scm-${_version}-${_target}.${_ext}"
  if ! lookup_hash "$_name" "$_sums" >/dev/null; then
    die "no SHA256SUMS entry for $_name"
  fi
  _archive=$tmpdir/$_name
  if [ "$_remote" -eq 1 ]; then
    download_https "${_source%/}/$_name" "$_archive" || die "could not download $_name"
  else
    [ -f "$_source/$_name" ] || die "archive not found"
    cp -- "$_source/$_name" "$_archive"
  fi
  verify_file "$_name" "$_archive" "$_sums"
  if [ "$dry" -eq 1 ]; then
    printf 'install.sh: dry-run\n'
    printf 'install.sh: source %s\n' "$_given"
    printf 'install.sh: target %s\n' "$_target"
    printf 'install.sh: destination %s/%s\n' "$_prefix" "$_member"
    printf 'install.sh: not installing\n'
    exit 0
  fi
  unpack_archive "$_ext" "$_archive" "$tmpdir/unpack" "$_member"
  if [ ! -f "$tmpdir/unpack/$_member" ] || [ -L "$tmpdir/unpack/$_member" ]; then
    die "archive member $_member is not a regular file"
  fi
  install_staged "$tmpdir/unpack/$_member" "$_prefix" "$_member"
  printf 'install.sh: installed %s/%s\n' "$_prefix" "$_member"
}

dry=0
prefix=''
source=${SCM_RELEASE_BASE:-}

while [ $# -gt 0 ]; do
  case $1 in
    --help|-h)
      usage
      exit 0
      ;;
    --dry-run)
      dry=1
      shift
      ;;
    --binary)
      shift
      ;;
    --prefix)
      if [ $# -lt 2 ] || [ -z "$2" ]; then
        die "missing value for --prefix"
      fi
      prefix=$2
      shift 2
      ;;
    --source)
      if [ $# -lt 2 ] || [ -z "$2" ]; then
        die "missing value for --source"
      fi
      source=$2
      shift 2
      ;;
    *)
      die "unknown argument: $1"
      ;;
  esac
done

if [ -z "$prefix" ]; then
  if [ -n "${SCM_PREFIX:-}" ]; then
    prefix=$SCM_PREFIX
  elif [ -n "${HOME:-}" ]; then
    prefix=$HOME/.local/bin
  else
    die "HOME is not set; pass --prefix"
  fi
fi
install_binary "$source" "$prefix"
