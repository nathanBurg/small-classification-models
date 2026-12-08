#!/bin/sh
# Offline install smoke. The manual stand-in for a future install-matrix CI.
# Nothing is downloaded. Nothing is uploaded.
set -eu

work=''
cleanup() {
  if [ -n "$work" ]; then
    rm -rf "$work"
  fi
}
trap cleanup 0
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

die() {
  printf 'install_smoke.sh: %s\n' "$1" >&2
  exit 1
}

usage() {
  cat <<'EOF'
Usage: install_smoke.sh --dist DIR [--sweep]
       install_smoke.sh --help

Install the release binary from DIR/release into a temporary prefix.
The directory must contain the archive and SHA256SUMS. Run the installed
binary with --version and doctor --json.
--sweep also runs scm sweep and scm predict on a small tabular dataset.
EOF
}

dist=''
sweep=0
if [ $# -eq 0 ]; then
  usage >&2
  exit 1
fi
while [ $# -gt 0 ]; do
  case $1 in
    --help|-h)
      usage
      exit 0
      ;;
    --dist)
      if [ $# -lt 2 ] || [ -z "$2" ]; then
        die "missing value for --dist"
      fi
      dist=$2
      shift 2
      ;;
    --sweep)
      sweep=1
      shift
      ;;
    *)
      die "unknown argument: $1"
      ;;
  esac
done

if [ -z "$dist" ] || [ ! -d "$dist" ]; then
  die "dist directory not found"
fi
if [ ! -d "$dist/release" ]; then
  die "release directory not found"
fi
root=$(CDPATH='' cd -- "$(dirname "$0")" && pwd)
install=$root/install.sh
work=$(mktemp -d)
prefix=$work/prefix

printf 'install_smoke.sh: binary %s\n' "$dist/release"
sh "$install" --binary --source "$dist/release" --prefix "$prefix"
scm=$prefix/scm
[ -f "$scm" ] || scm=$prefix/scm.exe
_bin_version=$("$scm" --version) || die "binary scm --version failed"
printf 'install_smoke.sh: binary version %s\n' "$_bin_version"
_bin_doc=$("$scm" doctor --json) || die "binary scm doctor failed"
case $_bin_doc in
  *'{'*) ;;
  *) die "binary doctor --json did not print JSON" ;;
esac

if [ "$sweep" -eq 1 ]; then
  data=$work/data
  mkdir -p "$data"
  printf 'feature,label\n0,no\n1,no\n2,no\n10,yes\n11,yes\n12,yes\n' > "$data/data.csv"
  out=$work/sweep
  "$scm" sweep "$data" --folds 2 --time-budget 5s --max-trials 1 --out "$out"

  # The sweep uses a precomputed encoder. Supply one f32 feature (11.0)
  # as a safetensors matrix with an eight-byte little-endian header length.
  header='{"embeddings":{"dtype":"F32","shape":[1,1],"data_offsets":[0,4]}}'
  matrix=$work/input.safetensors
  {
    printf '%b' "\\0$(printf '%03o' "${#header}")"
    printf '\000\000\000\000\000\000\000%s\000\000\060\101' "$header"
  } > "$matrix"
  "$scm" predict --model "$out/model" --embeddings "$matrix"
  printf 'install_smoke.sh: sweep ok\n'
fi
printf 'install_smoke.sh: ok\n'
