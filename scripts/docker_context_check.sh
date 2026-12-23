#!/bin/sh
# Check the filtered Docker context without Docker: required build inputs and
# every include_str!/include_bytes! file must survive .dockerignore and be
# covered by a builder-stage COPY (not COPY --from). hadolint lints the
# Dockerfile when it is installed. --build assembles only those COPY sources
# into a fresh directory and runs the release build there with locally cached
# dependencies.
set -eu
cd "$(dirname "$0")/.."
work=$(mktemp -d)
trap 'rm -rf -- "$work"' 0
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP
context=$work/context
assembled=$work/assembled
mkdir "$context" "$assembled"
root=$(pwd -P)

sed 's/^[[:space:]]*//; s/[[:space:]]*$//; /^#/d; /^$/d' .dockerignore > "$work/rules"

matches() (
  pattern=$1
  path=$2
  while :; do
    component=${pattern%%/*}
    case ${path%%/*} in
      $component) ;;
      *) return 1 ;;
    esac
    case $pattern in
      */*) pattern=${pattern#*/} ;;
      *) return 0 ;;
    esac
    case $path in
      */*) path=${path#*/} ;;
      *) return 1 ;;
    esac
  done
)

included() {
  keep=0
  while IFS= read -r rule; do
    case $rule in
      !*) include=0; rule=${rule#!} ;;
      *) include=1 ;;
    esac
    while [ "${rule#/}" != "$rule" ]; do rule=${rule#/}; done
    while [ "${rule%/}" != "$rule" ]; do rule=${rule%/}; done
    if matches "$rule" "$1"; then
      keep=$include
    fi
  done < "$work/rules"
  return "$keep"
}

copy_context() (
  # Excluded directories are pruned, so re-included children need their parents.
  for entry in "$1"/* "$1"/.[!.]* "$1"/..?*; do
    [ -e "$entry" ] || [ -L "$entry" ] || continue
    relative=${entry#./}
    included "$relative" || continue
    if [ -d "$entry" ] && [ ! -L "$entry" ]; then
      mkdir "$context/$relative"
      copy_context "$entry"
    else
      cp -RPp "$entry" "$context/$relative"
    fi
  done
)
copy_context .

printf '%s\n' Cargo.toml Cargo.lock rust-toolchain.toml crates/scm-cli/Cargo.toml > "$work/required"

# Resolve declared targets against the checkout before checking the filtered context.
for manifest in crates/*/Cargo.toml; do
  crate=${manifest%/*}
  awk '
    BEGIN { OFS = "\t" }
    /^[[:space:]]*\[/ {
      sub(/#.*/, "")
      gsub(/[[:space:]]/, "")
      table = $0
      target = table ~ /^\[\[(test|bench|example|bin)\]\]$/
      if (target) kind[++n] = substr(table, 3, length(table) - 4)
      next
    }
    match($0, /^[[:space:]]*(name|path)[[:space:]]*=[[:space:]]*["\047]/) {
      quote = substr($0, RLENGTH, 1)
      value = substr($0, RLENGTH + 1)
      value = substr(value, 1, index(value, quote) - 1)
      is_name = $0 ~ /^[[:space:]]*name/
      if (table == "[package]" && is_name) package = value
      if (target && is_name) names[n] = value
      if (target && !is_name) paths[n] = value
    }
    END {
      for (i = 1; i <= n; i++) print kind[i], names[i], package, paths[i]
    }
  ' "$manifest" > "$work/targets"
  while IFS="	" read -r kind name package path; do
    if [ -z "$path" ]; then
      case $kind in
        test) dir=tests ;;
        bench) dir=benches ;;
        example) dir=examples ;;
        bin) dir=src/bin ;;
      esac
      if [ -f "$crate/$dir/$name.rs" ]; then
        path=$dir/$name.rs
      elif [ -f "$crate/$dir/$name/main.rs" ]; then
        path=$dir/$name/main.rs
      elif [ "$kind" = bin ] && [ "$name" = "$package" ] && [ -f "$crate/src/main.rs" ]; then
        path=src/main.rs
      else
        echo "docker context: missing $kind target: $crate/$dir/$name.rs or $crate/$dir/$name/main.rs" >&2
        exit 1
      fi
    elif [ ! -f "$crate/$path" ]; then
      echo "docker context: missing $kind target: $crate/$path" >&2
      exit 1
    fi
    absolute=$(realpath "$crate/$path")
    case $absolute in
      "$root"/*) printf '%s\n' "${absolute#"$root"/}" >> "$work/required" ;;
      *) echo "docker context: target path escapes the repo: $crate/$path" >&2; exit 1 ;;
    esac
  done < "$work/targets"
done

for src in crates/*/src; do
  [ -d "$src" ] || continue
  find "$src" -name '*.rs' \( -type f -o -type l \) > "$work/sources"
  while IFS= read -r source; do
    awk '{
      while (match($0, /include_(str|bytes)!\("[^"]+"\)/)) {
        name = substr($0, RSTART, RLENGTH)
        $0 = substr($0, RSTART + RLENGTH)
        split(name, parts, "\"")
        print parts[2]
      }
    }' "$source" > "$work/includes"
    while IFS= read -r name; do
      case $name in
        /*) path=$name ;;
        *) path=${source%/*}/$name ;;
      esac
      absolute=$(realpath "$path" 2>/dev/null || realpath -m "$path")
      case $absolute in
        "$root"/*) printf '%s\n' "${absolute#"$root"/}" >> "$work/required" ;;
        *) echo "docker context: include path escapes the repo: $name" >&2; exit 1 ;;
      esac
    done < "$work/includes"
  done < "$work/sources"
done
LC_ALL=C sort -u "$work/required" > "$work/need"

append_name() {
  printf "%s'%s'" "${1:+$1, }" "$2"
}

missing=
leaked=
while IFS= read -r need; do
  [ -f "$context/$need" ] || missing=$(append_name "$missing" "$need")
done < "$work/need"
for name in .git target python .venv; do
  if [ -e "$context/$name" ] || [ -L "$context/$name" ]; then
    leaked=$(append_name "$leaked" "$name")
  fi
done
if [ -n "$missing$leaked" ]; then
  echo "docker context: missing [$missing], should be ignored [$leaked]" >&2
  exit 1
fi

# Record each builder COPY as a line with the destination followed by its sources.
awk '
  {
    sub(/^[[:space:]]+/, "")
    sub(/[[:space:]]+$/, "")
    if ($0 == "" || /^#/) next
    $0 = pending $0
    pending = ""
    if (sub(/\\$/, "")) {
      pending = $0 " "
      next
    }
    instruction = toupper($1)
    if (instruction == "FROM") stage++
    if (stage != 1 || instruction != "COPY") next
    other = 0
    for (i = 2; i <= NF && $i ~ /^--/; i++) {
      split($i, flag, "=")
      if (flag[1] == "--from") other = 1
      if ($i ~ /^(--from|--chown|--chmod|--link)(=)?$/) i++
    }
    if (other || NF - i < 1) next
    printf "%s", $NF
    for (; i < NF; i++) printf " %s", $i
    print ""
  }
' Dockerfile > "$work/copies"

awk '{ for (i = 2; i <= NF; i++) { sub(/\/+$/, "", $i); print $i } }' "$work/copies" > "$work/copy-sources"
uncopied=
while IFS= read -r need; do
  covered=0
  while IFS= read -r source; do
    case $need in
      "$source"|"$source"/*) covered=1; break ;;
    esac
  done < "$work/copy-sources"
  [ "$covered" -eq 1 ] || uncopied=$(append_name "$uncopied" "$need")
done < "$work/need"
if [ -n "$uncopied" ]; then
  echo "docker context: Dockerfile builder COPY does not include [$uncopied]" >&2
  exit 1
fi

set -f
while read -r dest sources; do
  for source in $sources; do
    # Strip trailing slashes before taking the basename.
    while [ "${source%/}" != "$source" ]; do source=${source%/}; done
    input=$context/$source
    case $dest in
      .|./) output=$assembled/${source##*/} ;;
      */)
        output=$assembled/$dest
        [ -d "$input" ] || output=$output${source##*/}
        ;;
      *) output=$assembled/$dest ;;
    esac
    mkdir -p "${output%/*}"
    if [ -d "$input" ]; then
      mkdir -p "$output"
      cp -RLp "$input/." "$output"
    else
      cp -p "$input" "$output"
    fi
  done
done < "$work/copies"
printf 'docker context: ok (%s required files, %s COPY instructions)\n' \
  "$(wc -l < "$work/need" | tr -d ' ')" "$(wc -l < "$work/copies" | tr -d ' ')"

if command -v hadolint >/dev/null; then hadolint Dockerfile; else echo "skip: hadolint not installed"; fi
[ "${1:-}" = "--build" ] || exit 0
cd "$assembled"
CARGO_TARGET_DIR=/tmp/scm-docker-ctx-target cargo build --offline --release --locked -p scm-cli
