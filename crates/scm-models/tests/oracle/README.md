# SCM model parity goldens

The Rust tests embed these JSON snapshots. The Unix integrity dump includes symlink cases.

An earlier Python implementation generated these fixtures. The committed fixtures are the source of truth.

The generators run the ignored Rust dump tests in fresh temporary directories.
They record the Python loader outputs, normalize artifact paths to `{dir}`, and
replace publish PID and nanosecond fields with `{pid}` and `{ns}`.

## Trainer parity

The Rust tests embed synthetic inputs and Python references.

XGBoost uses one JSON object per case, with each tree's split count and the first and last
trees' full sorted thresholds. SHA-256 visits interior trees in model order, appending each
split count as LE u64 followed by its sorted thresholds as LE IEEE-754 f64 widened from f32.
Both signed zeros encode as positive zero. Distinct prediction rows use one index per example.
Labels use one digit per classification example, and base scores stay explicit.
In JSON case order, `xgb_inputs.bin` stores `(n + 61) × 4` row-major features followed by
`n + 61` targets per case, all as LE IEEE-754 f32, with no header or padding.

After regenerating XGBoost, update the input SHA-256 in `xgb_train.rs`.

## Platt probability parity

`platt.json` starts with a SHA-256 digest for each binary, followed by one JSON
object per case with class count, noise, training labels, and query labels.
In JSON case order, `platt_inputs.bin` stores the 320 × 2 training features
followed by the 400 × 2 query features, row-major LE IEEE-754 f32. Rust widens
these values to f64. For each class count, `platt_prob_2.bin` and
`platt_prob_4.bin` store the corresponding cases in JSON order, each with eight
400 × k probability matrices in seed order (0 through 7), row-major LE
IEEE-754 f64. The binaries have no headers or padding.

## Tabular numbers and XGBoost cuts

The tabular generator used CPython 3.13.16.
The recorded `unicodedata.unidata_version` is **15.1.0**.

`tabular_numbers.json` contains three lines in this order.

1. Pairs of input cells and their f64 bit patterns, with `null` for rejected cells.
2. The f64 bit patterns for the two million-digit cells.
3. Pairs of Unicode code points and their decimal values across the full code point range.

`xgb_cuts.json` holds the offsets, cut values as u32 bit patterns, and the
SHA-256 of `xgb_cuts_inputs.bin`. The binary packs 20,000 values per block
in row order, with no header or padding.

| Byte offset | Column | Little-endian type | Bytes |
| ---: | ---: | --- | ---: |
| 0 | 0 | f32 | 80,000 |
| 80,000 | 1 | f32 | 80,000 |
| 160,000 | 3 | i16 | 40,000 |

Rust widens each stored value to f64 and fills column 2 with -5.0.
