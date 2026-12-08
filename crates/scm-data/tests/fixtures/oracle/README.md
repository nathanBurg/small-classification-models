# SCM data oracles

The Rust tests use these snapshots and the three Python-written datasets.

An earlier Python implementation generated these fixtures. The committed fixtures are the source of truth.

The parity snapshot uses physical column names for the Python reader's item
values and a placeholder for the fixed fixture timestamp. The split snapshot
records the manifest and validated folds from the Rust writer.
