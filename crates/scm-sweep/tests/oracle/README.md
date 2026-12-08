# SCM sweep oracle fixtures

An earlier Python implementation generated these fixtures. The committed fixtures are the source of truth.

The generator calls the
existing fixture writers and runs the ignored Rust dump test with offline Cargo.
It validates the dumped sweeps with the original Python `check` and records the
leaderboard and metric comparisons alongside snapshots of the validated JSON.
Run the frozen tests with `cargo test --offline -p scm-sweep --test parquet --test run`.

The Python dataset and cache writers use their original fixed timestamps. The
generator pins the shard ULID and excludes derived cache bookkeeping. Parquet
files preserve the writer's footer metadata. Sweep snapshots mask timestamps
and metric values, with Python reference metrics recorded separately.
