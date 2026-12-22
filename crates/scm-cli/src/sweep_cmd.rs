//! `scm sweep` for a table, an `scm embed` cache, or `--embeddings`.

use scm_core::CliError;
use scm_sweep::{NamedCv, SweepArgs, run_tabular_with_cv};
use std::path::Path;

use crate::leaderboard_cmd;
use crate::sweep_embed;

pub fn run(
    args: SweepArgs<'_>,
    embeddings: Option<&str>,
    right_embeddings: Option<&str>,
    split: Option<&str>,
    json_mode: bool,
    pixel_features: Option<&str>,
) -> Result<serde_json::Value, CliError> {
    let source = Path::new(args.dataset);
    let spec = source
        .join("dataset.json")
        .is_file()
        .then(|| scm_data::dataset::read_spec(source))
        .transpose();
    // Keep split errors ahead of dataset errors for the existing sweep path.
    let task = match spec {
        Ok(Some(spec)) if spec.task.task_type == scm_core::TaskType::Segmentation => {
            if embeddings.is_some() || right_embeddings.is_some() || split.is_some() {
                return Err(CliError::new(
                    "INVALID_INPUT",
                    "segmentation sweeps use the grid cache and image-grouped folds",
                ));
            }
            return crate::sweep_segmentation::run(
                args,
                spec,
                json_mode,
                pixel_features.unwrap_or("patch"),
            );
        }
        other => other.map(|spec| spec.map(|s| s.task)),
    };
    if pixel_features.is_some() {
        return Err(CliError::new(
            "INVALID_INPUT",
            "--pixel-features is only valid for a segmentation dataset",
        ));
    }
    if args.task.trim() == "segmentation" {
        return Err(CliError::new(
            "INVALID_INPUT",
            "segmentation sweep requires an imported segmentation dataset",
        ));
    }
    let multilabel = args.task.trim() == "multilabel"
        || matches!(&task, Ok(Some(t)) if t.task_type == scm_core::TaskType::Multilabel);
    let split = split.filter(|_| source.is_dir());
    let recorded = if multilabel && source.join("items.parquet").is_file() {
        scm_data::split::multilabel_cv(source, split)?
    } else {
        split
            .map(|name| scm_data::split::read_cv(source, name).map(|cv| (name, cv)))
            .transpose()?
    };
    let features = sweep_embed::prepare(
        args.dataset,
        embeddings,
        right_embeddings,
        recorded.is_some(),
        task?,
    )?;
    checkpoint()?;
    let cv = recorded.map(|(name, recorded)| NamedCv {
        name,
        dataset_name: recorded.dataset_name,
        strategy: recorded.strategy,
        version: recorded.version,
        folds: recorded.folds,
        refit_rows: recorded.holdout_train,
        holdout_test: recorded.holdout_test,
    });
    let cv = cv
        .map(|cv| {
            let table_version = scm_data::dataset::read_spec(source)?.version;
            cv.check_table_version(&table_version)?;
            Ok::<_, CliError>(cv)
        })
        .transpose()?;
    run_tabular_with_cv(args, features, cv, json_mode, |summary, weights, trials| {
        let board = leaderboard_cmd::rank(summary, weights, trials)?;
        Ok((board.best, board.rows))
    })
}

static CANCELLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn cancelled() -> bool {
    CANCELLED.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn checkpoint() -> Result<(), CliError> {
    if cancelled() {
        return Err(CliError::new("INTERRUPTED", "cancelled"));
    }
    Ok(())
}

#[cfg(unix)]
pub(crate) fn install_interrupt_handler() -> std::io::Result<()> {
    use std::ffi::c_int;

    // `sighandler_t` is pointer-sized; SIG_DFL is 0 and SIG_ERR is -1.
    unsafe extern "C" {
        fn signal(number: c_int, handler: usize) -> usize;
    }

    extern "C" fn interrupt(number: c_int) {
        CANCELLED.store(true, std::sync::atomic::Ordering::Relaxed);
        // SAFETY: signal() is async-signal-safe. Restoring SIG_DFL makes a
        // second Ctrl-C terminate the process instead of waiting for the trial.
        unsafe { signal(number, 0) };
    }

    for number in [2, 15] {
        // SAFETY: SIGINT and SIGTERM use this C callback ABI. The handler only
        // stores to a lock-free atomic, resets itself, and lives for the process lifetime.
        if unsafe { signal(number, interrupt as extern "C" fn(c_int) as usize) } == usize::MAX {
            return Err(std::io::Error::last_os_error());
        }
    }
    Ok(())
}

#[cfg(windows)]
pub(crate) fn install_interrupt_handler() -> std::io::Result<()> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn SetConsoleCtrlHandler(handler: extern "system" fn(u32) -> i32, add: i32) -> i32;
    }

    extern "system" fn interrupt(event: u32) -> i32 {
        // A second Ctrl-C falls through to the default handler, which exits.
        if event <= 1 && !CANCELLED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            return 1;
        }
        0
    }

    // SAFETY: the callback has the Win32 console handler ABI and lives for
    // the process lifetime. The first Ctrl-C or Ctrl-Break only sets the atomic flag.
    if unsafe { SetConsoleCtrlHandler(interrupt, 1) } == 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(not(any(unix, windows)))]
pub(crate) fn install_interrupt_handler() -> std::io::Result<()> {
    Ok(())
}
