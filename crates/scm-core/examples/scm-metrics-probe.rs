//! Accept or reject one metrics registry or metrics report document.
//!
//! ```text
//! cargo run -p scm-core --example scm-metrics-probe -- <registry|report> <file>
//! ```
//!
//! Prints `<kind>\tACCEPT` or `<kind>\tREJECT\t<message>` on stdout.

use scm_core::{MetricsRegistry, MetricsReport};
use std::env;
use std::fs;
use std::process::ExitCode;

fn main() -> ExitCode {
    let mut args = env::args().skip(1);
    let Some(kind) = args.next() else {
        eprintln!("usage: scm-metrics-probe <registry|report> <file>");
        return ExitCode::from(2);
    };
    let Some(path) = args.next() else {
        eprintln!("usage: scm-metrics-probe <registry|report> <file>");
        return ExitCode::from(2);
    };
    let text = match fs::read_to_string(&path) {
        Ok(text) => text,
        Err(err) => {
            eprintln!("read {path}: {err}");
            return ExitCode::from(2);
        }
    };
    let result = match kind.as_str() {
        "registry" => serde_json::from_str::<MetricsRegistry>(&text).map(|_| ()),
        "report" => serde_json::from_str::<MetricsReport>(&text).map(|_| ()),
        other => {
            eprintln!("unknown kind {other}");
            return ExitCode::from(2);
        }
    };
    match result {
        Ok(()) => println!("{kind}\tACCEPT"),
        Err(err) => {
            let flat = err.to_string().replace(['\n', '\t'], " ");
            println!("{kind}\tREJECT\t{flat}");
        }
    }
    ExitCode::SUCCESS
}
