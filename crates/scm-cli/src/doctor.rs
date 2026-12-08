use std::path::Path;

use scm_core::CliError;
use serde_json::{Map, Value, json};

use crate::encoders::{encoder_dest, safe_encoder_name};

pub fn run(registry: Option<&Path>, json_mode: bool) -> Result<(), CliError> {
    let cache = scm_cache::default_cache_root();
    let data = json!({
        "command": "doctor",
        "scm": env!("CARGO_PKG_VERSION"),
        "implementation": "rust",
        "ort": cfg!(all(feature = "ort", not(windows))),
        "ort_runtime": ort_runtime(),
        "encoders": encoder_status(registry),
        "cache_dir": cache.display().to_string(),
        "cache_writable": cache_writable(&cache),
        "os": std::env::consts::OS,
        "arch": std::env::consts::ARCH,
        "tokens": {
            "HF_TOKEN": token_state("HF_TOKEN"),
            "HUGGING_FACE_HUB_TOKEN": token_state("HUGGING_FACE_HUB_TOKEN"),
        },
    });
    let data = crate::REDACTOR.data(data, json_mode);
    if json_mode {
        let text = serde_json::to_string_pretty(&json!({"success": true, "data": data}))
            .map_err(|err| CliError::new("INTERNAL", err.to_string()))?;
        println!("{text}");
    } else {
        println!("scm: {}", data["scm"].as_str().unwrap_or(""));
        println!("implementation: rust");
        println!("ort: {}", data["ort"]);
        let runtime = &data["ort_runtime"];
        println!(
            "ort_runtime: {}",
            runtime["reason"].as_str().unwrap_or("available")
        );
        if let Some(encoders) = data["encoders"].as_object() {
            for (name, status) in encoders {
                let status = match status.as_bool() {
                    Some(true) => "present",
                    Some(false) => "missing or wrong size",
                    None => "no pinned files",
                };
                println!("encoder {name}: {status}");
            }
        }
        println!("os: {}", data["os"].as_str().unwrap_or(""));
        println!("arch: {}", data["arch"].as_str().unwrap_or(""));
        println!("cache_dir: {}", data["cache_dir"].as_str().unwrap_or(""));
        println!("cache_writable: {}", data["cache_writable"]);
        let tokens = &data["tokens"];
        println!(
            "HF_TOKEN: {}",
            tokens["HF_TOKEN"].as_str().unwrap_or("absent")
        );
        println!(
            "HUGGING_FACE_HUB_TOKEN: {}",
            tokens["HUGGING_FACE_HUB_TOKEN"]
                .as_str()
                .unwrap_or("absent")
        );
    }
    Ok(())
}

fn ort_runtime() -> Value {
    #[cfg(all(feature = "ort", not(windows)))]
    {
        let available = scm_encoders::ort_runtime_available();
        json!({
            "available": available,
            "reason": if available { None } else { Some("initialization failed") },
        })
    }
    #[cfg(not(all(feature = "ort", not(windows))))]
    json!({"available": false, "reason": "not compiled"})
}

fn encoder_status(registry: Option<&Path>) -> Map<String, Value> {
    let specs = crate::embed::registry_path(registry)
        .and_then(|path| scm_encoders::load_registry(&path).map_err(crate::embed::core_err));
    specs
        .unwrap_or_default()
        .into_iter()
        .map(|spec| {
            let pinned = scm_encoders::files_for(&spec).unwrap_or_default();
            let status = if pinned.iter().any(|file| file.size.is_some()) {
                let dir = encoder_dest(&spec.name, None);
                json!(
                    safe_encoder_name(&spec.name)
                        && pinned.iter().all(|file| {
                            std::fs::metadata(dir.join(&file.filename)).is_ok_and(|meta| {
                                meta.is_file() && file.size.is_none_or(|size| meta.len() == size)
                            })
                        })
                )
            } else {
                Value::Null
            };
            (spec.name, status)
        })
        .collect()
}

fn token_state(name: &str) -> &'static str {
    if std::env::var(name)
        .ok()
        .is_some_and(|value| !value.trim().is_empty())
    {
        "present"
    } else {
        "absent"
    }
}

fn cache_writable(path: &Path) -> bool {
    let probe = path.join(format!(".scm-doctor-{}.tmp", std::process::id()));
    let ok = (|| {
        std::fs::create_dir_all(path)?;
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&probe)?;
        std::fs::remove_file(&probe)?;
        Ok::<(), std::io::Error>(())
    })()
    .is_ok();
    if probe.is_file() {
        let _ = std::fs::remove_file(&probe);
    }
    ok
}
