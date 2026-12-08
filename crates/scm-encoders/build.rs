fn main() {
    println!("cargo:rustc-check-cfg=cfg(scm_ort_backend)");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_ORT");
    let enabled = std::env::var_os("CARGO_FEATURE_ORT").is_some();
    let windows = std::env::var("CARGO_CFG_TARGET_OS").ok().as_deref() == Some("windows");
    if enabled && !windows {
        println!("cargo:rustc-cfg=scm_ort_backend");
    }
}
