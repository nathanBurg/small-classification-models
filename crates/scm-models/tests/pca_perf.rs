use scm_core::FeatureOp;
use scm_models::Pipeline;
use std::time::{Duration, Instant};

#[test]
#[ignore = "run with cargo test --release -p scm-models -- --ignored pca_perf"]
fn pca_perf() {
    let width = 768;
    let mut seed = 42_u32;
    let rows: Vec<_> = (0..2000 * width)
        .map(|_| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            f64::from(seed) / 4_294_967_296.0
        })
        .collect();
    let op = FeatureOp {
        op: "pca".into(),
        n_components: Some(64),
        whiten: None,
        tensors: None,
    };
    let start = Instant::now();
    let _fit = Pipeline::fit(&[op], &rows, width).unwrap();
    let elapsed = start.elapsed();
    eprintln!("PCA fit (2000 x 768, k=64): {elapsed:?}");
    if !cfg!(debug_assertions) {
        assert!(elapsed < Duration::from_secs(5), "PCA took {elapsed:?}");
    }
}
