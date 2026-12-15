//! Thin membranes: filter-bank pixels should beat 16x16 patch means on boundary F1.

use scm_eval::{boundary_f1, segmentation_metrics};
use scm_models::{LogregTrainer, Sample, Trainer, filters};
use scm_sweep::segmentation::{PixelSource, pixel_table};

const W: usize = 64;

#[rustfmt::skip]
fn cell(shift: usize) -> (Vec<f64>, Vec<u8>) {
    let mut gray = vec![0.0; W * W];
    let mut mask = vec![0u8; W * W];
    for (i, pixel) in gray.iter_mut().enumerate() {
        *pixel = 0.18 + 0.04 * (((i % W) as f64 / 9.0).sin() * ((i / W) as f64 / 7.0).cos());
    }
    let mut paint = |x: usize, y: usize| { gray[y * W + x] = 0.95; mask[y * W + x] = 1; };
    let origin = 4 + shift;
    for y in origin..origin + 16 { for x in origin..origin + 16 { paint(x, y); } }
    let line = 42 + shift % 4;
    for x in 2..W - 2 { paint(x, line); }
    for y in 2..W - 2 { paint(48 - shift, y); }
    (gray, mask)
}

#[rustfmt::skip]
fn fit(x: &[f64], y: &[usize], width: usize) -> scm_models::LinearHead {
    LogregTrainer { c: 1.0 }
        .fit(&Sample { x: x.to_vec(), y: y.to_vec(), width, classes: vec!["background".into(), "membrane".into()], val_x: Vec::new(), val_y: Vec::new() }, 0)
        .unwrap()
}

#[rustfmt::skip]
fn predict(head: &scm_models::LinearHead, x: &[f64], width: usize) -> Vec<i32> {
    let n = head.intercept.len();
    x.chunks(width).map(|sample| {
        let score = |class: usize| sample.iter().enumerate().fold(f64::from(head.intercept[class]), |total, (j, value)| total + f64::from(head.coef[class * width + j]) * value);
        if n == 1 { i32::from(score(0) > 0.0) } else { (0..n).max_by(|&a, &b| score(a).total_cmp(&score(b))).unwrap() as i32 }
    }).collect()
}

fn score(truth: &[u8], pred: &[i32]) -> (f64, f64) {
    let bytes: Vec<u8> = pred.iter().map(|id| *id as u8).collect();
    let labels: Vec<i32> = truth.iter().map(|id| i32::from(*id)).collect();
    (boundary_f1(truth, &bytes, W, &[1]).unwrap(), segmentation_metrics(&labels, pred, &[0, 1]).unwrap()["miou"])
}

#[test]
#[rustfmt::skip]
fn filters_beat_patch_means_on_membrane_boundary_f1() {
    let (train_gray, train_mask) = cell(0);
    let (test_gray, test_mask) = cell(8);
    let train = filters::bank(&train_gray, W, W).unwrap();
    assert_eq!(train, filters::bank(&train_gray, W, W).unwrap());
    let y: Vec<_> = train_mask.iter().map(|v| usize::from(*v)).collect();
    let table = pixel_table(&[PixelSource { id: "train", gray: &train_gray, mask: &train_mask, width: W, height: W }], vec![0, 1], vec!["background".into(), "membrane".into()], 7).unwrap();
    assert_eq!(table.y, y);
    let filter_pred = predict(&fit(&train, &y, filters::WIDTH), &filters::bank(&test_gray, W, W).unwrap(), filters::WIDTH);
    let (filter_f1, filter_miou) = score(&test_mask, &filter_pred);
    let (patch_x, patch_y) = patch_rows(&train_gray, &train_mask);
    let (test_x, _) = patch_rows(&test_gray, &test_mask);
    let ids = predict(&fit(&patch_x, &patch_y, 1), &test_x, 1);
    let mut painted = vec![0i32; W * W];
    for (patch, label) in ids.into_iter().enumerate() {
        let (px, py) = (patch % 4, patch / 4);
        for dy in 0..16 { for dx in 0..16 { painted[(py * 16 + dy) * W + px * 16 + dx] = label; } }
    }
    let (patch_f1, patch_miou) = score(&test_mask, &painted);
    assert!(filter_f1 >= patch_f1, "filters={filter_f1}/{filter_miou} patch={patch_f1}/{patch_miou}");
}

#[rustfmt::skip]
fn patch_rows(gray: &[f64], mask: &[u8]) -> (Vec<f64>, Vec<usize>) {
    let (mut x, mut y) = (Vec::new(), Vec::new());
    for patch in 0..16 {
        let (px, py) = (patch % 4, patch / 4);
        let mut sum = 0.0;
        let mut membrane = 0usize;
        for dy in 0..16 { for dx in 0..16 { let i = (py * 16 + dy) * W + px * 16 + dx; sum += gray[i]; membrane += usize::from(mask[i] == 1); } }
        x.push(sum / 256.0);
        y.push(usize::from(membrane * 2 > 256));
    }
    (x, y)
}
