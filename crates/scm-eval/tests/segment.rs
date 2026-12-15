use scm_core::Error;
use scm_eval::segmentation_metrics;

#[test]
fn scores_patch_confusion_with_original_class_ids() {
    let perfect = segmentation_metrics(&[0, 2], &[0, 2], &[0, 2, 5]).unwrap();
    assert_eq!(perfect["miou"], 1.0);
    assert_eq!(perfect["pixel_accuracy"], 1.0);
    assert_eq!(perfect["mean_class_accuracy"], 1.0);
    assert!(!perfect.contains_key("iou_5"));

    let partial = segmentation_metrics(&[0, 0, 0, 2], &[0, 2, 5, 2], &[0, 2, 5, 9]).unwrap();
    assert_eq!(partial["iou_0"], 1.0 / 3.0);
    assert_eq!(partial["iou_2"], 0.5);
    assert_eq!(partial["iou_5"], 0.0);
    assert!(!partial.contains_key("iou_9"));
    assert_eq!(partial["miou"], (1.0 / 3.0 + 0.5) / 3.0);
    assert_eq!(partial["pixel_accuracy"], 0.5);
    assert_eq!(partial["mean_class_accuracy"], (1.0 / 3.0 + 1.0) / 2.0);
}

#[test]
fn boundary_f1_allows_a_two_pixel_shift() {
    let classes = [1];
    let mut truth = vec![0u8; 64];
    truth[10] = 1;
    truth[11] = 1;
    let mut near = vec![0u8; 64];
    near[18] = 1;
    near[19] = 1;
    let mut far = vec![0u8; 64];
    far[42] = 1;
    far[43] = 1;
    assert_eq!(scm_eval::boundary_f1(&truth, &near, 8, &classes).unwrap(), 1.0);
    assert_eq!(scm_eval::boundary_f1(&truth, &far, 8, &classes).unwrap(), 0.0);
    assert_eq!(scm_eval::boundary_f1(&truth, &truth, 8, &classes).unwrap(), 1.0);
    assert_eq!(scm_eval::BOUNDARY_TOLERANCE, 2);
}

#[test]
fn rejects_invalid_patch_labels() {
    for (truth, pred) in [
        (&[][..], &[][..]),
        (&[0][..], &[][..]),
        (&[255][..], &[0][..]),
        (&[0][..], &[255][..]),
        (&[0][..], &[1][..]),
    ] {
        assert!(matches!(segmentation_metrics(truth, pred, &[0, 2]), Err(Error::InvalidInput(_))));
    }
}
