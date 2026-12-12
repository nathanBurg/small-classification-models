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
