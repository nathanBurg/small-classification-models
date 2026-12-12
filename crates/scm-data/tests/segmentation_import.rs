use png::{BitDepth, ColorType};
use scm_core::{CliError, SegmentationMaskFormat, TaskType, content_hash_bytes};
use scm_data::dataset::{self, Report};
use serde_json::json;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

const CLASSES: &str = r#"{"0":"background","2":"pet","10":"border"}"#;
const JPEG: &[u8] = &[
    0xff, 0xd8, // SOI
    0xff, 0xe0, 0, 4, 0, 0, // Segment before the frame
    0xff, 0xc2, 0, 11, 8, 0, 1, 0, 2, 1, 1, 0x11, 0, // Progressive SOF, 2x1
];
const STAMP: &str = "2026-01-01T00:00:00Z";

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("segmentation-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        let fixture = Self(root);
        fs::create_dir_all(fixture.source().join("images")).unwrap();
        fs::create_dir_all(fixture.source().join("masks")).unwrap();
        fs::write(fixture.source().join("classes.json"), CLASSES).unwrap();
        fixture
    }

    fn source(&self) -> PathBuf {
        self.0.join("source")
    }

    fn import(&self, dest: &str) -> Result<Report, CliError> {
        dataset::import(self.source().to_str().unwrap(), self.0.join(dest).to_str().unwrap(), "segmentation", STAMP)
    }

    fn image(&self, stem: &str) {
        png_file(&self.source().join(format!("images/{stem}.png")), ColorType::Grayscale, BitDepth::Eight, &[128, 150]);
    }

    fn mask(&self, stem: &str, pixels: &[u8]) {
        png_file(&self.source().join(format!("masks/{stem}.png")), ColorType::Indexed, BitDepth::Eight, pixels);
    }

    fn rejects(&self, message: &str) {
        let err = self.import("out").err().expect("invalid input");
        assert_eq!(err.code, "INVALID_INPUT");
        assert!(err.message.contains(message), "{err:?}");
        assert!(err.hint.is_some(), "{err:?}");
        assert!(!self.0.join("out").exists());
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn png_file(path: &Path, color: ColorType, depth: BitDepth, pixels: &[u8]) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    let mut encoder = png::Encoder::new(fs::File::create(path).unwrap(), 2, 1);
    encoder.set_color(color);
    encoder.set_depth(depth);
    if color == ColorType::Indexed {
        encoder.set_palette(vec![128; 256 * 3]);
    }
    encoder.write_header().unwrap().write_image_data(pixels).unwrap();
}

#[test]
fn import_and_inspect_masks() {
    let fixture = Fixture::new();
    for (stem, pixels) in [("sub/d", [255, 2]), ("b", [0, 255]), ("a", [0, 10])] {
        fixture.image(stem);
        fixture.mask(stem, &pixels);
    }
    let jpeg = fixture.source().join("images/c.jpeg");
    fs::write(&jpeg, JPEG).unwrap();
    fixture.mask("c", &[2, 10]);
    fs::write(fixture.source().join("images/notes.txt"), "ignored").unwrap();
    fixture.import("out").unwrap();
    let out = fixture.0.join("out");
    let spec = dataset::read_spec(&out).unwrap();
    assert_eq!(spec.schema_version, 1);
    assert_eq!(spec.task.task_type, TaskType::Segmentation);
    assert_eq!(spec.task.target, "mask");
    assert_eq!(spec.task.primary_metric.as_deref(), Some("miou"));
    assert!(spec.task.classes.is_none());
    let mask = spec.task.segmentation.unwrap();
    assert_eq!(mask.class_map, serde_json::from_str(CLASSES).unwrap());
    assert_eq!(mask.ignore_index, Some(255));
    assert_eq!(mask.mask_format, SegmentationMaskFormat::PngIndexed);
    assert_eq!(spec.modalities["image"], "image");
    let source = spec.source.unwrap();
    assert_eq!(source.kind, "folder");
    assert!(source.uri.starts_with("file://"));
    assert_eq!(fs::read(out.join("excluded.txt")).unwrap(), b"");

    let table = dataset::read_items_table(&out).unwrap();
    assert_eq!(
        table.columns.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(),
        ["item_id", "content_sha256", "image", "mask", "label"]
    );
    assert_eq!(table.item_ids(), ["a", "b", "c", "sub/d"]);
    for (index, id) in table.item_ids().iter().enumerate() {
        let image = if id == "c" { "images/c.jpeg".into() } else { format!("images/{id}.png") };
        let mask = format!("masks/{id}.png");
        for (path, hash, expected) in [("image", "content_sha256", image), ("mask", "label", mask)] {
            assert_eq!(table.text_column(path).unwrap()[index], expected);
            let bytes = fs::read(fixture.source().join(expected)).unwrap();
            assert_eq!(table.text_column(hash).unwrap()[index], content_hash_bytes(&bytes));
        }
    }
    let data = dataset::inspect(out.to_str().unwrap()).unwrap().data;
    assert_eq!(data["labels"], json!(["background", "pet", "border"]));
    assert_eq!(data["n_classes"], 3);
    assert_eq!(data["ignore_index"], 255);
    assert_eq!(data["primary_metric"], "miou");

    let version = |dest| {
        fixture.import(dest).unwrap();
        dataset::read_spec(&fixture.0.join(dest)).unwrap().version
    };
    assert_eq!(spec.version, version("repeat"));
    fixture.mask("a", &[2, 10]);
    assert_ne!(spec.version, version("changed"));
    scm_data::split::write(
        out.to_str().unwrap(),
        scm_data::split::Partition::Folds {
            strategy: scm_core::SplitStrategy::Random,
            k: 2,
        },
        42,
    )
    .unwrap();
    dataset::inspect(out.to_str().unwrap()).unwrap();
}

#[test]
fn invalid_classes() {
    let fixture = Fixture::new();
    let path = fixture.source().join("classes.json");
    fs::remove_file(&path).unwrap();
    fixture.rejects("classes.json");
    for (data, message) in [
        ("[]", "JSON object"),
        ("oops", "JSON object"),
        ("{}", "empty"),
        (r#"{"-1":"name"}"#, "decimal u32"),
        (r#"{"0":9}"#, "string name"),
        (r#"{"0":""}"#, "empty"),
        (r#"{"0":"e\u0301"}"#, "Unicode NFC"),
        (r#"{"0":"a\nb"}"#, "control character"),
        (r#"{"0":"x","1":"x"}"#, "duplicate class name"),
        (r#"{"255":"ignore"}"#, "invalid class index 255"),
        (r#"{"256":"extra"}"#, "invalid class index 256"),
    ] {
        fs::write(&path, data).unwrap();
        fixture.rejects(message);
    }
}

#[test]
fn invalid_layouts_and_pairs() {
    let fixture = Fixture::new();
    let src = fixture.source();
    fixture.rejects("no images");
    for dir in ["images", "masks"] {
        fs::remove_dir(src.join(dir)).unwrap();
        fixture.rejects(dir);
        fs::create_dir(src.join(dir)).unwrap();
    }
    fs::write(src.join("images/a.bmp"), "").unwrap();
    fixture.rejects("unsupported image extension");
    fs::remove_file(src.join("images/a.bmp")).unwrap();
    fixture.image("a");
    fixture.mask("z", &[0, 0]);
    fixture.rejects("image a has no mask masks/a.png");
    fixture.mask("a", &[0, 0]);
    fixture.rejects("mask z has no image");
    fs::write(src.join("images/a.jpg"), JPEG).unwrap();
    fixture.rejects("duplicate stem");
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(src.join("images/a.png"), src.join("images/link.png")).unwrap();
        fixture.rejects("refusing symlink");
    }
}

#[test]
fn invalid_mask_headers_dimensions_and_values() {
    let fixture = Fixture::new();
    fixture.image("a");
    let path = fixture.source().join("masks/a.png");
    for (color, depth, bytes) in [
        (ColorType::Rgb, BitDepth::Eight, vec![0; 6]),
        (ColorType::Grayscale, BitDepth::Sixteen, vec![0; 4]),
        (ColorType::Grayscale, BitDepth::Four, vec![0; 1]),
    ] {
        png_file(&path, color, depth, &bytes);
        fixture.rejects("8-bit Indexed or Grayscale PNG");
    }
    fs::write(&path, b"not PNG").unwrap();
    fixture.rejects("invalid PNG mask");
    let mut encoder = png::Encoder::new(fs::File::create(&path).unwrap(), 1, 1);
    encoder.set_color(ColorType::Grayscale);
    encoder.write_header().unwrap().write_image_data(&[0]).unwrap();
    fixture.rejects("mask size 1x1 does not match image size 2x1");
    fixture.mask("a", &[9, 3]);
    fixture.rejects("2 pixels with unknown class indices (first five: [3, 9])");
}

#[test]
fn truncated_and_corrupt_image_headers() {
    let fixture = Fixture::new();
    fixture.mask("a", &[0, 0]);
    fixture.image("a");
    let png = fixture.source().join("images/a.png");
    let mut header = fs::read(&png).unwrap();
    header[29] ^= 1;
    fs::write(&png, &header).unwrap();
    fixture.rejects("invalid PNG image header");
    fs::write(&png, &header[..32]).unwrap();
    fixture.rejects("invalid PNG image header");
    fs::remove_file(png).unwrap();
    fs::write(fixture.source().join("images/a.jpg"), &JPEG[..JPEG.len() - 1]).unwrap();
    fixture.rejects("invalid JPEG image header");
}

#[test]
fn reads_mask_column_only_for_segmentation() {
    let fixture = Fixture::new();
    fixture.image("a");
    fixture.mask("a", &[0, 0]);
    fixture.import("out").unwrap();
    let out = fixture.0.join("out");
    let spec_path = out.join("dataset.json");
    let original = fs::read(&spec_path).unwrap();
    let mut spec: serde_json::Value = serde_json::from_slice(&original).unwrap();
    spec["task"].as_object_mut().unwrap().remove("primary_metric");
    fs::write(&spec_path, spec.to_string()).unwrap();
    assert_eq!(dataset::inspect(out.to_str().unwrap()).unwrap().data["primary_metric"], "miou");

    let mut table = dataset::read_items_table(&out).unwrap();
    spec["task"] = json!({"type":"classification","target":"label"});
    fs::write(&spec_path, spec.to_string()).unwrap();
    let invalid = dataset::read_items_table(&out).unwrap_err();
    assert!(invalid.message.contains("unknown column 'mask'"), "{invalid:?}");

    fs::write(&spec_path, original).unwrap();
    table.columns.retain(|column| column.name != "mask");
    scm_data::write_items(&out.join("items.parquet"), &table).unwrap();
    let invalid = dataset::read_items_table(&out).unwrap_err();
    assert!(invalid.message.contains("missing column 'mask'"), "{invalid:?}");
}

#[test]
fn rejects_tabular_sources_and_mappings() {
    let fixture = Fixture::new();
    let dest = fixture.0.join("out");
    for ext in ["csv", "jsonl", "parquet"] {
        let path = fixture.0.join(format!("source.{ext}"));
        fs::write(&path, "").unwrap();
        let err = dataset::import(path.to_str().unwrap(), dest.to_str().unwrap(), "segmentation", STAMP).err().unwrap();
        assert_eq!(err.code, "INVALID_INPUT");
        assert!(err.message.contains("--task segmentation requires a folder"));
    }
    let columns = dataset::JsonlColumns {
        label: Some("target".into()),
        ..Default::default()
    };
    let err = dataset::import_with_columns(fixture.source().to_str().unwrap(), dest.to_str().unwrap(), "segmentation", STAMP, &columns)
        .err()
        .unwrap();
    assert_eq!(err.code, "INVALID_INPUT");
    assert!(err.message.contains("column mapping flags"));
}
