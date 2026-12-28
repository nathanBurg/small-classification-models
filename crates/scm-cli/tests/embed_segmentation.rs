use serde_json::Value;
use std::{fs, path::Path, process::Command};

fn run(args: &[&str], code: i32) -> Value {
    run_with_cache(args, code, None)
}

fn run_with_cache(args: &[&str], code: i32, cache: Option<&Path>) -> Value {
    let mut command = Command::new(env!("CARGO_BIN_EXE_scm"));
    if let Some(cache) = cache {
        command.env("SCM_CACHE_DIR", cache);
    }
    let output = command
        .args(args)
        .arg("--json")
        .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))
        .output()
        .unwrap();
    assert_eq!(
        output.status.code(),
        Some(code),
        "{args:?}: {}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

// Generate a one-pixel grayscale PNG using a single uncompressed zlib block.
fn png(pixel: u8) -> Vec<u8> {
    fn chunk(file: &mut Vec<u8>, name: &[u8; 4], data: &[u8]) {
        file.extend((data.len() as u32).to_be_bytes());
        let mut crc = !0u32;
        for &byte in name.iter().chain(data) {
            file.push(byte);
            crc ^= u32::from(byte);
            for _ in 0..8 {
                crc = (crc >> 1) ^ (0xedb88320 * (crc & 1));
            }
        }
        file.extend((!crc).to_be_bytes());
    }
    let mut file = b"\x89PNG\r\n\x1a\n".to_vec();
    chunk(&mut file, b"IHDR", &[0, 0, 0, 1, 0, 0, 0, 1, 8, 0, 0, 0, 0]);
    let mut zlib = vec![0x78, 1, 1, 2, 0, 253, 255, 0, pixel];
    let value = u32::from(pixel);
    zlib.extend((((value + 2) << 16) | (value + 1)).to_be_bytes());
    chunk(&mut file, b"IDAT", &zlib);
    chunk(&mut file, b"IEND", &[]);
    file
}

fn dataset(root: &Path) -> std::path::PathBuf {
    import(
        root,
        r#"{"0":"background","1":"foreground"}"#,
        &[
            ("nested/c", 90, 255),
            ("b", 200, 1),
            ("a", 90, 0),
            ("z", 3, 0),
        ],
    )
}

fn import(root: &Path, classes: &str, images: &[(&str, u8, u8)]) -> std::path::PathBuf {
    let src = root.join("src");
    for dir in ["images/nested", "masks/nested"] {
        fs::create_dir_all(src.join(dir)).unwrap();
    }
    fs::write(src.join("classes.json"), classes).unwrap();
    for &(id, image, mask) in images {
        fs::write(src.join(format!("images/{id}.png")), png(image)).unwrap();
        fs::write(src.join(format!("masks/{id}.png")), png(mask)).unwrap();
    }
    import_source(root)
}

fn import_source(root: &Path) -> std::path::PathBuf {
    let src = root.join("src");
    let dataset = root.join("dataset");
    run(
        &[
            "dataset",
            "import",
            src.to_str().unwrap(),
            "--task",
            "segmentation",
            "--out",
            dataset.to_str().unwrap(),
        ],
        0,
    );
    fs::write(dataset.join("excluded.txt"), "z\n").unwrap();
    dataset
}

fn encoder_spec() -> scm_core::EncoderSpec {
    scm_encoders::load_registry(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../contracts/encoders.json"),
    )
    .unwrap()
    .into_iter()
    .find(|spec| spec.name == "dinov2-small")
    .unwrap()
}

#[test]
fn rejects_unsupported_encoders_and_reports_missing_grid_cache() {
    let root = tempfile::tempdir().unwrap();
    let dataset = dataset(root.path());
    let ds = dataset.to_str().unwrap();
    if cfg!(all(feature = "ort", not(windows))) {
        for encoder in ["minilm-l6", "siglip2-base"] {
            let error = run(&["embed", ds, "--encoder", encoder], 5);
            assert_eq!(error["error"]["code"], "INVALID_INPUT");
            assert!(
                error["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains(encoder)
            );
        }
    } else {
        let error = run(&["embed", ds, "--encoder", "dinov2-small"], 6);
        assert_eq!(error["error"]["code"], "NOT_IMPLEMENTED");
    }
    let cache = root.path().join("empty-cache");
    let error = &run_with_cache(&["sweep", ds], 5, Some(&cache))["error"];
    assert_eq!(error["code"], "INVALID_INPUT");
    assert_eq!(error["hint"], "Run scm embed first");
    assert!(error["message"].as_str().unwrap().contains("cache miss"));

    let args = ["sweep", ds, "--optimize-for", "accuracy"];
    let error = &run_with_cache(&args, 5, Some(&cache))["error"];
    assert_eq!(error["code"], "INVALID_INPUT");
    assert!(error["message"].as_str().unwrap().contains("miou"));

    for flag in [["--split", "cv"], ["--embeddings", "x.npz"]] {
        let mut args = vec!["sweep", ds];
        args.extend(flag);
        let error = &run_with_cache(&args, 5, Some(&cache))["error"];
        assert_eq!(error["code"], "INVALID_INPUT", "{flag:?}");
        assert!(
            error["message"].as_str().unwrap().contains("grid cache"),
            "{flag:?}"
        );
    }
}

#[path = "support/schema.rs"]
mod schema;
#[path = "support/sweep_schema.rs"]
mod sweep_schema;

#[cfg(all(feature = "ort", not(windows)))]
mod ort {
    use super::*;
    use safetensors::SafeTensors;
    use scm_core::{EncoderSpec, Pooling, content_hash_bytes};
    use scm_encoders::load_encoder;
    use serde_json::json;

    fn test_encoder(root: &Path) -> (std::path::PathBuf, EncoderSpec, String) {
        let registry = root.join("encoders.json");
        let mut spec = encoder_spec();
        let pooled = spec.fingerprint().unwrap();
        spec.dim = 1;
        fs::write(
            &registry,
            serde_json::to_vec(&serde_json::json!({"encoders": [&spec]})).unwrap(),
        )
        .unwrap();
        fs::write(root.join("model.onnx"), model(b"last_hidden_state", 257)).unwrap();
        (registry, spec, pooled)
    }

    #[test]
    fn stores_flat_grids_and_deterministic_label_rows() {
        let root = tempfile::tempdir().unwrap();
        let dataset = dataset(root.path());
        let src = root.path().join("src");
        let bundle = root.path().join("cache");
        let (registry, mut spec, pooled) = test_encoder(root.path());
        spec.pooling = Pooling::PatchGrid;
        let mut encoder = load_encoder(&spec, root.path()).unwrap();
        let grids = encoder.embed_image_grids(&[&png(90), &png(200)]).unwrap();
        let args = [
            "embed",
            dataset.to_str().unwrap(),
            "--encoder",
            "dinov2-small",
            "--model-dir",
            root.path().to_str().unwrap(),
            "--registry",
            registry.to_str().unwrap(),
            "--cache",
            bundle.to_str().unwrap(),
        ];
        let data = &run(&args, 0)["data"];
        let fingerprint = data["encoder_fingerprint"].as_str().unwrap();
        assert_ne!(fingerprint, pooled);
        for (field, value) in [
            ("dim", 1),
            ("patch_dim", 1),
            ("row_dim", 256),
            ("grid_h", 16),
            ("grid_w", 16),
            ("n_patches", 768),
            ("n_embedded", 2),
            ("n_skipped", 1),
        ] {
            assert_eq!(data[field], value, "{field}");
        }
        assert_eq!(data["pooling"], "patch_grid");
        let dir = bundle.join(fingerprint);
        let read_json = |path| serde_json::from_slice::<Value>(&fs::read(path).unwrap()).unwrap();
        let stored: EncoderSpec = serde_json::from_value(read_json(dir.join("spec.json"))).unwrap();
        assert_eq!(stored.dim, 256);
        assert_eq!(stored.pooling, Pooling::PatchGrid);
        assert_eq!(stored.fingerprint().unwrap(), fingerprint);
        let metadata = read_json(dir.join("segmentation.json"));
        assert_eq!(metadata["format"], "scm-seg-grid-v1");
        assert_eq!(metadata["patch_dim"], 1);
        assert_eq!(
            metadata["inference"],
            serde_json::to_value(grids[0].layout().segmentation_inference().unwrap()).unwrap()
        );
        let cache = scm_cache::EmbeddingCache::open(&bundle, fingerprint).unwrap();
        let keys = [content_hash_bytes(&png(90)), content_hash_bytes(&png(200))];
        let values = cache.get_many(&[&keys[0], &keys[1]]).unwrap();
        for (row, grid) in values.iter().zip(grids) {
            assert_eq!(row.as_deref(), grid.values().as_slice());
        }

        let path = Path::new(data["labels_path"].as_str().unwrap());
        let items = read_json(path.with_file_name("items.json"));
        assert_eq!(
            items["items"],
            serde_json::json!([
                {"item_id": "a", "content_sha256": keys[0], "mask_sha256": content_hash_bytes(&png(0))},
                {"item_id": "b", "content_sha256": keys[1], "mask_sha256": content_hash_bytes(&png(1))},
                {"item_id": "nested/c", "content_sha256": keys[0], "mask_sha256": content_hash_bytes(&png(255))}
            ])
        );
        let bytes = fs::read(path).unwrap();
        let tensors = SafeTensors::deserialize(&bytes).unwrap();
        let (_, header) = SafeTensors::read_metadata(&bytes).unwrap();
        assert_eq!(
            header.metadata().as_ref().unwrap()["items_sha256"],
            scm_core::fingerprint(&items["items"]).unwrap()
        );
        let labels = tensors.tensor("labels").unwrap();
        let shares = tensors.tensor("majority_share").unwrap();
        assert_eq!(labels.shape(), &[3, 256]);
        assert_eq!(shares.shape(), &[3, 256]);
        assert_eq!(
            labels.data(),
            [vec![0; 256], vec![1; 256], vec![255; 256]].concat()
        );
        for (i, bytes) in shares.data().chunks_exact(4).enumerate() {
            assert_eq!(
                f32::from_le_bytes(bytes.try_into().unwrap()),
                if i < 512 { 1.0 } else { 0.0 }
            );
        }
        assert_eq!(run(&args, 0)["data"]["n_skipped"], 3);
        assert_eq!(fs::read(path).unwrap(), bytes);
        assert_eq!(cache.usage().unwrap().n_entries, 2);
        assert_eq!(cache.usage().unwrap().n_shards, 1);

        fs::write(src.join("masks/nested/c.png"), png(0)).unwrap();
        fs::write(src.join("images/a.png"), png(91)).unwrap();
        let error = &run(&args, 7)["error"];
        assert_eq!(error["code"], "TRAIN_FAILED");
        assert_eq!(error["details"]["errors"][0]["item_id"], "a");
        assert_eq!(error["details"]["errors"][1]["item_id"], "nested/c");
        assert_eq!(fs::read(path).unwrap(), bytes);
    }

    #[test]
    fn sweeps_grid_cache_and_ranks_by_mean_iou() {
        let root = tempfile::tempdir().unwrap();
        // With seed 42 the two validation groups are (a,b) and (c,d).
        let dataset = import(
            root.path(),
            r#"{"2":"background","10":"foreground"}"#,
            &[
                ("a", 90, 2),
                ("b", 200, 10),
                ("c", 91, 2),
                ("d", 201, 10),
                ("z", 3, 2),
            ],
        );
        let (registry, _, _) = test_encoder(root.path());
        let cache = root.path().join("cache");
        let out = root.path().join("out");
        let ds = dataset.to_str().unwrap();
        let embed = [
            "embed",
            ds,
            "--encoder",
            "dinov2-small",
            "--batch-size",
            "2",
            "--model-dir",
            root.path().to_str().unwrap(),
            "--registry",
            registry.to_str().unwrap(),
        ];
        let embedded = run_with_cache(&embed, 0, Some(&cache));
        let fingerprint = embedded["data"]["encoder_fingerprint"].as_str().unwrap();
        let dest = out.to_str().unwrap();
        let args = ["sweep", ds, "--out", dest, "--folds=2", "--max-trials=2"];
        let result = run_with_cache(&args, 0, Some(&cache));
        let sweep = out.join("sweep");
        let summary_path = sweep.join("sweep.json");
        let read_json =
            |path: &Path| serde_json::from_slice::<Value>(&fs::read(path).unwrap()).unwrap();
        let mut summary = read_json(&summary_path);
        let task = &summary["task"];
        assert_eq!(task["type"], "segmentation");
        assert_eq!(task["primary_metric"], "miou");
        assert_eq!(task["target"], "mask");
        assert_eq!(task["classes"], json!(["background", "foreground"]));
        let spec = scm_data::dataset::read_spec(&dataset).unwrap();
        let mask = spec.task.segmentation.unwrap();
        assert_eq!(summary["dataset"]["version"], spec.version);
        assert_eq!(task["segmentation"], json!(mask));
        assert_eq!(summary["dataset"]["n_train"], 4 * 64);
        assert_eq!(summary["search"]["cv"]["splits"], "image_grouped");
        assert_eq!(summary["objectives"], json!({"miou":1.0}));
        crate::sweep_schema::validate_artifacts(&sweep);

        let trials = fs::read_to_string(sweep.join("trials.jsonl")).unwrap();
        assert_eq!(trials.lines().count(), 2);
        for line in trials.lines() {
            let trial: Value = serde_json::from_str(line).unwrap();
            assert_eq!(trial["cv"]["splits"], "image_grouped");
            assert_eq!(trial["status"], "ok");
            assert_eq!(trial["encoder_fingerprints"][0], fingerprint);
            assert_eq!(
                trial["config"]["features"]["encoders"][0]["pooling"],
                "patch_grid"
            );
            for metric in [
                "miou",
                "iou_2",
                "iou_10",
                "pixel_accuracy",
                "mean_class_accuracy",
            ] {
                assert!(trial["cv_metrics"][metric].is_number(), "{line}");
                assert_eq!(trial["cv_metrics_n_folds"][metric], 2);
            }
            assert!(trial["cv_metrics"].get("iou_1").is_none());
        }

        let rows = result["data"]["rows"].as_array().unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0]["rank"], 1);
        assert_eq!(rows[1]["rank"], 2);
        assert!(
            rows[0]["miou"].as_f64().unwrap() > rows[1]["miou"].as_f64().unwrap(),
            "{rows:?}"
        );
        assert_eq!(summary["best_trial_id"], rows[0]["trial_id"]);

        let manifest = crate::sweep_schema::validate_manifest(&out.join("model/manifest.json"));
        assert_eq!(manifest["task"], *task);
        assert_eq!(manifest["dataset"]["n_train"], 4 * 64);
        assert_eq!(manifest["metrics"]["primary"], "miou");
        assert_eq!(manifest["metrics"]["val"]["miou"], rows[0]["miou"]);
        assert_eq!(manifest["head"]["family"], rows[0]["family"]);
        assert_eq!(manifest["encoders"][0]["pooling"], "patch_grid");
        assert_eq!(manifest["encoders"][0]["fingerprint"], fingerprint);
        assert_eq!(manifest["encoders"][0]["dim"], 1);
        let grid = read_json(&cache.join(fingerprint).join("segmentation.json"));
        assert_eq!(manifest["inference"]["segmentation"], grid["inference"]);
        let indices: Vec<_> = mask.class_map.keys().collect();
        assert_eq!(manifest["head"]["params"]["class_indices"], json!(indices));
        assert_eq!(manifest["sweep"]["trial_id"], rows[0]["trial_id"]);
        assert!(out.join("model/head.safetensors").is_file());

        let masks = root.path().join("predictions");
        let predict = [
            "predict",
            "--model",
            result["data"]["model_dir"].as_str().unwrap(),
            "--cache",
            "--out",
            masks.to_str().unwrap(),
        ];
        let predictions = run_with_cache(&predict, 0, Some(&cache));
        assert_eq!(predictions["data"]["rows"].as_array().unwrap().len(), 4);
        assert!(masks.join("masks/a.png").is_file());

        let board = ["leaderboard", sweep.to_str().unwrap()];
        let leaderboard = run(&board, 0);
        assert_eq!(leaderboard["data"]["primary_metric"], "miou");
        assert_eq!(leaderboard["data"]["rows"], result["data"]["rows"]);
        // A missing primary still defaults to mIoU.
        summary["task"]
            .as_object_mut()
            .unwrap()
            .remove("primary_metric");
        fs::write(&summary_path, serde_json::to_vec(&summary).unwrap()).unwrap();
        assert_eq!(run(&board, 0)["data"]["primary_metric"], "miou");

        let mut explicit = args.to_vec();
        explicit.extend(["--task", "segmentation", "--optimize-for", "miou"]);
        let rerun = run_with_cache(&explicit, 0, Some(&cache));
        assert_eq!(rerun["data"]["rows"], result["data"]["rows"]);

        // The cache fingerprint excludes the encoder name.
        let path = cache.join(fingerprint).join("spec.json");
        let mut stale = read_json(&path);
        stale["name"] = json!("different-encoder");
        fs::write(path, serde_json::to_vec(&stale).unwrap()).unwrap();
        let failed = run_with_cache(&predict, 5, Some(&cache));
        assert!(
            failed["error"]["message"]
                .as_str()
                .unwrap()
                .contains("encoder")
        );
        let error = &run_with_cache(&args, 5, Some(&cache))["error"];
        assert_eq!(error["code"], "INVALID_INPUT");
        assert!(error["message"].as_str().unwrap().contains("encoder spec"));
    }

    #[test]
    fn swept_segmentation_model_passes_fingerprint_verification() {
        let root = tempfile::tempdir().unwrap();
        let dataset = import(
            root.path(),
            r#"{"2":"background","10":"foreground"}"#,
            &[("a", 90, 2), ("b", 200, 10), ("c", 91, 2), ("d", 201, 10)],
        );
        let (registry, _, _) = test_encoder(root.path());
        let cache = root.path().join("cache");
        let out = root.path().join("out");
        let ds = dataset.to_str().unwrap();
        let embed = [
            "embed",
            ds,
            "--encoder",
            "dinov2-small",
            "--batch-size",
            "2",
            "--model-dir",
            root.path().to_str().unwrap(),
            "--registry",
            registry.to_str().unwrap(),
        ];
        run_with_cache(&embed, 0, Some(&cache));
        let sweep = [
            "sweep",
            ds,
            "--out",
            out.to_str().unwrap(),
            "--folds=2",
            "--max-trials=2",
        ];
        run_with_cache(&sweep, 0, Some(&cache));
        let model = out.join("model");
        let manifest = read_json_file(&model.join("manifest.json"));
        assert_eq!(manifest["encoders"][0]["pooling"], "patch_grid");
        // The artifact loader verifies the fingerprint against the registry.
        scm_models::verify_artifact(&model).expect("segmentation manifest verifies");

        let retrained = root.path().join("retrained");
        for args in [
            vec![
                "retrain",
                model.to_str().unwrap(),
                ds,
                "--out",
                retrained.to_str().unwrap(),
            ],
            vec!["learning-curve", model.to_str().unwrap(), ds],
        ] {
            let error = &run_with_cache(&args, 6, Some(&cache))["error"];
            assert_eq!(error["code"], "NOT_IMPLEMENTED", "{args:?}: {error}");
            assert!(
                error["message"].as_str().unwrap().contains("segmentation"),
                "{args:?}"
            );
        }
        assert!(!retrained.exists());
    }

    fn read_json_file(path: &Path) -> Value {
        serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
    }

    // Minimal protobuf writer for a float32 ONNX graph with a constant output.
    #[derive(Default)]
    struct Proto(Vec<u8>);

    impl Proto {
        fn varint(&mut self, mut value: u64) {
            while value >= 128 {
                self.0.push((value as u8 & 0x7f) | 0x80);
                value >>= 7;
            }
            self.0.push(value as u8);
        }

        fn integer(&mut self, field: u64, value: u64) {
            self.varint(field << 3);
            self.varint(value);
        }

        fn bytes(&mut self, field: u64, value: &[u8]) {
            self.varint((field << 3) | 2);
            self.varint(value.len() as u64);
            self.0.extend_from_slice(value);
        }

        fn message(&mut self, field: u64, write: impl FnOnce(&mut Self)) {
            let mut child = Self::default();
            write(&mut child);
            self.bytes(field, &child.0);
        }

        fn value_info(&mut self, name: &[u8], dims: &[u64]) {
            self.bytes(1, name);
            self.message(2, |ty| {
                ty.message(1, |tensor| {
                    tensor.integer(1, 1); // FLOAT
                    tensor.message(2, |shape| {
                        for &dim in dims {
                            shape.message(1, |axis| axis.integer(1, dim));
                        }
                    });
                });
            });
        }
    }

    fn model(output_name: &[u8], tokens: u64) -> Vec<u8> {
        let mut model = Proto::default();
        model.integer(1, 8); // IR version
        model.message(8, |opset| opset.integer(2, 13));
        model.message(7, |graph| {
            graph.bytes(2, b"patch-grid-fixture");
            graph.message(5, |initializer| {
                for dim in [2, tokens, 1] {
                    initializer.integer(1, dim);
                }
                initializer.integer(2, 1); // FLOAT
                initializer.bytes(8, output_name);
                let values: Vec<_> = (0..2 * tokens)
                    .flat_map(|index| (index as f32).to_le_bytes())
                    .collect();
                initializer.bytes(9, &values);
            });
            graph.message(11, |input| {
                input.value_info(b"pixel_values", &[2, 3, 224, 224])
            });
            graph.message(12, |output| output.value_info(output_name, &[2, tokens, 1]));
        });
        model.0
    }
}

// Seed the same grid and label sidecars as embed, even on the stub backend.
fn seed_grid(root: &Path, membrane_side: Option<u32>) -> (String, String, Vec<Value>) {
    use scm_core::content_hash_bytes;
    use scm_models::segment::{configure_encoder, encode_png};
    use serde_json::json;

    let cache = root.join("cache");
    let src = root.join("src");
    for dir in ["images/nested", "masks/nested"] {
        fs::create_dir_all(src.join(dir)).unwrap();
    }
    let classes = json!({"2":"background", "10":"foreground"});
    fs::write(src.join("classes.json"), classes.to_string()).unwrap();
    let mut items = Vec::new();
    let mut dimensions = json!({});
    let membrane = membrane_side.is_some();
    let images = if let Some(side) = membrane_side {
        [("a", side, side), ("nested/b", side, side)]
    } else {
        PATCH_IMAGES
    };
    let mut patch_labels = Vec::new();
    for (id, w, h) in images {
        let line = if id == "a" { 5 } else { 10 };
        let label = |i, width| {
            if membrane {
                if i == 0 {
                    255
                } else if i / width == line {
                    10
                } else {
                    2
                }
            } else if i % width < width / 2 {
                2
            } else {
                10
            }
        };
        let labels: Vec<_> = (0..w * h).map(|i| label(i, w)).collect();
        patch_labels.extend((0..256).map(|i| label(i, 16)));
        let mask = encode_png(w, h, &labels).unwrap();
        let gray: Vec<_> = labels
            .iter()
            .map(|&p| if membrane && p == 10 { 245 } else { 90 })
            .collect();
        let bytes = encode_png(w, h, &gray).unwrap();
        let key = content_hash_bytes(&bytes);
        dimensions[&key] = json!([w, h]);
        items.push(
            json!({"item_id":id, "content_sha256":key, "mask_sha256":content_hash_bytes(&mask)}),
        );
        fs::write(src.join(format!("images/{id}.png")), bytes).unwrap();
        fs::write(src.join(format!("masks/{id}.png")), mask).unwrap();
    }
    let dataset = import_source(root);
    let version = scm_data::dataset::read_spec(&dataset).unwrap().version;
    let mut spec = encoder_spec();
    configure_encoder(&mut spec);
    spec.dim = 256;
    let fp = spec.fingerprint().unwrap();
    let dir = cache.join(&fp);
    let sidecar = dir.join("segmentation").join(&version[7..]);
    fs::create_dir_all(&sidecar).unwrap();
    fs::write(dir.join("spec.json"), serde_json::to_vec(&spec).unwrap()).unwrap();
    let grid = json!({
        "format":"scm-seg-grid-v1","encoder":spec.name,"patch_dim":1,
        "row_layout":"flat_patch_row_major","ignore_index":255,
        "inference":{"grid_h":16,"grid_w":16,"patch_size":14,"prefix_tokens":1,
                     "input_size":224,"resize":"squash","upsample":"bilinear"}
    });
    fs::write(dir.join("segmentation.json"), grid.to_string()).unwrap();
    let index = json!({"format":"scm-seg-labels-v1","dataset_version":version,
        "encoder":spec.name,"encoder_fingerprint":fp,"items":items,"dimensions":dimensions});
    fs::write(sidecar.join("items.json"), index.to_string()).unwrap();
    let mut header = serde_json::to_vec(&json!({
        "__metadata__":{"format":"scm-seg-labels-v1","dataset_version":version,"encoder_fingerprint":fp,
            "n_items":"2","grid_h":"16","grid_w":"16","patch_dim":"1","ignore_index":"255",
            "items_sha256":scm_core::fingerprint(&index["items"]).unwrap()},
        "labels":{"dtype":"U8","shape":[2,256],"data_offsets":[0,512]},
        "majority_share":{"dtype":"F32","shape":[2,256],"data_offsets":[512,2560]}
    })).unwrap();
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header);
    bytes.extend(patch_labels);
    bytes.extend(1f32.to_le_bytes().repeat(512));
    fs::write(sidecar.join("labels.safetensors"), bytes).unwrap();
    // Positive margins on both sides without the fitted z-score transform.
    let row: Vec<_> = (0..256)
        .map(|i| if membrane || i % 16 < 8 { 90.0 } else { 100.0 })
        .collect();
    let rows: Vec<_> = items
        .iter()
        .map(|i| (i["content_sha256"].as_str().unwrap(), row.as_slice()))
        .collect();
    let put = scm_cache::Put {
        backend: "stub",
        backend_version: "1",
        created_at: "2026-01-01T00:00:00Z",
        shard_id: None,
    };
    scm_cache::EmbeddingCache::open(&cache, &fp)
        .unwrap()
        .put_many(&rows, &put)
        .unwrap();

    (fp, version, items)
}

const PATCH_IMAGES: [(&str, u32, u32); 2] = [("a", 8, 5), ("nested/b", 10, 7)];

#[test]
fn sweep_then_predict_original_index_masks() {
    use serde_json::json;
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    let (fp, version, items) = seed_grid(root, None);
    let cache = root.join("cache");
    let src = root.join("src");
    let dataset = root.join("dataset");
    let images = PATCH_IMAGES;
    let classes = json!({"2":"background", "10":"foreground"});
    let out = root.join("out");
    let args = [
        "sweep",
        dataset.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
        "--folds=2",
        "--max-trials=1",
        "--feature-ops",
        r#"[{"op":"zscore"}]"#,
    ];
    run_with_cache(&args, 0, Some(&cache));
    let model = out.join("model");
    for (dest, status) in [
        ("./relative", 0),
        ("./new/./masks", 5),
        ("./new/../other", 5),
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_scm"))
            .current_dir(root)
            .args(["predict", "--model=out/model", "--cache=cache"])
            .args(["--out", dest])
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(status), "{output:?}");
    }
    assert!(root.join("relative/predictions.json").is_file());
    let predict = |dest: &str, extra: &[&str], code| {
        let dest = root.join(dest);
        let mut args = vec![
            "predict",
            "--model",
            model.to_str().unwrap(),
            "--cache",
            cache.to_str().unwrap(),
            "--out",
            dest.to_str().unwrap(),
        ];
        args.extend_from_slice(extra);
        run(&args, code)
    };
    let result = predict("masks", &[], 0);
    let masks = root.join("masks");
    let report: Value =
        serde_json::from_slice(&fs::read(masks.join("predictions.json")).unwrap()).unwrap();
    assert_eq!(report["class_map"], classes);
    assert_eq!(report["rows"], result["data"]["rows"]);
    assert_eq!(report["rows"].as_array().unwrap().len(), images.len());
    for (i, (id, w, h)) in images.into_iter().enumerate() {
        let row = &report["rows"][i];
        assert_eq!(row["id"], id);
        assert_eq!(row["width"], w);
        assert_eq!(row["height"], h);
        assert_eq!(row["mask"], format!("masks/{id}.png"));
        assert_eq!(row["class_fractions"], json!({"2":0.5,"10":0.5}));
        let bytes = fs::read(masks.join(row["mask"].as_str().unwrap())).unwrap();
        assert_eq!(&bytes[24..26], &[8, 0]); // 8-bit grayscale IHDR
        let decoded = scm_encoders::image::decode_rgb(&bytes).unwrap();
        assert_eq!(decoded.dimensions(), (w as usize, h as usize));
        for (x, p) in decoded.pixels().iter().enumerate() {
            assert_eq!(*p, [if (x as u32) % w < w / 2 { 2 } else { 10 }; 3]);
        }
    }
    let key = items[1]["content_sha256"].as_str().unwrap();
    let keys = root.join("keys");
    fs::write(&keys, key).unwrap();
    let selected = predict("selected", &["--keys", keys.to_str().unwrap()], 0);
    assert_eq!(selected["data"]["rows"][0]["width"], 10);
    let path = src.join("images/a.png");
    let file = predict("file", &[path.to_str().unwrap()], 0);
    assert_eq!(file["data"]["rows"][0], report["rows"][0]);
    let dir = model.to_str().unwrap();
    for args in [
        &["predict", "--model", dir, path.to_str().unwrap()][..],
        &["evaluate", dir, dataset.to_str().unwrap()],
        &["export", dir, "--out", out.to_str().unwrap()],
        &["serve", dir],
    ] {
        assert_eq!(run(args, 6)["error"]["code"], "NOT_IMPLEMENTED");
    }
    // --out path rules: reject '.' and '..' components and a symlink at --out itself.
    let occupied = root.join("occupied");
    fs::create_dir(&occupied).unwrap();
    fs::write(occupied.join("keep.txt"), "keep").unwrap();
    let reject = |dest: &Path, extra: &[&str]| {
        let mut args = vec![
            "predict",
            "--model",
            model.to_str().unwrap(),
            "--cache",
            cache.to_str().unwrap(),
            "--out",
            dest.to_str().unwrap(),
        ];
        args.extend_from_slice(extra);
        let error = run(&args, 5);
        assert_eq!(error["error"]["code"], "INVALID_INPUT", "{args:?}: {error}");
    };
    fs::create_dir(root.join("new")).unwrap();
    reject(&root.join("new/../occupied"), &[]);
    reject(&root.join("occupied/.."), &[]);
    reject(Path::new("../s6-outside"), &[]);
    assert!(
        !Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../s6-outside")
            .exists()
    );
    assert_eq!(fs::read_dir(&occupied).unwrap().count(), 1);
    assert_eq!(fs::read_dir(root.join("new")).unwrap().count(), 0);
    #[cfg(unix)]
    {
        let target = root.join("tgt");
        fs::create_dir(&target).unwrap();
        std::os::unix::fs::symlink(&target, root.join("lnk")).unwrap();
        reject(&root.join("lnk/."), &[]);
        assert_eq!(fs::read_dir(&target).unwrap().count(), 0);
        reject(&root.join("lnk"), &[]);
        assert_eq!(fs::read_dir(&target).unwrap().count(), 0);
        // Symlinked ancestor directories are allowed.
        let via = predict("lnk/masks", &[], 0);
        assert_eq!(via["data"]["rows"], report["rows"]);
        assert!(target.join("masks/predictions.json").is_file());
        assert!(target.join("masks/masks/nested/b.png").is_file());
    }
    // Duplicate ids are rejected before anything is written.
    let dup = root.join("dup-keys");
    fs::write(&dup, format!("{key}\n{key}\n")).unwrap();
    reject(&root.join("dup-out"), &["--keys", dup.to_str().unwrap()]);
    assert!(!root.join("dup-out").exists());

    let raw = |dest: String, extra: &[&str], code| {
        let mut args = vec![
            "predict",
            "--model",
            model.to_str().unwrap(),
            "--cache",
            cache.to_str().unwrap(),
            "--out",
            &dest,
        ];
        args.extend_from_slice(extra);
        run(&args, code)
    };
    // A trailing separator must not hide a symlink at --out.
    #[cfg(unix)]
    {
        let target = root.join("slash-tgt");
        fs::create_dir(&target).unwrap();
        std::os::unix::fs::symlink(&target, root.join("slash-lnk")).unwrap();
        let error = raw(format!("{}/slash-lnk/", root.display()), &[], 5);
        assert_eq!(error["error"]["code"], "INVALID_INPUT");
        assert_eq!(fs::read_dir(&target).unwrap().count(), 0);
    }
    // A trailing separator on a real new directory still works.
    let slashed = raw(format!("{}/slashout/", root.display()), &[], 0);
    assert_eq!(slashed["data"]["rows"], report["rows"]);
    assert!(root.join("slashout/predictions.json").is_file());

    // Output-name collisions and missing cache rows fail before anything is written.
    let sidecar = cache
        .join(&fp)
        .join("segmentation")
        .join(&version[7..])
        .join("items.json");
    let original = fs::read(&sidecar).unwrap();
    let mut collide: Value = serde_json::from_slice(&original).unwrap();
    collide["items"][0]["item_id"] = json!("a");
    collide["items"][1]["item_id"] = json!("a.png/b");
    fs::write(&sidecar, collide.to_string()).unwrap();
    let error = raw(format!("{}/collide", root.display()), &[], 5);
    assert_eq!(error["error"]["code"], "INVALID_INPUT");
    assert!(
        error["error"]["message"]
            .as_str()
            .unwrap()
            .contains("conflicts")
    );
    assert!(!root.join("collide").exists());
    fs::write(&sidecar, &original).unwrap();

    let partial = root.join("partial-keys");
    let uncached = "0".repeat(64);
    fs::write(
        &partial,
        format!(
            "{}\n{}\n{uncached}\n",
            items[0]["content_sha256"].as_str().unwrap(),
            items[1]["content_sha256"].as_str().unwrap()
        ),
    )
    .unwrap();
    let error = raw(
        format!("{}/partial", root.display()),
        &["--keys", partial.to_str().unwrap()],
        5,
    );
    assert!(
        error["error"]["message"]
            .as_str()
            .unwrap()
            .contains("cache miss")
    );
    assert!(!root.join("partial").exists());

    // An id under predictions.json lands in masks/, so it cannot collide with the report.
    let mut nested: Value = serde_json::from_slice(&original).unwrap();
    nested["items"][1]["item_id"] = json!("predictions.json/b");
    fs::write(&sidecar, nested.to_string()).unwrap();
    let ok = raw(format!("{}/report-id", root.display()), &[], 0);
    assert_eq!(
        ok["data"]["rows"][1]["mask"],
        "masks/predictions.json/b.png"
    );
    assert!(
        root.join("report-id/masks/predictions.json/b.png")
            .is_file()
    );
    assert!(root.join("report-id/predictions.json").is_file());

    // Ids that differ only by case collide on case-insensitive filesystems.
    let mut case: Value = serde_json::from_slice(&original).unwrap();
    case["items"][0]["item_id"] = json!("A");
    case["items"][1]["item_id"] = json!("a");
    fs::write(&sidecar, case.to_string()).unwrap();
    reject(&root.join("case-out"), &[]);
    assert!(!root.join("case-out").exists());
    let mut case: Value = serde_json::from_slice(&original).unwrap();
    case["items"][0]["item_id"] = json!("a");
    case["items"][1]["item_id"] = json!("A.png/b");
    fs::write(&sidecar, case.to_string()).unwrap();
    reject(&root.join("case-prefix"), &[]);
    assert!(!root.join("case-prefix").exists());
    fs::write(&sidecar, &original).unwrap();

    // A failure after the first staged mask leaves --out untouched and no staging dir.
    let fault = |dest: &Path, code: i32| {
        let output = Command::new(env!("CARGO_BIN_EXE_scm"))
            .args([
                "predict",
                "--model",
                model.to_str().unwrap(),
                "--cache",
                cache.to_str().unwrap(),
                "--out",
                dest.to_str().unwrap(),
                "--json",
            ])
            .env("SCM_TEST_PREDICT_FAIL_AFTER_FIRST_MASK", "1")
            .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(code));
    };
    let staged_left = || {
        fs::read_dir(root).unwrap().any(|entry| {
            entry
                .unwrap()
                .file_name()
                .to_string_lossy()
                .contains(".scm-tmp-")
        })
    };
    if cfg!(debug_assertions) {
        fault(&root.join("fault"), 5);
        assert!(!root.join("fault").exists());
        let empty = root.join("fault-empty");
        fs::create_dir(&empty).unwrap();
        fault(&empty, 5);
        assert_eq!(fs::read_dir(&empty).unwrap().count(), 0);
        assert!(!staged_left());
    }

    let manifest = model.join("manifest.json");
    let mut bad: Value = serde_json::from_slice(&fs::read(&manifest).unwrap()).unwrap();
    bad["head"]["params"]["class_indices"][1] = json!(256);
    fs::write(manifest, bad.to_string()).unwrap();
    let err = predict("bad", &[], 5);
    assert!(err["error"]["message"].as_str().unwrap().contains("255"));
}

fn sweep_features(root: &Path, dest: &str, extra: &[&str]) -> Value {
    let ds = root.join("dataset");
    let out = root.join(dest);
    let mut args = vec![
        "sweep",
        ds.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
        "--folds=2",
        "--max-trials=1",
        "--feature-ops",
        r#"[{"op":"zscore"}]"#,
    ];
    args.extend_from_slice(extra);
    run_with_cache(&args, 0, Some(&root.join("cache")))["data"].clone()
}

#[test]
fn omitted_features_match_patch_bytes_and_combined_predicts_from_cache() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    seed_grid(root, None);
    let image = root.join("src/images/a.png");
    for (dest, extra) in [
        ("default", &[][..]),
        ("patch", &["--pixel-features=patch"]),
        ("joined", &["--pixel-features=filters+dinov2"]),
    ] {
        let data = sweep_features(root, dest, extra);
        let out = root.join(dest);
        let model = out.join("model");
        let manifest = scm_models::verify_artifact(&model).unwrap();
        assert_eq!(
            manifest.head.params["pixel_features"],
            data["pixel_features"]
        );
        let masks = out.join("predictions");
        run_with_cache(
            &[
                "predict",
                "--model",
                model.to_str().unwrap(),
                "--cache",
                "--out",
                masks.to_str().unwrap(),
                image.to_str().unwrap(),
            ],
            0,
            Some(&root.join("cache")),
        );
        let png = fs::read(masks.join("masks/a.png")).unwrap();
        // The image is constant. Only the DINOv2 channel separates the two halves.
        assert_eq!(
            scm_models::segment::read_mask(&png).unwrap().2,
            [2, 2, 2, 2, 10, 10, 10, 10].repeat(5)
        );
        if dest == "joined" {
            assert_eq!(manifest.encoders[0].dim, 15);
            assert_eq!(data["pixel_features"], "filters+dinov2");
            assert_eq!(manifest.dataset.n_train, 110);
        }
    }
    // Trial metric maps have randomized key order across CLI processes.
    let trial = |dir: &str| {
        serde_json::from_slice::<Value>(
            &fs::read(root.join(dir).join("sweep/trials.jsonl")).unwrap(),
        )
        .unwrap()
    };
    assert_eq!(trial("default"), trial("patch"));
    for file in [
        "model/head.safetensors",
        "model/features.safetensors",
        "train.json",
        "predictions/masks/a.png",
    ] {
        assert_eq!(
            fs::read(root.join("default").join(file)).unwrap(),
            fs::read(root.join("patch").join(file)).unwrap(),
            "{file}"
        );
    }
}

#[test]
fn segmentation_logs_and_counts_excluded_svc_per_feature_set() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    // Two 64x64 images exceed the cache for pixel features, but the patch grid fits.
    seed_grid(root, Some(64));
    for (mode, expected) in [("filters+dinov2", 1), ("auto", 2)] {
        sweep_features(root, mode, &["--pixel-features", mode]);
        let sweep = root.join(mode).join("sweep");
        sweep_schema::validate_artifacts(&sweep);
        let summary: Value =
            serde_json::from_slice(&fs::read(sweep.join("sweep.json")).unwrap()).unwrap();
        assert_eq!(summary["n_trials"]["pruned"], expected);
        let trials: Vec<Value> = fs::read_to_string(sweep.join("trials.jsonl"))
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        let excluded: Vec<_> = trials.iter().filter(|t| t["status"] == "pruned").collect();
        assert_eq!(excluded.len(), expected);
        for svc in excluded {
            assert_eq!(svc["config"]["family"], "svc");
            assert_eq!(
                svc["config_hash"],
                scm_core::config_hash(&svc["config"]).unwrap()
            );
            assert!(trials.iter().any(
                |t| t["status"] == "ok" && t["config"]["features"] == svc["config"]["features"]
            ));
        }
    }
}

#[test]
fn auto_prefers_pixel_filters_over_constant_patches_on_thin_membranes() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    seed_grid(root, Some(16));
    let data = sweep_features(
        root,
        "out",
        &["--pixel-features=auto", "--optimize-for=miou"],
    );
    let out = root.join("out");
    let read =
        |name: &str| serde_json::from_slice::<Value>(&fs::read(out.join(name)).unwrap()).unwrap();
    let sweep = read("sweep/sweep.json");
    assert_eq!(sweep["dataset"]["n_train"], 510);
    assert_eq!(sweep["n_trials"]["ok"], 3);
    assert_eq!(data["pixel_features"], "filters");
    assert_eq!(sweep["pixel_features"], "filters");
    assert_eq!(
        read("model/manifest.json")["head"]["params"]["pixel_features"],
        "filters"
    );
    assert_eq!(read("train.json")["pixel_features"], "filters");
    let rows = data["rows"].as_array().unwrap();
    assert_eq!(rows[0]["trial_id"], sweep["best_trial_id"]);
    assert_eq!(rows[0]["miou"], 1.0);
    assert_eq!(rows[2]["trial_id"], "patch-t-0000");
    assert!(rows[2]["miou"].as_f64().unwrap() < 0.5);
    let again = run(&["leaderboard", out.join("sweep").to_str().unwrap()], 0);
    assert_eq!(again["data"]["rows"], data["rows"]);
    sweep_schema::validate_artifacts(&out.join("sweep"));

    let alternate = sweep_features(
        root,
        "accuracy",
        &["--pixel-features=auto", "--optimize-for=pixel_accuracy"],
    );
    assert_eq!(alternate["primary_metric"], "pixel_accuracy");
    assert_eq!(alternate["pixel_features"], "filters");
    assert!(alternate["rows"][2]["primary"].as_f64().unwrap() > 0.9);

    fs::write(root.join("src/images/a.png"), png(80)).unwrap();
    let err = run_with_cache(
        &[
            "sweep",
            root.join("dataset").to_str().unwrap(),
            "--pixel-features=filters+dinov2",
        ],
        5,
        Some(&root.join("cache")),
    );
    assert!(
        err["error"]["message"]
            .as_str()
            .unwrap()
            .contains("content_sha256")
    );
}
