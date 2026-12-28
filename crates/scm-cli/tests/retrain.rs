#[allow(dead_code)] // Only the fixture helpers are used here.
#[path = "fixtures/oracle/tabular.rs"]
mod tabular;

use serde_json::Value;
use std::{collections::BTreeMap, fs, path::Path, process::Command};

fn cli(root: &Path, subcommand: &str, args: &[&str]) -> (i32, Value, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_scm"))
        .current_dir(root)
        .env("SCM_HOME", root.join("registry"))
        .args(["--json", subcommand])
        .args(args)
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    let value =
        serde_json::from_slice(&output.stdout).unwrap_or_else(|error| panic!("{error}: {stderr}"));
    (output.status.code().unwrap(), value, stderr)
}

fn json_file(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

fn snapshot(root: &Path) -> BTreeMap<std::path::PathBuf, Vec<u8>> {
    fs::read_dir(root)
        .unwrap()
        .map(|entry| {
            let path = entry.unwrap().path();
            let bytes = fs::read(&path).unwrap();
            (path, bytes)
        })
        .collect()
}

#[test]
fn python_retrain_parity() {
    let golden: Value =
        serde_json::from_slice(include_bytes!("fixtures/oracle/retrain.json")).unwrap();
    let scratch = tempfile::tempdir().unwrap();
    let root = scratch.path();
    tabular::copy_dir(&tabular::fixture("retrain-inputs"), root);
    for family in ["knn", "logreg"] {
        tabular::copy_dir(
            &tabular::fixture(&format!("retrain-{family}-model")),
            &root.join(family),
        );
    }

    for (family, seed) in [("knn", "0"), ("knn", "17"), ("logreg", "0")] {
        let before = snapshot(&root.join(family));
        let out = format!("rust-{family}-{seed}");
        let args = [family, "images", "--out", &out, "--seed", seed, "--curve"];
        let (code, result, stderr) = cli(root, "retrain", &args);
        assert_eq!(code, 0, "{result}");
        assert!(result.get("warnings").is_none());
        assert!(stderr.is_empty(), "{stderr}");
        let data = &result["data"];
        let oracle = &golden[format!("{family}-{seed}")];
        let expected = &oracle["data"];
        let parent = json_file(&root.join(family).join("manifest.json"));
        assert_eq!(data["parent_id"], parent["artifact_id"]);
        assert_eq!(data["registered"], true);
        let (code, shown, _) = cli(root, "models", &["show", data["id"].as_str().unwrap()]);
        assert_eq!(code, 0, "{shown}");
        assert_eq!(shown["data"]["model"]["parent"], data["parent_id"]);
        let comparable = |value: &Value| {
            let mut fields = value.as_object().unwrap().clone();
            for key in ["registered", "model_dir", "dataset_dir"] {
                assert!(fields.remove(key).is_some(), "missing {key}");
            }
            fields
        };
        let mut actual = comparable(data);
        assert!(actual.remove("id").is_some());
        assert!(actual.remove("parent_id").is_some());
        assert_eq!(actual, comparable(expected), "{out}");
        let models = [data, expected].map(|value| value["model_dir"].as_str().unwrap());
        tabular::copy_dir(
            &tabular::fixture(&format!("retrain-{family}-{seed}-model")),
            &root.join(models[1]),
        );
        let manifests = models.map(|dir| json_file(&root.join(dir).join("manifest.json")));
        assert_eq!(data["id"], manifests[0]["artifact_id"]);
        assert_eq!(manifests[0]["sweep"], oracle["sweep"]);
        assert_eq!(manifests[1]["sweep"], oracle["sweep"]);
        assert_eq!(manifests[0]["dataset"]["n_train"], data["n_items"]);
        assert_eq!(manifests[0]["metrics"]["primary"], "accuracy");
        // The vectors are class-separated, so distinct stratified folds give the same score.
        assert_eq!(manifests[0]["metrics"], oracle["metrics"]);
        assert_eq!(manifests[1]["metrics"], oracle["metrics"]);
        let predictions = models.map(|dir| {
            let args = ["--model", dir, "--embeddings", "vectors.npy"];
            let (code, result, _) = cli(root, "predict", &args);
            assert_eq!(code, 0, "{result}");
            result["data"]["rows"]
                .as_array()
                .unwrap()
                .iter()
                .map(|row| row["label"].clone())
                .collect::<Vec<_>>()
        });
        for labels in predictions {
            assert_eq!(Value::Array(labels), oracle["labels"]);
        }
        assert_eq!(snapshot(&root.join(family)), before);
    }

    fs::create_dir_all(root.join("one/ash")).unwrap();
    fs::copy(root.join("images/ash/0.png"), root.join("one/ash/0.png")).unwrap();
    let check = |args: &[&str], status, error| {
        let (code, result, _) = cli(root, "retrain", args);
        assert_eq!(code, status, "{result}");
        assert_eq!(result["error"]["code"], error);
        result["error"]["message"].as_str().unwrap().to_owned()
    };
    let message = check(&["knn", "images", "--seed", "-1"], 2, "USAGE");
    assert_eq!(message, "--seed must be >= 0");
    check(&["knn", "missing"], 4, "NOT_FOUND");
    check(&["knn", "one"], 5, "INVALID_INPUT");
    check(&["knn", "images", "--out=knn/child"], 5, "INVALID_INPUT");
    let message = check(&["knn", "images", "--cache=missing"], 6, "NOT_IMPLEMENTED");
    assert!(message.contains("10 of 10 items are not in the cache missing"));

    fs::create_dir(root.join("one/oak")).unwrap();
    fs::copy(root.join("images/oak/0.png"), root.join("one/oak/0.png")).unwrap();
    let (code, result, _) = cli(root, "retrain", &["knn", "one"]);
    assert_eq!(code, 0, "{result}");
    let manifest = json_file(&root.join("retrain/model-stub/manifest.json"));
    assert_eq!(
        manifest["metrics"],
        serde_json::json!({"primary": "train_accuracy", "val": {"train_accuracy": 1.0}})
    );

    fs::write(root.join("knn/head.safetensors"), b"tampered").unwrap();
    let before = snapshot(&root.join("knn"));
    check(&["knn", "images"], 5, "INVALID_INPUT");
    assert_eq!(snapshot(&root.join("knn")), before);
}

#[allow(dead_code)]
#[path = "support/serve.rs"]
mod serve;

fn image_encoders() -> [scm_core::EncoderSpec; 3] {
    let registry = scm_encoders::builtin_registry().unwrap();
    let dino = scm_encoders::lookup_encoder(&registry, "dinov2-small").unwrap();
    assert_eq!(dino.pooling, scm_core::Pooling::Pooler);
    assert_eq!(
        dino.fingerprint().unwrap(),
        "d848696b6344ec278a7d1309e7cdbcc84c6b0cb6e7791de2596f323c733c5c67"
    );
    let mut cls = dino.clone();
    cls.pooling = scm_core::Pooling::Cls;
    let mut custom = cls.clone();
    custom.name = "hf:example/vision".into();
    custom.model_id = "example/vision".into();
    custom.license = "mit".into();
    custom.gated = true;

    [dino.clone(), cls, custom]
}

fn prepare_cached_images(root: &Path, spec: &scm_core::EncoderSpec, cache_root: &Path) {
    let run = |args: &[&str]| tabular::cli(root, args, 0);
    tabular::copy_dir(
        &tabular::fixture("retrain-inputs/images"),
        &root.join("images"),
    );
    run(&["dataset", "import", "images", "--out", "dataset"]);
    let fingerprint = spec.fingerprint().unwrap();
    let cache_dir = cache_root.join(&fingerprint);
    fs::create_dir_all(&cache_dir).unwrap();
    fs::write(
        cache_dir.join("spec.json"),
        serde_json::to_vec(spec).unwrap(),
    )
    .unwrap();
    let cache = scm_cache::EmbeddingCache::open(cache_root, &fingerprint).unwrap();
    let mut keys = Vec::new();
    let mut csv = (0..spec.dim)
        .map(|i| format!("f{i}"))
        .collect::<Vec<_>>()
        .join(",")
        + ",label\n";
    for (i, class) in ["ash", "oak"].iter().enumerate() {
        let mut vector = vec![0.0_f32; spec.dim as usize];
        vector[i] = 1.0;
        let row = vector
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(",");
        for file in fs::read_dir(root.join("images").join(class)).unwrap() {
            let hash = scm_cache::hash_bytes(&fs::read(file.unwrap().path()).unwrap());
            keys.push((hash, vector.clone()));
            csv.push_str(&format!("{row},{class}\n"));
        }
    }
    let entries: Vec<_> = keys
        .iter()
        .map(|(key, v)| (key.as_str(), v.as_slice()))
        .collect();
    cache
        .put_many(
            &entries,
            &scm_cache::Put {
                backend: "test",
                backend_version: "1",
                created_at: "2026-01-01T00:00:00Z",
                shard_id: None,
            },
        )
        .unwrap();
    fs::write(root.join("key.txt"), &keys[0].0).unwrap();
    fs::create_dir(root.join("evaluation")).unwrap();
    fs::write(root.join("evaluation/data.csv"), csv).unwrap();
}

fn sweep_cached_images(root: &Path, spec: &scm_core::EncoderSpec) {
    prepare_cached_images(root, spec, &root.join("cache"));
    let args = [
        "sweep",
        "dataset",
        "--out=out",
        "--folds=2",
        "--max-trials=1",
    ];
    tabular::cli(root, &args, 0);
}

#[test]
fn evaluate_imported_images_uses_the_model_cache() {
    let scratch = tempfile::tempdir().unwrap();
    let root = scratch.path();
    let spec = &image_encoders()[0];
    sweep_cached_images(root, spec);
    let evaluate = |data: &str, extra: &[&str], status| {
        let mut args = vec!["evaluate", "out/model", data];
        args.extend(extra);
        let result = tabular::cli(root, &args, status);
        result[if status == 0 { "data" } else { "error" }].clone()
    };
    let mut expected = evaluate("evaluation/data.csv", &[], 0);
    assert_eq!(expected["metrics"]["accuracy"], 1.0);
    expected["dataset"] = "dataset".into();
    expected["n_skipped"] = expected["n_rows"].clone();
    assert_eq!(evaluate("dataset", &[], 0), expected);

    fs::rename(root.join("cache"), root.join("custom")).unwrap();
    let explicit = ["--cache", "custom"];
    assert_eq!(evaluate("dataset", &explicit, 0), expected);
    assert_eq!(
        evaluate("dataset", &["--cache=custom", "--latency"], 5)["code"],
        "INVALID_INPUT"
    );

    let fingerprint = spec.fingerprint().unwrap();
    fs::create_dir_all(root.join("cache").join("0".repeat(64))).unwrap();
    let error = evaluate("dataset", &["--cache=cache"], 5);
    assert_eq!(error["code"], "INVALID_INPUT");
    assert!(error["message"].as_str().unwrap().contains(&fingerprint));
    let error = evaluate("dataset", &[], 6);
    assert_eq!(error["code"], "NOT_IMPLEMENTED");
    assert!(error["hint"].as_str().unwrap().contains("scm embed"));

    // One new item makes the same cache incomplete until that item is excluded.
    fs::write(root.join("images/ash/new.png"), b"new image").unwrap();
    tabular::cli(root, &["dataset", "import", "images", "--out=new"], 0);
    let error = evaluate("new", &explicit, 5);
    assert_eq!(error["code"], "INVALID_INPUT");
    let key = scm_cache::hash_bytes(b"new image");
    assert!(error["message"].as_str().unwrap().contains(&key));
    let items = scm_data::dataset::read_items_table(&root.join("new")).unwrap();
    let index = items
        .text_column("content_sha256")
        .unwrap()
        .iter()
        .position(|hash| hash == &key)
        .unwrap();
    fs::write(root.join("new/excluded.txt"), &items.item_ids()[index]).unwrap();
    expected["dataset"] = "new".into();
    assert_eq!(evaluate("new", &explicit, 0), expected);

    let path = root.join("new/dataset.json");
    let mut dataset = json_file(&path);
    dataset["task"]["type"] = "regression".into();
    fs::write(path, dataset.to_string()).unwrap();
    let error = evaluate("new", &explicit, 5);
    assert_eq!(
        error["message"],
        "dataset task regression does not match model task classification"
    );
}

fn sweep_mlp(root: &Path) -> scm_core::ModelManifest {
    let spec = &image_encoders()[0];
    prepare_cached_images(root, spec, &root.join("embeddings"));
    let run = |args: &[&str]| tabular::cli(root, args, 0);
    run(&[
        "dataset",
        "split",
        "dataset",
        "--strategy=stratified",
        "--folds=2",
    ]);
    fs::write(
        root.join("project.json"),
        r#"{"sweep":{"families":["mlp"]}}"#,
    )
    .unwrap();
    scm_sweep::run_dir(root).unwrap();
    let parent = scm_models::verify_artifact(&root.join("model")).unwrap();
    assert_eq!(parent.head.family, "mlp");
    assert_eq!(parent.encoders[0].fingerprint, spec.fingerprint().unwrap());
    parent
}

#[test]
fn mlp_winner_retrains_with_its_encoder_and_scores() {
    let scratch = tempfile::tempdir().unwrap();
    let root = scratch.path();
    let parent = sweep_mlp(root);
    let run = |args: &[&str]| tabular::cli(root, args, 0);
    let result = run(&["retrain", "model", "images", "--out=./refit", "--curve"]);
    assert_eq!(result["data"]["model_dir"], "refit/model");
    assert_eq!(result["data"]["dataset_dir"], "refit/dataset");
    assert_eq!(result["data"]["parent_id"], parent.artifact_id);
    assert!(!result["data"]["curve"].as_array().unwrap().is_empty());
    let model = "refit/model";
    let child = scm_models::verify_artifact(&root.join(model)).unwrap();
    assert_eq!(child.head.family, "mlp");
    assert_eq!(child.head.params, parent.head.params);
    assert_eq!(
        serde_json::json!(child.encoders),
        serde_json::json!(parent.encoders)
    );
    let predictions = run(&[
        "predict",
        "--model",
        model,
        "--cache=embeddings",
        "--keys=key.txt",
    ]);
    assert_eq!(predictions["data"]["rows"][0]["label"], "ash");
    assert_eq!(
        run(&["evaluate", model, "evaluation"])["data"]["metrics"]["accuracy"],
        1.0
    );
}

#[test]
fn mlp_refit_rejects_bad_params_before_training() {
    let scratch = tempfile::tempdir().unwrap();
    let root = scratch.path();
    sweep_mlp(root);
    let path = root.join("model/manifest.json");
    let manifest = json_file(&path);
    for (key, invalid, message) in [
        ("hidden", 0.into(), "mlp hidden must be positive"),
        (
            "hidden_layers",
            0.into(),
            "mlp hidden_layers must be positive",
        ),
        ("epochs", 0.into(), "mlp epochs must be positive"),
        ("lr", (-1).into(), "mlp lr must be finite and positive"),
        ("hidden", "wide".into(), "invalid mlp parameter hidden"),
        (
            "activations",
            serde_json::json!(["relu", "relu"]),
            "mlp activations must be [relu]",
        ),
        (
            "output_link",
            serde_json::json!("identity"),
            "mlp output_link must be softmax for classification",
        ),
        (
            "task",
            serde_json::json!("regression"),
            "mlp task must be classification",
        ),
        (
            "dropout",
            serde_json::json!(0.5),
            "unknown mlp parameter 'dropout'",
        ),
    ] {
        let mut edited = manifest.clone();
        edited["head"]["params"][key] = invalid;
        fs::write(&path, edited.to_string()).unwrap();
        for args in [
            &["retrain", "model", "images"][..],
            &["retrain", "model", "images", "--cache=missing"],
            &["learning-curve", "model", "dataset", "--n=1"],
            &["learning-curve", "model", "dataset", "--n=100"],
        ] {
            let error = &tabular::cli(root, args, 5)["error"];
            assert_eq!(error["code"], "INVALID_INPUT");
            assert!(
                error["message"].as_str().unwrap().starts_with(message),
                "{error}"
            );
        }
        assert!(!root.join("retrain").exists());
    }

    // A valid learning rate can still cause the optimizer to diverge.
    let mut edited = manifest;
    edited["head"]["params"]["lr"] = 1e308.into();
    fs::write(&path, edited.to_string()).unwrap();
    let error = &tabular::cli(root, &["retrain", "model", "images"], 7)["error"];
    assert_eq!(error["code"], "TRAIN_FAILED");
    assert_eq!(error["message"], "non-finite mlp values");
}

#[test]
fn sweep_rejects_matching_cache_without_spec() {
    let scratch = tempfile::tempdir().unwrap();
    let root = scratch.path();
    let cache = root.join("cache");
    let spec = &image_encoders()[0];
    prepare_cached_images(root, spec, &cache);
    fs::remove_file(cache.join(spec.fingerprint().unwrap()).join("spec.json")).unwrap();
    let result = tabular::cli(
        root,
        &[
            "sweep",
            "dataset",
            "--out=out",
            "--max-trials=1",
            "--folds=2",
        ],
        5,
    );
    assert_eq!(result["error"]["code"], "INVALID_INPUT");
    assert_eq!(result["error"]["message"], "missing cache: spec.json");
    assert!(!root.join("out/model").exists());
}

#[test]
fn cached_image_sweep_preserves_pooling_through_inference_and_retrain() {
    for spec in image_encoders() {
        let scratch = tempfile::tempdir().unwrap();
        let root = scratch.path();
        sweep_cached_images(root, &spec);
        let run = |args: &[&str]| tabular::cli(root, args, 0);
        let fingerprint = spec.fingerprint().unwrap();
        let sweep = root.join("out/sweep");
        let trials = json_file(&sweep.join("sweep.json"))["trials_file"]
            .as_str()
            .unwrap()
            .to_owned();
        let trial = json_file(&sweep.join(trials));
        assert_eq!(
            trial["config"]["features"]["encoders"],
            serde_json::json!([{"encoder_id":spec.name, "pooling":spec.pooling}])
        );
        assert_eq!(
            trial["encoder_fingerprints"],
            serde_json::json!([fingerprint])
        );
        let model = "out/model";
        let check_manifest = |dir: &str| {
            let manifest = scm_models::verify_artifact(&root.join(dir)).unwrap();
            assert_eq!(
                serde_json::to_value(manifest.encoders).unwrap(),
                serde_json::json!([{
                    "name": spec.name, "model_id": spec.model_id, "revision": spec.revision, "dim": spec.dim,
                    "pooling": spec.pooling, "license": spec.license, "gated": spec.gated, "fingerprint": fingerprint
                }])
            );
        };
        check_manifest(model);
        let predictions = run(&[
            "predict", "--model", model, "--cache", "cache", "--keys", "key.txt",
        ]);
        assert_eq!(predictions["data"]["rows"][0]["label"], "ash");
        run(&["evaluate", model, "evaluation"]);
        run(&["export", model, "--out", "bundle"]);
        check_manifest("bundle");
        run(&[
            "retrain", model, "images", "--out", "refit", "--cache", "cache",
        ]);
        check_manifest("refit/model");
    }
}

#[test]
fn serves_swept_image_encoders() {
    for spec in image_encoders() {
        let scratch = tempfile::tempdir().unwrap();
        let root = scratch.path();
        sweep_cached_images(root, &spec);
        let server = serve::Server::start(&root.join("out/model"));
        assert_eq!(
            server.request("GET", "/model/info", "").1["encoders"],
            serde_json::json!([spec.name])
        );
    }
}
