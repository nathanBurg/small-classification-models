use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Command;

const ATOL: f64 = 1e-5;

#[test]
fn golden_fixtures_match_python_within_plan_tolerance() {
    for dir in fixtures() {
        let expected = read_json(&dir.join("expected.json"));
        if expected["task"] == "similarity" {
            continue;
        }
        let npy = temp_file(&format!("{}.npy", name(&dir)));
        write_f32_npy(&npy, &matrix(&expected["inputs"]));
        assert_rows(&name(&dir), &expected, &data(&dir, &npy));
    }
}

#[test]
fn boosting_heads_match_python_within_plan_tolerance() {
    for dir in boosting_dirs() {
        let expected = read_json(&dir.join("expected.json"));
        let model = name(&dir);
        let npy = temp_file(&format!("{model}.npy"));
        write_f32_npy(&npy, &matrix(&expected["inputs"]));
        let got = data(&dir, &npy);
        assert_rows(&model, &expected, &got);
        if expected["task"] != "classification" {
            continue;
        }
        let classes: Vec<_> = read_json(&dir.join("manifest.json"))["head"]["params"]["classes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_str().unwrap().to_string())
            .collect();
        let keys: Vec<_> = got["rows"][0]["probabilities"]
            .as_object()
            .unwrap()
            .keys()
            .cloned()
            .collect();
        assert_eq!(keys, classes, "{model}");
    }
}

#[test]
fn fusion_heads_match_python_within_plan_tolerance() {
    for dir in fusion_dirs() {
        let expected = read_json(&dir.join("expected.json"));
        let model = name(&dir);
        let npy = temp_file(&format!("{model}.npy"));
        write_f32_npy(&npy, &matrix(&expected["inputs"]));
        assert_rows(&model, &expected, &data(&dir, &npy));
    }
}

#[test]
fn unsupported_fusion_manifest_exits_not_implemented() {
    let dir = patched("fusion-shell", |manifest| {
        manifest["features"] = serde_json::json!({"fusion": "concat"});
    });
    let (code, err, _) = fail(&dir, &logreg_inputs("fusion-shell.npy").1, &[]);
    check(code, &err, 6, "NOT_IMPLEMENTED", "not servable");
}

#[test]
fn rejects_bad_lightgbm_version_objective_and_tree() {
    let src = boosting_dirs()
        .into_iter()
        .find(|path| path.ends_with("lightgbm"))
        .unwrap();
    let npy = temp_file("lgb-bad.npy");
    write_f32_npy(
        &npy,
        &matrix(&read_json(&src.join("expected.json"))["inputs"]),
    );

    let version = copy_model(&src, "lgb-version");
    patch_head(&version, |bytes| {
        let needle = br#""layout_version":"1""#;
        let pos = bytes
            .windows(needle.len())
            .position(|window| window == needle)
            .unwrap();
        bytes[pos + needle.len() - 2] = b'2';
    });
    let (code, err, _) = fail(&version, &npy, &[]);
    check(code, &err, 5, "INVALID_INPUT", "layout_version");

    let objective = copy_model(&src, "lgb-objective");
    let mut manifest = read_json(&objective.join("manifest.json"));
    manifest["head"]["params"]["objective"] = Value::from("poisson");
    std::fs::write(objective.join("manifest.json"), manifest.to_string()).unwrap();
    let (code, err, _) = fail(&objective, &npy, &[]);
    check(
        code,
        &err,
        5,
        "INVALID_INPUT",
        "unsupported lightgbm objective",
    );

    let corrupt = copy_model(&src, "lgb-corrupt");
    patch_head(&corrupt, |bytes| {
        let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        let header: Value = serde_json::from_slice(&bytes[8..8 + header_len]).unwrap();
        for name in ["left", "right"] {
            let start = header[name]["data_offsets"][0].as_u64().unwrap() as usize;
            let at = 8 + header_len + start;
            bytes[at..at + 4].copy_from_slice(&i32::MAX.to_le_bytes());
        }
    });
    let (code, err, _) = fail(&corrupt, &npy, &[]);
    check(code, &err, 5, "INVALID_INPUT", "tree child is out of range");
}

#[test]
fn json_probabilities_follow_python() {
    let classes = ["class-00", "class-01", "class-02"];
    for (model, atol) in [("mlp", ATOL), ("rf", ATOL), ("svc_proba", 1e-9)] {
        let dir = fixture(model);
        let expected = read_json(&dir.join("expected.json"));
        let npy = temp_file(&format!("{model}-proba.npy"));
        write_f32_npy(&npy, &matrix(&expected["inputs"]));
        let rows = data(&dir, &npy)["rows"].as_array().unwrap().clone();
        let want = expected["probabilities"].as_array().unwrap();
        assert_eq!(rows.len(), want.len(), "{model}");
        for (row, want_row) in rows.iter().zip(want) {
            let got = row["probabilities"].as_object().unwrap();
            let keys: Vec<_> = got.keys().cloned().collect();
            assert_eq!(keys, classes, "{model}");
            for (class, want_p) in classes.iter().zip(want_row.as_array().unwrap()) {
                let delta = (got[*class].as_f64().unwrap() - want_p.as_f64().unwrap()).abs();
                assert!(delta <= atol, "{model} {class} {delta}");
            }
        }
    }
    for model in ["svc", "mlp_reg"] {
        let dir = fixture(model);
        let expected = read_json(&dir.join("expected.json"));
        let npy = temp_file(&format!("{model}-noproba.npy"));
        write_f32_npy(&npy, &matrix(&expected["inputs"]));
        let rows = data(&dir, &npy)["rows"].as_array().unwrap().clone();
        assert!(
            rows.iter().all(|row| row.get("probabilities").is_none()),
            "{model}"
        );
    }
}

#[test]
fn safetensors_embeddings_match_logreg() {
    let dir = fixture("logreg");
    let expected = read_json(&dir.join("expected.json"));
    let path = temp_file("logreg.safetensors");
    write_f32_safetensors(&path, &matrix(&expected["inputs"]));
    assert_rows("logreg", &expected, &data(&dir, &path));
}

#[test]
fn output_file_matches_stdout() {
    let (dir, npy) = logreg_inputs("out.npy");
    let out = temp_file("preds.json");
    let (code, stdout, _) = predict(&dir, &npy, &["--output", &out.display().to_string()]);
    assert_eq!(code, 0);
    assert_eq!(std::fs::read_to_string(&out).unwrap(), stdout);
    assert!(stdout.contains("\"success\": true"));
}

#[test]
fn refuses_xgboost_on_a_linear_head() {
    let dir = patched("family", |m| m["head"]["family"] = Value::from("xgboost"));
    let (code, err, _) = fail(&dir, &logreg_inputs("family.npy").1, &[]);
    check(code, &err, 5, "INVALID_INPUT", "unknown family xgboost");
}

#[test]
fn rejects_pair_and_fusion_manifests() {
    let npy = logreg_inputs("refuse.npy").1;
    let cases = [
        ("pair", "binding mismatch"),
        ("marker", "binding mismatch"),
        ("multi", "binding mismatch"),
        ("lightgbm", "does not match manifest layout"),
    ];
    for (name, message) in cases {
        let dir = patched(name, |m| edit_manifest(m, name));
        let (code, err, _) = fail(&dir, &npy, &[]);
        check(code, &err, 5, "INVALID_INPUT", message);
    }
}

fn edit_manifest(manifest: &mut Value, name: &str) {
    match name {
        "pair" => {
            manifest["task"]["left_column"] = Value::from("left");
            manifest["task"]["right_column"] = Value::from("right");
            let op = serde_json::json!({"op": "pair_abs_diff_product_cosine"});
            manifest["features"].as_array_mut().unwrap().push(op);
        }
        "marker" => {
            let op = serde_json::json!({"op": "pair_abs_diff_product_cosine"});
            manifest["features"].as_array_mut().unwrap().push(op);
        }
        "multi" => {
            let extra = manifest["encoders"][0].clone();
            manifest["encoders"].as_array_mut().unwrap().push(extra);
        }
        "lightgbm" => {
            manifest["head"]["family"] = Value::from("lightgbm");
            manifest["head"]["layout"] = Value::from("lightgbm");
        }
        _ => unreachable!(),
    }
}

#[test]
fn rejects_digest_mismatch() {
    let dir = patched("sha", |m| m["head"]["sha256"] = Value::from("0".repeat(64)));
    let (code, err, _) = fail(&dir, &logreg_inputs("sha.npy").1, &[]);
    check(code, &err, 5, "INVALID_INPUT", "head.safetensors");
}

#[test]
fn rejects_shape_mismatch() {
    let (dir, _) = logreg_inputs("unused.npy");
    let mut inputs = matrix(&read_json(&dir.join("expected.json"))["inputs"]);
    for row in &mut inputs {
        row.push(0.0);
    }
    let npy = temp_file("wide.npy");
    write_f32_npy(&npy, &inputs);
    let (code, err, _) = fail(&dir, &npy, &[]);
    check(code, &err, 5, "INVALID_INPUT", "dim");
}

#[cfg(unix)]
#[test]
fn rejects_symlinked_head() {
    let dir = stage("symlink");
    let head = dir.join("head.safetensors");
    let real = dir.join("head.safetensors.real");
    std::fs::rename(&head, &real).unwrap();
    std::os::unix::fs::symlink(&real, &head).unwrap();
    let (code, err, _) = fail(&dir, &logreg_inputs("symlink.npy").1, &[]);
    check(code, &err, 5, "INVALID_INPUT", "symlink");
}

#[test]
fn run_and_sweep_directories_match_the_explicit_model_path() {
    let tmp = tempfile::tempdir().unwrap();
    let run = tmp.path().join("run");
    std::fs::create_dir_all(run.join("sweep")).unwrap();
    std::fs::write(run.join("sweep/sweep.json"), "{}").unwrap();
    let (fixture, inputs) = logreg_inputs("nested.npy");
    let model = copy_model(&fixture, "nested");
    std::fs::rename(model, run.join("model")).unwrap();

    let predict = |model: &str| {
        let out = Command::new(env!("CARGO_BIN_EXE_scm"))
            .current_dir(tmp.path())
            .args(["--json", "predict", "--model", model, "--embeddings"])
            .arg(&inputs)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stdout)
        );
        serde_json::from_slice::<Value>(&out.stdout).unwrap()
    };
    for name in ["model", "model-stub"] {
        let direct = Path::new("run").join(name);
        let expected = predict(direct.to_str().unwrap());
        assert_eq!(expected["data"]["model_dir"], direct.to_str().unwrap());
        assert_eq!(predict("run"), expected);
        assert_eq!(predict("run/sweep"), expected);
        if name == "model" {
            std::fs::rename(run.join(name), run.join("model-stub")).unwrap();
        }
    }
}

#[test]
fn existing_model_directory_without_manifest_is_invalid_input() {
    let dir = copy_model(&fixture("logreg"), "missing-manifest");
    std::fs::remove_file(dir.join("manifest.json")).unwrap();
    let (code, err, _) = fail(&dir, &logreg_inputs("missing-manifest.npy").1, &[]);
    check(code, &err, 5, "INVALID_INPUT", "missing manifest.json");
    assert_eq!(err["message"], "missing manifest.json");
}

#[test]
fn rejects_missing_model() {
    let dir = std::env::temp_dir().join(format!("scm-predict-missing-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let (code, err, stdout) = fail_args(&[
        "--json",
        "predict",
        "--model",
        &dir.display().to_string(),
        "--embeddings",
        "missing.npy",
    ]);
    check(code, &err, 4, "NOT_FOUND", "Model not found");
    assert_eq!(
        err["message"],
        format!("Model not found: {}", dir.display())
    );
    assert_eq!(err["hint"], "Pass a directory that contains manifest.json");
    assert!(!stdout.contains("\"success\": true"));
}

#[test]
fn rejects_a_file_as_the_model_directory() {
    let file = tempfile::NamedTempFile::new().unwrap();
    let (code, err, _) = fail(file.path(), Path::new("missing.npy"), &[]);
    check(code, &err, 5, "INVALID_INPUT", "Model is not a directory");
    assert_eq!(
        err["message"],
        format!("Model is not a directory: {}", file.path().display())
    );
    assert_eq!(err["hint"], "Pass a directory that contains manifest.json");
}

#[cfg(unix)]
#[test]
fn restores_a_dead_writers_backup() {
    let (fixture, npy) = logreg_inputs("dead-writer.npy");
    let dir = copy_model(&fixture, "dead-writer");
    let mut writer = Command::new("true").spawn().unwrap();
    let pid = writer.id();
    assert!(writer.wait().unwrap().success());
    let ns = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let name = name(&dir);
    let backup = dir.with_file_name(format!(".{name}.{pid}.{ns}.bak"));
    let staging = dir.with_file_name(format!(".{name}.{pid}.{ns}.tmp"));
    std::fs::rename(&dir, &backup).unwrap();
    std::fs::create_dir(&staging).unwrap();

    data(&dir, &npy);
    assert!(dir.is_dir());
    assert!(!backup.exists());
    assert!(!staging.exists());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn rejects_missing_model_with_a_live_writers_backup() {
    let (fixture, npy) = logreg_inputs("live-writer.npy");
    let dir = copy_model(&fixture, "live-writer");
    let name = name(&dir);
    let pid = std::process::id();
    let backup = dir.with_file_name(format!(".{name}.{pid}.1.bak"));
    std::fs::rename(&dir, &backup).unwrap();

    let (code, err, _) = fail(&dir, &npy, &[]);
    check(code, &err, 4, "NOT_FOUND", "Model not found");
    assert_eq!(err["hint"], "Pass a directory that contains manifest.json");
    assert!(!dir.exists());
    assert!(backup.is_dir());
    std::fs::remove_dir_all(&backup).unwrap();
}

#[test]
fn cache_requires_keys_or_items() {
    let dir = fixture("logreg");
    let (code, err, stdout) = fail_args(&[
        "--json",
        "predict",
        "--model",
        &dir.display().to_string(),
        "--cache",
        "sha256:abc",
    ]);
    check(code, &err, 5, "INVALID_INPUT", "pass --keys or input items");
    assert!(!stdout.contains("\"success\": true"));
}

#[test]
fn plain_error_uses_the_cli_convention() {
    let dir = fixture("logreg");
    let (code, stdout, stderr) = scm(&[
        "predict",
        "--model",
        &dir.display().to_string(),
        "--cache",
        "missing",
    ]);
    assert_eq!(code, 5);
    assert!(
        stderr.starts_with("scm: pass --keys or input items"),
        "{stderr}"
    );
    assert!(stdout.is_empty());
}

#[test]
fn cache_scores_only_the_requested_dataset() {
    let dir = fixture("logreg");
    let expected = read_json(&dir.join("expected.json"));
    let manifest = read_json(&dir.join("manifest.json"));
    let fp = manifest["encoders"][0]["fingerprint"].as_str().unwrap();
    let rows = matrix(&expected["inputs"]);
    let labels = expected["labels"].as_array().unwrap();
    let keys = ["11", "22", "33"].map(|byte| byte.repeat(32));
    let root = std::env::temp_dir().join(format!("scm-predict-cache-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    write_cached(
        &root,
        fp,
        "part-01KF0RDQG0248H248H248H248H.safetensors",
        &[(&keys[0], &rows[0]), (&keys[1], &rows[1])],
    );
    write_cached(
        &root,
        fp,
        "part-01KF0RDQG0248H248H248H248J.safetensors",
        &[(&keys[2], &rows[2])],
    );
    let file = temp_file("requested.keys");
    std::fs::write(&file, format!("{}\n{}\n", keys[1], keys[0])).unwrap();
    let (code, stdout, stderr) = scm(&[
        "--json",
        "predict",
        "--model",
        &dir.display().to_string(),
        "--cache",
        &root.display().to_string(),
        "--keys",
        &file.display().to_string(),
    ]);
    assert_eq!(code, 0, "{stdout}{stderr}");
    let data = serde_json::from_str::<Value>(&stdout).unwrap()["data"].clone();
    let got = data["rows"].as_array().unwrap();
    assert_eq!(got.len(), 2, "{got:?}");
    assert_eq!(got[0]["content_sha256"], keys[1]);
    assert_eq!(got[0]["input"], keys[1]);
    assert_eq!(got[0]["label"], labels[1]);
    assert_eq!(got[1]["content_sha256"], keys[0]);
    assert_eq!(got[1]["label"], labels[0]);
    assert!(got.iter().all(|row| row["label"] != labels[2]));
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn cache_partial_miss_lists_every_missing_key() {
    let dir = fixture("logreg");
    let expected = read_json(&dir.join("expected.json"));
    let manifest = read_json(&dir.join("manifest.json"));
    let fp = manifest["encoders"][0]["fingerprint"].as_str().unwrap();
    let row = matrix(&expected["inputs"]).remove(0);
    let present = "11".repeat(32);
    let missing = ["ee".repeat(32), "ff".repeat(32)];
    let root = std::env::temp_dir().join(format!("scm-predict-miss-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    write_cached(
        &root,
        fp,
        "part-01KF0RDQG0248H248H248H248H.safetensors",
        &[(&present, &row)],
    );
    let file = temp_file("partial.keys");
    std::fs::write(
        &file,
        format!("{present}\n{}\n{}\n", missing[0], missing[1]),
    )
    .unwrap();
    let (code, stdout, stderr) = scm(&[
        "predict",
        "--model",
        &dir.display().to_string(),
        "--cache",
        &root.display().to_string(),
        "--keys",
        &file.display().to_string(),
    ]);
    assert_eq!(code, 5, "{stdout}{stderr}");
    assert!(stdout.is_empty(), "{stdout}");
    assert_eq!(
        stderr,
        format!("scm: cache miss\n{}\n{}\n", missing[0], missing[1])
    );
    assert!(!stderr.contains(&present));
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn cache_hashes_inputs_like_python() {
    let manifest = read_json(&fixture("logreg").join("manifest.json"));
    let fp = manifest["encoders"][0]["fingerprint"]
        .as_str()
        .unwrap()
        .to_string();
    let row = matrix(&read_json(&fixture("logreg").join("expected.json"))["inputs"]).remove(0);
    let text = "47c57b2972ef4f762316b17a9f5d3e65935db17143671fef06cfe581eaca5f91";
    let tabular = "47090f6bfeedc0157940c9867b028d684a99556c8cb151c7999a1ee3e29b173d";
    let image = "40aff2e9d2d8922e47afd4648e6967497158785fbd1da870e7110266bf944880";
    let root = std::env::temp_dir().join(format!("scm-predict-pyhash-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    write_cached(
        &root,
        &fp,
        "part-01KF0RDQG0248H248H248H248H.safetensors",
        &[(text, &row), (tabular, &row), (image, &row)],
    );
    let given = "e\u{301} café";
    let nfc = "é café";
    let nfd = "e\u{301} cafe\u{301}";
    let model = patched("hash-text", |manifest| {
        manifest["inference"]["input_modality"] = Value::from("text");
    });
    let rows = cache_predict(&model, &root, &[given, nfc, nfd]);
    assert!(rows.iter().all(|row| row["content_sha256"] == text));
    assert_eq!(rows[0]["input"], given);
    assert_eq!(rows[1]["input"], nfc);
    assert_eq!(rows[2]["input"], nfd);

    let object = r#"{"b":1.0,"a":[1e21,0.1],"é":"x"}"#;
    let model = patched("hash-tabular", |manifest| {
        manifest["inference"]["input_modality"] = Value::from("tabular");
    });
    let rows = cache_predict(&model, &root, &[object]);
    assert_eq!(rows[0]["content_sha256"], tabular);
    assert_eq!(rows[0]["input"], object);

    let picture = temp_file("bytes-0-255.bin");
    std::fs::write(&picture, (0u8..=255).collect::<Vec<_>>()).unwrap();
    let model = patched("hash-image", |manifest| {
        manifest["inference"]["input_modality"] = Value::from("image");
    });
    let path = picture.display().to_string();
    let rows = cache_predict(&model, &root, &[&path]);
    assert_eq!(rows[0]["content_sha256"], image);
    assert_eq!(rows[0]["input"], path);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn quality_scoring_matches_regression_rows() {
    let dir = fixture("ridge_reg");
    let npy = temp_file("quality.npy");
    write_f32_npy(
        &npy,
        &matrix(&read_json(&dir.join("expected.json"))["inputs"]),
    );
    let quality = stage_from("ridge_reg", "quality");
    let mut manifest = read_json(&quality.join("manifest.json"));
    manifest["task"]["type"] = Value::from("quality_scoring");
    std::fs::write(quality.join("manifest.json"), manifest.to_string()).unwrap();
    drop_binding(&quality);
    let want = data(&dir, &npy)["rows"].as_array().unwrap().clone();
    let got = data(&quality, &npy)["rows"].as_array().unwrap().clone();
    assert_eq!(got.len(), want.len());
    for (row, expected) in got.iter().zip(&want) {
        assert_eq!(row["label"], expected["label"]);
        assert!(row.get("scores").is_none() && row.get("value").is_none());
        assert!(row.get("probabilities").is_none());
    }
}

#[test]
fn output_refuses_an_existing_file() {
    let (dir, npy) = logreg_inputs("keep.npy");
    let out = temp_file("keep.txt");
    std::fs::write(&out, "keep").unwrap();
    let (code, err, stdout) = fail(&dir, &npy, &["--output", &out.display().to_string()]);
    check(code, &err, 5, "INVALID_INPUT", "already exists");
    assert_eq!(err["hint"], "use a new --out");
    assert_eq!(std::fs::read_to_string(&out).unwrap(), "keep");
    assert!(!stdout.contains("\"success\": true"));
}

#[cfg(unix)]
#[test]
fn output_does_not_follow_a_symlink() {
    let (dir, npy) = logreg_inputs("link.npy");
    let victim = temp_file("victim.txt");
    std::fs::write(&victim, "safe").unwrap();
    let link = temp_file("link.json");
    let _ = std::fs::remove_file(&link);
    std::os::unix::fs::symlink(&victim, &link).unwrap();
    let (code, err, stdout) = fail(&dir, &npy, &["--output", &link.display().to_string()]);
    check(code, &err, 5, "INVALID_INPUT", "already exists");
    assert_eq!(std::fs::read_to_string(&victim).unwrap(), "safe");
    assert!(!stdout.contains("\"success\": true"));
}

#[test]
fn output_write_failure_prints_no_success() {
    let (dir, npy) = logreg_inputs("missing-parent.npy");
    let out = temp_file("missing-parent").join("out.json");
    let (code, err, stdout) = fail(&dir, &npy, &["--output", &out.display().to_string()]);
    check(code, &err, 5, "INVALID_INPUT", "could not write");
    assert!(!stdout.contains("\"success\": true"));
}

#[test]
fn rejects_overflowing_npy_shape() {
    let dir = fixture("logreg");
    let npy = temp_file("huge.npy");
    write_npy_header(&npy, "(4611686018427387904, 4)", "<f4");
    let (code, err, _) = fail(&dir, &npy, &[]);
    check(code, &err, 5, "INVALID_INPUT", "too large");
}

#[test]
fn rejects_structured_and_reversed_npy_headers() {
    let npy = temp_file("struct.npy");
    let prefix =
        "{'descr': [('shape', '<f4'), ('b', '<f4')], 'fortran_order': False, 'shape': (3, 8), }";
    write_npy_file(&npy, prefix, &[0u8; 3 * 8 * 8]);
    let bytes = std::fs::read(&npy).unwrap();
    let hlen = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
    assert!(bytes.starts_with(b"\x93NUMPY\x01\x00"));
    assert_eq!(&bytes[10..10 + prefix.len()], prefix.as_bytes());
    assert_eq!((10 + hlen) % 64, 0);
    assert_eq!(bytes[10 + hlen - 1], b'\n');
    assert_eq!(&bytes[10 + hlen..], &[0u8; 3 * 8 * 8]);
    let (code, err, stdout) = fail(&fixture("logreg"), &npy, &[]);
    check(code, &err, 5, "INVALID_INPUT", "structured");
    assert!(stdout.contains("\"success\": false"));
    let rev = temp_file("rev.npy");
    write_npy_header(&rev, ")1, 8(", "<f4");
    let (code, err, stdout) = fail(&fixture("logreg"), &rev, &[]);
    check(code, &err, 5, "INVALID_INPUT", "tuple");
    assert!(stdout.contains("\"success\": false"));
}

#[test]
fn rejects_fitted_encoder_state() {
    let dir = patched("state", |m| {
        m["encoders"][0]["state"] = serde_json::json!({"format": "scm-tabular-ops", "schema_version": 1, "files": {"ops": "ops.json"}});
    });
    let (code, err, _) = fail(&dir, &logreg_inputs("state.npy").1, &[]);
    check(code, &err, 6, "NOT_IMPLEMENTED", "fitted encoder state");
}

#[test]
fn score_task_json_matches_python() {
    for model in ["anomaly", "reranking", "relevance"] {
        let dir = fixture(model);
        let expected = read_json(&dir.join("expected.json"));
        let npy = temp_file(&format!("{model}-score.npy"));
        write_f32_npy(&npy, &matrix(&expected["inputs"]));
        let data = data(&dir, &npy);
        let rows = data["rows"].as_array().unwrap();
        let labels = expected["labels"].as_array().unwrap();
        assert_eq!(rows.len(), labels.len(), "{model}");
        for (row, want) in rows.iter().zip(labels) {
            let keys: Vec<_> = row.as_object().unwrap().keys().cloned().collect();
            assert_eq!(keys, ["input", "label"], "{model}");
            assert!(row.get("probabilities").is_none(), "{model}");
            assert!(
                row.get("scores").is_none() && row.get("value").is_none(),
                "{model}"
            );
            let got = row["label"].as_str().unwrap().parse::<f64>().unwrap();
            assert!((got - want.as_f64().unwrap()).abs() <= ATOL, "{model}");
        }
    }
}

#[test]
fn pair_json_matches_python() {
    let dir = fixture("similarity");
    let expected = read_json(&dir.join("expected.json"));
    let left = temp_file("similarity-left.npy");
    let right = temp_file("similarity-right.npy");
    write_f32_npy(&left, &matrix(&expected["left"]));
    write_f32_npy(&right, &matrix(&expected["right"]));
    let (code, stdout, stderr) = predict_pair(&dir, &left, &right);
    assert_eq!(code, 0, "{stdout}{stderr}");
    let data = serde_json::from_str::<Value>(&stdout).unwrap()["data"].clone();
    let rows = data["rows"].as_array().unwrap();
    let labels = expected["labels"].as_array().unwrap();
    assert_eq!(rows.len(), labels.len());
    let joined = format!("{} :: {}", left.display(), right.display());
    for (row, want) in rows.iter().zip(labels) {
        let keys: Vec<_> = row.as_object().unwrap().keys().cloned().collect();
        assert_eq!(keys, ["input", "label"]);
        assert_eq!(row["input"], joined);
        let got = row["label"].as_str().unwrap().parse::<f64>().unwrap();
        assert!((got - want.as_f64().unwrap()).abs() <= ATOL);
    }
}

#[test]
fn refuses_single_input_on_a_pair_model() {
    let dir = fixture("similarity");
    let expected = read_json(&dir.join("expected.json"));
    let npy = temp_file("similarity-one.npy");
    write_f32_npy(&npy, &matrix(&expected["left"]));
    let (code, err, _) = fail(&dir, &npy, &[]);
    check(code, &err, 5, "INVALID_INPUT", "pair model");
    assert!(err["hint"].as_str().unwrap().contains("--left"));
}

#[test]
fn refuses_pair_flags_on_a_single_model() {
    let (dir, npy) = logreg_inputs("pair-flag.npy");
    let (code, stdout, stderr) = predict_pair(&dir, &npy, &npy);
    let (_, err, _) = parsed_error(code, stdout, stderr);
    check(code, &err, 5, "INVALID_INPUT", "no pair feature op");
}

#[test]
fn refuses_mismatched_pair_shapes() {
    let dir = fixture("similarity");
    let expected = read_json(&dir.join("expected.json"));
    let left = matrix(&expected["left"]);
    let mut short = left.clone();
    short.pop();
    let mut wide = left.clone();
    for row in &mut wide {
        row.push(0.0);
    }
    let left_path = temp_file("pair-left.npy");
    let short_path = temp_file("pair-short.npy");
    let wide_path = temp_file("pair-wide.npy");
    write_f32_npy(&left_path, &left);
    write_f32_npy(&short_path, &short);
    write_f32_npy(&wide_path, &wide);
    let (code, stdout, stderr) = predict_pair(&dir, &left_path, &short_path);
    let (_, err, _) = parsed_error(code, stdout, stderr);
    check(code, &err, 5, "INVALID_INPUT", "row counts");
    let (code, stdout, stderr) = predict_pair(&dir, &left_path, &wide_path);
    let (_, err, _) = parsed_error(code, stdout, stderr);
    check(code, &err, 5, "INVALID_INPUT", "widths");
}

#[test]
fn refuses_f32_pair_that_overflows_the_feature_matrix() {
    let dir = fixture("similarity");
    let row = vec![2.0e19_f32; 4];
    let left = temp_file("overflow-left.npy");
    let right = temp_file("overflow-right.npy");
    write_f32_npy(&left, &[row.clone()]);
    write_f32_npy(&right, &[row]);
    let (code, stdout, stderr) = predict_pair(&dir, &left, &right);
    let (_, err, _) = parsed_error(code, stdout, stderr);
    check(
        code,
        &err,
        5,
        "INVALID_INPUT",
        "feature matrix contains NaN or infinity",
    );
}

fn assert_rows(name: &str, expected: &Value, data: &Value) {
    assert_eq!(data["command"], "predict", "{name}");
    assert_eq!(data["integrity"], "current", "{name}");
    assert!(data["model_dir"].as_str().unwrap().contains(name), "{name}");
    let rows = data["rows"].as_array().unwrap();
    let scores = expected["scores"].as_array().unwrap();
    let labels = expected["labels"].as_array().unwrap();
    assert_eq!(rows.len(), scores.len(), "{name}");
    let pointwise = matches!(
        expected["task"].as_str(),
        Some(
            "anomaly_detection"
                | "reranking"
                | "relevance_scoring"
                | "similarity"
                | "quality_scoring"
        )
    );
    for (i, row) in rows.iter().enumerate() {
        assert!(row["input"].as_str().unwrap().contains(name), "{name}");
        if pointwise {
            let label = row["label"].as_str().unwrap().parse::<f64>().unwrap();
            assert!(
                (label - labels[i].as_f64().unwrap()).abs() <= ATOL,
                "{name}"
            );
            assert!(row.get("probabilities").is_none(), "{name}");
            continue;
        }
        assert!(max_abs(&row["scores"], &scores[i]) <= ATOL, "{name}");
        if expected["task"] == "classification" {
            assert_eq!(row["label"], labels[i], "{name}");
            continue;
        }
        let value = row["value"].as_f64().unwrap();
        let label = row["label"].as_str().unwrap().parse::<f64>().unwrap();
        let delta = (value - labels[i].as_f64().unwrap()).abs();
        assert!(delta <= ATOL, "{name}");
        assert!((label - value).abs() <= ATOL, "{name}");
    }
    let classes = ["class-00", "class-01", "class-02"];
    let want = expected["probabilities"].as_array();
    for (row, want) in rows.iter().zip(want.into_iter().flatten()) {
        for (class, want_p) in classes.iter().zip(want.as_array().unwrap()) {
            let got = row["probabilities"][class].as_f64().unwrap();
            assert!((got - want_p.as_f64().unwrap()).abs() <= ATOL, "{name}");
        }
    }
    if want.is_none() && expected["task"] == "classification" {
        assert!(rows.iter().all(|row| row.get("probabilities").is_none()));
    }
}

fn check(code: i32, err: &Value, want: i32, name: &str, message: &str) {
    assert_eq!(code, want, "{err}");
    assert_eq!(err["code"], name);
    assert!(err["message"].as_str().unwrap().contains(message), "{err}");
}

fn data(model: &Path, embeddings: &Path) -> Value {
    let (code, stdout, stderr) = predict(model, embeddings, &[]);
    assert_eq!(code, 0, "{stdout}{stderr}");
    let envelope: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(envelope["success"], true);
    envelope["data"].clone()
}

fn fail(model: &Path, embeddings: &Path, extra: &[&str]) -> (i32, Value, String) {
    let (code, stdout, stderr) = predict(model, embeddings, extra);
    parsed_error(code, stdout, stderr)
}

fn predict_pair(model: &Path, left: &Path, right: &Path) -> (i32, String, String) {
    let model = model.display().to_string();
    let left = left.display().to_string();
    let right = right.display().to_string();
    scm(&[
        "--json",
        "predict",
        "--model",
        model.as_str(),
        "--left",
        left.as_str(),
        "--right",
        right.as_str(),
    ])
}

fn predict(model: &Path, embeddings: &Path, extra: &[&str]) -> (i32, String, String) {
    let model = model.display().to_string();
    let embeddings = embeddings.display().to_string();
    let mut args = vec!["--json", "predict", "--model"];
    args.push(model.as_str());
    args.push("--embeddings");
    args.push(embeddings.as_str());
    args.extend_from_slice(extra);
    scm(&args)
}

fn fail_args(args: &[&str]) -> (i32, Value, String) {
    let (code, stdout, stderr) = scm(args);
    parsed_error(code, stdout, stderr)
}

fn parsed_error(code: i32, stdout: String, stderr: String) -> (i32, Value, String) {
    let parsed = serde_json::from_str(&stdout);
    let envelope: Value = parsed.unwrap_or_else(|err| panic!("{err}: {stdout}{stderr}"));
    assert_eq!(envelope["success"], false, "{stdout}");
    (code, envelope["error"].clone(), stdout)
}

fn cache_predict(model: &Path, root: &Path, items: &[&str]) -> Vec<Value> {
    let model = model.display().to_string();
    let root = root.display().to_string();
    let mut args = vec![
        "--json",
        "predict",
        "--model",
        model.as_str(),
        "--cache",
        root.as_str(),
    ];
    args.extend(items);
    let (code, stdout, stderr) = scm(&args);
    assert_eq!(code, 0, "{stdout}{stderr}");
    serde_json::from_str::<Value>(&stdout).unwrap()["data"]["rows"]
        .as_array()
        .unwrap()
        .clone()
}

fn scm(args: &[&str]) -> (i32, String, String) {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_scm"));
    let output = cmd.args(args).output().unwrap();
    let code = output.status.code().unwrap_or(101);
    let stdout = String::from_utf8(output.stdout).unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    (code, stdout, stderr)
}

fn logreg_inputs(name: &str) -> (PathBuf, PathBuf) {
    let dir = fixture("logreg");
    let npy = temp_file(name);
    let inputs = read_json(&dir.join("expected.json"));
    write_f32_npy(&npy, &matrix(&inputs["inputs"]));
    (dir, npy)
}

fn patched(name: &str, edit: impl FnOnce(&mut Value)) -> PathBuf {
    let dir = stage(name);
    let mut manifest = read_json(&dir.join("manifest.json"));
    edit(&mut manifest);
    std::fs::write(dir.join("manifest.json"), manifest.to_string()).unwrap();
    dir
}

fn fusion_dirs() -> Vec<PathBuf> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../scm-models/tests/fusion");
    let mut dirs: Vec<_> = std::fs::read_dir(root)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.join("expected.json").is_file())
        .collect();
    dirs.sort();
    assert_eq!(dirs.len(), 2, "run crates/scm-models/tests/fusion_gen.py");
    dirs
}

fn boosting_dirs() -> Vec<PathBuf> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../scm-models/tests/boosting");
    let mut dirs: Vec<_> = std::fs::read_dir(root)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect();
    dirs.retain(|path| path.join("expected.json").is_file());
    dirs.sort();
    assert_eq!(dirs.len(), 3);
    dirs
}

fn copy_model(src: &Path, name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("scm-predict-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for file in ["manifest.json", "features.safetensors", "head.safetensors"] {
        std::fs::copy(src.join(file), dir.join(file)).unwrap();
    }
    dir
}

fn patch_head(dir: &Path, edit: impl FnOnce(&mut [u8])) {
    let path = dir.join("head.safetensors");
    let mut bytes = std::fs::read(&path).unwrap();
    edit(&mut bytes);
    std::fs::write(&path, &bytes).unwrap();
    let mut manifest = read_json(&dir.join("manifest.json"));
    manifest["head"]["sha256"] = Value::from(scm_core::content_hash_bytes(&bytes));
    std::fs::write(dir.join("manifest.json"), manifest.to_string()).unwrap();
}

fn fixtures() -> Vec<PathBuf> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = root.join("../scm-models/tests/fixtures");
    let read = std::fs::read_dir(root).unwrap();
    let mut dirs: Vec<_> = read.map(|e| e.unwrap().path()).collect();
    dirs.retain(|p| p.join("expected.json").is_file());
    dirs.sort();
    assert_eq!(dirs.len(), 18);
    dirs
}

fn fixture(name: &str) -> PathBuf {
    fixtures()
        .into_iter()
        .find(|dir| dir.file_name().unwrap() == name)
        .unwrap()
}

fn name(dir: &Path) -> String {
    dir.file_name().unwrap().to_str().unwrap().to_string()
}

fn stage(name: &str) -> PathBuf {
    stage_from("logreg", name)
}

fn stage_from(source: &str, name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("scm-predict-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for file in ["manifest.json", "features.safetensors", "head.safetensors"] {
        std::fs::copy(fixture(source).join(file), dir.join(file)).unwrap();
    }
    dir
}

fn write_cached(root: &Path, fp: &str, name: &str, pairs: &[(&str, &Vec<f32>)]) {
    let dir = root.join(fp).join("shards");
    std::fs::create_dir_all(&dir).unwrap();
    let mut keys = Vec::new();
    let mut flat = Vec::new();
    for (hexkey, row) in pairs {
        let mut key = [0u8; 32];
        for (slot, byte) in key.iter_mut().enumerate() {
            *byte = u8::from_str_radix(&hexkey[slot * 2..slot * 2 + 2], 16).unwrap();
        }
        keys.push(key);
        flat.extend(row.iter().copied());
    }
    let bytes = scm_cache::encode_shard(
        fp,
        "b",
        "1",
        "2026-01-15T12:00:00Z",
        pairs[0].1.len(),
        &keys,
        &flat,
    )
    .unwrap();
    std::fs::write(dir.join(name), bytes).unwrap();
}

fn drop_binding(dir: &Path) {
    let path = dir.join("head.safetensors");
    let bytes = std::fs::read(&path).unwrap();
    let n = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let mut header: Value = serde_json::from_slice(&bytes[8..8 + n]).unwrap();
    header["__metadata__"]
        .as_object_mut()
        .unwrap()
        .remove("binding_sha256");
    let mut text = serde_json::to_vec(&header).unwrap();
    text.resize(text.len().next_multiple_of(8), b' ');
    let mut out = (text.len() as u64).to_le_bytes().to_vec();
    out.extend(text);
    out.extend_from_slice(&bytes[8 + n..]);
    std::fs::write(&path, &out).unwrap();
    let mut manifest = read_json(&dir.join("manifest.json"));
    manifest["head"]["sha256"] = Value::from(scm_core::content_hash_bytes(&out));
    std::fs::write(dir.join("manifest.json"), manifest.to_string()).unwrap();
}

fn temp_file(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("scm-predict-files-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

fn read_json(path: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn matrix(value: &Value) -> Vec<Vec<f32>> {
    let mut out = Vec::new();
    for row in value.as_array().unwrap() {
        let mut cols = Vec::new();
        for v in row.as_array().unwrap() {
            cols.push(v.as_f64().unwrap() as f32);
        }
        out.push(cols);
    }
    out
}

fn max_abs(got: &Value, want: &Value) -> f64 {
    got.as_array()
        .unwrap()
        .iter()
        .zip(want.as_array().unwrap())
        .map(|(g, w)| (g.as_f64().unwrap() - w.as_f64().unwrap()).abs())
        .fold(0.0, f64::max)
}

fn write_npy_header(path: &Path, shape: &str, descr: &str) {
    let prefix = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}");
    write_npy_file(path, &prefix, &[]);
}

fn write_npy_file(path: &Path, prefix: &str, payload: &[u8]) {
    let pad = (64 - ((10 + prefix.len() + 1) % 64)) % 64;
    let header = format!("{prefix}{}\n", " ".repeat(pad));
    let mut out = b"\x93NUMPY\x01\x00".to_vec();
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(payload);
    std::fs::write(path, out).unwrap();
}

fn write_f32_npy(path: &Path, rows: &[Vec<f32>]) {
    let n = rows.len();
    let d = rows[0].len();
    write_npy_header(path, &format!("({n}, {d})"), "<f4");
    let mut out = std::fs::read(path).unwrap();
    extend_f32(&mut out, rows);
    std::fs::write(path, out).unwrap();
}

fn extend_f32(out: &mut Vec<u8>, rows: &[Vec<f32>]) {
    for row in rows {
        for value in row {
            out.extend_from_slice(&value.to_le_bytes());
        }
    }
}

fn write_f32_safetensors(path: &Path, rows: &[Vec<f32>]) {
    let mut data = Vec::new();
    extend_f32(&mut data, rows);
    let header = serde_json::json!({"embeddings": {"dtype": "F32", "shape": [rows.len(), rows[0].len()], "data_offsets": [0, data.len()]}});
    let mut header = serde_json::to_vec(&header).unwrap();
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend(header);
    out.extend(data);
    std::fs::write(path, out).unwrap();
}
