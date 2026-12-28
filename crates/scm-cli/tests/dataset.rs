//! `scm dataset import` and `scm dataset inspect`.
#[path = "support/items.rs"]
mod items;

use items::text_column;
use scm_data::{ColumnValues, ItemsTable, read_items, write_items};
use serde_json::{Value, json};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
fn scratch() -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!(
        "scm-dataset-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}
fn run(args: &[&str]) -> (i32, String, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_scm"))
        .args(args)
        .output()
        .unwrap();
    (
        output.status.code().unwrap_or(1),
        String::from_utf8(output.stdout).unwrap(),
        String::from_utf8(output.stderr).unwrap(),
    )
}
fn text_tree(root: &Path) {
    fs::create_dir_all(root.join("cats")).unwrap();
    fs::create_dir_all(root.join("dogs")).unwrap();
    fs::write(root.join("cats/a.txt"), "hello").unwrap();
    fs::write(root.join("dogs/b.txt"), "woof").unwrap();
    fs::write(root.join("readme.txt"), "skip me").unwrap();
}
fn envelope(stdout: &str, success: bool) -> Value {
    let body: Value = serde_json::from_str(stdout).unwrap();
    assert_eq!(body["success"], success);
    let allowed = if success {
        ["success", "data", "warnings"]
    } else {
        ["success", "error", "warnings"]
    };
    for key in body.as_object().unwrap().keys() {
        assert!(allowed.contains(&key.as_str()), "{key}");
    }
    body
}
#[test]
fn import_and_inspect_a_text_folder() {
    let root = scratch();
    let source = root.join("text");
    let dest = root.join("out");
    text_tree(&source);
    let source_arg = source.to_str().unwrap();
    let (code, stdout, stderr) = run(&[
        "--json",
        "dataset",
        "import",
        source_arg,
        "--out",
        dest.to_str().unwrap(),
    ]);
    assert_eq!(code, 0, "{stderr}{stdout}");
    let body = envelope(&stdout, true);
    let data = &body["data"];
    assert_eq!(data["command"], "dataset.import");
    assert_eq!(data["source_dir"], source_arg);
    assert_eq!(data["modality"], "text");
    assert_eq!(data["n_rows"], 2);
    assert_eq!(data["task"], "classification");
    assert_eq!(data["task_auto"], true);
    assert_eq!(data["target"], "label");
    assert_eq!(data["primary_metric"], "accuracy");
    assert!(data["dataset_dir"].as_str().unwrap().ends_with("/out"));
    assert!(dest.join("dataset.json").is_file());
    let items = read_items(&dest.join("items.parquet")).unwrap();
    let hello = items
        .item_ids()
        .iter()
        .position(|id| id == "cats/a.txt")
        .unwrap();
    assert_eq!(
        items.text_column("content_sha256").unwrap()[hello],
        scm_core::content_hash_text("hello")
    );
    assert_eq!(items.text_column("text").unwrap()[hello], "hello");
    let (code, stdout, stderr) = run(&["--json", "dataset", "inspect", dest.to_str().unwrap()]);
    assert_eq!(code, 0, "{stderr}{stdout}");
    let body = envelope(&stdout, true);
    assert_eq!(body["data"]["command"], "dataset.inspect");
    assert_eq!(body["data"]["n_rows"], 2);
    assert_eq!(body["data"]["labels"], serde_json::json!(["cats", "dogs"]));
    assert!(body["data"]["splits"].is_null());
    assert!(!stdout.contains("\"event\""));
    let (code, human, stderr) = run(&["dataset", "inspect", dest.to_str().unwrap()]);
    assert_eq!(code, 0, "{stderr}{human}");
    assert!(human.contains("modality\ttext\n"));
    assert!(human.contains("task_auto\ttrue\n"));
    assert!(human.contains("labels\tcats, dogs\n"));
    assert!(human.contains("splits\tnone\n"));
    assert!(!human.trim_start().starts_with('{'));
    fs::remove_dir_all(root).unwrap();
}
#[test]
fn import_csv_and_rejects_bad_inputs() {
    let root = scratch();
    let csv = root.join("pets.csv");
    fs::write(&csv, "color,label\nred,cat\nblue,dog\n").unwrap();
    let dest = root.join("table");
    let csv_arg = csv.to_str().unwrap();
    let (code, stdout, stderr) = run(&[
        "--json",
        "dataset",
        "import",
        csv_arg,
        "--out",
        dest.to_str().unwrap(),
    ]);
    assert_eq!(code, 0, "{stderr}{stdout}");
    let body = envelope(&stdout, true);
    let data = &body["data"];
    assert_eq!(data["command"], "dataset.import");
    assert_eq!(data["source_dir"], csv_arg);
    assert_eq!(data["name"], "pets");
    assert_eq!(data["modality"], "tabular");
    assert_eq!(data["n_rows"], 2);
    assert_eq!(data["task"], "classification");
    assert_eq!(data["task_auto"], true);
    assert_eq!(data["target"], "label");
    assert_eq!(data["primary_metric"], "accuracy");
    assert!(data["dataset_dir"].as_str().unwrap().ends_with("/table"));
    assert!(body.get("warnings").is_none());
    let spec: Value =
        serde_json::from_str(&fs::read_to_string(dest.join("dataset.json")).unwrap()).unwrap();
    assert_eq!(spec["schema_version"], 1);
    assert_eq!(spec["name"], "pets");
    assert_eq!(spec["task"]["type"], "classification");
    assert_eq!(spec["task"]["target"], "label");
    assert_eq!(spec["task"]["primary_metric"], "accuracy");
    assert_eq!(spec["task"]["classes"], serde_json::json!(["cat", "dog"]));
    assert_eq!(spec["modalities"]["tabular"], "features");
    assert_eq!(spec["source"]["kind"], "csv");
    let parent = csv.parent().unwrap().to_str().unwrap();
    let uri = spec["source"]["uri"].as_str().unwrap();
    assert!(uri.starts_with("file://") && uri.ends_with(parent), "{uri}");
    let items = read_items(&dest.join("items.parquet")).unwrap();
    assert_eq!(items.item_ids()[0], "0");
    assert_eq!(items.text_column("label").unwrap()[0], "cat");
    assert_eq!(
        items.text_column("features").unwrap()[0],
        r#"{"color":"red"}"#
    );
    assert_eq!(
        items.text_column("content_sha256").unwrap()[0],
        scm_core::content_hash_bytes(br#"{"color":"red"}"#)
    );
    assert!(dest.join("excluded.txt").is_file());
    let (code, stdout, stderr) = run(&["--json", "dataset", "inspect", dest.to_str().unwrap()]);
    assert_eq!(code, 0, "{stderr}{stdout}");
    let inspected = envelope(&stdout, true);
    assert_eq!(inspected["data"]["modality"], "tabular");
    assert_eq!(inspected["data"]["n_rows"], 2);
    assert_eq!(inspected["data"]["task"], "classification");
    let (code, human, stderr) = run(&[
        "dataset",
        "import",
        csv_arg,
        "--out",
        root.join("human").to_str().unwrap(),
    ]);
    assert_eq!(code, 0, "{stderr}{human}");
    assert!(human.contains("modality\ttabular\n"));
    assert!(human.contains("rows\t2\n"));
    assert!(human.contains("task\tclassification\n"));
    assert!(!human.trim_start().starts_with('{'));
    let notes = root.join("notes.txt");
    fs::write(&notes, "hello").unwrap();
    let (code, stdout, _) = run(&[
        "--json",
        "dataset",
        "import",
        notes.to_str().unwrap(),
        "--out",
        root.join("notes-out").to_str().unwrap(),
    ]);
    assert_eq!(code, 5, "{stdout}");
    let err = envelope(&stdout, false);
    assert_eq!(err["error"]["code"], "INVALID_INPUT");
    assert!(
        err["error"]["message"]
            .as_str()
            .unwrap()
            .contains("class folders")
    );
    let source = root.join("text");
    text_tree(&source);
    let missing = root.join("missing");
    let (code, stdout, _) = run(&[
        "--json",
        "dataset",
        "import",
        missing.to_str().unwrap(),
        "--out",
        root.join("nope").to_str().unwrap(),
    ]);
    assert_eq!(code, 4, "{stdout}");
    let err = envelope(&stdout, false);
    assert_eq!(err["error"]["code"], "NOT_FOUND");
    assert!(
        err["error"]["message"]
            .as_str()
            .unwrap()
            .contains("Dataset not found")
    );
    assert!(err["error"]["hint"].is_string());
    let bad = root.join("bad");
    fs::create_dir_all(&bad).unwrap();
    fs::write(bad.join("dataset.json"), "{").unwrap();
    let (code, stdout, _) = run(&["--json", "dataset", "inspect", bad.to_str().unwrap()]);
    assert_eq!(code, 5, "{stdout}");
    assert_eq!(envelope(&stdout, false)["error"]["code"], "INVALID_INPUT");
    let taken = root.join("taken");
    fs::create_dir_all(&taken).unwrap();
    fs::write(taken.join("notes.txt"), "keep").unwrap();
    let (code, stdout, _) = run(&[
        "--json",
        "dataset",
        "import",
        source.to_str().unwrap(),
        "--out",
        taken.to_str().unwrap(),
    ]);
    assert_eq!(code, 5, "{stdout}");
    let err = envelope(&stdout, false);
    assert_eq!(err["error"]["hint"], "Pass a new --out directory");
    assert_eq!(fs::read_to_string(taken.join("notes.txt")).unwrap(), "keep");
    let fresh = root.join("fresh");
    let (code, stdout, _) = run(&[
        "--json",
        "dataset",
        "import",
        source.to_str().unwrap(),
        "--task",
        "nope",
        "--out",
        fresh.to_str().unwrap(),
    ]);
    assert_eq!(code, 5, "{stdout}");
    assert_eq!(envelope(&stdout, false)["error"]["code"], "INVALID_INPUT");
    assert!(!fresh.exists());
    fs::remove_dir_all(root).unwrap();
}
#[test]
fn import_csv_regression_integers_quotes_and_ids() {
    let root = scratch();
    let scores = root.join("scores.csv");
    fs::write(&scores, "color,label\nred,1.50\nblue,2\n").unwrap();
    let dest = root.join("reg");
    let (code, stdout, stderr) = run(&[
        "--json",
        "dataset",
        "import",
        scores.to_str().unwrap(),
        "--out",
        dest.to_str().unwrap(),
    ]);
    assert_eq!(code, 0, "{stderr}{stdout}");
    let body = envelope(&stdout, true);
    assert_eq!(body["data"]["task"], "regression");
    assert_eq!(body["data"]["task_auto"], true);
    assert_eq!(body["data"]["primary_metric"], "rmse");
    assert_eq!(body["data"]["modality"], "tabular");
    assert_eq!(body["data"]["n_rows"], 2);
    let spec: Value =
        serde_json::from_str(&fs::read_to_string(dest.join("dataset.json")).unwrap()).unwrap();
    assert_eq!(spec["task"]["type"], "regression");
    assert_eq!(spec["task"]["primary_metric"], "rmse");
    assert!(spec["task"].get("classes").is_none());
    let items = read_items(&dest.join("items.parquet")).unwrap();
    assert_eq!(
        items.column("label").unwrap().values,
        ColumnValues::Float(vec![1.5, 2.0])
    );
    let (code, stdout, stderr) = run(&["--json", "dataset", "inspect", dest.to_str().unwrap()]);
    assert_eq!(code, 0, "{stderr}{stdout}");
    let inspected = envelope(&stdout, true);
    assert_eq!(inspected["data"]["modality"], "tabular");
    assert_eq!(inspected["data"]["n_rows"], 2);
    assert_eq!(inspected["data"]["task"], "regression");
    assert_eq!(
        inspected["data"]["labels"],
        serde_json::json!(["1.5", "2.0"])
    );
    assert_eq!(inspected["data"]["primary_metric"], "rmse");
    let (code, stdout, stderr) = run(&["dataset", "inspect", dest.to_str().unwrap()]);
    assert_eq!(code, 0, "{stderr}{stdout}");
    assert!(stdout.contains("labels\t1.5, 2.0\n"));
    let forced = root.join("forced");
    let (code, stdout, stderr) = run(&[
        "--json",
        "dataset",
        "import",
        scores.to_str().unwrap(),
        "--task",
        "classification",
        "--out",
        forced.to_str().unwrap(),
    ]);
    assert_eq!(code, 5, "{stderr}{stdout}");
    assert_eq!(envelope(&stdout, false)["error"]["code"], "INVALID_INPUT");
    assert!(!forced.exists());
    let ints = root.join("ints.csv");
    fs::write(&ints, "color,label\nred,1.0\nblue,2\n").unwrap();
    let (code, human, stderr) = run(&[
        "dataset",
        "import",
        ints.to_str().unwrap(),
        "--out",
        root.join("ints").to_str().unwrap(),
    ]);
    assert_eq!(code, 0, "{stderr}{human}");
    assert!(human.contains("task\tclassification\n"));
    assert!(
        stderr.contains(
            "warning: inferred classification from integer labels; pass task= for regression"
        ),
        "{stderr}"
    );
    let (code, stdout, stderr) = run(&[
        "--json",
        "dataset",
        "import",
        ints.to_str().unwrap(),
        "--out",
        root.join("ints-json").to_str().unwrap(),
    ]);
    assert_eq!(code, 0, "{stderr}{stdout}");
    let body = envelope(&stdout, true);
    assert_eq!(body["data"]["task"], "classification");
    assert_eq!(body["data"]["task_auto"], true);
    assert_eq!(
        body["warnings"],
        serde_json::json!([
            "inferred classification from integer labels; pass task= for regression"
        ])
    );
    let stored = read_items(&root.join("ints-json/items.parquet")).unwrap();
    assert_eq!(stored.text_column("label").unwrap()[0], "1.0");
    let mut quoted = b"\xEF\xBB\xBF".to_vec();
    quoted.extend(b"color,label\n\"red,ish\",cat\nblue,dog\n");
    let quotes = root.join("quotes.CSV");
    fs::write(&quotes, quoted).unwrap();
    let quote_out = root.join("quotes");
    let (code, stdout, stderr) = run(&[
        "--json",
        "dataset",
        "import",
        quotes.to_str().unwrap(),
        "--out",
        quote_out.to_str().unwrap(),
    ]);
    assert_eq!(code, 0, "{stderr}{stdout}");
    assert_eq!(envelope(&stdout, true)["data"]["n_rows"], 2);
    let items = read_items(&quote_out.join("items.parquet")).unwrap();
    assert_eq!(
        items.text_column("features").unwrap()[0],
        r#"{"color":"red,ish"}"#
    );
    assert_eq!(
        items.text_column("content_sha256").unwrap()[0],
        scm_core::content_hash_bytes(br#"{"color":"red,ish"}"#)
    );
    let ids = root.join("ids.csv");
    fs::write(&ids, "id,color,label\na,blue,dog\nb,red,cat\n").unwrap();
    let id_out = root.join("ids");
    let (code, stdout, stderr) = run(&[
        "--json",
        "dataset",
        "import",
        ids.to_str().unwrap(),
        "--out",
        id_out.to_str().unwrap(),
    ]);
    assert_eq!(code, 0, "{stderr}{stdout}");
    let items = read_items(&id_out.join("items.parquet")).unwrap();
    assert_eq!(items.item_ids()[0], "0");
    assert_eq!(items.text_column("label").unwrap()[0], "dog");
    assert_eq!(
        items.text_column("features").unwrap()[0],
        r#"{"color":"blue","id":"a"}"#
    );
    assert_eq!(
        items.text_column("content_sha256").unwrap()[0],
        scm_core::content_hash_bytes(br#"{"color":"blue","id":"a"}"#)
    );
    let dup = root.join("dup.jsonl");
    #[rustfmt::skip]
    fs::write(&dup, concat!(r#"{"id":"a","text":"red","label":"cat"}"#, "\n", r#"{"id":"a","text":"blue","label":"dog"}"#)).unwrap();
    let (code, stdout, _) = run(&[
        "--json",
        "dataset",
        "import",
        dup.to_str().unwrap(),
        "--out",
        root.join("dup-out").to_str().unwrap(),
    ]);
    assert_eq!(code, 5, "{stdout}");
    let err = envelope(&stdout, false);
    assert_eq!(err["error"]["code"], "INVALID_INPUT");
    assert!(
        err["error"]["message"]
            .as_str()
            .unwrap()
            .contains("duplicate item_id 'a'"),
        "{err}"
    );
    fs::remove_dir_all(root).unwrap();
}
#[test]
fn import_csv_rejects_bad_tables() {
    let root = scratch();
    let ok = root.join("pets.csv");
    fs::write(&ok, "color,label\nred,cat\nblue,dog\n").unwrap();
    let cases = [
        ("empty.csv", ""),
        ("dup-header.csv", "color,color,label\nred,blue,cat\n"),
        ("blank-header.csv", "color,,label\nred,x,cat\n"),
        ("ragged.csv", "color,label\nred,cat,extra\n"),
        ("short.csv", "color,label\nred\n"),
        ("no-label.csv", "color,note\nred,x\n"),
        ("no-features.csv", "label\ncat\n"),
    ];
    for (name, body) in cases {
        let path = root.join(name);
        fs::write(&path, body).unwrap();
        let out = root.join(format!("out-{name}"));
        let (code, stdout, stderr) = run(&[
            "--json",
            "dataset",
            "import",
            path.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
        ]);
        assert_eq!(code, 5, "{name} {stderr}{stdout}");
        assert_eq!(envelope(&stdout, false)["error"]["code"], "INVALID_INPUT");
        assert!(!out.exists(), "{name}");
    }
    let parquet = root.join("rows.parquet");
    fs::write(&parquet, b"PAR1").unwrap();
    let (code, stdout, _) = run(&[
        "--json",
        "dataset",
        "import",
        parquet.to_str().unwrap(),
        "--out",
        root.join("parquet-out").to_str().unwrap(),
    ]);
    assert_eq!(code, 5, "{stdout}");
    let err = envelope(&stdout, false);
    assert_eq!(err["error"]["code"], "INVALID_INPUT");
    assert!(
        err["error"]["message"]
            .as_str()
            .unwrap()
            .contains("could not read")
    );
    for task in ["similarity", "quality-scoring"] {
        let out = root.join(task);
        let (code, stdout, stderr) = run(&[
            "--json",
            "dataset",
            "import",
            ok.to_str().unwrap(),
            "--task",
            task,
            "--out",
            out.to_str().unwrap(),
        ]);
        assert_eq!(code, 5, "{task} {stderr}{stdout}");
        assert_eq!(envelope(&stdout, false)["error"]["code"], "INVALID_INPUT");
        assert!(!out.exists(), "{task}");
    }
    let mixed = root.join("mixed.csv");
    fs::write(&mixed, "color,label\nred,1.5\nblue,cat\n").unwrap();
    let (code, stdout, _) = run(&[
        "--json",
        "dataset",
        "import",
        mixed.to_str().unwrap(),
        "--task",
        "regression",
        "--out",
        root.join("mixed-out").to_str().unwrap(),
    ]);
    assert_eq!(code, 5, "{stdout}");
    assert_eq!(envelope(&stdout, false)["error"]["code"], "INVALID_INPUT");
    fs::remove_dir_all(root).unwrap();
}
const TOY_SPEC: &str = r#"{"schema_version":1,"name":"toy","version":"v1","task":{"type":"classification","target":"label"},"modalities":{"text":"text"},"created_at":"2026-01-01T00:00:00Z"}"#;
#[cfg(target_os = "linux")]
#[test]
fn import_rejects_nfc_nfd_item_id_collision() {
    let root = scratch();
    let pos = root.join("src/pos");
    fs::create_dir_all(&pos).unwrap();
    let nfc = "caf\u{e9}.txt";
    let nfd = "cafe\u{301}.txt";
    fs::write(pos.join(nfc), "one").unwrap();
    fs::write(pos.join(nfd), "two").unwrap();
    assert_eq!(fs::read_dir(&pos).unwrap().count(), 2);
    let out = root.join("out");
    let src = root.join("src");
    let (code, stdout, stderr) = run(&[
        "--json",
        "dataset",
        "import",
        src.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
    ]);
    assert_eq!(code, 5, "{stderr}{stdout}");
    let err = envelope(&stdout, false);
    assert_eq!(err["error"]["code"], "INVALID_INPUT");
    assert_eq!(
        err["error"]["message"],
        format!("duplicate item_id 'pos/{nfc}'")
    );
    assert!(!out.exists());
    fs::remove_dir_all(root).unwrap();
}
#[test]
fn inspect_rejects_duplicate_item_ids_and_legacy_json() {
    let root = scratch();
    let dup = root.join("dup");
    fs::create_dir_all(&dup).unwrap();
    fs::write(dup.join("dataset.json"), TOY_SPEC).unwrap();
    let path = dup.join("items.parquet");
    write_items(
        &path,
        &ItemsTable {
            columns: vec![
                text_column("item_id", ["pos/a.txt", "pos/b.txt"]),
                text_column("content_sha256", ["a".repeat(64), "b".repeat(64)]),
                text_column("label", ["pos", "pos"]),
                text_column("text", ["a", "b"]),
            ],
        },
    )
    .unwrap();
    // The writer refuses duplicate IDs. Change the uncompressed fixture in place.
    let mut bytes = fs::read(&path).unwrap();
    let offset = bytes
        .windows(9)
        .position(|window| window == b"pos/b.txt")
        .unwrap();
    bytes[offset + 4] = b'a';
    fs::write(&path, bytes).unwrap();
    let (code, stdout, _) = run(&["--json", "dataset", "inspect", dup.to_str().unwrap()]);
    assert_eq!(code, 5, "{stdout}");
    let err = envelope(&stdout, false);
    assert_eq!(err["error"]["code"], "INVALID_INPUT");
    assert!(
        err["error"]["message"]
            .as_str()
            .unwrap()
            .contains("duplicate item_id 'pos/a.txt'"),
        "{err}"
    );
    let legacy = root.join("legacy");
    fs::create_dir_all(&legacy).unwrap();
    fs::write(legacy.join("dataset.json"), TOY_SPEC).unwrap();
    fs::write(legacy.join("items.json"), "[]").unwrap();
    let (code, stdout, _) = run(&["--json", "dataset", "inspect", legacy.to_str().unwrap()]);
    assert_eq!(code, 5, "{stdout}");
    let err = envelope(&stdout, false);
    assert_eq!(err["error"]["code"], "INVALID_INPUT");
    assert_eq!(
        err["error"]["message"],
        "items.json is the old dataset format"
    );
    assert_eq!(err["error"]["hint"], "Re-run scm dataset import");
    let missing = root.join("missing-items");
    fs::create_dir_all(&missing).unwrap();
    fs::write(missing.join("dataset.json"), TOY_SPEC).unwrap();
    let (code, stdout, _) = run(&["--json", "dataset", "inspect", missing.to_str().unwrap()]);
    assert_eq!(code, 5, "{stdout}");
    assert_eq!(envelope(&stdout, false)["error"]["code"], "INVALID_INPUT");
    assert!(stdout.contains("items.parquet"), "{stdout}");
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn readers_validate_the_items_schema() {
    let root = scratch();
    let source = root.join("source.csv");
    for (task, csv) in [
        ("classification", "text,label\nhello,cat\nworld,dog\n"),
        ("regression", "text,label\nhello,1.5\nworld,2.5\n"),
    ] {
        fs::write(&source, csv).unwrap();
        let dir = root.join(task);
        let dir_arg = dir.to_str().unwrap();
        let (code, stdout, stderr) = run(&[
            "--json",
            "dataset",
            "import",
            source.to_str().unwrap(),
            "--task",
            task,
            "--out",
            dir_arg,
        ]);
        assert_eq!(code, 0, "{stderr}{stdout}");
        let path = dir.join("items.parquet");
        let original = read_items(&path).unwrap();
        let inspect = || run(&["--json", "dataset", "inspect", dir_arg]);
        let assert_error = |(code, stdout, stderr): (i32, String, String), message: &str| {
            assert_eq!(code, 5, "{stderr}{stdout}");
            let body = envelope(&stdout, false);
            assert_eq!(body["error"]["code"], "INVALID_INPUT");
            assert_eq!(body["error"]["message"], message);
        };

        let mut valid = original.clone();
        valid.columns.extend([
            text_column("group_id", ["g1", "g2"]),
            text_column("split", ["train", "val"]),
            text_column("meta", ["{}", "{}"]),
            scm_data::Column {
                name: "weight".into(),
                values: ColumnValues::Float(vec![1.0, 2.0]),
            },
        ]);
        write_items(&path, &valid).unwrap();
        let (code, stdout, stderr) = inspect();
        assert_eq!(code, 0, "{stderr}{stdout}");

        valid.columns.push(text_column("patient", ["g1", "g2"]));
        write_items(&path, &valid).unwrap();
        let (code, stdout, stderr) = inspect();
        assert_eq!(code, 0, "{stderr}{stdout}");

        let mut bad_alias = valid.clone();
        bad_alias.columns.last_mut().unwrap().values =
            ColumnValues::Text(vec!["g2".into(), "g1".into()]);
        write_items(&path, &bad_alias).unwrap();
        assert_error(inspect(), "items.parquet has unknown column 'patient'");

        let (bad_label, label_error) = if task == "regression" {
            (
                ColumnValues::Text(vec!["1.5".into(), "2.5".into()]),
                "items.parquet column 'label' has type string, expected double",
            )
        } else {
            (
                ColumnValues::Float(vec![1.0, 2.0]),
                "items.parquet column 'label' has type double, expected string",
            )
        };
        for (name, replacement, message) in [
            (
                "extra",
                Some(ColumnValues::Text(vec!["x".into(), "y".into()])),
                "items.parquet has unknown column 'extra'",
            ),
            (
                "features",
                None,
                "items.parquet is missing column 'features'",
            ),
            ("label", Some(bad_label), label_error),
            (
                "weight",
                Some(ColumnValues::Text(vec!["1".into(), "2".into()])),
                "items.parquet column 'weight' has type string, expected double",
            ),
        ] {
            let mut invalid = original.clone();
            invalid.columns.retain(|column| column.name != name);
            if let Some(values) = replacement {
                invalid.columns.push(scm_data::Column {
                    name: name.into(),
                    values,
                });
            }
            write_items(&path, &invalid).unwrap();
            assert_error(inspect(), message);

            if task == "classification" && name == "extra" {
                let matrix = root.join("embeddings.npy");
                let header = b"{'descr': '<f8', 'fortran_order': False, 'shape': (2, 1), }   \n";
                let mut bytes = b"\x93NUMPY\x01\x00".to_vec();
                bytes.extend_from_slice(&(header.len() as u16).to_le_bytes());
                bytes.extend_from_slice(header);
                bytes.extend_from_slice(&[0; 16]);
                fs::write(&matrix, bytes).unwrap();
                assert_error(
                    run(&[
                        "--json",
                        "sweep",
                        dir_arg,
                        "--out",
                        root.join("model").to_str().unwrap(),
                        "--embeddings",
                        matrix.to_str().unwrap(),
                    ]),
                    message,
                );
            }
        }
    }
    fs::remove_dir_all(root).unwrap();
}

fn mapped_import(source: &Path, dest: &Path, flags: &[&str]) -> (i32, String, String) {
    let mut args = vec![
        "--json",
        "dataset",
        "import",
        source.to_str().unwrap(),
        "--out",
        dest.to_str().unwrap(),
    ];
    args.extend_from_slice(flags);
    run(&args)
}

#[test]
fn split_column_text_duplicates() {
    let root = scratch();
    let source = root.join("rows.jsonl");
    let long = "The museum archivist carefully catalogued every hand painted tile before the exhibition opened to the public on Monday morning.";
    let edited = long.replace("tile", "vase");
    let added = long.replace("every", "every restored");
    for (name, a, b, role, error) in [
        (
            "exact",
            long,
            long,
            "test",
            Some("duplicate content_sha256"),
        ),
        (
            "normalized",
            "Hello,  World!",
            "hello world",
            "val",
            Some("normalized match"),
        ),
        ("edited", long, &edited, "test", Some("Jaccard")),
        ("added", long, &added, "test", Some("Jaccard")),
        ("within-train", long, &edited, "train", None),
        ("short", "cat sat on mat", "dog sat on mat", "test", None),
        (
            "boilerplate",
            long,
            "The museum archivist bought paper and ink from the local shop.",
            "test",
            None,
        ),
        ("punctuation", "!!!", "???", "val", None),
    ] {
        // Keep a second role present even for the within-train case.
        let rows = [
            ("a", a, "train"),
            ("b", b, role),
            ("c", "Another example", "val"),
        ]
        .map(|(id, text, role)| {
            serde_json::json!({ "id":id, "text":text, "role":role, "label":"yes" }).to_string()
        });
        fs::write(&source, rows.join("\n")).unwrap();
        let dest = root.join(name);
        let (code, stdout, stderr) = mapped_import(&source, &dest, &["--split-column=role"]);
        if let Some(error) = error {
            assert_eq!(code, 5, "{name}: {stdout}{stderr}");
            let body = envelope(&stdout, false);
            assert_eq!(body["error"]["code"], "INVALID_INPUT");
            let message = body["error"]["message"].as_str().unwrap();
            for part in [error, "'a' (train)", &format!("'b' ({role})")] {
                assert!(message.contains(part), "{name}: {message}");
            }
            assert!(!dest.exists());
        } else {
            assert_eq!(code, 0, "{name}: {stdout}{stderr}");
            assert_eq!(envelope(&stdout, true)["data"]["n_rows"], 3);
        }
    }
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn split_column_exact_precedes_normalized_matches() {
    let root = scratch();
    let source = root.join("rows.jsonl");
    fs::write(
        &source,
        r#"{"text":"same","role":"train","label":"1"}
{"text":"SAME","role":"test","label":"1"}
{"text":"same","role":"test","label":"1"}"#,
    )
    .unwrap();
    let dest = root.join("out");
    for (task, message) in [
        (
            "--task=multilabel",
            "duplicate multilabel content crosses split roles",
        ),
        ("--task=regression", "duplicate content_sha256"),
    ] {
        assert_invalid_mapping(&source, &dest, &[task, "--split-column=role"], message);
    }
    let (code, stdout, stderr) = mapped_import(&source, &dest, &[]);
    assert_eq!(code, 0, "{stdout}{stderr}");
    assert_eq!(envelope(&stdout, true)["data"]["n_rows"], 2);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn split_column_checks_text_in_mapped_multimodal_parquet() {
    let root = scratch();
    let source = root.join("rows.parquet");
    write_items(
        &source,
        &ItemsTable {
            columns: vec![
                text_column("item_id", ["a", "b"]),
                text_column("content_sha256", ["one", "two"]),
                text_column("caption", ["Straße…", "STRASSE"]),
                text_column("features", [r#"{"value":1}"#, r#"{"value":2}"#]),
                text_column("label", ["cat", "dog"]),
                text_column("role", ["val", "test"]),
            ],
        },
    )
    .unwrap();
    assert_invalid_mapping(
        &source,
        &root.join("out"),
        &[
            "--split-column=role",
            "--modality=text=caption",
            "--modality=tabular=features",
        ],
        "normalized match",
    );
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn jsonl_import_maps_optional_columns_and_merges_meta() {
    let root = scratch();
    let source = root.join("rows.jsonl");
    let dest = root.join("dataset");
    fs::write(
        &source,
        r#"{"id":"b","body":"second","category":1.0,"patient":5.0,"part":"val","mass":"2.5"}

{"id":"a","body":"first","category":1,"patient":"p","part":"train","mass":1,"extra":2,"meta":{"extra":1,"keep":true}}
{"id":"c","body":"third","category":2,"patient":"p","part":"test","mass":3}"#,
    )
    .unwrap();
    #[rustfmt::skip]
    let flags = [
        "--label-column=category", "--group-column=patient", "--split-column=part",
        "--weight-column=mass", "--modality=text=body",
    ];
    let (code, stdout, stderr) = mapped_import(&source, &dest, &flags);
    assert_eq!(code, 0, "{stdout}{stderr}");
    let report = envelope(&stdout, true);
    assert_eq!(report["data"]["task"], "classification");
    let warning = report["warnings"][0].as_str().unwrap();
    assert!(warning.contains("integer labels"), "{warning}");
    let items = read_items(&dest.join("items.parquet")).unwrap();
    let names: Vec<_> = items
        .columns
        .iter()
        .map(|column| column.name.as_str())
        .collect();
    assert_eq!(
        names.join(" "),
        "item_id content_sha256 body label group_id split weight patient meta"
    );
    assert_eq!(items.item_ids(), ["a", "b", "c"]);
    for (name, expected) in [
        ("body", ["first", "second", "third"]),
        ("label", ["1", "1", "2"]),
        ("group_id", ["p", "5", "p"]),
        ("patient", ["p", "5", "p"]),
        ("split", ["train", "val", "test"]),
        ("meta", [r#"{"extra":2,"keep":true}"#, "{}", "{}"]),
    ] {
        assert_eq!(items.text_column(name).unwrap(), expected, "{name}");
    }
    let weight = &items.column("weight").unwrap().values;
    assert_eq!(weight, &ColumnValues::Float(vec![1.0, 2.5, 3.0]));
    let (code, stdout, stderr) = run(&["--json", "dataset", "inspect", dest.to_str().unwrap()]);
    assert_eq!(code, 0, "{stdout}{stderr}");
    let report = envelope(&stdout, true);
    assert_eq!(report["data"]["labels"], serde_json::json!(["1", "2"]));
    assert_eq!(report["data"]["train_labels"], json!(["1"]));
    assert_eq!(report["data"]["test_only_labels"], json!(["2"]));
    assert!(report["data"]["splits"].is_null());
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn inspect_multilabel_jsonl_reports_only_vocabulary_differences() {
    let root = tempfile::tempdir().unwrap();
    let source = root.path().join("rows.jsonl");
    for (name, test, has_new) in [
        ("new", "urgent|other", true),
        ("known", "urgent|bug", false),
    ] {
        let dest = root.path().join(name);
        let rows = [
            json!({"text":"first", "label":["bug", "urgent"], "role":"train"}),
            json!({"text":"second", "label":[], "role":"train"}),
            json!({"text":"third", "label":[" café ", "cafe\u{301}", "bug"], "role":"val"}),
            json!({"text":"fourth", "label":test, "role":"test"}),
        ];
        fs::write(&source, rows.map(|v| v.to_string()).join("\n")).unwrap();
        let (code, stdout, stderr) = mapped_import(
            &source,
            &dest,
            &["--task=multilabel", "--split-column=role"],
        );
        assert_eq!(code, 0, "{stdout}{stderr}");
        let table = read_items(&dest.join("items.parquet")).unwrap();
        let last = if has_new {
            "other|urgent"
        } else {
            "bug|urgent"
        };
        assert_eq!(
            table.text_column("label").unwrap(),
            ["bug|urgent", "", "bug|café", last]
        );

        let path = dest.to_str().unwrap();
        let (code, stdout, stderr) = run(&["--json", "dataset", "inspect", path]);
        assert_eq!(code, 0, "{stdout}{stderr}");
        let report = envelope(&stdout, true);
        let data = &report["data"];
        let (code, text, warnings) = run(&["dataset", "inspect", path]);
        assert_eq!(code, 0, "{text}{warnings}");
        let training = json!(["bug", "café", "urgent"]);
        if has_new {
            assert_eq!(data["labels"], json!(["bug", "café", "other", "urgent"]));
            assert_eq!(data["train_labels"], training);
            assert_eq!(data["test_only_labels"], json!(["other"]));
            let warning = report["warnings"][0].as_str().unwrap();
            assert!(warning.contains("test-only labels") && warning.contains("other"));
            assert!(warnings.contains(warning));
            assert!(text.contains("\ntrain_labels\tbug, café, urgent\n"));
        } else {
            assert_eq!(data["labels"], training);
            assert!(data.get("train_labels").is_none());
            assert!(data.get("test_only_labels").is_none());
            assert!(report.get("warnings").is_none());
            assert!(warnings.is_empty() && !text.contains("train_labels\t"));
        }
    }
}

#[test]
fn jsonl_rejects_invalid_label_arrays() {
    let root = tempfile::tempdir().unwrap();
    let source = root.path().join("rows.jsonl");
    let dest = root.path().join("dataset");
    for (label, message) in [
        (json!([1]), "must be a string"),
        (json!([null]), "must be a string"),
        (json!([["bug"]]), "must be a string"),
        (json!([""]), "is empty"),
        (json!(["  "]), "is empty"),
        (json!(["a|b"]), "must not contain '|'"),
        (json!(["a\n"]), "control character"),
    ] {
        fs::write(&source, json!({"text":"first", "label":label}).to_string()).unwrap();
        assert_invalid_mapping(&source, &dest, &["--task=multilabel"], message);
    }
    fs::write(&source, r#"{"text":"first","label":["bug"]}"#).unwrap();
    assert_invalid_mapping(
        &source,
        &dest,
        &["--task=classification"],
        "unsupported label type",
    );
    assert_invalid_mapping(&source, &dest, &["--task=regression"], "finite numbers");
}

#[test]
fn jsonl_import_resolves_row_index_and_explicit_ids() {
    let root = scratch();
    let source = root.join("rows.jsonl");
    fs::write(
        &source,
        r#"{"key":7.0,"text":"first","label":"a"}
{"key":2,"text":"second","label":"b"}"#,
    )
    .unwrap();
    for (name, flags, expected) in [
        ("indexed", &[][..], ["0", "1"]),
        ("mapped", &["--id-column", "key"][..], ["2", "7"]),
    ] {
        let dest = root.join(name);
        let (code, stdout, stderr) = mapped_import(&source, &dest, flags);
        assert_eq!(code, 0, "{stdout}{stderr}");
        assert_eq!(
            read_items(&dest.join("items.parquet")).unwrap().item_ids(),
            expected
        );
    }
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn jsonl_import_rejects_missing_columns_and_invalid_rows() {
    let root = scratch();
    let source = root.join("rows.jsonl");
    let dest = root.join("dataset");
    let valid = r#"{"id":"a","text":"first","label":"yes"}"#;
    #[rustfmt::skip]
    let cases: [(_, &[_], _); 7] = [
        (r#"{"text":"first"}"#, &[], "label column"),
        (valid, &["--id-column", "uuid"], "id column"),
        (valid, &["--group-column", "patient"], "group column"),
        (r#"{"text":"first","label":"yes","split":"validation"}"#,
            &["--split-column", "split"], "train, val, test"),
        (r#"{"text":"first","label":"yes","weight":false}"#,
            &["--weight-column", "weight"], "positive finite number"),
        (r#"{"text":"first","label":"yes","meta":[]}"#, &[], "meta column must be a JSON object"),
        (valid, &["--task", "similarity"], "similarity is not supported"),
    ];
    for (contents, flags, message) in cases {
        fs::write(&source, contents).unwrap();
        assert_invalid_mapping(&source, &dest, flags, message);
    }
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn column_mapping_flags_require_jsonl_or_parquet() {
    let root = scratch();
    let folder = root.join("folder");
    text_tree(&folder);
    let csv = root.join("rows.csv");
    fs::write(&csv, "text,label\nhi,yes\n").unwrap();
    let dest = root.join("dataset");
    for source in [&folder, &csv] {
        for (flag, value) in [
            ("--label-column", "label"),
            ("--id-column", "id"),
            ("--group-column", "group"),
            ("--split-column", "split"),
            ("--weight-column", "weight"),
            ("--modality", "text=text"),
        ] {
            assert_invalid_mapping(
                source,
                &dest,
                &[flag, value],
                "only supported for JSONL and Parquet",
            );
        }
    }
    fs::remove_dir_all(root).unwrap();
}

fn assert_invalid_mapping(source: &Path, dest: &Path, flags: &[&str], message: &str) {
    let (code, stdout, _) = mapped_import(source, dest, flags);
    assert_eq!(code, 5, "{stdout}");
    let report = envelope(&stdout, false);
    assert_eq!(report["error"]["code"], "INVALID_INPUT");
    let actual = report["error"]["message"].as_str().unwrap();
    assert!(actual.contains(message), "{report}");
    assert!(!dest.exists());
}

#[test]
fn parquet_multilabel_imports_string_lists_only_as_targets() {
    use parquet::data_type::{ByteArray, ByteArrayType, Int32Type};
    use parquet::file::writer::SerializedFileWriter;
    use parquet::schema::parser::parse_message_type;
    use scm_data::dataset::read_parquet_rows;

    let root = tempfile::tempdir().unwrap();
    let source = root.path().join("rows.parquet");
    // The first row has three elements. The second is empty (1), null (0),
    // or contains one null element (2 for the three-level schema).
    let write_lists = |column: &str, repeated: &str, max_def: i16, last_def: i16| {
        let scalar = if column == "feature" { "label" } else { "text" };
        let schema = parse_message_type(&format!(
            "message rows {{ REQUIRED BINARY {scalar} (STRING);
             OPTIONAL GROUP {column} (LIST) {{ REPEATED {repeated} }} }}"
        ))
        .unwrap();
        let mut file = SerializedFileWriter::new(
            fs::File::create(&source).unwrap(),
            schema.into(),
            Default::default(),
        )
        .unwrap();
        let mut group = file.next_row_group().unwrap();
        let mut scalar = group.next_column().unwrap().unwrap();
        scalar
            .typed::<ByteArrayType>()
            .write_batch(&["first", "second"].map(ByteArray::from), None, None)
            .unwrap();
        scalar.close().unwrap();
        let mut list = group.next_column().unwrap().unwrap();
        let defs = [max_def, max_def, max_def, last_def];
        let reps = [0, 1, 1, 0];
        if repeated.starts_with("INT32") {
            list.typed::<Int32Type>()
                .write_batch(&[3, 1, 3], Some(&defs), Some(&reps))
                .unwrap();
        } else {
            list.typed::<ByteArrayType>()
                .write_batch(
                    &["urgent", " bug ", "urgent"].map(ByteArray::from),
                    Some(&defs),
                    Some(&reps),
                )
                .unwrap();
        }
        list.close().unwrap();
        group.close().unwrap();
        file.close().unwrap();
    };
    let three = "GROUP list { OPTIONAL BINARY element (STRING); }";
    let two = "BINARY element (UTF8);";
    let flags = ["--task=multilabel"];
    for (column, repeated, level) in [("label", three, 3), ("tags", two, 2)] {
        write_lists(column, repeated, level, 1);
        let rows =
            scm_data::dataset::read_parquet_rows_with_list_label(&source, Some(column)).unwrap();
        assert_eq!(rows[0][column], json!(["urgent", " bug ", "urgent"]));
        assert_eq!(rows[1][column], json!([]));
        let dest = root.path().join(column);
        let mapped = ["--task=multilabel", "--label-column=tags"];
        let args = if column == "label" {
            &flags[..]
        } else {
            &mapped[..]
        };
        let (code, stdout, stderr) = mapped_import(&source, &dest, args);
        assert_eq!(code, 0, "{stdout}{stderr}");
        let table = read_items(&dest.join("items.parquet")).unwrap();
        assert_eq!(table.text_column("label").unwrap(), ["bug|urgent", ""]);
    }
    let dest = root.path().join("invalid");
    write_lists("label", three, 3, 2);
    assert_eq!(
        read_parquet_rows(&source).unwrap()[1]["label"],
        json!([null])
    );
    assert_invalid_mapping(&source, &dest, &flags, "element 0 must be a string");
    write_lists("label", three, 3, 0);
    assert!(read_parquet_rows(&source).unwrap()[1]["label"].is_null());
    assert_invalid_mapping(&source, &dest, &flags, "multilabel target must be");
    write_lists("label", three, 3, 1);
    assert_invalid_mapping(
        &source,
        &dest,
        &["--task=classification"],
        "unsupported Parquet type",
    );
    write_lists("label", "INT32 element;", 2, 1);
    assert_invalid_mapping(&source, &dest, &flags, "unsupported Parquet type");
    write_lists("feature", three, 3, 1);
    assert_invalid_mapping(&source, &dest, &flags, "unsupported Parquet type");
}

#[test]
fn parquet_non_finite_floats_are_not_empty_label_sets_or_objects() {
    let root = tempfile::tempdir().unwrap();
    let source = root.path().join("rows.parquet");
    let dest = root.path().join("dataset");
    let mut table = ItemsTable {
        columns: vec![
            text_column("item_id", ["a", "b", "c"]),
            text_column("content_sha256", ["one", "two", "three"]),
            text_column("note", ["first", "second", "third"]),
            text_column("label", ["cat", "dog", "cat"]),
            scm_data::Column {
                name: "value".into(),
                values: ColumnValues::Float(vec![f64::NAN, f64::INFINITY, f64::NEG_INFINITY]),
            },
        ],
    };
    write_items(&source, &table).unwrap();
    assert_invalid_mapping(
        &source,
        &dest,
        &["--modality=tabular=value"],
        "must be a JSON object",
    );
    assert_invalid_mapping(
        &source,
        &dest,
        &[
            "--modality=text=note",
            "--label-column=value",
            "--task=multilabel",
        ],
        "not a finite number",
    );
    let (code, stdout, stderr) = mapped_import(&source, &dest, &[]);
    assert_eq!(code, 0, "{stdout}{stderr}");
    let items = read_items(&dest.join("items.parquet")).unwrap();
    for features in items.text_column("features").unwrap() {
        assert!(features.contains(r#""value":null"#), "{features}");
    }
    table.columns.last_mut().unwrap().name = "meta".into();
    write_items(&source, &table).unwrap();
    assert_invalid_mapping(
        &source,
        &root.path().join("invalid-meta"),
        &["--modality=text=note"],
        "meta column must be a JSON object",
    );
}

#[test]
fn parquet_import_tabular_and_mapped() {
    let root = scratch();
    let folder = root.join("source");
    fs::create_dir(&folder).unwrap();
    let source = folder.join("notes.PARQUET");
    let table = ItemsTable {
        columns: vec![
            text_column("item_id", ["a", "b"]),
            text_column("content_sha256", ["one", "two"]),
            text_column("note", ["one", "two"]),
            text_column("label", ["cat", "dog"]),
            text_column("patient", ["p1", "p2"]),
            text_column("fold", ["train", "val"]),
            scm_data::Column {
                name: "mass".into(),
                values: ColumnValues::Float(vec![1.25, 2.5]),
            },
            text_column("extra", ["first", "second"]),
        ],
    };
    write_items(&source, &table).unwrap();
    let tabular = root.join("tabular");
    let (code, stdout, stderr) = mapped_import(&folder, &tabular, &[]);
    assert_eq!(code, 0, "{stdout}{stderr}");
    let report = envelope(&stdout, true);
    assert_eq!(report["data"]["task"], "classification");
    assert_eq!(report["data"]["modality"], "tabular");
    assert_eq!(
        read_items(&tabular.join("items.parquet"))
            .unwrap()
            .text_column("features")
            .unwrap()[0],
        r#"{"content_sha256":"one","extra":"first","fold":"train","item_id":"a","mass":1.25,"note":"one","patient":"p1"}"#
    );

    let mapped = root.join("mapped");
    let flags = [
        "--id-column=item_id",
        "--group-column=patient",
        "--split-column=fold",
        "--weight-column=mass",
        "--modality=text=note",
    ];
    let (code, stdout, stderr) = mapped_import(&source, &mapped, &flags);
    assert_eq!(code, 0, "{stdout}{stderr}");
    let items = read_items(&mapped.join("items.parquet")).unwrap();
    assert_eq!(items.text_column("group_id").unwrap(), ["p1", "p2"]);
    assert_eq!(items.text_column("split").unwrap(), ["train", "val"]);
    assert_eq!(
        items.column("weight").unwrap().values,
        ColumnValues::Float(vec![1.25, 2.5])
    );
    assert_eq!(
        items.text_column("meta").unwrap(),
        [
            r#"{"content_sha256":"one","extra":"first"}"#,
            r#"{"content_sha256":"two","extra":"second"}"#
        ]
    );
    for flags in [
        &["--task=similarity"][..],
        &["--task=similarity", "--modality=text=note"],
    ] {
        assert_invalid_mapping(
            &source,
            &root.join("similarity"),
            flags,
            "--task similarity is not supported for Parquet import",
        );
    }
    fs::remove_dir_all(root).unwrap();
}

fn assert_invalid((code, stdout, stderr): (i32, String, String), message: &str) {
    assert_eq!(code, 5, "{stderr}{stdout}");
    let error = &envelope(&stdout, false)["error"];
    assert_eq!(error["code"], "INVALID_INPUT");
    assert_eq!(error["message"], message);
}

#[test]
#[rustfmt::skip]
fn validates_import_ids_and_optional_text() {
    let root = scratch();
    let source = root.join("rows.jsonl");
    let dest = root.join("out");
    for (id, shown) in [
        ("", "''"),
        (" a", "' a'"),
        ("/a", "'/a'"),
        ("a\\b", r"'a\\b'"),
        ("a/.", "'a/.'"),
        ("a/../b", "'a/../b'"),
        ("a//b", "'a//b'"),
        ("a/", "'a/'"),
        ("C:a", "'C:a'"),
        ("Z:/a", "'Z:/a'"),
        ("a\tb", r"'a\tb'"),
        ("a\u{000c}b", r"'a\x0cb'"),
        ("a\u{0085}b", r"'a\x85b'"),
        ("a\u{2028}b", r"'a\u2028b'"),
        ("a\u{2029}b", r"'a\u2029b'"),
        ("a'\t", r#""a'\t""#),
    ] {
        fs::write(&source, serde_json::json!({"id": id, "text": "x", "label": "cat"}).to_string()
            .replace('\u{85}', r"\u0085").replace('\u{2028}', r"\u2028").replace('\u{2029}', r"\u2029")).unwrap();
        assert_invalid(mapped_import(&source, &dest, &[]), &format!("invalid item_id {shown}"));
    }
    for (field, value, message) in [
        ("label", "", "row 0 item cat/a label is empty"),
        ("label", "x\u{0085}", r"row 0 item cat/a label contains a control character: 'x\x85'"),
        ("group", "x\u{000c}", r"row 0 item cat/a group contains a control character: 'x\x0c'"),
        ("split", "x\u{2029}", r"row 0 item cat/a split contains a control character: 'x\u2029'"),
    ] {
        let mut row = serde_json::json!({"id":"cat/a", "text":"x", "label":"cat"});
        row[field] = value.into();
        fs::write(&source, row.to_string().replace('\u{85}', r"\u0085").replace('\u{2029}', r"\u2029")).unwrap();
        let flag = format!("--{field}-column={field}");
        assert_invalid(mapped_import(&source, &dest, &[&flag]), message);
    }
    let parquet = root.join("rows.parquet");
    write_items(&parquet, &ItemsTable { columns: vec![
        text_column("item_id", ["0"]),
        text_column("content_sha256", ["unused"]),
        text_column("id", ["a/.."]),
        text_column("text", ["x"]),
        text_column("label", ["cat"]),
    ] }).unwrap();
    assert_invalid(mapped_import(&parquet, &dest, &["--modality=text=text"]), "invalid item_id 'a/..'");
    fs::write(&source, r#"{"id":"cat/cafe\u0301","text":"x","label":"cafe\u0301","group":"cafe\u0301"}"#).unwrap();
    assert_eq!(mapped_import(&source, &dest, &["--group-column=group"]).0, 0);
    let items = read_items(&dest.join("items.parquet")).unwrap();
    assert_eq!(items.item_ids(), ["cat/café"]);
    for field in ["label", "group_id"] {
        assert_eq!(items.text_column(field).unwrap(), ["café"]);
    }
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn inspect_rejects_invalid_stored_weight_and_split() {
    let root = scratch();
    let source = root.join("rows.csv");
    let dest = root.join("out");
    fs::write(&source, "text,label\nx,cat\n").unwrap();
    assert_eq!(mapped_import(&source, &dest, &[]).0, 0);
    let path = dest.join("items.parquet");
    let original = read_items(&path).unwrap();
    for (column, message) in [
        (
            scm_data::Column {
                name: "weight".into(),
                values: ColumnValues::Float(vec![0.0]),
            },
            "row 0 item 0 weight must be greater than 0",
        ),
        (
            text_column("split", ["dev"]),
            "row 0 item 0 split 'dev' is not one of train, val, test",
        ),
    ] {
        let mut table = original.clone();
        table.columns.push(column);
        write_items(&path, &table).unwrap();
        assert_invalid(
            run(&["--json", "dataset", "inspect", dest.to_str().unwrap()]),
            message,
        );
    }
    fs::remove_dir_all(root).unwrap();
}

#[test]
#[rustfmt::skip]
fn validates_stored_ids_labels_classes_groups_splits_and_exclusions() {
    let root = scratch();
    let source = root.join("rows.csv");
    let dest = root.join("out");
    fs::write(&source, "text,label\nx,cat\n").unwrap();
    assert_eq!(mapped_import(&source, &dest, &[]).0, 0);
    let path = dest.join("items.parquet");
    let original = read_items(&path).unwrap();
    let inspect = || run(&["--json", "dataset", "inspect", dest.to_str().unwrap()]);
    for (field, value, message) in [
        ("item_id", "e\u{301}", "item_id is not Unicode NFC: 'e\u{301}'"),
        ("item_id", "a\t", r"invalid item_id 'a\t'"),
        ("item_id", "a//b", "invalid item_id 'a//b'"),
        ("label", "e\u{301}", "row 0 item 0 label is not Unicode NFC: 'e\u{301}'"),
        ("label", "a\u{000c}", r"row 0 item 0 label contains a control character: 'a\x0c'"),
        ("group_id", "e\u{301}", "row 0 item 0 group_id is not Unicode NFC: 'e\u{301}'"),
        ("group_id", "a\u{0085}", r"row 0 item 0 group_id contains a control character: 'a\x85'"),
        ("split", "e\u{301}", "row 0 item 0 split is not Unicode NFC: 'e\u{301}'"),
        ("split", "a\u{2029}", r"row 0 item 0 split contains a control character: 'a\u2029'"),
        ("split", "other", "row 0 item 0 split 'other' is not one of train, val, test"),
    ] {
        let mut table = original.clone();
        table.columns.retain(|column| column.name != field);
        table.columns.push(text_column(field, [value]));
        write_items(&path, &table).unwrap();
        assert_invalid(inspect(), message);
    }
    write_items(&path, &original).unwrap();
    let spec_path = dest.join("dataset.json");
    let mut spec: Value = serde_json::from_slice(&fs::read(&spec_path).unwrap()).unwrap();
    for (value, message) in [
        ("e\u{301}", "class is not Unicode NFC: 'e\u{301}'"),
        ("a\u{2028}", r"class contains a control character: 'a\u2028'"),
    ] {
        spec["task"]["classes"] = serde_json::json!([value]);
        fs::write(&spec_path, spec.to_string()).unwrap();
        assert_invalid(inspect(), message);
    }
    fs::write(dest.join("excluded.txt"), "a\r\nb\rc\r").unwrap();
    assert_eq!(scm_data::dataset::read_excluded(&dest).unwrap(), ["a", "b", "c"]);
    for (value, message) in [
        ("e\u{301}\n", "item_id is not Unicode NFC: 'e\u{301}'"),
        ("a\u{2028}b\n", r"invalid item_id 'a\u2028b'"),
        ("a\t\n", r"invalid item_id 'a\t'"),
        ("a//b\n", "invalid item_id 'a//b'"),
        ("a\na\n", "excluded.txt has duplicate item ids"),
        ("b\na\n", "excluded.txt is not sorted by item_id"),
    ] {
        fs::write(dest.join("excluded.txt"), value).unwrap();
        assert_invalid(inspect(), message);
    }
    fs::remove_dir_all(root).unwrap();
}

#[cfg(unix)]
#[test]
#[rustfmt::skip]
fn folder_paths_and_symlinks() {
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::symlink;

    let root = scratch();
    let source = root.join("src");
    let class = source.join("cat");
    fs::create_dir_all(&class).unwrap();
    let dest = root.join("out");
    let import = || mapped_import(&source, &dest, &[]);
    fs::write(class.join("cafe\u{301}.jpg"), b"image").unwrap();
    fs::write(source.join("top.jpg"), b"ignored").unwrap();
    fs::create_dir(source.join(".hidden")).unwrap();
    fs::write(source.join(".hidden/asset.jpg"), b"linked").unwrap();
    symlink("../.hidden", class.join("dir")).unwrap();
    symlink("..", class.join("ancestor")).unwrap();
    fs::write(source.join(".target"), b"target").unwrap();
    symlink("../.target", class.join("link.jpg")).unwrap();
    let (code, stdout, stderr) = import();
    assert_eq!(code, 0, "{stdout}{stderr}");
    assert_eq!(envelope(&stdout, true)["warnings"], serde_json::json!(["ignored files in the dataset root: ['top.jpg']"]));
    let table = read_items(&dest.join("items.parquet")).unwrap();
    assert_eq!(table.item_ids(), ["cat/café.jpg", "cat/dir/asset.jpg", "cat/link.jpg"]);
    assert_eq!(table.text_column("image").unwrap(), ["cat/cafe\u{301}.jpg", "cat/dir/asset.jpg", "cat/link.jpg"]);
    fs::remove_dir_all(&dest).unwrap();

    let broken = class.join("broken.jpg");
    symlink("absent.jpg", &broken).unwrap();
    assert_invalid(import(), "missing file cat/broken.jpg");
    fs::remove_file(broken).unwrap();
    let outside = root.join("outside.jpg");
    fs::write(&outside, b"outside").unwrap();
    let escape = class.join("outside.jpg");
    symlink(&outside, &escape).unwrap();
    assert_invalid(import(), "path 'cat/outside.jpg' escapes the content root");
    fs::remove_file(escape).unwrap();
    let escape = source.join("outside");
    symlink(&root, &escape).unwrap();
    // The CLI redacts a $HOME prefix to `~`, so compare against the same redaction.
    let shown = scm_core::redact::Redactor::from_env().text(&escape.display().to_string(), true);
    assert_invalid(import(), &format!("path '{shown}' escapes the content root"));
    fs::remove_file(escape).unwrap();
    for alias in ["alpha", "zeta"] {
        let link = source.join(alias);
        symlink("cat", &link).unwrap();
        assert_invalid(import(), &format!("directory '{alias}' is an alias of 'cat'"));
        fs::remove_file(link).unwrap();
    }
    let invalid_name = class.join(std::ffi::OsStr::from_bytes(b"bad-\xff.dat"));
    fs::write(&invalid_name, b"invalid").unwrap();
    assert_invalid(import(), r"path 'cat/bad-\udcff.dat' is not valid Unicode");
    fs::remove_file(invalid_name).unwrap();
    fs::write(class.join("bad\t.jpg"), b"invalid").unwrap();
    assert_invalid(import(), r"invalid item_id 'cat/bad\t.jpg'");
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn import_and_inspect_segmentation_folder() {
    // One 8-bit grayscale pixel at index 0.
    const PNG: &[u8] = &[
        137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 1, 0, 0, 0, 1, 8, 0,
        0, 0, 0, 58, 126, 155, 85, 0, 0, 0, 10, 73, 68, 65, 84, 120, 156, 99, 96, 0, 0, 0, 2, 0, 1,
        72, 175, 164, 113, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130,
    ];
    let root = scratch();
    let src = root.join("source");
    let dest = root.join("segmentation");
    fs::create_dir_all(src.join("images")).unwrap();
    fs::create_dir_all(src.join("masks")).unwrap();
    fs::write(src.join("classes.json"), r#"{"0":"background"}"#).unwrap();
    fs::write(src.join("images/a.png"), PNG).unwrap();
    let args = |dest| {
        [
            "dataset",
            "import",
            src.to_str().unwrap(),
            "--task",
            "segmentation",
            "--out",
            dest,
            "--json",
        ]
    };
    let (code, stdout, stderr) = run(&args(dest.to_str().unwrap()));
    assert_eq!(code, 5, "{stderr}{stdout}");
    let err = envelope(&stdout, false);
    assert_eq!(err["error"]["code"], "INVALID_INPUT");
    assert!(
        err["error"]["message"]
            .as_str()
            .unwrap()
            .contains("masks/a.png")
    );
    assert!(!dest.exists());

    fs::write(src.join("masks/a.png"), PNG).unwrap();
    let (code, stdout, stderr) = run(&args(dest.to_str().unwrap()));
    assert_eq!(code, 0, "{stderr}{stdout}");
    assert_eq!(envelope(&stdout, true)["data"]["target"], "mask");
    let dest = dest.to_str().unwrap();
    let (code, stdout, stderr) = run(&["dataset", "inspect", dest, "--json"]);
    assert_eq!(code, 0, "{stderr}{stdout}");
    let data = &envelope(&stdout, true)["data"];
    assert_eq!(data["task"], "segmentation");
    assert_eq!(data["labels"], serde_json::json!(["background"]));
    assert_eq!(data["n_classes"], 1);
    assert_eq!(data["ignore_index"], 255);
    let (code, stdout, stderr) = run(&["sweep", dest, "--task", "segmentation", "--json"]);
    assert_eq!(code, 5, "{stderr}{stdout}");
    let error = &envelope(&stdout, false)["error"];
    assert_eq!(error["code"], "INVALID_INPUT");
    assert_eq!(error["hint"], "Run scm embed first");

    for args in [
        vec!["sweep", dest],
        vec!["embed", dest],
        vec!["train", dest],
    ] {
        let mut args = args;
        args.push("--json");
        let (code, stdout, stderr) = run(&args);
        assert!(matches!(code, 5 | 6), "{args:?} {stderr}{stdout}");
        let error = envelope(&stdout, false);
        assert!(
            matches!(
                error["error"]["code"].as_str(),
                Some("NOT_IMPLEMENTED" | "INVALID_INPUT")
            ),
            "{error}"
        );
    }
    let mut bad = PNG.to_vec();
    bad[0] ^= 1;
    fs::write(src.join("images/a.png"), bad).unwrap();
    let (code, stdout, stderr) = run(&["sweep", dest, "--pixel-features", "filters", "--json"]);
    assert_ne!(code, 0, "{stdout}{stderr}");
    assert!(
        stdout.contains("content_sha256 does not match image bytes"),
        "{stdout}{stderr}"
    );
    fs::remove_dir_all(root).unwrap();
}
