#[path = "../examples/g6_fetch.rs"]
mod g6_fetch;

use clap::Parser;
use g6_fetch::{Args, PythonRandom, fetch, fetch_with, seed_words};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::fmt::Write as _;
use std::io::{BufRead, BufReader, Write as _};
use std::net::TcpListener;
use std::{fs, path::Path, thread};

const TRAIN: &[u8] = include_bytes!("fixtures/g6_fetch/train-00000-of-00001.parquet");
const TEST: &[u8] = include_bytes!("fixtures/g6_fetch/test-00000-of-00001.parquet");
const BAD_LABEL: &[u8] = include_bytes!("fixtures/g6_fetch/bad-label.parquet");
const DUPLICATE_ID: &[u8] = include_bytes!("fixtures/g6_fetch/duplicate-id.parquet");
const TREE: &[u8] = br#"[{"path":"data/test-00000-of-00001.parquet"},{"path":"data/train-00000-of-00001.parquet"}]"#;

fn serve(responses: Vec<(&'static str, String, &'static [u8])>) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let origin = format!("http://{}", listener.local_addr().unwrap());
    thread::spawn(move || {
        for (path, head, body) in responses {
            let (mut socket, _) = listener.accept().unwrap();
            let mut lines = BufReader::new(&mut socket).lines();
            let request = lines.next().unwrap().unwrap();
            assert!(
                request.split_whitespace().nth(1).unwrap().ends_with(&path),
                "{request}"
            );
            for line in lines
                .map(Result::unwrap)
                .take_while(|line| !line.is_empty())
            {
                assert!(!line.to_ascii_lowercase().starts_with("authorization:"));
            }
            write!(
                socket,
                "HTTP/1.1 {head}\r\nConnection: close\r\nContent-Length: {}\r\n\r\n",
                body.len()
            )
            .unwrap();
            socket.write_all(body).unwrap();
        }
    });
    origin
}

fn ok(path: &'static str, body: &'static [u8]) -> (&'static str, String, &'static [u8]) {
    (path, "200 OK".into(), body)
}

fn fixture_fetch(dest: &Path, flags: &[&str], train: &[u8], test: &[u8]) -> std::path::PathBuf {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR"));
    let args = Args::parse_from(std::iter::once("g6_fetch").chain(flags.iter().copied()));
    fetch_with(dest, &args, repo, |route| {
        Ok(match route {
            route if route.ends_with("/data") => TREE,
            route if route.ends_with("/train-00000-of-00001.parquet") => train,
            route if route.ends_with("/test-00000-of-00001.parquet") => test,
            _ => panic!("unexpected route {route}"),
        })
    })
    .unwrap()
}

#[test]
fn python_parity() {
    parity(&[], "expected_full");
    parity(&["--seed", "3"], "expected_full");
    parity(
        &["--classes", "2", "--per-class", "4", "--seed", "3"],
        "expected_subset",
    );
}

fn parity(flags: &[&str], golden: &str) {
    let workspace = tempfile::tempdir().unwrap();
    let root = fixture_fetch(workspace.path(), flags, TRAIN, TEST);
    let expected = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/g6_fetch")
        .join(golden);
    for name in ["holdout.json", "source.json"] {
        assert_eq!(
            fs::read(root.join(name)).unwrap(),
            fs::read(expected.join(name)).unwrap()
        );
    }
    let mut hashes = String::new();
    for path in image_paths(&root) {
        let relative = path
            .strip_prefix(&root)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        writeln!(
            hashes,
            "{:x}  {relative}",
            Sha256::digest(fs::read(path).unwrap())
        )
        .unwrap();
    }
    assert_eq!(
        hashes,
        fs::read_to_string(expected.join("images.sha256")).unwrap()
    );
}

fn image_paths(root: &Path) -> Vec<std::path::PathBuf> {
    let mut files = Vec::new();
    for class in root.join("images").read_dir().unwrap() {
        files.extend(
            class
                .unwrap()
                .path()
                .read_dir()
                .unwrap()
                .map(|file| file.unwrap().path()),
        );
    }
    files.sort();
    files
}

#[test]
fn python_samples() {
    // python3: random.Random(seed).sample(range(n), k)
    for (n, seed, expected) in [
        (10, "0", &[6, 9, 0, 2][..]),
        (100, "3", &[30, 75, 69, 16, 47, 77]),
        (
            300,
            "1099511627783",
            &[292, 243, 128, 64, 264, 192, 266, 185],
        ),
        (22, "42", &[20, 3, 0, 8, 7]),
        (9, "7", &[]),
        (5, "7", &[2, 1, 3, 0, 4]),
    ] {
        assert_eq!(
            PythonRandom::new(&seed_words(seed).unwrap().1)
                .sample((0..n).collect(), expected.len()),
            expected
        );
    }
}

#[test]
fn subset_budgets_and_order() {
    let workspace = tempfile::tempdir().unwrap();
    let train = include_bytes!("fixtures/g6_fetch/subset-train.parquet");
    let test = include_bytes!("fixtures/g6_fetch/subset-test.parquet");
    // CPython samples range(5) in train/test order for each of labels 0 and 1.
    for (seed, abyssinian, bulldog) in [
        (
            0,
            "test2 test3 train0 train3 train4",
            "test1 test2 train1 train2 train3",
        ),
        (
            3,
            "test3 test4 train1 train3 train4",
            "test0 test3 train0 train2 train4",
        ),
    ] {
        let dest = workspace.path().join(seed.to_string());
        let mut flags = vec!["--classes", "2", "--per-class", "5"];
        if seed != 0 {
            flags.extend(["--seed", "3"]);
        }
        let root = fixture_fetch(&dest, &flags, train, test);
        let expected: Vec<_> = ["abyssinian", "american_bulldog"]
            .into_iter()
            .zip([abyssinian, bulldog])
            .flat_map(|(label, names)| {
                names
                    .split_whitespace()
                    .map(move |name| format!("{label}/{name}.png"))
            })
            .collect();
        assert_subset(&root, seed, 2, &expected);
    }
}

#[test]
fn subset_keeps_small_pools() {
    let workspace = tempfile::tempdir().unwrap();
    let expected = [
        "abyssinian/café.png",
        "abyssinian/cat.jpg",
        "abyssinian/cat3.png",
        "abyssinian/cat4.png",
        "american_bulldog/dog.png",
    ]
    .map(String::from);
    let root = fixture_fetch(workspace.path(), &["--classes", "2"], TRAIN, TEST);
    assert_subset(&root, 0, 2, &expected);
    for name in ["holdout.json", "source.json"] {
        assert!(read_json(&root, name).get("per_class").is_none());
    }

    let mut expected = expected.to_vec();
    expected.push("american_pit_bull_terrier/terrier.png".into());
    let dest = workspace.path().join("oversized");
    let root = fixture_fetch(&dest, &["--classes", "4", "--per-class", "99"], TRAIN, TEST);
    assert_subset(&root, 0, 4, &expected);

    let dest = workspace.path().join("per-class-only");
    let root = fixture_fetch(&dest, &["--per-class", "99"], TRAIN, TEST);
    let holdout = read_json(&root, "holdout.json");
    assert_eq!(holdout["selection"], "seeded_per_class");
    assert_eq!(holdout["n_classes"], 37);
    assert_eq!(holdout["items"].as_array().unwrap().len(), expected.len());
}

fn read_json(root: &Path, name: &str) -> Value {
    serde_json::from_slice(&fs::read(root.join(name)).unwrap()).unwrap()
}

fn assert_subset(root: &Path, seed: u64, classes: u64, expected: &[String]) {
    let holdout = read_json(root, "holdout.json");
    for sidecar in [&holdout, &read_json(root, "source.json")] {
        assert_eq!(sidecar["selection"], "seeded_per_class");
        assert_eq!(sidecar["n_classes"], classes);
        assert_eq!(sidecar["seed"], seed);
    }
    let ids: Vec<_> = holdout["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item["item_id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, expected);
    let paths = image_paths(root);
    assert_eq!(
        paths,
        expected
            .iter()
            .map(|id| root.join("images").join(id))
            .collect::<Vec<_>>()
    );
}

#[test]
fn guards() {
    let workspace = tempfile::tempdir().unwrap();
    let dest = workspace.path();
    let repo = Path::new(env!("CARGO_MANIFEST_DIR"));
    let args = Args::parse_from(["g6_fetch"]);
    let check = |path: &Path, expected: &str| {
        let error = fetch("", path, &args, repo).unwrap_err().to_string();
        assert!(error.contains(expected), "{error}");
    };
    check(&repo.join("unused-cache"), "inside the repo");
    for (flag, value, expected) in [
        ("--classes", "0", "--classes must be from 1 to 37"),
        ("--classes", "38", "--classes must be from 1 to 37"),
        ("--per-class", "0", "--per-class must be >= 1"),
        ("--seed", "-1", "--seed must be >= 0"),
        (
            "--seed",
            "nope",
            "argument --seed: invalid int value: 'nope'",
        ),
    ] {
        let args = Args::parse_from(["g6_fetch", flag, value]);
        let error = fetch_with::<&[u8]>(dest, &args, repo, |route| {
            panic!("unexpected route {route}")
        })
        .unwrap_err();
        assert_eq!(error.to_string(), expected);
    }
    fs::create_dir_all(dest.join("oxford-iiit-pet/images/old")).unwrap();
    check(dest, "pass --force");
}

#[test]
fn http_errors() {
    let workspace = tempfile::tempdir().unwrap();
    let repo = Path::new(env!("CARGO_MANIFEST_DIR"));
    let args = Args::parse_from(["g6_fetch"]);
    let missing = |path| (path, "404 Not Found".into(), &b""[..]);
    for (responses, expected) in [
        (vec![missing("/data")], "/data: HTTP 404"),
        (
            vec![ok("/data", TREE), missing("train-00000-of-00001.parquet")],
            "train-00000-of-00001.parquet: HTTP 404",
        ),
    ] {
        let error = fetch(&serve(responses), workspace.path(), &args, repo).unwrap_err();
        assert!(error.to_string().contains(expected), "{error}");
    }
}

#[test]
fn downloads_over_http() {
    let workspace = tempfile::tempdir().unwrap();
    let repo = Path::new(env!("CARGO_MANIFEST_DIR"));
    let args = Args::parse_from(["g6_fetch"]);
    let origin = serve(vec![
        ok("/data", TREE),
        ok("train-00000-of-00001.parquet", TRAIN),
        ok("test-00000-of-00001.parquet", TEST),
    ]);
    let root = fetch(&origin, workspace.path(), &args, repo).unwrap();
    let expected = repo.join("tests/fixtures/g6_fetch/expected_full/source.json");
    assert_eq!(
        fs::read(root.join("source.json")).unwrap(),
        fs::read(expected).unwrap()
    );
}

#[test]
fn rejects_bad_labels_and_duplicate_ids() {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR"));
    let args = Args::parse_from(["g6_fetch"]);
    for (train, expected) in [
        (BAD_LABEL, "label 37 is outside 0..36"),
        (DUPLICATE_ID, "duplicate item_id abyssinian/cat.jpg"),
    ] {
        let workspace = tempfile::tempdir().unwrap();
        let error = fetch_with(workspace.path(), &args, repo, |route| {
            Ok(match route {
                route if route.ends_with("/data") => TREE,
                route if route.ends_with("/train-00000-of-00001.parquet") => train,
                _ => panic!("unexpected route {route}"),
            })
        })
        .unwrap_err();
        assert!(error.to_string().contains(expected), "{error}");
    }
}
