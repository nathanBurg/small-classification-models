//! `scm encoders list` against the packaged registry. No `ort` feature.

use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::Value;

fn registry() -> String {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../contracts/encoders.json")
        .display()
        .to_string()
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

#[test]
fn list_prints_the_registry_in_order() {
    let registry = registry();
    let (code, stdout, stderr) = run(&["encoders", "list", "--registry", &registry]);
    assert_eq!(code, 0, "{stderr}{stdout}");
    let mut lines = stdout.lines();
    assert_eq!(lines.next(), Some("name\tmodality\tdim"));
    let rows: Vec<&str> = lines.collect();
    assert_eq!(rows.len(), 10, "{stdout}");
    assert!(rows[0].starts_with("dinov2-small\timage\t"), "{stdout}");
    assert!(rows.iter().any(|row| row.starts_with("minilm-l6\ttext\t")));
    assert!(stderr.is_empty());
}

#[test]
fn list_filters_by_modality() {
    let registry = registry();
    let (code, stdout, stderr) = run(&[
        "encoders",
        "list",
        "--modality",
        "text",
        "--registry",
        &registry,
    ]);
    assert_eq!(code, 0, "{stderr}{stdout}");
    let rows: Vec<&str> = stdout.lines().skip(1).collect();
    assert_eq!(rows, ["minilm-l6\ttext\t384", "e5-small-v2\ttext\t384"]);
}

#[test]
fn list_json_matches_python_fields() {
    let registry = registry();
    let (code, stdout, stderr) = run(&["--json", "encoders", "list", "--registry", &registry]);
    assert_eq!(code, 0, "{stderr}{stdout}");
    let envelope: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(envelope["success"], true);
    assert_eq!(envelope["data"]["command"], "encoders.list");
    let rows = envelope["data"]["encoders"].as_array().unwrap();
    assert_eq!(rows.len(), 10);
    let mini = rows.iter().find(|row| row["name"] == "minilm-l6").unwrap();
    assert_eq!(mini["modality"], "text");
    assert_eq!(mini["model_id"], "sentence-transformers/all-MiniLM-L6-v2");
    assert_eq!(mini["revision"], "1110a243fdf4706b3f48f1d95db1a4f5529b4d41");
    assert_eq!(mini["pooling"], "mean");
    assert_eq!(mini["dim"], 384);
    assert_eq!(mini["license"], "apache-2.0");
    assert_eq!(mini["gated"], false);
    assert_eq!(mini["backends"], serde_json::json!(["transformers", "ort"]));
    assert!(mini.get("backend").is_none());
}

#[test]
fn pull_unknown_tabular_and_a_local_file() {
    let registry = registry();
    let secret = "hf_fake_token_value";
    let (code, stdout, stderr) = Command::new(env!("CARGO_BIN_EXE_scm"))
        .args([
            "--json",
            "encoders",
            "pull",
            "no-such",
            "--registry",
            &registry,
        ])
        .env("HF_TOKEN", secret)
        .output()
        .map(|output| {
            (
                output.status.code().unwrap_or(1),
                String::from_utf8(output.stdout).unwrap(),
                String::from_utf8(output.stderr).unwrap(),
            )
        })
        .unwrap();
    assert_eq!(code, 5, "{stderr}{stdout}");
    let body: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(body["success"], false);
    assert_eq!(body["error"]["code"], "INVALID_INPUT");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("unknown encoder")
    );
    assert!(!stdout.contains(secret), "{stdout}");
    assert!(!stderr.contains(secret), "{stderr}");

    let dest = std::env::temp_dir().join(format!("scm-pull-tab-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dest);
    let (code, stdout, stderr) = Command::new(env!("CARGO_BIN_EXE_scm"))
        .args([
            "--json",
            "encoders",
            "pull",
            "tabular-passthrough",
            "--registry",
            &registry,
            "--out",
            dest.to_str().unwrap(),
        ])
        .env("HF_TOKEN", secret)
        .env_remove("SCM_ENCODER_SRC")
        .output()
        .map(|output| {
            (
                output.status.code().unwrap_or(1),
                String::from_utf8(output.stdout).unwrap(),
                String::from_utf8(output.stderr).unwrap(),
            )
        })
        .unwrap();
    assert_eq!(code, 0, "{stderr}{stdout}");
    let body: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(body["data"]["command"], "encoders.pull");
    assert_eq!(body["data"]["downloaded"], false);
    assert_eq!(body["data"]["files"], serde_json::json!([]));
    assert!(!stdout.contains(secret) && !stderr.contains(secret));

    let fixture = std::env::temp_dir().join(format!("scm-pull-src-{}", std::process::id()));
    let out = std::env::temp_dir().join(format!("scm-pull-out-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&fixture);
    let _ = std::fs::remove_dir_all(&out);
    std::fs::create_dir_all(&fixture).unwrap();
    std::fs::write(fixture.join("tokenizer.json"), "{\"ok\":true}\n").unwrap();
    let custom = std::env::temp_dir().join(format!("scm-pull-reg-{}.json", std::process::id()));
    std::fs::write(
        &custom,
        r#"{"encoders":[{"schema_version":1,"name":"toy","modality":"text","model_id":"org/toy","revision":"0123456789abcdef0123456789abcdef01234567","pooling":"mean","dim":4,"dtype":"float32","backends":["transformers"],"license":"apache-2.0","gated":false}]}"#,
    )
    .unwrap();
    let (code, stdout, stderr) = Command::new(env!("CARGO_BIN_EXE_scm"))
        .args([
            "--json",
            "encoders",
            "pull",
            "toy",
            "--registry",
            custom.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
        ])
        .env("HF_TOKEN", secret)
        .env("SCM_ENCODER_SRC", fixture.as_os_str())
        .output()
        .map(|output| {
            (
                output.status.code().unwrap_or(1),
                String::from_utf8(output.stdout).unwrap(),
                String::from_utf8(output.stderr).unwrap(),
            )
        })
        .unwrap();
    assert_eq!(code, 0, "{stderr}{stdout}");
    let body: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(body["data"]["downloaded"], true);
    assert_eq!(body["data"]["files"], serde_json::json!(["tokenizer.json"]));
    assert_eq!(
        std::fs::read_to_string(out.join("tokenizer.json")).unwrap(),
        "{\"ok\":true}\n"
    );
    assert!(!stdout.contains(secret) && !stderr.contains(secret));

    let gated = std::env::temp_dir().join(format!("scm-pull-gated-{}.json", std::process::id()));
    std::fs::write(
        &gated,
        r#"{"encoders":[{"schema_version":1,"name":"toy","modality":"text","model_id":"org/toy","revision":"0123456789abcdef0123456789abcdef01234567","pooling":"mean","dim":4,"dtype":"float32","backends":["transformers"],"license":"apache-2.0","gated":true}]}"#,
    )
    .unwrap();
    let (code, stdout, stderr) = Command::new(env!("CARGO_BIN_EXE_scm"))
        .args([
            "--json",
            "encoders",
            "pull",
            "toy",
            "--registry",
            gated.to_str().unwrap(),
        ])
        .env_remove("HF_TOKEN")
        .output()
        .map(|output| {
            (
                output.status.code().unwrap_or(1),
                String::from_utf8(output.stdout).unwrap(),
                String::from_utf8(output.stderr).unwrap(),
            )
        })
        .unwrap();
    assert_eq!(code, 5, "{stderr}{stdout}");
    let body: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(body["error"]["code"], "INVALID_INPUT");
    assert_eq!(body["error"]["message"], "HF_TOKEN is not set");
    assert!(!stdout.contains(secret) && !stderr.contains(secret));
}

#[test]
fn pull_rejects_a_path_shaped_encoder_name() {
    let parent = std::env::temp_dir().join(format!("scm-pull-name-{}", std::process::id()));
    let cache = parent.join("cache");
    let fixture = parent.join("src");
    let registry = parent.join("evil.json");
    let _ = std::fs::remove_dir_all(&parent);
    std::fs::create_dir_all(&fixture).unwrap();
    std::fs::write(
        fixture.join("tokenizer.json"),
        b"{}
",
    )
    .unwrap();
    std::fs::write(
        &registry,
        r#"{"encoders":[{"schema_version":1,"name":"../evil","modality":"text","model_id":"org/toy","revision":"0123456789abcdef0123456789abcdef01234567","pooling":"mean","dim":4,"dtype":"float32","backends":["transformers"],"license":"apache-2.0","gated":false}]}"#,
    )
    .unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_scm"))
        .args([
            "--json",
            "encoders",
            "pull",
            "../evil",
            "--registry",
            registry.to_str().unwrap(),
        ])
        .env("SCM_ENCODERS_DIR", &cache)
        .env("SCM_ENCODER_SRC", &fixture)
        .env_remove("HF_TOKEN")
        .output()
        .unwrap();
    let stdout = String::from_utf8(output.stdout).unwrap();
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert_eq!(output.status.code(), Some(5), "{stderr}{stdout}");
    let body: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(body["error"]["code"], "INVALID_INPUT");
    assert!(!parent.join("evil").exists());
    assert!(!cache.exists());
    let _ = std::fs::remove_dir_all(&parent);
}

const HUB_TOKEN: &str = "hf_fake_hub_token";
const HUB_BYTES: &str = "hub-bytes";

fn mock_hub<B: AsRef<[u8]> + Send + 'static>(
    responses: Vec<(u16, Option<String>, B)>,
) -> (String, Arc<Mutex<Vec<String>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    let requests = Arc::new(Mutex::new(Vec::new()));
    let recorded = Arc::clone(&requests);
    std::thread::spawn(move || {
        for (status, location, body) in responses {
            let (mut stream, _) = listener.accept().unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            let mut reader = BufReader::new(&stream);
            let mut head = String::new();
            while !head.ends_with("\r\n\r\n") {
                assert_ne!(reader.read_line(&mut head).unwrap(), 0);
            }
            recorded.lock().unwrap().push(head);
            let location = location.map_or_else(String::new, |url| format!("Location: {url}\r\n"));
            let body = body.as_ref();
            write!(
                stream,
                "HTTP/1.1 {status} Mock\r\nConnection: close\r\nContent-Length: {}\r\n{location}\r\n",
                body.len()
            )
            .unwrap();
            stream.write_all(body).unwrap();
        }
    });
    (endpoint, requests)
}

const TOY: &str = r#"{"encoders":[{"schema_version":1,"name":"toy","modality":"text","model_id":"org/toy","revision":"0123456789abcdef0123456789abcdef01234567","pooling":"mean","dim":4,"dtype":"float32","backends":["transformers"],"license":"apache-2.0","gated":false}]}"#;
// The same encoder with an ONNX pin: model.onnx must be exactly 8 bytes.
const TOY_PINNED: &str = r#"{"encoders":[{"schema_version":1,"name":"toy","modality":"text","model_id":"org/toy","revision":"0123456789abcdef0123456789abcdef01234567","onnx":{"repo":"org/toy-onnx","revision":"0123456789abcdef0123456789abcdef01234567","files":[{"path":"model.onnx","sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","size":8}]},"pooling":"mean","dim":4,"dtype":"float32","backends":["transformers"],"license":"apache-2.0","gated":false}]}"#;

fn hub_pull(out: &Path, endpoint: &str, token: Option<&str>, code: i32) -> Value {
    hub_pull_with(TOY, out, endpoint, token, code)
}

fn hub_pull_with(
    registry_json: &str,
    out: &Path,
    endpoint: &str,
    token: Option<&str>,
    code: i32,
) -> Value {
    let registry = out.parent().unwrap().join("reg.json");
    std::fs::write(&registry, registry_json).unwrap();
    let mut command = Command::new(env!("CARGO_BIN_EXE_scm"));
    command
        .args(["--json", "encoders", "pull", "toy", "--registry"])
        .arg(registry)
        .arg("--out")
        .arg(out)
        .env("HF_ENDPOINT", endpoint)
        .env_remove("SCM_ENCODER_SRC")
        .env("NO_PROXY", "127.0.0.1")
        .env_remove("HF_TOKEN");
    if let Some(token) = token {
        command.env("HF_TOKEN", token);
    }
    let output = command.output().unwrap();
    let stdout = String::from_utf8(output.stdout).unwrap();
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(!stdout.contains(HUB_TOKEN) && !stderr.contains(HUB_TOKEN));
    assert_eq!(output.status.code(), Some(code), "{stderr}{stdout}");
    assert!(std::fs::read_dir(out).unwrap().all(|entry| {
        !entry
            .unwrap()
            .file_name()
            .to_string_lossy()
            .starts_with(".pull-")
    }));
    serde_json::from_str(&stdout).unwrap()
}

fn authorization(head: &str) -> Option<&str> {
    head.lines()
        .filter_map(|line| line.split_once(':'))
        .find_map(|(name, value)| {
            name.eq_ignore_ascii_case("authorization")
                .then(|| value.trim())
        })
}

#[test]
fn pull_hub_downloads_pinned_file_with_token() {
    let (endpoint, requests) = mock_hub(vec![(200, None, HUB_BYTES)]);
    let root = tempfile::tempdir().unwrap();
    let out = root.path().join("out");
    let body = hub_pull(&out, &format!(" {endpoint}/// "), Some(HUB_TOKEN), 0);
    assert_eq!(body["data"]["downloaded"], true);
    assert_eq!(body["data"]["files"], serde_json::json!(["tokenizer.json"]));
    assert_eq!(
        std::fs::read(out.join("tokenizer.json")).unwrap(),
        HUB_BYTES.as_bytes()
    );
    let requests = requests.lock().unwrap();
    assert_eq!(requests.len(), 1);
    assert_eq!(
        requests[0].lines().next(),
        Some(
            "GET /org/toy/resolve/0123456789abcdef0123456789abcdef01234567/tokenizer.json HTTP/1.1"
        )
    );
    assert_eq!(
        authorization(&requests[0]),
        Some("Bearer hf_fake_hub_token")
    );
}

#[test]
fn pull_hub_redirects_keep_auth_only_on_the_original_origin() {
    let (cdn, cdn_requests) = mock_hub(vec![(200, None, HUB_BYTES)]);
    let (endpoint, requests) = mock_hub(vec![
        (302, Some("/cdn/blob2".into()), ""),
        (302, Some(format!("{cdn}/cdn/blob")), ""),
    ]);
    let root = tempfile::tempdir().unwrap();
    let out = root.path().join("out");
    hub_pull(&out, &endpoint, Some(HUB_TOKEN), 0);
    let requests = requests.lock().unwrap();
    let cdn_requests = cdn_requests.lock().unwrap();
    assert_eq!(requests.len(), 2);
    assert_eq!(cdn_requests.len(), 1);
    assert_eq!(
        authorization(&requests[0]),
        Some("Bearer hf_fake_hub_token")
    );
    assert_eq!(requests[1].lines().next(), Some("GET /cdn/blob2 HTTP/1.1"));
    assert_eq!(authorization(&requests[1]), authorization(&requests[0]));
    assert_eq!(
        cdn_requests[0].lines().next(),
        Some("GET /cdn/blob HTTP/1.1")
    );
    assert_eq!(authorization(&cdn_requests[0]), None);
    assert_eq!(
        std::fs::read(out.join("tokenizer.json")).unwrap(),
        HUB_BYTES.as_bytes()
    );
}

#[test]
fn pull_hub_errors_preserve_existing_files() {
    let root = tempfile::tempdir().unwrap();
    let kept = root.path().join("kept");
    std::fs::create_dir(&kept).unwrap();
    let file = kept.join("tokenizer.json");
    std::fs::write(&file, b"good-file").unwrap();
    let check = |endpoint: &str, token, expected: &str| {
        let body = hub_pull(&kept, endpoint, token, 5);
        assert_eq!(body["error"]["code"], "INVALID_INPUT");
        let message = body["error"]["message"].as_str().unwrap();
        assert!(message.contains(expected), "{message}");
        assert_eq!(std::fs::read(&file).unwrap(), b"good-file");
    };
    for (status, token, expected) in [
        (401, Some(HUB_TOKEN), "Hub authentication failed"),
        (401, None, "is private or gated; set HF_TOKEN"),
        (403, Some(HUB_TOKEN), "access denied by the Hub"),
        (404, Some(HUB_TOKEN), "was not found on the Hub"),
        (500, Some(HUB_TOKEN), "the Hub returned HTTP 500"),
    ] {
        let (endpoint, _) = mock_hub(vec![(status, None, "")]);
        check(&endpoint, token, expected);
    }
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let offline = format!("http://{}", listener.local_addr().unwrap());
    drop(listener);
    check(&offline, Some(HUB_TOKEN), "could not reach the Hub");
}

#[test]
fn pull_hub_caps_the_body_at_the_pinned_size() {
    let body: &'static str = Box::leak("x".repeat(64).into_boxed_str());
    let (endpoint, _) = mock_hub(vec![(200, None, body)]);
    let root = tempfile::tempdir().unwrap();
    let out = root.path().join("out");
    std::fs::create_dir(&out).unwrap();
    let body = hub_pull_with(TOY_PINNED, &out, &endpoint, Some(HUB_TOKEN), 5);
    let message = body["error"]["message"].as_str().unwrap();
    // The 8-byte pin lets the download stop after 9 bytes instead of all 64.
    assert!(message.contains("size mismatch"), "{message}");
    assert!(message.contains("got 9 bytes"), "{message}");
    assert!(!out.join("model.onnx").exists());
}

#[test]
fn pull_hub_refuses_a_redirect_that_carries_the_token() {
    let location = format!("/cdn/blob?t={HUB_TOKEN}");
    let (endpoint, requests) = mock_hub(vec![(302, Some(location), ""), (200, None, HUB_BYTES)]);
    let root = tempfile::tempdir().unwrap();
    let out = root.path().join("out");
    std::fs::create_dir(&out).unwrap();
    let body = hub_pull(&out, &endpoint, Some(HUB_TOKEN), 5);
    let message = body["error"]["message"].as_str().unwrap();
    assert!(message.contains("Hub URL contains HF_TOKEN"), "{message}");
    assert_eq!(requests.lock().unwrap().len(), 1);
    assert!(!out.join("tokenizer.json").exists());
}

#[test]
fn pull_hub_omits_auth_without_token() {
    let (endpoint, requests) = mock_hub(vec![(200, None, HUB_BYTES)]);
    let root = tempfile::tempdir().unwrap();
    let out = root.path().join("out");
    hub_pull(&out, &endpoint, None, 0);
    assert_eq!(authorization(&requests.lock().unwrap()[0]), None);
}

#[test]
fn unknown_modality_is_invalid_input() {
    let registry = registry();
    let (code, stdout, stderr) = run(&[
        "--json",
        "encoders",
        "list",
        "--modality",
        "nope",
        "--registry",
        &registry,
    ]);
    assert_eq!(code, 5, "{stderr}{stdout}");
    let envelope: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(envelope["success"], false);
    assert_eq!(envelope["error"]["code"], "INVALID_INPUT");
    assert_eq!(envelope["error"]["message"], "unknown modality 'nope'");
    assert_eq!(
        envelope["error"]["hint"],
        "Modality must be image, text, audio, tabular, or multimodal"
    );
    assert!(stderr.is_empty());
}

fn isolated(dir: &Path, endpoint: &str) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_scm"));
    cmd.current_dir(dir)
        .env("HOME", dir)
        .env("SCM_HOME", dir.join("scm"))
        .env_remove("HF_TOKEN")
        .env_remove("HUGGING_FACE_HUB_TOKEN")
        .env_remove("SCM_ENCODERS_JSON")
        .env_remove("SCM_ENCODERS_DIR")
        .env_remove("SCM_ENCODER_SRC")
        .env_remove("SCM_CACHE_DIR")
        .env("HF_ENDPOINT", endpoint)
        .env("NO_PROXY", "127.0.0.1");
    cmd
}

#[track_caller]
fn json_result(cmd: &mut Command, code: i32) -> Value {
    let output = cmd.arg("--json").output().unwrap();
    assert_eq!(output.status.code(), Some(code), "{output:?}");
    serde_json::from_slice(&output.stdout).unwrap()
}

#[test]
fn standalone_registry_and_explicit_overrides() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let cmd = || isolated(root, "http://127.0.0.1:1");
    let show = json_result(cmd().args(["encoders", "show", "dinov2-small"]), 0);
    let mut spec: scm_core::EncoderSpec =
        serde_json::from_value(show["data"]["encoder"].clone()).unwrap();
    assert_eq!(spec.model_id, "facebook/dinov2-small");
    let user = root.join("scm/encoders.json");
    spec.dim = 1;
    scm_encoders::upsert_encoder(&user, &spec).unwrap();
    spec.name = "user-image".into();
    scm_encoders::upsert_encoder(&user, &spec).unwrap();
    let list = json_result(cmd().args(["encoders", "list"]), 0);
    let rows = list["data"]["encoders"].as_array().unwrap();
    assert!(rows.iter().any(|row| row["name"] == "user-image"));
    assert_eq!(
        rows.iter()
            .filter(|row| row["name"] == "dinov2-small")
            .count(),
        1
    );
    assert_eq!(rows[0]["dim"], 384);

    for flag in [None, Some("flag.json")] {
        let mut list = cmd();
        list.args(["encoders", "list"])
            .env("SCM_ENCODERS_JSON", "env.json");
        if let Some(path) = flag {
            list.args(["--registry", path]);
        }
        let error = json_result(&mut list, 4);
        let path = flag.unwrap_or("env.json");
        assert_eq!(
            error["error"]["message"],
            format!("encoder registry not found: {path}")
        );
    }
}

#[cfg(all(feature = "ort", not(windows)))]
fn text_dataset() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../scm-data/tests/fixtures/oracle/regression")
}

#[cfg(all(feature = "ort", not(windows)))]
#[test]
fn standalone_pull_and_embed_enforce_the_bundled_pins() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let (endpoint, requests) = mock_hub(vec![(200, None, HUB_BYTES); 2]);
    let cmd = || isolated(root, &endpoint);
    let dataset = text_dataset();
    for args in [
        &["encoders", "pull", "minilm-l6"][..],
        &["embed", dataset.to_str().unwrap(), "--encoder", "minilm-l6"],
    ] {
        let err = json_result(cmd().args(args), 5);
        assert!(
            err["error"]["message"]
                .as_str()
                .unwrap()
                .contains("ONNX size mismatch for model.onnx")
        );
    }
    let requests = requests.lock().unwrap();
    assert_eq!(requests.len(), 2);
    assert!(requests[0].starts_with("GET /nathanb1/scm-minilm-l6-onnx/resolve/"));
    assert_eq!(requests[0].lines().next(), requests[1].lines().next());
    let cached = root.join(".cache/scm/encoders/minilm-l6/model.onnx");
    assert!(!cached.exists());
}

#[test]
fn anonymous_pull_and_encoder_denials_explain_hf_token() {
    let root = tempfile::tempdir().unwrap();
    let (endpoint, requests) = mock_hub(vec![(401, None, ""), (403, None, "")]);
    for args in [
        &["hub", "pull", "org/model", "--out", "model"][..],
        &["encoders", "add", "hf:org/toy"],
    ] {
        let out = isolated(root.path(), &endpoint)
            .args(args)
            .output()
            .unwrap();
        assert!(!out.status.success());
        let error = String::from_utf8(out.stderr).unwrap();
        assert!(
            error.contains("private or gated") && error.contains("HF_TOKEN"),
            "{error}"
        );
    }
    let requests = requests.lock().unwrap();
    assert_eq!(requests.len(), 2);
    assert!(requests.iter().all(|head| authorization(head).is_none()));
}

mod external_data {
    use super::*;
    use serde_json::json;
    use std::fs;

    const SHA: &str = "0123456789abcdef0123456789abcdef01234567";
    const GRAPH: &str = "onnx/model.onnx";
    const DATA: &str = "onnx/model.onnx_data";
    const ONNX: &[u8] = include_bytes!("../../scm-encoders/tests/fixtures/tiny-external.onnx");
    const TOKENIZER: &[u8] = include_bytes!("../../scm-encoders/tests/fixtures/tokenizer.json");
    const POOL: &str = r#"{"word_embedding_dimension":2,"pooling_mode_mean_tokens":true}"#;
    const CONFIG: &str = r#"{"max_position_embeddings":16}"#;
    // The external fixture stores tiny.onnx's W matrix (0.5, -0.25) in this file.
    const WEIGHTS: &[u8] = &[0, 0, 0, 63, 0, 0, 128, 190];

    fn add(root: &Path, endpoint: &str, success: bool) -> Value {
        let output = isolated(root, endpoint)
            .args(["--json", "encoders", "add", "hf:org/toy"])
            .output()
            .unwrap();
        assert_eq!(output.status.success(), success, "{output:?}");
        serde_json::from_slice(&output.stdout).unwrap()
    }

    #[cfg(all(feature = "ort", not(windows)))]
    fn embed(root: &Path, endpoint: &str, encoder: &str, local: Option<(&Path, &Path)>) {
        let dataset = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../scm-data/tests/fixtures/oracle/classification");
        let mut cmd = isolated(root, endpoint);
        cmd.arg("embed").arg(dataset).args(["--encoder", encoder]);
        if let Some((registry, dir)) = local {
            cmd.arg("--registry")
                .arg(registry)
                .arg("--model-dir")
                .arg(dir);
        }
        let output = cmd.output().unwrap();
        assert!(output.status.success(), "{output:?}");
        let body: Value = serde_json::from_slice(&output.stdout).unwrap();
        assert!(body["data"]["n_embedded"].as_u64().unwrap() > 0);
    }

    fn paths() -> Vec<String> {
        [
            "config.json",
            "1_Pooling/config.json",
            "tokenizer.json",
            GRAPH,
            DATA,
            "onnx/model_fp16.onnx",
            "onnx/model_fp16.onnx_data",
            "model.onnx_data",
        ]
        .map(String::from)
        .into()
    }

    fn snapshot(paths: &[String]) -> scm_encoders::Snapshot<'_> {
        scm_encoders::Snapshot {
            repo: "org/toy",
            revision: SHA,
            license: "mit",
            gated: false,
            paths,
            configs: scm_encoders::StConfigs {
                model: Some(CONFIG),
                pooling: Some(POOL),
                ..Default::default()
            },
            onnx_bytes: ONNX,
            tokenizer_bytes: TOKENIZER,
        }
    }

    fn model_info() -> Vec<u8> {
        json!({"sha":SHA,"siblings":paths().iter().map(|p|json!({"rfilename":p})).collect::<Vec<_>>()})
            .to_string().into_bytes()
    }

    fn serve_snapshot() -> (String, Arc<Mutex<Vec<String>>>) {
        let bodies = [
            model_info(),
            CONFIG.into(),
            POOL.into(),
            TOKENIZER.into(),
            ONNX.into(),
            WEIGHTS.into(),
        ];
        mock_hub(bodies.map(|body| (200, None, body)).into())
    }

    #[test]
    fn rejected_add_removes_downloads_and_new_cache_directories() {
        let root = tempfile::tempdir().unwrap();
        let invalid_pool = r#"{"pooling_mode_max_tokens":true}"#;
        let bodies = [
            model_info(),
            CONFIG.into(),
            invalid_pool.into(),
            TOKENIZER.into(),
            ONNX.into(),
        ];
        let (endpoint, _) = mock_hub(bodies.map(|body| (200, None, body)).into());
        let output = isolated(root.path(), &endpoint)
            .args(["--json", "encoders", "add", "hf:org/toy"])
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(5), "{output:?}");
        let body: Value = serde_json::from_slice(&output.stdout).unwrap();
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap()
                .contains("unsupported sentence-transformers pooling")
        );
        assert!(!root.path().join(".cache").exists());
        assert!(!root.path().join("scm/encoders.json").exists());
    }

    #[test]
    fn failed_registry_write_restores_previous_cache_tree() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let cache = root.join(".cache/scm/encoders");
        let dir = cache.join("hf-org--toy");
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("config.json"), "previous config").unwrap();
        // A directory at the registry path makes its final rename fail, even as root.
        fs::create_dir_all(root.join("scm/encoders.json")).unwrap();

        let (endpoint, requests) = serve_snapshot();
        add(root, &endpoint, false);
        assert_eq!(requests.lock().unwrap().len(), 6);
        assert_eq!(
            fs::read(dir.join("config.json")).unwrap(),
            b"previous config"
        );
        assert_eq!(fs::read_dir(dir).unwrap().count(), 1);
        assert_eq!(fs::read_dir(cache).unwrap().count(), 1);
    }

    #[test]
    fn add_downloads_external_data_and_checks_the_cache_on_reuse() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let (endpoint, requests) = serve_snapshot();
        let first = add(root, &endpoint, true);
        let registry = root.join("scm/encoders.json");
        let saved = fs::read(&registry).unwrap();
        let spec = scm_encoders::load_registry(&registry).unwrap().remove(0);
        let dir = root.join(".cache/scm/encoders").join(&spec.name);
        assert_eq!(fs::read(dir.join(GRAPH)).unwrap(), ONNX);
        assert_eq!(fs::read(dir.join(DATA)).unwrap(), WEIGHTS);
        assert!(!dir.join("onnx/model_fp16.onnx_data").exists());
        let files = scm_encoders::files_for(&spec).unwrap();
        assert_eq!(files.len(), 3);
        let pin = files.iter().find(|f| f.filename == DATA).unwrap();
        assert_eq!(pin.sha256, Some(scm_core::content_hash_bytes(WEIGHTS)));
        assert_eq!(pin.size, Some(8));
        assert!(
            requests
                .lock()
                .unwrap()
                .last()
                .unwrap()
                .starts_with(&format!("GET /org/toy/resolve/{SHA}/{DATA} "))
        );

        let (endpoint, _) = mock_hub(vec![(200, None, model_info())]);
        let second = add(root, &endpoint, true);
        assert_eq!(second["data"]["unchanged"], true);
        assert_eq!(second["data"]["fingerprint"], first["data"]["fingerprint"]);
        assert_eq!(fs::read(&registry).unwrap(), saved);

        fs::write(dir.join(DATA), b"damaged!").unwrap();
        let (endpoint, _) = mock_hub(vec![
            (200, None, model_info()),
            (200, None, b"bad data".into()),
        ]);
        let error = add(root, &endpoint, false);
        assert!(
            error["error"]["message"]
                .as_str()
                .unwrap()
                .contains(&format!("sha256 mismatch for {DATA}"))
        );
        assert_eq!(fs::read(dir.join(DATA)).unwrap(), b"damaged!");
        fs::remove_file(dir.join(DATA)).unwrap();
        let (endpoint, _) = mock_hub(vec![(200, None, model_info()), (404, None, vec![])]);
        assert!(
            add(root, &endpoint, false)["error"]["message"]
                .as_str()
                .unwrap()
                .contains(DATA)
        );
        assert!(!dir.join(DATA).exists());

        let (endpoint, _) = mock_hub(vec![(200, None, model_info()), (200, None, WEIGHTS.into())]);
        #[cfg(all(feature = "ort", not(windows)))]
        embed(root, &endpoint, "hf:org/toy", None);
        #[cfg(not(all(feature = "ort", not(windows))))]
        add(root, &endpoint, true);
        assert_eq!(fs::read(dir.join(DATA)).unwrap(), WEIGHTS);

        // A registry hit may still need to download every pinned file.
        fs::remove_dir_all(root.join(".cache")).unwrap();
        let (endpoint, _) = mock_hub(vec![(200, None, model_info()), (404, None, vec![])]);
        add(root, &endpoint, false);
        assert!(!root.join(".cache").exists());
    }

    #[test]
    fn add_upgrades_a_legacy_entry_at_the_same_commit() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let registry = root.join("scm/encoders.json");
        let legacy_paths = [GRAPH, "tokenizer.json", "1_Pooling/config.json"].map(String::from);
        let legacy = scm_encoders::entry_from_snapshot(&snapshot(&legacy_paths)).unwrap();
        scm_encoders::upsert_encoder(&registry, &legacy).unwrap();
        let before = scm_encoders::load_registry(&registry).unwrap().remove(0);
        assert_eq!(before.fingerprint().unwrap(), legacy.fingerprint().unwrap());
        let dir = root.join(".cache/scm/encoders").join(&legacy.name);
        fs::create_dir_all(dir.join("onnx")).unwrap();
        fs::write(dir.join("onnx/other"), "keep").unwrap();

        let (endpoint, _) = serve_snapshot();
        let updated = add(root, &endpoint, true);
        assert_eq!(updated["data"]["unchanged"], false);
        assert_ne!(
            updated["data"]["fingerprint"],
            legacy.fingerprint().unwrap()
        );
        assert_eq!(fs::read(dir.join(DATA)).unwrap(), WEIGHTS);
        assert_eq!(fs::read(dir.join("onnx/other")).unwrap(), b"keep");
    }

    #[test]
    fn pull_round_trips_external_weights_and_rejects_bad_source_files() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let source = root.join("source");
        fs::create_dir_all(source.join("onnx")).unwrap();
        fs::write(source.join(DATA), WEIGHTS).unwrap();
        fs::write(source.join(GRAPH), ONNX).unwrap();
        fs::write(source.join("tokenizer.json"), TOKENIZER).unwrap();
        let mut paths = paths();
        let shard = "onnx/model.onnx_data_1";
        fs::write(source.join(shard), b"second shard").unwrap();
        paths.push(shard.into());
        let snap = snapshot(&paths);
        let spec = scm_encoders::entry_with_external_data(&snap, |name| {
            Ok(fs::File::open(source.join(name))?)
        })
        .unwrap();
        let fingerprint = spec.fingerprint_fields();
        let hash = scm_core::content_hash_bytes(WEIGHTS);
        assert!(
            fingerprint["extra"]["files"]
                .as_array()
                .unwrap()
                .contains(&json!({"path":DATA,"sha256":hash}))
        );
        let registry = root.join("registry.json");
        scm_encoders::upsert_encoder(&registry, &spec).unwrap();
        let out = root.join("out");
        let pull = || {
            isolated(root, "http://127.0.0.1:1")
                .env("SCM_ENCODER_SRC", &source)
                .args(["encoders", "pull", &spec.name, "--registry"])
                .arg(&registry)
                .arg("--out")
                .arg(&out)
                .output()
                .unwrap()
        };
        let output = pull();
        assert!(output.status.success(), "{output:?}");
        assert_eq!(fs::read(out.join(DATA)).unwrap(), WEIGHTS);
        assert_eq!(fs::read(out.join(shard)).unwrap(), b"second shard");
        #[cfg(all(feature = "ort", not(windows)))]
        embed(
            root,
            "http://127.0.0.1:1",
            &spec.name,
            Some((&registry, &out)),
        );
        fs::write(source.join(DATA), b"bad data").unwrap();
        for expected in ["sha256 mismatch", "not found"] {
            let output = pull();
            assert!(!output.status.success(), "{output:?}");
            let message = String::from_utf8(output.stderr).unwrap();
            assert!(
                message.contains(expected) && message.contains(DATA),
                "{message}"
            );
            assert_eq!(fs::read(out.join(DATA)).unwrap(), WEIGHTS);
            if source.join(DATA).exists() {
                fs::remove_file(source.join(DATA)).unwrap();
            }
        }
    }
}

#[cfg(all(feature = "ort", not(windows)))]
mod text_model {
    use super::*;
    use scm_models::{ArtifactStamp, LogregTrainer, Sample, Trainer};
    use serde_json::json;
    use std::fs;

    const SHA: &str = "0123456789abcdef0123456789abcdef01234567";
    const CONFIG: &str = r#"{"max_position_embeddings":16}"#;
    const POOL: &str = r#"{"word_embedding_dimension":2,"pooling_mode_mean_tokens":true}"#;
    const ONNX: &[u8] = include_bytes!("../../scm-encoders/tests/fixtures/tiny.onnx");
    const TOKENIZER: &[u8] = include_bytes!("../../scm-encoders/tests/fixtures/tokenizer.json");
    const PATHS: [&str; 4] = [
        "config.json",
        "1_Pooling/config.json",
        "tokenizer.json",
        "model.onnx",
    ];

    fn model(root: &Path, revision: &str) -> scm_core::EncoderSpec {
        let spec = scm_encoders::entry_from_snapshot(&scm_encoders::Snapshot {
            repo: "org/toy",
            revision: SHA,
            license: "mit",
            gated: false,
            paths: &PATHS.map(String::from),
            configs: scm_encoders::StConfigs {
                model: Some(CONFIG),
                pooling: Some(POOL),
                ..Default::default()
            },
            onnx_bytes: ONNX,
            tokenizer_bytes: TOKENIZER,
        })
        .unwrap();
        let data = Sample {
            x: vec![1., -0.5, 1.1, -0.55, 1.5, -0.75, 1.6, -0.8],
            y: vec![0, 0, 1, 1],
            width: 2,
            classes: vec!["short".into(), "long".into()],
            val_x: vec![],
            val_y: vec![],
        };
        let head = LogregTrainer::default().fit(&data, 0).unwrap();
        let stamp = ArtifactStamp {
            created_at: "2026-01-01T00:00:00Z".into(),
            fingerprint: spec.fingerprint().unwrap(),
            dataset: "full".into(),
            version: "v1".into(),
        };
        let dir = root.join("model");
        scm_models::write_artifact(&dir, &head, &stamp).unwrap();
        let path = dir.join("manifest.json");
        let mut manifest: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        manifest["inference"]["input_modality"] = json!("text");
        let name = if revision == SHA {
            "hf:org/toy"
        } else {
            &spec.name
        };
        manifest["encoders"][0]["name"] = json!(name);
        manifest["encoders"][0]["model_id"] = json!(spec.name);
        manifest["encoders"][0]["revision"] = json!(revision);
        fs::write(path, manifest.to_string()).unwrap();
        spec
    }

    fn predict(cmd: &mut Command, fetch: bool) -> Value {
        let out = cmd
            .args(["predict", "--model", "model", "hello world", "hello"])
            .output()
            .unwrap();
        assert!(out.status.success(), "{out:?}");
        let progress = String::from_utf8(out.stderr).unwrap();
        assert_eq!(progress.lines().count(), usize::from(fetch), "{progress}");
        let data: Value = serde_json::from_slice(&out.stdout).unwrap();
        data["data"]["rows"].clone()
    }

    #[test]
    fn named_encoder_shares_verified_weights_across_pull_embed_and_predict() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let src = root.join("source");
        fs::create_dir(&src).unwrap();
        fs::write(src.join("model.onnx"), ONNX).unwrap();
        fs::write(src.join("tokenizer.json"), TOKENIZER).unwrap();
        let cmd = |args: &[&str]| {
            let mut command = isolated(root, "http://127.0.0.1:1");
            command.args(args);
            command
        };
        let fetch = |args: &[&str]| json_result(cmd(args).env("SCM_ENCODER_SRC", &src), 0);
        // Substitute a miniature pinned export for the 90 MB MiniLM graph.
        let specs = scm_encoders::builtin_registry().unwrap();
        let mut spec = scm_encoders::lookup_encoder(&specs, "minilm-l6")
            .unwrap()
            .clone();
        spec.dim = 2;
        for pin in &mut spec.onnx.as_mut().unwrap().files {
            let bytes = fs::read(src.join(&pin.path)).unwrap();
            pin.size = bytes.len() as u64;
            pin.sha256 = scm_core::content_hash_bytes(&bytes);
        }
        scm_encoders::upsert_encoder(&root.join("contracts/encoders.json"), &spec).unwrap();
        let dest = root.join(".cache/scm/encoders/minilm-l6");
        let pull = fetch(&["encoders", "pull", "minilm-l6"]);
        let installed = Path::new(pull["data"]["dest"].as_str().unwrap());
        assert_eq!(installed, dest.canonicalize().unwrap());

        let data = text_dataset();
        let data = data.to_str().unwrap();
        let embed = ["embed", data, "--encoder", "minilm-l6", "--threads", "1"];
        assert_eq!(json_result(&mut cmd(&embed), 0)["success"], true);
        // Repair only the same-size corrupt file. The source has no tokenizer.
        let graph = dest.join("model.onnx");
        fs::write(&graph, vec![0; ONNX.len()]).unwrap();
        fs::remove_file(src.join("tokenizer.json")).unwrap();
        json_result(cmd(&embed).args(["--model-dir", "missing"]), 4);
        fetch(&embed);
        assert_eq!(fs::read(&graph).unwrap(), ONNX);

        let sweep = [
            "sweep",
            data,
            "--out",
            "run",
            "--folds",
            "2",
            "--max-trials",
            "1",
        ];
        json_result(&mut cmd(&sweep), 0);
        fs::remove_file(&graph).unwrap();
        let prediction = fetch(&["predict", "--model", "run/model", "hello"]);
        assert_eq!(prediction["data"]["rows"][0]["input"], "hello");
        assert_eq!(fs::read(graph).unwrap(), ONNX);
    }

    #[test]
    fn raw_text_predict_preserves_order_without_dataset_or_cache() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let spec = model(root, "unspecified");
        scm_encoders::upsert_encoder(&root.join("scm/encoders.json"), &spec).unwrap();
        let dir = root.join(".cache/scm/encoders").join(&spec.name);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("model.onnx"), ONNX).unwrap();
        fs::write(dir.join("tokenizer.json"), TOKENIZER).unwrap();
        let rows = predict(&mut isolated(root, "http://127.0.0.1:1"), false);
        assert_eq!(rows[0]["input"], "hello world");
        assert_eq!(rows[0]["label"], "long");
        assert_eq!(rows[1]["label"], "short");
        assert!(!root.join(".cache/scm/embeddings").exists());
    }

    #[test]
    #[rustfmt::skip]
    fn predict_fetches_pinned_hf_encoder_once() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let publisher = tempfile::tempdir().unwrap();
        model(publisher.path(), SHA);
        let source = publisher.path().join("model");
        let files = ["features.safetensors", "head.safetensors", "manifest.json"];
        let tree = json!(files.map(|name| json!({"path":name})));
        let info = json!({"sha":SHA,"cardData":{"license":"mit"},"siblings":PATHS.map(|p|json!({"rfilename":p}))});
        let bodies = [
            tree.to_string().into_bytes(),
            fs::read(source.join(files[0])).unwrap(),
            fs::read(source.join(files[1])).unwrap(),
            fs::read(source.join(files[2])).unwrap(),
            info.to_string().into_bytes(),
            CONFIG.as_bytes().to_vec(),
            POOL.as_bytes().to_vec(),
            TOKENIZER.to_vec(),
            ONNX.to_vec(),
            info.to_string().replace(SHA, &"b".repeat(40)).into_bytes(), CONFIG.into(), POOL.into(), b"{}".to_vec(), ONNX.to_vec(),
        ];
        let (endpoint, requests) = mock_hub(bodies.map(|bytes| (200, None, bytes)).into());
        let out = isolated(root, &endpoint)
            .args(["hub", "pull", "org/head", "--out", "model"])
            .output()
            .unwrap();
        assert!(out.status.success(), "{out:?}");
        let rows = predict(&mut isolated(root, &endpoint), true);
        predict(&mut isolated(root, "http://127.0.0.1:1"), false);
        let path = source.join(files[2]); fs::write(&path, fs::read_to_string(&path).unwrap().replace(SHA, &"b".repeat(40))).unwrap();
        let out = isolated(root, &endpoint).args(["predict", "--model"]).arg(&source).arg("hello").output().unwrap();
        assert!(!out.status.success() && String::from_utf8_lossy(&out.stderr).contains("does not match the model"), "{out:?}");
        let specs = scm_encoders::load_registry(&root.join("scm/encoders.json")).unwrap();
        assert_eq!(specs[0].revision, SHA);
        assert_eq!(specs[0].license, "mit");
        assert_eq!(
            rows,
            predict(&mut isolated(root, "http://127.0.0.1:1"), false)
        );
        let requests = requests.lock().unwrap();
        assert!(requests[4].contains(&format!("/api/models/org/toy/revision/{SHA}")));
        assert!(requests.iter().all(|head| authorization(head).is_none()));
        for (head, name) in requests[5..].iter().zip(PATHS) {
            assert!(head.contains(&format!("/org/toy/resolve/{SHA}/{name}")));
        }
    }

    #[test]
    fn generated_card_uses_pinned_license_and_local_results() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let spec = model(root, "unspecified");
        let card = || {
            let out = isolated(root, "http://127.0.0.1:1")
                .args(["--json", "hub", "publish", "model"])
                .args(["--repo", "org/demo", "--public", "--dry-run"])
                .output()
                .unwrap();
            assert!(out.status.success(), "{out:?}");
            let result: Value = serde_json::from_slice(&out.stdout).unwrap();
            assert_eq!(result["data"]["private"], false);
            result["data"]["card"].as_str().unwrap().to_owned()
        };
        let empty = card();
        assert!(empty.contains("see encoder card") && !empty.contains("## Metrics"));
        scm_encoders::upsert_encoder(&root.join("scm/encoders.json"), &spec).unwrap();
        let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/leaderboard/sweep");
        for name in ["sweep.json", "trials.jsonl"] {
            fs::copy(source.join(name), root.join("model").join(name)).unwrap();
        }
        fs::write(
            root.join("model/evaluate.json"),
            r#"{"data":{"metrics":{"accuracy":0.75}}}"#,
        )
        .unwrap();
        let card = card();
        assert!(card.contains("license: \"mit\"") && !card.contains("apache-2.0"));
        assert!(card.contains("# tiny\n"));
        assert!(card.contains("| accuracy | 0.75 | evaluate |"));
        assert!(card.contains("| macro_f1 | 0.0 | leaderboard |"));
    }
}
