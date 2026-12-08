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

fn mock_hub(
    responses: Vec<(u16, Option<String>, &'static str)>,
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
            write!(
                stream,
                "HTTP/1.1 {status} Mock\r\nConnection: close\r\nContent-Length: {}\r\n{location}\r\n{body}",
                body.len()
            )
            .unwrap();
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
