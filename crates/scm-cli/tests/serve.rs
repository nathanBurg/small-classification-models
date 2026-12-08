#[path = "support/serve.rs"]
mod serve;

use serde_json::{Value, json};
use serve::{BIN, Server, TRAIN, fixture};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::process::Command;
use std::time::{Duration, Instant};

#[test]
fn serves_one_model() {
    let server = Server::start(&fixture());
    let address = server.url.strip_prefix("http://127.0.0.1:").unwrap();
    assert_ne!(address, "0");
    let health = server.request("GET", "/health", "");
    assert_eq!(health, (200, json!({"status":"ok"})));
    let (status, info) = server.request("GET", "/model/info", "");
    assert_eq!(status, 200);
    assert_eq!(
        info,
        json!({
            "model_dir": fixture().canonicalize().unwrap().display().to_string(),
            "task": "classification", "input_modality": "tabular", "encoders": ["synthetic"],
            "head_family": "logreg", "labels": ["class-00", "class-01", "class-02"], "schema_version": 1,
        })
    );
    let (status, body) = server.request(
        "POST",
        "/predict/batch",
        r#"{"embeddings":[[1,0,0,0,0,0,0,0]]}"#,
    );
    assert_eq!(status, 200);
    assert_eq!(body["model_dir"], info["model_dir"]);
    let row = &body["predictions"][0];
    assert_eq!(row["input"], "embeddings:0");
    assert!(info["labels"].as_array().unwrap().contains(&row["label"]));
    assert_eq!(row["probabilities"].as_object().unwrap().len(), 3);

    let (status, single) = server.request("POST", "/predict", r#"{"embedding":[1,0,0,0,0,0,0,0]}"#);
    let mut expected = row.clone();
    expected["input"] = json!("embedding:0");
    assert_eq!(status, 200);
    assert_eq!(
        single,
        json!({"model_dir":info["model_dir"],"prediction":expected})
    );

    for body in [
        "{}",
        r#"{"row":{},"embedding":[1]}"#,
        r#"{"row":[]}"#,
        r#"{"embedding":1}"#,
        r#"{"embedding":[]}"#,
        r#"{"embedding":["1"]}"#,
        r#"{"rows":[{}]}"#,
        r#"{"embeddings":[[1]]}"#,
    ] {
        let result = server.request("POST", "/predict", body);
        check_error(result, 400, "INVALID_INPUT");
    }
    for body in [
        r#"{"row":{}}"#,
        r#"{"embedding":[1]}"#,
        "{",
        "[]",
        "{}",
        r#"{"rows":[]}"#,
        r#"{"embeddings":[]}"#,
        r#"{"rows":[{}],"embeddings":[[1]]}"#,
        r#"{"embeddings":[[1]]}"#,
        r#"{"embeddings":[[1],[1,2]]}"#,
        r#"{"rows":[{"x":{}}]}"#,
    ] {
        let result = server.request("POST", "/predict/batch", body);
        check_error(result, 400, "INVALID_INPUT");
    }
    check_error(server.request("GET", "/absent", ""), 404, "NOT_FOUND");
    check_error(server.request("GET", "/model", ""), 404, "NOT_FOUND");
    for path in ["/health", "/model/info", "/predict", "/predict/batch"] {
        check_error(server.request("PUT", path, ""), 405, "INVALID_INPUT");
    }
    for path in ["/predict", "/predict/batch"] {
        let oversized = server.request("POST", path, &" ".repeat(257));
        check_error(oversized, 413, "INVALID_INPUT");
    }
    let unsupported = server.request("POST", "/predict/batch", r#"{"rows":[{}]}"#);
    check_error(unsupported.clone(), 501, "NOT_IMPLEMENTED");
    assert_eq!(
        unsupported.1["error"]["message"],
        "tabular encoders are not available in Rust yet; pass --cache with embeddings from Python scm embed"
    );

    let oversized = format!("101\r\n{}\r\n0\r\n\r\n", " ".repeat(257));
    for chunk in [&oversized, "Z\r\n"] {
        let request = format!(
            "POST /predict HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{chunk}"
        );
        let (header, body) = raw_request(&server, &request);
        assert!(header.starts_with("HTTP/1.1 400"), "{header}");
        assert_eq!(body["error"]["code"], "INVALID_INPUT");
    }
    drop(server);
}

fn connect(server: &Server) -> TcpStream {
    let stream = TcpStream::connect(server.url.strip_prefix("http://").unwrap()).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    stream
}

fn raw_request(server: &Server, request: &str) -> (String, Value) {
    let mut stream = connect(server);
    stream.write_all(request.as_bytes()).unwrap();
    let mut response = BufReader::new(stream);
    let mut header = String::new();
    while !header.ends_with("\r\n\r\n") {
        assert_ne!(response.read_line(&mut header).unwrap(), 0, "{header}");
    }
    let length = header
        .lines()
        .find_map(|line| line.strip_prefix("Content-Length: "))
        .unwrap()
        .parse()
        .unwrap();
    let mut body = vec![0; length];
    response.read_exact(&mut body).unwrap();
    (header, serde_json::from_slice(&body).unwrap())
}

#[test]
fn rejects_oversized_declared_body_and_keeps_serving() {
    let server = Server::start_with(&fixture(), &[]);
    let (header, body) = raw_request(
        &server,
        "POST /predict HTTP/1.1\r\nHost: localhost\r\nContent-Length: 99999999999\r\n\r\n",
    );
    assert!(header.starts_with("HTTP/1.1 413"), "{header}");
    assert_eq!(body["error"]["code"], "INVALID_INPUT");
    assert_eq!(
        server.request("GET", "/health", ""),
        (200, json!({"status":"ok"}))
    );
}

#[test]
fn stalled_body_does_not_block_health() {
    let server = Server::start_with(&fixture(), &[]);
    let mut staller = connect(&server);
    write!(
        staller,
        "POST /predict HTTP/1.1\r\nHost: localhost\r\nContent-Length: 3000\r\n\r\n{}",
        " ".repeat(100)
    )
    .unwrap();

    let start = Instant::now();
    assert_eq!(
        server.request("GET", "/health", ""),
        (200, json!({"status":"ok"}))
    );
    assert!(
        start.elapsed() < Duration::from_secs(1),
        "{:?}",
        start.elapsed()
    );
    drop(staller);
}

#[test]
fn validates_http_framing_and_json_on_localhost() {
    let server = Server::start_with(&fixture(), &["--host", "localhost"]);
    assert!(
        server.url.starts_with("http://127.0.0.1:"),
        "{}",
        server.url
    );

    let (header, body) = raw_request(&server, "POST /predict HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(header.starts_with("HTTP/1.1 411"), "{header}");
    assert_eq!(body["error"]["code"], "INVALID_INPUT");

    for (path, method) in [
        ("/health", "GET"),
        ("/model/info", "GET"),
        ("/predict", "POST"),
        ("/predict/batch", "POST"),
    ] {
        let request = format!("PUT {path} HTTP/1.1\r\nHost: localhost\r\n\r\n");
        let (header, _) = raw_request(&server, &request);
        assert!(header.starts_with("HTTP/1.1 405"), "{header}");
        assert!(
            header
                .lines()
                .any(|line| line == format!("Allow: {method}")),
            "{header}"
        );
    }

    let (status, body) = server.request("POST", "/predict", "{");
    assert_eq!(status, 400);
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .starts_with("invalid JSON: "),
        "{body}"
    );
    let (status, body) = server.request("POST", "/predict", "[]");
    assert_eq!(status, 400);
    assert_eq!(body["error"]["message"], "expected a JSON object");
}

fn check_error((actual, body): (u16, Value), status: u16, code: &str) {
    assert_eq!(actual, status, "{body}");
    assert_eq!(body["error"]["code"], code, "{body}");
    assert!(body["error"]["message"].is_string(), "{body}");
}

#[test]
fn validates_host_and_origin() {
    let server = Server::start(&fixture());
    let port: u16 = server.url.rsplit_once(':').unwrap().1.parse().unwrap();
    let other_port = if port == 8000 { 8001 } else { 8000 };
    let host = format!("127.0.0.1:{port}");

    for headers in [
        format!("Host: {host}\r\n"),
        format!("Host: localhost:{port}\r\n"),
        format!("Host: LOCALHOST:{port}\r\nOrigin: http://localhost:{port}\r\n"),
    ] {
        let (head, body) = raw_request(&server, &format!("GET /health HTTP/1.1\r\n{headers}\r\n"));
        assert!(head.starts_with("HTTP/1.1 200 "), "{head}");
        assert_eq!(body, json!({"status":"ok"}));
    }

    for headers in ["", "Host: localhost\r\nhost: localhost\r\n"] {
        check_raw_error(&server, headers, 400, "Host header is required");
    }
    for forbidden_host in ["evil.example".to_owned(), format!("127.0.0.1:{other_port}")] {
        check_raw_error(
            &server,
            &format!("Host: {forbidden_host}\r\n"),
            403,
            &format!("host {forbidden_host} is not allowed"),
        );
    }
    for origin in ["http://evil.example", "null"] {
        check_raw_error(
            &server,
            &format!("Host: {host}\r\nOrigin: {origin}\r\n"),
            403,
            &format!("cross-origin request from {origin} is not allowed"),
        );
    }
}

#[test]
fn allow_remote_skips_host_allowlist_only() {
    let server = Server::start_with(&fixture(), &["--host", "127.0.0.1", "--allow-remote"]);
    let (head, body) = raw_request(
        &server,
        "GET /health HTTP/1.1\r\nHost: anything.example\r\n\r\n",
    );
    assert!(head.starts_with("HTTP/1.1 200 "), "{head}");
    assert_eq!(body, json!({"status":"ok"}));
    check_raw_error(&server, "", 400, "Host header is required");
    check_raw_error(
        &server,
        "Host: anything.example\r\nOrigin: http://evil.example\r\n",
        403,
        "cross-origin request from http://evil.example is not allowed",
    );
}

#[test]
fn rejects_oversized_request_heads() {
    let server = Server::start(&fixture());
    check_raw_error(
        &server,
        &format!("Host: localhost\r\nX-Large: {}\r\n", "x".repeat(17 * 1024)),
        431,
        "request head exceeds 16 KiB",
    );
    check_raw_error(
        &server,
        &format!("Host: localhost\r\n{}", "X-Extra: x\r\n".repeat(32)),
        431,
        "request has more than 32 headers",
    );
    check_raw_error(
        &server,
        "Host: localhost\r\nMalformed\r\n",
        400,
        "malformed request head",
    );
}

fn check_raw_error(server: &Server, headers: &str, status: u16, message: &str) {
    let (head, body) = raw_request(server, &format!("GET /health HTTP/1.1\r\n{headers}\r\n"));
    assert!(head.starts_with(&format!("HTTP/1.1 {status} ")), "{head}");
    assert!(
        head.lines().any(|line| line == "Connection: close"),
        "{head}"
    );
    assert_eq!(
        body,
        json!({"error": {"code": "INVALID_INPUT", "message": message}})
    );
}

#[test]
fn serves_tabular_train_output_and_rejects_corrupt_model() {
    let scratch = tempfile::tempdir().unwrap();
    let path = scratch.path();
    std::fs::write(path.join("train.csv"), TRAIN).unwrap();
    let output = Command::new(BIN)
        .current_dir(path)
        .env("SCM_HOME", path.join("registry"))
        .args([
            "train",
            "train.csv",
            "--out",
            "out",
            "--folds",
            "2",
            "--max-trials",
            "1",
        ])
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");

    let server = Server::start(&path.join("out/sweep"));
    let input = r#"{"rows":[{"x":-4,"color":"red"},{"x":4,"color":"blue","extra":null}]}"#;
    let (status, body) = server.request("POST", "/predict/batch", input);
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["predictions"][0]["label"], "a");
    assert_eq!(body["predictions"][1]["label"], "b");
    let mut row = body["predictions"][0].clone();
    row["input"] = json!("row:0");
    let single = server.request("POST", "/predict", r#"{"row":{"x":-4,"color":"red"}}"#);
    assert_eq!(
        single,
        (200, json!({"model_dir":body["model_dir"],"prediction":row}))
    );
    std::fs::write(path.join("out/model/head.safetensors"), "corrupt").unwrap();
    assert_eq!(
        server.request("POST", "/predict/batch", input),
        (status, body)
    );
    let output = Command::new(BIN)
        .current_dir(path)
        .args(["serve", "out", "--port", "0", "--json"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(5), "{output:?}");
    let failure: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(failure["error"]["code"], "INVALID_INPUT");
}

#[test]
fn refuses_non_loopback_before_binding() {
    let occupied = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = occupied.local_addr().unwrap().port().to_string();
    let output = Command::new(BIN)
        .arg("serve")
        .arg(fixture())
        .args(["--host", "0.0.0.0", "--port", &port, "--json"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(5), "{output:?}");
    let failure: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(failure["success"], false);
    assert_eq!(failure["error"]["code"], "INVALID_INPUT");
    let error = &failure["error"];
    assert_eq!(
        error["message"],
        "refusing to serve on non-loopback host 0.0.0.0"
    );
    assert!(error["hint"].as_str().unwrap().contains("--allow-remote"));
}
