use crate::{evaluate, predict, sweep_cmd};
use ndarray::Array2;
use scm_core::{CliError, TaskType};
use scm_data::dataset::python_float_repr;
use scm_models::Model;
use serde_json::{Map, Value, json};
use std::io::{Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream, ToSocketAddrs};
use std::panic::{self, AssertUnwindSafe};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

const MAX_CONNECTIONS: usize = 16;
const IO_TIMEOUT: Duration = Duration::from_secs(10);
const MAX_HEAD_BYTES: usize = 16 * 1024;
const MAX_HEADERS: usize = 32;

struct HostPolicy {
    bound_ip: String,
    configured_host: String,
    port: u16,
}

impl HostPolicy {
    fn allows(&self, host: &[u8]) -> bool {
        let Ok(host) = std::str::from_utf8(host) else {
            return false;
        };
        let matches_name = |value: &str| {
            [
                self.bound_ip.as_str(),
                "localhost",
                self.configured_host.as_str(),
            ]
            .iter()
            .any(|name| value.eq_ignore_ascii_case(name))
        };
        matches_name(host)
            || host.rsplit_once(':').is_some_and(|(name, port)| {
                matches_name(name)
                    && port.bytes().all(|byte| byte.is_ascii_digit())
                    && port.parse::<u16>().ok() == Some(self.port)
            })
    }
}

struct ConnectionSlot(Arc<AtomicUsize>);

impl Drop for ConnectionSlot {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

pub(crate) fn run(
    model_path: &Path,
    host: &str,
    port: u16,
    allow_remote: bool,
    max_body_bytes: usize,
    json_mode: bool,
) -> Result<(), CliError> {
    let hostname = host.trim_start_matches('[').trim_end_matches(']');
    let mut addresses = (hostname, port)
        .to_socket_addrs()
        .map_err(|err| invalid(format!("cannot resolve HTTP host {host}: {err}")))?
        .collect::<Vec<_>>();
    if !allow_remote && addresses.iter().any(|address| !address.ip().is_loopback()) {
        let hint = "pass --allow-remote to bind this address without auth or TLS";
        return Err(
            invalid(format!("refusing to serve on non-loopback host {host}")).with_hint(hint),
        );
    }

    let directory = evaluate::resolve(model_path)?;
    let model = Model::load(&directory).map_err(predict::model_err)?;
    predict::integrity(&directory, &model)?;
    let model_dir = directory.display().to_string();
    let info = model_info(&model, &model_dir);

    sweep_cmd::install_interrupt_handler().map_err(|err| internal(err.to_string()))?;
    addresses.sort_by_key(|address| address.is_ipv6());
    let server = TcpListener::bind(addresses.as_slice())
        .map_err(|err| invalid(format!("cannot bind HTTP server: {err}")))?;
    let address = server
        .local_addr()
        .map_err(|err| internal(err.to_string()))?;
    if !address.ip().is_loopback() {
        eprintln!("warning: serving on non-loopback address {address}");
    }
    let url = format!("http://{address}");
    let line = if json_mode {
        json!({"success": true, "data": {"command": "serve", "url": url, "model_dir": model_dir}})
            .to_string()
    } else {
        format!("serving {model_dir} on {url}")
    };
    let mut stdout = std::io::stdout().lock();
    writeln!(stdout, "{line}")
        .and_then(|_| stdout.flush())
        .map_err(|err| internal(err.to_string()))?;
    drop(stdout);

    // Body reads can block, so watch for interrupts independently of the request loop.
    std::thread::spawn(|| {
        while !sweep_cmd::cancelled() {
            std::thread::sleep(Duration::from_millis(100));
        }
        std::process::exit(130);
    });
    // The hook also runs for panics caught by a worker.
    panic::set_hook(Box::new(|_| eprintln!("HTTP server worker panicked")));
    let host_policy = (!allow_remote).then(|| HostPolicy {
        bound_ip: match address.ip() {
            std::net::IpAddr::V4(ip) => ip.to_string(),
            std::net::IpAddr::V6(ip) => format!("[{ip}]"),
        },
        configured_host: host.to_owned(),
        port: address.port(),
    });
    let state = Arc::new((info, model, host_policy));
    let active = Arc::new(AtomicUsize::new(0));
    loop {
        let (mut stream, _) = match server.accept() {
            Ok(connection) => connection,
            Err(err) => {
                eprintln!("HTTP accept failed: {err}");
                std::thread::sleep(Duration::from_millis(50));
                continue;
            }
        };
        if active
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |count| {
                (count < MAX_CONNECTIONS).then_some(count + 1)
            })
            .is_err()
        {
            if stream.set_nonblocking(true).is_ok() {
                let _ = respond(&mut stream, error(503, internal("server busy")), None);
            }
            continue;
        }
        let slot = ConnectionSlot(Arc::clone(&active));
        let state = Arc::clone(&state);
        if let Err(err) = std::thread::Builder::new().spawn(move || {
            let _slot = slot;
            let (info, model, host_policy) = &*state;
            let _ = handle(
                &mut stream,
                max_body_bytes,
                info,
                model,
                host_policy.as_ref(),
            );
        }) {
            eprintln!("HTTP worker could not start: {err}");
        }
    }
}

fn handle(
    stream: &mut TcpStream,
    limit: usize,
    info: &Value,
    model: &Model,
    host_policy: Option<&HostPolicy>,
) -> std::io::Result<()> {
    // One deadline for the whole request, not per read, so a trickling client cannot hold a slot.
    let deadline = Instant::now() + IO_TIMEOUT;

    let mut head = [0; MAX_HEAD_BYTES];
    let mut headers = [httparse::EMPTY_HEADER; MAX_HEADERS];
    let mut request = httparse::Request::new(&mut headers);
    let Some(size) = read_head(stream, &mut head, deadline)? else {
        return respond(
            stream,
            error(431, invalid("request head exceeds 16 KiB")),
            None,
        );
    };
    match request.parse(&head[..size]) {
        Ok(httparse::Status::Complete(end)) if end == size => {}
        Err(httparse::Error::TooManyHeaders) => {
            return respond(
                stream,
                error(431, invalid("request has more than 32 headers")),
                None,
            );
        }
        _ => return respond(stream, error(400, invalid("malformed request head")), None),
    }
    if let Err(response) = validate_authority(request.headers, host_policy) {
        return respond(stream, response, None);
    }
    let method = request.method.unwrap_or_default();
    let path = request
        .path
        .unwrap_or_default()
        .split('?')
        .next()
        .unwrap_or_default();
    let length = match body_length(request.headers, method, limit) {
        Ok(length) => length,
        Err(response) => return respond(stream, response, None),
    };
    let mut body = vec![0; length];
    let mut filled = 0;
    while filled < length {
        stream.set_read_timeout(remaining(deadline)?)?;
        match stream.read(&mut body[filled..])? {
            0 => return Err(std::io::ErrorKind::UnexpectedEof.into()),
            read => filled += read,
        }
    }

    let response =
        panic::catch_unwind(AssertUnwindSafe(|| route(method, path, &body, info, model)))
            .unwrap_or_else(|_| error(500, internal("internal server error")));
    let allow = if response.0 == 405 {
        Some(match path {
            "/health" | "/model/info" => "GET",
            _ => "POST",
        })
    } else {
        None
    };
    respond(stream, response, allow)
}

fn remaining(deadline: Instant) -> std::io::Result<Option<Duration>> {
    let left = deadline.saturating_duration_since(Instant::now());
    if left.is_zero() {
        return Err(std::io::ErrorKind::TimedOut.into());
    }
    Ok(Some(left))
}

fn read_head(
    stream: &mut TcpStream,
    head: &mut [u8],
    deadline: Instant,
) -> std::io::Result<Option<usize>> {
    let mut used = 0;
    while used < head.len() {
        stream.set_read_timeout(remaining(deadline)?)?;
        // Peek so framing errors and ignored bodies leave body bytes unread.
        let available = stream.peek(&mut head[used..])?;
        if available == 0 {
            return Ok(Some(used));
        }
        let start = used.saturating_sub(3);
        let end = used + available;
        let boundary = head[start..end]
            .windows(4)
            .position(|bytes| bytes == b"\r\n\r\n")
            .map(|offset| start + offset + 4);
        let consumed = boundary.unwrap_or(end);
        stream.read_exact(&mut head[used..consumed])?;
        used = consumed;
        if boundary.is_some() {
            return Ok(Some(used));
        }
    }
    Ok(None)
}

fn validate_authority(
    headers: &[httparse::Header<'_>],
    host_policy: Option<&HostPolicy>,
) -> Result<(), (u16, Value)> {
    let mut hosts = headers
        .iter()
        .filter(|header| header.name.eq_ignore_ascii_case("Host"));
    let Some(host) = hosts.next().filter(|_| hosts.next().is_none()) else {
        return Err(error(400, invalid("Host header is required")));
    };
    if host_policy.is_some_and(|policy| !policy.allows(host.value)) {
        let host = String::from_utf8_lossy(host.value);
        return Err(error(403, invalid(format!("host {host} is not allowed"))));
    }
    for origin in headers
        .iter()
        .filter(|header| header.name.eq_ignore_ascii_case("Origin"))
    {
        let scheme = b"http://";
        let same_origin = origin.value.get(..scheme.len()).is_some_and(|prefix| {
            prefix.eq_ignore_ascii_case(scheme)
                && origin.value[scheme.len()..].eq_ignore_ascii_case(host.value)
        });
        if !same_origin {
            let origin = String::from_utf8_lossy(origin.value);
            return Err(error(
                403,
                invalid(format!("cross-origin request from {origin} is not allowed")),
            ));
        }
    }
    Ok(())
}

fn body_length(
    headers: &[httparse::Header<'_>],
    method: &str,
    limit: usize,
) -> Result<usize, (u16, Value)> {
    if headers
        .iter()
        .any(|header| header.name.eq_ignore_ascii_case("Transfer-Encoding"))
    {
        return Err(error(400, invalid("Transfer-Encoding is unsupported")));
    }
    let mut lengths = headers
        .iter()
        .filter(|header| header.name.eq_ignore_ascii_case("Content-Length"));
    let Some(header) = lengths.next() else {
        return if method == "POST" {
            Err(error(411, invalid("Content-Length is required")))
        } else {
            Ok(0)
        };
    };
    let digits = header.value;
    if lengths.next().is_some() || digits.is_empty() || !digits.iter().all(u8::is_ascii_digit) {
        return Err(error(400, invalid("invalid Content-Length")));
    }
    // All ASCII digits, so only overflow can fail; an overflow is over the limit too.
    let length = std::str::from_utf8(digits)
        .ok()
        .and_then(|text| text.parse::<usize>().ok());
    let Some(length) = length.filter(|&length| length <= limit) else {
        return Err(error(413, invalid("request body exceeds --max-body-bytes")));
    };
    Ok(if method == "GET" { 0 } else { length })
}

fn respond(
    stream: &mut TcpStream,
    (status, body): (u16, Value),
    allow: Option<&str>,
) -> std::io::Result<()> {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        411 => "Length Required",
        413 => "Payload Too Large",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        503 => "Service Unavailable",
        _ => unreachable!(),
    };
    let body = body.to_string();
    let allow = allow.map_or(String::new(), |method| format!("Allow: {method}\r\n"));
    let response = format!(
        "HTTP/1.1 {status} {reason}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{allow}\r\n{body}",
        body.len()
    );
    let deadline = Instant::now() + IO_TIMEOUT;
    let result = (|| {
        let mut pending = response.as_bytes();
        while !pending.is_empty() {
            stream.set_write_timeout(remaining(deadline)?)?;
            match stream.write(pending) {
                Ok(0) => return Err(std::io::ErrorKind::WriteZero.into()),
                Ok(written) => pending = &pending[written..],
                Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(err) => return Err(err),
            }
        }
        Ok(())
    })();
    let _ = stream.shutdown(Shutdown::Both);
    result
}

fn model_info(model: &Model, model_dir: &str) -> Value {
    let manifest = &model.manifest;
    let mut info = json!({
        "model_dir": model_dir,
        "task": manifest.task.task_type,
        "input_modality": manifest.inference.input_modality,
        "encoders": manifest.encoders.iter().map(|encoder| &encoder.name).collect::<Vec<_>>(),
        "head_family": manifest.head.family,
        "schema_version": manifest.schema_version,
    });
    if matches!(
        manifest.task.task_type,
        TaskType::Classification | TaskType::Multilabel
    ) {
        info["labels"] = json!(manifest.task.classes.as_deref().unwrap_or_default());
    }
    info
}

fn route(method: &str, path: &str, body: &[u8], info: &Value, model: &Model) -> (u16, Value) {
    let single = path == "/predict";
    match (method, path) {
        ("GET", "/health") => (200, json!({"status": "ok"})),
        ("GET", "/model/info") => (200, info.clone()),
        ("POST", "/predict" | "/predict/batch") => match predictions(model, body, single) {
            Ok(rows) if single => match rows.as_slice() {
                [row] => (
                    200,
                    json!({"model_dir": info["model_dir"], "prediction": row}),
                ),
                _ => predict_error(internal("expected one prediction")),
            },
            Ok(rows) => (
                200,
                json!({"model_dir": info["model_dir"], "predictions": rows}),
            ),
            Err(err) => predict_error(err),
        },
        (_, "/health" | "/model/info" | "/predict" | "/predict/batch") => {
            error(405, invalid("method not allowed"))
        }
        _ => error(404, CliError::new("NOT_FOUND", "route not found")),
    }
}

fn predictions(model: &Model, body: &[u8], single: bool) -> Result<Vec<Value>, CliError> {
    let payload: Value =
        serde_json::from_slice(body).map_err(|err| invalid(format!("invalid JSON: {err}")))?;
    let payload = payload
        .as_object()
        .ok_or_else(|| invalid("expected a JSON object"))?;
    let (row_key, embedding_key) = if single {
        ("row", "embedding")
    } else {
        ("rows", "embeddings")
    };
    let inputs = |key| match (single, payload.get(key)?) {
        (true, value) => Some(std::slice::from_ref(value)),
        (false, Value::Array(rows)) if !rows.is_empty() => Some(rows.as_slice()),
        _ => None,
    };
    let (kind, batch) = match (payload.len(), inputs(row_key), inputs(embedding_key)) {
        (1, Some(rows), None) => {
            let cells = rows
                .iter()
                .map(tabular_row)
                .collect::<Result<Vec<_>, _>>()?;
            if !model.has_tabular_state() {
                return Err(predict::raw_encoder_unavailable(model));
            }
            (row_key, predict::score_tabular(model, &cells)?)
        }
        (1, None, Some(rows)) => {
            let bad = || match single {
                true => invalid("embedding must be a non-empty numeric array"),
                false => invalid("embeddings must be a rectangular numeric matrix"),
            };
            let rows = serde_json::from_value::<Vec<Vec<f64>>>(Value::Array(rows.to_vec()))
                .map_err(|_| bad())?;
            let width = rows.first().map_or(0, Vec::len);
            if width == 0 || rows.iter().any(|row| row.len() != width) {
                return Err(bad());
            }
            let matrix = Array2::from_shape_vec((rows.len(), width), rows.concat())
                .map_err(|err| invalid(err.to_string()))?;
            if model.manifest.encoders.len() != 1 {
                return Err(invalid("embeddings predict supports exactly one encoder"));
            }
            (embedding_key, predict::score_embeddings(model, &matrix)?)
        }
        _ => {
            return Err(invalid(format!(
                "expected exactly one of {row_key} or {embedding_key}"
            )));
        }
    };
    let inputs = (0..batch.scores.len())
        .map(|index| format!("{kind}:{index}"))
        .collect::<Vec<_>>();
    predict::rows(&inputs, None, model, &batch, true)
}

fn tabular_row(row: &Value) -> Result<Map<String, Value>, CliError> {
    row.as_object()
        .ok_or_else(|| invalid("each tabular row must be an object"))?
        .iter()
        .map(|(name, value)| {
            let cell = match value {
                Value::String(text) => text.clone(),
                Value::Number(number) if number.is_f64() => {
                    python_float_repr(number.as_f64().unwrap())
                }
                Value::Number(number) => number.to_string(),
                Value::Bool(true) => "True".into(),
                Value::Bool(false) => "False".into(),
                Value::Null => String::new(),
                _ => return Err(invalid("tabular cells must be scalar or null")),
            };
            Ok((name.clone(), Value::String(cell)))
        })
        .collect()
}

fn predict_error(err: CliError) -> (u16, Value) {
    match err.code.as_str() {
        "INVALID_INPUT" => error(400, err),
        "NOT_FOUND" => error(404, err),
        "NOT_IMPLEMENTED" => error(501, err),
        _ => error(500, internal("internal server error")),
    }
}

fn error(status: u16, err: CliError) -> (u16, Value) {
    let body = json!({"error": {"code": err.code, "message": err.message}});
    (status, body)
}

fn invalid(message: impl Into<String>) -> CliError {
    CliError::new("INVALID_INPUT", message)
}

fn internal(message: impl Into<String>) -> CliError {
    CliError::new("INTERNAL", message)
}

#[test]
fn multilabel_info_and_prediction_at_threshold() {
    let dir = tempfile::tempdir().unwrap();
    let mut head = scm_models::LogregTrainer::default()
        .fit_multilabel(
            &[-1., 1.],
            1,
            &[&[false, false], &[true, true]],
            &["a".into(), "b".into()],
        )
        .unwrap();
    // Zero input now gives both labels an exact sigmoid probability of 0.5.
    head.intercept.fill(0.);
    head.label_thresholds = Some(vec![0.5, 0.6]);
    let stamp = scm_models::ArtifactStamp {
        created_at: "2026-01-01T00:00:00Z".into(),
        fingerprint: "ab".repeat(32),
        dataset: "example".into(),
        version: "1".into(),
    };
    scm_models::write_artifact(dir.path(), &head, &stamp).unwrap();
    let model = Model::load(dir.path()).unwrap();
    let info = model_info(&model, dir.path().to_str().unwrap());
    let (status, response) = route("GET", "/model/info", b"", &info, &model);
    assert_eq!(status, 200);
    assert_eq!(response["task"], "multilabel");
    assert_eq!(response["labels"], json!(["a", "b"]));
    assert_eq!(response["head_family"], "logreg");

    let (status, body) = route(
        "POST",
        "/predict/batch",
        br#"{"embeddings":[[-4],[0],[4]]}"#,
        &info,
        &model,
    );
    assert_eq!(status, 200);
    let rows = &body["predictions"];
    assert_eq!(rows[0]["labels"], json!([]));
    assert_eq!(rows[1]["probabilities"], json!({"a": 0.5, "b": 0.5}));
    assert_eq!(rows[1]["labels"], json!(["a"]));
    assert_eq!(rows[2]["labels"], json!(["a", "b"]));
}
