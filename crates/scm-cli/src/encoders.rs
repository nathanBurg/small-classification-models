use std::collections::BTreeSet;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Duration;

use scm_core::{CliError, EncoderSpec, Modality};
use serde_json::{Value, json};
use ureq::http::{HeaderValue, Request, Uri};

pub fn show(name: &str, registry: Option<&Path>, json_mode: bool) -> Result<(), CliError> {
    let specs = load_merged(registry)?;
    let spec = scm_encoders::lookup_encoder(&specs, name).map_err(crate::embed::core_err)?;
    let entry = crate::REDACTOR.data(json!(spec), json_mode);
    if json_mode {
        return print_json(&json!({"command": "encoders.show", "encoder": entry}));
    }
    println!("{entry:#}");
    Ok(())
}

pub fn list(
    modality: Option<&str>,
    registry: Option<&Path>,
    json_mode: bool,
) -> Result<(), CliError> {
    let specs = load_merged(registry)?;
    let want = modality.map(parse_modality).transpose()?;
    let mut rows = Vec::new();
    for spec in &specs {
        if want
            .as_ref()
            .is_some_and(|modality| &spec.modality != modality)
        {
            continue;
        }
        let info = scm_encoders::encoder_info(spec);
        rows.push(json!({
            "name": info.id,
            "modality": info.modality,
            "model_id": spec.model_id,
            "revision": spec.revision,
            "pooling": spec.pooling,
            "dim": info.dim,
            "license": spec.license,
            "license_note": spec.license_note,
            "gated": spec.gated,
            "backends": spec.backends,
        }));
    }
    let data = json!({"command": "encoders.list", "encoders": rows});
    let data = crate::REDACTOR.data(data, json_mode);
    if json_mode {
        print_json(&data)
    } else {
        println!("name\tmodality\tdim");
        for row in data["encoders"].as_array().into_iter().flatten() {
            println!(
                "{}\t{}\t{}",
                row["name"].as_str().unwrap_or(""),
                row["modality"].as_str().unwrap_or(""),
                row["dim"]
            );
        }
        Ok(())
    }
}

fn parse_modality(value: &str) -> Result<Modality, CliError> {
    match value {
        "image" => Ok(Modality::Image),
        "text" => Ok(Modality::Text),
        "audio" => Ok(Modality::Audio),
        "tabular" => Ok(Modality::Tabular),
        "multimodal" => Ok(Modality::Multimodal),
        _ => Err(
            CliError::new("INVALID_INPUT", format!("unknown modality '{value}'"))
                .with_hint("Modality must be image, text, audio, tabular, or multimodal"),
        ),
    }
}

pub fn pull(
    name: &str,
    registry: Option<&Path>,
    out: Option<&Path>,
    json_mode: bool,
) -> Result<(), CliError> {
    let specs = load_merged(registry)?;
    let spec = scm_encoders::lookup_encoder(&specs, name)
        .map_err(crate::embed::core_err)?
        .clone();
    let token = hf_token();
    if spec.gated && token.is_none() {
        return Err(CliError::new("INVALID_INPUT", "HF_TOKEN is not set")
            .with_hint("Export HF_TOKEN to pull a gated encoder"));
    }
    let files = scm_encoders::files_for(&spec).map_err(crate::embed::core_err)?;
    if !safe_encoder_name(&spec.name) {
        return Err(CliError::new(
            "INVALID_INPUT",
            format!("encoder name {} is not a single path segment", spec.name),
        ));
    }
    let dest = encoder_dest(&spec.name, out);
    let written = scm_encoders::write_files(&dest, &files, token.as_deref(), fetch_file)
        .map_err(crate::embed::core_err)?;
    let pulled_from_hub = !files.is_empty() && std::env::var_os("SCM_ENCODER_SRC").is_none();
    if let Some(Ok(endpoint)) = pulled_from_hub.then(crate::hub::read_endpoint) {
        let repos: BTreeSet<_> = files.iter().map(|file| file.repo.as_str()).collect();
        for repo in repos {
            ping_config_json(&endpoint, repo);
        }
    }
    let data = json!({
        "command": "encoders.pull",
        "name": spec.name,
        "model_id": spec.model_id,
        "revision": spec.revision,
        "dest": absolute(&dest),
        "downloaded": !written.is_empty(),
        "files": written,
    });
    if json_mode {
        return print_json(&data);
    }
    println!("encoder\t{name}");
    println!("dest\t{}", data["dest"].as_str().unwrap_or(""));
    println!("files\t{}", written_count(&data));
    Ok(())
}

#[path = "encoders_hf.rs"]
mod hf_spec;

pub use hf_spec::add;
pub(crate) use hf_spec::{
    load_merged, manifest_hf, predict_encoder, registered_hf, resolve_embed_encoder,
};

fn absolute(path: &Path) -> String {
    std::fs::canonicalize(path)
        .or_else(|_| std::path::absolute(path))
        .unwrap_or_else(|_| path.to_path_buf())
        .display()
        .to_string()
}

fn written_count(data: &Value) -> usize {
    data["files"].as_array().map(Vec::len).unwrap_or(0)
}

pub(crate) fn safe_encoder_name(name: &str) -> bool {
    let mut bytes = name.bytes();
    matches!(bytes.next(), Some(b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9'))
        && bytes.all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
}

pub(crate) fn encoder_dest(name: &str, out: Option<&Path>) -> std::path::PathBuf {
    if let Some(path) = out {
        return path.to_path_buf();
    }
    if let Ok(value) = std::env::var("SCM_ENCODERS_DIR") {
        if !value.is_empty() {
            return std::path::PathBuf::from(value).join(name);
        }
    }
    let home = std::env::var_os("HOME")
        .filter(|value| !value.is_empty())
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from("/"));
    home.join(".cache/scm/encoders").join(name)
}

pub(crate) fn local_model_dir(dir: &Path) -> Result<PathBuf, CliError> {
    if dir.is_dir() {
        return Ok(dir.to_path_buf());
    }
    Err(CliError::new(
        "NOT_FOUND",
        format!("model directory not found: {}", dir.display()),
    ))
}

pub(crate) fn cached_model_dir(spec: &EncoderSpec) -> Result<PathBuf, CliError> {
    if spec.onnx.is_none() {
        return Err(CliError::new(
            "INVALID_INPUT",
            format!(
                "{} has no ONNX pins; pass --model-dir with the local ONNX directory",
                spec.name
            ),
        ));
    }
    if !safe_encoder_name(&spec.name) {
        return Err(CliError::new(
            "INVALID_INPUT",
            format!("encoder name {} is not a single path segment", spec.name),
        ));
    }
    let dest = encoder_dest(&spec.name, None);
    hf_spec::ensure_files(spec, &dest)?;
    Ok(dest)
}

fn hf_token() -> Option<String> {
    std::env::var("HF_TOKEN")
        .ok()
        .filter(|value| !value.trim().is_empty())
}

fn fetch_file(
    file: &scm_encoders::RemoteFile,
    token: Option<&str>,
    dest: &Path,
) -> Result<(), scm_core::Error> {
    let root = std::env::var("SCM_ENCODER_SRC").unwrap_or_default();
    if !root.is_empty() {
        return copy_local(&root, file, dest);
    }
    let endpoint =
        crate::hub::read_endpoint().map_err(|err| scm_core::Error::InvalidInput(err.message))?;
    fetch_from(&endpoint, file, token, dest)
}

fn fetch_from(
    endpoint: &str,
    file: &scm_encoders::RemoteFile,
    token: Option<&str>,
    dest: &Path,
) -> Result<(), scm_core::Error> {
    let result = fetch_hub(endpoint, file, token, dest);
    if result.is_err() {
        let _ = std::fs::remove_file(dest);
    }
    result
}

fn copy_local(
    root: &str,
    file: &scm_encoders::RemoteFile,
    dest: &Path,
) -> Result<(), scm_core::Error> {
    let src = Path::new(root).join(&file.filename);
    if !src.is_file() {
        return Err(scm_core::Error::InvalidInput(format!(
            "encoder file not found: {}",
            file.filename
        )));
    }
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent).map_err(scm_core::Error::Io)?;
    }
    std::fs::copy(&src, dest).map_err(scm_core::Error::Io)?;
    Ok(())
}

fn ping_config_json(endpoint: &str, repo: &str) {
    let safe_segment = |segment: &str| {
        let mut bytes = segment.bytes();
        bytes
            .next()
            .is_some_and(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
            && bytes.all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.'))
    };
    if !repo
        .split_once('/')
        .is_some_and(|(owner, name)| safe_segment(owner) && safe_segment(name))
        || endpoint.contains(['?', '#'])
    {
        return;
    }
    // The query file is on main, even when the encoder files are pinned.
    let Ok(uri) = format!("{endpoint}/{repo}/resolve/main/config.json").parse::<Uri>() else {
        return;
    };
    if !matches!(uri.scheme_str(), Some("http" | "https"))
        || uri
            .authority()
            .is_none_or(|value| value.as_str().contains('@'))
    {
        return;
    }
    let timeout = Some(Duration::from_secs(5));
    let agent: ureq::Agent = crate::hub::hub_agent_config()
        .timeout_global(timeout)
        .timeout_connect(timeout)
        .timeout_recv_response(timeout)
        .build()
        .into();
    let _ = agent.head(uri).call();
}

fn fetch_hub(
    endpoint: &str,
    file: &scm_encoders::RemoteFile,
    token: Option<&str>,
    dest: &Path,
) -> Result<(), scm_core::Error> {
    const MAX_REDIRECTS: usize = 5;
    let invalid = scm_core::Error::InvalidInput;
    let (repo, filename, revision) = (&file.repo, &file.filename, &file.revision);
    let mut uri: Uri = format!("{endpoint}/{repo}/resolve/{revision}/{filename}")
        .parse()
        .map_err(|_| invalid("HF_ENDPOINT must be an http or https URL".into()))?;
    let mut auth = token
        .map(|token| {
            let mut value = HeaderValue::from_str(&format!("Bearer {token}"))
                .map_err(|_| invalid("HF_TOKEN is not a valid bearer token".into()))?;
            value.set_sensitive(true);
            Ok::<_, scm_core::Error>(value)
        })
        .transpose()?;
    let agent: ureq::Agent = crate::hub::hub_agent_config()
        .timeout_connect(Some(Duration::from_secs(30)))
        .timeout_recv_response(Some(Duration::from_secs(60)))
        .build()
        .into();

    for hop in 0..=MAX_REDIRECTS {
        if token.is_some_and(|secret| uri.to_string().contains(secret)) {
            return Err(invalid(format!(
                "Hub URL contains HF_TOKEN for {repo}/{filename} at revision {revision}"
            )));
        }
        crate::hub::check_token_transport(&uri, auth.is_some())
            .map_err(|message| invalid(message.into()))?;
        let mut request = Request::builder().method("GET").uri(uri.clone());
        if let Some(value) = &auth {
            request = request.header("Authorization", value.clone());
        }
        let transport_error = |detail: &str| {
            let detail = scm_encoders::redact_token(detail, token);
            invalid(format!(
                "could not reach the Hub to fetch {filename}: {detail}"
            ))
        };
        let request = request
            .body(())
            .map_err(|err| transport_error(&err.to_string()))?;
        let mut response = agent
            .run(request)
            .map_err(|err| transport_error(&err.to_string()))?;
        let status = response.status();
        if status.is_success() {
            let write_error = |err: std::io::Error| {
                invalid(format!(
                    "could not download {repo}/{filename} at revision {revision}: {err}"
                ))
            };
            let mut output = std::fs::OpenOptions::new()
                .write(true)
                .truncate(true)
                .open(dest)
                .map_err(write_error)?;
            let mut reader = response.body_mut().as_reader();
            match file.size {
                Some(size) => std::io::copy(&mut reader.take(size.saturating_add(1)), &mut output),
                None => std::io::copy(&mut reader, &mut output),
            }
            .map_err(write_error)?;
            return Ok(());
        }
        if !matches!(status.as_u16(), 301 | 302 | 303 | 307 | 308) {
            let message = match status.as_u16() {
                401 | 403 if token.is_none() => {
                    format!("{repo}/{filename} is private or gated; set HF_TOKEN")
                }
                401 => format!(
                    "Hub authentication failed for {repo}/{filename}. The repo may be private or gated. Set HF_TOKEN with read access"
                ),
                403 => format!(
                    "access denied by the Hub for {repo}. The repo may be private or gated. Set HF_TOKEN and accept the model terms"
                ),
                404 => format!(
                    "{repo}/{filename} at revision {revision} was not found on the Hub (a private repo also returns 404 without a valid HF_TOKEN)"
                ),
                _ => format!(
                    "the Hub returned HTTP {} for {repo}/{filename}",
                    status.as_u16()
                ),
            };
            return Err(invalid(message));
        }
        if hop == MAX_REDIRECTS {
            break;
        }
        let next = response
            .headers()
            .get("Location")
            .and_then(|value| value.to_str().ok())
            .and_then(|location| resolve_redirect(&uri, location))
            .ok_or_else(|| {
                invalid(format!(
                    "invalid Hub redirect for {repo}/{filename} at revision {revision}"
                ))
            })?;
        if uri.scheme() != next.scheme() || uri.authority() != next.authority() {
            auth = None;
        }
        uri = next;
    }
    Err(invalid(format!(
        "too many Hub redirects for {repo}/{filename} at revision {revision}"
    )))
}

pub(crate) fn resolve_redirect(base: &Uri, location: &str) -> Option<Uri> {
    let location = location.split('#').next()?;
    let scheme = base.scheme_str()?;
    let authority = base.authority()?;
    let next: Uri = if location.starts_with("//") {
        format!("{scheme}:{location}").parse().ok()?
    } else if location.split(['/', '?']).next()?.contains(':') {
        location.parse().ok()?
    } else if location.is_empty() {
        base.clone()
    } else {
        let query_start = location.find('?').unwrap_or(location.len());
        let (path, query) = location.split_at(query_start);
        let path = if path.is_empty() {
            base.path().to_string()
        } else {
            let merged = if path.starts_with('/') {
                path.to_string()
            } else {
                format!("{}/{path}", base.path().rsplit_once('/')?.0)
            };
            let mut segments = Vec::new();
            for segment in merged[1..].split('/') {
                match segment {
                    "." => {}
                    ".." => {
                        segments.pop();
                    }
                    _ => segments.push(segment),
                }
            }
            if merged.ends_with("/.") || merged.ends_with("/..") {
                segments.push("");
            }
            format!("/{}", segments.join("/"))
        };
        format!("{scheme}://{authority}{path}{query}")
            .parse()
            .ok()?
    };
    (matches!(next.scheme_str(), Some("http" | "https"))
        && next
            .authority()
            .is_some_and(|value| !value.as_str().contains('@')))
    .then_some(next)
}

fn print_json(data: &Value) -> Result<(), CliError> {
    let text = serde_json::to_string_pretty(&json!({"success": true, "data": data}))
        .map_err(|err| CliError::new("INTERNAL", err.to_string()))?;
    println!("{text}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead, BufReader, Write};

    #[test]
    fn config_json_ping_sends_head_and_ignores_http_errors() {
        for status in ["200 OK", "404 Not Found"] {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            listener.set_nonblocking(true).unwrap();
            let endpoint = format!("http://{}", listener.local_addr().unwrap());
            let client = std::thread::spawn(move || super::ping_config_json(&endpoint, "org/toy"));
            let mut stream = loop {
                match listener.accept() {
                    Ok((stream, _)) => break stream,
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                        assert!(!client.is_finished(), "ping did not reach the mock server");
                        std::thread::sleep(std::time::Duration::from_millis(1));
                    }
                    Err(err) => panic!("mock server accept failed: {err}"),
                }
            };
            stream
                .set_read_timeout(Some(std::time::Duration::from_secs(5)))
                .unwrap();
            let mut reader = BufReader::new(&stream);
            let mut head = String::new();
            while !head.ends_with("\r\n\r\n") {
                assert_ne!(reader.read_line(&mut head).unwrap(), 0);
            }
            assert_eq!(
                head.lines().next(),
                Some("HEAD /org/toy/resolve/main/config.json HTTP/1.1")
            );
            assert!(!head.to_ascii_lowercase().contains("\nauthorization:"));
            write!(stream, "HTTP/1.1 {status}\r\nContent-Length: 0\r\n\r\n").unwrap();
            client.join().unwrap();
        }
    }

    #[test]
    fn config_json_ping_ignores_connection_errors() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        drop(listener);
        super::ping_config_json(&endpoint, "org/toy");
    }

    #[test]
    fn hub_fetch_refuses_userinfo_before_connecting() {
        let file = scm_encoders::RemoteFile {
            repo: "org/toy".into(),
            revision: "0123456789abcdef0123456789abcdef01234567".into(),
            filename: "model.onnx".into(),
            sha256: None,
            size: None,
        };
        let dest = tempfile::NamedTempFile::new().unwrap();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let endpoint = format!("http://evil@{}", listener.local_addr().unwrap());
        let err =
            super::fetch_hub(&endpoint, &file, Some("fixture-token"), dest.path()).unwrap_err();
        assert!(matches!(err, scm_core::Error::InvalidInput(message)
            if message.contains("userinfo")));
        assert_eq!(
            listener.accept().unwrap_err().kind(),
            std::io::ErrorKind::WouldBlock
        );
    }

    #[test]
    fn hub_fetch_refuses_plain_http_and_times_out_on_a_stalled_body() {
        use std::time::Duration;

        let file = scm_encoders::RemoteFile {
            repo: "org/toy".into(),
            revision: "0123456789abcdef0123456789abcdef01234567".into(),
            filename: "model.onnx".into(),
            sha256: None,
            size: None,
        };
        let dest = tempfile::NamedTempFile::new().unwrap();
        let token = Some("fixture-token");
        let err =
            super::fetch_hub("http://example.invalid", &file, token, dest.path()).unwrap_err();
        assert!(matches!(err, scm_core::Error::InvalidInput(message)
            if message.contains("plain HTTP")));

        let _timeout = crate::hub::set_test_body_timeout(Duration::from_millis(300));
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            crate::hub::mock_download(&mut stream, true);
        });
        let err = super::fetch_hub(&endpoint, &file, token, dest.path()).unwrap_err();
        server.join().unwrap();
        assert!(
            matches!(err, scm_core::Error::InvalidInput(ref message)
            if message.contains("could not download") && message.contains("timeout")),
            "{err}"
        );
    }

    #[test]
    fn failed_fetch_removes_the_partial_file() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(&stream);
            let mut head = String::new();
            while !head.ends_with("\r\n\r\n") {
                assert_ne!(reader.read_line(&mut head).unwrap(), 0);
            }
            write!(
                stream,
                "HTTP/1.1 200 Mock\r\nContent-Length: 100\r\n\r\npartial"
            )
            .unwrap();
        });
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("model.onnx");
        std::fs::File::create_new(&dest).unwrap();
        let file = scm_encoders::RemoteFile {
            repo: "org/toy".into(),
            revision: "0123456789abcdef0123456789abcdef01234567".into(),
            filename: "model.onnx".into(),
            sha256: None,
            size: None,
        };
        let result = super::fetch_from(&endpoint, &file, None, &dest);
        server.join().unwrap();
        assert!(result.is_err());
        assert!(!dest.exists());
    }
}
