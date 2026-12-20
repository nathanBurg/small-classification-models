//! Rust model publish and pull. Publish defaults to private. Pull writes the allowed
//! artifact files and checks `Model.load`. `*.safetensors` are Git LFS objects.

mod card;

use std::fs;
use std::io::{self, Read};
use std::path::{Component, Path, PathBuf};
use std::time::Duration;

use base64::Engine;
use scm_core::CliError;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use ureq::http::Uri;

const MAX_FILE: u64 = 32 * 1024 * 1024;
const PULL_FILES: [&str; 5] = [
    "manifest.json",
    "features.safetensors",
    "head.safetensors",
    "scm-cli.json",
    "README.md",
];

struct Reply {
    status: u16,
    body: Vec<u8>,
    location: Option<String>,
    link: Option<String>,
}

trait Hub {
    fn exchange(
        &self,
        method: &str,
        url: &str,
        kind: Option<&str>,
        extra: &[(&str, &str)],
        body: Option<&[u8]>,
    ) -> Result<Reply, CliError>;
}

struct CurlHub {
    token: String,
    endpoint: String,
}

impl Hub for CurlHub {
    fn exchange(
        &self,
        method: &str,
        url: &str,
        kind: Option<&str>,
        extra: &[(&str, &str)],
        body: Option<&[u8]>,
    ) -> Result<Reply, CliError> {
        if url_ok(&self.endpoint, url) {
            http_call(&self.token, method, url, kind, extra, body)
        } else {
            Err(fail(
                "INTERNAL",
                "refusing to call a URL outside the Hub endpoint",
            ))
        }
    }
}

#[rustfmt::skip]
pub fn publish(
    model: &str,
    repo: &str,
    leaderboard: Option<&Path>,
    benchmark: Option<&Path>,
    private: bool,
    dry_run: bool,
    json_mode: bool,
) -> Result<(), CliError> {
    let repo = repo_id(repo)?;
    let dir = model_path(model);
    let loaded = prepare_model(&dir)?;
    let (card, has_card_source) = card::generate(&dir, &loaded.manifest, leaderboard, benchmark)?;
    if card.as_bytes().windows(33).any(|w| w.starts_with(b"hf_") && w[3..].iter().all(u8::is_ascii_alphanumeric)) { return Err(fail("INVALID_INPUT", "Remove the Hugging Face token from README.md before publishing")); }
    let (files, skipped) = collect(&dir, &loaded.manifest.head.file)?;
    let config = config_bytes(&dir, &loaded.manifest)?;
    let warning = (!has_card_source)
        .then_some("no sweep leaderboard found; the model card uses manifest metrics only");
    let revision = if dry_run {
        None
    } else {
        let endpoint = read_endpoint()?;
        let client = CurlHub {
            token: read_token()?.ok_or_else(|| {
                fail("INVALID_INPUT", "HF_TOKEN is not set")
                    .with_hint("Set HF_TOKEN or HUGGING_FACE_HUB_TOKEN")
            })?,
            endpoint: endpoint.clone(),
        };
        Some(upload(
            &client,
            &endpoint,
            &repo,
            private,
            &loaded.manifest.artifact_id,
            &load_files(&dir, &files, &card, &config)?,
        )?)
    };
    emit(
        &json!({
            "command": "hub.publish", "repo_id": repo, "private": private,
            "dry_run": dry_run, "revision": revision, "model_dir": dir,
            "files": files, "skipped": skipped, "card": card,
        }),
        json_mode,
        warning,
        print_publish,
    )
}

pub fn pull(
    repo_input: &str,
    out: &str,
    revision_input: Option<&str>,
    json_mode: bool,
) -> Result<(), CliError> {
    let repo = repo_id(repo_input)?;
    let revision = clean_revision(revision_input)?;
    let dest = prepare_dest(&model_path(out))?;
    let endpoint = read_endpoint()?;
    let client = CurlHub {
        token: read_token()?.unwrap_or_default(),
        endpoint: endpoint.clone(),
    };
    let artifact = fetch(&client, &endpoint, &repo, revision.as_deref(), &dest)?;
    emit(
        &json!({
            "command": "hub.pull",
            "repo_id": repo_input,
            "revision": revision_input,
            "model_dir": dest,
            "artifact_id": artifact,
        }),
        json_mode,
        None,
        print_pull,
    )
}

fn upload(
    http: &dyn Hub,
    endpoint: &str,
    repo: &str,
    private: bool,
    artifact_id: &str,
    blobs: &[(String, Vec<u8>)],
) -> Result<String, CliError> {
    let info = call(http, "GET", &format!("{endpoint}/api/models/{repo}"), None)?;
    let created_repo = if info.status == 404 {
        let Some((org, name)) = repo.split_once('/') else {
            return Err(repo_err());
        };
        let body = json!({
            "name": name, "organization": org, "private": private,
            "exist_ok": true, "type": "model",
        })
        .to_string();
        let created = call(
            http,
            "POST",
            &format!("{endpoint}/api/repos/create"),
            Some(body.as_bytes()),
        )?;
        if created.status >= 400 {
            return Err(http_failure(&created));
        }
        true
    } else if info.status >= 400 {
        return Err(http_failure(&info));
    } else if json_flag(&info.body, "private") != Some(private) {
        return Err(refused(
            repo,
            if private {
                "repo is not private"
            } else {
                "repo is not public"
            },
        ));
    } else {
        false
    };
    let committed = commit_files(http, endpoint, repo, artifact_id, blobs).map_err(|mut err| {
        if created_repo {
            err.message = format!(
                "Repo {repo} was created on the Hub but is empty. {}",
                err.message
            );
        }
        err
    })?;
    revision_of(&committed.body)
}

fn commit_files(
    http: &dyn Hub,
    endpoint: &str,
    repo: &str,
    artifact_id: &str,
    blobs: &[(String, Vec<u8>)],
) -> Result<Reply, CliError> {
    let modes = preupload(http, endpoint, repo, blobs)?;
    let summary = format!("Publish SCM artifact {artifact_id}");
    let mut payload =
        json!({"key": "header", "value": {"summary": summary, "description": ""}}).to_string();
    payload.push('\n');
    for (name, bytes) in blobs {
        let row = if name.ends_with(".safetensors")
            || modes.get(name).map(String::as_str) == Some("lfs")
        {
            let oid = sha256_hex(bytes);
            lfs_upload(http, endpoint, repo, &oid, bytes)?;
            json!({"key": "lfsFile", "value": {"path": name, "algo": "sha256", "oid": oid, "size": bytes.len()}})
        } else {
            json!({"key": "file", "value": {"path": name, "encoding": "base64", "content": b64(bytes)}})
        };
        payload.push_str(&row.to_string());
        payload.push('\n');
    }
    let url = format!("{endpoint}/api/models/{repo}/commit/main");
    let committed = call(http, "POST", &url, Some(payload.as_bytes()))?;
    if committed.status >= 400 {
        return Err(http_failure(&committed));
    }
    Ok(committed)
}

fn preupload(
    http: &dyn Hub,
    endpoint: &str,
    repo: &str,
    blobs: &[(String, Vec<u8>)],
) -> Result<std::collections::HashMap<String, String>, CliError> {
    let listed: Vec<_> = blobs
        .iter()
        .map(|(path, bytes)| {
            json!({
                "path": path,
                "size": bytes.len(),
                "sample": b64(&bytes[..bytes.len().min(512)]),
            })
        })
        .collect();
    let body = json!({"files": listed}).to_string();
    let url = format!("{endpoint}/api/models/{repo}/preupload/main");
    let reply = call(http, "POST", &url, Some(body.as_bytes()))?;
    if reply.status >= 400 {
        return Err(http_failure(&reply));
    }
    let parsed: Value = serde_json::from_slice(&reply.body)
        .map_err(|_| fail("INVALID_INPUT", "Hub preupload response was not JSON"))?;
    let mut modes = std::collections::HashMap::new();
    let rows = parsed
        .get("files")
        .and_then(Value::as_array)
        .into_iter()
        .flatten();
    for row in rows {
        let path = row.get("path").and_then(Value::as_str);
        let mode = row.get("uploadMode").and_then(Value::as_str);
        if let (Some(path), Some(mode)) = (path, mode) {
            modes.insert(path.to_string(), mode.to_string());
        }
    }
    Ok(modes)
}

fn lfs_upload(
    http: &dyn Hub,
    endpoint: &str,
    repo: &str,
    oid: &str,
    bytes: &[u8],
) -> Result<(), CliError> {
    let body = json!({
        "operation": "upload", "transfers": ["basic"], "hash_algo": "sha256",
        "objects": [{"oid": oid, "size": bytes.len()}],
    })
    .to_string();
    let url = format!("{endpoint}/{repo}.git/info/lfs/objects/batch");
    let reply = call(http, "POST", &url, Some(body.as_bytes()))?;
    if reply.status >= 400 {
        return Err(http_failure(&reply));
    }
    let parsed: Value = serde_json::from_slice(&reply.body)
        .map_err(|_| fail("INVALID_INPUT", "Hub LFS batch response was not JSON"))?;
    let Some(object) = parsed
        .get("objects")
        .and_then(Value::as_array)
        .and_then(|rows| rows.first())
    else {
        return Err(fail(
            "INVALID_INPUT",
            "Hub LFS batch response had no objects",
        ));
    };
    if let Some(upload) = object.pointer("/actions/upload") {
        send_action(http, "PUT", upload, Some(bytes))?;
    }
    if let Some(verify) = object.pointer("/actions/verify") {
        let proof = json!({"oid": oid, "size": bytes.len()}).to_string();
        send_action(http, "POST", verify, Some(proof.as_bytes()))?;
    }
    Ok(())
}

fn send_action(
    http: &dyn Hub,
    method: &str,
    action: &Value,
    body: Option<&[u8]>,
) -> Result<Reply, CliError> {
    let Some(href) = action.get("href").and_then(Value::as_str) else {
        return Err(fail("INVALID_INPUT", "Hub LFS action is missing href"));
    };
    let owned = action.get("header").and_then(Value::as_object).map(|map| {
        map.iter()
            .filter_map(|(key, value)| value.as_str().map(|text| (key.clone(), text.to_string())))
            .collect::<Vec<_>>()
    });
    let owned = owned.unwrap_or_default();
    let extra: Vec<_> = owned
        .iter()
        .map(|(key, value)| (key.as_str(), value.as_str()))
        .collect();
    let kind = if method == "POST" {
        "application/vnd.git-lfs+json"
    } else {
        "application/octet-stream"
    };
    let reply = http.exchange(method, href, Some(kind), &extra, body)?;
    if reply.status >= 400 {
        Err(http_failure(&reply))
    } else {
        Ok(reply)
    }
}

fn call(http: &dyn Hub, method: &str, url: &str, body: Option<&[u8]>) -> Result<Reply, CliError> {
    let kind = if url.contains("/info/lfs/") {
        Some("application/vnd.git-lfs+json")
    } else if url.contains("/commit/") {
        Some("application/x-ndjson")
    } else if body.is_some() {
        Some("application/json")
    } else {
        None
    };
    http.exchange(method, url, kind, &[], body)
}

fn repo_id(repo: &str) -> Result<String, CliError> {
    let repo = repo.trim();
    let mut parts = repo.split('/');
    match (parts.next(), parts.next(), parts.next()) {
        (Some(ns), Some(name), None) if part_ok(ns) && part_ok(name) => Ok(repo.to_string()),
        _ => Err(repo_err()),
    }
}

fn part_ok(part: &str) -> bool {
    let bytes = part.as_bytes();
    !bytes.is_empty()
        && bytes.len() <= 96
        && bytes[0].is_ascii_alphanumeric()
        && bytes[bytes.len() - 1].is_ascii_alphanumeric()
        && bytes
            .iter()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
}

fn refused(repo: &str, why: &str) -> CliError {
    fail(
        "INVALID_INPUT",
        format!("refusing to publish to {repo}: {why}"),
    )
    .with_hint("Use --public for an existing public repo or --private for a private repo")
}

fn prepare_model(dir: &Path) -> Result<scm_models::Model, CliError> {
    let meta = fs::symlink_metadata(dir).map_err(|err| {
        if err.kind() == io::ErrorKind::NotFound {
            fail("NOT_FOUND", format!("Model not found: {}", dir.display()))
                .with_hint("Pass a model directory and a Hub repo id like namespace/name")
        } else {
            io_err(dir, err)
        }
    })?;
    if meta.file_type().is_symlink() {
        return Err(fail(
            "INVALID_INPUT",
            "refusing to publish a symlinked model directory",
        ));
    }
    if !meta.is_dir() {
        return Err(fail("INVALID_INPUT", "model path is not a directory"));
    }
    scm_models::Model::load(dir).map_err(|err| fail("INVALID_INPUT", err.to_string()))
}

fn collect(dir: &Path, head: &str) -> Result<(Vec<String>, Vec<String>), CliError> {
    let mut keep = Vec::new();
    let mut skip = Vec::new();
    let mut pending = vec![dir.to_path_buf()];
    while let Some(parent) = pending.pop() {
        for entry in fs::read_dir(&parent).map_err(|err| io_err(&parent, err))? {
            let entry = entry.map_err(|err| io_err(&parent, err))?;
            let path = entry.path();
            let kind = entry.file_type().map_err(|err| io_err(&path, err))?;
            if kind.is_dir() {
                pending.push(path);
                continue;
            }
            let rel = path.strip_prefix(dir).expect("child path");
            let rel = rel
                .iter()
                .map(|part| part.to_string_lossy())
                .collect::<Vec<_>>()
                .join("/");
            if matches!(rel.as_str(), "README.md" | "config.json") {
                continue;
            }
            if kind.is_file() && allowed(&rel, head) {
                keep.push(rel);
            } else {
                skip.push(rel);
            }
        }
    }
    if !keep.iter().any(|name| name == head) {
        return Err(fail(
            "INVALID_INPUT",
            "refusing to publish without the manifest head file",
        ));
    }
    keep.push("README.md".into());
    keep.push("config.json".into());
    keep.sort();
    skip.sort();
    Ok((keep, skip))
}

fn allowed(rel: &str, head: &str) -> bool {
    !bad_path(rel)
        && (rel == head
            || matches!(
                rel,
                "manifest.json" | "features.safetensors" | "head.safetensors" | "scm-cli.json"
            ))
}

fn config_bytes(dir: &Path, manifest: &scm_core::ModelManifest) -> Result<Vec<u8>, CliError> {
    let path = dir.join("config.json");
    if path.try_exists().map_err(|err| io_err(&path, err))? {
        return checked_file(dir, "config.json");
    }
    let mut config = json!({"library_name": "scm", "format": "scm-model"});
    if let Some(encoder) = manifest.encoders.first() {
        config["encoder"] = json!(encoder.model_id);
    }
    Ok(config.to_string().into_bytes())
}

fn load_files(
    dir: &Path,
    files: &[String],
    card: &str,
    config: &[u8],
) -> Result<Vec<(String, Vec<u8>)>, CliError> {
    files
        .iter()
        .map(|name| {
            let bytes = match name.as_str() {
                "README.md" => card.as_bytes().to_vec(),
                "config.json" => config.to_vec(),
                _ => checked_file(dir, name)?,
            };
            Ok((name.clone(), bytes))
        })
        .collect()
}

fn checked_file(dir: &Path, name: &str) -> Result<Vec<u8>, CliError> {
    if bad_path(name) || name.contains('/') || name.contains('\\') {
        return Err(fail("INVALID_INPUT", format!("refusing to upload {name}")));
    }
    let path = dir.join(name);
    let meta = fs::symlink_metadata(&path).map_err(|err| io_err(&path, err))?;
    if meta.file_type().is_symlink() || !meta.is_file() || meta.len() > MAX_FILE {
        return Err(fail("INVALID_INPUT", format!("refusing to upload {name}")));
    }
    fs::read(&path).map_err(|err| io_err(&path, err))
}

pub(crate) fn read_endpoint() -> Result<String, CliError> {
    let raw = std::env::var("HF_ENDPOINT").unwrap_or_else(|_| "https://huggingface.co".into());
    let endpoint = raw.trim().trim_end_matches('/').to_string();
    if endpoint.starts_with("https://") || endpoint.starts_with("http://") {
        Ok(endpoint)
    } else {
        Err(fail(
            "INVALID_INPUT",
            "HF_ENDPOINT must be an http or https URL",
        ))
    }
}

fn read_token() -> Result<Option<String>, CliError> {
    for key in ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"] {
        let Ok(value) = std::env::var(key) else {
            continue;
        };
        let token = value.trim();
        if token.is_empty() {
            continue;
        }
        if token
            .chars()
            .any(|ch| ch.is_control() || ch.is_whitespace())
        {
            return Err(fail("INVALID_INPUT", "HF_TOKEN contains whitespace"));
        }
        return Ok(Some(token.to_string()));
    }
    Ok(None)
}

fn url_ok(endpoint: &str, url: &str) -> bool {
    let under = url == endpoint
        || url.starts_with(&format!("{endpoint}/"))
        || url.starts_with(&format!("{endpoint}?"));
    if under {
        return true;
    }
    let Some(rest) = url.strip_prefix("https://") else {
        return false;
    };
    let host = rest.split(['/', '?', '#']).next().unwrap_or("");
    host == "huggingface.co" || host.ends_with(".hf.co") || host.ends_with(".huggingface.co")
}

pub(crate) fn check_token_transport(uri: &Uri, authenticated: bool) -> Result<(), &'static str> {
    if !authenticated {
        return Ok(());
    }
    if uri
        .authority()
        .is_some_and(|value| value.as_str().contains('@'))
    {
        return Err("refusing to send HF_TOKEN to a URL with userinfo");
    }
    if uri.scheme() == Some(&ureq::http::uri::Scheme::HTTP)
        && !uri.host().is_some_and(|host| {
            host.eq_ignore_ascii_case("localhost") || matches!(host, "127.0.0.1" | "::1" | "[::1]")
        })
    {
        return Err("refusing to send HF_TOKEN over plain HTTP outside localhost");
    }
    Ok(())
}

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_BODY_TIMEOUT: std::cell::Cell<Option<Duration>> = const {
        std::cell::Cell::new(None)
    };
}

#[cfg(test)]
pub(crate) fn set_test_body_timeout(timeout: Duration) -> impl Drop {
    TEST_BODY_TIMEOUT.set(Some(timeout));
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            TEST_BODY_TIMEOUT.set(None);
        }
    }
    Reset
}

pub(crate) fn hub_agent_config() -> ureq::config::ConfigBuilder<ureq::typestate::AgentScope> {
    let body_timeout = Duration::from_secs(60);
    #[cfg(test)]
    let body_timeout = TEST_BODY_TIMEOUT.with(|timeout| timeout.get().unwrap_or(body_timeout));

    let tls = ureq::tls::TlsConfig::builder();
    #[cfg(windows)]
    let tls = tls.provider(ureq::tls::TlsProvider::NativeTls);
    #[cfg(not(windows))]
    let tls = tls
        .provider(ureq::tls::TlsProvider::Rustls)
        .root_certs(ureq::tls::RootCerts::PlatformVerifier);

    ureq::Agent::config_builder()
        .http_status_as_error(false)
        .max_redirects(0)
        .tls_config(tls.build())
        .timeout_per_read(Some(body_timeout))
}

fn http_call(
    token: &str,
    method: &str,
    url: &str,
    kind: Option<&str>,
    extra: &[(&str, &str)],
    body: Option<&[u8]>,
) -> Result<Reply, CliError> {
    if !token.is_empty() && url.contains(token) {
        return Err(fail(
            "INTERNAL",
            "refusing to call a URL that contains the token",
        ));
    }
    let uri: Uri = url
        .parse()
        .map_err(|_| fail("INVALID_INPUT", "invalid Hub URL"))?;
    check_token_transport(&uri, !token.is_empty())
        .map_err(|message| fail("INVALID_INPUT", message))?;
    let agent: ureq::Agent = hub_agent_config()
        .timeout_global(Some(Duration::from_secs(60)))
        .build()
        .into();
    let mut builder = ureq::http::Request::builder().method(method).uri(uri);
    let has_auth = extra
        .iter()
        .any(|(key, _)| key.eq_ignore_ascii_case("authorization"));
    if !has_auth && !token.is_empty() {
        builder = builder.header("Authorization", format!("Bearer {token}"));
    }
    if let Some(kind) = kind {
        builder = builder.header("Content-Type", kind);
    }
    for (key, value) in extra {
        let safe = (token.is_empty() || !value.contains(token))
            && !key.contains('\n')
            && !value.contains('\n');
        if safe {
            builder = builder.header(*key, *value);
        }
    }
    let request = builder
        .body(body.unwrap_or(b""))
        .map_err(|err| hub_io(token, &err.to_string()))?;
    let mut response = agent
        .run(request)
        .map_err(|err| hub_io(token, &err.to_string()))?;
    let location = response
        .headers()
        .get("location")
        .and_then(|value| value.to_str().ok())
        .map(ToOwned::to_owned);
    let link = response
        .headers()
        .get("link")
        .and_then(|value| value.to_str().ok())
        .map(ToOwned::to_owned);
    let status = response.status().as_u16();
    let bytes = read_capped(token, response.body_mut().as_reader())?;
    Ok(Reply {
        status,
        body: bytes,
        location,
        link,
    })
}

fn read_capped(token: &str, mut reader: impl Read) -> Result<Vec<u8>, CliError> {
    let mut buf = Vec::new();
    let mut chunk = [0_u8; 8192];
    loop {
        let n = reader
            .read(&mut chunk)
            .map_err(|err| hub_io(token, &err.to_string()))?;
        if n == 0 {
            return Ok(buf);
        }
        if buf.len() + n > MAX_FILE as usize {
            return Err(fail("INVALID_INPUT", "Hub response exceeds 32MiB"));
        }
        buf.extend_from_slice(&chunk[..n]);
    }
}

fn hub_io(token: &str, detail: &str) -> CliError {
    fail(
        "INVALID_INPUT",
        format!("Hub request failed: {}", scrub(token, detail)),
    )
    .with_hint("Check HF_ENDPOINT and network access to the Hub")
}

fn json_flag(body: &[u8], key: &str) -> Option<bool> {
    serde_json::from_slice::<Value>(body)
        .ok()
        .and_then(|value| value.get(key).and_then(Value::as_bool))
}

fn revision_of(body: &[u8]) -> Result<String, CliError> {
    let value: Value = serde_json::from_slice(body).unwrap_or(Value::Null);
    for key in ["commitOid", "oid", "commit_oid"] {
        let text = value.get(key).and_then(Value::as_str).unwrap_or("").trim();
        if !text.is_empty() {
            return Ok(text.to_string());
        }
    }
    Err(fail("INVALID_INPUT", "Hub commit response had no revision"))
}

fn scrub(token: &str, text: &str) -> String {
    let mut out = if token.is_empty() {
        text.to_string()
    } else {
        text.replace(token, "[redacted]")
    };
    for key in ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"] {
        if let Ok(value) = std::env::var(key) {
            let value = value.trim();
            if !value.is_empty() {
                out = out.replace(value, "[redacted]");
            }
        }
    }
    out
}

fn b64(data: &[u8]) -> String {
    base64::engine::general_purpose::STANDARD.encode(data)
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(64);
    for byte in Sha256::digest(bytes) {
        const HEX: &[u8] = b"0123456789abcdef";
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0xf) as usize] as char);
    }
    out
}

fn model_path(path: &str) -> PathBuf {
    let path: PathBuf = Path::new(path)
        .components()
        .filter(|part| *part != Component::CurDir)
        .collect();
    if path.as_os_str().is_empty() {
        PathBuf::from(".")
    } else {
        path
    }
}

fn bad_path(path: &str) -> bool {
    path.is_empty()
        || path
            .split(['/', '\\'])
            .any(|part| part.is_empty() || part == "." || part == "..")
}

fn fail(code: &str, message: impl Into<String>) -> CliError {
    CliError::new(code, message.into())
}

fn repo_err() -> CliError {
    fail("INVALID_INPUT", "repo must be namespace/name").with_hint("Pass --repo namespace/name")
}

pub(crate) fn token_rejected() -> CliError {
    fail(
        "INVALID_INPUT",
        "The Hub repo may be private or gated. Set HF_TOKEN with access to this repo",
    )
}

fn http_failure(reply: &Reply) -> CliError {
    if matches!(reply.status, 401 | 403) {
        return token_rejected();
    }
    let detail = scrub("", String::from_utf8_lossy(&reply.body).trim());
    let end = detail.len().min(80);
    fail(
        "INVALID_INPUT",
        format!("HTTP {} {}", reply.status, &detail[..end]),
    )
}

fn success_text(data: &Value, warning: Option<&str>) -> Result<String, CliError> {
    let mut payload = json!({"success": true, "data": data});
    if let Some(warning) = warning {
        payload["warnings"] = json!([warning]);
    }
    serde_json::to_string_pretty(&payload).map_err(|err| fail("INTERNAL", err.to_string()))
}

fn emit(
    data: &Value,
    json_mode: bool,
    warning: Option<&str>,
    human: impl Fn(&Value),
) -> Result<(), CliError> {
    let data = crate::REDACTOR.data(data.clone(), json_mode);
    let warning = warning.map(|text| crate::REDACTOR.text(text, !json_mode));
    if json_mode {
        println!("{}", success_text(&data, warning.as_deref())?);
    } else {
        human(&data);
        println!("model: {}", data["model_dir"].as_str().unwrap_or_default());
        if let Some(warning) = warning {
            eprintln!("warning: {warning}");
        }
    }
    Ok(())
}

fn print_publish(data: &Value) {
    let repo = data["repo_id"].as_str().unwrap_or("");
    let dry_run = data["dry_run"] == true;
    println!(
        "repo: {repo}\nprivate: {}\ndry_run: {dry_run}",
        data["private"]
    );
    if let Some(revision) = data["revision"].as_str() {
        println!("revision: {revision}");
    }
    for key in ["files", "skipped"] {
        if let Some(files) = data[key]
            .as_array()
            .filter(|files| key == "files" || !files.is_empty())
        {
            println!("{key}:");
            for file in files.iter().filter_map(Value::as_str) {
                println!("{file}");
            }
        }
    }
    if dry_run {
        print!("{}", data["card"].as_str().unwrap_or_default());
    }
}

fn io_err(path: &Path, err: io::Error) -> CliError {
    fail("INVALID_INPUT", format!("{}: {err}", path.display()))
}

fn clean_revision(revision: Option<&str>) -> Result<Option<String>, CliError> {
    let Some(raw) = revision else {
        return Ok(None);
    };
    let text = raw.trim();
    if text.is_empty() || bad_path(text) || text.contains(['?', '#', ' ', '%']) {
        return Err(fail("INVALID_INPUT", "revision must be a non-empty string"));
    }
    Ok(Some(text.to_string()))
}

fn prepare_dest(dest: &Path) -> Result<std::path::PathBuf, CliError> {
    if let Ok(meta) = fs::symlink_metadata(dest) {
        if meta.file_type().is_symlink() {
            return Err(fail("INVALID_INPUT", "refusing to pull into a symlink"));
        }
        if !meta.is_dir() {
            return Err(fail("INVALID_INPUT", "output path is not a directory"));
        }
        let mut kids = fs::read_dir(dest).map_err(|err| io_err(dest, err))?;
        if kids.next().is_some() {
            return Err(fail("INVALID_INPUT", "output directory is not empty"));
        }
    }
    fs::create_dir_all(dest).map_err(|err| io_err(dest, err))?;
    Ok(dest.to_path_buf())
}

fn fetch(
    http: &dyn Hub,
    endpoint: &str,
    repo: &str,
    revision: Option<&str>,
    dest: &Path,
) -> Result<String, CliError> {
    let rev = revision.unwrap_or("main");
    let listed = list_files(http, endpoint, repo, rev)?;
    let mut names: Vec<&str> = PULL_FILES
        .iter()
        .copied()
        .filter(|name| listed.iter().any(|got| got == name))
        .collect();
    names.sort_unstable();
    let mut saved = Vec::with_capacity(names.len());
    for name in names {
        saved.push((name, download_one(http, endpoint, repo, rev, name)?));
    }
    for (name, bytes) in &saved {
        let path = dest.join(name);
        fs::write(&path, bytes).map_err(|err| io_err(&path, err))?;
    }
    let model =
        scm_models::Model::load(dest).map_err(|err| fail("INVALID_INPUT", err.to_string()))?;
    Ok(model.manifest.artifact_id)
}

fn list_files(
    http: &dyn Hub,
    endpoint: &str,
    repo: &str,
    rev: &str,
) -> Result<Vec<String>, CliError> {
    let mut url = format!("{endpoint}/api/models/{repo}/tree/{rev}?recursive=1");
    let mut files = Vec::new();
    for _ in 0..8 {
        let reply = call(http, "GET", &url, None)?;
        if reply.status == 404 {
            return Err(missing(repo));
        }
        if reply.status >= 400 {
            return Err(http_failure(&reply));
        }
        files.extend(paths_of(&reply.body)?);
        match next_link(reply.link.as_deref()) {
            Some(next) => url = next,
            None => return Ok(files),
        }
    }
    Err(fail("INVALID_INPUT", "Hub file list did not finish"))
}

fn paths_of(body: &[u8]) -> Result<Vec<String>, CliError> {
    let parsed: Value = serde_json::from_slice(body)
        .map_err(|_| fail("INVALID_INPUT", "Hub file list was not JSON"))?;
    let rows = parsed
        .as_array()
        .ok_or_else(|| fail("INVALID_INPUT", "Hub file list was not JSON"))?;
    let mut files = Vec::new();
    for row in rows {
        let path = row.get("path").and_then(Value::as_str).unwrap_or("");
        if bad_path(path) || path.starts_with('/') || path.contains('\\') {
            return Err(fail(
                "INVALID_INPUT",
                format!("refusing to pull unsafe path {path}"),
            ));
        }
        if row.get("type").and_then(Value::as_str).unwrap_or("file") == "file" {
            files.push(path.to_string());
        }
    }
    Ok(files)
}

fn next_link(header: Option<&str>) -> Option<String> {
    let header = header?;
    for part in header.split(',') {
        let part = part.trim();
        if !part.contains("rel=\"next\"") {
            continue;
        }
        let start = part.find('<')? + 1;
        let end = part.find('>')?;
        if start < end {
            return Some(part[start..end].to_string());
        }
    }
    None
}

fn download_one(
    http: &dyn Hub,
    endpoint: &str,
    repo: &str,
    rev: &str,
    name: &str,
) -> Result<Vec<u8>, CliError> {
    if !PULL_FILES.contains(&name) || bad_path(name) {
        return Err(fail("INVALID_INPUT", format!("refusing to pull {name}")));
    }
    let url = format!("{endpoint}/{repo}/resolve/{rev}/{name}");
    let reply = follow_once(http, &url, call(http, "GET", &url, None)?)?;
    if reply.status == 404 {
        return Err(missing(repo));
    }
    if reply.status >= 400 {
        return Err(http_failure(&reply));
    }
    if let Some((oid, size)) = lfs_pointer(&reply.body) {
        lfs_download(http, endpoint, repo, &oid, size)
    } else {
        capped(&reply.body)
    }
}

fn follow_once(http: &dyn Hub, url: &str, reply: Reply) -> Result<Reply, CliError> {
    if !matches!(reply.status, 301 | 302 | 303 | 307 | 308) {
        return Ok(reply);
    }
    let Some(loc) = reply.location.as_deref() else {
        return Err(fail("INVALID_INPUT", "Hub redirect had no URL"));
    };
    let uri = url
        .parse()
        .ok()
        .and_then(|base| crate::encoders::resolve_redirect(&base, loc))
        .ok_or_else(|| fail("INVALID_INPUT", "invalid Hub redirect"))?;
    let next = http.exchange("GET", &uri.to_string(), None, &[], None)?;
    if matches!(next.status, 301 | 302 | 303 | 307 | 308) {
        Err(fail("INVALID_INPUT", "Hub redirect was not followed"))
    } else {
        Ok(next)
    }
}

fn lfs_pointer(body: &[u8]) -> Option<(String, u64)> {
    if body.len() > 1024 {
        return None;
    }
    let text = std::str::from_utf8(body).ok()?;
    if !text.starts_with("version https://git-lfs.github.com/spec/v1\n") {
        return None;
    }
    let mut oid = None;
    let mut size = None;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("oid sha256:") {
            let rest = rest.to_ascii_lowercase();
            if rest.len() == 64 && rest.chars().all(|ch| ch.is_ascii_hexdigit()) {
                oid = Some(rest);
            }
        } else if let Some(rest) = line.strip_prefix("size ") {
            size = rest.parse().ok();
        }
    }
    Some((oid?, size?))
}

fn lfs_download(
    http: &dyn Hub,
    endpoint: &str,
    repo: &str,
    oid: &str,
    size: u64,
) -> Result<Vec<u8>, CliError> {
    if size > MAX_FILE {
        return Err(fail("INVALID_INPUT", "Hub response exceeds 32MiB"));
    }
    let payload = json!({
        "operation": "download",
        "transfers": ["basic"],
        "hash_algo": "sha256",
        "objects": [{"oid": oid, "size": size}],
    })
    .to_string();
    let url = format!("{endpoint}/{repo}.git/info/lfs/objects/batch");
    let reply = call(http, "POST", &url, Some(payload.as_bytes()))?;
    if reply.status >= 400 {
        return Err(http_failure(&reply));
    }
    let parsed: Value = serde_json::from_slice(&reply.body)
        .map_err(|_| fail("INVALID_INPUT", "Hub LFS batch response was not JSON"))?;
    let Some(action) = parsed.pointer("/objects/0/actions/download") else {
        return Err(fail(
            "INVALID_INPUT",
            "Hub LFS batch response had no objects",
        ));
    };
    let got = send_action(http, "GET", action, None)?;
    if sha256_hex(&got.body) != oid {
        return Err(fail("INVALID_INPUT", "Hub LFS object sha256 mismatch"));
    }
    capped(&got.body)
}

fn capped(bytes: &[u8]) -> Result<Vec<u8>, CliError> {
    if bytes.len() as u64 > MAX_FILE {
        Err(fail("INVALID_INPUT", "Hub response exceeds 32MiB"))
    } else {
        Ok(bytes.to_vec())
    }
}

fn missing(repo: &str) -> CliError {
    fail("NOT_FOUND", format!("Hub repo not found: {repo}"))
        .with_hint("Pass a model directory and a Hub repo id like namespace/name")
}

fn print_pull(data: &Value) {
    let repo = data["repo_id"].as_str().unwrap_or("");
    let artifact = data["artifact_id"].as_str().unwrap_or("");
    println!("repo: {repo}\nartifact_id: {artifact}");
}

#[cfg(test)]
pub(crate) fn mock_download(stream: &mut std::net::TcpStream, stall: bool) {
    use std::io::Write;

    mock_download_headers(stream);
    if stall {
        // Keep the response open until the client disconnects, with a fallback
        // deadline so a missing client timeout cannot hang the test.
        let _ = stream.read(&mut [0]);
    } else {
        stream.write_all(b"done").unwrap();
    }
}

#[cfg(test)]
fn mock_download_headers(stream: &mut std::net::TcpStream) {
    use std::io::{BufRead, BufReader, Write};

    stream
        .set_read_timeout(Some(Duration::from_secs(3)))
        .unwrap();
    let mut reader = BufReader::new(&mut *stream);
    let mut line = String::new();
    loop {
        line.clear();
        assert_ne!(reader.read_line(&mut line).unwrap(), 0);
        if line == "\r\n" {
            break;
        }
    }
    stream
        .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\nConnection: close\r\n\r\n")
        .unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    #[test]
    fn token_transport_checks_the_parsed_host() {
        for url in [
            "https://example.com/model",
            "http://127.0.0.1:1234/model",
            "http://localhost:1234/model",
            "http://LOCALHOST:1234/model",
            "http://[::1]:1234/model",
        ] {
            assert_eq!(check_token_transport(&url.parse().unwrap(), true), Ok(()));
        }
        for url in [
            "http://example.com/model",
            "http://localhost.evil.com/model",
            "http://127.0.0.1.evil.com/model",
            "http://127.0.0.1@evil.com/model",
            "http://[::ffff:127.0.0.1]/model",
        ] {
            let uri = url.parse().unwrap();
            assert!(check_token_transport(&uri, true).is_err(), "{url}");
            assert_eq!(check_token_transport(&uri, false), Ok(()));
        }
        for url in [
            "http://evil@localhost:1234",
            "http://user:pw@127.0.0.1/",
            "https://u@example.com",
        ] {
            let uri = url.parse().unwrap();
            assert!(
                check_token_transport(&uri, true)
                    .unwrap_err()
                    .contains("userinfo")
            );
            assert_eq!(check_token_transport(&uri, false), Ok(()));
        }
    }

    #[test]
    fn http_call_refuses_a_disallowed_host_before_connecting() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        // A mapped address reaches the listener but is outside the exact allowlist.
        let url = format!(
            "http://[::ffff:127.0.0.1]:{}/model",
            listener.local_addr().unwrap().port()
        );
        let err = http_call("fixture-token", "GET", &url, None, &[], None)
            .err()
            .expect("the HTTP token gate should refuse the request");
        assert_eq!(err.code, "INVALID_INPUT");
        assert!(err.message.contains("plain HTTP"), "{}", err.message);
        assert_eq!(
            listener.accept().unwrap_err().kind(),
            io::ErrorKind::WouldBlock
        );
    }

    #[test]
    fn hub_agent_uses_platform_tls_provider() {
        let config = hub_agent_config().build();
        let tls = config.tls_config();
        #[cfg(windows)]
        assert_eq!(tls.provider(), ureq::tls::TlsProvider::NativeTls);
        #[cfg(not(windows))]
        {
            assert_eq!(tls.provider(), ureq::tls::TlsProvider::Rustls);
            assert!(matches!(
                tls.root_certs(),
                ureq::tls::RootCerts::PlatformVerifier
            ));
        }
    }

    #[test]
    fn http_call_times_out_on_stalled_body_and_reads_complete_body() {
        let _timeout = set_test_body_timeout(Duration::from_millis(300));
        for stall in [false, true] {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let url = format!("http://{}/model", listener.local_addr().unwrap());
            let server = std::thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                mock_download(&mut stream, stall);
            });
            let reply = http_call("fixture-token", "GET", &url, None, &[], None);
            server.join().unwrap();
            if stall {
                let err = reply.err().expect("the stalled body should time out");
                assert_eq!(err.code, "INVALID_INPUT");
                assert!(err.message.contains("timeout"), "{}", err.message);
            } else {
                assert_eq!(reply.unwrap().body, b"done");
            }
        }
    }

    #[test]
    fn http_call_reads_steady_body_beyond_per_read_timeout() {
        use std::io::Write;

        let _timeout = set_test_body_timeout(Duration::from_millis(250));
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/model", listener.local_addr().unwrap());
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            mock_download_headers(&mut stream);
            stream.flush().unwrap();
            // Four 90 ms gaps exceed the 250 ms timeout in total.
            for byte in b"done" {
                std::thread::sleep(Duration::from_millis(90));
                stream.write_all(&[*byte]).unwrap();
                stream.flush().unwrap();
            }
        });
        let reply = http_call("fixture-token", "GET", &url, None, &[], None).unwrap();
        server.join().unwrap();
        assert_eq!(reply.body, b"done");
    }

    struct Hit {
        method: String,
        url: String,
        body: Vec<u8>,
    }
    #[derive(Default)]
    struct Mock {
        hits: Mutex<Vec<Hit>>,
        public_repo: bool,
        fail_at: Option<&'static str>,
    }

    fn answer(public_repo: bool, method: &str, url: &str, body: &[u8]) -> (u16, &'static str) {
        if url.contains("/preupload/") {
            let request: Value = serde_json::from_slice(body).unwrap();
            let files = request["files"].as_array().unwrap();
            if files.iter().any(|file| !file["sample"].is_string()) {
                return (400, "expected string at files[].sample");
            }
            return (
                200,
                r#"{"files":[{"path":"head.safetensors","uploadMode":"lfs"}]}"#,
            );
        }
        if url.contains("/info/lfs/") {
            return (
                200,
                r#"{"objects":[{"actions":{"upload":{"href":"https://hub.test/lfs"}}}]}"#,
            );
        }
        if url.contains("/commit/") {
            return (200, r#"{"commitOid":"abc123"}"#);
        }
        if public_repo {
            return (200, r#"{"private":false}"#);
        }
        if method == "GET" {
            return (404, "{}");
        }
        (200, "{}")
    }

    impl Hub for Mock {
        fn exchange(
            &self,
            method: &str,
            url: &str,
            _: Option<&str>,
            _: &[(&str, &str)],
            body: Option<&[u8]>,
        ) -> Result<Reply, CliError> {
            self.hits.lock().unwrap().push(Hit {
                method: method.into(),
                url: url.into(),
                body: body.unwrap_or_default().to_vec(),
            });
            let (status, text) = if self.fail_at.is_some_and(|path| url.ends_with(path)) {
                (500, "upload failed")
            } else {
                answer(self.public_repo, method, url, body.unwrap_or_default())
            };
            Ok(Reply {
                status,
                body: text.as_bytes().to_vec(),
                location: None,
                link: None,
            })
        }
    }

    #[test]
    fn json_envelope_puts_publish_fields_under_data() {
        let data = json!({"command": "hub.publish", "repo_id": "ns/demo", "private": true});
        let parsed: Value = serde_json::from_str(&success_text(&data, None).unwrap()).unwrap();
        assert_eq!(parsed["success"], true);
        assert_eq!(parsed["data"], data);
    }

    #[test]
    fn publish_samples_the_first_512_bytes_of_each_file() {
        let client = Mock::default();
        let mut large = vec![0xff; 512];
        large.push(0);
        let blobs = [
            ("README.md".into(), b"card".to_vec()),
            ("config.json".into(), vec![]),
            ("head.safetensors".into(), large),
        ];
        upload(&client, "https://hub.test", "ns/demo", true, "art", &blobs).unwrap();
        let hits = client.hits.lock().unwrap();
        let request = hits
            .iter()
            .find(|hit| hit.url.ends_with("/preupload/main"))
            .unwrap();
        assert_eq!(request.method, "POST");
        assert_eq!(
            serde_json::from_slice::<Value>(&request.body).unwrap()["files"],
            json!([
                {"path": "README.md", "size": 4, "sample": "Y2FyZA=="},
                {"path": "config.json", "size": 0, "sample": ""},
                {"path": "head.safetensors", "size": 513, "sample": b64(&[0xff; 512])},
            ])
        );
    }

    #[test]
    fn upload_failure_reports_an_empty_repo_only_after_creation() {
        let blobs = [("head.safetensors".into(), b"abc".to_vec())];
        for path in ["/preupload/main", "/info/lfs/objects/batch", "/commit/main"] {
            for existing in [false, true] {
                let client = Mock {
                    public_repo: existing,
                    fail_at: Some(path),
                    ..Mock::default()
                };
                let err = upload(&client, "https://hub.test", "ns/demo", false, "art", &blobs)
                    .unwrap_err();
                assert_eq!(err.code, "INVALID_INPUT");
                assert!(err.message.contains("HTTP 500 upload failed"));
                assert_eq!(err.message.contains("created"), !existing);
                assert_eq!(err.message.contains("empty"), !existing);
            }
        }
    }

    #[test]
    fn safetensors_are_lfs_and_public_repos_are_refused() {
        let dir = std::env::temp_dir().join(format!("scm-hub-unit-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("head.safetensors"), b"abc").unwrap();
        let files = vec!["head.safetensors".into(), "README.md".into()];
        let client = Mock::default();
        let revision = upload(
            &client,
            "https://hub.test",
            "ns/demo",
            true,
            "art",
            &load_files(&dir, &files, "card", b"{}").unwrap(),
        )
        .unwrap();
        assert_eq!(revision, "abc123");
        let hits = client.hits.lock().unwrap();
        let create = hits
            .iter()
            .find(|hit| hit.url.ends_with("/api/repos/create"))
            .unwrap();
        assert_eq!(
            serde_json::from_slice::<Value>(&create.body).unwrap()["private"],
            true
        );
        let commit = hits
            .iter()
            .find(|hit| hit.url.contains("/commit/"))
            .unwrap();
        let text = String::from_utf8(commit.body.clone()).unwrap();
        let oid = sha256_hex(b"abc");
        assert!(text.contains("lfsFile") && text.contains(&oid) && !text.contains(&b64(b"abc")));
        assert!(
            hits.iter()
                .any(|hit| hit.method == "PUT" && hit.url == "https://hub.test/lfs")
        );
        assert!(hits.iter().any(|hit| hit.url.contains("/preupload/")));
        drop(hits);
        let blocked = Mock {
            public_repo: true,
            ..Mock::default()
        };
        let err = upload(&blocked, "https://hub.test", "ns/demo", true, "art", &[]).unwrap_err();
        assert!(err.message.contains("not private"));
        let blocked_hits = blocked.hits.lock().unwrap();
        assert!(blocked_hits.iter().all(|hit| !hit.url.contains("/commit/")));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn public_upload_creates_public_repo_and_commits_readme_and_generated_config() {
        let client = Mock::default();
        let dir = tempfile::tempdir().unwrap();
        for (name, bytes) in logreg() {
            fs::write(dir.path().join(name), bytes).unwrap();
        }
        fs::write(dir.path().join("README.md"), "# My model").unwrap();
        let model = prepare_model(dir.path()).unwrap();
        let (card, _) = card::generate(dir.path(), &model.manifest, None, None).unwrap();
        let (files, _) = collect(dir.path(), &model.manifest.head.file).unwrap();
        let config = config_bytes(dir.path(), &model.manifest).unwrap();
        assert_eq!(
            serde_json::from_slice::<Value>(&config).unwrap(),
            json!({"library_name": "scm", "format": "scm-model", "encoder": "scm/synthetic"})
        );
        assert!(!dir.path().join("config.json").exists());
        let blobs = load_files(dir.path(), &files, &card, &config).unwrap();
        upload(&client, "https://hub.test", "ns/demo", false, "art", &blobs).unwrap();
        let hits = client.hits.lock().unwrap();
        assert_eq!(
            serde_json::from_slice::<Value>(&hits[1].body).unwrap()["private"],
            false
        );
        let commit = String::from_utf8_lossy(&hits.last().unwrap().body);
        assert!(commit.contains(&b64(b"# My model")));
        assert!(commit.contains(&b64(&config)));
    }

    #[test]
    fn publish_preserves_existing_config_bytes() {
        let dir = tempfile::tempdir().unwrap();
        for (name, bytes) in logreg() {
            fs::write(dir.path().join(name), bytes).unwrap();
        }
        let existing = b"{ \"custom\": true }\n";
        fs::write(dir.path().join("config.json"), existing).unwrap();
        let model = prepare_model(dir.path()).unwrap();
        let (files, skipped) = collect(dir.path(), &model.manifest.head.file).unwrap();
        assert!(skipped.is_empty());
        let config = config_bytes(dir.path(), &model.manifest).unwrap();
        let blobs = load_files(dir.path(), &files, "card", &config).unwrap();
        let configs: Vec<_> = blobs
            .iter()
            .filter(|(name, _)| name == "config.json")
            .collect();
        assert_eq!(configs.len(), 1);
        assert_eq!(configs[0].1, existing);
    }

    struct Remote {
        hits: Mutex<Vec<String>>,
        files: Vec<(String, Vec<u8>)>,
        status: u16,
        unsafe_path: Option<&'static str>,
        lfs: bool,
        redirect: bool,
        link: Option<&'static str>,
        page: &'static str,
    }

    fn reply(status: u16, body: Vec<u8>, location: Option<String>, link: Option<String>) -> Reply {
        Reply {
            status,
            body,
            location,
            link,
        }
    }

    fn logreg() -> Vec<(String, Vec<u8>)> {
        let root =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../scm-models/tests/fixtures/logreg");
        ["manifest.json", "features.safetensors", "head.safetensors"]
            .into_iter()
            .map(|name| (name.to_string(), fs::read(root.join(name)).unwrap()))
            .chain([("README.md".into(), b"card\n".to_vec())])
            .collect()
    }

    fn scratch(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("scm-pull-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn pointer(bytes: &[u8]) -> Vec<u8> {
        format!(
            "version https://git-lfs.github.com/spec/v1\noid sha256:{}\nsize {}\n",
            sha256_hex(bytes),
            bytes.len()
        )
        .into_bytes()
    }

    impl Remote {
        fn file_reply(&self, name: &str) -> Reply {
            let found = self.files.iter().find(|(item, _)| item == name);
            if self.lfs && name == "head.safetensors" {
                if let Some((_, bytes)) = found {
                    return reply(200, pointer(bytes), None, None);
                }
            }
            if let Some((_, bytes)) = found {
                return reply(200, bytes.clone(), None, None);
            }
            reply(404, b"{}".to_vec(), None, None)
        }
    }

    impl Hub for Remote {
        fn exchange(
            &self,
            method: &str,
            url: &str,
            _: Option<&str>,
            _: &[(&str, &str)],
            _: Option<&[u8]>,
        ) -> Result<Reply, CliError> {
            self.hits.lock().unwrap().push(format!("{method} {url}"));
            if url.contains("/tree/") {
                if self.status != 200 {
                    return Ok(reply(self.status, b"{}".to_vec(), None, None));
                }
                if url.contains("cursor=2") {
                    let body = format!(r#"[{{"type":"file","path":"{}"}}]"#, self.page);
                    return Ok(reply(200, body.into_bytes(), None, None));
                }
                let mut rows = vec![json!({"type": "file", "path": ".env"})];
                for (name, _) in &self.files {
                    rows.push(json!({"type": "file", "path": name}));
                }
                if let Some(path) = self.unsafe_path {
                    rows.push(json!({"type": "file", "path": path}));
                }
                return Ok(reply(
                    200,
                    serde_json::to_vec(&rows).unwrap(),
                    None,
                    self.link.map(|url| format!("<{url}>; rel=\"next\"")),
                ));
            }
            if url.contains("/resolve/") {
                let name = url.rsplit('/').next().unwrap_or("");
                if self.redirect {
                    return Ok(reply(
                        302,
                        Vec::new(),
                        Some(format!("https://hub.test/files/{name}")),
                        None,
                    ));
                }
                return Ok(self.file_reply(name));
            }
            if url.ends_with("/blob") {
                let bytes = self
                    .files
                    .iter()
                    .find(|(name, _)| name == "head.safetensors")
                    .map(|(_, bytes)| bytes.clone())
                    .unwrap_or_default();
                return Ok(reply(200, bytes, None, None));
            }
            if url.contains("/files/") {
                let name = url.rsplit('/').next().unwrap_or("");
                return Ok(self.file_reply(name));
            }
            if url.contains("/info/lfs/") {
                let body =
                    json!({"objects":[{"actions":{"download":{"href":"https://hub.test/blob"}}}]});
                return Ok(reply(200, serde_json::to_vec(&body).unwrap(), None, None));
            }
            Ok(reply(404, b"{}".to_vec(), None, None))
        }
    }

    fn remote(files: Vec<(String, Vec<u8>)>) -> Remote {
        Remote {
            hits: Mutex::new(vec![]),
            files,
            status: 200,
            unsafe_path: None,
            lfs: false,
            redirect: false,
            link: None,
            page: "",
        }
    }

    #[test]
    fn pull_loads_allowed_files_and_follows_one_redirect() {
        let dir = scratch("ok");
        let dest = dir.join("out");
        fs::create_dir_all(&dest).unwrap();
        let mut hub = remote(logreg());
        hub.files.push(("config.json".into(), b"{}".to_vec()));
        hub.redirect = true;
        let id = fetch(&hub, "https://hub.test", "ns/demo", Some("rev-1"), &dest).unwrap();
        assert_eq!(id, "scm-model-01M6AVK2TTJHF5810K42SM032R");
        assert!(!dest.join(".env").exists());
        assert!(!dest.join("config.json").exists());
        assert_eq!(fs::read(dest.join("README.md")).unwrap(), b"card\n");
        let hits = hub.hits.lock().unwrap();
        assert!(hits.iter().any(|hit| hit.contains("/tree/rev-1")));
        assert!(hits.iter().any(|hit| hit.contains("/files/manifest.json")));
        assert!(hits.iter().all(|hit| !hit.contains(".env")));
        let data = json!({
            "command": "hub.pull",
            "repo_id": "ns/demo",
            "revision": "rev-1",
            "model_dir": dest,
            "artifact_id": id,
        });
        let parsed: Value = serde_json::from_str(&success_text(&data, None).unwrap()).unwrap();
        assert_eq!(parsed["data"]["command"], "hub.pull");
        assert_eq!(parsed["data"]["artifact_id"], id);
        drop(hits);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn pull_refuses_unsafe_paths_before_any_download() {
        let dir = scratch("unsafe");
        let dest = dir.join("out");
        fs::create_dir_all(&dest).unwrap();
        let mut hub = remote(vec![]);
        hub.unsafe_path = Some("../x");
        let err = fetch(&hub, "https://hub.test", "ns/demo", None, &dest).unwrap_err();
        assert_eq!(err.code, "INVALID_INPUT");
        assert!(err.message.contains("unsafe"));
        assert!(
            hub.hits
                .lock()
                .unwrap()
                .iter()
                .all(|hit| !hit.contains("/resolve/"))
        );
        assert!(!dir.join("x").exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn pull_refuses_an_unsafe_path_on_the_next_page() {
        let dir = scratch("page");
        let dest = dir.join("out");
        fs::create_dir_all(&dest).unwrap();
        let mut hub = remote(vec![]);
        hub.link = Some("https://hub.test/api/models/ns/demo/tree/main?recursive=1&cursor=2");
        hub.page = "../x";
        let err = fetch(&hub, "https://hub.test", "ns/demo", None, &dest).unwrap_err();
        assert!(err.message.contains("../x"));
        assert!(
            hub.hits
                .lock()
                .unwrap()
                .iter()
                .any(|hit| hit.contains("cursor=2"))
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn missing_repo_is_not_found_and_defaults_to_main() {
        let dir = scratch("miss");
        let dest = dir.join("out");
        fs::create_dir_all(&dest).unwrap();
        let mut hub = remote(vec![]);
        hub.status = 404;
        let err = fetch(&hub, "https://hub.test", "ns/demo", None, &dest).unwrap_err();
        assert_eq!(err.code, "NOT_FOUND");
        assert!(err.message.contains("ns/demo"));
        assert!(hub.hits.lock().unwrap()[0].contains("/tree/main"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn lfs_pointer_downloads_the_blob() {
        let dir = scratch("lfs");
        let dest = dir.join("out");
        fs::create_dir_all(&dest).unwrap();
        let files = logreg();
        let expected = files
            .iter()
            .find(|(name, _)| name == "head.safetensors")
            .unwrap()
            .1
            .clone();
        let mut hub = remote(files);
        hub.lfs = true;
        let id = fetch(&hub, "https://hub.test", "ns/demo", Some("main"), &dest).unwrap();
        assert_eq!(id, "scm-model-01M6AVK2TTJHF5810K42SM032R");
        assert_eq!(fs::read(dest.join("head.safetensors")).unwrap(), expected);
        let hits = hub.hits.lock().unwrap();
        assert!(
            hits.iter()
                .any(|hit| hit.starts_with("POST") && hit.contains("/info/lfs/"))
        );
        assert!(hits.iter().any(|hit| hit.contains("/blob")));
        drop(hits);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn pull_rejects_repo_revision_and_dest_before_the_hub() {
        let dir = scratch("dest");
        let absent = dir.join("absent");
        let err = pull("nope", absent.to_str().unwrap(), None, true).unwrap_err();
        assert_eq!(err.code, "INVALID_INPUT");
        assert!(err.message.contains("namespace/name"));
        assert!(!absent.exists());
        let err = pull("ns/demo", absent.to_str().unwrap(), Some(" "), true).unwrap_err();
        assert!(err.message.contains("revision"));
        assert!(!absent.exists());
        let link = dir.join("link");
        std::os::unix::fs::symlink(dir.join("missing"), &link).unwrap();
        let err = pull("ns/demo", link.to_str().unwrap(), None, true).unwrap_err();
        assert!(err.message.contains("symlink"));
        fs::write(dir.join("file"), b"x").unwrap();
        let err = pull("ns/demo", dir.join("file").to_str().unwrap(), None, true).unwrap_err();
        assert!(err.message.contains("not a directory"));
        let full = dir.join("full");
        fs::create_dir_all(full.join("child")).unwrap();
        let err = pull("ns/demo", full.to_str().unwrap(), None, true).unwrap_err();
        assert!(err.message.contains("not empty"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn scrub_hides_the_token_argument() {
        assert_eq!(scrub("hf_secret", "bearer hf_secret"), "bearer [redacted]");
    }
}
