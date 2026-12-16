use std::io::Read;
use std::path::Path;
use std::time::Duration;

use scm_core::{CliError, EncoderSpec, types::EncoderRef};
use scm_encoders::HfRef;
use serde_json::{Value, json};
use ureq::http::{HeaderValue, Request, Uri};

use super::{absolute, encoder_dest, fetch_file, hf_token, print_json, resolve_redirect};

#[rustfmt::skip]
pub fn add(spec: &str, registry: Option<&Path>, json_mode: bool) -> Result<(), CliError> {
    let hf = scm_encoders::parse_hf_spec(spec).map_err(crate::embed::core_err)?.ok_or_else(|| {
        CliError::new("INVALID_INPUT", "encoder spec must look like hf:<repo_id>[@revision]")
    })?;
    let resolved = resolve_hf(&crate::hub::read_endpoint()?, &hf, registry)?;
    let fingerprint = resolved.spec.fingerprint().map_err(|err| CliError::new("INVALID_INPUT", err.to_string()))?;
    let data = json!({
        "command": "encoders.add", "name": resolved.spec.name, "model_id": resolved.spec.model_id,
        "revision": resolved.spec.revision, "fingerprint": fingerprint, "dim": resolved.spec.dim,
        "unchanged": resolved.unchanged, "registry": absolute(&user_registry_path(registry)),
    });
    if json_mode { return print_json(&data); }
    println!("encoder\t{}\nrevision\t{}\nfingerprint\t{fingerprint}\nunchanged\t{}", resolved.spec.name, resolved.spec.revision, resolved.unchanged);
    Ok(())
}

#[rustfmt::skip]
struct Resolved { spec: scm_core::EncoderSpec, unchanged: bool }

#[rustfmt::skip]
fn resolve_hf(endpoint: &str, hf: &scm_encoders::HfRef, registry: Option<&Path>) -> Result<Resolved, CliError> {
    resolve_into(endpoint, hf, registry, None) }
#[rustfmt::skip] fn resolve_into(endpoint: &str, hf: &HfRef, registry: Option<&Path>, mut staging: Option<&mut Option<scm_sweep::Staged>>) -> Result<Resolved, CliError> {
    let mut url = format!("{endpoint}/api/models/{}", hf.repo);
    if let Some(revision) = &hf.revision {
        url.push_str(&format!("/revision/{revision}"));
    }
    let info = hub_json(&url)?;
    let sha = info["sha"].as_str().unwrap_or("").to_ascii_lowercase();
    if !is_sha(&sha) || hf.revision.as_deref().is_some_and(|r| is_sha(r) && !r.eq_ignore_ascii_case(&sha)) {
        return Err(CliError::new("INVALID_INPUT", format!("the Hub did not return the requested commit SHA for {}", hf.repo)));
    }
    let registry_path = user_registry_path(registry);
    if let Some(spec) = cached_entry(&registry_path, &hf.repo, &sha)? {
        return Ok(Resolved { spec, unchanged: true });
    }
    let paths = file_paths(endpoint, &hf.repo, &sha, &info)?;
    let onnx_rel = scm_encoders::preflight(&hf.repo, &paths).map_err(crate::embed::core_err)?.to_string();
    let cache = encoder_dest(&scm_encoders::entry_name(&hf.repo), None);
    let cache = if let Some(ref mut slot) = staging { slot.insert(scm_sweep::Staged::new(&cache, false, &["onnx", "1_Pooling", "model.onnx", "tokenizer.json"])?).path().to_owned() } else { cache };
    let text = |name: &str| -> Result<Option<String>, CliError> {
        if !paths.iter().any(|path| path == name) { return Ok(None); }
        std::fs::read_to_string(stage(&hf.repo, &sha, name, &cache)?).map(Some).map_err(|err| CliError::new("INVALID_INPUT", err.to_string()))
    };
    let bytes = |name: &str| {
        std::fs::read(stage(&hf.repo, &sha, name, &cache)?)
            .map_err(|err| CliError::new("INVALID_INPUT", err.to_string()))
    };
    let model = text("config.json")?;
    let pooling = text("1_Pooling/config.json")?;
    let (modules, tokenizer_config, sentence_bert, tokenizer_bytes, preprocessor) = if pooling.is_some() {
        (text("modules.json")?, text("tokenizer_config.json")?, text("sentence_bert_config.json")?,
         bytes("tokenizer.json")?, None)
    } else {
        (None, None, None, Vec::new(), text("preprocessor_config.json")?)
    };
    let onnx_bytes = bytes(&onnx_rel)?;
    let license = info["cardData"]["license"].as_str().filter(|value| !value.is_empty()).unwrap_or("unknown").to_string();
    let gated = match &info["gated"] { Value::Bool(value) => *value, Value::String(value) => !value.is_empty() && value != "false", _ => false };
    let spec = scm_encoders::entry_from_snapshot(&scm_encoders::Snapshot {
        repo: &hf.repo, revision: &sha, license: &license, gated, paths: &paths,
        configs: scm_encoders::StConfigs {
            model: model.as_deref(), preprocessor: preprocessor.as_deref(), pooling: pooling.as_deref(),
            modules: modules.as_deref(), tokenizer: tokenizer_config.as_deref(), sentence_bert: sentence_bert.as_deref(),
        },
        onnx_bytes: &onnx_bytes, tokenizer_bytes: &tokenizer_bytes,
    }).map_err(crate::embed::core_err)?;
    if staging.is_some() { return Ok(Resolved { spec, unchanged: false }); }
    let wrote = scm_encoders::upsert_encoder(&registry_path, &spec).map_err(crate::embed::core_err)?;
    Ok(Resolved { spec, unchanged: !wrote })
}

fn is_sha(revision: &str) -> bool {
    revision.len() == 40 && revision.bytes().all(|byte| byte.is_ascii_hexdigit())
}

// Older sweeps stored the registry key in both name and model_id.
pub(crate) fn manifest_hf(reference: &EncoderRef) -> Result<Option<HfRef>, CliError> {
    let mut id = match (&reference.name, &reference.model_id) {
        (name, _) if name.starts_with("hf:") => name.clone(),
        (_, id) if id.starts_with("hf:") => id.clone(),
        (name, id) if name.starts_with("hf-") && id.contains('/') => format!("hf:{id}"),
        (name, _) if name.starts_with("hf-") && name.contains("--") => {
            format!("hf:{}", name[3..].replacen("--", "/", 1))
        }
        _ => return Ok(None),
    };
    let revision = reference.revision.as_str();
    if !matches!(revision, "" | "unspecified" | "main") && !id.ends_with(&format!("@{revision}")) {
        id.push('@');
        id.push_str(revision);
    }
    scm_encoders::parse_hf_spec(&id).map_err(crate::embed::core_err)
}

pub(crate) fn registered_hf(
    hf: &HfRef,
    reference: &EncoderRef,
) -> Result<Option<EncoderSpec>, CliError> {
    let explicit = std::env::var_os("SCM_ENCODERS_JSON").map(std::path::PathBuf::from);
    for path in explicit.into_iter().chain([user_registry_path(None)]) {
        if !path.is_file() {
            continue;
        }
        let specs = scm_encoders::load_registry(&path).map_err(crate::embed::core_err)?;
        if let Some(spec) = specs.into_iter().find(|s| {
            s.model_id == hf.repo
                && s.fingerprint().ok().as_ref() == Some(&reference.fingerprint)
                && hf
                    .revision
                    .as_deref()
                    .is_none_or(|r| !is_sha(r) || r.eq_ignore_ascii_case(&s.revision))
        }) {
            return Ok(Some(spec));
        }
    }
    Ok(None)
}

#[rustfmt::skip]
pub(crate) fn predict_encoder(
    reference: &EncoderRef,
    json_mode: bool,
) -> Result<EncoderSpec, CliError> {
    let hf = manifest_hf(reference)?;
    let mut pending = None;
    let spec = if let Some(hf) = &hf {
        if let Some(spec) = registered_hf(hf, reference)? {
            spec
        } else {
            let message = crate::REDACTOR.text(&format!("Fetching encoder hf:{}", hf.repo), false);
            if json_mode {
                crate::progress::emit(true, "predict", "encoder", 0, 1, Some(&message))
                    .map_err(|e| CliError::new("INTERNAL", e.to_string()))?;
            } else {
                eprintln!("{message}");
            }
            resolve_into(&crate::hub::read_endpoint()?, hf, None, Some(&mut pending))?.spec
        }
    } else {
        scm_encoders::lookup_encoder(&load_merged(None)?, &reference.name)
            .map_err(crate::embed::core_err)?
            .clone()
    };
    if !super::safe_encoder_name(&spec.name)
        || spec.modality != scm_core::Modality::Text
        || spec.dim != reference.dim
        || spec.fingerprint().ok().as_ref() != Some(&reference.fingerprint)
    {
        return Err(CliError::new(
            "INVALID_INPUT",
            "text encoder fingerprint or dimension does not match the model",
        ));
    }
    if hf.is_some() {
        if let Some(stage) = pending { stage.publish()?; scm_encoders::upsert_encoder(&user_registry_path(None), &spec).map_err(crate::embed::core_err)?; }
        ensure_files(&spec, &encoder_dest(&spec.name, None))?;
    }
    Ok(spec)
}

#[rustfmt::skip]
pub(crate) fn resolve_embed_encoder(encoder: &str, registry: Option<&Path>, model_dir: Option<&Path>) -> Result<(scm_core::EncoderSpec, Option<std::path::PathBuf>), CliError> {
    if let Some(hf) = scm_encoders::parse_hf_spec(encoder).map_err(crate::embed::core_err)? {
        let resolved = resolve_hf(&crate::hub::read_endpoint()?, &hf, None)?;
        let dir = match model_dir {
            Some(dir) if dir.is_dir() => dir.to_path_buf(),
            Some(dir) => return Err(CliError::new("NOT_FOUND", format!("model directory not found: {}", dir.display()))),
            None => { let dest = encoder_dest(&resolved.spec.name, None); ensure_files(&resolved.spec, &dest)?; dest }
        };
        return Ok((resolved.spec, Some(dir)));
    }
    Ok((scm_encoders::lookup_encoder(&load_merged(registry)?, encoder).map_err(crate::embed::core_err)?.clone(), None))
}

#[rustfmt::skip]
pub(crate) fn load_merged(registry: Option<&Path>) -> Result<Vec<scm_core::EncoderSpec>, CliError> {
    let path = crate::embed::registry_path(registry)?;
    let mut specs = scm_encoders::load_registry(&path).map_err(crate::embed::core_err)?;
    let explicit = registry.is_some() || std::env::var("SCM_ENCODERS_JSON").ok().is_some_and(|value| !value.is_empty());
    if !explicit {
        let user = user_registry_path(None);
        if user.is_file() {
            for spec in scm_encoders::load_registry(&user).map_err(crate::embed::core_err)? {
                if !specs.iter().any(|have| have.name == spec.name) { specs.push(spec); }
            }
        }
    }
    Ok(specs)
}

#[rustfmt::skip]
fn user_registry_path(flag: Option<&Path>) -> std::path::PathBuf {
    flag.map_or_else(|| crate::registry::home().join("encoders.json"), Path::to_path_buf)
}

#[rustfmt::skip]
fn cached_entry(path: &Path, repo: &str, sha: &str) -> Result<Option<scm_core::EncoderSpec>, CliError> {
    if !path.is_file() { return Ok(None); }
    Ok(scm_encoders::load_registry(path).map_err(crate::embed::core_err)?.into_iter().find(|spec| spec.model_id == repo && spec.revision == sha))
}

#[rustfmt::skip]
fn file_paths(endpoint: &str, repo: &str, sha: &str, info: &Value) -> Result<Vec<String>, CliError> {
    let siblings = info["siblings"].as_array().map(|items| items.iter().filter_map(|item| item["rfilename"].as_str().map(str::to_string)).collect::<Vec<_>>()).unwrap_or_default();
    if sha == info["sha"].as_str().unwrap_or("") && !siblings.is_empty() { return Ok(siblings); }
    let items = hub_json(&format!("{endpoint}/api/models/{repo}/tree/{sha}?recursive=1"))?;
    let paths = items.as_array().ok_or_else(|| CliError::new("INVALID_INPUT", format!("Hub file list for {repo} is not a list")))?.iter().filter_map(|item| (item["type"] == "file").then(|| item["path"].as_str().map(str::to_string)).flatten()).collect::<Vec<_>>();
    if paths.is_empty() { return Err(CliError::new("INVALID_INPUT", format!("{repo} at {sha} has no files"))); }
    Ok(paths)
}

#[rustfmt::skip]
fn stage(repo: &str, revision: &str, filename: &str, dest_root: &Path) -> Result<std::path::PathBuf, CliError> {
    if filename.split('/').any(|part| part.is_empty() || part == "." || part == "..") {
        return Err(CliError::new("INVALID_INPUT", format!("refusing to download {filename}")));
    }
    let dest = dest_root.join(filename);
    if let Some(parent) = dest.parent() { std::fs::create_dir_all(parent).map_err(|err| CliError::new("INVALID_INPUT", err.to_string()))?; }
    if dest.exists() { std::fs::remove_file(&dest).map_err(|err| CliError::new("INVALID_INPUT", err.to_string()))?; }
    std::fs::File::create(&dest).map_err(|err| CliError::new("INVALID_INPUT", err.to_string()))?;
    fetch_file(&scm_encoders::RemoteFile { repo: repo.into(), revision: revision.into(), filename: filename.into(), sha256: None, size: None }, hf_token().as_deref(), &dest).map_err(crate::embed::core_err)?;
    Ok(dest)
}

#[rustfmt::skip]
fn ensure_files(spec: &scm_core::EncoderSpec, dest: &Path) -> Result<(), CliError> {
    let files = scm_encoders::files_for(spec).map_err(crate::embed::core_err)?;
    let ready = !files.is_empty() && files.iter().all(|file| std::fs::File::open(dest.join(&file.filename)).ok().and_then(|mut input| scm_core::fingerprint::content_hash_reader(&mut input).ok()).is_some_and(|(got, size)| file.sha256.as_deref() == Some(got.as_str()) && file.size == Some(size)));
    if !ready { scm_encoders::write_files(dest, &files, hf_token().as_deref(), fetch_file).map_err(crate::embed::core_err)?; }
    Ok(())
}

#[rustfmt::skip]
fn hub_json(url: &str) -> Result<Value, CliError> {
    serde_json::from_slice(&hub_get(url)?).map_err(|err| CliError::new("INVALID_INPUT", format!("Hub response is not JSON: {err}")))
}

#[rustfmt::skip]
fn hub_get(start: &str) -> Result<Vec<u8>, CliError> {
    let token = hf_token();
    let fail = |detail: String| CliError::new("INVALID_INPUT", scm_encoders::redact_token(&detail, token.as_deref()));
    let mut uri: Uri = start.parse().map_err(|_| fail("Hub URL is not valid".into()))?;
    let mut auth = token.as_ref().map(|secret| {
        let mut value = HeaderValue::from_str(&format!("Bearer {secret}")).map_err(|_| fail("HF_TOKEN is not a valid bearer token".into()))?;
        value.set_sensitive(true);
        Ok(value)
    }).transpose()?;
    let agent: ureq::Agent = crate::hub::hub_agent_config().timeout_connect(Some(Duration::from_secs(30))).timeout_recv_response(Some(Duration::from_secs(60))).build().into();
    for hop in 0..=5 {
        if token.as_ref().is_some_and(|secret| uri.to_string().contains(secret.as_str())) {
            return Err(fail("Hub URL contains HF_TOKEN".into()));
        }
        crate::hub::check_token_transport(&uri, auth.is_some()).map_err(|message| fail(message.into()))?;
        let mut request = Request::builder().method("GET").uri(uri.clone());
        if let Some(value) = &auth {
            request = request.header("Authorization", value.clone());
        }
        let mut response = agent.run(request.body(()).map_err(|err| fail(err.to_string()))?).map_err(|err| fail(err.to_string()))?;
        if response.status().is_success() {
            let mut body = Vec::new();
            std::io::Read::take(response.body_mut().as_reader(), 16 * 1024 * 1024).read_to_end(&mut body).map_err(|err| fail(err.to_string()))?;
            return Ok(body);
        }
        if matches!(response.status().as_u16(), 401 | 403) {
            return Err(crate::hub::token_rejected());
        }
        if !matches!(response.status().as_u16(), 301 | 302 | 303 | 307 | 308) || hop == 5 {
            return Err(fail(format!("the Hub returned HTTP {} for {}", response.status().as_u16(), uri.path())));
        }
        let next = response.headers().get("Location").and_then(|value| value.to_str().ok()).and_then(|location| resolve_redirect(&uri, location)).ok_or_else(|| fail("invalid Hub redirect".into()))?;
        if uri.scheme() != next.scheme() || uri.authority() != next.authority() {
            auth = None;
        }
        uri = next;
    }
    Err(fail("too many Hub redirects".into()))
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead, Write};
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};

    fn serve(
        responses: Vec<(u16, Option<String>, &'static [u8])>,
    ) -> (String, Arc<Mutex<Vec<String>>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let origin = format!("http://{}", listener.local_addr().unwrap());
        let seen = Arc::new(Mutex::new(Vec::new()));
        let log = Arc::clone(&seen);
        std::thread::spawn(move || {
            for (status, location, body) in responses {
                let (mut socket, _) = listener.accept().unwrap();
                let mut reader = std::io::BufReader::new(socket.try_clone().unwrap());
                let mut head = String::new();
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap() == 0 || line == "\r\n" {
                        break;
                    }
                    head.push_str(&line);
                }
                log.lock().unwrap().push(head);
                let location = location
                    .map(|url| format!("Location: {url}\r\n"))
                    .unwrap_or_default();
                write!(
                    socket,
                    "HTTP/1.1 {status} Mock\r\n{location}Content-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                )
                .unwrap();
                socket.write_all(body).unwrap();
            }
        });
        (origin, seen)
    }

    fn authorization(head: &str) -> Option<&str> {
        head.lines().find_map(|line| {
            let (name, value) = line.split_once(':')?;
            name.eq_ignore_ascii_case("authorization")
                .then_some(value.trim())
        })
    }

    #[test]
    fn hub_redirect_drops_the_token_on_the_second_origin() {
        let token = "hf_fake_redirect_token";
        let (cdn, cdn_requests) = serve(vec![(200, None, br#"{"ok":true}"#)]);
        let (origin, requests) = serve(vec![(302, Some(format!("{cdn}/blob")), b"")]);
        unsafe { std::env::set_var("HF_TOKEN", token) };
        let body = super::hub_get(&format!("{origin}/api/models/org/toy"));
        unsafe { std::env::remove_var("HF_TOKEN") };
        assert_eq!(body.unwrap(), br#"{"ok":true}"#);
        let requests = requests.lock().unwrap();
        let cdn_requests = cdn_requests.lock().unwrap();
        assert_eq!(
            authorization(&requests[0]),
            Some("Bearer hf_fake_redirect_token")
        );
        assert!(
            !cdn_requests[0]
                .to_ascii_lowercase()
                .contains("authorization:"),
            "{}",
            cdn_requests[0]
        );
    }
}
