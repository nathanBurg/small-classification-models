//! Resolve `hf:<repo_id>[@revision]` into a pinned text or image encoder entry.

use std::fs;
use std::path::Path;

use scm_core::{
    EncoderSpec, Error, Modality, OnnxFile, OnnxInfo, Pooling, PreprocessConfig, TextPreprocess,
    TextPreprocessKind,
};

use crate::registry::invalid;

mod image;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HfRef {
    pub repo: String,
    pub revision: Option<String>,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct StConfigs<'a> {
    pub pooling: Option<&'a str>,
    pub modules: Option<&'a str>,
    /// Image processor settings from preprocessor_config.json.
    pub preprocessor: Option<&'a str>,
    pub model: Option<&'a str>,
    pub tokenizer: Option<&'a str>,
    pub sentence_bert: Option<&'a str>,
}

pub struct Snapshot<'a> {
    pub repo: &'a str,
    pub revision: &'a str,
    pub license: &'a str,
    pub gated: bool,
    pub paths: &'a [String],
    pub configs: StConfigs<'a>,
    pub onnx_bytes: &'a [u8],
    pub tokenizer_bytes: &'a [u8],
}

#[derive(Debug, Clone, PartialEq)]
struct TextDetect {
    pooling: Pooling,
    dim: u32,
    max_length: u32,
    normalize: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct TextGraph {
    input_ids: String,
    attention_mask: String,
    token_type_ids: Option<String>,
    output: String,
}

/// Parse `hf:<repo_id>` or `hf:<repo_id>@<revision>`. Other text returns `Ok(None)`.
pub fn parse_hf_spec(text: &str) -> Result<Option<HfRef>, Error> {
    let Some(rest) = text.strip_prefix("hf:") else {
        return Ok(None);
    };
    if rest.is_empty() {
        return Err(invalid(
            "encoder spec must look like hf:<repo_id>[@revision]",
        ));
    }
    let (repo, revision) = match rest.split_once('@') {
        Some((repo, revision)) => {
            if !safe_revision(revision) {
                return Err(invalid(format!(
                    "invalid Hugging Face revision {revision:?}"
                )));
            }
            (repo, Some(revision.to_string()))
        }
        None => (rest, None),
    };
    if !valid_repo(repo) {
        return Err(invalid(format!("invalid Hugging Face repo id {repo:?}")));
    }
    Ok(Some(HfRef {
        repo: repo.to_string(),
        revision,
    }))
}

/// Registry name for a resolved repo. One path segment, safe to use as a directory.
pub fn entry_name(repo: &str) -> String {
    format!("hf-{}", repo.replace('/', "--"))
}

/// Select a graph and check the required configuration before downloading weights.
pub fn preflight<'a>(repo: &str, paths: &'a [String]) -> Result<&'a str, Error> {
    let has = |name: &str| paths.iter().any(|path| path == name);
    let image = has("preprocessor_config.json") && !has("1_Pooling/config.json");
    let onnx = if image {
        image::graph_path(paths)?
    } else {
        ["onnx/model.onnx", "model.onnx"]
            .into_iter()
            .find(|name| has(name))
    }
    .ok_or_else(|| invalid(onnx_missing_message(repo)))?;
    if image {
        if !has("config.json") {
            return Err(invalid(format!(
                "{repo} is missing config.json for image detection"
            )));
        }
        return Ok(onnx);
    }
    if !has("tokenizer.json") {
        return Err(invalid(format!("{repo} has ONNX but no tokenizer.json")));
    }
    if !has("1_Pooling/config.json") {
        return Err(invalid(format!(
            "{repo} has no 1_Pooling/config.json; expected a sentence-transformers repo or an image preprocessor_config.json"
        )));
    }
    Ok(onnx)
}

/// Find external weight files named after the selected graph in its directory.
pub fn external_data_paths<'a>(onnx: &str, paths: &'a [String]) -> Result<Vec<&'a str>, Error> {
    let prefix = format!("{onnx}_data");
    let mut files = Vec::new();
    for path in paths {
        let Some(suffix) = path.strip_prefix(&prefix) else {
            continue;
        };
        if suffix.contains('/') || !(suffix.is_empty() || suffix.starts_with('_')) {
            continue;
        }
        if !path.split('/').all(safe_segment) {
            return Err(invalid(format!("invalid ONNX external data path {path}")));
        }
        files.push(path.as_str());
    }
    files.sort_unstable();
    files.dedup();
    Ok(files)
}

struct Detected {
    pooling: Pooling,
    dim: u32,
    resolution: Option<u32>,
    preprocess: PreprocessConfig,
    output: String,
    extra: serde_json::Value,
    files: Vec<OnnxFile>,
}

/// Build a registry entry with the resolved commit and file hashes in its fingerprint.
pub fn entry_from_snapshot(snap: &Snapshot<'_>) -> Result<EncoderSpec, Error> {
    entry_with_external_data(snap, |path| {
        Err(invalid(format!("missing ONNX external data: {path}")))
    })
}

/// Build an entry, opening each selected external weight file to hash it as a stream.
pub fn entry_with_external_data(
    snap: &Snapshot<'_>,
    mut open: impl FnMut(&str) -> Result<fs::File, Error>,
) -> Result<EncoderSpec, Error> {
    let onnx_path = preflight(snap.repo, snap.paths)?;
    if !hex_len(snap.revision, 40) {
        return Err(invalid(
            "resolved revision must be 40 lowercase hex characters",
        ));
    }
    let mut detect = if snap.paths.iter().any(|p| p == "1_Pooling/config.json") {
        text_entry(snap)?
    } else {
        image::detect(snap)?
    };
    let (modality, max_length) = match &detect.preprocess {
        PreprocessConfig::Text(text) => (Modality::Text, text.max_length),
        PreprocessConfig::Image(_) => (Modality::Image, None),
        _ => return Err(invalid("unsupported Hugging Face preprocessing")),
    };
    let mut files = detect.files;
    files.push(pinned(onnx_path, snap.onnx_bytes));
    for path in external_data_paths(onnx_path, snap.paths)? {
        let (sha256, size) = scm_core::fingerprint::content_hash_reader(&mut open(path)?)?;
        files.push(OnnxFile {
            path: path.into(),
            sha256,
            size,
        });
    }
    files.sort_by(|left, right| left.path.cmp(&right.path));
    detect.extra["onnx_output"] = serde_json::json!(detect.output);
    detect.extra["files"] = serde_json::json!(
        files
            .iter()
            .map(|file| serde_json::json!({
                "path": file.path, "sha256": file.sha256,
            }))
            .collect::<Vec<_>>()
    );
    let extra = detect
        .extra
        .as_object()
        .cloned()
        .ok_or_else(|| invalid("encoder extra must be an object"))?;
    Ok(EncoderSpec {
        schema_version: 1,
        name: entry_name(snap.repo),
        modality,
        model_id: snap.repo.to_string(),
        revision: snap.revision.to_string(),
        weights: None,
        onnx: Some(OnnxInfo {
            repo: snap.repo.to_string(),
            revision: snap.revision.to_string(),
            files,
            outputs: Some(vec![detect.output]),
        }),
        pooling: detect.pooling,
        dim: detect.dim,
        resolution: detect.resolution,
        max_length,
        dtype: "float32".to_string(),
        preprocess: Some(detect.preprocess),
        backends: vec!["transformers".to_string(), "ort".to_string()],
        license: snap.license.to_string(),
        license_note: None,
        gated: snap.gated,
        extra: Some(extra),
    })
}

fn text_entry(snap: &Snapshot<'_>) -> Result<Detected, Error> {
    let detect = detect_text(snap.repo, snap.configs)?;
    let graph = assign_text_io(&onnx_io_names(snap.onnx_bytes)?)?;
    let mut extra = serde_json::json!({
        "normalize": detect.normalize,
        "onnx_input_ids": graph.input_ids,
        "onnx_attention_mask": graph.attention_mask,
    });
    if let Some(name) = &graph.token_type_ids {
        extra["onnx_token_type_ids"] = serde_json::json!(name);
    }
    Ok(Detected {
        pooling: detect.pooling,
        dim: detect.dim,
        resolution: None,
        preprocess: PreprocessConfig::Text(TextPreprocess {
            kind: TextPreprocessKind::Text,
            tokenizer_revision: None,
            max_length: Some(detect.max_length),
            prefix: None,
            lowercase: None,
        }),
        output: graph.output,
        extra,
        files: vec![pinned("tokenizer.json", snap.tokenizer_bytes)],
    })
}

/// Insert or replace `spec`, keeping every other top-level key, its order, and a trailing newline.
/// Equal entries are not rewritten.
pub fn upsert_encoder(path: &Path, spec: &EncoderSpec) -> Result<bool, Error> {
    let original = if path.is_file() {
        Some(fs::read(path)?)
    } else {
        None
    };
    let mut root = match &original {
        Some(bytes) => serde_json::from_slice::<serde_json::Value>(bytes)
            .map_err(|err| invalid(err.to_string()))?,
        None => serde_json::json!({}),
    };
    if !root.is_object() {
        return Err(invalid(
            "encoder registry must be a JSON object with an 'encoders' list",
        ));
    }
    let mut specs = if original.is_some() {
        crate::load_registry(path)?
    } else {
        Vec::new()
    };
    let value = serde_json::to_value(spec).map_err(|err| invalid(err.to_string()))?;
    if let Some(existing) = specs.iter().find(|item| item.name == spec.name) {
        let current = serde_json::to_value(existing).map_err(|err| invalid(err.to_string()))?;
        if current == value {
            return Ok(false);
        }
    }
    specs.retain(|item| item.name != spec.name);
    specs.push(spec.clone());
    let encoders = serde_json::to_value(&specs).map_err(|err| invalid(err.to_string()))?;
    let body = if let Some(bytes) = original {
        let text =
            String::from_utf8(bytes).map_err(|_| invalid("encoder registry is not UTF-8"))?;
        splice_registry(&text, &encoders, root.get("schema_version").is_some())?
    } else {
        let obj = root
            .as_object_mut()
            .ok_or_else(|| invalid("encoder registry must be a JSON object"))?;
        obj.insert("encoders".to_string(), encoders);
        obj.entry("schema_version".to_string())
            .or_insert(serde_json::json!(1));
        let mut body = serde_json::to_vec_pretty(&root).map_err(|err| invalid(err.to_string()))?;
        if !body.ends_with(b"\n") {
            body.push(b'\n');
        }
        body
    };
    write_registry(path, &body)
}

fn write_registry(path: &Path, body: &[u8]) -> Result<bool, Error> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let tmp = registry_temp(path);
    let mut file = fs::File::create(&tmp)?;
    if let Err(err) = std::io::Write::write_all(&mut file, body).and_then(|()| file.sync_all()) {
        let _ = fs::remove_file(&tmp);
        return Err(err.into());
    }
    drop(file);
    if let Err(err) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(err.into());
    }
    Ok(true)
}

struct Located {
    encoders: Option<(usize, usize)>,
    close: usize,
}

fn splice_registry(
    text: &str,
    encoders: &serde_json::Value,
    has_schema: bool,
) -> Result<Vec<u8>, Error> {
    let located = locate_root(text)?;
    let rendered = serde_json::to_string(encoders).map_err(|err| invalid(err.to_string()))?;
    let mut out = String::new();
    let close = if let Some((start, end)) = located.encoders {
        out.push_str(&text[..start]);
        out.push_str(&rendered);
        out.push_str(&text[end..]);
        located.close - (end - start) + rendered.len()
    } else {
        out.push_str(text);
        located.close
    };
    if located.encoders.is_none() || !has_schema {
        let prefix = out[..close].trim_end();
        let mut next = String::from(prefix);
        let gap = |body: &str| body.len() > 1 && !body[1..].trim().is_empty();
        if !has_schema {
            if gap(prefix) {
                next.push(',');
            }
            next.push_str("\"schema_version\":1");
        }
        if located.encoders.is_none() {
            if gap(&next) {
                next.push(',');
            }
            next.push_str("\"encoders\":");
            next.push_str(&rendered);
        }
        next.push_str(&out[close..]);
        out = next;
    }
    Ok(out.into_bytes())
}

fn locate_root(text: &str) -> Result<Located, Error> {
    let bytes = text.as_bytes();
    let mut i = skip_ws(bytes, 0);
    if bytes.get(i) != Some(&b'{') {
        return Err(invalid(
            "encoder registry must be a JSON object with an 'encoders' list",
        ));
    }
    i += 1;
    let mut encoders = None;
    loop {
        i = skip_ws(bytes, i);
        if bytes.get(i) == Some(&b'}') {
            return Ok(Located { encoders, close: i });
        }
        let key_at = i;
        i = end_string(text, i)?;
        let key = &text[key_at + 1..i - 1];
        i = skip_ws(bytes, i);
        if bytes.get(i) != Some(&b':') {
            return Err(invalid("encoder registry JSON is invalid"));
        }
        i = skip_ws(bytes, i + 1);
        let start = i;
        i = end_value(text, i)?;
        if key == "encoders" {
            encoders = Some((start, i));
        }
        i = skip_ws(bytes, i);
        match bytes.get(i) {
            Some(b',') => i += 1,
            Some(b'}') => return Ok(Located { encoders, close: i }),
            _ => return Err(invalid("encoder registry JSON is invalid")),
        }
    }
}

fn end_value(text: &str, i: usize) -> Result<usize, Error> {
    match text.as_bytes().get(i).copied() {
        Some(b'"') => end_string(text, i),
        Some(b'{' | b'[') => end_container(text, i),
        Some(b't') if text[i..].starts_with("true") => Ok(i + 4),
        Some(b'f') if text[i..].starts_with("false") => Ok(i + 5),
        Some(b'n') if text[i..].starts_with("null") => Ok(i + 4),
        Some(b'-' | b'0'..=b'9') => Ok(i + text[i..]
            .find(|c: char| !matches!(c, '0'..='9' | '+' | '-' | '.' | 'e' | 'E'))
            .unwrap_or(text.len() - i)),
        _ => Err(invalid("encoder registry JSON is invalid")),
    }
}

fn end_container(text: &str, i: usize) -> Result<usize, Error> {
    let bytes = text.as_bytes();
    let mut depth = 0usize;
    let mut j = i;
    while j < bytes.len() {
        match bytes[j] {
            b'"' => j = end_string(text, j)?,
            b'{' | b'[' => {
                depth += 1;
                j += 1;
            }
            b'}' | b']' => {
                depth -= 1;
                j += 1;
                if depth == 0 {
                    return Ok(j);
                }
            }
            _ => j += 1,
        }
    }
    Err(invalid("encoder registry JSON is invalid"))
}

fn end_string(text: &str, mut i: usize) -> Result<usize, Error> {
    let bytes = text.as_bytes();
    if bytes.get(i) != Some(&b'"') {
        return Err(invalid("encoder registry JSON is invalid"));
    }
    i += 1;
    while i < bytes.len() {
        match bytes[i] {
            b'"' => return Ok(i + 1),
            b'\\' => i = i.saturating_add(2).min(bytes.len()),
            _ => i += text[i..].chars().next().map(char::len_utf8).unwrap_or(1),
        }
    }
    Err(invalid("encoder registry JSON is invalid"))
}

fn skip_ws(bytes: &[u8], mut i: usize) -> usize {
    while bytes.get(i).is_some_and(u8::is_ascii_whitespace) {
        i += 1;
    }
    i
}

fn registry_temp(path: &Path) -> std::path::PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    path.with_file_name(format!(".{name}.{}.{n}.tmp", std::process::id()))
}

fn detect_text(repo: &str, configs: StConfigs<'_>) -> Result<TextDetect, Error> {
    let pooling_text = configs
        .pooling
        .ok_or_else(|| invalid(format!("{repo} is missing 1_Pooling/config.json contents")))?;
    let (pooling, pooling_dim) = parse_pooling(pooling_text)?;
    let dim = pooling_dim
        .or_else(|| json_object(configs.model).and_then(|value| json_u32(&value, "hidden_size")))
        .ok_or_else(|| {
            invalid(format!(
                "{repo} is missing word_embedding_dimension and config.json hidden_size"
            ))
        })?;
    let max_length = max_length(configs)?;
    let normalize = match configs.modules {
        Some(text) => modules_normalize(text)?,
        None => false,
    };
    Ok(TextDetect {
        pooling,
        dim,
        max_length,
        normalize,
    })
}

fn parse_pooling(text: &str) -> Result<(Pooling, Option<u32>), Error> {
    let value = json_value("1_Pooling/config.json", text)?;
    let flags = [
        ("pooling_mode_mean_tokens", "mean"),
        ("pooling_mode_cls_token", "cls"),
        ("pooling_mode_max_tokens", "max"),
        ("pooling_mode_mean_sqrt_len_tokens", "mean_sqrt_len"),
        ("pooling_mode_weightedmean_tokens", "weightedmean"),
        ("pooling_mode_lasttoken", "lasttoken"),
    ];
    let enabled: Vec<&str> = flags
        .iter()
        .filter(|(key, _)| value.get(*key).and_then(serde_json::Value::as_bool) == Some(true))
        .map(|(_, name)| *name)
        .collect();
    let pooling = match enabled.as_slice() {
        ["mean"] => Pooling::Mean,
        ["cls"] => Pooling::Cls,
        _ => {
            let found = if enabled.is_empty() {
                "none".to_string()
            } else {
                enabled.join(", ")
            };
            return Err(invalid(format!(
                "unsupported sentence-transformers pooling: {found}"
            )));
        }
    };
    Ok((pooling, json_u32(&value, "word_embedding_dimension")))
}

fn modules_normalize(text: &str) -> Result<bool, Error> {
    let value = json_value("modules.json", text)?;
    let items = value
        .as_array()
        .ok_or_else(|| invalid("modules.json must be a list"))?;
    Ok(items.iter().any(|item| {
        item.get("type")
            .and_then(serde_json::Value::as_str)
            .is_some_and(|kind| kind.rsplit('.').next() == Some("Normalize"))
    }))
}

fn max_length(configs: StConfigs<'_>) -> Result<u32, Error> {
    for (contents, name, key) in [
        (
            configs.sentence_bert,
            "sentence_bert_config.json",
            "max_seq_length",
        ),
        (
            configs.tokenizer,
            "tokenizer_config.json",
            "model_max_length",
        ),
        (configs.model, "config.json", "max_position_embeddings"),
    ] {
        if let Some(text) = contents {
            let config = json_value(name, text)?;
            if let Some(length) = json_u32(&config, key).filter(|n| *n <= 1_000_000) {
                return Ok(length);
            }
        }
    }
    Ok(512)
}

fn onnx_missing_message(repo: &str) -> String {
    let dest = repo.rsplit('/').next().unwrap_or("model");
    format!(
        "{repo} has no ONNX file (looked for onnx/model.onnx and model.onnx). Export one with: optimum-cli export onnx --model {repo} {dest}-onnx"
    )
}

fn pinned(path: &str, bytes: &[u8]) -> OnnxFile {
    OnnxFile {
        path: path.to_string(),
        sha256: scm_core::content_hash_bytes(bytes),
        size: bytes.len() as u64,
    }
}

fn json_value(name: &str, text: &str) -> Result<serde_json::Value, Error> {
    serde_json::from_str(text).map_err(|err| invalid(format!("{name}: {err}")))
}

fn json_object(text: Option<&str>) -> Option<serde_json::Value> {
    text.and_then(|text| serde_json::from_str(text).ok())
}

fn json_u32(value: &serde_json::Value, key: &str) -> Option<u32> {
    value.get(key).and_then(positive_u32)
}

fn positive_u32(value: &serde_json::Value) -> Option<u32> {
    value
        .as_u64()
        .and_then(|number| u32::try_from(number).ok())
        .filter(|number| *number >= 1)
        .or_else(|| {
            let number = value.as_f64()?;
            (number.is_finite() && number >= 1.0 && number.fract() == 0.0).then_some(number as u32)
        })
}

fn onnx_io_names(bytes: &[u8]) -> Result<OnnxNames, Error> {
    let mut scan = Scan { data: bytes, i: 0 };
    let mut graph_span = None;
    while scan.rest() {
        let (field, span) = scan.message_field().map_err(bad_onnx)?;
        if field == 7 {
            graph_span = span;
        }
    }
    let (start, end) = graph_span.ok_or_else(|| invalid("ONNX model has no graph"))?;
    let graph = &bytes[start..end];
    let mut names = OnnxNames::default();
    let mut scan = Scan { data: graph, i: 0 };
    while scan.rest() {
        let (field, span) = scan.message_field().map_err(bad_onnx)?;
        if !matches!(field, 11 | 12) {
            continue;
        }
        let Some((start, end)) = span else {
            continue;
        };
        let name = value_name(&graph[start..end]).map_err(bad_onnx)?;
        if field == 11 {
            names.inputs.push(name);
        } else {
            names.outputs.push(name);
        }
    }
    if names.inputs.is_empty() || names.outputs.is_empty() {
        return Err(invalid("ONNX graph is missing input or output names"));
    }
    Ok(names)
}

fn value_name(bytes: &[u8]) -> Result<String, ()> {
    let mut scan = Scan { data: bytes, i: 0 };
    while scan.rest() {
        let (field, span) = scan.message_field()?;
        if field == 1 {
            let (start, end) = span.ok_or(())?;
            return String::from_utf8(bytes[start..end].to_vec()).map_err(|_| ());
        }
    }
    Err(())
}

fn assign_text_io(names: &OnnxNames) -> Result<TextGraph, Error> {
    let mask = names
        .inputs
        .iter()
        .find(|name| name.contains("attention_mask") || name.ends_with("mask"))
        .cloned();
    let token_type_ids = names
        .inputs
        .iter()
        .find(|name| name.contains("token_type"))
        .cloned();
    let input_ids = names
        .inputs
        .iter()
        .find(|name| name.contains("input_ids"))
        .cloned()
        .or_else(|| {
            names
                .inputs
                .iter()
                .find(|name| {
                    Some((*name).as_str()) != mask.as_deref()
                        && Some((*name).as_str()) != token_type_ids.as_deref()
                })
                .cloned()
        })
        .ok_or_else(|| invalid(format!("no input_ids in {}", names.inputs.join(", "))))?;
    let mask =
        mask.ok_or_else(|| invalid(format!("no attention_mask in {}", names.inputs.join(", "))))?;
    let output = names
        .outputs
        .iter()
        .find(|name| {
            name.contains("last_hidden")
                || name.contains("token_embedding")
                || name.contains("hidden_state")
        })
        .cloned()
        .or_else(|| (names.outputs.len() == 1).then(|| names.outputs[0].clone()))
        .ok_or_else(|| invalid(format!("no hidden state in {}", names.outputs.join(", "))))?;
    Ok(TextGraph {
        input_ids,
        attention_mask: mask,
        token_type_ids,
        output,
    })
}

#[derive(Debug, Default)]
struct OnnxNames {
    inputs: Vec<String>,
    outputs: Vec<String>,
}

struct Scan<'a> {
    data: &'a [u8],
    i: usize,
}

impl Scan<'_> {
    fn rest(&self) -> bool {
        self.i < self.data.len()
    }

    fn message_field(&mut self) -> Result<(u32, Option<(usize, usize)>), ()> {
        let tag = self.varint()?;
        let field = u32::try_from(tag >> 3).map_err(|_| ())?;
        if field == 0 {
            return Err(());
        }
        match (tag & 7) as u32 {
            0 => self.varint().map(|_| (field, None)),
            1 => self.take(8).map(|_| (field, None)),
            5 => self.take(4).map(|_| (field, None)),
            2 => {
                let len = usize::try_from(self.varint()?).map_err(|_| ())?;
                let start = self.i;
                self.take(len)?;
                Ok((field, Some((start, self.i))))
            }
            _ => Err(()),
        }
    }

    fn varint(&mut self) -> Result<u64, ()> {
        let mut out = 0u64;
        let mut shift = 0;
        while self.i < self.data.len() && shift < 64 {
            let byte = self.data[self.i];
            self.i += 1;
            out |= u64::from(byte & 0x7f) << shift;
            if byte & 0x80 == 0 {
                return Ok(out);
            }
            shift += 7;
        }
        Err(())
    }

    fn take(&mut self, len: usize) -> Result<&[u8], ()> {
        let end = self.i.checked_add(len).ok_or(())?;
        if end > self.data.len() {
            return Err(());
        }
        let slice = &self.data[self.i..end];
        self.i = end;
        Ok(slice)
    }
}

fn bad_onnx(_: ()) -> Error {
    invalid("could not read ONNX input and output names from the graph")
}

fn valid_repo(repo: &str) -> bool {
    repo.split_once('/').is_some_and(|(owner, name)| {
        safe_segment(owner) && safe_segment(name) && !name.contains('/')
    })
}

fn safe_segment(segment: &str) -> bool {
    let mut bytes = segment.bytes();
    bytes
        .next()
        .is_some_and(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
        && bytes.all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.'))
}

fn safe_revision(revision: &str) -> bool {
    !revision.is_empty()
        && revision
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
}

fn hex_len(value: &str, len: usize) -> bool {
    value.len() == len
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(name: &str) -> String {
        fs::read_to_string(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/hf")
                .join(name),
        )
        .unwrap()
    }

    fn paths(onnx: &str) -> Vec<String> {
        [
            "tokenizer.json",
            "1_Pooling/config.json",
            "modules.json",
            "config.json",
            "sentence_bert_config.json",
            onnx,
        ]
        .map(str::to_string)
        .into()
    }

    fn proto(field: u32, inner: &[u8]) -> Vec<u8> {
        fn varint(mut n: u64) -> Vec<u8> {
            let mut out = Vec::new();
            loop {
                let mut byte = (n & 0x7f) as u8;
                n >>= 7;
                if n != 0 {
                    byte |= 0x80;
                }
                out.push(byte);
                if n == 0 {
                    break;
                }
            }
            out
        }
        let mut out = varint(u64::from((field << 3) | 2));
        out.extend(varint(inner.len() as u64));
        out.extend(inner);
        out
    }

    #[test]
    fn external_data_belongs_to_the_selected_graph_and_directory() {
        let paths = [
            "model.onnx_data",
            "onnx/vision_model.onnx_data_1",
            "onnx/vision_model.onnx_data_0",
            "onnx/vision_model.onnx_data_0/child",
            "onnx/vision_model_fp16.onnx_data",
            "onnx/vision_model.onnx_data.old",
            "onnx/model.onnx_data",
        ]
        .map(String::from);
        assert_eq!(
            external_data_paths("model.onnx", &paths).unwrap(),
            ["model.onnx_data"]
        );
        assert_eq!(
            external_data_paths("onnx/vision_model.onnx", &paths).unwrap(),
            [
                "onnx/vision_model.onnx_data_0",
                "onnx/vision_model.onnx_data_1"
            ]
        );
        assert!(external_data_paths("model.onnx", &["model.onnx_data_1\\foo".into()]).is_err());
    }

    fn tiny_onnx() -> Vec<u8> {
        let mut graph = proto(5, b"weights");
        for (field, name) in [
            (11, &b"input_ids"[..]),
            (11, &b"attention_mask"[..]),
            (11, &b"token_type_ids"[..]),
            (12, &b"last_hidden_state"[..]),
        ] {
            graph.extend(proto(field, &proto(1, name)));
        }
        proto(7, &graph)
    }

    fn image_entry(model: &str, processor: &str, output: &str) -> Result<EncoderSpec, Error> {
        let mut graph = proto(11, &proto(1, b"pixel_values"));
        graph.extend(proto(12, &proto(1, output.as_bytes())));
        entry_from_snapshot(&Snapshot {
            repo: "facebook/dinov2-small",
            revision: "ed25f3a31f01632728cabb09d1542f84ab7b0056",
            license: "apache-2.0",
            gated: false,
            paths: &["config.json", "preprocessor_config.json", "onnx/model.onnx"]
                .map(String::from),
            configs: StConfigs {
                model: Some(model),
                preprocessor: Some(processor),
                ..Default::default()
            },
            onnx_bytes: &proto(7, &graph),
            tokenizer_bytes: &[],
        })
    }

    #[test]
    fn hf_dinov2_small_matches_builtin_and_pins_image_files() {
        let model = r#"{"model_type":"dinov2","hidden_size":384,"image_size":518}"#;
        let processor = r#"{
            "size":{"shortest_edge":256},"do_center_crop":true,"crop_size":{"height":224,"width":224},
            "resample":3,"image_mean":[0.485,0.456,0.406],"image_std":[0.229,0.224,0.225]
        }"#;
        let spec = image_entry(model, processor, "pooler_output").unwrap();
        let registry = crate::load_registry(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../contracts/encoders.json"),
        )
        .unwrap();
        let builtin = crate::lookup_encoder(&registry, "dinov2-small").unwrap();
        assert_eq!(spec.modality, Modality::Image);
        assert_eq!(spec.dim, builtin.dim);
        assert_eq!(spec.resolution, builtin.resolution);
        assert_eq!(spec.pooling, builtin.pooling);
        assert_eq!(
            spec.fingerprint_fields()["preprocess"],
            builtin.fingerprint_fields()["preprocess"]
        );
        assert_eq!(spec.extra.as_ref().unwrap()["resize_square"], false);
        let pins = crate::files_for(&spec).unwrap();
        assert_eq!(pins.len(), 3);
        assert_eq!(
            pins[0].sha256,
            Some(scm_core::content_hash_bytes(model.as_bytes()))
        );
        assert_eq!(
            pins[2].sha256,
            Some(scm_core::content_hash_bytes(processor.as_bytes()))
        );
        for file in pins {
            assert_eq!(file.revision, builtin.revision);
            assert!(
                spec.fingerprint_fields()
                    .to_string()
                    .contains(&file.sha256.unwrap())
            );
        }
    }

    #[test]
    fn siglip_uses_vision_fields_with_per_field_top_level_fallback() {
        for (model, dim, size) in [
            (
                r#"{"model_type":"siglip","hidden_size":4,"image_size":128,"vision_config":{"hidden_size":8,"image_size":224}}"#,
                8,
                224,
            ),
            (
                r#"{"model_type":"siglip","image_size":128,"vision_config":{"hidden_size":8}}"#,
                8,
                128,
            ),
            (
                r#"{"model_type":"siglip2","hidden_size":4,"vision_config":{"image_size":224}}"#,
                4,
                224,
            ),
        ] {
            let spec = image_entry(model, "{}", "last_hidden_state").unwrap();
            assert_eq!((spec.dim, spec.resolution), (dim, Some(size)));
        }
    }

    #[test]
    fn image_entry_rejects_invalid_output_names() {
        let model = r#"{"model_type":"vit","hidden_size":8,"image_size":224}"#;
        for output in ["vision.last_hidden_state", "1last_hidden_state"] {
            let err = image_entry(model, "{}", output).unwrap_err();
            assert!(
                matches!(err, Error::InvalidInput(ref msg)
                if msg.contains(output) && msg.contains("^[A-Za-z_][A-Za-z0-9_]*$")),
                "{err}"
            );
        }
    }

    #[test]
    fn image_hidden_state_pooling_and_errors() {
        let hidden = |model| image_entry(model, r#"{"size":192}"#, "last_hidden_state");
        for (model, expected) in [
            (
                r#"{"architectures":["ViTModel"],"hidden_size":8}"#,
                Pooling::Cls,
            ),
            (
                r#"{"model_type":"dinov3_vit","num_register_tokens":4,"pooling":"mean","hidden_size":8}"#,
                Pooling::Gap,
            ),
            (
                r#"{"model_type":"siglip","vision_config":{"hidden_size":8}}"#,
                Pooling::Mean,
            ),
            (
                r#"{"architectures":["Siglip2VisionModel"],"hidden_size":8}"#,
                Pooling::Mean,
            ),
        ] {
            let spec = hidden(model).unwrap();
            if expected == Pooling::Gap {
                assert_eq!(spec.extra.as_ref().unwrap()["n_register_tokens"], 4);
            }
            assert_eq!(spec.pooling, expected);
            assert_eq!(spec.resolution, Some(192));
            assert_eq!(spec.dim, 8);
        }
        let projected = image_entry(
            r#"{"model_type":"siglip2","projection_dim":4,"vision_config":{"hidden_size":8,"image_size":224}}"#,
            "{}",
            "image_embeds",
        ).unwrap();
        assert_eq!(projected.dim, 4);
        assert_eq!(projected.pooling, Pooling::Pooler);
        let err = hidden(r#"{"model_type":"unknown","hidden_size":4}"#).unwrap_err();
        assert!(err.to_string().contains("unsupported image architecture"));
        let model = r#"{"model_type":"vit","hidden_size":8,"image_size":224}"#;
        assert!(image_entry(model, "{}", "logits").is_err());
        assert!(image_entry(model, r#"{"image_std":[0]}"#, "pooler_output").is_err());
        let paths = ["config.json", "preprocessor_config.json"].map(String::from);
        let err = preflight("org/image", &paths).unwrap_err();
        assert!(
            err.to_string()
                .contains("optimum-cli export onnx --model org/image")
        );
    }

    fn entry(
        repo: &str,
        revision: &str,
        pooling: &str,
        modules: Option<&str>,
        sentence: Option<&str>,
        tokenizer: Option<&str>,
        onnx_name: &str,
    ) -> EncoderSpec {
        let file_paths = paths(onnx_name);
        entry_from_snapshot(&Snapshot {
            repo,
            revision,
            license: "apache-2.0",
            gated: false,
            paths: &file_paths,
            configs: StConfigs {
                pooling: Some(pooling),
                modules,
                preprocessor: None,
                model: Some(&fixture("config.json")),
                tokenizer,
                sentence_bert: sentence,
            },
            onnx_bytes: &tiny_onnx(),
            tokenizer_bytes: b"tokenizer",
        })
        .unwrap()
    }

    #[test]
    fn spec_parse_detection_and_fingerprint_pins() {
        assert!(parse_hf_spec("minilm-l6").unwrap().is_none());
        let parsed = parse_hf_spec("hf:sentence-transformers/all-MiniLM-L6-v2@main")
            .unwrap()
            .unwrap();
        assert_eq!(parsed.repo, "sentence-transformers/all-MiniLM-L6-v2");
        assert_eq!(parsed.revision.as_deref(), Some("main"));
        assert!(parse_hf_spec("hf:not-a-repo").is_err());
        let pooling = fixture("mean_pooling.json");
        let modules = fixture("modules_normalize.json");
        let sentence = fixture("sentence_bert.json");
        let spec = entry(
            "sentence-transformers/all-MiniLM-L6-v2",
            "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
            &pooling,
            Some(&modules),
            Some(&sentence),
            None,
            "onnx/model.onnx",
        );
        assert_eq!(spec.pooling, Pooling::Mean);
        assert_eq!(spec.dim, 384);
        assert_eq!(spec.max_length, Some(256));
        assert_eq!(spec.extra.as_ref().unwrap()["normalize"], true);
        let fields = spec.fingerprint_fields().to_string();
        assert!(fields.contains("1110a243fdf4706b3f48f1d95db1a4f5529b4d41"));
        assert!(fields.contains(&spec.onnx.as_ref().unwrap().files[0].sha256));
        let cls = fixture("cls_pooling.json");
        let cls_spec = entry(
            "org/toy",
            "0123456789abcdef0123456789abcdef01234567",
            &cls,
            None,
            None,
            Some(r#"{"model_max_length": 128}"#),
            "model.onnx",
        );
        assert_eq!(cls_spec.pooling, Pooling::Cls);
        assert_eq!(cls_spec.max_length, Some(128));
        assert_eq!(cls_spec.extra.as_ref().unwrap()["normalize"], false);
        let mut both = paths("model.onnx");
        both.push("onnx/model.onnx".into());
        assert_eq!(preflight("org/toy", &both).unwrap(), "onnx/model.onnx");
    }

    #[test]
    fn text_sequence_length_uses_the_first_usable_config() {
        let resolve = |sentence_bert, tokenizer, model| {
            max_length(StConfigs {
                sentence_bert,
                tokenizer,
                model,
                ..Default::default()
            })
            .unwrap()
        };
        let model = Some(r#"{"max_position_embeddings":1024}"#);
        let tokenizer = Some(r#"{"model_max_length":32768}"#);
        assert_eq!(
            resolve(Some(r#"{"max_seq_length":128}"#), tokenizer, model),
            128
        );
        assert_eq!(resolve(None, tokenizer, None), 32768);
        for invalid in [
            r#"{"model_max_length":1000000000000000019884624838656}"#,
            r#"{"model_max_length":1e30}"#,
            r#"{"model_max_length":1000001}"#,
            r#"{"model_max_length":1.5}"#,
            r#"{"model_max_length":0}"#,
        ] {
            assert_eq!(resolve(None, Some(invalid), model), 1024);
            assert_eq!(resolve(None, Some(invalid), None), 512);
        }
        assert_eq!(resolve(None, None, Some("{}")), 512);
    }

    #[test]
    fn missing_onnx_and_unsupported_pooling_fail_clearly() {
        let message = preflight("org/toy", &["tokenizer.json".into(), "config.json".into()])
            .unwrap_err()
            .to_string();
        assert!(
            message.contains("optimum-cli export onnx --model org/toy"),
            "{message}"
        );
        for (json, mode) in [
            (
                r#"{"pooling_mode_mean_tokens":true,"pooling_mode_cls_token":true}"#,
                "mean, cls",
            ),
            (
                r#"{"pooling_mode_mean_tokens":true,"pooling_mode_max_tokens":true}"#,
                "mean, max",
            ),
            (r#"{"pooling_mode_max_tokens":true}"#, "max"),
            (r#"{"pooling_mode_lasttoken":true}"#, "lasttoken"),
        ] {
            let message = parse_pooling(json).unwrap_err().to_string();
            assert!(
                message.contains("unsupported sentence-transformers pooling")
                    && message.contains(mode),
                "{message}"
            );
        }
        assert!(onnx_io_names(&[0xff, 0xff, 0xff, 0xff, 0xff]).is_err());
        let graph = assign_text_io(&onnx_io_names(&tiny_onnx()).unwrap()).unwrap();
        assert_eq!(graph.input_ids, "input_ids");
        assert_eq!(graph.output, "last_hidden_state");
        assert_eq!(graph.token_type_ids.as_deref(), Some("token_type_ids"));
    }

    #[test]
    fn rewriting_the_same_entry_is_a_no_op() {
        let pooling = fixture("mean_pooling.json");
        let sentence = fixture("sentence_bert.json");
        let spec = entry(
            "org/toy",
            "0123456789abcdef0123456789abcdef01234567",
            &pooling,
            None,
            Some(&sentence),
            None,
            "onnx/model.onnx",
        );
        let dir = std::env::temp_dir().join(format!("scm-hf-upsert-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("encoders.json");
        let original = "{\n  \"$id\": \"urn:scm\",\n  \"$schema\": \"encoders.json\",\n  \"title\": \"User\",\n  \"description\": \"kept\",\n  \"notes\": \"keep me\",\n  \"schema_version\": 1,\n  \"encoders\": []\n}\n";
        fs::write(&path, original).unwrap();
        assert!(upsert_encoder(&path, &spec).unwrap());
        let text = fs::read_to_string(&path).unwrap();
        let marker = "\"encoders\": ";
        let at = original.find(marker).unwrap();
        assert!(text.starts_with(&original[..at + marker.len()]), "{text}");
        assert!(text.ends_with("}\n"), "{text}");
        assert_eq!(text.matches("\"$id\"").count(), 1);
        let saved: serde_json::Value = serde_json::from_str(&text).unwrap();
        for (key, want) in [
            ("$id", "urn:scm"),
            ("$schema", "encoders.json"),
            ("title", "User"),
            ("description", "kept"),
            ("notes", "keep me"),
        ] {
            assert_eq!(saved[key], want);
        }
        assert_eq!(saved["schema_version"], 1);
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
        let bytes = fs::read(&path).unwrap();
        assert!(!upsert_encoder(&path, &spec).unwrap());
        assert_eq!(fs::read(&path).unwrap(), bytes);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn replace_keeps_the_other_entry_once() {
        let pooling = fixture("mean_pooling.json");
        let sentence = fixture("sentence_bert.json");
        let first = entry(
            "org/toy",
            "0123456789abcdef0123456789abcdef01234567",
            &pooling,
            None,
            Some(&sentence),
            None,
            "onnx/model.onnx",
        );
        let second = entry(
            "org/other",
            "0123456789abcdef0123456789abcdef01234567",
            &pooling,
            None,
            Some(&sentence),
            None,
            "model.onnx",
        );
        let dir = std::env::temp_dir().join(format!("scm-hf-replace-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("encoders.json");
        assert!(upsert_encoder(&path, &first).unwrap());
        assert!(upsert_encoder(&path, &second).unwrap());
        let mut replaced = first.clone();
        replaced.license = "mit".to_string();
        assert!(upsert_encoder(&path, &replaced).unwrap());
        let saved = crate::load_registry(&path).unwrap();
        assert_eq!(saved.len(), 2);
        assert_eq!(
            saved
                .iter()
                .filter(|spec| spec.name == "hf-org--toy")
                .count(),
            1
        );
        assert_eq!(
            saved
                .iter()
                .filter(|spec| spec.name == "hf-org--other")
                .count(),
            1
        );
        assert_eq!(
            saved
                .iter()
                .find(|spec| spec.name == "hf-org--toy")
                .unwrap()
                .license,
            "mit"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn truncated_onnx_input_returns_err() {
        let err = onnx_io_names(&[0x3a, 0x64, 0x01]).unwrap_err();
        assert!(err.to_string().contains("could not read ONNX"), "{err}");
    }
}
