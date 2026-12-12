use super::{Item, train};
use scm_core::{CliError, DatasetSpec};
use scm_encoders::LoadedEncoder;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(serde::Serialize)]
pub(super) struct ItemError {
    pub item_id: String,
    pub message: String,
    content_sha256: String,
}

impl ItemError {
    pub(super) fn new(item: &Item, message: String) -> Self {
        Self {
            item_id: item.id.clone(),
            message,
            content_sha256: item.digest.clone(),
        }
    }
}

pub(super) fn content_root(spec: &DatasetSpec) -> Result<PathBuf, CliError> {
    let uri = spec
        .source
        .as_ref()
        .map(|source| source.uri.as_str())
        .filter(|uri| !uri.is_empty())
        .ok_or_else(|| train("dataset spec has no source.uri content root"))?;
    let Some(path) = uri.strip_prefix("file:") else {
        return Ok(PathBuf::from(uri));
    };
    let path = path.split(['?', '#']).next().unwrap_or_default();
    let path = path.strip_prefix("//").map_or(path, |authority| {
        authority.find('/').map_or("", |start| &authority[start..])
    });
    let mut decoded = Vec::with_capacity(path.len());
    let mut remaining = path.as_bytes();
    while let [byte, rest @ ..] = remaining {
        if let [b'%', hi, lo, tail @ ..] = remaining {
            let hi = char::from(*hi).to_digit(16);
            let lo = char::from(*lo).to_digit(16);
            if let (Some(hi), Some(lo)) = (hi, lo) {
                decoded.push((hi * 16 + lo) as u8);
                remaining = tail;
                continue;
            }
        }
        decoded.push(*byte);
        remaining = rest;
    }
    let path = String::from_utf8_lossy(&decoded);
    Ok(PathBuf::from(if path.is_empty() { "." } else { &path }))
}

fn image_bytes(root: &Path, item: &Item) -> Result<Vec<u8>, String> {
    content_bytes(root, &item.cell, &item.digest, &item.id, "image")
}

pub(super) fn content_bytes(
    root: &Path,
    relative: &str,
    digest: &str,
    id: &str,
    kind: &str,
) -> Result<Vec<u8>, String> {
    let repr = || scm_core::redact::python_repr(&serde_json::json!(relative));
    if relative.is_empty() || relative.contains('\\') || relative.starts_with('/') {
        return Err(format!(
            "{kind} path {} is not a relative POSIX path",
            repr()
        ));
    }
    let escapes = || format!("{kind} path {} escapes the content root", repr());
    if relative
        .split('/')
        .any(|part| matches!(part, "" | "." | ".."))
    {
        return Err(escapes());
    }
    let unreadable = format!("unreadable {kind} {relative}");
    let not_file = || format!("{unreadable}: {unreadable}");
    let base = root.canonicalize().map_err(|_| unreadable.clone())?;
    let path = base.join(relative).canonicalize().map_err(|_| not_file())?;
    if !path.starts_with(base) {
        return Err(escapes());
    }
    if !path.is_file() {
        return Err(not_file());
    }
    let bytes = fs::read(path).map_err(|err| format!("unreadable {kind} {relative}: {err}"))?;
    if scm_core::content_hash_bytes(&bytes) != digest {
        return Err(format!(
            "content_sha256 does not match {kind} bytes for {id}"
        ));
    }
    Ok(bytes)
}

pub(super) fn encode(
    encoder: &mut LoadedEncoder,
    root: &Path,
    pending: &[&Item],
    errors: &mut Vec<ItemError>,
) -> Result<Vec<(String, Vec<f32>)>, CliError> {
    let mut ready = Vec::new();
    for &item in pending {
        match image_bytes(root, item) {
            Ok(bytes) => ready.push((item, bytes)),
            Err(message) => errors.push(ItemError::new(item, message)),
        }
    }
    if ready.is_empty() {
        return Ok(Vec::new());
    }
    let payloads: Vec<_> = ready.iter().map(|(_, bytes)| bytes.as_slice()).collect();
    let encoded = encoder.embed_images(&payloads);
    if let Ok(batch) = encoded {
        return Ok(ready
            .iter()
            .zip(batch.rows())
            .map(|((item, _), row)| (item.digest.clone(), row.to_vec()))
            .collect());
    }
    let mut vectors = Vec::new();
    let mut single_error = encoded.err().filter(|_| ready.len() == 1);
    for (item, bytes) in &ready {
        let encoded = single_error
            .take()
            .map_or_else(|| encoder.embed_images(&[bytes]), Err);
        match encoded {
            Ok(batch) => vectors.push((item.digest.clone(), batch.row(0).to_vec())),
            // embed_images uses the same core error type for decode and inference.
            Err(err) => match scm_encoders::image::decode_rgb(bytes) {
                Err(decode) => errors.push(ItemError::new(item, decode.to_string())),
                Ok(_) => return Err(train(format!("encoder failed: {err}"))),
            },
        }
    }
    Ok(vectors)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn item(cell: String) -> Item {
        Item {
            id: "image".into(),
            digest: scm_core::content_hash_bytes(b"image"),
            cell,
        }
    }

    #[test]
    fn rejects_absolute_image_paths() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("image.png");
        fs::write(&path, b"image").unwrap();
        let path = path.to_str().unwrap().replace('\\', "/");
        let absolute = path[path.find('/').unwrap()..].to_owned();
        let err = image_bytes(dir.path(), &item(absolute)).unwrap_err();
        assert!(err.contains("is not a relative POSIX path"), "{err}");
    }

    #[cfg(unix)]
    #[test]
    fn rejects_symlinks_outside_the_content_root() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("content");
        fs::create_dir(&root).unwrap();
        let outside = dir.path().join("outside.png");
        fs::write(&outside, b"image").unwrap();
        std::os::unix::fs::symlink(outside, root.join("link.png")).unwrap();
        let err = image_bytes(&root, &item("link.png".into())).unwrap_err();
        assert!(err.contains("escapes the content root"), "{err}");
    }
}
