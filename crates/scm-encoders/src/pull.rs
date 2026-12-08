//! Plan encoder files and write them with a caller-supplied fetch.
//!
//! `scm/` model ids have nothing to download. Other rows name Hub files from
//! the registry. This module does not open a socket.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use scm_core::{EncoderSpec, Error, Modality};

use crate::registry::invalid;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteFile {
    pub repo: String,
    pub revision: String,
    pub filename: String,
    pub sha256: Option<String>,
    pub size: Option<u64>,
}

pub(crate) fn pinned_files(spec: &EncoderSpec) -> Result<Vec<RemoteFile>, Error> {
    let Some(onnx) = &spec.onnx else {
        return Ok(Vec::new());
    };
    if !onnx
        .repo
        .split_once('/')
        .is_some_and(|(owner, name)| safe_segment(owner) && safe_segment(name))
        || !hex_len(&onnx.revision, 40)
        || onnx.files.is_empty()
    {
        return Err(invalid(
            "ONNX requires a Hub repo, a 40-character commit and file pins",
        ));
    }
    let mut seen = BTreeSet::new();
    onnx.files
        .iter()
        .map(|file| {
            if !file.path.split('/').all(safe_segment)
                || !hex_len(&file.sha256, 64)
                || !seen.insert(&file.path)
            {
                return Err(invalid(format!(
                    "invalid or duplicate ONNX file pin for {}",
                    file.path
                )));
            }
            Ok(RemoteFile {
                repo: onnx.repo.clone(),
                revision: onnx.revision.clone(),
                filename: file.path.clone(),
                sha256: Some(file.sha256.clone()),
                size: Some(file.size),
            })
        })
        .collect()
}

pub fn files_for(spec: &EncoderSpec) -> Result<Vec<RemoteFile>, Error> {
    if spec.model_id.starts_with("scm/") {
        return Ok(Vec::new());
    }
    if spec.onnx.is_some() {
        return pinned_files(spec);
    }
    if !hex_len(&spec.revision, 40) {
        return Err(invalid(format!(
            "revision must be 40 lowercase hex characters, not {}",
            spec.revision
        )));
    }
    let mut files = Vec::new();
    if spec.modality == Modality::Text {
        files.push(RemoteFile {
            repo: spec.model_id.clone(),
            revision: spec.revision.clone(),
            filename: "tokenizer.json".to_string(),
            sha256: None,
            size: None,
        });
    }
    if files.is_empty() {
        return Err(invalid(format!(
            "encoder {} has no ONNX pins to pull",
            spec.name
        )));
    }
    Ok(files)
}

fn safe_segment(segment: &str) -> bool {
    let mut bytes = segment.bytes();
    bytes
        .next()
        .is_some_and(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
        && bytes.all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.'))
}

pub fn write_files(
    dest: &Path,
    files: &[RemoteFile],
    token: Option<&str>,
    mut fetch: impl FnMut(&RemoteFile, Option<&str>, &Path) -> Result<(), Error>,
) -> Result<Vec<String>, Error> {
    if files.is_empty() {
        return Ok(Vec::new());
    }
    let result = (|| {
        static CALLS: AtomicU64 = AtomicU64::new(0);
        fs::create_dir_all(dest)?;
        let stage = dest.join(format!(
            ".pull-{}-{}",
            std::process::id(),
            CALLS.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&stage)?;
        let result = (|| {
            for file in files {
                if !file.filename.split('/').all(safe_segment) {
                    return Err(invalid(format!(
                        "invalid encoder file path {}",
                        file.filename
                    )));
                }
                let partial = stage.join(&file.filename);
                if let Some(dir) = partial.parent() {
                    fs::create_dir_all(dir)?;
                }
                fs::File::create_new(&partial)?;
                fetch(file, token, &partial)?;
                verify(file, &partial)?;
            }
            for file in files {
                let mut parent = dest.to_path_buf();
                for segment in Path::new(&file.filename)
                    .parent()
                    .into_iter()
                    .flat_map(Path::iter)
                {
                    parent.push(segment);
                    if let Err(err) = fs::create_dir(&parent) {
                        if err.kind() != std::io::ErrorKind::AlreadyExists
                            || !fs::symlink_metadata(&parent)?.is_dir()
                        {
                            return Err(err.into());
                        }
                    }
                }
            }
            for file in files {
                fs::rename(stage.join(&file.filename), dest.join(&file.filename))?;
            }
            Ok(files.iter().map(|file| file.filename.clone()).collect())
        })();
        let _ = fs::remove_dir_all(stage);
        result
    })();
    result.map_err(|err| redact_error(err, token))
}

fn verify(file: &RemoteFile, partial: &Path) -> Result<(), Error> {
    if let (Some(expected), Some(size)) = (&file.sha256, file.size) {
        let mut input = fs::File::open(partial)?;
        let (got, bytes) = scm_core::fingerprint::content_hash_reader(&mut input)?;
        if got != *expected || bytes != size {
            let kind = if bytes != size { "size" } else { "sha256" };
            return Err(invalid(format!(
                "ONNX {kind} mismatch for {}: expected {size} bytes, sha256 {expected}, got {bytes} bytes, sha256 {got}",
                file.filename
            )));
        }
    }
    Ok(())
}

fn redact_error(err: Error, token: Option<&str>) -> Error {
    let text = match err {
        Error::InvalidInput(message) => message,
        other => other.to_string(),
    };
    Error::InvalidInput(redact_token(&text, token))
}

pub fn redact_token(text: &str, token: Option<&str>) -> String {
    match token {
        Some(secret) if !secret.is_empty() => text.replace(secret, "$HF_TOKEN"),
        _ => text.to_string(),
    }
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
    use std::path::PathBuf;

    fn registry() -> Vec<EncoderSpec> {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../contracts/encoders.json");
        crate::load_registry(&path).unwrap()
    }

    #[test]
    fn packaged_rows_plan_without_a_socket() {
        let specs = registry();
        let tabular = specs
            .iter()
            .find(|spec| spec.name == "tabular-passthrough")
            .unwrap();
        assert!(files_for(tabular).unwrap().is_empty());
        let mini = specs.iter().find(|spec| spec.name == "minilm-l6").unwrap();
        let files = files_for(mini).unwrap();
        let names: Vec<_> = files.iter().map(|file| file.filename.as_str()).collect();
        assert_eq!(names, ["model.onnx", "tokenizer.json"]);
        assert!(
            files
                .iter()
                .all(|file| file.repo == "nathanb1/scm-minilm-l6-onnx")
        );
        let dino = specs
            .iter()
            .find(|spec| spec.name == "dinov2-small")
            .unwrap();
        let files = files_for(dino).unwrap();
        assert_eq!(files.len(), 1);
        assert_eq!(files[0].repo, "nathanb1/scm-dinov2-small-onnx");
        assert_eq!(files[0].filename, "model.onnx");
        assert_eq!(files[0].revision.len(), 40);
        let siglip = specs
            .iter()
            .find(|spec| spec.name == "siglip2-base")
            .unwrap();
        let files = files_for(siglip).unwrap();
        assert_eq!(files.len(), 1);
        assert_eq!(files[0].repo, "nathanb1/scm-siglip2-base-onnx");
        assert_eq!(files[0].filename, "model.onnx");
        let dino3 = specs
            .iter()
            .find(|spec| spec.name == "dinov3-vits16")
            .unwrap();
        let files = files_for(dino3).unwrap();
        let names: Vec<_> = files.iter().map(|file| file.filename.as_str()).collect();
        assert_eq!(names, ["model.onnx", "LICENSE.md"]);
        assert!(
            files
                .iter()
                .all(|file| file.repo == "nathanb1/scm-dinov3-vits16-onnx")
        );
        let clap = specs.iter().find(|spec| spec.name == "clap-htsat").unwrap();
        let files = files_for(clap).unwrap();
        assert_eq!(files.len(), 1);
        assert_eq!(files[0].repo, "nathanb1/scm-clap-htsat-onnx");
        assert_eq!(files[0].filename, "model.onnx");
        let mut todo = mini.clone();
        todo.onnx = None;
        todo.revision = "TODO".to_string();
        let err = files_for(&todo).unwrap_err();
        assert!(err.to_string().contains("TODO"), "{err}");
    }

    #[test]
    fn packaged_dinov2_onnx_pins_are_well_formed() {
        let expected = [
            (
                "dinov2-small",
                "nathanb1/scm-dinov2-small-onnx",
                "7700395003c4e82770ec16df7ebc4f831415f96f",
                "f4d79c07521a0dced39f6135b00062a8aafab1d430caa9aa88c7feedf80858c9",
                86_713_391u64,
            ),
            (
                "dinov2-small-reg",
                "nathanb1/scm-dinov2-small-reg-onnx",
                "53f51fed7b1472da2d097110483c0964ad7770b3",
                "b179b1f6e46811fe2f5b3d415288f34b17e09530f9765f118688797fcc9ee620",
                86_723_595u64,
            ),
            (
                "dinov2-base",
                "nathanb1/scm-dinov2-base-onnx",
                "abf4234b6a2e7c46335d75aad303edd11d76fce4",
                "3aef9235683ae574d1f80237fb806b16f9445c7a3a724fe3461b040ea9dca0df",
                343_098_000u64,
            ),
        ];
        let specs = registry();
        for (name, repo, revision, sha256, size) in expected {
            let spec = specs.iter().find(|spec| spec.name == name).unwrap();
            let onnx = spec.onnx.as_ref().expect("missing ONNX pin");
            assert_eq!(onnx.repo, repo);
            assert_eq!(onnx.revision, revision);
            assert_eq!(onnx.files.len(), 1);
            assert_eq!(onnx.files[0].path, "model.onnx");
            assert_eq!(onnx.files[0].sha256, sha256);
            assert_eq!(onnx.files[0].size, size);
            // load_registry already called pinned_files; files_for must
            // plan the same pins without opening a socket.
            let files = files_for(spec).unwrap();
            assert_eq!(files.len(), 1);
            assert_eq!(files[0].repo, repo);
            assert_eq!(files[0].revision, revision);
            assert_eq!(files[0].filename, "model.onnx");
            assert_eq!(files[0].sha256.as_deref(), Some(sha256));
            assert_eq!(files[0].size, Some(size));
        }
    }

    #[test]
    fn pinned_files_verify_before_publishing() {
        let dir = std::env::temp_dir().join(format!("scm-pull-pins-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut spec = registry()
            .into_iter()
            .find(|spec| spec.name == "minilm-l6")
            .unwrap();
        let sha = scm_core::content_hash_bytes(b"hello");
        spec.onnx = Some(scm_core::OnnxInfo {
            repo: "org/private".into(),
            outputs: None,
            revision: "a".repeat(40),
            files: ["model.onnx", "assets/tokenizer.json"]
                .into_iter()
                .map(|path| scm_core::OnnxFile {
                    path: path.into(),
                    sha256: sha.clone(),
                    size: 5,
                })
                .collect(),
        });
        let mut files = files_for(&spec).unwrap();
        assert_eq!(files.len(), 2);
        let fetch = |file: &RemoteFile, _: Option<&str>, path: &Path| {
            assert_eq!(file.repo, "org/private");
            assert_eq!(file.revision, "a".repeat(40));
            fs::write(path, b"hello").map_err(Error::Io)
        };
        assert_eq!(
            write_files(&dir, &files, None, fetch).unwrap(),
            ["model.onnx", "assets/tokenizer.json"]
        );
        fs::write(dir.join("model.onnx"), b"existing").unwrap();
        files[1].size = Some(6);
        let error = write_files(&dir, &files, None, fetch)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("size mismatch for assets/tokenizer.json"),
            "{error}"
        );
        assert_eq!(error.matches(&sha).count(), 2);
        assert_eq!(fs::read(dir.join("model.onnx")).unwrap(), b"existing");
        assert!(fs::read_dir(&dir).unwrap().all(|entry| {
            !entry
                .unwrap()
                .file_name()
                .to_string_lossy()
                .starts_with(".pull-")
        }));
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn fetch_errors_drop_the_token_and_a_bad_sha_fails() {
        let dir = std::env::temp_dir().join(format!("scm-pull-plan-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let file = RemoteFile {
            repo: "org/toy".into(),
            revision: "0123456789abcdef0123456789abcdef01234567".into(),
            filename: "toy.onnx".into(),
            sha256: None,
            size: None,
        };
        let err = write_files(
            &dir,
            &[file.clone()],
            Some("hf_secret"),
            |_file, token, _path| Err(Error::InvalidInput(format!("boom {}", token.unwrap()))),
        )
        .unwrap_err();
        assert!(!err.to_string().contains("hf_secret"), "{err}");
        assert!(err.to_string().contains("$HF_TOKEN"), "{err}");
        let sha = "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824";
        let mut pinned = file.clone();
        pinned.sha256 =
            Some("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa".into());
        pinned.size = Some(5);
        fs::write(dir.join("toy.onnx"), b"good").unwrap();
        let wrote = write_files(&dir, &[pinned], Some("hf_secret"), |_file, _token, path| {
            fs::write(path, b"hello").map_err(Error::Io)
        })
        .unwrap_err();
        assert!(matches!(wrote, Error::InvalidInput(_)), "{wrote}");
        assert!(!wrote.to_string().contains("hf_secret"), "{wrote}");
        assert!(wrote.to_string().contains(sha), "{wrote}");
        assert_eq!(fs::read(dir.join("toy.onnx")).unwrap(), b"good");
        assert!(!dir.join(".toy.onnx.partial").exists());
        let _ = fs::remove_dir_all(&dir);
    }
}
