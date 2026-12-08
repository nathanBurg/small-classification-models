/// Artifact or input this crate will not score.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("unknown family {0}")]
    UnknownFamily(String),
    #[error("unsupported model manifest schema_version {0}; expected 1")]
    UnsupportedVersion(String),
    #[error("{0}")]
    Unsupported(String),
    #[error("shape mismatch: {0}")]
    ShapeMismatch(String),
    #[error("missing tensor {0}")]
    MissingTensor(String),
    #[error("{0}")]
    NonFinite(&'static str),
    #[error("{}", digest_message(file, expected, actual))]
    DigestMismatch { file: String, expected: String, actual: String },
    #[error("model binding mismatch: classes, dims, task, feature ops, or encoder fingerprints were edited")]
    BindingMismatch { expected: String, actual: String },
    #[error("refusing to read a symlinked {0}")]
    Symlink(String),
    #[error("{0}")]
    Invalid(String),
}

impl Error {
    pub(crate) fn missing(name: &str) -> Self {
        Self::MissingTensor(name.to_string())
    }
}

pub(crate) fn invalid(message: impl Into<String>) -> Error {
    Error::Invalid(message.into())
}

pub(crate) fn shape(message: impl Into<String>) -> Error {
    Error::ShapeMismatch(message.into())
}

fn digest_message(file: &str, expected: &str, actual: &str) -> String {
    if file == "features.safetensors" {
        format!("{file} sha256 mismatch: head metadata has {expected}, file is {actual}")
    } else {
        format!("head file sha256 mismatch for {file}: manifest has {expected}, file is {actual}")
    }
}

pub(crate) fn python_repr(value: &str) -> String {
    let quote = if value.contains('\'') && !value.contains('"') { '"' } else { '\'' };
    let mut out = String::from(quote);
    for ch in value.chars() {
        match ch {
            '\t' => out.push_str("\\t"),
            '\r' => out.push_str("\\r"),
            '\n' => out.push_str("\\n"),
            ch if ch == quote || ch == '\\' => {
                out.push('\\');
                out.push(ch);
            }
            ch if ch.is_control() => out.push_str(&format!("\\x{:02x}", u32::from(ch))),
            ch => out.push(ch),
        }
    }
    out.push(quote);
    out
}
