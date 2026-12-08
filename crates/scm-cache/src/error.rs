use std::path::Path;

/// A cache request or an on-disk shard cannot be used. `Io` keeps the [`std::io::ErrorKind`].
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{0}")]
    Invalid(String),
    #[error("{message}")]
    Io { kind: std::io::ErrorKind, message: String },
}

impl Error {
    pub(crate) fn invalid(message: impl Into<String>) -> Self {
        Self::Invalid(message.into())
    }

    pub(crate) fn io(path: &Path, err: &std::io::Error) -> Self {
        Self::Io {
            kind: err.kind(),
            message: format!("{}: {err}", path.display()),
        }
    }

    pub(crate) fn not_found(&self) -> bool {
        matches!(
            self,
            Self::Io {
                kind: std::io::ErrorKind::NotFound,
                ..
            }
        )
    }
}

macro_rules! inv {
    ($($t:tt)*) => {
        return Err($crate::Error::invalid(format!($($t)*)))
    };
}
pub(crate) use inv;
