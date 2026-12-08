//! Redaction of configured secrets and local paths in host-visible output.
use std::cmp::Reverse;
use std::collections::HashSet;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use serde_json::Value;
use unicode_categories::UnicodeCategories;
use unicode_normalization::UnicodeNormalization;

/// Minimum length of a secret after stripping surrounding whitespace.
pub const MIN_SECRET_LEN: usize = 8;

const MASK: &str = "[redacted]";
const CACHE_VARS: &str =
    "HF_HOME HUGGINGFACE_HUB_CACHE HF_HUB_CACHE TRANSFORMERS_CACHE XDG_CACHE_HOME";

/// Replace environment secrets, then home and cache paths.
pub fn redact(text: &str) -> String {
    Redactor::from_env().text(text, true)
}
/// Redact strings and object keys recursively before JSON encoding.
pub fn redact_json(value: Value) -> Value {
    Redactor::from_env().walk(value, true, Walk::Json, 0)
}

/// A process environment snapshot reusable across the fields of one output.
pub struct Redactor {
    secrets: Vec<String>,
    paths: Vec<(String, String)>,
}

impl Redactor {
    /// Capture the current environment and working directory.
    pub fn from_env() -> Self {
        let vars: Vec<_> = std::env::vars_os().collect();
        let valid = vars.iter().filter_map(|(k, v)| k.to_str().zip(v.to_str()));
        let env: Vec<_> = valid.collect();
        #[allow(deprecated)]
        let fallback = std::env::home_dir();
        let cwd = std::env::current_dir().ok();
        Self::new(&env, fallback.as_deref(), cwd.as_deref())
    }

    fn new(env: &[(&str, &str)], fallback: Option<&Path>, cwd: Option<&Path>) -> Self {
        let get = |name| env.iter().find_map(|&(k, v)| (k == name).then_some(v));
        let home = get("HOME").map(Path::new).or(fallback);
        let mut seen = HashSet::new();
        let mut secrets = Vec::new();
        for &(key, value) in env {
            let key = key.to_lowercase();
            let value = crate::python_strip(value);
            let names = "token secret password authorization api_key";
            let secret_key = names.split_whitespace().any(|part| key.contains(part));
            if !secret_key || value.chars().count() < MIN_SECRET_LEN || !seen.insert(value) {
                continue;
            }
            if !expand_home(value, home).is_some_and(|p| p.is_absolute() && p.exists()) {
                secrets.push(value);
            }
        }
        secrets.sort_by_key(|value| Reverse(value.chars().count()));
        let secrets = secrets.into_iter().flat_map(spellings).collect();

        let mut paths = Vec::new();
        let mut seen = HashSet::new();
        let cache = CACHE_VARS.split_whitespace();
        let cache = cache.filter_map(|key| get(key).map(|v| (v, format!("${key}"))));
        let home_pair = home.and_then(Path::to_str).map(|v| (v, "~".into()));
        for (raw, token) in cache.chain(home_pair) {
            let Some(path) = absolute_path(raw, home, cwd) else {
                continue;
            };
            for path in [path.components().collect(), realpath(&path)] {
                let Some(path) = path.to_str() else { continue };
                let path = path.trim_end_matches('/');
                for form in [path.nfc().collect::<String>(), path.nfd().collect()] {
                    if form.chars().count() >= 2 && seen.insert(form.clone()) {
                        paths.push((form, token.clone()));
                    }
                }
            }
        }
        paths.sort_by_key(|(path, _)| Reverse(path.chars().count()));
        Self { secrets, paths }
    }
    /// Scrub text, optionally including home and cache paths.
    pub fn text(&self, text: &str, hide_paths: bool) -> String {
        let text = self.secrets(text);
        if hide_paths { self.paths(text) } else { text }
    }
    /// Scrub a CLI success payload, preserving usable paths in JSON mode.
    pub fn data(&self, value: Value, json_mode: bool) -> Value {
        self.walk(value, !json_mode, Walk::Success, 0)
    }
    /// Scrub CLI error details with the same depth bound as Python.
    pub fn details(&self, value: Value) -> Value {
        self.walk(value, true, Walk::Details, 0)
    }
    fn secrets(&self, text: &str) -> String {
        self.secrets.iter().fold(text.to_owned(), |text, secret| {
            if text.contains(secret) {
                replace_secret(&text, secret)
            } else {
                text
            }
        })
    }

    fn paths(&self, mut text: String) -> String {
        for (needle, token) in &self.paths {
            text = replace_matches(&text, needle, |left, right| {
                path_boundary(left, right).then(|| (needle.len(), token.clone()))
            });
        }
        text
    }
    fn walk(&self, value: Value, paths: bool, mode: Walk, depth: usize) -> Value {
        let child = |value| self.walk(value, paths, mode, depth + 1);
        match value {
            _ if mode == Walk::Details && depth >= 100 => Value::String("<too deep>".into()),
            Value::String(s) => Value::String(self.text(&s, paths)),
            Value::Array(_) | Value::Object(_) if mode == Walk::Success && depth >= 32 => {
                Value::String(self.text(&python_repr(&value), paths))
            }
            Value::Array(items) => Value::Array(items.into_iter().map(child).collect()),
            Value::Object(items) => {
                let mut out = serde_json::Map::new();
                for (key, item) in items {
                    let base = self.text(&key, paths);
                    let mut key = base.clone();
                    let mut number = 2;
                    while mode != Walk::Json && out.contains_key(&key) {
                        key = format!("{base}#{number}");
                        number += 1;
                    }
                    out.insert(key, child(item));
                }
                Value::Object(out)
            }
            scalar => scalar,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Walk {
    Json,
    Success,
    Details,
}

fn expand_home(value: &str, home: Option<&Path>) -> Option<PathBuf> {
    let Some(tail) = value.strip_prefix('~') else {
        return Some(value.into());
    };
    let home = home?;
    let base = if home.as_os_str().is_empty() {
        Path::new("/")
    } else {
        home
    };
    let suffix = tail.trim_start_matches(std::path::is_separator);
    (tail.is_empty() || suffix != tail).then(|| base.join(suffix))
}

fn absolute_path(raw: &str, home: Option<&Path>, cwd: Option<&Path>) -> Option<PathBuf> {
    let raw = crate::python_strip(raw);
    if matches!(raw, "" | "/" | "~") {
        return None;
    }
    let path = expand_home(raw, home)?;
    Some(if path.is_absolute() {
        path
    } else {
        cwd?.join(path)
    })
}
fn realpath(path: &Path) -> PathBuf {
    let mut resolved = PathBuf::new();
    for part in path.components() {
        if part == std::path::Component::ParentDir {
            resolved.pop();
        } else {
            resolved.push(part);
            resolved = resolved.canonicalize().unwrap_or(resolved);
        }
    }
    resolved
}
fn path_boundary(left: &str, right: &str) -> bool {
    let name = |c: char| c.is_alphanumeric() || c.is_mark() || "+@%~".contains(c);
    let segment = |c: char| name(c) || "._-".contains(c);
    let mut right = right.chars();
    let continued = match right.next() {
        Some('.' | '-' | '_') => right.next().is_some_and(name),
        c => c.is_some_and(segment),
    };
    !continued && !left.chars().next_back().is_some_and(segment)
}
fn boundary(c: Option<char>) -> bool {
    c.is_none_or(|c| {
        "/\\\\".contains(c)
            || crate::python_space(c)
            || c.is_number_decimal_digit()
            || "\"'`=:,;!?()[]{}<>|&".contains(c)
            || (c.is_punctuation() && !c.is_punctuation_connector() && c != '-')
    })
}
fn replace_matches(
    text: &str,
    needle: &str,
    replace: impl Fn(&str, &str) -> Option<(usize, String)>,
) -> String {
    let mut out = String::new();
    let mut cursor = 0;
    while let Some(offset) = text[cursor..].find(needle) {
        let found = cursor + offset;
        out.push_str(&text[cursor..found]);
        if let Some((length, token)) = replace(&text[..found], &text[found + needle.len()..]) {
            out.push_str(&token);
            cursor = found + length;
        } else {
            cursor = found + needle.chars().next().unwrap().len_utf8();
            out.push_str(&text[found..cursor]);
        }
    }
    out.push_str(&text[cursor..]);
    out
}
fn replace_secret(text: &str, secret: &str) -> String {
    if !secret.chars().all(|c| c.is_letter()) {
        return text.replace(secret, MASK);
    }
    replace_matches(text, secret, |left, mut right| {
        let mut run = 1;
        while let Some(rest) = right.strip_prefix(secret) {
            run += 1;
            right = rest;
        }
        let l = left.chars().next_back();
        let r = right.chars().next();
        let escaped = matches!(left.as_bytes(), [.., b'\\', c] if b"abfnrtvxuUN".contains(c));
        let percent = matches!(left.as_bytes(), [.., b'%', a, b] if a.is_ascii_hexdigit() && b.is_ascii_hexdigit());
        let is_separator = |c| matches!(c, '/' | '\\');
        let mid_path = l.is_some_and(is_separator) && r.is_some_and(is_separator);
        let bounded = (boundary(l) || escaped || percent) && boundary(r);
        (bounded && !(run == 1 && mid_path)).then(|| (secret.len() * run, MASK.repeat(run)))
    })
}
fn escape(text: &str, quote: char, json: bool, ascii: bool) -> String {
    let mut out = String::new();
    for c in text.chars() {
        match c {
            '\n' => out.push_str(r"\n"),
            '\r' => out.push_str(r"\r"),
            '\t' => out.push_str(r"\t"),
            '\x08' if json => out.push_str(r"\b"),
            '\x0c' if json => out.push_str(r"\f"),
            c if c == quote || c == '\\' => write!(out, "\\{c}").unwrap(),
            c if json && (c < ' ' || (ascii && c >= '\x7f')) => {
                for unit in c.encode_utf16(&mut [0; 2]) {
                    write!(out, "\\u{unit:04x}").unwrap();
                }
            }
            c if !json && c != ' ' && (c.is_other() || c.is_separator()) => {
                match c as u32 {
                    n @ 0..=0xff => write!(out, "\\x{n:02x}"),
                    n @ 0x100..=0xffff => write!(out, "\\u{n:04x}"),
                    n => write!(out, "\\U{n:08x}"),
                }
                .unwrap();
            }
            c => out.push(c),
        }
    }
    out
}
fn quote(text: &str) -> char {
    ['\'', '"'][usize::from(text.contains('\'') && !text.contains('"'))]
}
fn spellings(secret: &str) -> Vec<String> {
    let mut forms = vec![secret.to_owned()];
    let mut seen = HashSet::from([forms[0].clone()]);
    let mut round = 0..1;
    for _ in 0..3 {
        let start = forms.len();
        for i in round {
            let text = &forms[i];
            for form in [
                escape(text, quote(text), false, false),
                escape(text, '\'', false, false),
                escape(text, '"', true, true),
                escape(text, '"', true, false),
            ] {
                if seen.insert(form.clone()) {
                    forms.push(form);
                }
            }
        }
        round = start..forms.len();
    }
    forms[1..].sort_by_key(|s| Reverse(s.chars().count()));
    forms
}
fn repr_string(s: &str) -> String {
    let q = quote(s);
    format!("{q}{}{q}", escape(s, q, false, false))
}
/// Render a JSON value using Python-style container and scalar representations.
pub fn python_repr(value: &Value) -> String {
    let join = |parts: Vec<String>| parts.join(", ");
    match value {
        Value::String(s) => repr_string(s),
        Value::Object(map) => {
            let pair =
                |(k, v): (&String, &Value)| format!("{}: {}", repr_string(k), python_repr(v));
            let items = map.iter().map(pair);
            format!("{{{}}}", join(items.collect()))
        }
        Value::Array(items) => format!("[{}]", join(items.iter().map(python_repr).collect())),
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Number(n) => n.to_string(),
    }
}

#[cfg(test)]
mod tests;
