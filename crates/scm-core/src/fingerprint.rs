//! Fingerprint and cache key computation using RFC 8785 JCS + SHA-256

use sha2::{Digest, Sha256};
use thiserror::Error;
use unicode_categories::UnicodeCategories;
use unicode_normalization::UnicodeNormalization;

#[derive(Debug, Error)]
pub enum FingerprintError {
    #[error("integer {0} exceeds safe JSON range (|n| > 2^53-1)")]
    IntegerOutOfRange(String),
    #[error("JSON canonicalization failed: {0}")]
    Canonicalization(String),
    #[error("NaN and Infinity are not valid JSON values")]
    InvalidFloat,
    #[error("dataset item at index {0} is missing required field 'item_id'")]
    MissingItemId(usize),
}

fn validate_json_value(value: &serde_json::Value) -> Result<(), FingerprintError> {
    match value {
        serde_json::Value::Number(n) => {
            const MAX_SAFE: i64 = (1 << 53) - 1;
            if let Some(i) = n.as_i64() {
                if !(-MAX_SAFE..=MAX_SAFE).contains(&i) {
                    return Err(FingerprintError::IntegerOutOfRange(i.to_string()));
                }
                return Ok(());
            }
            if n.as_u64().is_some() {
                return Err(FingerprintError::IntegerOutOfRange(n.to_string()));
            }
            let text = n.to_string();
            let is_integer = !text.contains('.') && !text.contains('e') && !text.contains('E');
            if is_integer {
                return Err(FingerprintError::IntegerOutOfRange(text));
            }
            if let Some(f) = n.as_f64() {
                if f.is_nan() || f.is_infinite() {
                    return Err(FingerprintError::InvalidFloat);
                }
            }
            Ok(())
        }
        serde_json::Value::Array(arr) => {
            for item in arr {
                validate_json_value(item)?;
            }
            Ok(())
        }
        serde_json::Value::Object(obj) => {
            for (_, v) in obj {
                validate_json_value(v)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// Serialize a JSON value using RFC 8785 and validate its numeric range.
pub fn canonical_json(value: &serde_json::Value) -> Result<String, FingerprintError> {
    validate_json_value(value)?;
    json_canon::to_string(value).map_err(|e| FingerprintError::Canonicalization(e.to_string()))
}

pub fn fingerprint(value: &serde_json::Value) -> Result<String, FingerprintError> {
    let canonical = canonical_json(value)?;
    let hash = Sha256::digest(canonical.as_bytes());
    Ok(hex::encode(hash))
}

/// Reject JSON integer literals outside the safe range before parsing.
///
/// serde_json parses integers that do not fit in i64/u64 as floats, which would
/// silently hash a rounded value. Python ints such as `10**30` are therefore
/// rejected from the original text, using the same `|n| <= 2^53-1` boundary.
pub fn reject_unsafe_integer_literals(input: &str) -> Result<(), FingerprintError> {
    const MAX_SAFE: &str = "9007199254740991";
    let bytes = input.as_bytes();
    let mut i = 0;
    let mut in_string = false;
    while i < bytes.len() {
        let c = bytes[i];
        if in_string {
            if c == b'\\' {
                i += 1;
                if i < bytes.len() {
                    i += 1;
                }
                continue;
            }
            if c == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        if c == b'"' {
            in_string = true;
            i += 1;
            continue;
        }
        if c == b'-' || c.is_ascii_digit() {
            let negative = c == b'-';
            if negative {
                i += 1;
                if i >= bytes.len() || !bytes[i].is_ascii_digit() {
                    continue;
                }
            }
            let digits_start = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            let digits_end = i;
            let mut is_float = false;
            if i < bytes.len() && bytes[i] == b'.' {
                is_float = true;
                i += 1;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
            }
            if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
                is_float = true;
                i += 1;
                if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
                    i += 1;
                }
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
            }
            if !is_float {
                let raw = &input[digits_start..digits_end];
                let digits = raw.trim_start_matches('0');
                let digits = if digits.is_empty() { "0" } else { digits };
                let too_big = digits.len() > MAX_SAFE.len()
                    || (digits.len() == MAX_SAFE.len() && digits > MAX_SAFE);
                if too_big {
                    let shown = if negative {
                        format!("-{digits}")
                    } else {
                        digits.to_string()
                    };
                    return Err(FingerprintError::IntegerOutOfRange(shown));
                }
            }
            continue;
        }
        i += 1;
    }
    Ok(())
}

pub fn fingerprint_json_str(json_str: &str) -> Result<String, FingerprintError> {
    reject_unsafe_integer_literals(json_str)?;
    let value: serde_json::Value = serde_json::from_str(json_str)
        .map_err(|e| FingerprintError::Canonicalization(e.to_string()))?;
    fingerprint(&value)
}

pub fn dataset_version_json(json_str: &str) -> Result<String, FingerprintError> {
    reject_unsafe_integer_literals(json_str)?;
    let items: Vec<serde_json::Value> = serde_json::from_str(json_str)
        .map_err(|e| FingerprintError::Canonicalization(e.to_string()))?;
    dataset_version(&items)
}

pub fn config_hash_json(json_str: &str) -> Result<String, FingerprintError> {
    fingerprint_json_str(json_str)
}

pub fn cache_key(encoder_fingerprint: &str, content_sha256: &str) -> String {
    let input = format!("scm-cache-v1|{encoder_fingerprint}|{content_sha256}");
    let hash = Sha256::digest(input.as_bytes());
    hex::encode(hash)
}

pub fn content_hash_bytes(data: &[u8]) -> String {
    let hash = Sha256::digest(data);
    hex::encode(hash)
}

/// Compute the SHA-256 and byte count of a stream.
pub fn content_hash_reader(input: &mut impl std::io::Read) -> std::io::Result<(String, u64)> {
    let mut hash = Sha256::new();
    let size = std::io::copy(input, &mut hash)?;
    Ok((hex::encode(hash.finalize()), size))
}

pub fn content_hash_text(text: &str) -> String {
    let normalized: String = text.nfc().collect();
    let hash = Sha256::digest(normalized.as_bytes());
    hex::encode(hash)
}

/// Build a caseless NFC key for duplicate detection, ignoring punctuation and
/// collapsing whitespace. Symbols (including emoji) and accents are significant.
pub fn text_comparison_key(text: &str) -> String {
    let mut key = String::with_capacity(text.len());
    let mut space = false;
    for ch in text.nfd().flat_map(char::to_lowercase) {
        if ch.is_whitespace() {
            space = !key.is_empty();
        } else if !ch.is_punctuation() {
            if space {
                key.push(' ');
                space = false;
            }
            // Uppercase the lowercase form so expansions such as ß/ẞ -> SS
            // and both Greek sigmas compare alike. Default caseless matching
            // keeps dotless i distinct from I.
            if ch == 'ı' {
                key.push(ch);
            } else {
                key.extend(ch.to_uppercase());
            }
        }
    }
    key.nfc().collect()
}

pub fn dataset_version(items: &[serde_json::Value]) -> Result<String, FingerprintError> {
    for (idx, item) in items.iter().enumerate() {
        if item.get("item_id").and_then(|v| v.as_str()).is_none() {
            return Err(FingerprintError::MissingItemId(idx));
        }
    }

    let mut sorted_items: Vec<_> = items.to_vec();
    sorted_items.sort_by(|a, b| {
        let id_a = a.get("item_id").and_then(|v| v.as_str()).unwrap();
        let id_b = b.get("item_id").and_then(|v| v.as_str()).unwrap();
        id_a.as_bytes().cmp(id_b.as_bytes())
    });
    let arr = serde_json::Value::Array(sorted_items);
    validate_json_value(&arr)?;
    let canonical = json_canon::to_string(&arr)
        .map_err(|e| FingerprintError::Canonicalization(e.to_string()))?;
    let hash = Sha256::digest(canonical.as_bytes());
    Ok(format!("sha256:{}", hex::encode(hash)))
}

pub fn config_hash(config: &serde_json::Value) -> Result<String, FingerprintError> {
    fingerprint(config)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn test_fingerprint_deterministic() {
        let value = json!({
            "model_id": "facebook/dinov2-small",
            "revision": "abc123",
            "pooling": "pooler"
        });
        let fp1 = fingerprint(&value).unwrap();
        let fp2 = fingerprint(&value).unwrap();
        assert_eq!(fp1, fp2);
    }

    #[test]
    fn test_fingerprint_order_independent() {
        let value1 = json!({"a": 1, "b": 2});
        let value2 = json!({"b": 2, "a": 1});
        assert_eq!(fingerprint(&value1).unwrap(), fingerprint(&value2).unwrap());
    }

    #[test]
    fn test_fingerprint_rejects_large_int() {
        // 2^53 is already outside the valid range (max is 2^53 - 1)
        let exactly_2pow53: i64 = 1_i64 << 53;
        let value = json!({"x": exactly_2pow53});
        let result = fingerprint(&value);
        assert!(result.is_err());
        assert!(matches!(
            result,
            Err(FingerprintError::IntegerOutOfRange(_))
        ));
    }

    #[test]
    fn test_fingerprint_rejects_integer_beyond_i64() {
        let raw = r#"{"x":1000000000000000000000000000000}"#;
        let result = fingerprint_json_str(raw);
        assert!(
            matches!(result, Err(FingerprintError::IntegerOutOfRange(_))),
            "huge integers must be rejected, got {result:?}"
        );
        let quoted = r#"{"x":"1000000000000000000000000000000"}"#;
        assert!(fingerprint_json_str(quoted).is_ok());
        assert!(fingerprint_json_str(r#"{"x":1e21}"#).is_ok());
    }

    #[test]
    fn test_es6_number_canonical_forms() {
        let cases = [
            ("1e-6", r#"{"x":1e-6}"#, r#"{"x":0.000001}"#),
            ("1.5e-5", r#"{"x":1.5e-5}"#, r#"{"x":0.000015}"#),
            ("0.1", r#"{"x":0.1}"#, r#"{"x":0.1}"#),
            ("10.0", r#"{"x":10.0}"#, r#"{"x":10}"#),
            ("1e16", r#"{"x":1e16}"#, r#"{"x":10000000000000000}"#),
            ("1e20", r#"{"x":1e20}"#, r#"{"x":100000000000000000000}"#),
            ("1e21", r#"{"x":1e21}"#, r#"{"x":1e+21}"#),
            ("1e300", r#"{"x":1e300}"#, r#"{"x":1e+300}"#),
            ("-0.0", r#"{"x":-0.0}"#, r#"{"x":0}"#),
        ];
        for (name, raw, expected) in cases {
            let value: serde_json::Value = serde_json::from_str(raw).unwrap();
            let canonical = json_canon::to_string(&value).unwrap();
            assert_eq!(canonical, expected, "{name}");
        }
    }

    #[test]
    fn test_fingerprint_accepts_max_safe_int() {
        // 2^53 - 1 is the maximum safe integer
        let max_safe: i64 = (1_i64 << 53) - 1;
        let value = json!({"x": max_safe});
        let result = fingerprint(&value);
        assert!(result.is_ok());
    }

    #[test]
    fn test_dataset_version_missing_item_id() {
        let items = vec![json!({"content_sha256": "abc", "label": "cat"})];
        let result = dataset_version(&items);
        assert!(result.is_err());
        assert!(matches!(result, Err(FingerprintError::MissingItemId(0))));
    }

    #[test]
    fn test_cache_key_format() {
        let key = cache_key("encoder_fp", "content_sha");
        assert_eq!(key.len(), 64);
        assert!(key.chars().all(|c| c.is_ascii_hexdigit()));
    }

    #[test]
    fn test_content_hash_bytes() {
        let hash = content_hash_bytes(b"hello world");
        assert_eq!(hash.len(), 64);
    }

    #[test]
    fn normalized_keys_preserve_meaningful_unicode() {
        let key = text_comparison_key;
        assert_eq!(key("  «Straße»　CAFÉ… "), key("STRASSE cafe\u{301}"));
        assert_eq!(key("οσ"), key("ΟΣ"));
        assert_eq!(key("ος"), key("ΟΣ"));
        assert_ne!(key("ı"), key("i"));
        assert_ne!(key("a ≠ b"), key("a = b"));
        assert_ne!(key("❤️"), key("💚"));
        assert_ne!(key("é"), key("e"));
        assert_eq!(key("!!!…? "), "");
    }

    #[test]
    fn test_content_hash_text_nfc() {
        let precomposed = "café";
        let decomposed = "cafe\u{0301}";
        let hash1 = content_hash_text(precomposed);
        let hash2 = content_hash_text(decomposed);
        assert_eq!(
            hash1, hash2,
            "NFC normalization should produce identical hashes"
        );
    }

    #[test]
    fn test_dataset_version() {
        let items = vec![
            json!({"item_id": "b.jpg", "content_sha256": "def", "label": "dog"}),
            json!({"item_id": "a.jpg", "content_sha256": "abc", "label": "cat"}),
        ];
        let version = dataset_version(&items).unwrap();
        assert!(version.starts_with("sha256:"));
        assert_eq!(version.len(), 7 + 64);
    }

    #[test]
    fn test_dataset_version_order_independent() {
        let items1 = vec![
            json!({"item_id": "a.jpg", "content_sha256": "abc", "label": "cat"}),
            json!({"item_id": "b.jpg", "content_sha256": "def", "label": "dog"}),
        ];
        let items2 = vec![
            json!({"item_id": "b.jpg", "content_sha256": "def", "label": "dog"}),
            json!({"item_id": "a.jpg", "content_sha256": "abc", "label": "cat"}),
        ];
        assert_eq!(
            dataset_version(&items1).unwrap(),
            dataset_version(&items2).unwrap()
        );
    }

    #[test]
    fn test_config_hash() {
        let config = json!({"family": "svc", "params": {"C": 10}});
        let hash = config_hash(&config).unwrap();
        assert_eq!(hash.len(), 64);
    }
}
