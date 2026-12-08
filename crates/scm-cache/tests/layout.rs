use scm_cache::{EmbeddingCache, Put, embedding_key, encode_shard, hash_bytes, hash_text};
use scm_core::fingerprint;
use serde_json::Value;
use std::path::{Path, PathBuf};

fn roots() -> [PathBuf; 2] {
    let here = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    [here.join("../../contracts/fixtures/cache"), here.join("tests/fixtures/cache")]
}

fn load(path: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn decode(text: &str) -> [u8; 32] {
    let mut key = [0u8; 32];
    hex::decode_to_slice(text, &mut key).unwrap();
    key
}

fn source_hash(source: &Value) -> String {
    if let Some(text) = source.get("text").and_then(Value::as_str) {
        hash_text(text)
    } else if let Some(row) = source.get("row") {
        fingerprint(row).unwrap()
    } else {
        hash_bytes(&hex::decode(source["bytes_hex"].as_str().unwrap()).unwrap())
    }
}

#[test]
fn python_fingerprints_and_shard_bytes_match() {
    for root in roots() {
        let expected = load(&root.join("expected.json"));
        let fingerprint = expected["fingerprint"].as_str().unwrap();
        let dim = expected["dim"].as_u64().unwrap() as usize;
        let cache = EmbeddingCache::open(&root, fingerprint).unwrap();
        let mut refs = Vec::new();
        let mut want = Vec::new();
        for shard in expected["shards"].as_array().unwrap() {
            let name = shard["name"].as_str().unwrap();
            let mut keys = Vec::new();
            let mut vectors = Vec::new();
            for item in shard["items"].as_array().unwrap() {
                let digest = item["content_sha256"].as_str().unwrap();
                assert_eq!(digest, source_hash(&item["source"]));
                assert_eq!(embedding_key(fingerprint, digest), item["embedding_key"]);
                let key = decode(digest);
                keys.push(key);
                vectors.extend(item["vector"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32));
                refs.push(hex::encode(key));
                want.push(
                    item["vector"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|v| v.as_f64().unwrap() as f32)
                        .collect::<Vec<_>>(),
                );
            }
            let bytes = std::fs::read(root.join(fingerprint).join("shards").join(name)).unwrap();
            let encoded = encode_shard(
                fingerprint,
                shard["backend"].as_str().unwrap(),
                shard["backend_version"].as_str().unwrap(),
                shard["created_at"].as_str().unwrap(),
                dim,
                &keys,
                &vectors,
            )
            .unwrap();
            assert_eq!(encoded, bytes, "{name}");
            for item in shard["items"].as_array().unwrap() {
                let derived = decode(item["embedding_key"].as_str().unwrap());
                assert!(!bytes.windows(32).any(|window| window == derived));
            }
        }
        let borrowed: Vec<&str> = refs.iter().map(String::as_str).collect();
        for (row, vector) in cache.get_many(&borrowed).unwrap().iter().zip(&want) {
            assert_eq!(row.as_ref().unwrap(), vector);
        }
        assert!(cache.get_many(&["ab".repeat(32).as_str()]).unwrap()[0].is_none());
    }
}

#[test]
fn earliest_shard_name_wins() {
    let fingerprint = "ab".repeat(32);
    let tmp = std::env::temp_dir().join(format!("scm-cache-order-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let dir = tmp.join(&fingerprint).join("shards");
    std::fs::create_dir_all(&dir).unwrap();
    let key = [7u8; 32];
    let stamp = "2026-01-15T12:00:00Z";
    std::fs::write(
        dir.join("part-01KF0RDQG0248H248H248H248H.safetensors"),
        encode_shard(&fingerprint, "b", "1", stamp, 1, &[key], &[1.0]).unwrap(),
    )
    .unwrap();
    std::fs::write(
        dir.join("part-01KF0RDQG048H248H248H248H2.safetensors"),
        encode_shard(&fingerprint, "b", "1", stamp, 1, &[key], &[2.0]).unwrap(),
    )
    .unwrap();
    let hexkey = hex::encode(key);
    let got = EmbeddingCache::open(&tmp, &fingerprint).unwrap().get_many(&[&hexkey]).unwrap();
    assert_eq!(got[0].as_deref(), Some(&[1.0][..]));
    let bytes = encode_shard(&"cd".repeat(32), "café", "1", stamp, 1, &[[0; 32]], &[1.0]).unwrap();
    let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header = std::str::from_utf8(&bytes[8..8 + header_len]).unwrap();
    assert!(header.contains(r"\u00e9") && !header.contains('é'));
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn corrupt_header_lengths_are_errors() {
    let fingerprint = "ab".repeat(32);
    let tmp = std::env::temp_dir().join(format!("scm-cache-hdr-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let shard = tmp
        .join(&fingerprint)
        .join("shards")
        .join("part-01KF0RDQG0248H248H248H248H.safetensors");
    std::fs::create_dir_all(shard.parent().unwrap()).unwrap();
    let cache = EmbeddingCache::open(&tmp, &fingerprint).unwrap();
    let key = "cd".repeat(32);
    std::fs::write(&shard, [0xFFu8; 16]).unwrap();
    let err = cache.get_many(&[&key]).unwrap_err();
    assert!(err.to_string().contains("safetensors header length is invalid"), "{err}");
    let mut truncated = 100u64.to_le_bytes().to_vec();
    truncated.extend_from_slice(&[0; 4]);
    std::fs::write(&shard, truncated).unwrap();
    let err = cache.get_many(&[&key]).unwrap_err();
    assert!(err.to_string().contains("safetensors header length is invalid"), "{err}");
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn python_strip_accepts_file_separators_and_del_is_escaped() {
    let fingerprint = "ab".repeat(32);
    let padded = format!("\u{001c}{fingerprint}\u{001f}");
    let tmp = std::env::temp_dir().join(format!("scm-cache-strip-{}", std::process::id()));
    let cache = EmbeddingCache::open(&tmp, &padded).unwrap();
    assert_eq!(cache.fingerprint(), fingerprint);
    assert!(EmbeddingCache::open(&tmp, &format!("\u{200e}{fingerprint}")).is_err());
    let bytes = encode_shard(&padded, "a\u{7f}b", "1", "2026-01-15T12:00:00Z", 1, &[[0; 32]], &[1.0]).unwrap();
    let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header = std::str::from_utf8(&bytes[8..8 + header_len]).unwrap();
    assert!(header.contains(r"\u007f") && !header.as_bytes().contains(&0x7f), "{header}");
    assert!(header.contains(&fingerprint) && !header.contains('\u{001c}'));
    assert!(encode_shard(&fingerprint, "b", "1", "2026-02-30T12:00:00Z", 1, &[[0; 32]], &[1.0]).is_err());
    let key = [3u8; 32];
    let err = encode_shard(&fingerprint, "b", "1", "2026-01-15T12:00:00Z", 1, &[key, key], &[1.0, 2.0]).unwrap_err();
    assert!(err.to_string().contains("duplicate key row"), "{err}");
}

fn read_err(cache: &EmbeddingCache, shard: &Path, bytes: &[u8], key: &str) -> String {
    std::fs::write(shard, bytes).unwrap();
    cache.get_many(&[key]).unwrap_err().to_string()
}

#[test]
fn duplicate_header_keys_bad_offsets_dtype_and_dims_fail() {
    let fingerprint = "cd".repeat(32);
    let stamp = "2026-01-15T12:00:00Z";
    let tmp = std::env::temp_dir().join(format!("scm-cache-neg-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let shard = tmp.join(format!("{fingerprint}/shards/part-01KF0RDQG0248H248H248H248H.safetensors"));
    std::fs::create_dir_all(shard.parent().unwrap()).unwrap();
    let cache = EmbeddingCache::open(&tmp, &fingerprint).unwrap();
    let key = "ab".repeat(32);
    let header = padded(r#"{"__metadata__":{"fingerprint":"other","fingerprint":"ours"}}"#);
    assert!(read_err(&cache, &shard, &header, &key).contains("duplicate safetensors key"));
    let deep = read_err(&cache, &shard, &padded(r#"{"rows":[{"k":1,"k":2}]}"#), &key);
    assert!(deep.contains("duplicate safetensors key"), "{deep}");
    let good = encode_shard(&fingerprint, "b", "1", stamp, 1, &[[1; 32]], &[1.0]).unwrap();
    let shifted = subst(&good, br#""data_offsets":[0,"#, br#""data_offsets":[1,"#);
    assert!(read_err(&cache, &shard, &shifted, &key).contains("offsets are not contiguous"));
    let dtype = read_err(&cache, &shard, &subst(&good, br#""dtype":"F32""#, br#""dtype":"F16""#), &key);
    assert!(dtype.contains("unsupported dtype F16"), "{dtype}");
    let other = encode_shard(&"ef".repeat(32), "b", "1", stamp, 1, &[[1; 32]], &[1.0]).unwrap();
    assert!(read_err(&cache, &shard, &other, &key).contains("fingerprint does not match"));
    let wide = encode_shard(&fingerprint, "b", "1", stamp, 2, &[[1; 32]], &[1.0, 2.0]).unwrap();
    std::fs::write(shard.parent().unwrap().join("part-01KF0RDQG048H248H248H248H2.safetensors"), wide).unwrap();
    assert!(read_err(&cache, &shard, &good, &key).contains("vector dim"));
    let fixture = &roots()[1];
    let spec_fp = load(&fixture.join("expected.json"))["fingerprint"].as_str().unwrap().to_string();
    let spec_dir = tmp.join(&spec_fp);
    std::fs::create_dir_all(spec_dir.join("shards")).unwrap();
    std::fs::copy(fixture.join(&spec_fp).join("spec.json"), spec_dir.join("spec.json")).unwrap();
    let wrong = encode_shard(&spec_fp, "b", "1", stamp, 1, &[[1; 32]], &[1.0]).unwrap();
    let spec_cache = EmbeddingCache::open(&tmp, &spec_fp).unwrap();
    let spec_shard = spec_dir.join("shards/part-01KF0RDQG0248H248H248H248H.safetensors");
    assert!(read_err(&spec_cache, &spec_shard, &wrong, &key).contains("spec.dim"));
    let _ = std::fs::remove_dir_all(&tmp);
}

fn subst(bytes: &[u8], from: &[u8], to: &[u8]) -> Vec<u8> {
    let at = bytes.windows(from.len()).position(|window| window == from).unwrap();
    let mut out = bytes.to_vec();
    out.splice(at..at + from.len(), to.iter().copied());
    out
}

fn padded(header: &str) -> Vec<u8> {
    let mut encoded = header.as_bytes().to_vec();
    encoded.resize(encoded.len().next_multiple_of(8), b' ');
    let mut out = (encoded.len() as u64).to_le_bytes().to_vec();
    out.extend(encoded);
    out
}

#[test]
fn put_many_matches_python_shard_and_index_bytes() {
    for root in roots() {
        let expected = load(&root.join("expected.json"));
        let fingerprint = expected["fingerprint"].as_str().unwrap();
        let dim = expected["dim"].as_u64().unwrap() as usize;
        let tmp = std::env::temp_dir().join(format!("scm-cache-put-{}-{}", std::process::id(), &fingerprint[..6]));
        let _ = std::fs::remove_dir_all(&tmp);
        let dir = tmp.join(fingerprint);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::copy(root.join(fingerprint).join("spec.json"), dir.join("spec.json")).unwrap();
        let cache = EmbeddingCache::open(&tmp, fingerprint).unwrap();
        let mut first = Vec::new();
        for shard in expected["shards"].as_array().unwrap() {
            let name = shard["name"].as_str().unwrap();
            let id = name.strip_prefix("part-").unwrap().strip_suffix(".safetensors").unwrap();
            let items = shard_items(shard);
            let refs: Vec<(&str, &[f32])> = items.iter().map(|(key, vector)| (key.as_str(), vector.as_slice())).collect();
            let put = Put {
                backend: shard["backend"].as_str().unwrap(),
                backend_version: shard["backend_version"].as_str().unwrap(),
                created_at: shard["created_at"].as_str().unwrap(),
                shard_id: Some(id),
            };
            let written = cache.put_many(&refs, &put).unwrap().unwrap();
            let want = std::fs::read(root.join(fingerprint).join("shards").join(name)).unwrap();
            assert_eq!(std::fs::read(&written).unwrap(), want);
            if first.is_empty() {
                first = items;
            }
        }
        let got = std::fs::read(dir.join("index.json")).unwrap();
        assert_eq!(got, std::fs::read(root.join(fingerprint).join("index.json")).unwrap());
        let again: Vec<(&str, &[f32])> = first.iter().map(|(key, vector)| (key.as_str(), vector.as_slice())).collect();
        let mut put = Put {
            backend: "transformers",
            backend_version: "4.46.0",
            created_at: "not-a-date",
            shard_id: Some("01KF0RDQG0ZZZZZZZZZZZZZZZZ"),
        };
        assert!(cache.put_many(&again, &put).unwrap().is_none());
        let fresh = "ab".repeat(32);
        let row = vec![0f32; dim];
        let flipped: Vec<f32> = row.iter().map(|value| -value).collect();
        let refs = [(fresh.as_str(), row.as_slice()), (fresh.as_str(), flipped.as_slice())];
        let err = cache.put_many(&refs, &put).unwrap_err().to_string();
        assert!(err.contains("duplicate content_sha256"), "{err}");
        put.created_at = "2026-13-01T00:00:00Z";
        let refs = [(fresh.as_str(), row.as_slice())];
        assert!(cache.put_many(&refs, &put).unwrap_err().to_string().contains("created_at"));
        std::fs::rename(dir.join("index.json"), dir.join("index.json.prev")).unwrap();
        std::fs::create_dir(dir.join("index.json")).unwrap();
        put.created_at = "2026-01-15T12:00:00Z";
        put.shard_id = Some("01KF0RDQG0XXXXXXXXXXXXXXXX");
        assert!(cache.put_many(&refs, &put).unwrap().unwrap().is_file());
        assert!(dir.join("index.json").is_dir());
        let _ = std::fs::remove_dir_all(&tmp);
    }
}

fn shard_items(shard: &Value) -> Vec<(String, Vec<f32>)> {
    shard["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| {
            let vector = item["vector"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect();
            (item["content_sha256"].as_str().unwrap().to_string(), vector)
        })
        .collect()
}
