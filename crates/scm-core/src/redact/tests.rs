use super::*;

const HOME: [(&str, &str); 2] = [("HOME", "/home/box"), ("HF_HOME", "/srv/hf")];

fn redactor(env: &[(&str, &str)]) -> Redactor {
    Redactor::new(env, None, None)
}

fn secret(value: &str) -> Redactor {
    redactor(&[("HF_TOKEN", value)])
}

fn patterns(r: &Redactor, input: &str, expected: &str, cases: &str) {
    for case in cases.split('|') {
        let raw = case.replace('@', input);
        assert_eq!(r.text(&raw, true), case.replace('@', expected), "{raw}");
    }
}

macro_rules! patterns {
    ($r:expr, $raw:expr => $expected:expr; $cases:expr) => {
        patterns($r, $raw, $expected, $cases)
    };
}

#[cfg(unix)]
#[test]
fn test_symlinked_home_redacts_literal_and_realpath() {
    let tmp = tempfile::tempdir().unwrap();
    let real = tmp.path().join("real-home");
    let link = tmp.path().join("link-home");
    std::fs::create_dir(&real).unwrap();
    std::os::unix::fs::symlink(&real, &link).unwrap();
    let r = redactor(&[("HOME", link.to_str().unwrap())]);
    for path in [link, real.canonicalize().unwrap()] {
        patterns(&r, path.to_str().unwrap(), "~", "@/models");
    }
}
#[test]
fn normalized_paths() {
    for value in ["", "/"] {
        let r = redactor(&[("HOME", value), ("HF_HOME", "/abs/hf")]);
        let text = "root / and /abs/hf/hub and /tmp/data";
        assert_eq!(r.text(text, true), "root / and $HF_HOME/hub and /tmp/data");
    }
    let cwd = Path::new("/tmp/scm-redact");
    let r = Redactor::new(&[("HF_HOME", "hfcache")], None, Some(cwd));
    patterns!(&r, "/tmp/scm-redact/hfcache" => "$HF_HOME"; "missing @/hub and the hfcache word");
    let nfc = "/uni/café";
    let nfd = "/uni/cafe\u{301}";
    for (home, other) in [(nfc, nfd), (nfd, nfc)] {
        patterns(&redactor(&[("HOME", home)]), other, "~", "at @/models");
    }
}

#[test]
fn path_boundaries() {
    let r = redactor(&HOME);
    for (path, mask, prefix) in [("/home/box", "~", "/srv"), ("/srv/hf", "$HF_HOME", "/opt")] {
        patterns!(&r, path => mask; "@..|@._|@.!|(@.)|'@.'|@. Retry|@.|@-|@_|end @- next|c=@/x|d=@|cache dir is @. Retry|cannot write @. Retry");
        patterns!(&r, path => path; &format!("@.d|@-x|@_y|@er|x@|{prefix}@|{}", &path[1..]));
    }
}

#[test]
fn secret_paths() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_str().unwrap();
    let word = "hf_cli_fake_token_value";
    let missing = format!("{dir}/token-file-absent");
    std::fs::create_dir(tmp.path().join("cache")).unwrap();
    std::fs::write(tmp.path().join(word), "x").unwrap();
    #[rustfmt::skip]
    let env = [
        ("HOME", dir), ("HF_TOKEN_PATH", dir), ("API_KEY_FILE", &missing),
        ("SECRET_DIR", "~/cache"), ("TOKEN_CACHE", dir), ("HF_TOKEN", word),
    ];
    let r = Redactor::new(&env, None, Some(tmp.path()));
    let raw = format!("model={dir}/model-stub tok={word} missing={missing} slot=~/cache");
    let expected = format!("model={dir}/model-stub tok=[redacted] missing=[redacted] slot=~/cache");
    assert_eq!(r.secrets(&raw), expected);
    patterns(&redactor(&[("HF_TOKEN_PATH", word)]), word, MASK, "value=@");

    let mut r = redactor(&HOME);
    r.secrets = secret(word).secrets;
    let raw = format!("tok={word} model=/home/box/model cache=/srv/hf/hub");
    let full = "tok=[redacted] model=/home/box/model cache=/srv/hf/hub";
    let hidden = "tok=[redacted] model=~/model cache=$HF_HOME/hub";
    assert_eq!(r.secrets(&raw), full);
    assert_eq!(r.text(&raw, true), hidden);
}

#[test]
fn alphabetic_secret_boundaries() {
    let word = "huggingface";
    let r = secret(word);
    patterns!(&r, word => MASK; r"\n@|\t@|\r@|token%3D@|token%3d@|9@|@9|@@|@|NAME=@|HF_TOKEN=@|token: @.|file=/tmp/@.png");
    patterns!(&r, word => word; r"x@@|@@x|/home/u/.cache/@/hub|x@|@_hub|@-hub|C:\Users\u\@\model");
}

#[test]
fn test_digit_token_is_masked_anywhere() {
    let r = secret("abcd1234");
    let cases = concat!(
        "/tmp/run-@/model|/tmp/ckpt_@|/tmp/@_v2/|@_v2|x@|@9|@@|%3D@|token%3D@|",
        r"'line\n@'|input_value='@x'|RuntimeError: input_value='@x'|https://h/api/@/x|/tmp/@/model|",
        r#"C:\Users\u\@\model|C:\x\@\y|NAME=@|"@"|@."#
    );
    patterns(&r, "abcd1234", MASK, cases);
}
#[test]
fn secret_spellings_and_length() {
    patterns!(&secret("abcd_efgh"), "abcd_efgh" => MASK; "x@ /tmp/ckpt_@ input_value='@x'");
    let r = redactor(&[
        ("HF_TOKEN", "shorty7"),
        ("API_KEY", "eightchr"),
        ("LOG_LEVEL", "notasecretvalue"),
    ]);
    patterns!(&r, "eightchr" => MASK; "saw shorty7 then @ then notasecretvalue");
    let r = secret("Qm7 \"id\ncafé9");
    patterns(&r, r#"Qm7 \"id\ncafé9"#, MASK, "@");
    patterns(&r, r#"Qm7 \"id\ncaf\u00e99"#, MASK, "@");
    patterns(&r, r#"Qm7 \"id\\ncafé9"#, MASK, "'@'");
    patterns(&r, r#"Qm7 \"id\\ncaf\u00e99"#, MASK, "'@'");
    let r = secret("caféabcd");
    patterns(&r, "caféabcd", "caféabcd", "xx@yy");
    patterns(&r, "caféabcd", MASK, "@");
    patterns(&r, r"caf\u00e9abcd", MASK, "xx@yy");
}

#[test]
fn test_repr_json_compositions_are_redacted() {
    // Python repr and JSON compositions captured from the reference test.
    let unicode = [
        r###""'Authorization: Bearer Qm7 \"id\\\\\\ncaf\u00e99'""###,
        r###""\"Authorization: Bearer Qm7 \\\"id\\\\\\ncaf\\u00e99\"""###,
        r###"'"Authorization: Bearer Qm7 \\"id\\\\\\ncaf\\u00e99"'"###,
        r###""'{\\'Authorization\\': \\'Bearer Qm7 \"id\\\\\\\\\\\\ncaf\u00e99\\'}'""###,
        r###""\"{'Authorization': 'Bearer Qm7 \\\"id\\\\\\\\\\\\ncaf\\u00e99'}\"""###,
        r###"'"{\'Authorization\': \'Bearer Qm7 \\"id\\\\\\\\\\\\ncaf\\u00e99\'}"'"###,
    ];
    let apostrophe = [
        r###""'{\\'Authorization\\': \"Bearer hf_Qz9fakeSQ\\'tok7Lx\"}'""###,
        r###"'"hf_Qz9fakeSQ\'tok7Lx"'"###,
        r###"{'k': 'hf_Qz9fakeSQ\'tok7Lx"'}"###,
    ];
    let unicode_secret = "Qm7 \"id\\\ncafé9";
    let r = redactor(&[
        ("HF_TOKEN", unicode_secret),
        ("API_KEY", "hf_Qz9fakeSQ'tok7Lx"),
    ]);
    for blob in unicode.into_iter().chain(apostrophe) {
        let literal = blob.replace(r"\\u00e9", "é").replace(r"\u00e9", "é");
        for form in [blob, &literal] {
            let clean = r.secrets(form);
            let leaked = clean.contains("Qm7") || clean.contains("Qz9fakeSQ");
            assert!(clean.contains(MASK) && !leaked, "{form}");
        }
    }
}
