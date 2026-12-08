use serde_json::{Value, json};
use std::{fs, path::Path, process::Command};

#[rustfmt::skip]
const ENV: [(&str, &str); 11] = [
    ("HOME", "/scm-test/café"), ("HF_HOME", "/scm-test/café/hf"),
    ("HF_HUB_CACHE", "relative-hub"), ("HUGGINGFACE_HUB_CACHE", "/scm-test/hub"),
    ("TRANSFORMERS_CACHE", "/scm-test/transformers"), ("XDG_CACHE_HOME", "/scm-test/xdg"),
    ("HF_TOKEN", "abcd1234"), ("API_KEY", "huggingface"), ("PASSWORD", "caféabcd"),
    ("SECRET", "Qm7 \"id\\\ncafé9"), ("AUTHORIZATION", "hf_Qz9fakeSQ'tok7Lx"),
];

fn fixed(mut cmd: Command, cwd: &Path) -> Command {
    cmd.env_clear()
        .envs(ENV)
        .current_dir(cwd)
        .env("SCM_HOME", cwd)
        .env("PATH", std::env::var_os("PATH").unwrap_or_default());
    cmd
}

// Re-execute the test under the oracle environment without a hook in scm.
fn redact_child() {
    use scm_core::redact::{redact, redact_json};
    let mut input = from_json(&fs::read("corpus.json").unwrap());
    let rows = input["texts"].as_array().unwrap();
    let texts: Vec<_> = rows.iter().map(|s| redact(s.as_str().unwrap())).collect();
    let output = json!([texts, redact_json(input["tree"].take())]);
    fs::write("rust.json", output.to_string()).unwrap();
}

#[test]
fn matches_python_redaction() {
    if std::env::var_os("SCM_TEST_REDACT_CHILD").is_some() {
        return redact_child();
    }
    let scratch = tempfile::tempdir().unwrap();
    let cwd = scratch.path();
    let golden = from_json(include_bytes!("fixtures/oracle/redact.json"));
    let cwd_text = cwd.to_str().unwrap();
    let mut corpus = golden["corpus"].clone();
    for text in corpus["texts"].as_array_mut().unwrap() {
        *text = text.as_str().unwrap().replace("{scratch}", cwd_text).into();
    }
    fs::write(cwd.join("corpus.json"), corpus.to_string()).unwrap();
    let mut child = fixed(Command::new(std::env::current_exe().unwrap()), cwd);
    child
        .args(["--exact", "matches_python_redaction"])
        .env("SCM_TEST_REDACT_CHILD", "1");
    stdout(&mut child, 0);
    assert_eq!(
        from_json(&fs::read(cwd.join("rust.json")).unwrap()),
        golden["redacted"]
    );

    let rust = || fixed(Command::new(env!("CARGO_BIN_EXE_scm")), cwd);
    let args = ["--json", "evaluate", "/scm-test/café/abcd1234", "unused"];
    let message = "Model not found: ~/[redacted]";
    let actual = json_output(rust().args(args), 4);
    assert_eq!(actual["error"]["message"], message);
    assert_eq!(actual, golden["evaluate"]);
    let (run, input) = ("abcd1234", "abcd1234.csv");
    fs::write(cwd.join(input), "x,label\n0,a\n1,a\n2,a\n8,b\n9,b\n10,b\n").unwrap();
    let train = ["train", input, "--out", run, "--folds=2", "--max-trials=1"];
    stdout(rust().args(train), 0);
    let model = "abcd1234/model";
    let predict = ["--json", "predict"];
    let rust_args = ["--model", model, input, "--output", "scores.json"];
    let got = stdout(rust().args(predict).args(rust_args), 0);
    assert_eq!(got, fs::read(cwd.join("scores.json")).unwrap());
    let got = from_json(&got);
    let model_dir = &got["data"]["model_dir"];
    let first_input = &got["data"]["rows"][0]["input"];
    assert_eq!(model_dir, "[redacted]/model");
    assert_eq!(first_input, "[redacted].csv:0");
    assert!(!got.to_string().contains(run));
    assert_eq!(json!([model_dir, first_input]), golden["prediction"]);

    let sweep = cwd.join(run).join("sweep");
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/leaderboard/sweep");
    for name in ["sweep.json", "trials.jsonl"] {
        fs::copy(fixtures.join(name), sweep.join(name)).unwrap();
    }
    let args = ["leaderboard", sweep.to_str().unwrap()];
    let got = json_output(rust().arg("--json").args(args), 0);
    let mut expected = golden["leaderboard"].clone();
    for key in ["sweep_dir", "sweep_json"] {
        let path = &mut expected["data"][key];
        *path = path.as_str().unwrap().replace("{scratch}", cwd_text).into();
    }
    assert_eq!(got, expected);
    let path = format!("{}/[redacted]/sweep/sweep.json", cwd.display());
    assert_eq!(got["data"]["sweep_json"], path);
    assert!(!got.to_string().contains(run));
    let human = stdout(rust().env("HOME", cwd).args(args), 0);
    assert_eq!(human, golden["human"].as_str().unwrap().as_bytes());
    let human = String::from_utf8(human).unwrap();
    assert!(human.ends_with("sweep.json: ~/[redacted]/sweep/sweep.json\n"));
    assert!(!human.contains(run) && !human.contains(cwd.to_str().unwrap()));
}

fn from_json(bytes: &[u8]) -> Value {
    serde_json::from_slice(bytes).unwrap()
}

fn json_output(cmd: &mut Command, exit: i32) -> Value {
    from_json(&stdout(cmd, exit))
}

fn stdout(cmd: &mut Command, exit: i32) -> Vec<u8> {
    let out = cmd.output().unwrap();
    assert_eq!(out.status.code(), Some(exit), "{out:?}");
    out.stdout
}
