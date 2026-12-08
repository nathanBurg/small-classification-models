use serde_json::Value;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::Duration;

pub const BIN: &str = env!("CARGO_BIN_EXE_scm");
pub const TRAIN: &str =
    "x,color,label\n-5,red,a\n-4,red,a\n-3,1e-07,a\n3,blue,b\n4,blue,b\n5,True,b\n";

pub struct Server {
    child: Child,
    pub url: String,
}

impl Server {
    pub fn start(path: &Path) -> Self {
        Self::start_with(path, &["--max-body-bytes", "256"])
    }

    pub fn start_with(path: &Path, options: &[&str]) -> Self {
        let child = Command::new(BIN)
            .arg("serve")
            .arg(path)
            .args(["--port", "0", "--json"])
            .args(options)
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut server = Self {
            child,
            url: String::new(),
        };
        let mut line = String::new();
        let mut stdout = BufReader::new(server.child.stdout.as_mut().unwrap());
        stdout.read_line(&mut line).unwrap();
        if line.trim_end() == "{" {
            stdout.read_to_string(&mut line).unwrap();
        }
        let startup: Value =
            serde_json::from_str(&line).unwrap_or_else(|err| panic!("{err}: {line}"));
        assert_eq!(startup["success"], true, "{startup}");
        server.url = startup["data"]["url"].as_str().unwrap().into();
        server
    }

    pub fn request(&self, method: &str, path: &str, body: &str) -> (u16, Value) {
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .http_status_as_error(false)
            .proxy(None)
            .timeout_global(Some(Duration::from_secs(5)))
            .build()
            .into();
        let request = ureq::http::Request::builder()
            .method(method)
            .uri(format!("{}{path}", self.url))
            .header("Content-Type", "application/json")
            .body(body.as_bytes())
            .unwrap();
        let response = agent.run(request).unwrap();
        assert_eq!(response.headers()["Content-Type"], "application/json");
        (
            response.status().as_u16(),
            serde_json::from_reader(response.into_body().into_reader()).unwrap(),
        )
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

pub fn fixture() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../scm-models/tests/fixtures/logreg")
}
