// Copyright 2025-2026 Lablup Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! A server started with `--no-batch` answers requests (issue #4619).
//!
//! Its worker asks for an unbounded queue, and adding the active slot to that
//! wrapped the KV pool to a capacity of zero, so every request on a dense
//! model failed with HTTP 500.
//!
//! The test skips when the `qwen3-0.6b-4bit` checkpoint is absent.

mod common;

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use common::{repo_binary_path, repo_model_dir};
use serde_json::{Value, json};

const MODEL: &str = "qwen3-0.6b-4bit";
const START_DEADLINE: Duration = Duration::from_secs(180);
const REQUEST_TIMEOUT: Duration = Duration::from_secs(120);

/// Stops the server when the test ends, also by a panic.
struct Server(Child);

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// One HTTP/1.1 exchange: the status and everything after the headers.
fn http(port: u16, method: &str, path: &str, body: &str) -> Option<(u16, String)> {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).ok()?;
    stream.set_read_timeout(Some(REQUEST_TIMEOUT)).ok()?;
    write!(
        stream,
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .ok()?;
    let mut reply = Vec::new();
    stream.read_to_end(&mut reply).ok()?;
    let reply = String::from_utf8_lossy(&reply).into_owned();
    let status = reply.split_whitespace().nth(1)?.parse().ok()?;
    Some((status, reply.split_once("\r\n\r\n")?.1.to_string()))
}

/// The text of a reply, joined over the events of a stream.
fn text(body: &str) -> String {
    let pick = |v: &Value| -> String {
        let choice = &v["choices"][0];
        [
            &v["content"],
            &choice["message"]["content"],
            &choice["message"]["reasoning_content"],
            &choice["delta"]["content"],
            &choice["delta"]["reasoning_content"],
        ]
        .into_iter()
        .filter_map(Value::as_str)
        .collect()
    };
    body.lines()
        .map(|line| line.trim().trim_start_matches("data: "))
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .filter(Value::is_object)
        .map(|v| pick(&v))
        .collect()
}

fn generate(port: u16, path: &str, stream: bool) {
    let body = if path == "/completion" {
        json!({"prompt": "The capital of France is", "n_predict": 8, "stream": stream})
    } else {
        json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "Say hello."}],
            "max_tokens": 8,
            "stream": stream,
        })
    };
    let (status, reply) = http(port, "POST", path, &body.to_string()).expect("a reply");
    assert_eq!(status, 200, "{path} stream={stream}: {reply}");
    assert!(
        !text(&reply).trim().is_empty(),
        "{path} stream={stream} gave no text: {reply}"
    );
}

#[test]
fn a_no_batch_server_answers_completions_and_chat() {
    let model_dir = repo_model_dir(MODEL);
    if !model_dir.exists() {
        eprintln!("skipping: {} not found", model_dir.display());
        return;
    }
    let port = TcpListener::bind("127.0.0.1:0")
        .and_then(|l| l.local_addr())
        .expect("a free port")
        .port();
    let mut server = Server(
        Command::new(repo_binary_path("mlxcel-server"))
            .arg("-m")
            .arg(&model_dir)
            .args(["--no-batch", "--host", "127.0.0.1", "--port"])
            .arg(port.to_string())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn mlxcel-server"),
    );
    let deadline = Instant::now() + START_DEADLINE;
    while http(port, "GET", "/health", "").is_none_or(|(status, _)| status != 200) {
        let exited = server.0.try_wait().expect("poll the server");
        assert!(exited.is_none(), "the server exited early: {exited:?}");
        assert!(Instant::now() < deadline, "the server never became ready");
        std::thread::sleep(Duration::from_millis(100));
    }

    for path in ["/completion", "/v1/chat/completions"] {
        for stream in [false, true] {
            generate(port, path, stream);
        }
    }
    // Two at once: the second waits in the queue for the first.
    std::thread::scope(|s| {
        for _ in 0..2 {
            s.spawn(|| generate(port, "/completion", false));
        }
    });
}
