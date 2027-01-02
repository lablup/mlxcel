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

//! SIGTERM and SIGINT stop the server through a bounded graceful drain
//! (issue #3483).
//!
//! Each test drives a real `mlxcel-server` (or `mlxcel serve`) process: it
//! waits for `/health`, sends the signal, and checks the exit status, the
//! timing, and the log lines. Before #3483 no handler existed, so outside a
//! container the signal killed the process (`signal()` is `Some`) and as PID 1
//! it was ignored (the process outlived the deadline); both fail here.
//!
//! The tests skip when neither `qwen3-0.6b-4bit` nor `qwen3-1.7b-4bit` is
//! present, like the other real-model integration tests.

#![cfg(unix)]

mod common;

use std::io::{Read, Write};
use std::net::TcpStream;
use std::os::unix::net::UnixStream;
use std::os::unix::process::ExitStatusExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use common::{TestClusterSecretFile, announced_base, repo_binary_path, repo_model_dir_any};

/// Any small Qwen3 text checkpoint; the first one found is used.
const MODELS: &[&str] = &["qwen3-0.6b-4bit", "qwen3-1.7b-4bit"];
/// Bound for the model load before `/health` answers 200.
const READY_DEADLINE: Duration = Duration::from_secs(240);
/// Bound for any exit after a signal. The assertions on timing are tighter;
/// this only keeps a hung process from hanging the test.
const EXIT_DEADLINE: Duration = Duration::from_secs(180);

/// Where a test server listens.
enum Endpoint {
    Tcp(String),
    Unix(PathBuf),
}

impl Endpoint {
    fn connect(&self) -> std::io::Result<Box<dyn ReadWrite + Send>> {
        let timeout = Some(Duration::from_secs(30));
        match self {
            Self::Tcp(addr) => {
                let stream = TcpStream::connect(addr)?;
                stream.set_read_timeout(timeout)?;
                Ok(Box::new(stream))
            }
            Self::Unix(path) => {
                let stream = UnixStream::connect(path)?;
                stream.set_read_timeout(timeout)?;
                Ok(Box::new(stream))
            }
        }
    }
}

trait ReadWrite: Read + Write {}
impl<T: Read + Write> ReadWrite for T {}

/// A running server process; killed on drop so a failed assertion never
/// leaves it behind.
struct Server {
    child: Child,
    /// Where to connect; `None` until the server announces it (TCP `--port 0`).
    endpoint: Option<Endpoint>,
    stdout: Option<JoinHandle<String>>,
    stderr: Option<JoinHandle<String>>,
    /// What the server has written to stdout up to now.
    stdout_so_far: Arc<Mutex<Vec<u8>>>,
    /// What the server has written to stderr up to now.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    stderr_so_far: Arc<Mutex<Vec<u8>>>,
}

struct Exited {
    status: ExitStatus,
    /// Time from the signal to the exit.
    elapsed: Duration,
    logs: String,
}

impl Server {
    fn spawn(binary: &str, args: &[String], endpoint: Option<Endpoint>) -> Self {
        let mut command = Command::new(repo_binary_path(binary));
        command.args(args);
        Self::spawn_command(command, endpoint)
    }

    fn spawn_command(mut command: Command, endpoint: Option<Endpoint>) -> Self {
        let mut child = command
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap_or_else(|err| panic!("spawn {command:?}: {err}"));
        let stdout = child.stdout.take().expect("piped stdout");
        let stderr = child.stderr.take().expect("piped stderr");
        let stdout_so_far = Arc::default();
        let stderr_so_far = Arc::default();
        let mut server = Self {
            child,
            endpoint,
            stdout: Some(read_all_into(stdout, Arc::clone(&stdout_so_far))),
            stderr: Some(read_all_into(stderr, Arc::clone(&stderr_so_far))),
            stdout_so_far,
            stderr_so_far,
        };
        server.wait_ready();
        server
    }

    /// The TCP endpoint the server announced on stdout, once it has bound.
    fn announced_tcp(&self) -> Option<Endpoint> {
        let buffer = self.stdout_so_far.lock().expect("stdout buffer");
        let text = String::from_utf8_lossy(&buffer).into_owned();
        drop(buffer);
        let base = announced_base(&text)?;
        let addr = base.strip_prefix("http://")?.to_string();
        Some(Endpoint::Tcp(addr))
    }

    fn wait_ready(&mut self) {
        let deadline = Instant::now() + READY_DEADLINE;
        loop {
            if let Some(status) = self.child.try_wait().expect("poll the server") {
                let logs = self.collect_logs();
                panic!("the server exited with {status} before it was ready\n{logs}");
            }
            if self.endpoint.is_none() {
                self.endpoint = self.announced_tcp();
            }
            if self
                .request("GET /health HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
                .is_some_and(|reply| reply.starts_with("HTTP/1.1 200"))
            {
                return;
            }
            if Instant::now() > deadline {
                let _ = self.child.kill();
                let _ = self.child.wait();
                let logs = self.collect_logs();
                panic!("the server was not ready within {READY_DEADLINE:?}\n{logs}");
            }
            std::thread::sleep(Duration::from_millis(250));
        }
    }

    /// One request read to the end, or `None` when the server is unreachable.
    fn request(&self, raw: &str) -> Option<String> {
        let mut stream = self.endpoint.as_ref()?.connect().ok()?;
        stream.write_all(raw.as_bytes()).ok()?;
        let mut reply = Vec::new();
        let _ = stream.read_to_end(&mut reply);
        Some(String::from_utf8_lossy(&reply).into_owned())
    }

    /// Start a streaming chat completion and return once its first event is
    /// on the wire; the returned thread reads the rest of the stream.
    fn start_stream(&self, max_tokens: u32) -> JoinHandle<String> {
        let body = format!(
            r#"{{"model":"m","stream":true,"max_tokens":{max_tokens},"messages":[{{"role":"user","content":"Count from one to one thousand in words."}}]}}"#
        );
        let raw = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        let mut stream = self
            .endpoint
            .as_ref()
            .expect("connect for the stream")
            .connect()
            .expect("connect for the stream");
        stream.write_all(raw.as_bytes()).expect("send the request");
        let mut seen = Vec::new();
        let mut chunk = [0u8; 4096];
        while !String::from_utf8_lossy(&seen).contains("data: {") {
            let n = stream.read(&mut chunk).expect("read the stream head");
            assert!(n > 0, "the stream ended before its first event");
            seen.extend_from_slice(&chunk[..n]);
        }
        std::thread::spawn(move || {
            let _ = stream.read_to_end(&mut seen);
            String::from_utf8_lossy(&seen).into_owned()
        })
    }

    fn signal(&self, signal: libc::c_int) {
        let pid = libc::pid_t::try_from(self.child.id()).expect("pid fits");
        // SAFETY: `kill` has no memory-safety preconditions; the pid is our
        // own live child.
        let rc = unsafe { libc::kill(pid, signal) };
        assert_eq!(rc, 0, "kill({pid}, {signal}) failed");
    }

    /// Send `signal` and wait (bounded) for the process to exit.
    fn stop_with(mut self, signal: libc::c_int) -> Exited {
        let started = Instant::now();
        self.signal(signal);
        self.wait_exit(started)
    }

    fn wait_exit(&mut self, started: Instant) -> Exited {
        let deadline = started + EXIT_DEADLINE;
        let status = loop {
            if let Some(status) = self.child.try_wait().expect("poll the server") {
                break status;
            }
            if Instant::now() > deadline {
                let _ = self.child.kill();
                let _ = self.child.wait();
                let logs = self.collect_logs();
                panic!("the server did not exit within {EXIT_DEADLINE:?} of the signal\n{logs}");
            }
            std::thread::sleep(Duration::from_millis(20));
        };
        let elapsed = started.elapsed();
        Exited {
            status,
            elapsed,
            logs: self.collect_logs(),
        }
    }

    fn collect_logs(&mut self) -> String {
        let stdout = self.stdout.take().map(|h| h.join().unwrap_or_default());
        let stderr = self.stderr.take().map(|h| h.join().unwrap_or_default());
        format!(
            "--- stdout ---\n{}\n--- stderr ---\n{}",
            stdout.unwrap_or_default(),
            stderr.unwrap_or_default()
        )
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        if matches!(self.child.try_wait(), Ok(None)) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn read_all(mut pipe: impl Read + Send + 'static) -> JoinHandle<String> {
    std::thread::spawn(move || {
        let mut text = String::new();
        let _ = pipe.read_to_string(&mut text);
        text
    })
}

/// [`read_all`] that also shows its progress in `so_far`.
fn read_all_into(
    mut pipe: impl Read + Send + 'static,
    so_far: Arc<Mutex<Vec<u8>>>,
) -> JoinHandle<String> {
    std::thread::spawn(move || {
        let mut chunk = [0u8; 4096];
        while let Ok(n @ 1..) = pipe.read(&mut chunk) {
            so_far.lock().expect("stderr buffer").extend(&chunk[..n]);
        }
        String::from_utf8_lossy(&so_far.lock().expect("stderr buffer")).into_owned()
    })
}

fn skip_without_model() -> Option<PathBuf> {
    let model_dir = repo_model_dir_any(MODELS);
    if !model_dir.exists() {
        eprintln!(
            "Skipping test: model directory not found at {}",
            model_dir.display()
        );
        return None;
    }
    Some(model_dir)
}

/// Passed as `--decode-peers` by an idle prefill node that never connects.
/// The address only has to parse, so a fixed port is enough: nothing ever
/// dials it.
const UNUSED_DECODE_PEER: &str = "127.0.0.1:9";

fn path_arg(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

/// Start a single-model `mlxcel-server` on a loopback port.
fn single_model_server(model_dir: &Path, extra: &[&str]) -> Server {
    let mut args = vec![
        "-m".to_string(),
        path_arg(model_dir),
        "--host".to_string(),
        "127.0.0.1".to_string(),
        "--port".to_string(),
        "0".to_string(),
        "--no-warmup".to_string(),
    ];
    args.extend(extra.iter().map(|s| s.to_string()));
    Server::spawn("mlxcel-server", &args, None)
}

/// Exited on its own with `code`: no signal death and no C++ runtime abort.
fn assert_exit_code(exited: &Exited, code: i32) {
    let logs = &exited.logs;
    assert!(
        exited.status.signal().is_none(),
        "the server died of signal {:?} instead of exiting\n{logs}",
        exited.status.signal()
    );
    assert_eq!(exited.status.code(), Some(code), "exit code\n{logs}");
    assert!(
        !logs.contains("pure virtual method called") && !logs.contains("terminate called"),
        "C++ runtime abort text in the server output\n{logs}"
    );
}

fn assert_logged(exited: &Exited, line: &str) {
    assert!(
        exited.logs.contains(line),
        "missing {line:?} in the server output\n{}",
        exited.logs
    );
}

#[test]
fn announced_base_reads_the_address_the_server_logged() {
    let plain =
        "2026-12-31T00:00:00Z  INFO server: Starting mlxcel server on http://127.0.0.1:51234\n";
    assert_eq!(
        announced_base(plain).as_deref(),
        Some("http://127.0.0.1:51234")
    );

    // `--log-colors` wraps the level and the message in ANSI escapes, and the
    // reset sequence trails the address on the same line.
    let coloured = "\u{1b}[2m2026-12-31T00:00:00Z\u{1b}[0m\u{1b}[32m  INFO\u{1b}[0m \u{1b}[2mserver\u{1b}[0m\u{1b}[2m:\u{1b}[0m Starting mlxcel server on http://127.0.0.1:51234\u{1b}[0m\n";
    assert_eq!(
        announced_base(coloured).as_deref(),
        Some("http://127.0.0.1:51234")
    );

    // A Unix socket listener logs `unix://<path>`: not a TCP base to poll.
    let unix =
        "2026-12-31T00:00:00Z  INFO server: Starting mlxcel server on unix:///tmp/mlx/s.sock\n";
    assert_eq!(announced_base(unix), None);

    // A log that never reached the bind line has no address to report.
    let without = "2026-12-31T00:00:00Z  INFO server: loading model\n2026-12-31T00:00:01Z  WARN server: no warmup\n";
    assert_eq!(announced_base(without), None);
}

#[test]
fn sigterm_stops_an_idle_server_with_exit_code_zero() {
    let Some(model_dir) = skip_without_model() else {
        return;
    };
    let exited = single_model_server(&model_dir, &[]).stop_with(libc::SIGTERM);
    assert_exit_code(&exited, 0);
    assert_logged(&exited, "shutdown signal received: SIGTERM");
    assert_logged(&exited, "model worker exited before process exit");
    assert!(
        exited.elapsed < Duration::from_secs(2),
        "an idle server must exit within 2 s of SIGTERM: {:?}",
        exited.elapsed
    );
}

#[test]
fn sigterm_lets_an_in_flight_stream_finish_before_exiting() {
    let Some(model_dir) = skip_without_model() else {
        return;
    };
    let server = single_model_server(&model_dir, &[]);
    let stream = server.start_stream(64);
    let exited = server.stop_with(libc::SIGTERM);
    let body = stream.join().expect("stream reader");
    assert!(
        body.contains("data: [DONE]"),
        "the client must receive the final [DONE] event\n{body}\n{}",
        exited.logs
    );
    assert_exit_code(&exited, 0);
    assert!(
        exited.elapsed < Duration::from_secs(30),
        "exit within the default --shutdown-timeout: {:?}",
        exited.elapsed
    );
}

#[test]
fn the_drain_deadline_aborts_a_long_generation_and_still_exits_zero() {
    let Some(model_dir) = skip_without_model() else {
        return;
    };
    let server = single_model_server(&model_dir, &["--shutdown-timeout", "2", "--ignore-eos"]);
    let stream = server.start_stream(30_000);
    let exited = server.stop_with(libc::SIGTERM);
    let _ = stream.join();
    assert_exit_code(&exited, 0);
    assert_logged(
        &exited,
        "shutdown: drain timeout after 2 s, aborting 1 connection(s)",
    );
    assert!(
        exited.elapsed >= Duration::from_secs(2) && exited.elapsed < Duration::from_secs(10),
        "exit about 2 s after the signal: {:?}",
        exited.elapsed
    );
}

#[test]
fn sigint_stops_an_idle_server_with_exit_code_zero() {
    let Some(model_dir) = skip_without_model() else {
        return;
    };
    let exited = single_model_server(&model_dir, &[]).stop_with(libc::SIGINT);
    assert_exit_code(&exited, 0);
    assert_logged(&exited, "shutdown signal received: SIGINT");
    assert_logged(&exited, "model worker exited before process exit");
}

/// Start a disaggregated role node. Default flags unless `extra` says
/// otherwise, so the startup warmup is on.
fn role_server(
    model_dir: &Path,
    role: &str,
    secret: &TestClusterSecretFile,
    extra: &[&str],
) -> Server {
    let mut args: Vec<String> = [
        "-m",
        &path_arg(model_dir),
        "--host",
        "127.0.0.1",
        "--port",
        "0",
        "--decode-storage-backend",
        "paged",
        "--node-role",
        role,
        "--serving-bind",
        "127.0.0.1:0",
        "--cluster-secret-file",
        secret.path_arg(),
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    if role == "prefill" {
        // Nothing listens there: an idle prefill node never connects.
        args.extend(["--decode-peers".into(), UNUSED_DECODE_PEER.into()]);
    }
    args.extend(extra.iter().map(|s| s.to_string()));
    Server::spawn("mlxcel-server", &args, None)
}

fn assert_idle_role_exit(exited: &Exited) {
    assert_exit_code(exited, 0);
    assert_logged(exited, "model worker exited before process exit");
    assert!(
        exited.elapsed < Duration::from_secs(5),
        "an idle role node must exit within a few seconds: {:?}",
        exited.elapsed
    );
}

/// Every generation route of a role node answers 503 at once, a streaming
/// request before its SSE headers (#4263).
fn assert_refuses_generation(server: &Server, role: &str) {
    let chat = r#""messages":[{"role":"user","content":"hi"}],"max_tokens":4"#;
    for (path, body) in [
        ("/v1/chat/completions", format!(r#"{{"model":"m",{chat}}}"#)),
        (
            "/v1/chat/completions",
            format!(r#"{{"model":"m","stream":true,{chat}}}"#),
        ),
        ("/v1/messages", format!(r#"{{"model":"m",{chat}}}"#)),
        (
            "/v1/messages",
            format!(r#"{{"model":"m","stream":true,{chat}}}"#),
        ),
        (
            "/v1/completions",
            r#"{"model":"m","prompt":"hi","max_tokens":4}"#.into(),
        ),
        (
            "/v1/completions",
            r#"{"model":"m","prompt":"hi","max_tokens":4,"stream":true}"#.into(),
        ),
        ("/completion", r#"{"prompt":"hi","n_predict":4}"#.into()),
        (
            "/completion",
            r#"{"prompt":"hi","n_predict":4,"stream":true}"#.into(),
        ),
        ("/v1/responses", r#"{"model":"m","input":"hi"}"#.into()),
        (
            "/v1/responses",
            r#"{"model":"m","input":"hi","stream":true}"#.into(),
        ),
    ] {
        let sent = Instant::now();
        let reply = server
            .request(&format!(
                "POST {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            ))
            .expect("the HTTP listener answers");
        assert!(
            reply.starts_with("HTTP/1.1 503")
                && reply.contains(&format!("--node-role {role}"))
                && reply.contains("router"),
            "{path} {body}\n{reply}"
        );
        assert!(
            sent.elapsed() < Duration::from_secs(5),
            "{path} was not answered at once: {:?}",
            sent.elapsed()
        );
    }
}

#[test]
fn role_nodes_open_http_refuse_generation_and_stop_on_either_signal() {
    let Some(model_dir) = skip_without_model() else {
        return;
    };
    let secret = TestClusterSecretFile::new();
    for (role, signal, extra) in [
        ("prefill", libc::SIGTERM, &[][..]),
        ("decode", libc::SIGINT, &[][..]),
        ("prefill", libc::SIGINT, &["--no-warmup"][..]),
        ("decode", libc::SIGTERM, &["--no-warmup"][..]),
    ] {
        // `spawn` returns once `/health` answers 200.
        let server = role_server(&model_dir, role, &secret, extra);
        assert_refuses_generation(&server, role);
        assert_idle_role_exit(&server.stop_with(signal));
    }
}

/// A decode node whose model cannot take a handoff runs a loop of its own that
/// only rejects probes; it stops the same way.
#[test]
fn a_decode_node_with_an_unsupported_model_stops_on_sigterm() {
    let model_dir = repo_model_dir_any(&["gemma-3-1b-it-4bit"]);
    if !model_dir.exists() {
        eprintln!("Skipping test: gemma-3-1b-it-4bit not found");
        return;
    }
    let secret = TestClusterSecretFile::new();
    let server = role_server(&model_dir, "decode", &secret, &[]);
    assert_refuses_generation(&server, "decode");
    assert_idle_role_exit(&server.stop_with(libc::SIGTERM));
}

#[test]
fn a_second_signal_during_the_drain_exits_one_at_once() {
    let Some(model_dir) = skip_without_model() else {
        return;
    };
    let mut server = single_model_server(&model_dir, &["--ignore-eos"]);
    let stream = server.start_stream(30_000);
    server.signal(libc::SIGTERM);
    std::thread::sleep(Duration::from_millis(500));
    let started = Instant::now();
    server.signal(libc::SIGINT);
    let exited = server.wait_exit(started);
    let _ = stream.join();
    assert_exit_code(&exited, 1);
    assert_logged(
        &exited,
        "second shutdown signal (SIGINT); exiting without drain",
    );
    assert!(
        exited.elapsed < Duration::from_secs(2),
        "the second signal skips the 30 s drain: {:?}",
        exited.elapsed
    );
}

/// NVRTC replaces the process's SIGTERM and SIGINT handlers while it compiles,
/// and its own handler exits with code 4 (#4551). The cache directory is empty,
/// so the first request compiles however warm the host's cache is.
#[cfg(feature = "cuda")]
#[test]
fn a_signal_during_a_kernel_compile_still_drains() {
    const COMPILE_NOTICE: &[u8] = b"Compiling CUDA kernels";
    let Some(model_dir) = skip_without_model() else {
        return;
    };
    for signal in [libc::SIGTERM, libc::SIGINT] {
        let cache = tempfile::tempdir().expect("temp dir for the kernel cache");
        let mut command = Command::new(repo_binary_path("mlxcel-server"));
        command
            .arg("-m")
            .arg(&model_dir)
            .args(["--host", "127.0.0.1", "--port", "0", "--no-warmup"])
            // The drain waits for every kernel the request needs.
            .args(["--shutdown-timeout", "150"])
            .env("MLX_PTX_CACHE_DIR", cache.path())
            .env_remove("MLXCEL_QUIET_JIT");
        let server = Server::spawn_command(command, None);
        let stderr = Arc::clone(&server.stderr_so_far);
        let compiling = || {
            let text = stderr.lock().expect("stderr buffer");
            text.windows(COMPILE_NOTICE.len())
                .any(|window| window == COMPILE_NOTICE)
        };
        assert!(!compiling(), "a kernel compiled before the first request");

        let mut client = server
            .endpoint
            .as_ref()
            .expect("server announced its endpoint")
            .connect()
            .expect("connect");
        let body = r#"{"model":"m","stream":true,"max_tokens":8,"messages":[{"role":"user","content":"Hi"}]}"#;
        let head = "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nConnection: close\r\nContent-Type: application/json";
        let length = body.len();
        client
            .write_all(format!("{head}\r\nContent-Length: {length}\r\n\r\n{body}").as_bytes())
            .expect("send the request");
        let deadline = Instant::now() + Duration::from_secs(30);
        while !compiling() {
            assert!(Instant::now() < deadline, "the request compiled no kernel");
            std::thread::sleep(Duration::from_millis(1));
        }

        let reply = read_all(client);
        let exited = server.stop_with(signal);
        assert_exit_code(&exited, 0);
        let reply = reply.join().expect("reply reader");
        assert!(
            reply.contains("data: [DONE]"),
            "the request in progress must finish\n{reply}\n{}",
            exited.logs
        );
    }
}

#[test]
fn router_mode_stops_on_sigterm_with_exit_code_zero() {
    let Some(model_dir) = skip_without_model() else {
        return;
    };
    let preset_dir = tempfile::tempdir().expect("temp dir for the preset");
    let preset_path = preset_dir.path().join("models.ini");
    std::fs::write(
        &preset_path,
        format!(
            "[eager]\nmodel = {}\nload-on-startup = 1\n",
            path_arg(&model_dir)
        ),
    )
    .expect("write preset");
    let args = [
        "--models-preset".to_string(),
        path_arg(&preset_path),
        "--host".to_string(),
        "127.0.0.1".to_string(),
        "--port".to_string(),
        "0".to_string(),
        "--no-warmup".to_string(),
    ];
    let server = Server::spawn("mlxcel-server", &args, None);
    let exited = server.stop_with(libc::SIGTERM);
    assert_exit_code(&exited, 0);
    assert_logged(&exited, "shutdown signal received: SIGTERM");
    assert_logged(&exited, "router: lifecycle shutdown completed");
}

#[test]
fn mlxcel_serve_stops_on_sigterm_with_exit_code_zero() {
    let Some(model_dir) = skip_without_model() else {
        return;
    };
    let args = [
        "serve".to_string(),
        "-m".to_string(),
        path_arg(&model_dir),
        "--host".to_string(),
        "127.0.0.1".to_string(),
        "--port".to_string(),
        "0".to_string(),
        "--no-warmup".to_string(),
    ];
    let server = Server::spawn("mlxcel", &args, None);
    let exited = server.stop_with(libc::SIGTERM);
    assert_exit_code(&exited, 0);
    assert_logged(&exited, "shutdown signal received: SIGTERM");
    assert_logged(&exited, "model worker exited before process exit");
}

#[test]
fn a_unix_socket_listener_removes_its_socket_file_on_sigterm() {
    let Some(model_dir) = skip_without_model() else {
        return;
    };
    // A short path: `sun_path` is limited to about 104 bytes on macOS.
    let dir = tempfile::Builder::new()
        .prefix("mlx")
        .tempdir_in("/tmp")
        .expect("temp dir for the socket");
    let socket = dir.path().join("s.sock");
    let args = [
        "-m".to_string(),
        path_arg(&model_dir),
        "--host".to_string(),
        path_arg(&socket),
        "--no-warmup".to_string(),
    ];
    let server = Server::spawn("mlxcel-server", &args, Some(Endpoint::Unix(socket.clone())));
    assert!(socket.exists(), "the server bound its socket");
    let exited = server.stop_with(libc::SIGTERM);
    assert_exit_code(&exited, 0);
    assert!(
        std::fs::symlink_metadata(&socket).is_err(),
        "the socket file must be removed on exit\n{}",
        exited.logs
    );
}
