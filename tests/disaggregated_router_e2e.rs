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

//! Three-process disaggregated router E2E test (#126 B3b2b).
//!
//! Spawns three real `mlxcel-server` processes:
//! - A `--node-role decode` node
//! - A `--node-role prefill` node (wired to the decode node)
//! - A `--node-role router` front-end (wired to both)
//!
//! Then posts a streaming chat-completions request to the router's HTTP
//! endpoint and asserts the concatenated SSE delta content matches the
//! single-node greedy output.
//!
//! The expected text constant is left as a placeholder so the orchestrator
//! can fill it in from a reference hybrid-node run during the gate.
//!
//! Run with:
//!
//! ```text
//! cargo test --test disaggregated_router_e2e --release \
//!     --features metal,accelerate -- --ignored --nocapture
//! ```

mod common;

use std::net::TcpListener;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use common::{TestClusterSecretFile, repo_binary_path, repo_model_dir};

/// qwen3 checkpoint directory name (pool-backed Fp16, the handoff scope).
const QWEN3_DIR: &str = "qwen3-0.6b-4bit";

/// Gemma checkpoint directory name. gemma3 is a MODEL-OWNED paged family: the
/// disaggregated pool-block handoff (#125) does not support it, so a prefill
/// request for it must be rejected per-request with a clean error while the
/// prefill node keeps serving (issue #708). Used by
/// [`disaggregated_router_rejects_model_owned_family_and_keeps_serving`] as the
/// model-owned fixture (it is NOT a byte-fallback parity fixture; see
/// [`MINICPM_DIR`], which is both byte-fallback AND pool-backed). Fetch with:
/// `./target/release/mlxcel download mlx-community/gemma-3-1b-it-4bit`.
const GEMMA_DIR: &str = "gemma-3-1b-it-4bit";

/// Model alias for the model-owned rejection test (single-node baseline started
/// with `--alias <this>` so its `display_model_id()` matches the router-echoed
/// `model`).
const GEMMA_MODEL_ALIAS: &str = "gemma-completions";

/// MiniCPM-2B (llama-format export) checkpoint directory name (issue #398).
/// Two properties make it the chat-usage parity fixture:
///
/// * its Llama-style SentencePiece tokenizer has `byte_fallback = true`
///   (`<0xXX>` byte pieces in-vocab), satisfying the byte-fallback tokenizer
///   requirement of issue #398, and
/// * the llama-format export runs as a plain dense Llama model, so it is
///   pool-backed Fp16 — inside the disaggregated handoff scope (#125).
///
/// Gemma, the natural byte-fallback reference used by [`GEMMA_DIR`], cannot be
/// used here: gemma3 is a model-owned paged family and the prefill handoff
/// does not support it — the request crashes the prefill node's serving loop
/// (`PagedBlockPool::read_block_contents: layer 0 has no pool tensors`,
/// issue #708).
/// Fetch with:
/// `./target/release/mlxcel download mlx-community/MiniCPM-2B-sft-4bit-llama-format-mlx`
/// and place/symlink it at `models/minicpm-2b-4bit`.
const MINICPM_DIR: &str = "minicpm-2b-sft-4bit-llama-format-mlx";

/// One MiniCPM parity request shared by the single-node reference and the
/// router run. A `byte_fallback` case must make single node emit a character
/// that no vocabulary piece contains, which the model can only produce as
/// `<0xXX>` byte-fallback tokens; the test asserts that premise on the
/// reference output before comparing the router against it (issue #2695).
struct MiniCpmCase {
    prompt: &'static str,
    byte_fallback: bool,
}

/// `/v1/completions` cases. The "café" prompt (issue #387) yields non-ASCII
/// text, but `▁café` is one vocabulary piece, so it does not reach byte
/// fallback; it stays as a multi-byte-in-vocabulary case. The second prompt
/// yields " Шарик": the capital `Ш` has no vocabulary piece and is emitted as
/// two byte tokens (single node: 6 tokens, then `</s>`).
const MINICPM_COMPLETION_CASES: &[MiniCpmCase] = &[
    MiniCpmCase {
        prompt: "Spell the French word for coffee. It is café. Repeat it:",
        byte_fallback: false,
    },
    MiniCpmCase {
        prompt: "Repeat exactly: Шарик\nAnswer:",
        byte_fallback: true,
    },
];

/// `/v1/chat/completions` cases. The "café" turn answers "Café", a single
/// vocabulary piece followed by `</s>` (1 token): the case that exposed the
/// decode node ignoring the configured EOS (issue #2695). The "Чай" turn
/// answers "Чай", whose capital `Ч` has no vocabulary piece (4 tokens, then
/// `</s>`), so it exercises the byte-fallback count path the test is named
/// for.
const MINICPM_CHAT_CASES: &[MiniCpmCase] = &[
    MiniCpmCase {
        prompt: "Spell the French word for coffee. It is café. Repeat it:",
        byte_fallback: false,
    },
    MiniCpmCase {
        prompt: "The Russian word for tea is Чай. Repeat it:",
        byte_fallback: true,
    },
];

/// Non-stream and stream `/v1/completions` bodies for one MiniCPM prompt.
fn minicpm_completion_bodies(prompt: &str) -> (serde_json::Value, serde_json::Value) {
    let nonstream_body = serde_json::json!({
        "model": MINICPM_COMPLETIONS_MODEL_ALIAS,
        "prompt": prompt,
        "max_tokens": 16,
        "temperature": 0.0
    });
    let stream_body = serde_json::json!({
        "model": MINICPM_COMPLETIONS_MODEL_ALIAS,
        "prompt": prompt,
        "max_tokens": 16,
        "temperature": 0.0,
        "stream": true,
        "stream_options": {"include_usage": true}
    });
    (nonstream_body, stream_body)
}

/// Non-stream and stream `/v1/chat/completions` bodies for one MiniCPM user
/// turn.
fn minicpm_chat_bodies(prompt: &str) -> (serde_json::Value, serde_json::Value) {
    let messages = serde_json::json!([{"role": "user", "content": prompt}]);
    let nonstream_body = serde_json::json!({
        "model": MINICPM_CHAT_MODEL_ALIAS,
        "messages": messages,
        "max_tokens": 16,
        "temperature": 0.0
    });
    let stream_body = serde_json::json!({
        "model": MINICPM_CHAT_MODEL_ALIAS,
        "messages": messages,
        "max_tokens": 16,
        "temperature": 0.0,
        "stream": true,
        "stream_options": {"include_usage": true}
    });
    (nonstream_body, stream_body)
}

/// Every character some non-byte vocabulary piece of the checkpoint's
/// `tokenizer.json` contains (the SentencePiece `▁` space marker removed). A
/// character outside this set can only be generated as `<0xXX>` byte pieces.
fn minicpm_vocab_chars(model_dir: &std::path::Path) -> std::collections::HashSet<char> {
    let path = model_dir.join("tokenizer.json");
    let raw =
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let tokenizer: serde_json::Value =
        serde_json::from_str(&raw).unwrap_or_else(|e| panic!("parse {}: {e}", path.display()));
    let vocab = tokenizer["model"]["vocab"]
        .as_object()
        .unwrap_or_else(|| panic!("{} has no model.vocab object", path.display()));
    assert_eq!(
        tokenizer["model"]["byte_fallback"],
        serde_json::json!(true),
        "{} must be a byte-fallback tokenizer",
        path.display()
    );
    let is_byte_piece =
        |piece: &str| piece.len() == 6 && piece.starts_with("<0x") && piece.ends_with('>');
    vocab
        .keys()
        .filter(|piece| !is_byte_piece(piece))
        .flat_map(|piece| piece.chars())
        .filter(|&c| c != '\u{2581}')
        .collect()
}

/// Assert the reference output of a byte-fallback case contains a character
/// the vocabulary cannot emit as a piece, so single node generated it as
/// `<0xXX>` byte tokens and the count parity below covers byte fallback.
fn assert_emits_byte_fallback(
    vocab_chars: &std::collections::HashSet<char>,
    prompt: &str,
    text: &str,
) {
    let byte_fallback: Vec<char> = text
        .chars()
        .filter(|c| !c.is_whitespace() && !vocab_chars.contains(c))
        .collect();
    assert!(
        !byte_fallback.is_empty(),
        "single-node MiniCPM output {text:?} for {prompt:?} contains no character \
         outside the vocabulary, so it was generated without byte-fallback tokens. \
         Adjust the case so the output needs `<0xXX>` byte pieces."
    );
    eprintln!("byte-fallback characters in {text:?}: {byte_fallback:?}");
}

/// Model alias for the MiniCPM byte-fallback CHAT usage parity test (issue
/// #398). A distinct alias from [`GEMMA_MODEL_ALIAS`] keeps the
/// completions-path and chat-path fixtures independent even though each test
/// spawns its own isolated set of processes.
const MINICPM_CHAT_MODEL_ALIAS: &str = "minicpm-chat";

/// Model alias for the MiniCPM byte-fallback COMPLETIONS parity test (issues
/// #387 / #708). Distinct from [`MINICPM_CHAT_MODEL_ALIAS`] so the
/// completions-path and chat-path fixtures stay independent.
const MINICPM_COMPLETIONS_MODEL_ALIAS: &str = "minicpm-completions";

/// Expected concatenated SSE content from the router for the test prompt.
///
/// This is the single-node greedy reference: a hybrid `mlxcel-server` answers
/// the same "What is 2 + 2?" chat request (temperature 0, enable_thinking
/// false) with exactly this content, stopping on EOS. The disaggregated router
/// path (router tokenizes -> prefill -> decode -> SSE) must reproduce it
/// byte-for-byte. Update if the model changes.
const EXPECTED_ROUTER_TEXT: &str = "2 + 2 = 4.";

/// Kills its child process on drop so a panicking assertion never leaks a
/// spawned `mlxcel-server` process.
struct ChildGuard(Child);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// Send SIGTERM and wait for the exit: the status and the time it took.
#[cfg(unix)]
async fn terminate(mut node: ChildGuard) -> (std::process::ExitStatus, Duration) {
    let pid = libc::pid_t::try_from(node.0.id()).expect("pid fits");
    let started = Instant::now();
    // SAFETY: `kill` has no memory-safety preconditions; the pid is our own
    // live child.
    assert_eq!(unsafe { libc::kill(pid, libc::SIGTERM) }, 0);
    while started.elapsed() < Duration::from_secs(60) {
        if let Some(status) = node.0.try_wait().expect("poll the node") {
            return (status, started.elapsed());
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("the node did not exit within 60 s of SIGTERM");
}

/// Reserve `n` distinct ephemeral localhost ports atomically, then release
/// them. A small TOCTOU window remains before the child processes rebind.
fn reserve_ports(n: usize) -> Vec<u16> {
    let listeners: Vec<TcpListener> = (0..n)
        .map(|_| TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port"))
        .collect();
    listeners
        .iter()
        .map(|l| l.local_addr().expect("local addr").port())
        .collect()
    // Listeners drop here, freeing the ports.
}

/// Spawn an `mlxcel-server` process with the given arguments.
fn spawn_role_server(args: &[&str]) -> ChildGuard {
    ChildGuard(
        Command::new(repo_binary_path("mlxcel-server"))
            .args(args)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn mlxcel-server"),
    )
}

/// One test's disaggregated cluster: every `--node-role prefill|decode|router`
/// process it spawns gets the same fresh cluster secret, because each role
/// refuses to start without one (#2655). Hybrid reference servers keep using
/// [`spawn_role_server`] directly; they read no secret.
struct ClusterRoles {
    secret: TestClusterSecretFile,
}

impl ClusterRoles {
    fn new() -> Self {
        Self {
            secret: TestClusterSecretFile::new(),
        }
    }

    /// Spawn a role process with `args` plus this cluster's secret file.
    fn spawn(&self, args: &[&str]) -> ChildGuard {
        let mut full: Vec<&str> = args.to_vec();
        full.extend(["--cluster-secret-file", self.secret.path_arg()]);
        spawn_role_server(&full)
    }
}

/// Poll-connect `addr` until it accepts a TCP connection or the deadline passes.
async fn wait_for_tcp(addr: &str, deadline: Instant) -> bool {
    while Instant::now() < deadline {
        if tokio::net::TcpStream::connect(addr).await.is_ok() {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    false
}

/// Poll the router's `GET /router/stats` until every registered peer reports
/// `online` or the deadline passes. The router's health monitor probes its
/// peers once at startup and then every 3 s, so a peer still loading its model
/// then is marked down until a later probe finds it. The router re-probes a
/// prefill node marked down before refusing a request (#2763), so this wait is
/// no longer needed to avoid a 503; the tests keep it so a peer that is not
/// listening yet fails here, with a clear message, rather than in a request.
async fn wait_for_router_peers_online(http_port: &str, deadline: Instant) -> bool {
    let client = mlxcel::http_tls::client();
    let url = format!("http://127.0.0.1:{http_port}/router/stats");
    while Instant::now() < deadline {
        // Bound each request so a hung connection cannot outlast the deadline.
        let per_request = deadline
            .saturating_duration_since(Instant::now())
            .min(Duration::from_secs(5));
        if let Ok(resp) = client.get(&url).timeout(per_request).send().await
            && let Ok(stats) = resp.json::<serde_json::Value>().await
            && let Some(nodes) = stats["nodes"].as_array()
            && !nodes.is_empty()
            && nodes.iter().all(|n| n["status"] == "online")
        {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(300)).await;
    }
    false
}

/// Poll the router's `/health` HTTP endpoint until it returns 200 or the
/// deadline passes.
async fn wait_for_http_health(url: &str, deadline: Instant) -> bool {
    let client = mlxcel::http_tls::client();
    while Instant::now() < deadline {
        if let Ok(resp) = client.get(url).send().await
            && resp.status().is_success()
        {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(300)).await;
    }
    false
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "spawns three real mlxcel-server processes loading qwen3-0.6b-4bit; run with --ignored"]
async fn disaggregated_router_streams_correct_output() {
    let model_dir = repo_model_dir(QWEN3_DIR);
    if !model_dir.exists() {
        eprintln!(
            "Skipping {QWEN3_DIR}: model directory not found at {}.\n\
             Fetch with: ./target/release/mlxcel download mlx-community/Qwen3-0.6B-4bit",
            model_dir.display()
        );
        return;
    }
    let binary = repo_binary_path("mlxcel-server");
    if !binary.exists() {
        eprintln!(
            "Skipping: mlxcel-server binary not found at {}.\n\
             Build with: cargo build --release --bin mlxcel-server --features metal,accelerate",
            binary.display()
        );
        return;
    }

    let ports = reserve_ports(6);
    let prefill_http = ports[0].to_string();
    let decode_http = ports[1].to_string();
    let router_http = ports[2].to_string();
    let prefill_serving_addr = format!("127.0.0.1:{}", ports[3]);
    let decode_serving_addr = format!("127.0.0.1:{}", ports[4]);
    let router_serving_addr = format!("127.0.0.1:{}", ports[5]);
    let model_arg = model_dir.to_string_lossy().to_string();
    let roles = ClusterRoles::new();

    // Spawn decode first so it is ready before prefill starts handing off.
    let decode = roles.spawn(&[
        "-m",
        &model_arg,
        "--host",
        "127.0.0.1",
        "--port",
        &decode_http,
        "--parallel",
        "2",
        "--max-batch-size",
        "2",
        "--decode-storage-backend",
        "paged",
        "--node-role",
        "decode",
        "--serving-bind",
        &decode_serving_addr,
        "--no-warmup",
    ]);
    let prefill = roles.spawn(&[
        "-m",
        &model_arg,
        "--host",
        "127.0.0.1",
        "--port",
        &prefill_http,
        "--parallel",
        "2",
        "--max-batch-size",
        "2",
        "--decode-storage-backend",
        "paged",
        "--node-role",
        "prefill",
        "--serving-bind",
        &prefill_serving_addr,
        "--decode-peers",
        &decode_serving_addr,
        "--no-warmup",
    ]);
    // The router needs a model path for the tokenizer and chat template but
    // does NOT load weights; --no-warmup is still needed so it does not try
    // to warm up a model.
    let router = roles.spawn(&[
        "-m",
        &model_arg,
        "--host",
        "127.0.0.1",
        "--port",
        &router_http,
        "--node-role",
        "router",
        "--serving-bind",
        &router_serving_addr,
        "--prefill-peers",
        &prefill_serving_addr,
        "--decode-peers",
        &decode_serving_addr,
        "--no-warmup",
    ]);

    // Wait for all three processes to be ready. The prefill and decode nodes
    // expose their role transports on the serving TCP ports; the router
    // exposes an HTTP /health endpoint.
    let deadline = Instant::now() + Duration::from_secs(240);
    assert!(
        wait_for_tcp(&decode_serving_addr, deadline).await,
        "decode node serving transport never came up at {decode_serving_addr}"
    );
    assert!(
        wait_for_tcp(&prefill_serving_addr, deadline).await,
        "prefill node serving transport never came up at {prefill_serving_addr}"
    );
    let health_url = format!("http://127.0.0.1:{router_http}/health");
    assert!(
        wait_for_http_health(&health_url, deadline).await,
        "router HTTP /health never returned 200 at {health_url}"
    );
    assert!(
        wait_for_router_peers_online(&router_http, deadline).await,
        "the router never saw every peer online"
    );

    // POST a streaming chat-completions request to the router.
    let client = mlxcel::http_tls::client();
    let chat_url = format!("http://127.0.0.1:{router_http}/v1/chat/completions");
    let response = client
        .post(&chat_url)
        .json(&serde_json::json!({
            "model": "qwen3",
            "messages": [{"role": "user", "content": "What is 2 + 2?"}],
            "stream": true,
            "temperature": 0.0,
            "max_tokens": 16,
            "chat_template_kwargs": {"enable_thinking": false}
        }))
        .send()
        .await
        .expect("POST /v1/chat/completions");
    assert!(
        response.status().is_success(),
        "router returned HTTP {}: expected 200",
        response.status()
    );

    // Read the SSE body and concatenate delta content across chunks.
    let body = response.text().await.expect("read SSE body");
    let mut content = String::new();
    for line in body.lines() {
        let line = line.trim();
        if let Some(data) = line.strip_prefix("data: ") {
            if data == "[DONE]" {
                continue;
            }
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(data)
                && let Some(text) = v
                    .get("choices")
                    .and_then(|c| c.get(0))
                    .and_then(|c| c.get("delta"))
                    .and_then(|d| d.get("content"))
                    .and_then(|t| t.as_str())
            {
                content.push_str(text);
            }
        }
    }

    eprintln!("router SSE content: {content:?}");
    assert!(
        !content.is_empty(),
        "router returned an empty SSE content stream"
    );
    assert_eq!(
        content, EXPECTED_ROUTER_TEXT,
        "router SSE content does not match the expected single-node output\n\
         expected: {EXPECTED_ROUTER_TEXT:?}\n     got: {content:?}"
    );

    // All three then stop cleanly on SIGTERM (#4263).
    #[cfg(unix)]
    for (name, node) in [("router", router), ("prefill", prefill), ("decode", decode)] {
        let (status, _) = terminate(node).await;
        assert_eq!(status.code(), Some(0), "{name} exit status: {status}");
    }
    eprintln!("OK: three-process disaggregated router reproduced the expected output via SSE.");
}

/// Parse an SSE body into concatenated `(content, reasoning_content)` deltas.
fn parse_sse_deltas(body: &str) -> (String, String) {
    let mut content = String::new();
    let mut reasoning = String::new();
    for line in body.lines() {
        let line = line.trim();
        if let Some(data) = line.strip_prefix("data: ") {
            if data == "[DONE]" {
                continue;
            }
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(data) {
                let delta = v
                    .get("choices")
                    .and_then(|c| c.get(0))
                    .and_then(|c| c.get("delta"));
                if let Some(text) = delta
                    .and_then(|d| d.get("content"))
                    .and_then(|t| t.as_str())
                {
                    content.push_str(text);
                }
                if let Some(text) = delta
                    .and_then(|d| d.get("reasoning_content"))
                    .and_then(|t| t.as_str())
                {
                    reasoning.push_str(text);
                }
            }
        }
    }
    (content, reasoning)
}

/// The `delta.reasoning_only` of an SSE body's finish chunk (the chunk that
/// carries `finish_reason`), `Null` when the field is absent (#2729).
fn sse_finish_reasoning_only(body: &str) -> serde_json::Value {
    body.lines()
        .filter_map(|line| line.trim().strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .filter_map(|data| serde_json::from_str::<serde_json::Value>(data).ok())
        .find(|v| v["choices"][0]["finish_reason"].is_string())
        .map(|v| v["choices"][0]["delta"]["reasoning_only"].clone())
        .unwrap_or(serde_json::Value::Null)
}

/// The token budget of the thinking test's long turn (#2729): enough for
/// qwen3-0.6b to close its thinking block and answer "What is 2 + 2?".
const LONG_MAX_TOKENS: u64 = 1024;

/// POST a chat body to the server on `http_port` and return the response text
/// (an SSE body for a streamed request).
async fn post_chat_text(
    client: &reqwest::Client,
    http_port: &str,
    body: &serde_json::Value,
) -> String {
    let response = client
        .post(format!("http://127.0.0.1:{http_port}/v1/chat/completions"))
        .json(body)
        .send()
        .await
        .unwrap_or_else(|e| panic!("POST to port {http_port}: {e}"));
    assert!(
        response.status().is_success(),
        "port {http_port} returned {}",
        response.status()
    );
    response
        .text()
        .await
        .unwrap_or_else(|e| panic!("read body from port {http_port}: {e}"))
}

/// [`post_chat_text`] for a non-stream body, parsed as JSON.
async fn post_chat_json(
    client: &reqwest::Client,
    http_port: &str,
    body: &serde_json::Value,
) -> serde_json::Value {
    let text = post_chat_text(client, http_port, body).await;
    serde_json::from_str(&text)
        .unwrap_or_else(|e| panic!("parse JSON from port {http_port}: {e}: {text}"))
}

/// Issue #198: a THINKING-ENABLED request through the disaggregated router
/// must produce the same `content` / `reasoning_content` split as the
/// single-node chat route, with no structural markers (`<think>`) leaking
/// into either field.
///
/// Runs the single-node hybrid reference first (then kills it), so at most
/// two model-loaded processes are resident at once alongside the router.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "spawns four real mlxcel-server processes loading qwen3-0.6b-4bit; run with --ignored"]
async fn disaggregated_router_filters_thinking_output() {
    let model_dir = repo_model_dir(QWEN3_DIR);
    if !model_dir.exists() {
        eprintln!("Skipping {QWEN3_DIR}: model directory not found");
        return;
    }
    let binary = repo_binary_path("mlxcel-server");
    if !binary.exists() {
        eprintln!("Skipping: mlxcel-server binary not found");
        return;
    }
    let model_arg = model_dir.to_string_lossy().to_string();
    let roles = ClusterRoles::new();
    let request_body = serde_json::json!({
        "model": "qwen3",
        "messages": [{"role": "user", "content": "What is 2 + 2?"}],
        "stream": true,
        "temperature": 0.0,
        "max_tokens": 32,
        "chat_template_kwargs": {"enable_thinking": true}
    });
    // The same turn without streaming (#2715): the router's non-stream reply
    // must carry single node's non-stream `content` and `reasoning_content`.
    let mut nonstream_body = request_body.clone();
    nonstream_body["stream"] = serde_json::json!(false);
    // #2729: the same turn with room to close the thinking block, so both
    // `content` and `reasoning_content` are non-empty and the reasoning /
    // answer split is compared between two real processes.
    let mut long_body = request_body.clone();
    long_body["max_tokens"] = serde_json::json!(LONG_MAX_TOKENS);
    let mut long_nonstream_body = long_body.clone();
    long_nonstream_body["stream"] = serde_json::json!(false);
    let client = mlxcel::http_tls::client();

    // ---- Single-node hybrid reference ----
    let (ref_body, ref_nonstream, ref_long_body, ref_long_nonstream) = {
        let ports = reserve_ports(1);
        let hybrid_http = ports[0].to_string();
        let _hybrid = spawn_role_server(&[
            "-m",
            &model_arg,
            "--host",
            "127.0.0.1",
            "--port",
            &hybrid_http,
            "--no-warmup",
        ]);
        let deadline = Instant::now() + Duration::from_secs(240);
        let health_url = format!("http://127.0.0.1:{hybrid_http}/health");
        assert!(
            wait_for_http_health(&health_url, deadline).await,
            "hybrid reference server never became healthy at {health_url}"
        );
        let response = client
            .post(format!(
                "http://127.0.0.1:{hybrid_http}/v1/chat/completions"
            ))
            .json(&request_body)
            .send()
            .await
            .expect("POST to hybrid reference");
        assert!(response.status().is_success(), "hybrid returned an error");
        let body = response.text().await.expect("read hybrid SSE body");
        let ns_response = client
            .post(format!(
                "http://127.0.0.1:{hybrid_http}/v1/chat/completions"
            ))
            .json(&nonstream_body)
            .send()
            .await
            .expect("POST non-stream to hybrid reference");
        assert!(
            ns_response.status().is_success(),
            "hybrid non-stream returned an error"
        );
        let ns_json = ns_response
            .json::<serde_json::Value>()
            .await
            .expect("parse hybrid non-stream JSON");
        let long_sse = post_chat_text(&client, &hybrid_http, &long_body).await;
        let long_ns_json = post_chat_json(&client, &hybrid_http, &long_nonstream_body).await;
        (body, ns_json, long_sse, long_ns_json)
        // _hybrid drops here, killing the reference server.
    };
    let (ref_content, ref_reasoning) = parse_sse_deltas(&ref_body);
    eprintln!(
        "hybrid reference: content={ref_content:?} reasoning ({} chars)",
        ref_reasoning.len()
    );
    assert!(
        !ref_reasoning.is_empty(),
        "thinking-enabled hybrid reference produced no reasoning_content; \
         the parity comparison would be vacuous"
    );
    let ref_ns_message = &ref_nonstream["choices"][0]["message"];
    eprintln!("hybrid non-stream reference message: {ref_ns_message}");
    assert!(
        ref_ns_message["reasoning_content"]
            .as_str()
            .is_some_and(|r| !r.is_empty()),
        "thinking-enabled hybrid non-stream reference produced no reasoning_content; \
         the non-stream parity comparison would be vacuous"
    );
    // #2729: the 32-token turn is expected to end mid-thought, so single node
    // marks both the non-stream message and the stream finish chunk
    // `reasoning_only: true`. If a model or template change closes thinking
    // within 32 tokens, the router-equals-reference checks would be vacuous.
    assert_eq!(
        ref_ns_message["reasoning_only"],
        serde_json::Value::Bool(true),
        "single-node 32-token non-stream reply is not reasoning_only; the turn is expected to \
         end mid-thought, so the reasoning_only parity check would be vacuous"
    );
    assert_eq!(
        sse_finish_reasoning_only(&ref_body),
        serde_json::Value::Bool(true),
        "single-node 32-token stream finish chunk is not reasoning_only; the turn is expected to \
         end mid-thought, so the reasoning_only parity check would be vacuous"
    );
    // #2729: the long turn must have closed its thinking block on single node,
    // or the reasoning / answer comparison below would be vacuous.
    let ref_long_message = &ref_long_nonstream["choices"][0]["message"];
    eprintln!("hybrid long non-stream reference message: {ref_long_message}");
    let ref_long_deltas = parse_sse_deltas(&ref_long_body);
    for (label, content, reasoning) in [
        (
            "non-stream",
            ref_long_message["content"].as_str().unwrap_or_default(),
            ref_long_message["reasoning_content"]
                .as_str()
                .unwrap_or_default(),
        ),
        (
            "stream",
            ref_long_deltas.0.as_str(),
            ref_long_deltas.1.as_str(),
        ),
    ] {
        assert!(
            !content.is_empty() && !reasoning.is_empty(),
            "the {LONG_MAX_TOKENS}-token {label} reference must carry both content and \
             reasoning_content (content {content:?}, reasoning {} chars); if the model did \
             not finish thinking, raise LONG_MAX_TOKENS",
            reasoning.len()
        );
    }

    // ---- Three-process disaggregated router run ----
    let ports = reserve_ports(6);
    let prefill_http = ports[0].to_string();
    let decode_http = ports[1].to_string();
    let router_http = ports[2].to_string();
    let prefill_serving_addr = format!("127.0.0.1:{}", ports[3]);
    let decode_serving_addr = format!("127.0.0.1:{}", ports[4]);
    let router_serving_addr = format!("127.0.0.1:{}", ports[5]);

    let _decode = roles.spawn(&[
        "-m",
        &model_arg,
        "--host",
        "127.0.0.1",
        "--port",
        &decode_http,
        "--parallel",
        "2",
        "--max-batch-size",
        "2",
        "--decode-storage-backend",
        "paged",
        "--node-role",
        "decode",
        "--serving-bind",
        &decode_serving_addr,
        "--no-warmup",
    ]);
    let _prefill = roles.spawn(&[
        "-m",
        &model_arg,
        "--host",
        "127.0.0.1",
        "--port",
        &prefill_http,
        "--parallel",
        "2",
        "--max-batch-size",
        "2",
        "--decode-storage-backend",
        "paged",
        "--node-role",
        "prefill",
        "--serving-bind",
        &prefill_serving_addr,
        "--decode-peers",
        &decode_serving_addr,
        "--no-warmup",
    ]);
    let _router = roles.spawn(&[
        "-m",
        &model_arg,
        "--host",
        "127.0.0.1",
        "--port",
        &router_http,
        "--node-role",
        "router",
        "--serving-bind",
        &router_serving_addr,
        "--prefill-peers",
        &prefill_serving_addr,
        "--decode-peers",
        &decode_serving_addr,
        "--no-warmup",
    ]);

    let deadline = Instant::now() + Duration::from_secs(240);
    assert!(
        wait_for_tcp(&decode_serving_addr, deadline).await,
        "decode node serving transport never came up"
    );
    assert!(
        wait_for_tcp(&prefill_serving_addr, deadline).await,
        "prefill node serving transport never came up"
    );
    let health_url = format!("http://127.0.0.1:{router_http}/health");
    assert!(
        wait_for_http_health(&health_url, deadline).await,
        "router HTTP /health never returned 200"
    );
    assert!(
        wait_for_router_peers_online(&router_http, deadline).await,
        "the router never saw every peer online"
    );

    let response = client
        .post(format!(
            "http://127.0.0.1:{router_http}/v1/chat/completions"
        ))
        .json(&request_body)
        .send()
        .await
        .expect("POST to router");
    assert!(response.status().is_success(), "router returned an error");
    let body = response.text().await.expect("read router SSE body");
    let (content, reasoning) = parse_sse_deltas(&body);
    eprintln!(
        "router: content={content:?} reasoning ({} chars)",
        reasoning.len()
    );

    assert!(
        !content.contains("<think>") && !content.contains("</think>"),
        "thinking markers leaked into router content: {content:?}"
    );
    assert!(
        !reasoning.contains("<think>") && !reasoning.contains("</think>"),
        "thinking markers leaked into router reasoning_content"
    );
    assert_eq!(
        reasoning, ref_reasoning,
        "router reasoning_content does not match the single-node chat route"
    );
    assert_eq!(
        content, ref_content,
        "router content does not match the single-node chat route"
    );
    // #2729: the finish chunk's `reasoning_only` matches single node's.
    assert_eq!(
        sse_finish_reasoning_only(&body),
        sse_finish_reasoning_only(&ref_body),
        "router stream finish chunk reasoning_only does not match the single-node chat route"
    );

    // Non-stream parity (#2715): the router shapes the reply with the same
    // helper as single node, so both fields match byte for byte.
    let ns_response = client
        .post(format!(
            "http://127.0.0.1:{router_http}/v1/chat/completions"
        ))
        .json(&nonstream_body)
        .send()
        .await
        .expect("POST non-stream to router");
    assert!(
        ns_response.status().is_success(),
        "router non-stream returned an error"
    );
    let router_ns = ns_response
        .json::<serde_json::Value>()
        .await
        .expect("parse router non-stream JSON");
    let router_ns_message = &router_ns["choices"][0]["message"];
    eprintln!("router non-stream message: {router_ns_message}");
    assert_eq!(
        router_ns_message["content"], ref_ns_message["content"],
        "router non-stream content does not match the single-node chat route"
    );
    assert_eq!(
        router_ns_message["reasoning_content"], ref_ns_message["reasoning_content"],
        "router non-stream reasoning_content does not match the single-node chat route"
    );
    // #2729: the 32-token turn never closes `</think>`, so single node marks
    // it `reasoning_only: true`; the router must carry the same flag.
    assert_eq!(
        router_ns_message["reasoning_only"], ref_ns_message["reasoning_only"],
        "router non-stream reasoning_only does not match the single-node chat route"
    );

    // #2729: the long turn's reasoning / answer split, non-stream and stream.
    let router_long_ns = post_chat_json(&client, &router_http, &long_nonstream_body).await;
    let router_long_message = &router_long_ns["choices"][0]["message"];
    eprintln!("router long non-stream message: {router_long_message}");
    assert_eq!(
        router_long_message["content"], ref_long_message["content"],
        "router {LONG_MAX_TOKENS}-token non-stream content does not match the single-node chat route"
    );
    assert_eq!(
        router_long_message["reasoning_content"], ref_long_message["reasoning_content"],
        "router {LONG_MAX_TOKENS}-token non-stream reasoning_content does not match the \
         single-node chat route"
    );
    let router_long_body = post_chat_text(&client, &router_http, &long_body).await;
    assert_eq!(
        parse_sse_deltas(&router_long_body),
        ref_long_deltas,
        "router {LONG_MAX_TOKENS}-token streamed (content, reasoning_content) does not match \
         the single-node chat route"
    );
    eprintln!("OK: router thinking-enabled output matches the single-node split.");
}

// ── /v1/completions parity (issue #200) ──────────────────────────────────

/// Model alias used for the completion-parity test. The single-node baseline
/// is started with `--alias <this>`, so its `display_model_id()` equals the
/// `model` string the router echoes back from the request body. With the model
/// field aligned, the only inherently volatile fields left are `id` and
/// `created`, which the comparison normalizes.
const COMPLETION_MODEL_ALIAS: &str = "qwen3-completions";

/// Normalize the volatile `id` and `created` fields of a completion body (or
/// chunk) so two independent runs can be compared for byte-identical structure.
fn normalize_completion(mut v: serde_json::Value) -> serde_json::Value {
    if let Some(obj) = v.as_object_mut() {
        if obj.contains_key("id") {
            obj.insert("id".to_string(), serde_json::json!("<id>"));
        }
        if obj.contains_key("created") {
            obj.insert("created".to_string(), serde_json::json!(0));
        }
    }
    v
}

/// Parse an SSE completion stream into the ordered list of normalized chunk
/// objects. The `[DONE]` sentinel is dropped; keepalive comment lines (which do
/// not start with `data: `) are ignored.
fn parse_completion_chunks(body: &str) -> Vec<serde_json::Value> {
    let mut chunks = Vec::new();
    for line in body.lines() {
        let line = line.trim();
        if let Some(data) = line.strip_prefix("data: ") {
            if data == "[DONE]" {
                continue;
            }
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(data) {
                chunks.push(normalize_completion(v));
            }
        }
    }
    chunks
}

/// The shared chunk parser intentionally drops [DONE]. For a single
/// completion also check the terminal event and reject data after it.
fn checked_completion_chunks(body: &str) -> Vec<serde_json::Value> {
    let mut done = false;
    let mut chunks = Vec::new();
    for data in body
        .lines()
        .filter_map(|line| line.trim().strip_prefix("data:"))
    {
        assert!(!done, "data after [DONE]");
        if data.trim() == "[DONE]" {
            done = true;
        } else {
            chunks.push(normalize_completion(
                serde_json::from_str(data).expect("valid SSE JSON"),
            ));
        }
    }
    assert!(done, "missing [DONE]");
    chunks
}

async fn completion_cluster(
    roles: &ClusterRoles,
    model_arg: &str,
    decode_model: &str,
) -> ([ChildGuard; 3], String, String) {
    completion_cluster_with_router_ip(roles, model_arg, decode_model, "127.0.0.1").await
}

/// [`completion_cluster`] with the IP of the router's `--serving-bind`.
async fn completion_cluster_with_router_ip(
    roles: &ClusterRoles,
    model_arg: &str,
    decode_model: &str,
    router_ip: &str,
) -> ([ChildGuard; 3], String, String) {
    let ports = reserve_ports(6);
    let prefill_http = ports[0].to_string();
    let decode_http = ports[1].to_string();
    let router_http = ports[2].to_string();
    let prefill_serving_addr = format!("127.0.0.1:{}", ports[3]);
    let decode_serving_addr = format!("127.0.0.1:{}", ports[4]);
    let router_serving_addr = format!("{router_ip}:{}", ports[5]);

    let _decode = spawn_decode(roles, decode_model, &decode_http, &decode_serving_addr);
    let _prefill = spawn_prefill(
        roles,
        model_arg,
        &prefill_http,
        &prefill_serving_addr,
        &decode_serving_addr,
    );
    let _router = roles.spawn(&[
        "-m",
        model_arg,
        "--host",
        "127.0.0.1",
        "--port",
        &router_http,
        "--node-role",
        "router",
        "--serving-bind",
        &router_serving_addr,
        "--prefill-peers",
        &prefill_serving_addr,
        "--decode-peers",
        &decode_serving_addr,
        "--no-warmup",
    ]);

    let deadline = Instant::now() + Duration::from_secs(240);
    assert!(
        wait_for_tcp(&decode_serving_addr, deadline).await,
        "decode node serving transport never came up"
    );
    assert!(
        wait_for_tcp(&prefill_serving_addr, deadline).await,
        "prefill node serving transport never came up"
    );
    let health_url = format!("http://127.0.0.1:{router_http}/health");
    assert!(
        wait_for_http_health(&health_url, deadline).await,
        "router HTTP /health never returned 200"
    );
    assert!(
        wait_for_router_peers_online(&router_http, deadline).await,
        "the router never saw every peer online"
    );
    let router_completions_url = format!("http://127.0.0.1:{router_http}/v1/completions");

    (
        [_router, _prefill, _decode],
        router_completions_url,
        router_http,
    )
}

/// A router bound to every interface gets the first token from the prefill node
/// and the continuation from the decode node (#4427). Without the return address
/// the prefill node resolves, the request ends in the handoff timeout.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "spawns three real mlxcel-server processes loading qwen3-0.6b-4bit; run with --ignored"]
async fn disaggregated_router_bound_to_every_interface_completes_requests() {
    let model_dir = repo_model_dir(QWEN3_DIR);
    if !model_dir.exists() {
        eprintln!("Skipping {QWEN3_DIR}: model directory not found");
        return;
    }
    let model_arg = model_dir.to_string_lossy().to_string();
    let client = mlxcel::http_tls::client();
    let mut texts = Vec::new();
    for router_ip in ["127.0.0.1", "0.0.0.0"] {
        let roles = ClusterRoles::new();
        let (_nodes, url, _) =
            completion_cluster_with_router_ip(&roles, &model_arg, &model_arg, router_ip).await;
        let prompt = "The capital of France is";
        let answer = tokio::time::timeout(
            Duration::from_secs(60),
            post_completion(&client, &url, COMPLETION_MODEL_ALIAS, prompt),
        );
        let (status, text) = answer.await.expect("an answer before the handoff timeout");
        assert!(status.is_success(), "{router_ip}: {status} {text}");
        assert!(text.contains("Paris"), "{router_ip}: {text:?}");
        texts.push(text);
    }
    assert_eq!(texts[0], texts[1]);
}

// A different stop policy is incompatible even with identical weights and
// pool geometry. Keep the original checkpoint untouched and share its shards.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "spawns real Qwen3 roles with different generation configs"]
async fn disaggregated_router_rejects_incompatible_decode() {
    let model = repo_model_dir(QWEN3_DIR);
    if !model.exists() {
        eprintln!("Skipping {QWEN3_DIR}: model directory not found");
        return;
    }
    let model = model.canonicalize().unwrap();
    let other = tempfile::tempdir().unwrap();
    for entry in std::fs::read_dir(&model).unwrap() {
        let file = entry.unwrap();
        if file.path().is_file() && file.file_name() != "generation_config.json" {
            std::os::unix::fs::symlink(file.path(), other.path().join(file.file_name())).unwrap();
        }
    }
    std::fs::write(
        other.path().join("generation_config.json"),
        r#"{"eos_token_id":42}"#,
    )
    .unwrap();
    let roles = ClusterRoles::new();
    let (_children, url, _) = completion_cluster(
        &roles,
        model.to_str().unwrap(),
        other.path().to_str().unwrap(),
    )
    .await;
    let client = mlxcel::http_tls::client();
    let prompt = "The capital of France is";
    let (status, error) = post_completion(&client, &url, COMPLETION_MODEL_ALIAS, prompt).await;
    assert_eq!(
        status,
        reqwest::StatusCode::INTERNAL_SERVER_ERROR,
        "{error}"
    );
    assert!(
        error.contains("incompatible native model/layout"),
        "{error}"
    );
    let mut body = serde_json::json!({
        "model": COMPLETION_MODEL_ALIAS, "prompt": prompt, "max_tokens": 8,
        "temperature": 0.0, "stream": true, "stream_options": {"include_usage": true}
    });
    let chunks = completion_usage_stream(&client, &url, &body).await;
    assert_eq!(chunks.len(), 2, "{chunks:?}");
    let first = &chunks[0]["choices"][0]["text"];
    assert!(first.as_str().is_some_and(|s| !s.is_empty()));
    assert_eq!(chunks[1]["choices"][0]["finish_reason"], "error");
    assert!(chunks.iter().all(|c| c["usage"].is_null()));

    // A one-token request completes on P without a transfer. Neither a
    // silent local replay nor a dead prefill loop should pass this pair.
    body["max_tokens"] = 1.into();
    let local = completion_usage_stream(&client, &url, &body).await;
    assert_eq!(local.len(), 3, "{local:?}");
    assert_eq!(&local[0]["choices"][0]["text"], first);
    assert_eq!(local[1]["choices"][0]["finish_reason"], "length");
    assert_eq!(local[2]["usage"]["completion_tokens"], 1);
    eprintln!(
        "incompatible D: HTTP {status}, one SSE piece then error, local follow-up counted once"
    );
}

/// Issue #200: `POST /v1/completions` through the disaggregated router must
/// return output byte-identical to single-node `/v1/completions` for the same
/// prompt and sampling, in both the non-streaming (single JSON) and streaming
/// (SSE) shapes.
///
/// The single-node baseline runs first (started with `--alias` so its model id
/// matches the router's echoed `model`), is captured, then killed before the
/// three-process router stack starts, so at most three model-loaded processes
/// are resident at once. The comparison normalizes only the inherently volatile
/// `id` / `created` fields; everything else (object, model, system_fingerprint,
/// choices[index, text, finish_reason, logprobs], usage[...], the per-chunk
/// stream shapes, and the `[DONE]` sentinel) must match exactly.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "spawns real mlxcel-server processes loading qwen3-0.6b-4bit; run with --ignored"]
async fn disaggregated_router_completions_match_single_node() {
    let model_dir = repo_model_dir(QWEN3_DIR);
    if !model_dir.exists() {
        eprintln!("Skipping {QWEN3_DIR}: model directory not found");
        return;
    }
    let binary = repo_binary_path("mlxcel-server");
    if !binary.exists() {
        eprintln!("Skipping: mlxcel-server binary not found");
        return;
    }
    let model_arg = model_dir.to_string_lossy().to_string();
    let roles = ClusterRoles::new();
    let prompt = "The capital of France is";
    let nonstream_body = serde_json::json!({
        "model": COMPLETION_MODEL_ALIAS,
        "prompt": prompt,
        "max_tokens": 16,
        "temperature": 0.0
    });
    let stream_body = serde_json::json!({
        "model": COMPLETION_MODEL_ALIAS,
        "prompt": prompt,
        "max_tokens": 16,
        "temperature": 0.0,
        "stream": true
    });
    let client = mlxcel::http_tls::client();

    // ---- Single-node reference (started with --alias for model parity) ----
    // Match the request order too: the third request may reuse cached
    // prefill state, unlike the cold non-streaming reference.
    let mut with_usage = stream_body.clone();
    with_usage["stream_options"] = serde_json::json!({"include_usage": true});
    let start_single = async || {
        let ports = reserve_ports(1);
        let http = ports[0].to_string();
        let _single = spawn_role_server(&[
            "-m",
            &model_arg,
            "--host",
            "127.0.0.1",
            "--port",
            &http,
            "--alias",
            COMPLETION_MODEL_ALIAS,
            "--no-warmup",
        ]);
        let deadline = Instant::now() + Duration::from_secs(240);
        let health_url = format!("http://127.0.0.1:{http}/health");
        assert!(
            wait_for_http_health(&health_url, deadline).await,
            "single-node reference never became healthy at {health_url}"
        );
        let completions_url = format!("http://127.0.0.1:{http}/v1/completions");

        (_single, completions_url)
    };
    let (ref_nonstream, ref_stream_chunks, ref_usage_chunks, ref_warm) = {
        let (_single, completions_url) = start_single().await;
        let ns_resp = client
            .post(&completions_url)
            .json(&nonstream_body)
            .send()
            .await
            .expect("POST single-node /v1/completions (non-stream)");
        assert!(
            ns_resp.status().is_success(),
            "single-node non-stream completion returned HTTP {}",
            ns_resp.status()
        );
        let ns_json = ns_resp
            .json::<serde_json::Value>()
            .await
            .expect("parse single-node non-stream completion JSON");

        let st_resp = client
            .post(&completions_url)
            .json(&stream_body)
            .send()
            .await
            .expect("POST single-node /v1/completions (stream)");
        assert!(
            st_resp.status().is_success(),
            "single-node stream completion returned HTTP {}",
            st_resp.status()
        );
        let st_body = st_resp.text().await.expect("read single-node SSE body");

        let usage = client
            .post(&completions_url)
            .json(&with_usage)
            .send()
            .await
            .unwrap();
        assert!(usage.status().is_success());
        let usage_chunks = checked_completion_chunks(&usage.text().await.unwrap());
        eprintln!(
            "single-node stream: {:?}; with usage: {usage_chunks:?}",
            checked_completion_chunks(&st_body)
        );
        (
            normalize_completion(ns_json),
            checked_completion_chunks(&st_body),
            usage_chunks,
            normalize_completion(
                client
                    .post(&completions_url)
                    .json(&nonstream_body)
                    .send()
                    .await
                    .unwrap()
                    .error_for_status()
                    .unwrap()
                    .json()
                    .await
                    .unwrap(),
            ),
        )
        // _single drops here, killing the reference server.
    };
    eprintln!("single-node non-stream reference: {ref_nonstream}");
    assert!(
        ref_nonstream["choices"][0]["text"]
            .as_str()
            .is_some_and(|t| !t.is_empty()),
        "single-node reference produced empty completion text; parity check would be vacuous"
    );
    assert!(
        !ref_stream_chunks.is_empty(),
        "single-node reference produced no SSE chunks; parity check would be vacuous"
    );

    // ---- Three-process disaggregated router run ----
    // A first request can use a different CUDA graph path from later
    // requests, even on a single node. Compare both response shapes at
    // each history: restart the server for the cold usage stream.
    let cold_reference = {
        let (_single, url) = start_single().await;
        completion_usage_stream(&client, &url, &with_usage).await
    };
    {
        let (_roles, url, _) = completion_cluster(&roles, &model_arg, &model_arg).await;
        let cold = completion_usage_stream(&client, &url, &with_usage).await;
        assert_eq!(cold, cold_reference);
        assert_usage_stream(&cold, &ref_nonstream);
        eprintln!("cold stream matches cold non-stream");
    }
    let (_roles, router_completions_url, router_http) =
        completion_cluster(&roles, &model_arg, &model_arg).await;
    // Non-streaming parity.
    let router_ns_resp = client
        .post(&router_completions_url)
        .json(&nonstream_body)
        .send()
        .await
        .expect("POST router /v1/completions (non-stream)");
    assert!(
        router_ns_resp.status().is_success(),
        "router non-stream completion returned HTTP {}",
        router_ns_resp.status()
    );
    let router_ns = normalize_completion(
        router_ns_resp
            .json::<serde_json::Value>()
            .await
            .expect("parse router non-stream completion JSON"),
    );
    eprintln!("router non-stream: {router_ns}");
    assert_eq!(
        router_ns, ref_nonstream,
        "router non-stream /v1/completions body is not byte-identical to single-node"
    );

    // Streaming parity.
    let router_st_resp = client
        .post(&router_completions_url)
        .json(&stream_body)
        .send()
        .await
        .expect("POST router /v1/completions (stream)");
    assert!(
        router_st_resp.status().is_success(),
        "router stream completion returned HTTP {}",
        router_st_resp.status()
    );
    let router_st_body = router_st_resp.text().await.expect("read router SSE body");
    let router_st_chunks = checked_completion_chunks(&router_st_body);
    assert_eq!(
        router_st_chunks, ref_stream_chunks,
        "router stream /v1/completions chunks are not byte-identical to single-node"
    );
    // Keep the original no-usage parity check. A subsequent request asks
    // for usage and must have the same text and totals, not a second copy
    // of the first piece when decode takes over from prefill.
    let chunks = completion_usage_stream(&client, &router_completions_url, &with_usage).await;
    assert_eq!(
        chunks, ref_usage_chunks,
        "router and single-node usage streams diverged"
    );
    let warm = normalize_completion(
        client
            .post(&router_completions_url)
            .json(&nonstream_body)
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .json()
            .await
            .unwrap(),
    );
    assert_eq!(warm, ref_warm);
    assert_usage_stream(&chunks, &warm);
    eprintln!("warm stream matches warm non-stream");
    // Drop after headers, after first content, and after a continuation
    // (when D has necessarily imported the row for this prompt).
    let stats_url = format!("http://127.0.0.1:{router_http}/router/stats");
    for pieces in 0usize..=2 {
        let mut long = stream_body.clone();
        long["max_tokens"] = serde_json::json!(512);
        let mut response = client
            .post(&router_completions_url)
            .json(&long)
            .timeout(Duration::from_secs(60))
            .send()
            .await
            .unwrap();
        assert!(response.status().is_success());
        if pieces > 0 {
            let mut received = Vec::new();
            loop {
                let bytes = response.chunk().await.unwrap().expect("early EOF");
                received.extend_from_slice(&bytes);
                let sse = String::from_utf8_lossy(&received);
                assert!(!sse.contains("[DONE]"), "stream already ended");
                if sse
                    .lines()
                    .filter_map(|s| s.strip_prefix("data: "))
                    .filter_map(|s| serde_json::from_str::<serde_json::Value>(s).ok())
                    .filter(|v| {
                        v["choices"][0]["text"]
                            .as_str()
                            .is_some_and(|s| !s.is_empty())
                    })
                    .count()
                    >= pieces
                {
                    break;
                }
            }
        }
        drop(response);
        // A successful follow-up alone cannot distinguish cancellation
        // from an abandoned stream continuing on a spare batch slot.
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let stats = client
                .get(&stats_url)
                .timeout(Duration::from_secs(2))
                .send()
                .await
                .unwrap()
                .error_for_status()
                .unwrap()
                .json::<serde_json::Value>()
                .await
                .unwrap();
            let m = &stats["metrics"];
            if m["total_failed"] == pieces + 1
                && m["total_completed"] == 4 + pieces
                && [
                    "active_prefills",
                    "active_decodes",
                    "prefill_queue_depth",
                    "decode_queue_depth",
                ]
                .iter()
                .all(|key| m[*key] == 0)
            {
                eprintln!("retired after {pieces} content events: {m}");
                break;
            }
            assert!(Instant::now() < deadline, "request not retired: {m}");
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        let follow = client
            .post(&router_completions_url)
            .json(&with_usage)
            .timeout(Duration::from_secs(60))
            .send()
            .await
            .unwrap();
        assert!(follow.status().is_success());
        assert_eq!(
            checked_completion_chunks(&follow.text().await.unwrap()),
            ref_usage_chunks
        );
        eprintln!("post-disconnect parity: pieces={pieces}");
    }
    eprintln!("OK: router /v1/completions matches single-node (non-stream + stream).");
}

async fn completion_usage_stream(
    client: &reqwest::Client,
    url: &str,
    body: &serde_json::Value,
) -> Vec<serde_json::Value> {
    let response = client
        .post(url)
        .json(body)
        .timeout(Duration::from_secs(60))
        .send()
        .await
        .unwrap();
    assert!(response.status().is_success());
    checked_completion_chunks(&response.text().await.unwrap())
}

fn assert_usage_stream(chunks: &[serde_json::Value], ref_nonstream: &serde_json::Value) {
    let mut text = String::new();
    let mut finishes = 0;
    let mut usages = 0;
    for chunk in chunks {
        if !chunk["usage"].is_null() {
            usages += 1;
            assert_eq!(finishes, 1);
            for key in ["prompt_tokens", "completion_tokens", "total_tokens"] {
                let expected = ref_nonstream["usage"][key].as_u64().unwrap();
                assert!(expected > 0);
                assert_eq!(chunk["usage"][key], expected);
            }
        }
        for choice in chunk["choices"].as_array().unwrap() {
            assert_eq!(finishes, 0, "choice after finish");
            text.push_str(choice["text"].as_str().unwrap());
            if !choice["finish_reason"].is_null() {
                assert_eq!(
                    choice["finish_reason"],
                    ref_nonstream["choices"][0]["finish_reason"]
                );
                finishes += 1;
            }
        }
    }
    assert_eq!((finishes, usages), (1, 1));
    assert!(!text.is_empty());
    assert_eq!(text, ref_nonstream["choices"][0]["text"].as_str().unwrap());
}

/// Issue #387: `POST /v1/completions` through the disaggregated router must
/// report `usage.completion_tokens` and `finish_reason` identical to single-node
/// for a BYTE-FALLBACK tokenizer (MiniCPM-2B, llama-format export), not just
/// byte-level-BPE (Qwen).
///
/// The MiniCPM llama-format SentencePiece tokenizer has `byte_fallback = true`,
/// so a multi-byte character (e.g. the `é` in "café") is emitted as `<0xXX>`
/// byte pieces: several model tokens that surface as a single detokenized text
/// piece. The previous router counted emitted pieces, which under-counted those
/// tokens and could flip `finish_reason` between "length" and "stop". With the
/// worker's authoritative token count carried over the wire
/// (`ResultFrame.generated_tokens`), the router reports the exact count.
///
/// Each of [`MINICPM_COMPLETION_CASES`] is compared: the full body
/// byte-for-byte (normalizing only the volatile `id` / `created`), with
/// `usage.completion_tokens` plus `finish_reason` asserted explicitly for a
/// clear failure message. The original "café" prompt never reached byte
/// fallback (`▁café` is one vocabulary piece), so a second case whose output
/// needs `<0xXX>` pieces was added, and its premise is checked against the
/// checkpoint's vocabulary (issue #2695).
///
/// Retargeted from Gemma to MiniCPM-2B (issue #708): the original fixture used
/// [`GEMMA_DIR`], but gemma3 is a model-owned paged family the disaggregated
/// handoff cannot serve (the request crashed the prefill node), so the test was
/// unrunnable. MiniCPM-2B is both byte-fallback AND pool-backed dense Llama, so
/// it exercises the same authoritative-count path inside the handoff scope. See
/// [`MINICPM_DIR`].
///
/// Gated like the other real-model tests: `#[ignore]` plus a checkpoint-presence
/// guard that skips cleanly when the MiniCPM checkpoint is absent.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "spawns four real mlxcel-server processes loading minicpm-2b-4bit; run with --ignored"]
async fn disaggregated_router_completions_match_single_node_byte_fallback() {
    let model_dir = repo_model_dir(MINICPM_DIR);
    if !model_dir.exists() {
        eprintln!(
            "Skipping {MINICPM_DIR}: model directory not found at {}.\n\
             Fetch with: ./target/release/mlxcel download \
             mlx-community/MiniCPM-2B-sft-4bit-llama-format-mlx (place it at \
             models/{MINICPM_DIR})",
            model_dir.display()
        );
        return;
    }
    let binary = repo_binary_path("mlxcel-server");
    if !binary.exists() {
        eprintln!("Skipping: mlxcel-server binary not found");
        return;
    }
    let model_arg = model_dir.to_string_lossy().to_string();
    let roles = ClusterRoles::new();
    let client = mlxcel::http_tls::client();
    // The characters this checkpoint's vocabulary can emit without `<0xXX>`
    // byte pieces, used to prove a case really exercises byte fallback.
    let vocab_chars = minicpm_vocab_chars(&model_dir);

    // ---- Single-node reference (started with --alias for model parity) ----
    let references: Vec<(serde_json::Value, Vec<serde_json::Value>)> = {
        let ports = reserve_ports(1);
        let http = ports[0].to_string();
        let _single = spawn_role_server(&[
            "-m",
            &model_arg,
            "--host",
            "127.0.0.1",
            "--port",
            &http,
            "--alias",
            MINICPM_COMPLETIONS_MODEL_ALIAS,
            "--no-warmup",
        ]);
        let deadline = Instant::now() + Duration::from_secs(240);
        let health_url = format!("http://127.0.0.1:{http}/health");
        assert!(
            wait_for_http_health(&health_url, deadline).await,
            "single-node MiniCPM reference never became healthy at {health_url}"
        );
        let completions_url = format!("http://127.0.0.1:{http}/v1/completions");

        let mut references = Vec::new();
        for case in MINICPM_COMPLETION_CASES {
            let (nonstream_body, stream_body) = minicpm_completion_bodies(case.prompt);
            let ns_resp = client
                .post(&completions_url)
                .json(&nonstream_body)
                .send()
                .await
                .expect("POST single-node /v1/completions (non-stream)");
            assert!(
                ns_resp.status().is_success(),
                "single-node non-stream completion returned HTTP {}",
                ns_resp.status()
            );
            let ns_json = ns_resp
                .json::<serde_json::Value>()
                .await
                .expect("parse single-node non-stream completion JSON");

            let st_resp = client
                .post(&completions_url)
                .json(&stream_body)
                .send()
                .await
                .expect("POST single-node /v1/completions (stream)");
            assert!(
                st_resp.status().is_success(),
                "single-node stream completion returned HTTP {}",
                st_resp.status()
            );
            let st_body = st_resp.text().await.expect("read single-node SSE body");

            references.push((
                normalize_completion(ns_json),
                parse_completion_chunks(&st_body),
            ));
        }
        references
        // _single drops here, killing the reference server.
    };
    for (case, (ref_nonstream, _)) in MINICPM_COMPLETION_CASES.iter().zip(&references) {
        eprintln!("single-node MiniCPM non-stream reference: {ref_nonstream}");
        let ref_text = ref_nonstream["choices"][0]["text"].as_str().unwrap_or("");
        assert!(
            !ref_text.is_empty(),
            "single-node MiniCPM reference produced empty completion text; parity check would be vacuous"
        );
        // Guard the test's premise: the byte-fallback path is only exercised if the
        // greedy output actually contains a multi-byte character.
        assert!(
            !ref_text.is_ascii(),
            "single-node MiniCPM output {ref_text:?} is pure ASCII; the byte-fallback \
             count path is not exercised. Adjust the prompt so the output contains a \
             multi-byte character."
        );
        if case.byte_fallback {
            assert_emits_byte_fallback(&vocab_chars, case.prompt, ref_text);
        }
    }

    // ---- Three-process disaggregated router run ----
    let ports = reserve_ports(6);
    let prefill_http = ports[0].to_string();
    let decode_http = ports[1].to_string();
    let router_http = ports[2].to_string();
    let prefill_serving_addr = format!("127.0.0.1:{}", ports[3]);
    let decode_serving_addr = format!("127.0.0.1:{}", ports[4]);
    let router_serving_addr = format!("127.0.0.1:{}", ports[5]);

    let _decode = roles.spawn(&[
        "-m",
        &model_arg,
        "--host",
        "127.0.0.1",
        "--port",
        &decode_http,
        "--parallel",
        "2",
        "--max-batch-size",
        "2",
        "--decode-storage-backend",
        "paged",
        "--node-role",
        "decode",
        "--serving-bind",
        &decode_serving_addr,
        "--no-warmup",
    ]);
    let _prefill = roles.spawn(&[
        "-m",
        &model_arg,
        "--host",
        "127.0.0.1",
        "--port",
        &prefill_http,
        "--parallel",
        "2",
        "--max-batch-size",
        "2",
        "--decode-storage-backend",
        "paged",
        "--node-role",
        "prefill",
        "--serving-bind",
        &prefill_serving_addr,
        "--decode-peers",
        &decode_serving_addr,
        "--no-warmup",
    ]);
    let _router = roles.spawn(&[
        "-m",
        &model_arg,
        "--host",
        "127.0.0.1",
        "--port",
        &router_http,
        "--node-role",
        "router",
        "--serving-bind",
        &router_serving_addr,
        "--prefill-peers",
        &prefill_serving_addr,
        "--decode-peers",
        &decode_serving_addr,
        "--no-warmup",
    ]);

    let deadline = Instant::now() + Duration::from_secs(240);
    assert!(
        wait_for_tcp(&decode_serving_addr, deadline).await,
        "decode node serving transport never came up"
    );
    assert!(
        wait_for_tcp(&prefill_serving_addr, deadline).await,
        "prefill node serving transport never came up"
    );
    let health_url = format!("http://127.0.0.1:{router_http}/health");
    assert!(
        wait_for_http_health(&health_url, deadline).await,
        "router HTTP /health never returned 200"
    );
    assert!(
        wait_for_router_peers_online(&router_http, deadline).await,
        "the router never saw every peer online"
    );
    let router_completions_url = format!("http://127.0.0.1:{router_http}/v1/completions");

    for (case, (ref_nonstream, ref_stream_chunks)) in
        MINICPM_COMPLETION_CASES.iter().zip(references)
    {
        eprintln!("MiniCPM completions case: {:?}", case.prompt);
        let (nonstream_body, stream_body) = minicpm_completion_bodies(case.prompt);
        // Non-streaming parity: usage.completion_tokens + finish_reason must match.
        let router_ns_resp = client
            .post(&router_completions_url)
            .json(&nonstream_body)
            .send()
            .await
            .expect("POST router /v1/completions (non-stream)");
        assert!(
            router_ns_resp.status().is_success(),
            "router non-stream completion returned HTTP {}",
            router_ns_resp.status()
        );
        let router_ns = normalize_completion(
            router_ns_resp
                .json::<serde_json::Value>()
                .await
                .expect("parse router non-stream completion JSON"),
        );
        eprintln!("router MiniCPM non-stream: {router_ns}");
        assert_eq!(
            router_ns["usage"]["completion_tokens"], ref_nonstream["usage"]["completion_tokens"],
            "router usage.completion_tokens diverges from single-node for a byte-fallback tokenizer"
        );
        assert_eq!(
            router_ns["choices"][0]["finish_reason"], ref_nonstream["choices"][0]["finish_reason"],
            "router finish_reason diverges from single-node for a byte-fallback tokenizer"
        );
        assert_eq!(
            router_ns, ref_nonstream,
            "router non-stream /v1/completions body is not byte-identical to single-node (MiniCPM)"
        );

        // Streaming parity: the usage chunk and finish chunk must match too.
        let router_st_resp = client
            .post(&router_completions_url)
            .json(&stream_body)
            .send()
            .await
            .expect("POST router /v1/completions (stream)");
        assert!(
            router_st_resp.status().is_success(),
            "router stream completion returned HTTP {}",
            router_st_resp.status()
        );
        let router_st_body = router_st_resp.text().await.expect("read router SSE body");
        let router_st_chunks = parse_completion_chunks(&router_st_body);
        assert_eq!(
            router_st_chunks, ref_stream_chunks,
            "router stream /v1/completions chunks are not byte-identical to single-node (MiniCPM)"
        );
    }
    eprintln!(
        "OK: router /v1/completions matches single-node for a byte-fallback tokenizer \
         (usage + finish_reason)."
    );
}

/// Issue #398: `POST /v1/chat/completions` through the disaggregated router must
/// report a `usage` object (`prompt_tokens`, `completion_tokens`, `total_tokens`)
/// identical to single-node, in both the non-streaming response and the
/// streaming final usage chunk (gated on `stream_options.include_usage`), for a
/// BYTE-FALLBACK tokenizer (MiniCPM-2B, llama-format export). Before this fix
/// the router chat path never emitted `usage` at all.
///
/// Runs every case in [`MINICPM_CHAT_CASES`] so the authoritative
/// wire-carried token count is exercised end to end: with a byte-fallback
/// SentencePiece tokenizer, a multi-byte character missing from the vocab is
/// emitted as several `<0xXX>` byte-fallback model tokens that surface as a
/// single detokenized text piece, so a naive emitted-piece count would
/// under-count `completion_tokens` (the divergence itself is pinned by the
/// `resolve_completion_tokens` unit tests). The "Чай" case is the one that
/// reaches byte fallback, checked against the checkpoint's vocabulary; the
/// "café" case answers with one vocabulary piece and then `</s>`, which pins
/// the decode node's configured-EOS stop (issue #2695). Each case also pins
/// `message.content` (non-stream) and the concatenated `delta.content`
/// (stream) to single node's bytes: single node trims the non-stream reply's
/// SentencePiece leading space (`" Café"` -> `"Café"`), and the router used to
/// return it untrimmed (issue #2715). Gemma cannot serve as the fixture: see
/// [`MINICPM_DIR`].
///
/// Gated like the other real-model tests: `#[ignore]` plus a checkpoint-presence
/// guard that skips cleanly when the MiniCPM checkpoint is absent.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "spawns four real mlxcel-server processes loading minicpm-2b-4bit; run with --ignored"]
async fn disaggregated_router_chat_usage_matches_single_node_byte_fallback() {
    let model_dir = repo_model_dir(MINICPM_DIR);
    if !model_dir.exists() {
        eprintln!(
            "Skipping {MINICPM_DIR}: model directory not found at {}.\n\
             Fetch with: ./target/release/mlxcel download \
             mlx-community/MiniCPM-2B-sft-4bit-llama-format-mlx (place it at \
             models/{MINICPM_DIR})",
            model_dir.display()
        );
        return;
    }
    let binary = repo_binary_path("mlxcel-server");
    if !binary.exists() {
        eprintln!("Skipping: mlxcel-server binary not found");
        return;
    }
    let model_arg = model_dir.to_string_lossy().to_string();
    let roles = ClusterRoles::new();
    let client = mlxcel::http_tls::client();
    // See the completions twin: proves a case really exercises byte fallback.
    let vocab_chars = minicpm_vocab_chars(&model_dir);

    // ---- Single-node reference (started with --alias for model parity) ----
    // (non-stream body, stream usage chunk, concatenated stream `delta.content`)
    let references: Vec<(serde_json::Value, serde_json::Value, String)> = {
        let ports = reserve_ports(1);
        let http = ports[0].to_string();
        let _single = spawn_role_server(&[
            "-m",
            &model_arg,
            "--host",
            "127.0.0.1",
            "--port",
            &http,
            "--alias",
            MINICPM_CHAT_MODEL_ALIAS,
            "--no-warmup",
        ]);
        let deadline = Instant::now() + Duration::from_secs(240);
        let health_url = format!("http://127.0.0.1:{http}/health");
        assert!(
            wait_for_http_health(&health_url, deadline).await,
            "single-node MiniCPM reference never became healthy at {health_url}"
        );
        let chat_url = format!("http://127.0.0.1:{http}/v1/chat/completions");

        let mut references = Vec::new();
        for case in MINICPM_CHAT_CASES {
            let (nonstream_body, stream_body) = minicpm_chat_bodies(case.prompt);
            let ns_resp = client
                .post(&chat_url)
                .json(&nonstream_body)
                .send()
                .await
                .expect("POST single-node /v1/chat/completions (non-stream)");
            assert!(
                ns_resp.status().is_success(),
                "single-node non-stream chat completion returned HTTP {}",
                ns_resp.status()
            );
            let ns_json = ns_resp
                .json::<serde_json::Value>()
                .await
                .expect("parse single-node non-stream chat completion JSON");

            let st_resp = client
                .post(&chat_url)
                .json(&stream_body)
                .send()
                .await
                .expect("POST single-node /v1/chat/completions (stream)");
            assert!(
                st_resp.status().is_success(),
                "single-node stream chat completion returned HTTP {}",
                st_resp.status()
            );
            let st_body = st_resp.text().await.expect("read single-node SSE body");
            let st_chunks = parse_completion_chunks(&st_body);
            let usage_chunk = st_chunks
                .iter()
                .find(|c| !c["usage"].is_null())
                .cloned()
                .expect("single-node chat stream must carry a final usage chunk");
            let (st_content, _) = parse_sse_deltas(&st_body);

            references.push((ns_json, usage_chunk, st_content));
        }
        references
        // _single drops here, killing the reference server.
    };
    for (case, (ref_nonstream, _, _)) in MINICPM_CHAT_CASES.iter().zip(&references) {
        eprintln!("single-node MiniCPM chat non-stream reference: {ref_nonstream}");
        let ref_text = ref_nonstream["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or("");
        assert!(
            !ref_text.is_empty(),
            "single-node MiniCPM chat reference produced empty content; parity check would be vacuous"
        );
        // Guard the test's premise: the byte-fallback path is only exercised if the
        // greedy output actually contains a multi-byte character.
        assert!(
            !ref_text.is_ascii(),
            "single-node MiniCPM chat output {ref_text:?} is pure ASCII; the byte-fallback \
             count path is not exercised. Adjust the prompt so the output contains a \
             multi-byte character."
        );
        assert!(
            !ref_nonstream["usage"].is_null(),
            "single-node chat non-stream response must carry a usage object; \
             parity check would be vacuous"
        );
        if case.byte_fallback {
            assert_emits_byte_fallback(&vocab_chars, case.prompt, ref_text);
        }
    }

    // ---- Three-process disaggregated router run ----
    let ports = reserve_ports(6);
    let prefill_http = ports[0].to_string();
    let decode_http = ports[1].to_string();
    let router_http = ports[2].to_string();
    let prefill_serving_addr = format!("127.0.0.1:{}", ports[3]);
    let decode_serving_addr = format!("127.0.0.1:{}", ports[4]);
    let router_serving_addr = format!("127.0.0.1:{}", ports[5]);

    let _decode = roles.spawn(&[
        "-m",
        &model_arg,
        "--host",
        "127.0.0.1",
        "--port",
        &decode_http,
        "--parallel",
        "2",
        "--max-batch-size",
        "2",
        "--decode-storage-backend",
        "paged",
        "--node-role",
        "decode",
        "--serving-bind",
        &decode_serving_addr,
        "--no-warmup",
    ]);
    let _prefill = roles.spawn(&[
        "-m",
        &model_arg,
        "--host",
        "127.0.0.1",
        "--port",
        &prefill_http,
        "--parallel",
        "2",
        "--max-batch-size",
        "2",
        "--decode-storage-backend",
        "paged",
        "--node-role",
        "prefill",
        "--serving-bind",
        &prefill_serving_addr,
        "--decode-peers",
        &decode_serving_addr,
        "--no-warmup",
    ]);
    let _router = roles.spawn(&[
        "-m",
        &model_arg,
        "--host",
        "127.0.0.1",
        "--port",
        &router_http,
        "--node-role",
        "router",
        "--serving-bind",
        &router_serving_addr,
        "--prefill-peers",
        &prefill_serving_addr,
        "--decode-peers",
        &decode_serving_addr,
        "--no-warmup",
    ]);

    let deadline = Instant::now() + Duration::from_secs(240);
    assert!(
        wait_for_tcp(&decode_serving_addr, deadline).await,
        "decode node serving transport never came up"
    );
    assert!(
        wait_for_tcp(&prefill_serving_addr, deadline).await,
        "prefill node serving transport never came up"
    );
    let health_url = format!("http://127.0.0.1:{router_http}/health");
    assert!(
        wait_for_http_health(&health_url, deadline).await,
        "router HTTP /health never returned 200"
    );
    assert!(
        wait_for_router_peers_online(&router_http, deadline).await,
        "the router never saw every peer online"
    );
    let router_chat_url = format!("http://127.0.0.1:{router_http}/v1/chat/completions");

    for (case, (ref_nonstream, ref_usage_chunk, ref_stream_content)) in
        MINICPM_CHAT_CASES.iter().zip(references)
    {
        eprintln!("MiniCPM chat case: {:?}", case.prompt);
        let (nonstream_body, stream_body) = minicpm_chat_bodies(case.prompt);
        // Non-streaming parity: the router must now emit a `usage` object at all,
        // and it must match single-node exactly for the byte-fallback tokenizer.
        let router_ns_resp = client
            .post(&router_chat_url)
            .json(&nonstream_body)
            .send()
            .await
            .expect("POST router /v1/chat/completions (non-stream)");
        assert!(
            router_ns_resp.status().is_success(),
            "router non-stream chat completion returned HTTP {}",
            router_ns_resp.status()
        );
        let router_ns = router_ns_resp
            .json::<serde_json::Value>()
            .await
            .expect("parse router non-stream chat completion JSON");
        eprintln!("router MiniCPM chat non-stream: {router_ns}");
        assert!(
            !router_ns["usage"].is_null(),
            "router non-stream /v1/chat/completions must carry a usage object (issue #398)"
        );
        assert_eq!(
            router_ns["usage"]["prompt_tokens"], ref_nonstream["usage"]["prompt_tokens"],
            "router usage.prompt_tokens diverges from single-node"
        );
        assert_eq!(
            router_ns["usage"]["completion_tokens"], ref_nonstream["usage"]["completion_tokens"],
            "router usage.completion_tokens diverges from single-node for a byte-fallback tokenizer"
        );
        assert_eq!(
            router_ns["usage"]["total_tokens"], ref_nonstream["usage"]["total_tokens"],
            "router usage.total_tokens diverges from single-node"
        );
        assert_eq!(
            router_ns["choices"][0]["finish_reason"], ref_nonstream["choices"][0]["finish_reason"],
            "router finish_reason diverges from single-node for a byte-fallback tokenizer"
        );
        // Content parity (#2715): single node shapes the non-stream reply with
        // `shape_plain_chat_reply`, which trims the SentencePiece leading space
        // (" Café" -> "Café"); the router must return the same bytes.
        assert_eq!(
            router_ns["choices"][0]["message"]["content"],
            ref_nonstream["choices"][0]["message"]["content"],
            "router non-stream content diverges from single-node"
        );
        // `prompt_tokens_details` follows the worker's prompt cache (#2715);
        // both sides run with the default (enabled) cache here.
        assert_eq!(
            router_ns["usage"].get("prompt_tokens_details").is_some(),
            ref_nonstream["usage"]
                .get("prompt_tokens_details")
                .is_some(),
            "router usage.prompt_tokens_details presence diverges from single-node"
        );

        // Streaming parity: the final usage chunk (stream_options.include_usage)
        // must also match single-node exactly.
        let router_st_resp = client
            .post(&router_chat_url)
            .json(&stream_body)
            .send()
            .await
            .expect("POST router /v1/chat/completions (stream)");
        assert!(
            router_st_resp.status().is_success(),
            "router stream chat completion returned HTTP {}",
            router_st_resp.status()
        );
        let router_st_body = router_st_resp.text().await.expect("read router SSE body");
        // Streaming content parity (#2715): neither side trims a stream, so the
        // concatenated `delta.content` must match single node's byte for byte.
        let (router_st_content, _) = parse_sse_deltas(&router_st_body);
        assert_eq!(
            router_st_content, ref_stream_content,
            "router streamed content diverges from single-node"
        );
        let router_st_chunks = parse_completion_chunks(&router_st_body);
        let router_usage_chunk = router_st_chunks
            .iter()
            .find(|c| !c["usage"].is_null())
            .cloned()
            .unwrap_or_else(|| {
                panic!(
                    "router chat stream carried no usage chunk despite \
                     stream_options.include_usage=true (issue #398); chunks: {router_st_chunks:?}"
                )
            });
        assert_eq!(
            router_usage_chunk["usage"]["prompt_tokens"], ref_usage_chunk["usage"]["prompt_tokens"],
            "router stream usage.prompt_tokens diverges from single-node"
        );
        assert_eq!(
            router_usage_chunk["usage"]["completion_tokens"],
            ref_usage_chunk["usage"]["completion_tokens"],
            "router stream usage.completion_tokens diverges from single-node for a \
             byte-fallback tokenizer"
        );
        assert_eq!(
            router_usage_chunk["usage"]["total_tokens"], ref_usage_chunk["usage"]["total_tokens"],
            "router stream usage.total_tokens diverges from single-node"
        );
        // The usage chunk itself carries no choices, per the OpenAI streaming-usage
        // convention (matches the router's own /v1/completions usage chunk).
        assert_eq!(
            router_usage_chunk["choices"],
            serde_json::json!([]),
            "router chat usage chunk must carry an empty choices array"
        );
    }
    eprintln!(
        "OK: router /v1/chat/completions matches single-node usage for a byte-fallback \
         tokenizer (non-stream + stream)."
    );
}

/// Issue #708: a `POST /v1/completions` for a MODEL-OWNED paged family (gemma3)
/// through the 3-node disaggregated stack must fail with a CLEAN per-request
/// error, and the prefill node must KEEP SERVING afterward: it must not crash
/// the serving-role loop and take the node down (which would surface as a 503
/// peer-down on every subsequent request).
///
/// Before the fix, `extract_paged_blocks` read the model-owned shadow block
/// table's unwritten pool tensors (`PagedBlockPool::read_block_contents: layer 0
/// has no pool tensors to read from`), the error propagated out of the prefill
/// serving-role loop, the loop exited, the router health monitor marked the peer
/// down, and every later request returned 503. After the fix the prefill node
/// rejects the request up front (a node-level `handoff_supported` check) with a
/// per-request error frame and stays alive.
///
/// The availability assertion: one model is served per node, so a follow-up
/// request on a SUPPORTED model is impossible on the same stack. "Keeps serving"
/// is therefore asserted by a SECOND identical request returning the SAME clean
/// per-request error (an error status that is NOT 503 peer-down, with the
/// model-owned rejection message in the body) rather than a wedged node.
///
/// Gated like the other real-model tests: `#[ignore]` plus a checkpoint-presence
/// guard that skips cleanly when the Gemma checkpoint is absent.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "spawns three real mlxcel-server processes loading gemma-3-1b-it-4bit; run with --ignored"]
async fn disaggregated_router_rejects_model_owned_family_and_keeps_serving() {
    let model_dir = repo_model_dir(GEMMA_DIR);
    if !model_dir.exists() {
        eprintln!(
            "Skipping {GEMMA_DIR}: model directory not found at {}.\n\
             Fetch with: ./target/release/mlxcel download mlx-community/gemma-3-1b-it-4bit",
            model_dir.display()
        );
        return;
    }
    let binary = repo_binary_path("mlxcel-server");
    if !binary.exists() {
        eprintln!("Skipping: mlxcel-server binary not found");
        return;
    }
    let model_arg = model_dir.to_string_lossy().to_string();
    let roles = ClusterRoles::new();
    let client = mlxcel::http_tls::client();

    // ---- Three-process disaggregated router run ----
    let ports = reserve_ports(6);
    let prefill_http = ports[0].to_string();
    let decode_http = ports[1].to_string();
    let router_http = ports[2].to_string();
    let prefill_serving_addr = format!("127.0.0.1:{}", ports[3]);
    let decode_serving_addr = format!("127.0.0.1:{}", ports[4]);
    let router_serving_addr = format!("127.0.0.1:{}", ports[5]);

    let _decode = spawn_decode(&roles, &model_arg, &decode_http, &decode_serving_addr);
    let _prefill = spawn_prefill(
        &roles,
        &model_arg,
        &prefill_http,
        &prefill_serving_addr,
        &decode_serving_addr,
    );
    let _router = roles.spawn(&[
        "-m",
        &model_arg,
        "--host",
        "127.0.0.1",
        "--port",
        &router_http,
        "--node-role",
        "router",
        "--serving-bind",
        &router_serving_addr,
        "--prefill-peers",
        &prefill_serving_addr,
        "--decode-peers",
        &decode_serving_addr,
        "--no-warmup",
    ]);

    let deadline = Instant::now() + Duration::from_secs(240);
    assert!(
        wait_for_tcp(&decode_serving_addr, deadline).await,
        "decode node serving transport never came up"
    );
    assert!(
        wait_for_tcp(&prefill_serving_addr, deadline).await,
        "prefill node serving transport never came up"
    );
    let health_url = format!("http://127.0.0.1:{router_http}/health");
    assert!(
        wait_for_http_health(&health_url, deadline).await,
        "router HTTP /health never returned 200"
    );
    assert!(
        wait_for_router_peers_online(&router_http, deadline).await,
        "the router never saw every peer online"
    );
    let completions_url = format!("http://127.0.0.1:{router_http}/v1/completions");
    let body = serde_json::json!({
        "model": GEMMA_MODEL_ALIAS,
        "prompt": "The capital of France is",
        "max_tokens": 8,
        "temperature": 0.0
    });

    // ---- Request #1: a clean per-request error (not a hang, not success) ----
    let resp1 = client
        .post(&completions_url)
        .json(&body)
        .send()
        .await
        .expect("POST router /v1/completions (#1)");
    let status1 = resp1.status();
    let body1 = resp1.text().await.unwrap_or_default();
    eprintln!("model-owned request #1 -> HTTP {status1}: {body1}");
    assert!(
        status1.is_client_error() || status1.is_server_error(),
        "model-owned request should return a clean 4xx/5xx error, got HTTP {status1}"
    );
    assert_ne!(
        status1,
        reqwest::StatusCode::SERVICE_UNAVAILABLE,
        "first model-owned request returned 503 (peer-down); the prefill node should reject \
         per-request, not be marked down"
    );
    assert!(
        body1.contains("model-owned") || body1.contains("handoff"),
        "error body should explain the model-owned handoff rejection, got: {body1}"
    );

    // Give a hypothetically-crashed node time to be marked down by the router's
    // health monitor, so request #2 is a genuine "is the node still serving?"
    // probe (mirrors the failover test's post-kill settle delay).
    tokio::time::sleep(Duration::from_secs(2)).await;

    // ---- Request #2: proves the prefill node kept serving ----
    // A crashed node would be marked down by now, wedging this into a 503
    // peer-down (or a transport error) with no model-owned rejection body. A
    // live node returns the SAME clean per-request rejection.
    let resp2 = client
        .post(&completions_url)
        .json(&body)
        .send()
        .await
        .expect("POST router /v1/completions (#2)");
    let status2 = resp2.status();
    let body2 = resp2.text().await.unwrap_or_default();
    eprintln!("model-owned request #2 -> HTTP {status2}: {body2}");
    assert_ne!(
        status2,
        reqwest::StatusCode::SERVICE_UNAVAILABLE,
        "second model-owned request returned 503 (peer-down): the prefill node did not keep \
         serving after the first rejected request (issue #708 regression)"
    );
    assert!(
        body2.contains("model-owned") || body2.contains("handoff"),
        "second request must carry the same clean model-owned rejection, proving the node is \
         still serving; got HTTP {status2}: {body2}"
    );
    assert_eq!(
        status1, status2,
        "the prefill node must reject both requests identically; got {status1} then {status2}"
    );
    eprintln!(
        "OK: model-owned family rejected per-request with a clean error and the prefill node \
         kept serving (no 503 peer-down)."
    );
}

// ── Multi-node routing, balancing, and failover (issue #201) ─────────────

/// Spawn a `--node-role decode` server wired to its own serving address.
fn spawn_decode(
    roles: &ClusterRoles,
    model_arg: &str,
    http: &str,
    serving_addr: &str,
) -> ChildGuard {
    roles.spawn(&[
        "-m",
        model_arg,
        "--host",
        "127.0.0.1",
        "--port",
        http,
        "--parallel",
        "2",
        "--max-batch-size",
        "2",
        "--decode-storage-backend",
        "paged",
        "--node-role",
        "decode",
        "--serving-bind",
        serving_addr,
        "--no-warmup",
    ])
}

/// Spawn a `--node-role prefill` server wired to its serving address and a
/// single configured decode peer (the router overrides the decode target per
/// request via `decode_target`; the config peer is only the fallback).
fn spawn_prefill(
    roles: &ClusterRoles,
    model_arg: &str,
    http: &str,
    serving_addr: &str,
    decode_peer: &str,
) -> ChildGuard {
    roles.spawn(&[
        "-m",
        model_arg,
        "--host",
        "127.0.0.1",
        "--port",
        http,
        "--parallel",
        "2",
        "--max-batch-size",
        "2",
        "--decode-storage-backend",
        "paged",
        "--node-role",
        "prefill",
        "--serving-bind",
        serving_addr,
        "--decode-peers",
        decode_peer,
        "--no-warmup",
    ])
}

/// POST a non-streaming completion to the router and return `(status, text)`.
///
/// On success `text` is the first choice's text; on failure it is the raw
/// response body, so a failing assertion shows the router's error message.
async fn post_completion(
    client: &reqwest::Client,
    url: &str,
    model: &str,
    prompt: &str,
) -> (reqwest::StatusCode, String) {
    let resp = client
        .post(url)
        .json(&serde_json::json!({
            "model": model, "prompt": prompt, "max_tokens": 8, "temperature": 0.0
        }))
        .send()
        .await
        .expect("POST /v1/completions");
    let status = resp.status();
    let text = if status.is_success() {
        resp.json::<serde_json::Value>()
            .await
            .ok()
            .and_then(|v| v["choices"][0]["text"].as_str().map(str::to_string))
            .unwrap_or_default()
    } else {
        resp.text().await.unwrap_or_default()
    };
    (status, text)
}

/// Issue #201, AC1 + AC2: with two prefill AND two decode nodes the router
/// spreads requests across both pools (asserted via `GET /router/stats`
/// per-node hit counters), and killing one prefill node does not wedge the
/// router: subsequent requests still succeed by routing to the survivor.
///
/// Five processes: 2 decode + 2 prefill + 1 router. qwen3-0.6b-4bit is tiny, but
/// this still loads four model copies, so it is `#[ignore]` and run explicitly
/// by the gate, not in the default unit run.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "spawns five real mlxcel-server processes (2 prefill + 2 decode + router); run with --ignored"]
async fn disaggregated_router_balances_and_survives_node_failure() {
    let model_dir = repo_model_dir(QWEN3_DIR);
    if !model_dir.exists() {
        eprintln!("Skipping {QWEN3_DIR}: model directory not found");
        return;
    }
    let binary = repo_binary_path("mlxcel-server");
    if !binary.exists() {
        eprintln!("Skipping: mlxcel-server binary not found");
        return;
    }
    let model_arg = model_dir.to_string_lossy().to_string();
    let roles = ClusterRoles::new();

    // Ports: [prefill0_http, prefill1_http, decode0_http, decode1_http,
    //         router_http, prefill0_srv, prefill1_srv, decode0_srv,
    //         decode1_srv, router_srv].
    let ports = reserve_ports(10);
    let prefill0_http = ports[0].to_string();
    let prefill1_http = ports[1].to_string();
    let decode0_http = ports[2].to_string();
    let decode1_http = ports[3].to_string();
    let router_http = ports[4].to_string();
    let prefill0_srv = format!("127.0.0.1:{}", ports[5]);
    let prefill1_srv = format!("127.0.0.1:{}", ports[6]);
    let decode0_srv = format!("127.0.0.1:{}", ports[7]);
    let decode1_srv = format!("127.0.0.1:{}", ports[8]);
    let router_srv = format!("127.0.0.1:{}", ports[9]);

    // Decode nodes first so they are ready before prefill hands off.
    let _decode0 = spawn_decode(&roles, &model_arg, &decode0_http, &decode0_srv);
    let _decode1 = spawn_decode(&roles, &model_arg, &decode1_http, &decode1_srv);
    // Each prefill node configures decode0 as its static fallback; the router
    // overrides the decode target per request, balancing both decode nodes.
    let mut prefill0 = Some(spawn_prefill(
        &roles,
        &model_arg,
        &prefill0_http,
        &prefill0_srv,
        &decode0_srv,
    ));
    let _prefill1 = spawn_prefill(
        &roles,
        &model_arg,
        &prefill1_http,
        &prefill1_srv,
        &decode0_srv,
    );
    let _router = roles.spawn(&[
        "-m",
        &model_arg,
        "--host",
        "127.0.0.1",
        "--port",
        &router_http,
        "--node-role",
        "router",
        "--serving-bind",
        &router_srv,
        "--prefill-peers",
        &format!("{prefill0_srv},{prefill1_srv}"),
        "--decode-peers",
        &format!("{decode0_srv},{decode1_srv}"),
        "--no-warmup",
    ]);

    let deadline = Instant::now() + Duration::from_secs(240);
    for addr in [&decode0_srv, &decode1_srv, &prefill0_srv, &prefill1_srv] {
        assert!(
            wait_for_tcp(addr, deadline).await,
            "serving transport never came up at {addr}"
        );
    }
    let health_url = format!("http://127.0.0.1:{router_http}/health");
    assert!(
        wait_for_http_health(&health_url, deadline).await,
        "router HTTP /health never returned 200"
    );
    assert!(
        wait_for_router_peers_online(&router_http, deadline).await,
        "the router never saw every peer online"
    );

    let client = mlxcel::http_tls::client();
    let completions_url = format!("http://127.0.0.1:{router_http}/v1/completions");
    let stats_url = format!("http://127.0.0.1:{router_http}/router/stats");
    let prompt = "The capital of France is";

    // ---- AC1: distribution across both pools ----
    for _ in 0..8 {
        let (status, text) = post_completion(&client, &completions_url, "qwen3", prompt).await;
        assert!(
            status.is_success(),
            "pre-failure request failed: HTTP {status}: {text}"
        );
        assert!(!text.is_empty(), "pre-failure request returned empty text");
    }
    let stats: serde_json::Value = client
        .get(&stats_url)
        .send()
        .await
        .expect("GET /router/stats")
        .json()
        .await
        .expect("parse /router/stats");
    eprintln!("router stats before failure: {stats}");
    let prefill_hits = stats["prefill_hits"]
        .as_object()
        .expect("prefill_hits object");
    let decode_hits = stats["decode_hits"]
        .as_object()
        .expect("decode_hits object");
    let nonzero = |m: &serde_json::Map<String, serde_json::Value>| {
        m.values().filter(|v| v.as_u64().unwrap_or(0) > 0).count()
    };
    assert_eq!(
        nonzero(prefill_hits),
        2,
        "expected both prefill nodes to receive requests, got {prefill_hits:?}"
    );
    assert_eq!(
        nonzero(decode_hits),
        2,
        "expected both decode nodes to receive requests, got {decode_hits:?}"
    );

    // ---- AC2: kill one prefill node; subsequent requests still succeed ----
    drop(prefill0.take()); // ChildGuard::drop kills the process.
    tokio::time::sleep(Duration::from_secs(1)).await;
    for i in 0..6 {
        let (status, text) = post_completion(&client, &completions_url, "qwen3", prompt).await;
        assert!(
            status.is_success(),
            "post-failure request {i} failed: HTTP {status} (router wedged after node death): {text}"
        );
        assert!(
            !text.is_empty(),
            "post-failure request {i} returned empty text"
        );
    }
    eprintln!("OK: router balanced both pools and survived a prefill-node failure.");
}

/// Poll the router's `GET /router/stats` until node `id` reports `status` or
/// the deadline passes.
async fn wait_for_router_node_status(
    http_port: &str,
    id: &str,
    status: &str,
    deadline: Instant,
) -> bool {
    let client = mlxcel::http_tls::client();
    let url = format!("http://127.0.0.1:{http_port}/router/stats");
    while Instant::now() < deadline {
        let per_request = deadline
            .saturating_duration_since(Instant::now())
            .min(Duration::from_secs(5));
        if let Ok(resp) = client.get(&url).timeout(per_request).send().await
            && let Ok(stats) = resp.json::<serde_json::Value>().await
            && let Some(nodes) = stats["nodes"].as_array()
            && nodes.iter().any(|n| n["id"] == id && n["status"] == status)
        {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    false
}

/// Issue #2763: a router started before its prefill peer serves the first
/// request the moment that peer's port accepts, with no 503.
///
/// The router comes up first, so its health monitor's startup probe marks the
/// prefill node unreachable (asserted through `GET /router/stats`). The prefill
/// node then starts, and the request goes out as soon as its serving port
/// accepts a connection, without waiting for a monitor cycle to restore the
/// node: the admission check re-probes the node it has marked down and admits
/// the request instead of answering 503.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "spawns three real mlxcel-server processes loading qwen3-0.6b-4bit; run with --ignored"]
async fn disaggregated_router_started_before_prefill_serves_first_request() {
    let model_dir = repo_model_dir(QWEN3_DIR);
    if !model_dir.exists() {
        eprintln!(
            "Skipping {QWEN3_DIR}: model directory not found at {}",
            model_dir.display()
        );
        return;
    }
    let binary = repo_binary_path("mlxcel-server");
    if !binary.exists() {
        eprintln!(
            "Skipping: mlxcel-server binary not found at {}",
            binary.display()
        );
        return;
    }

    let ports = reserve_ports(6);
    let prefill_http = ports[0].to_string();
    let decode_http = ports[1].to_string();
    let router_http = ports[2].to_string();
    let prefill_serving_addr = format!("127.0.0.1:{}", ports[3]);
    let decode_serving_addr = format!("127.0.0.1:{}", ports[4]);
    let router_serving_addr = format!("127.0.0.1:{}", ports[5]);
    let model_arg = model_dir.to_string_lossy().to_string();
    let roles = ClusterRoles::new();
    let deadline = Instant::now() + Duration::from_secs(240);

    let _decode = spawn_decode(&roles, &model_arg, &decode_http, &decode_serving_addr);
    assert!(
        wait_for_tcp(&decode_serving_addr, deadline).await,
        "decode node serving transport never came up at {decode_serving_addr}"
    );
    let _router = roles.spawn(&[
        "-m",
        &model_arg,
        "--host",
        "127.0.0.1",
        "--port",
        &router_http,
        "--node-role",
        "router",
        "--serving-bind",
        &router_serving_addr,
        "--prefill-peers",
        &prefill_serving_addr,
        "--decode-peers",
        &decode_serving_addr,
        "--no-warmup",
    ]);
    let health_url = format!("http://127.0.0.1:{router_http}/health");
    assert!(
        wait_for_http_health(&health_url, deadline).await,
        "router HTTP /health never returned 200 at {health_url}"
    );
    assert!(
        wait_for_router_node_status(&router_http, "prefill-0", "unreachable", deadline).await,
        "the router never marked the not-yet-started prefill node unreachable"
    );

    let _prefill = spawn_prefill(
        &roles,
        &model_arg,
        &prefill_http,
        &prefill_serving_addr,
        &decode_serving_addr,
    );
    assert!(
        wait_for_tcp(&prefill_serving_addr, deadline).await,
        "prefill node serving transport never came up at {prefill_serving_addr}"
    );

    // No wait for `/router/stats` here: the router still has the prefill node
    // marked down unless a monitor cycle happened to land since it bound.
    let client = mlxcel::http_tls::client();
    let (status, text) = post_completion(
        &client,
        &format!("http://127.0.0.1:{router_http}/v1/completions"),
        "qwen3",
        "The capital of France is",
    )
    .await;
    assert_eq!(
        status,
        reqwest::StatusCode::OK,
        "the first request after the prefill node came up was refused: {text}"
    );
    assert!(!text.is_empty(), "the router returned an empty completion");
    assert!(
        wait_for_router_node_status(&router_http, "prefill-0", "online", deadline).await,
        "the router did not report the prefill node online after serving through it"
    );
}

/// Start a streaming completion of `max_tokens` through the router, SIGTERM
/// the decode node once text arrives, and return the whole SSE body with the
/// node's exit status and the time it took to exit.
#[cfg(unix)]
async fn stop_decode_mid_stream(
    router_http: &str,
    decode: ChildGuard,
    max_tokens: u32,
) -> (String, std::process::ExitStatus, Duration) {
    let mut response = mlxcel::http_tls::client()
        .post(format!("http://127.0.0.1:{router_http}/v1/completions"))
        .json(&serde_json::json!({
            "model": "qwen3", "prompt": "1, 2, 3, 4, 5, 6, 7, 8,", "stream": true,
            "max_tokens": max_tokens, "temperature": 0.0
        }))
        .send()
        .await
        .expect("POST /v1/completions");
    let mut body = Vec::new();
    // The first event is the prefill node's token; the next ones prove that
    // the decode node owns the stream.
    while String::from_utf8_lossy(&body).matches("data: {").count() < 4 {
        let chunk = response.chunk().await.expect("read the stream");
        body.extend_from_slice(&chunk.expect("the stream ended before the signal"));
    }
    let rest = async {
        while let Some(chunk) = response.chunk().await.expect("read the stream") {
            body.extend_from_slice(&chunk);
        }
    };
    let ((status, elapsed), ()) = tokio::join!(terminate(decode), rest);
    (String::from_utf8_lossy(&body).into_owned(), status, elapsed)
}

/// SIGTERM during an active decode stream (#4263): a stream that fits the
/// drain is delivered whole, and one that does not ends at
/// `--shutdown-timeout` with an error the router passes on.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "spawns real mlxcel-server processes loading qwen3-0.6b-4bit; run with --ignored"]
async fn disaggregated_decode_node_drains_its_stream_on_sigterm() {
    let model_dir = repo_model_dir(QWEN3_DIR);
    if !model_dir.exists() {
        eprintln!("Skipping {QWEN3_DIR}: model directory not found");
        return;
    }
    let ports = reserve_ports(6);
    let [prefill_http, decode_http, router_http] = [0, 1, 2].map(|i| ports[i].to_string());
    let [prefill_addr, decode_addr, router_addr] =
        [3, 4, 5].map(|i| format!("127.0.0.1:{}", ports[i]));
    let model_arg = model_dir.to_string_lossy().to_string();
    let roles = ClusterRoles::new();
    let spawn_decode = |timeout: &str| {
        roles.spawn(&[
            "-m",
            &model_arg,
            "--host",
            "127.0.0.1",
            "--port",
            &decode_http,
            "--decode-storage-backend",
            "paged",
            "--node-role",
            "decode",
            "--serving-bind",
            &decode_addr,
            "--shutdown-timeout",
            timeout,
        ])
    };
    let mut decode = spawn_decode("2");
    let _prefill = spawn_prefill(
        &roles,
        &model_arg,
        &prefill_http,
        &prefill_addr,
        &decode_addr,
    );
    let _router = roles.spawn(&[
        "-m",
        &model_arg,
        "--host",
        "127.0.0.1",
        "--port",
        &router_http,
        "--node-role",
        "router",
        "--serving-bind",
        &router_addr,
        "--prefill-peers",
        &prefill_addr,
        "--decode-peers",
        &decode_addr,
    ]);
    for (max_tokens, finishes) in [(20_000, false), (200, true)] {
        let deadline = Instant::now() + Duration::from_secs(240);
        assert!(
            wait_for_tcp(&decode_addr, deadline).await
                && wait_for_router_peers_online(&router_http, deadline).await,
            "the cluster never came up"
        );
        let (body, status, elapsed) =
            stop_decode_mid_stream(&router_http, decode, max_tokens).await;
        assert_eq!(status.code(), Some(0), "decode exit status: {status}");
        // The completions stream reports a node's error as its finish reason.
        let errored = body.contains(r#""finish_reason":"error""#);
        assert_eq!(errored, !finishes, "{body}");
        assert!(body.contains("data: [DONE]"), "{body}");
        if !finishes {
            assert!(
                elapsed >= Duration::from_secs(2) && elapsed < Duration::from_secs(10),
                "exit about 2 s after the signal: {elapsed:?}"
            );
        }
        decode = spawn_decode("30");
    }
}

/// SIGTERM while a prefill node computes a long prompt (#4263): the prompt
/// ends at `--shutdown-timeout` with an error the router passes on, instead of
/// holding the node until it is done.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "spawns real mlxcel-server processes loading qwen3-0.6b-4bit; run with --ignored"]
async fn disaggregated_prefill_node_ends_a_long_prompt_on_sigterm() {
    let model_dir = repo_model_dir(QWEN3_DIR);
    if !model_dir.exists() {
        eprintln!("Skipping {QWEN3_DIR}: model directory not found");
        return;
    }
    let ports = reserve_ports(6);
    let [prefill_http, decode_http, router_http] = [0, 1, 2].map(|i| ports[i].to_string());
    let [prefill_addr, decode_addr, router_addr] =
        [3, 4, 5].map(|i| format!("127.0.0.1:{}", ports[i]));
    let model_arg = model_dir.to_string_lossy().to_string();
    let roles = ClusterRoles::new();
    let node = |http: &str, role: &str, addr: &str, extra: &[&str]| {
        let mut args = vec![
            "-m",
            &model_arg,
            "--host",
            "127.0.0.1",
            "--port",
            http,
            "--node-role",
            role,
            "--serving-bind",
            addr,
        ];
        args.extend(extra);
        roles.spawn(&args)
    };
    let paged = ["--decode-storage-backend", "paged"];
    let _decode = node(&decode_http, "decode", &decode_addr, &paged);
    let prefill = node(
        &prefill_http,
        "prefill",
        &prefill_addr,
        &[
            paged[0],
            paged[1],
            "--decode-peers",
            &decode_addr,
            "--shutdown-timeout",
            "1",
            // Many short chunks: the prompt can only end between two of them.
            "--prefill-chunk-size",
            "512",
            "--metrics",
        ],
    );
    let _router = node(
        &router_http,
        "router",
        &router_addr,
        &[
            "--prefill-peers",
            &prefill_addr,
            "--decode-peers",
            &decode_addr,
        ],
    );
    let deadline = Instant::now() + Duration::from_secs(240);
    assert!(
        wait_for_router_peers_online(&router_http, deadline).await,
        "the cluster never came up"
    );

    let request = tokio::spawn({
        let url = format!("http://127.0.0.1:{router_http}/v1/completions");
        async move {
            let response = mlxcel::http_tls::client()
                .post(url)
                .json(&serde_json::json!({
                    "model": "qwen3", "prompt": "word ".repeat(24_000),
                    "max_tokens": 4, "temperature": 0.0
                }))
                .send()
                .await
                .expect("POST /v1/completions");
            let status = response.status();
            (status, response.text().await.expect("read the reply"))
        }
    });
    // The first chunk is through, so the node is inside the prompt.
    let metrics = format!("http://127.0.0.1:{prefill_http}/metrics");
    let chunks = async || {
        let body = mlxcel::http_tls::client()
            .get(&metrics)
            .timeout(Duration::from_secs(5))
            .send()
            .await
            .ok()?
            .text()
            .await
            .ok()?;
        body.lines()
            .find_map(|line| line.strip_prefix("mlxcel_batch_prefill_chunks_total "))?
            .trim()
            .parse::<f64>()
            .ok()
    };
    while !chunks().await.is_some_and(|n| n >= 1.0) {
        assert!(!request.is_finished(), "the prompt ended before the signal");
        assert!(Instant::now() < deadline, "the prefill never started");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    let (status, elapsed) = terminate(prefill).await;
    assert_eq!(status.code(), Some(0), "prefill exit status: {status}");
    assert!(
        elapsed >= Duration::from_secs(1) && elapsed < Duration::from_secs(10),
        "exit about 1 s after the signal: {elapsed:?}"
    );
    let (status, reply) = tokio::time::timeout(Duration::from_secs(10), request)
        .await
        .expect("the router answers once the node has refused the prompt")
        .unwrap();
    assert!(
        !status.is_success() && reply.contains("shutting down"),
        "{status} {reply}"
    );
}

/// A prompt whose KV needs several transport frames (#4304) produces the
/// single-node completion, as does a short one before and after it. An active
/// stream keeps going during the KV imports (#4353), and its output is the
/// single-node one as well.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "spawns real mlxcel-server processes loading qwen3-0.6b-4bit; run with --ignored"]
async fn disaggregated_router_completes_a_prompt_above_the_frame_limit() {
    /// `TcpTransportConfig::default().max_frame_size`.
    const FRAME_LIMIT: u64 = 256 << 20;
    /// Fp16 K and V of 28 layers with 8 heads of 128 values.
    const KV_BYTES_PER_TOKEN: u64 = 28 * 2 * 8 * 128 * 2;

    let model_dir = repo_model_dir(QWEN3_DIR);
    if !model_dir.exists() {
        eprintln!("Skipping {QWEN3_DIR}: model directory not found");
        return;
    }
    let model_arg = model_dir.to_string_lossy().to_string();
    // The second is above one frame, the third above two.
    let counting = |lines: usize| {
        (0..lines)
            .map(|i| format!("Item {i} costs {} dollars.\n", i * 7 % 100))
            .collect::<String>()
    };
    let prompts = [
        "The capital of France is".to_owned(),
        counting(260),
        counting(700),
        "The largest ocean on Earth is".to_owned(),
    ];
    let client = mlxcel::http_tls::client();
    let complete = async |url: &str, prompt: &str| {
        let started = Instant::now();
        let response = client
            .post(url)
            .json(&serde_json::json!({
                "model": "qwen3", "prompt": prompt, "max_tokens": 32, "temperature": 0.0
            }))
            .send()
            .await
            .expect("POST /v1/completions");
        let status = response.status();
        let body = response.text().await.expect("read the reply");
        assert!(status.is_success(), "{status} {body}");
        let body: serde_json::Value = serde_json::from_str(&body).expect("a JSON completion");
        eprintln!("{:?}: {body}", started.elapsed());
        let usage = |field: &str| body["usage"][field].as_u64().expect("usage");
        (
            body["choices"][0]["text"].as_str().unwrap().to_owned(),
            body["choices"][0]["finish_reason"].clone(),
            usage("prompt_tokens"),
            usage("completion_tokens"),
        )
    };

    // A stream that outlives the long prompts, and the gap between its chunks.
    const STREAM_TOKENS: u32 = 3000;
    let stream = |url: String| {
        let request = client.post(url).json(&serde_json::json!({
            "model": "qwen3", "prompt": "1, 2, 3,", "max_tokens": STREAM_TOKENS,
            "temperature": 0.0, "stream": true
        }));
        async move {
            let mut response = request.send().await.expect("POST the stream");
            assert!(response.status().is_success());
            let (mut body, mut arrivals) = (Vec::new(), Vec::new());
            while let Some(chunk) = response.chunk().await.expect("read the stream") {
                body.extend_from_slice(&chunk);
                arrivals.push(Instant::now());
            }
            let text: String = parse_completion_chunks(&String::from_utf8(body).unwrap())
                .iter()
                .filter_map(|chunk| chunk["choices"][0]["text"].as_str())
                .collect();
            (text, arrivals)
        }
    };

    let mut expected = Vec::new();
    let expected_stream;
    {
        let http = reserve_ports(1)[0].to_string();
        let _single = spawn_role_server(&[
            "-m",
            &model_arg,
            "--host",
            "127.0.0.1",
            "--port",
            &http,
            "--no-warmup",
        ]);
        let deadline = Instant::now() + Duration::from_secs(240);
        let health = format!("http://127.0.0.1:{http}/health");
        assert!(
            wait_for_http_health(&health, deadline).await,
            "the single node never came up"
        );
        let url = format!("http://127.0.0.1:{http}/v1/completions");
        for prompt in &prompts {
            expected.push(complete(&url, prompt).await);
        }
        expected_stream = stream(url).await.0;
        assert!(expected_stream.len() > 1000, "{expected_stream}");
    }
    let kv: Vec<u64> = expected.iter().map(|e| e.2 * KV_BYTES_PER_TOKEN).collect();
    assert!(
        kv[0] < FRAME_LIMIT && kv[1] > FRAME_LIMIT && kv[2] > 2 * FRAME_LIMIT,
        "the prompts must straddle the frame limit: {kv:?}"
    );
    assert!(expected.iter().all(|e| !e.0.is_empty()), "{expected:?}");

    let roles = ClusterRoles::new();
    let (_nodes, url, _) = completion_cluster(&roles, &model_arg, &model_arg).await;
    for (prompt, expected) in prompts.iter().zip(&expected) {
        assert_eq!(&complete(&url, prompt).await, expected);
    }

    let active = tokio::spawn(stream(url.clone()));
    let mut requests = Vec::new();
    for (prompt, expected) in prompts.iter().zip(&expected).skip(1).take(2) {
        let start = Instant::now();
        assert_eq!(&complete(&url, prompt).await, expected);
        requests.push((start, Instant::now()));
    }
    assert!(!active.is_finished(), "the stream ended before the imports");
    let (text, arrivals) = active.await.expect("the stream task");
    assert_eq!(text, expected_stream);
    for (start, end) in requests {
        let gaps = arrivals.windows(2).filter(|w| w[0] < end && w[1] > start);
        let longest = gaps.map(|w| w[1] - w[0]).max();
        eprintln!("longest gap of the active stream: {longest:?}");
    }
}
