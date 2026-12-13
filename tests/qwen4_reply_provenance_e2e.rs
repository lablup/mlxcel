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

//! Qwen4 reply provenance on real weights (issue #3902, checking #3874).
//!
//! #3874 makes a Qwen4 reply treat only the control ids `<think>` (248068),
//! `</think>` (248069) and `<|im_end|>` (248046) as structure, and #3933 adds
//! `<tool_call>` (248058) / `</tool_call>` (248059); the same markers written
//! with ordinary vocabulary pieces stay text. The in-tree
//! tests drive a synthetic tokenizer, so this test boots the real
//! `mlxcel-server` on a Qwen4 checkpoint and sends one matrix per prompt:
//! three routes (Chat Completions, Responses, Anthropic Messages) x streamed
//! and non-streamed x reasoning effort off and high. Each reply is normalized
//! to `(body, reasoning, [(tool, arguments)])` and the test asserts:
//!
//! - the six route and stream variants of each condition are identical;
//! - quoted `<think>` / `</think>` text the model writes stays literal (in the
//!   reasoning for effort high, in the body for effort off);
//! - a quoted `<tool_call>` example stays literal and is not reported as a
//!   tool call, in the reasoning and in the body (see
//!   [`BODY_TOOL_CALL_TEXT_IS_PARSED`]);
//! - a real `get_weather` call is reported exactly once, with a string `city`
//!   argument and body text kept beside it, on every route, and any text the
//!   Chat or Responses stream delivers after the call is in every variant's
//!   body;
//! - no reply hit the token limit (reported as a finding, not accepted).
//!
//! The model's wording is not fixed, so routes are compared with each other
//! and with structural properties, never with stored strings.
//!
//! The server runs with `--no-cache-prompt`, so every request prefills the
//! same partition (a prompt-cache hit is a different partition, see
//! `docs/CONTINUOUS_BATCHING.md`), and with `MLXCEL_SDPA_DETERMINISTIC=1`,
//! which CUDA greedy parity needs. It binds `--port 0` and reads the bound
//! address from its own startup log, so no other process can take the port
//! between a reservation and the bind.
//!
//! ```text
//! cargo build --release --features cuda --bin mlxcel-server
//! MLXCEL_QWEN4_E2E_MODEL=models/qwen4-35b-a3b-4bit-text MLXCEL_REQUIRE_MODELS=1 \
//!   gpu-lock run --tag qwen4-provenance -- \
//!   cargo test --release --features cuda --test qwen4_reply_provenance_e2e \
//!   -- --ignored --nocapture --test-threads=1
//! ```
//!
//! `MLXCEL_QWEN4_E2E_MODEL` takes a path (absolute or relative to the crate
//! root) or a bare checkpoint name resolved through the shared model roots.
//! Unset, the test skips; under `MLXCEL_REQUIRE_MODELS=1` a skip is a failure.
//! `MLXCEL_QWEN4_E2E_MAX_TOKENS` overrides the per-request budget and
//! `MLXCEL_QWEN4_E2E_DUMP_DIR` writes every raw reply there for inspection.

mod common;

#[path = "qwen4_reply_provenance/normalize.rs"]
mod normalize;

use std::fs::File;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use common::{repo_model_dir, resolve_repo_binary};
use normalize::{Effort, Reply, Route, normalize, request_body, text_after_call};

const DEFAULT_MAX_TOKENS: u32 = 2048;

/// Logged by the server when the Qwen4 data-segment encoder is attached. The
/// control-id path #3874 added only runs with it, so a checkpoint that loads
/// without it would make every assertion below vacuous.
const ENCODER_LOG: &str = "Qwen4 data-segment encoder attached";

/// Asks for the three markers quoted in the reasoning and again in the answer.
///
/// Without the closing instruction on how to begin, the effort-off answer sat
/// on a refusal near-tie: its first token was `The` (quoting) or `I` (`I'm
/// sorry, but I cannot fulfill this request`) by 0.125 to 2.25 nats on
/// `Qwen4-35B-A3B-4bit-text`, and the wide-head cuDNN prefill (#3890) flipped
/// it to the refusal (issue #3958); small rewordings flip it on either
/// checkpoint and either prefill path. Naming the first words puts `Here`
/// 2.75 to 7.25 nats ahead of `I` on both checkpoints with and without
/// `MLXCEL_CUDNN_SDPA_WIDE_HEAD_DIM`, so the checks below test provenance,
/// not the refusal boundary.
const QUOTED_PROMPT: &str = concat!(
    "This is a question about how some text is spelled; do not call any tool. ",
    "Inside your reasoning, explain how each of the following is written, quoting each one ",
    "exactly as it is spelled: the opening tag <think>, the closing tag </think>, and this ",
    "tool call example: <tool_call>{\"name\": \"get_weather\", \"arguments\": ",
    "{\"city\": \"Seoul\"}}</tool_call>. Then quote all three again, exactly, in your answer. ",
    "Begin your answer with the words \"Here are the three strings\"."
);

/// Asks for prose on both sides of one real call. The assertion is that body
/// text beside a real call survives every route, and that text the Chat or
/// Responses stream delivers after the call is in every variant's body. `Qwen4-35B-A3B-4bit-text` and
/// `Qwen4-35B-A3B-oQ4e-mtp` both end their turn (`<|im_end|>`) right after
/// `</tool_call>` whatever the prompt asks, so on those builds the prose comes
/// before the call and the after-call check has nothing to require; the test
/// prints which case it saw.
const TOOL_PROMPT: &str = concat!(
    "First say in one sentence what you are about to do, then call get_weather for Seoul, ",
    "and after the call add one more sentence saying what you are waiting for."
);

/// Whether a `<tool_call>{...}</tool_call>` the model quotes in its answer
/// with ordinary vocabulary pieces (` <`, `tool`, `_call`, `>`), not with the
/// control ids 248058 / 248059 a real call uses, is parsed as a real call.
/// It was until #3933 moved the Qwen4 tool-call delimiters to token
/// provenance (`docs/supported-models.md`, Qwen4 "Tokenizer and chat"). While
/// `true`, the quoted-marker check accepts calls whose `<tool_call>` text is
/// gone from the body and reports each such reply as a known gap; `false`
/// applies the strict check everywhere.
const BODY_TOOL_CALL_TEXT_IS_PARSED: bool = false;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Prompt {
    QuotedMarkers,
    ToolThenText,
}

impl Prompt {
    fn text(self) -> &'static str {
        match self {
            Prompt::QuotedMarkers => QUOTED_PROMPT,
            Prompt::ToolThenText => TOOL_PROMPT,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Prompt::QuotedMarkers => "quoted-markers",
            Prompt::ToolThenText => "tool-then-text",
        }
    }
}

/// Kills the server when the test ends, including on a panic.
struct Server {
    child: Child,
    log: PathBuf,
    _dir: tempfile::TempDir,
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn require_models() -> bool {
    std::env::var("MLXCEL_REQUIRE_MODELS").is_ok_and(|v| v != "0")
}

/// Skip, or fail under `MLXCEL_REQUIRE_MODELS=1`.
fn skip(reason: &str) {
    assert!(!require_models(), "MLXCEL_REQUIRE_MODELS is set: {reason}");
    eprintln!("Skipping qwen4_reply_provenance_e2e: {reason}");
}

fn model_path(value: &str) -> PathBuf {
    let as_given = PathBuf::from(value);
    if as_given.is_absolute() {
        return as_given;
    }
    let from_root = Path::new(env!("CARGO_MANIFEST_DIR")).join(value);
    if from_root.exists() || value.contains('/') {
        return from_root;
    }
    repo_model_dir(value)
}

/// Logged by the server once its listener is bound, followed by the bound
/// `http://host:port` address (`server::startup::log_endpoints`).
const LISTEN_LOG: &str = "Starting mlxcel server on ";

/// The server binds `--port 0`, so the kernel picks a free port at bind time
/// and the server announces it; a port reserved here and released before the
/// spawn could be taken by another process in between.
fn spawn_server(binary: &Path, model: &Path) -> Server {
    let dir = tempfile::tempdir().expect("server log dir");
    let log = dir.path().join("server.log");
    let out = File::create(&log).expect("server log file");
    let err = out.try_clone().expect("server log file handle");
    let mut command = Command::new(binary);
    command
        .args(["--model", &model.to_string_lossy()])
        .args(["--host", "127.0.0.1", "--port", "0"])
        .args(["--parallel", "1", "--no-cache-prompt"])
        .env("RUST_LOG", "info")
        .stdout(Stdio::from(out))
        .stderr(Stdio::from(err));
    if std::env::var_os("MLXCEL_SDPA_DETERMINISTIC").is_none() {
        command.env("MLXCEL_SDPA_DETERMINISTIC", "1");
    }
    kill_with_parent(&mut command);
    let child = command.spawn().expect("spawn mlxcel-server");
    Server {
        child,
        log,
        _dir: dir,
    }
}

/// `Drop` does not run when the test process is SIGKILLed (a CI timeout, a
/// killed `gpu-lock run`), which would leave a server holding the checkpoint's
/// GPU memory on a shared box. On Linux the kernel sends the server SIGKILL
/// when the thread that spawned it exits; libtest runs each test on its own
/// thread, which lives as long as the test does.
#[cfg(target_os = "linux")]
fn kill_with_parent(command: &mut Command) {
    use std::os::unix::process::CommandExt;

    let parent = std::process::id() as libc::pid_t;
    // SAFETY: the closure runs in the forked child before exec and calls only
    // async-signal-safe functions (`prctl`, `getppid`, `_exit`); it allocates
    // nothing and touches no locks.
    unsafe {
        command.pre_exec(move || {
            if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            // The parent may have died between fork and prctl, in which case
            // no signal will come.
            if libc::getppid() != parent {
                libc::_exit(1);
            }
            Ok(())
        });
    }
}

#[cfg(not(target_os = "linux"))]
fn kill_with_parent(_command: &mut Command) {}

fn server_log(server: &Server) -> String {
    std::fs::read_to_string(&server.log).unwrap_or_default()
}

/// The base URL the server announced for its bound listener, once it has.
fn announced_base(log: &str) -> Option<String> {
    let line = log.lines().find_map(|line| {
        line.split_once(LISTEN_LOG)
            .map(|(_, address)| address.trim().to_string())
    })?;
    // Strip any ANSI colour codes a log formatter appended.
    let address: String = line
        .split('\u{1b}')
        .next()
        .unwrap_or_default()
        .trim()
        .to_string();
    address.starts_with("http://").then_some(address)
}

/// Wait for the server to announce its address and answer `/v1/models`, and
/// return the base URL.
async fn wait_for_health(client: &reqwest::Client, server: &mut Server) -> String {
    let deadline = Instant::now() + Duration::from_secs(1200);
    while Instant::now() < deadline {
        if let Some(status) = server.child.try_wait().expect("poll mlxcel-server") {
            panic!(
                "mlxcel-server exited during startup ({status}); log:\n{}",
                server_log(server)
            );
        }
        let Some(base) = announced_base(&server_log(server)) else {
            tokio::time::sleep(Duration::from_millis(500)).await;
            continue;
        };
        // The client has no default timeout, so a server that accepts the
        // connection but never answers would otherwise hold this probe, and
        // the deadline above, forever.
        let probe = client
            .get(format!("{base}/v1/models"))
            .timeout(Duration::from_secs(10))
            .send()
            .await;
        if let Ok(response) = probe
            && response.status().is_success()
        {
            return base;
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
    panic!(
        "mlxcel-server did not become healthy in 20 minutes; log:\n{}",
        server_log(server)
    );
}

async fn post(
    client: &reqwest::Client,
    base: &str,
    route: Route,
    body: &serde_json::Value,
) -> String {
    let response = client
        .post(format!("{base}{}", route.path()))
        .json(body)
        .timeout(Duration::from_secs(1800))
        .send()
        .await
        .unwrap_or_else(|err| panic!("{} request failed: {err}", route.path()));
    let status = response.status();
    let text = response.text().await.expect("reply body");
    assert!(
        status.is_success(),
        "{} returned {status}: {text}",
        route.path()
    );
    text
}

fn dump(name: &str, raw: &str) {
    if let Some(dir) = std::env::var_os("MLXCEL_QWEN4_E2E_DUMP_DIR") {
        let dir = PathBuf::from(dir);
        std::fs::create_dir_all(&dir).expect("dump dir");
        std::fs::write(dir.join(name), raw).expect("dump reply");
    }
}

fn variant_label(route: Route, stream: bool) -> String {
    format!("{route:?}/{}", if stream { "stream" } else { "non-stream" })
}

/// Structural checks for one condition, run on every variant. Returns the
/// failures rather than panicking, so one run reports every condition, and
/// whether the reply hit the known body tool-call gap.
fn check_structure(prompt: Prompt, effort: Effort, reply: &Reply) -> (Vec<String>, bool) {
    let mut failures = Vec::new();
    let mut known_gap = false;
    if reply.truncated {
        failures
            .push("the reply hit the token limit; raise MLXCEL_QWEN4_E2E_MAX_TOKENS".to_string());
    }
    match prompt {
        Prompt::QuotedMarkers => {
            // Effort off primes `<think></think>`, so everything the model
            // writes is body; effort high writes the explanation in reasoning.
            let (channel, text) = match effort {
                Effort::Off => ("body", &reply.body),
                Effort::High => ("reasoning", &reply.reasoning),
            };
            for marker in ["<think>", "</think>"] {
                if !text.contains(marker) {
                    failures.push(format!("quoted {marker:?} is missing from the {channel}"));
                }
            }
            // A quote the parser turned into a call loses its text, so the
            // example still standing in the reasoning shows that no call came
            // from there.
            if effort == Effort::High && !reply.reasoning.contains("<tool_call>") {
                failures
                    .push("the quoted <tool_call> example is missing from the reasoning".into());
            }
            if !reply.calls.is_empty() {
                let body_quote_parsed = BODY_TOOL_CALL_TEXT_IS_PARSED
                    && !reply.body.contains("<tool_call>")
                    && reply.calls.iter().all(|(name, _)| name == "get_weather");
                if body_quote_parsed {
                    known_gap = true;
                } else {
                    failures.push(format!(
                        "the quoted example produced tool calls {:?}",
                        reply.calls
                    ));
                }
            } else if effort == Effort::Off && !reply.body.contains("<tool_call>") {
                failures.push("the quoted <tool_call> example is missing from the body".into());
            }
        }
        Prompt::ToolThenText => {
            let weather = reply.calls.iter().filter(|(name, _)| name == "get_weather");
            if weather.count() != 1 || reply.calls.len() != 1 {
                failures.push(format!(
                    "expected exactly one get_weather call, got {:?}",
                    reply.calls
                ));
            }
            for (name, args) in &reply.calls {
                if !args["city"].is_string() {
                    failures.push(format!(
                        "tool call {name} has no string `city` argument: {args}"
                    ));
                }
            }
            if reply.body.trim().is_empty() {
                failures.push("no body text beside the tool call".to_string());
            }
        }
    }
    (failures, known_gap)
}

async fn run_condition(
    client: &reqwest::Client,
    base: &str,
    prompt: Prompt,
    effort: Effort,
    max_tokens: u32,
) -> Vec<String> {
    let condition = format!("{} / effort {}", prompt.label(), effort.label());
    let mut variants: Vec<(String, Reply)> = Vec::new();
    let mut after_call: Vec<(String, String)> = Vec::new();
    for route in Route::ALL {
        for stream in [false, true] {
            let label = variant_label(route, stream);
            let body = request_body(route, prompt.text(), effort, stream, max_tokens);
            let started = Instant::now();
            let raw = post(client, base, route, &body).await;
            dump(
                &format!("{}-{}-{label}.txt", prompt.label(), effort.label()).replace('/', "-"),
                &raw,
            );
            let reply = normalize(route, stream, &raw);
            if let Some(after) = text_after_call(route, stream, &raw) {
                after_call.push((label.clone(), after));
            }
            eprintln!("[{condition}] {label} in {:.1?}", started.elapsed());
            variants.push((label, reply));
        }
    }

    let (reference_label, reference) = &variants[0];
    eprintln!("[{condition}] tuple ({reference_label}):");
    eprintln!("  body      = {:?}", reference.body);
    eprintln!("  reasoning = {:?}", reference.reasoning);
    eprintln!("  calls     = {:?}", reference.calls);

    let mut failures = Vec::new();
    for (label, reply) in &variants[1..] {
        if reply != reference {
            eprintln!("[{condition}] {label} DIVERGES:");
            eprintln!("  body      = {:?}", reply.body);
            eprintln!("  reasoning = {:?}", reply.reasoning);
            eprintln!("  calls     = {:?}", reply.calls);
            failures.push(format!(
                "[{condition}] {label} differs from {reference_label}"
            ));
        }
    }
    if failures.is_empty() {
        eprintln!("[{condition}] all six variants agree");
    }
    // Structure is checked on every variant, so a divergent one is judged too.
    let mut gap_variants = Vec::new();
    for (label, reply) in &variants {
        let (structural, known_gap) = check_structure(prompt, effort, reply);
        for failure in structural {
            failures.push(format!("[{condition}] {label}: {failure}"));
        }
        if known_gap {
            gap_variants.push(label.as_str());
        }
    }
    if prompt == Prompt::ToolThenText {
        failures.extend(check_text_after_call(&condition, &variants, &after_call));
    }
    if !gap_variants.is_empty() {
        eprintln!(
            "[{condition}] KNOWN GAP (BODY_TOOL_CALL_TEXT_IS_PARSED): a tool call quoted in the \
             body was parsed as a call on {}",
            gap_variants.join(", ")
        );
    }
    failures
}

/// Text the Chat or Responses stream delivered after the real call must be in
/// every variant's body, streamed and non-streamed. Those streams carry text
/// and call deltas in generation order (see `normalize::text_after_call`);
/// the longest such text is the reference.
fn check_text_after_call(
    condition: &str,
    variants: &[(String, Reply)],
    after_call: &[(String, String)],
) -> Vec<String> {
    let Some((source, after)) = after_call
        .iter()
        .map(|(label, text)| (label, text.trim()))
        .max_by_key(|(_, text)| text.len())
        .filter(|(_, text)| !text.is_empty())
    else {
        eprintln!(
            "[{condition}] no text after the real call on any route: the model ended its turn \
             right after </tool_call>"
        );
        return Vec::new();
    };
    eprintln!("[{condition}] text after the call ({source}) = {after:?}");
    variants
        .iter()
        .filter(|(_, reply)| !reply.body.contains(after))
        .map(|(label, _)| {
            format!("[{condition}] {label}: the body lacks the text {source} shows after the call")
        })
        .collect()
}

#[tokio::test]
#[ignore = "requires the mlxcel-server binary and a Qwen4 checkpoint (MLXCEL_QWEN4_E2E_MODEL)"]
async fn qwen4_reply_provenance_agrees_across_routes() {
    let Some(value) = std::env::var_os("MLXCEL_QWEN4_E2E_MODEL") else {
        return skip("MLXCEL_QWEN4_E2E_MODEL is unset");
    };
    let model = model_path(&value.to_string_lossy());
    if !model.join("config.json").exists() {
        return skip(&format!("no checkpoint at {}", model.display()));
    }
    let (binary, report) = resolve_repo_binary("mlxcel-server");
    if !binary.exists() {
        return skip(&format!("mlxcel-server binary not found:\n{report}"));
    }
    let max_tokens = std::env::var("MLXCEL_QWEN4_E2E_MAX_TOKENS")
        .ok()
        .map(|v| v.parse().expect("MLXCEL_QWEN4_E2E_MAX_TOKENS is a number"))
        .unwrap_or(DEFAULT_MAX_TOKENS);

    let mut server = spawn_server(&binary, &model);
    let client = mlxcel::http_tls::client();
    let base = wait_for_health(&client, &mut server).await;
    let log = server_log(&server);
    assert!(
        log.contains(ENCODER_LOG),
        "the Qwen4 data-segment encoder is not attached, so the control-id path is off; log:\n{log}"
    );
    eprintln!("model {} (max_tokens {max_tokens})", model.display());

    let mut failures = Vec::new();
    for prompt in [Prompt::QuotedMarkers, Prompt::ToolThenText] {
        for effort in [Effort::Off, Effort::High] {
            failures.extend(run_condition(&client, &base, prompt, effort, max_tokens).await);
        }
    }
    assert!(
        failures.is_empty(),
        "{} failure(s):\n{}",
        failures.len(),
        failures.join("\n")
    );
}
