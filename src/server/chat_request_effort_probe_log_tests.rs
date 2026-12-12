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

//! The `reasoning_effort` probe behind `/props` (issue #3886) must not log the
//! per-request INFO rejection line or the WARN render-fallback lines: no client
//! sent those requests, and `/props` runs eight of them per call.
//!
//! Callsite interest is process-wide, so a scoped subscriber can miss events
//! while other tests run in parallel. Each test re-runs itself in a child
//! process where it is the only test, as `embedding_worker_tests` does, and
//! each pairs its zero with a real request that does log, so a subscriber that
//! captured nothing cannot pass.

use std::path::PathBuf;
use std::sync::{Arc, Mutex, mpsc};

use super::{prepare_chat_request, probe_reasoning_effort_support};
use crate::server::chat_template::ChatTemplateProcessor;
use crate::server::config::ServerConfig;
use crate::server::types::ChatCompletionRequest;
use crate::server::{AppState, ModelProvider};
use crate::tokenizer::MlxcelTokenizer;

const CHILD: &str = "MLXCEL_REASONING_EFFORT_PROBE_LOG_TEST_CHILD";
const QWEN4_TEMPLATE: &str = include_str!("../../tests/fixtures/qwen4_moe/chat_template.jinja");
/// Fails inside the engine (an unknown filter), not through
/// `raise_exception`, so preparation falls back to the plain prompt.
const FALLBACK_TEMPLATE: &str =
    "{% for m in messages %}{{ m.content | no_such_filter }}{% endfor %}";
const REJECTION_LINE: &str = "Chat template rejected the request";
const FALLBACK_LINE: &str = "using fallback";

/// Re-run the calling test alone in a child process. Returns `true` in the
/// parent, which has nothing left to do.
fn ran_in_child() -> bool {
    if std::env::var_os(CHILD).is_some() {
        return false;
    }
    let test_name = std::thread::current();
    let output = std::process::Command::new(std::env::current_exe().expect("test binary"))
        .args(["--exact", test_name.name().expect("libtest thread name")])
        .env(CHILD, "1")
        .output()
        .expect("run isolated log test");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success() && stdout.contains("1 passed"),
        "log test failed:\n{stdout}\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    true
}

#[derive(Clone, Default)]
struct CapturedLog(Arc<Mutex<Vec<u8>>>);

struct CapturedWriter(Arc<Mutex<Vec<u8>>>);

impl std::io::Write for CapturedWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().expect("log buffer").extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for CapturedLog {
    type Writer = CapturedWriter;
    fn make_writer(&'a self) -> CapturedWriter {
        CapturedWriter(Arc::clone(&self.0))
    }
}

impl CapturedLog {
    /// Lines at INFO or above (the subscriber's level) containing `needle`.
    fn count(&self, needle: &str) -> usize {
        String::from_utf8_lossy(&self.0.lock().expect("log buffer"))
            .lines()
            .filter(|line| line.contains(needle))
            .count()
    }
}

fn capture_info() -> (CapturedLog, tracing::subscriber::DefaultGuard) {
    let log = CapturedLog::default();
    let subscriber = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::INFO)
        .with_writer(log.clone())
        .with_ansi(false)
        .finish();
    (log, tracing::subscriber::set_default(subscriber))
}

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("runtime")
}

fn real_request() -> ChatCompletionRequest {
    serde_json::from_value(serde_json::json!({
        "model": "",
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning_effort": "medium",
    }))
    .expect("request")
}

#[test]
fn probe_refusals_stay_quiet_while_a_real_refusal_still_logs() {
    if ran_in_child() {
        return;
    }
    let (log, _guard) = capture_info();
    let rt = runtime();
    let processor = ChatTemplateProcessor::with_template(QWEN4_TEMPLATE.to_string());

    let support = rt
        .block_on(probe_reasoning_effort_support(&processor, None))
        .expect("probeable");
    assert_eq!(support.rejected, vec!["minimal", "medium", "max"]);
    assert_eq!(log.count(REJECTION_LINE), 0, "probe refusals must not log");
    assert_eq!(log.count(FALLBACK_LINE), 0, "probe renders must not warn");

    let refused = rt.block_on(Box::pin(prepare_chat_request(
        &processor,
        &real_request(),
        None,
    )));
    assert!(refused.is_err());
    assert_eq!(log.count(REJECTION_LINE), 1, "a real refusal still logs");
}

#[test]
fn props_probing_a_template_that_falls_back_logs_no_warning() {
    if ran_in_child() {
        return;
    }
    let (log, _guard) = capture_info();
    let rt = runtime();
    let (options_tx, _options_rx) = mpsc::channel();
    let provider = Arc::new(ModelProvider::recording_for_route_tests(options_tx));
    let batch_metrics = provider.batch_metrics().clone();
    let state = AppState::new(
        provider,
        ServerConfig::default(),
        ChatTemplateProcessor::with_template(FALLBACK_TEMPLATE.to_string()),
        MlxcelTokenizer::stub(),
        PathBuf::from("effort-probe-log-test-model"),
        batch_metrics,
    );

    let body = rt
        .block_on(crate::server::routes::props::props(axum::extract::State(
            state.clone(),
        )))
        .0;
    // A fallback is not a refusal, so the probe still answers.
    assert_eq!(
        body["chat_template_caps"]["reasoning_effort_rejected"],
        serde_json::json!([])
    );
    assert_eq!(log.count(FALLBACK_LINE), 0, "/props probing must not warn");

    let fell_back = rt.block_on(Box::pin(prepare_chat_request(
        &state.chat_template,
        &real_request(),
        None,
    )));
    assert!(
        fell_back.is_ok(),
        "an engine failure falls back, not refuses"
    );
    assert_eq!(log.count(FALLBACK_LINE), 1, "a real fallback still warns");
}
