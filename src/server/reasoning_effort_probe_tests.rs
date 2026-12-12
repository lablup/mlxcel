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

//! Probe-level tests for issue #3886. The `/props` wire shape is covered in
//! `routes/props_tests.rs`.

use std::sync::{Arc, Mutex};

use super::{REASONING_EFFORT_CANDIDATES, ReasoningEffortSupport, probe_reasoning_effort_support};
use crate::server::chat_request::prepare_chat_request;
use crate::server::chat_template::ChatTemplateProcessor;
use crate::server::chat_template_kwargs::ChatTemplateKwargs;
use crate::server::types::ChatCompletionRequest;

const QWEN4_TEMPLATE: &str = include_str!("../../tests/fixtures/qwen4_moe/chat_template.jinja");

/// Accepts exactly the levels a server-default kwarg lists.
const ALLOWLIST_TEMPLATE: &str = "{% if reasoning_effort is defined and reasoning_effort not in allowed_efforts %}{{ raise_exception('effort ' ~ reasoning_effort ~ ' refused') }}{% endif %}{% for m in messages %}{{ m.content }}{% endfor %}";

#[tokio::test]
async fn qwen4_template_rejects_the_levels_its_allowlist_lacks() {
    let processor = ChatTemplateProcessor::with_template(QWEN4_TEMPLATE.to_string());
    let support = probe_reasoning_effort_support(&processor, None)
        .await
        .expect("the Qwen 4 template renders a request without a level");
    assert_eq!(
        support,
        ReasoningEffortSupport {
            levels: vec!["none", "low", "high", "xhigh"],
            rejected: vec!["minimal", "medium", "max"],
        }
    );
}

#[tokio::test]
async fn live_server_default_kwargs_change_the_answer() {
    let processor = ChatTemplateProcessor::with_template(ALLOWLIST_TEMPLATE.to_string());
    let kwargs = |levels: &[&str]| {
        let mut map = serde_json::Map::new();
        map.insert("allowed_efforts".to_string(), serde_json::json!(levels));
        ChatTemplateKwargs::from_json_object(map)
    };

    let narrow = probe_reasoning_effort_support(&processor, Some(&kwargs(&["low", "high"])))
        .await
        .expect("probeable");
    // `none` never reaches the template as a level: it maps to
    // `enable_thinking=false`, so this template has nothing to refuse.
    assert_eq!(narrow.levels, vec!["none", "low", "high"]);
    let wide = probe_reasoning_effort_support(&processor, Some(&kwargs(&["low", "medium"])))
        .await
        .expect("probeable");
    assert_eq!(wide.levels, vec!["none", "low", "medium"]);
    assert_eq!(
        wide.rejected,
        vec!["minimal", "high", "xhigh", "max"],
        "the second call must see the new kwargs, not a cached answer"
    );
}

#[tokio::test]
async fn no_level_handling_accepts_every_candidate() {
    let processor = ChatTemplateProcessor::with_template("ok".to_string());
    let support = probe_reasoning_effort_support(&processor, None)
        .await
        .expect("probeable");
    assert_eq!(support.levels, REASONING_EFFORT_CANDIDATES.to_vec());
    assert!(support.rejected.is_empty());
}

#[tokio::test]
async fn a_template_that_refuses_the_baseline_is_not_probed() {
    let processor =
        ChatTemplateProcessor::with_template("{{ raise_exception('never') }}".to_string());
    assert_eq!(probe_reasoning_effort_support(&processor, None).await, None);
}

/// Log sink shared between the subscriber and the assertion.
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
    fn rejection_lines(&self) -> usize {
        String::from_utf8_lossy(&self.0.lock().expect("log buffer"))
            .lines()
            .filter(|line| line.contains("Chat template rejected the request"))
            .count()
    }
}

#[test]
fn probes_do_not_log_the_info_rejection_line() {
    // Callsite interest is process-wide, so a test running in parallel can
    // leave these callsites disabled for a scoped subscriber. Run the check in
    // a child process where it is the only test, as `embedding_worker_tests`
    // does for the same reason.
    const CHILD: &str = "MLXCEL_REASONING_EFFORT_PROBE_LOG_TEST_CHILD";
    if std::env::var_os(CHILD).is_none() {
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
        return;
    }

    let log = CapturedLog::default();
    let subscriber = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::INFO)
        .with_writer(log.clone())
        .with_ansi(false)
        .finish();
    let _guard = tracing::subscriber::set_default(subscriber);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("runtime");
    let processor = ChatTemplateProcessor::with_template(QWEN4_TEMPLATE.to_string());

    let support = runtime
        .block_on(probe_reasoning_effort_support(&processor, None))
        .expect("probeable");
    assert_eq!(support.rejected.len(), 3);
    assert_eq!(log.rejection_lines(), 0, "probe renders must stay quiet");

    // The same refusal from a real request still logs, so the zero above is
    // the probe scope at work and not a subscriber that captured nothing.
    let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "",
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning_effort": "medium",
    }))
    .expect("request");
    let refused = runtime.block_on(Box::pin(prepare_chat_request(&processor, &request, None)));
    assert!(refused.is_err());
    assert_eq!(log.rejection_lines(), 1);
}
