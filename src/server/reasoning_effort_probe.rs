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

//! Which `reasoning_effort` levels the loaded chat template accepts
//! (issue #3886).
//!
//! llama.cpp b11944 and later report `reasoning_effort_levels` and
//! `reasoning_effort_rejected` in `/props` `chat_template_caps`; clients such
//! as AI:GO read the rejected list and stop offering those levels. mlxcel
//! derives the same two lists by sending one synthetic request per candidate
//! level through [`prepare_chat_request`], the path a real chat request takes.
//! Rendering `reasoning_effort=<level>` straight into the template would
//! predict the wrong thing: mlxcel maps `none` to `enable_thinking=false`,
//! renames the kwarg for `reasoning_strength` templates, and clamps levels for
//! the native Kimi K3 and DeepSeek-V4 renderers before the template sees it.

use super::chat_request::{as_capability_probe, prepare_chat_request};
use super::chat_template::{ChatTemplateProcessor, template_rejection_message};
use super::chat_template_kwargs::ChatTemplateKwargs;
use super::types::ChatCompletionRequest;

/// The candidate levels, in llama.cpp's report order.
pub(crate) const REASONING_EFFORT_CANDIDATES: [&str; 7] =
    ["none", "minimal", "low", "medium", "high", "xhigh", "max"];

/// The partition of [`REASONING_EFFORT_CANDIDATES`] by whether a request with
/// that level is refused by the template. Both lists keep candidate order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ReasoningEffortSupport {
    pub(crate) levels: Vec<&'static str>,
    pub(crate) rejected: Vec<&'static str>,
}

/// Probe every candidate level against `processor` with the live
/// server-default kwargs.
///
/// Returns `None` when the same request without any `reasoning_effort` already
/// fails, since no level can then be told apart from the baseline failure.
/// A level counts as rejected only when preparation fails with a template
/// refusal ([`template_rejection_message`]), which is what the chat route
/// answers with HTTP 400. Any other preparation error is not a refusal the
/// route would report, so the level stays in `levels`.
pub(crate) async fn probe_reasoning_effort_support(
    processor: &ChatTemplateProcessor,
    server_default_kwargs: Option<&ChatTemplateKwargs>,
) -> Option<ReasoningEffortSupport> {
    let baseline = probe_request(None)?;
    if let Err(err) = prepare(processor, &baseline, server_default_kwargs).await {
        tracing::debug!("reasoning_effort probe skipped, baseline request fails: {err:#}");
        return None;
    }

    let mut support = ReasoningEffortSupport {
        levels: Vec::new(),
        rejected: Vec::new(),
    };
    for level in REASONING_EFFORT_CANDIDATES {
        let request = probe_request(Some(level))?;
        match prepare(processor, &request, server_default_kwargs).await {
            Ok(()) => support.levels.push(level),
            Err(err) if template_rejection_message(&err).is_some() => support.rejected.push(level),
            Err(err) => {
                tracing::debug!(
                    "reasoning_effort probe: level {level} failed without a template refusal: {err:#}"
                );
                support.levels.push(level);
            }
        }
    }
    Some(support)
}

/// One user message `"hi"` and, optionally, a top-level `reasoning_effort`.
fn probe_request(level: Option<&str>) -> Option<ChatCompletionRequest> {
    let mut body = serde_json::json!({
        "model": "",
        "messages": [{"role": "user", "content": "hi"}],
    });
    if let Some(level) = level {
        body["reasoning_effort"] = serde_json::Value::from(level);
    }
    serde_json::from_value(body)
        .inspect_err(|err| tracing::debug!("reasoning_effort probe request did not build: {err}"))
        .ok()
}

async fn prepare(
    processor: &ChatTemplateProcessor,
    request: &ChatCompletionRequest,
    server_default_kwargs: Option<&ChatTemplateKwargs>,
) -> anyhow::Result<()> {
    // The preparation future is large in debug builds; keep it on the heap.
    as_capability_probe(Box::pin(prepare_chat_request(
        processor,
        request,
        server_default_kwargs,
    )))
    .await
    .map(drop)
}

#[cfg(test)]
#[path = "reasoning_effort_probe_tests.rs"]
mod tests;
