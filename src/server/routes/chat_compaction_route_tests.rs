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

//! Router tests with real prompt rendering and a scripted generation worker.

use std::path::PathBuf;
use std::sync::{Arc, mpsc};
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode, header};
use serde_json::{Value, json};
use tower::ServiceExt;

use crate::server::model_provider::{ScriptedAdmission, ScriptedStreamHandle};
use crate::server::responses_compaction::SUMMARY_INSTRUCTION;
use crate::server::{
    AppState, ChatTemplateProcessor, ModelProvider, ServerConfig, ServerGenerateOptions, create_app,
};
use crate::tokenizer::MlxcelTokenizer;

const CHAT: &str = "/v1/chat/completions";
const MESSAGES: &str = "/v1/messages";
const MODEL: &str = "chat-compaction-test-model";
const TEMPLATE: &str = concat!(
    "{% for m in messages %}<|{{m.role}}|>{{m.content}}",
    "{% if m.tool_calls is defined and m.tool_calls %}{{m.tool_calls | tojson}}{% endif %}",
    "{% if m.tool_call_id is defined %}{{m.tool_call_id}}{% endif %}",
    "{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}",
);
const HANDOFF: &str = "short handoff";
const ANSWER: &str = "final answer";

struct Harness {
    app: Router,
    state: AppState,
    handle: ScriptedStreamHandle,
    prompts: mpsc::Receiver<String>,
    options: mpsc::Receiver<ServerGenerateOptions>,
}

impl Harness {
    fn new(window: usize) -> Self {
        Self::with_template(window, TEMPLATE, false)
    }

    fn with_template(window: usize, template: &str, cache: bool) -> Self {
        Self::with_config(window, template, cache, ServerConfig::default())
    }

    fn with_config(window: usize, template: &str, cache: bool, config: ServerConfig) -> Self {
        Self::with_worker(window, template, cache, config, None)
    }

    fn with_worker(
        window: usize,
        template: &str,
        cache: bool,
        config: ServerConfig,
        admission: Option<ScriptedAdmission>,
    ) -> Self {
        let (options_tx, options) = mpsc::channel();
        let (prompt_tx, prompts) = mpsc::channel();
        let (provider, handle) = match admission {
            Some(admission) => ModelProvider::scripted_streaming_for_admission_tests(
                options_tx, prompt_tx, admission,
            ),
            None => ModelProvider::scripted_streaming_for_route_tests_with_prompts(
                options_tx, prompt_tx,
            ),
        };
        let metrics = provider.batch_metrics().clone();
        // Model/runtime window, with no configured --ctx-size.
        metrics.publish_runtime_context_geometry(window, None);
        let state = AppState::new(
            Arc::new(provider),
            config,
            ChatTemplateProcessor::with_template(template.to_string()),
            MlxcelTokenizer::stub_all_byte_fallback(),
            PathBuf::from(MODEL),
            metrics,
        );
        let mut state = state.with_prompt_cache(
            cache.then(|| Arc::new(crate::server::prompt_cache::PromptCacheStore::new())),
        );
        if cache {
            state.reasoning_echo = Arc::new(
                crate::server::reasoning_echo::ReasoningEchoStore::new(1024 * 1024, 16),
            );
        }
        Self {
            app: create_app(state.clone()),
            state,
            handle,
            prompts,
            options,
        }
    }

    async fn post(&self, route: &str, body: &Value, generations: &[&str]) -> (StatusCode, String) {
        for text in generations {
            self.handle.token(text);
            self.handle.finish();
        }
        let request = Request::post(route)
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        tokio::time::timeout(Duration::from_secs(5), async {
            let response = self.app.clone().oneshot(request).await.unwrap();
            let status = response.status();
            let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
                .await
                .unwrap();
            (status, String::from_utf8(bytes.to_vec()).unwrap())
        })
        .await
        .expect("route did not finish")
    }

    async fn worker_cancellation(&self, index: usize) -> Arc<std::sync::atomic::AtomicBool> {
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                if let Some(flag) = self.handle.cancellation_flag(index) {
                    return flag;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("request reached the worker before the SSE headers")
    }

    fn drain_prompts(&self) -> Vec<String> {
        self.prompts.try_iter().collect()
    }
}

fn history(route: &str, stream: bool, recent: usize) -> Value {
    let mut body = json!({
        "model": MODEL,
        "max_tokens": 64,
        "stream": stream,
        "messages": [
            {"role": "user", "content": format!("old question {}", "x".repeat(300))},
            {"role": "assistant", "content": format!("old answer {}", "y".repeat(300))},
            {"role": "user", "content": format!("latest question {}", "z".repeat(recent))},
        ]
    });
    if route == CHAT {
        body["messages"]
            .as_array_mut()
            .unwrap()
            .insert(0, json!({"role": "system", "content": "keep system"}));
    } else {
        body["system"] = json!([{"type": "text", "text": "keep system"}]);
    }
    body
}

fn trigger(body: &mut Value, threshold: usize) {
    body["context_management"] = json!([{"type": "compaction", "compact_threshold": threshold}]);
}

fn assert_reply(route: &str, stream: bool, reply: &str) {
    assert!(!reply.contains(HANDOFF), "{reply}");
    assert!(!reply.contains("compaction"), "{reply}");
    if stream {
        if route == CHAT {
            assert!(reply.contains("chat.completion.chunk"), "{reply}");
            assert!(reply.contains("data: [DONE]"), "{reply}");
        } else {
            assert!(reply.contains("event: message_start"), "{reply}");
            assert!(reply.contains("event: message_stop"), "{reply}");
        }
        assert!(reply.contains(ANSWER), "{reply}");
    } else {
        let json: Value = serde_json::from_str(reply).unwrap();
        if route == CHAT {
            assert_eq!(json["object"], "chat.completion");
            assert_eq!(json["choices"][0]["message"]["content"], ANSWER);
            assert_eq!(json["usage"]["completion_tokens"], 1);
        } else {
            assert_eq!(json["type"], "message");
            assert_eq!(json["content"][0]["text"], ANSWER);
            assert_eq!(json["usage"]["output_tokens"], 1);
        }
    }
}

#[tokio::test]
async fn overflow_and_explicit_threshold_compact_on_both_wire_formats() {
    for route in [CHAT, MESSAGES] {
        for stream in [false, true] {
            for early in [false, true] {
                let h = Harness::new(2048);
                let mut body = history(route, stream, if early { 0 } else { 1500 });
                if early {
                    trigger(&mut body, 500);
                }
                let (status, reply) = h.post(route, &body, &[HANDOFF, ANSWER]).await;
                assert_eq!(status, StatusCode::OK, "{route}: {reply}");
                assert_reply(route, stream, &reply);
                let prompts = h.drain_prompts();
                assert_eq!(prompts.len(), 2, "{prompts:?}");
                assert!(prompts[0].contains(SUMMARY_INSTRUCTION));
                assert!(prompts[0].contains("old answer"));
                assert!(!prompts[0].contains("latest question"));
                for kept in ["keep system", HANDOFF, "latest question"] {
                    assert!(prompts[1].contains(kept), "missing {kept}: {}", prompts[1]);
                }
                assert!(!prompts[1].contains("old question"));
            }
        }
    }
}

#[tokio::test]
async fn compacted_reply_echoes_reasoning_against_submitted_history() {
    const TRACE: &str = "reasoning from the compacted reply";
    const ECHO_TEMPLATE: &str = concat!(
        "{% for m in messages %}{{ m.role }}:",
        "{{ m.reasoning_content | default('') }}{{ m.content }}\n{% endfor %}",
    );

    for route in [CHAT, MESSAGES] {
        for stream in [false, true] {
            let h = Harness::with_template(4096, ECHO_TEMPLATE, true);
            let mut body = history(route, stream, 0);
            if route == MESSAGES {
                body["thinking"] = json!({"type": "enabled", "budget_tokens": 32});
            }
            trigger(&mut body, 500);
            h.handle.token(HANDOFF);
            h.handle.finish();
            for token in ["<think>", TRACE, "</think>", ANSWER] {
                h.handle.token(token);
            }
            h.handle.finish();

            let (status, reply) = h.post(route, &body, &[]).await;
            assert_eq!(status, StatusCode::OK, "{route} stream={stream}: {reply}");
            assert!(reply.contains(TRACE), "{reply}");
            assert!(reply.contains(ANSWER), "{reply}");
            let prompts = h.drain_prompts();
            assert_eq!(prompts.len(), 2, "{prompts:?}");
            assert!(prompts[1].contains(HANDOFF), "{prompts:?}");
            assert!(!prompts[1].contains("old question"), "{prompts:?}");

            body["messages"].as_array_mut().unwrap().extend([
                json!({"role": "assistant", "content": ANSWER}),
                json!({"role": "user", "content": "follow-up question"}),
            ]);
            body["context_management"] = json!([]);
            let (status, reply) = h.post(route, &body, &["follow-up answer"]).await;
            assert_eq!(status, StatusCode::OK, "{reply}");
            let prompts = h.drain_prompts();
            assert_eq!(prompts.len(), 1, "{prompts:?}");
            assert!(prompts[0].contains("old question"), "{prompts:?}");
            assert!(prompts[0].contains(TRACE), "{prompts:?}");

            trigger(&mut body, 500);
            let (status, reply) = h.post(route, &body, &[HANDOFF, "follow-up answer"]).await;
            assert_eq!(status, StatusCode::OK, "{reply}");
            let prompts = h.drain_prompts();
            assert_eq!(prompts.len(), 2, "{prompts:?}");
            assert!(prompts[1].contains(TRACE), "{prompts:?}");
            assert!(prompts[1].contains(HANDOFF), "{prompts:?}");
        }
    }
}

#[tokio::test]
async fn disabled_and_below_threshold_dispatch_only_original_history() {
    for route in [CHAT, MESSAGES] {
        let h = Harness::new(2048);
        let mut body = history(route, false, 1500);
        body["context_management"] = json!([]);
        // The scripted worker accepts the over-window prompt. This asserts
        // the opt-out leaves the scheduler's original admission path in charge.
        let (status, reply) = h.post(route, &body, &[ANSWER]).await;
        assert_eq!(status, StatusCode::OK, "{reply}");
        let prompts = h.drain_prompts();
        assert_eq!(prompts.len(), 1);
        assert!(prompts[0].contains("old question"));
        assert!(!prompts[0].contains(SUMMARY_INSTRUCTION));

        trigger(&mut body, 500);
        let (status, reply) = h.post(route, &body, &[HANDOFF, ANSWER]).await;
        assert_eq!(status, StatusCode::OK, "{reply}");
        assert_eq!(h.drain_prompts().len(), 2);

        // Replay the original history with compaction disabled; the summary
        // cannot leak across requests on the same app.
        body["context_management"] = json!([]);
        let (status, reply) = h.post(route, &body, &[ANSWER]).await;
        assert_eq!(status, StatusCode::OK, "{reply}");
        assert_eq!(h.drain_prompts(), prompts);

        let mut body = history(route, false, 0);
        trigger(&mut body, 1000);
        let (status, reply) = h.post(route, &body, &[ANSWER]).await;
        assert_eq!(status, StatusCode::OK, "{reply}");
        let prompts = h.drain_prompts();
        assert_eq!(prompts.len(), 1);
        assert!(prompts[0].contains("old answer"));
    }
}

#[tokio::test]
async fn messages_ignores_anthropic_context_editing_object() {
    // Anthropic's own `context_management` (the context editing beta) is an
    // object that clients send unprompted; it must neither fail validation
    // nor turn compaction off.
    let edits = json!({"edits": [{"type": "clear_tool_uses_20250919"}]});
    let h = Harness::new(2048);

    let mut body = history(MESSAGES, false, 0);
    body["context_management"] = edits.clone();
    let (status, reply) = h.post(MESSAGES, &body, &[ANSWER]).await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    let prompts = h.drain_prompts();
    assert_eq!(prompts.len(), 1, "{prompts:?}");
    assert!(!prompts[0].contains(SUMMARY_INSTRUCTION));

    let mut body = history(MESSAGES, false, 1500);
    body["context_management"] = edits;
    let (status, reply) = h.post(MESSAGES, &body, &[HANDOFF, ANSWER]).await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_reply(MESSAGES, false, &reply);
    let prompts = h.drain_prompts();
    assert_eq!(prompts.len(), 2, "{prompts:?}");
    assert!(prompts[0].contains(SUMMARY_INSTRUCTION));
}

#[tokio::test]
async fn oversized_latest_turn_and_invalid_control_fail_before_sse() {
    for route in [CHAT, MESSAGES] {
        let h = Harness::new(2048);
        let mut body = history(route, true, 2200);
        let (status, reply) = h.post(route, &body, &[]).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{reply}");
        let error: Value = serde_json::from_str(&reply).unwrap();
        if route == CHAT {
            assert_eq!(error["error"]["code"], "context_length_exceeded");
        } else {
            assert_eq!(error["type"], "error");
            assert_eq!(error["error"]["type"], "invalid_request_error");
        }
        assert!(reply.contains("newest turn alone"), "{reply}");
        assert!(h.drain_prompts().is_empty());

        trigger(&mut body, 0);
        let (status, reply) = h.post(route, &body, &[]).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{reply}");
        assert!(reply.contains("compact_threshold"), "{reply}");
        assert!(h.drain_prompts().is_empty());
    }
}

#[tokio::test]
async fn empty_handoff_fails_before_the_stream_opens() {
    for route in [CHAT, MESSAGES] {
        let h = Harness::new(2048);
        let mut body = history(route, true, 0);
        trigger(&mut body, 500);
        let (status, reply) = h.post(route, &body, &[" "]).await;
        assert_eq!(status, StatusCode::BAD_GATEWAY, "{reply}");
        let error: Value = serde_json::from_str(&reply).unwrap();
        assert!(
            error["error"]["message"]
                .as_str()
                .unwrap()
                .contains("empty summary")
        );
        assert_eq!(h.drain_prompts().len(), 1, "only the summary ran");
    }
}

#[tokio::test]
async fn counters_report_original_history_even_with_an_explicit_threshold() {
    for (route, count_route) in [
        (CHAT, "/v1/chat/completions/input_tokens"),
        (MESSAGES, "/v1/messages/count_tokens"),
    ] {
        let h = Harness::new(2048);
        let mut body = history(route, false, 0);
        let (status, original) = h.post(count_route, &body, &[]).await;
        assert_eq!(status, StatusCode::OK, "{original}");
        trigger(&mut body, 1);
        let (status, managed) = h.post(count_route, &body, &[]).await;
        assert_eq!(status, StatusCode::OK, "{managed}");
        assert_eq!(managed, original);
        assert!(h.drain_prompts().is_empty());
    }
}

#[tokio::test]
async fn ordinary_requests_preserve_output_and_reasoning_limits() {
    for route in [CHAT, MESSAGES] {
        for (threshold, context_shift) in [(None, false), (Some(1), false), (Some(900), true)] {
            let h = Harness::with_config(
                1024,
                TEMPLATE,
                false,
                ServerConfig {
                    default_max_tokens: 1024,
                    context_shift,
                    ..ServerConfig::default()
                },
            );
            let mut body = json!({
                "model": MODEL, "max_tokens": 1000,
                "messages": [{"role": "user", "content": "x".repeat(700)}]
            });
            // Explicit assistant reasoning selects the raw template path,
            // whose test counter records each full prompt preparation.
            let prior = if route == CHAT {
                body["thinking_budget_tokens"] = json!(400);
                json!({"role": "assistant", "content": "prefill", "reasoning_content": "trace"})
            } else {
                body["thinking"] = json!({"type": "enabled", "budget_tokens": 400});
                json!({"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "trace"},
                    {"type": "text", "text": "prefill"}
                ]})
            };
            body["messages"].as_array_mut().unwrap().push(prior);
            if let Some(threshold) = threshold {
                trigger(&mut body, threshold);
            }
            h.handle.token(ANSWER);
            h.handle.finish_length();
            crate::server::chat_request::reset_raw_message_builds_for_test();
            let (status, reply) = h.post(route, &body, &[]).await;
            assert_eq!(status, StatusCode::OK, "{reply}");
            assert_eq!(
                crate::server::chat_request::raw_message_builds_for_test(),
                1
            );
            assert_eq!(h.drain_prompts().len(), 1);
            let options = h.options.try_recv().unwrap();
            assert_eq!(options.max_tokens, 1000);
            assert_eq!(
                options.reasoning_budget,
                crate::server::config::ReasoningBudgetOverride::Explicit(
                    crate::server::thinking_budget::ThinkingBudget::from_raw_i32(400).unwrap()
                )
            );
            let reply: Value = serde_json::from_str(&reply).unwrap();
            if route == CHAT {
                assert_eq!(reply["choices"][0]["finish_reason"], "length");
            } else {
                assert_eq!(reply["stop_reason"], "max_tokens");
            }
        }
    }
}

#[tokio::test]
async fn successful_compaction_caps_output_and_maps_anthropic_length_to_context() {
    let h = Harness::new(2048);
    let mut body = history(MESSAGES, false, 1500);
    body["max_tokens"] = json!(1000);
    h.handle.token(HANDOFF);
    h.handle.finish();
    h.handle.token(ANSWER);
    h.handle.finish_length();
    let (status, reply) = h.post(MESSAGES, &body, &[]).await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    let prompts = h.drain_prompts();
    assert_eq!(prompts.len(), 2);
    let options: Vec<_> = h.options.try_iter().collect();
    assert_eq!(options[1].max_tokens, 2048 - prompts[1].len());
    let reply: Value = serde_json::from_str(&reply).unwrap();
    assert_eq!(reply["stop_reason"], "model_context_window_exceeded");
}

#[tokio::test]
async fn messages_conversion_keeps_pending_tool_exchange_intact() {
    let h = Harness::new(2048);
    let mut body = history(MESSAGES, false, 0);
    let messages = body["messages"].as_array_mut().unwrap();
    messages.extend([
        json!({"role": "assistant", "content": [
            {"type": "tool_use", "id": "call_a", "name": "lookup", "input": {}},
            {"type": "tool_use", "id": "call_b", "name": "lookup", "input": {}},
        ]}),
        json!({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "call_a", "content": "tool evidence"}
        ]}),
    ]);
    trigger(&mut body, 500);
    let (status, reply) = h.post(MESSAGES, &body, &[HANDOFF, ANSWER]).await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    let prompts = h.drain_prompts();
    assert_eq!(prompts.len(), 2);
    assert!(!prompts[0].contains("call_a"));
    assert_eq!(prompts[1].matches("call_a").count(), 2);
    assert!(prompts[1].contains("call_b"));
    assert!(prompts[1].contains("tool evidence"));
    assert!(prompts[1].contains("latest question"));
}

#[tokio::test]
async fn overflow_folds_several_whole_turns_before_generation() {
    let h = Harness::new(2048);
    let mut messages = Vec::new();
    for turn in 0..3 {
        messages
            .push(json!({"role": "user", "content": format!("old-{turn} {}", "x".repeat(350))}));
        messages.push(json!({"role": "assistant", "content": "y".repeat(350)}));
    }
    messages.push(json!({"role": "user", "content": "latest question"}));
    let body = json!({"model": MODEL, "max_tokens": 64, "messages": messages});
    let (status, reply) = h
        .post(CHAT, &body, &[HANDOFF, HANDOFF, HANDOFF, ANSWER])
        .await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_reply(CHAT, false, &reply);
    let prompts = h.drain_prompts();
    assert_eq!(prompts.len(), 4, "{prompts:?}");
    for (turn, prompt) in prompts[..3].iter().enumerate() {
        assert!(prompt.contains(&format!("old-{turn}")));
        assert!(prompt.contains(SUMMARY_INSTRUCTION));
        assert!(prompt.len() + 512 <= 2048);
        assert_eq!(prompt.contains(HANDOFF), turn > 0);
    }
    assert!(prompts[3].contains(HANDOFF));
    assert!(prompts[3].contains("latest question"));
    assert!(!prompts[3].contains("old-"));
}

#[tokio::test]
async fn messages_keeps_closed_mixed_tool_result_message_and_its_call() {
    let h = Harness::new(2048);
    let mut body = history(MESSAGES, false, 0);
    body["messages"].as_array_mut().unwrap().extend([
        json!({"role": "assistant", "content": [
            {"type": "tool_use", "id": "call_a", "name": "lookup", "input": {}},
            {"type": "tool_use", "id": "call_b", "name": "lookup", "input": {}}
        ]}),
        json!({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "call_a", "content": "evidence one"}
        ]}),
        json!({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "call_b", "content": "evidence two"},
            {"type": "text", "text": "latest instruction"}
        ]}),
        json!({"role": "assistant", "content": "starting the answer"}),
    ]);
    trigger(&mut body, 500);
    let (status, reply) = h.post(MESSAGES, &body, &[HANDOFF, ANSWER]).await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    let prompts = h.drain_prompts();
    assert_eq!(prompts.len(), 2);
    for kept in [
        "call_a",
        "call_b",
        "evidence one",
        "evidence two",
        "latest instruction",
        "starting the answer",
    ] {
        assert!(!prompts[0].contains(kept), "{kept}: {}", prompts[0]);
        assert!(prompts[1].contains(kept), "{kept}: {}", prompts[1]);
    }
}

#[tokio::test]
async fn qwen4_summary_uses_server_thinking_settings_and_no_caller_constraints() {
    let template = include_str!("../../../tests/fixtures/qwen4_moe/chat_template.jinja");
    for nested in [false, true] {
        let h = Harness::with_template(4096, template, true);
        let mut body = history(CHAT, false, 0);
        let kwargs = json!({"enable_thinking": true, "reasoning_effort": "high"});
        if nested {
            body["extra_body"] = json!({
                "chat_template_kwargs": kwargs,
                "prompt_cache_key": "caller-cache",
                "user": "caller",
            });
        } else {
            body["chat_template_kwargs"] = kwargs;
            body["prompt_cache_key"] = json!("caller-cache");
        }
        body["stop"] = json!(["caller-stop"]);
        body["logit_bias"] = json!({"42": -3.0});
        trigger(&mut body, 500);
        let (status, reply) = h.post(CHAT, &body, &[HANDOFF, ANSWER]).await;
        assert_eq!(status, StatusCode::OK, "{reply}");
        let prompts = h.drain_prompts();
        assert_eq!(prompts.len(), 2);
        assert!(prompts[0].contains("Reasoning effort is set to off."));
        assert!(prompts[1].contains("Reasoning effort is set to high."));
        let options: Vec<_> = h.options.try_iter().collect();
        assert!(options[0].prompt_cache_ctx.is_none());
        assert!(options[0].logit_bias.is_empty());
        assert!(options[0].stop_sequences.is_none());
        assert!(options[1].prompt_cache_ctx.is_some());
        assert_eq!(
            options[1].stop_sequences.as_deref(),
            Some(&["caller-stop".to_string()][..])
        );
    }
}

#[tokio::test]
async fn prepared_prompt_survives_a_concurrent_stream_recording_reasoning() {
    use crate::server::routes::chat_generation::{ChatAdmission, prepare_chat_generation};

    let h = Harness::with_template(
        2048,
        "{% for m in messages %}{{ m.role }}:{{ m.reasoning_content | default('') }}{{ m.content }}\n{% endfor %}",
        true,
    );
    let first = json!({"model": MODEL, "stream": true, "messages": [
        {"role":"user", "content":"earlier question"}
    ]});
    let mut next: crate::server::types::ChatCompletionRequest = serde_json::from_value(json!({
        "model": MODEL, "messages": [
            first["messages"][0].clone(), {"role":"assistant", "content":"earlier answer"},
            {"role":"user", "content":"next question"}
        ]
    }))
    .unwrap();
    let live = h.state.live();
    let mut budget = Default::default();
    let (prepared, _) =
        super::prepare_chat_compaction(&h.state, &live, &mut next, &mut budget, None)
            .await
            .unwrap();
    let checked_prompt = prepared.prompt.clone();
    let checked_ids = prepared.prompt_token_ids.clone();
    for token in [
        "<think>",
        "recorded elsewhere",
        "</think>",
        "earlier answer",
    ] {
        h.handle.token(token);
    }
    h.handle.finish();
    let (status, reply) = h.post(CHAT, &first, &[]).await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    let refreshed = super::render(&h.state, &live, &next).await.unwrap();
    assert!(
        refreshed.prompt.contains("recorded elsewhere"),
        "{}",
        refreshed.prompt
    );
    let generation = prepare_chat_generation(
        &h.state,
        &next,
        Default::default(),
        ChatAdmission {
            live: live.clone(),
            budget_override: budget,
            structured: None,
        },
        Some(prepared.clone()),
    )
    .await
    .unwrap();
    assert_eq!(generation.prepared.prompt, checked_prompt);
    assert_eq!(generation.options.pre_rendered_prompt_tokens, checked_ids);
    h.drain_prompts();
    h.handle.token(ANSWER);
    h.handle.finish();
    let _response = crate::server::routes::chat::non_stream_chat_completion(
        h.state.clone(),
        live,
        &next,
        Default::default(),
        budget,
        None,
        Some(prepared),
    )
    .await
    .unwrap();
    assert_eq!(h.drain_prompts(), [checked_prompt]);
}

#[tokio::test]
async fn summary_overflow_error_reports_prompt_output_and_window_tokens() {
    use crate::server::responses_compaction::{CompactionBackend, CompactionError};
    use crate::server::types::request::ChatCompletionRequest;

    // The route reaches `summarize` only with a cached fit, so the uncached
    // overflow is asserted on the backend directly (issue #3904).
    let window = 1400;
    let h = Harness::new(window);
    let live = h.state.live();
    let template: ChatCompletionRequest =
        serde_json::from_value(history(CHAT, false, 0)).expect("chat request parses");
    // System instruction, old question and old answer: the head `compact_history`
    // would summarize for this history.
    let head: Vec<super::ChatGroup> = super::group_messages(&template.messages, None)
        .into_iter()
        .take(3)
        .collect();
    let backend = super::ChatCompactionBackend {
        state: &h.state,
        live: &live,
        template: &template,
        context: window,
        counted: Default::default(),
        fitting_summary: Default::default(),
    };
    let error = backend
        .summarize(&head)
        .await
        .expect_err("summary prompt plus budget exceeds the window");
    let message = match error {
        CompactionError::ContextLengthExceeded(message) => message,
        other => panic!("unexpected error: {other:?}"),
    };
    let pattern = fancy_regex::Regex::new(
        r"needs (\d+) prompt tokens plus (\d+) output tokens, above the (\d+)-token context window",
    )
    .expect("pattern compiles");
    let captures = pattern
        .captures(&message)
        .expect("regex matches")
        .unwrap_or_else(|| panic!("three figures missing: {message}"));
    let figure = |index: usize| {
        captures
            .get(index)
            .expect("capture group")
            .as_str()
            .parse::<usize>()
            .expect("number")
    };
    let (prompt_tokens, output_tokens, context) = (figure(1), figure(2), figure(3));
    // `auto_retry_tokens(1400, auto_summary_tokens(1400))` = 350, under the
    // default server max_tokens (512).
    assert_eq!(output_tokens, 350, "{message}");
    assert_eq!(context, window, "{message}");
    assert!(
        prompt_tokens + output_tokens > context,
        "{prompt_tokens} + {output_tokens} <= {context}: {message}"
    );
    assert!(
        h.drain_prompts().is_empty(),
        "no summary generation was dispatched"
    );
}

#[tokio::test]
async fn summary_fit_uses_the_published_kv_admission_bound() {
    let h = Harness::new(4096);
    h.state
        .batch_metrics
        .publish_prompt_admission_bound(Some(1024));
    let mut body = history(CHAT, true, 0);
    trigger(&mut body, 500);
    let (status, reply) = h.post(CHAT, &body, &[]).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{reply}");
    assert!(reply.contains("1024-token context window"), "{reply}");
    assert!(
        h.drain_prompts().is_empty(),
        "no summary or final generation was dispatched"
    );
}

#[tokio::test]
async fn dropping_stream_request_before_headers_cancels_its_summary() {
    use std::sync::atomic::Ordering;

    for route in [CHAT, MESSAGES] {
        let h = Harness::new(4096);
        let mut body = history(route, true, 0);
        trigger(&mut body, 500);
        let request = Request::post(route)
            .header(header::CONTENT_TYPE, "application/json")
            .header("x-conversation-id", "existing")
            .body(Body::from(body.to_string()))
            .unwrap();
        let installed = h.state.stream_sessions.create_or_replace("existing", None);
        let task = tokio::spawn(h.app.clone().oneshot(request));
        let summary = h.worker_cancellation(0).await;
        assert!(h.drain_prompts()[0].contains(SUMMARY_INSTRUCTION));
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled());
        assert!(summary.load(Ordering::Acquire));
        assert!(!installed.is_cancelled());
        h.handle.finish();
    }
}

fn add_latest_image(route: &str, body: &mut Value) {
    const PNG: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO2N1ekAAAAASUVORK5CYII=";
    let media = if route == CHAT {
        json!({"type":"image_url", "image_url":{"url":format!("data:image/png;base64,{PNG}")}})
    } else {
        json!({"type":"image", "source":{"type":"base64","media_type":"image/png","data":PNG}})
    };
    let last = body["messages"].as_array_mut().unwrap().last_mut().unwrap();
    last["content"] = json!([{"type":"text","text":"describe the image"}, media]);
}

#[derive(Clone, Copy, Debug)]
enum PendingStage {
    TextSummary,
    MediaRetrySummary,
    MediaRetryCount,
    MemoryAdmission,
}

async fn assert_pending_stream_cancelled(stage: PendingStage) {
    use std::sync::atomic::Ordering;

    for route in [CHAT, MESSAGES] {
        for replace in [false, true] {
            let media = matches!(
                stage,
                PendingStage::MediaRetrySummary | PendingStage::MediaRetryCount
            );
            let memory = matches!(stage, PendingStage::MemoryAdmission);
            let admission = match stage {
                PendingStage::TextSummary => None,
                PendingStage::MediaRetrySummary | PendingStage::MediaRetryCount => {
                    Some(ScriptedAdmission::Expanded(4097))
                }
                PendingStage::MemoryAdmission => Some(ScriptedAdmission::Memory),
            };
            let mut h =
                Harness::with_worker(4096, TEMPLATE, false, ServerConfig::default(), admission);
            if media {
                h.app = create_app(h.state.clone().with_media_support(
                    crate::server::state::ModelMediaSupport {
                        image: true,
                        ..Default::default()
                    },
                ));
            }

            let post = |body: Value| {
                Request::post(route)
                    .header(header::CONTENT_TYPE, "application/json")
                    .header("x-conversation-id", "existing")
                    .body(Body::from(body.to_string()))
                    .unwrap()
            };
            let installed = h.state.stream_sessions.create_or_replace("existing", None);
            let mut body = history(route, true, 0);
            if media {
                add_latest_image(route, &mut body);
            } else if !memory {
                trigger(&mut body, 500);
            }
            let original = tokio::spawn(h.app.clone().oneshot(post(body)));
            let stop_at_count = matches!(stage, PendingStage::MediaRetryCount);
            let job_index = if media {
                let overflow = h.worker_cancellation(0).await;
                let count = h.worker_cancellation(1).await;
                assert!(overflow.load(Ordering::Acquire));
                assert!(!h.options.try_recv().unwrap().count_prompt_only);
                if stop_at_count {
                    1
                } else {
                    assert!(!count.load(Ordering::Acquire));
                    h.handle.finish();
                    2
                }
            } else {
                0
            };
            let cancelled = h.worker_cancellation(job_index).await;
            let prompts = h.drain_prompts();
            assert_eq!(prompts.len(), job_index + 1);
            assert_eq!(
                prompts[job_index].contains(SUMMARY_INSTRUCTION),
                !memory && !stop_at_count,
            );
            let jobs: Vec<_> = h.options.try_iter().collect();
            assert_eq!(jobs.len(), if media && !stop_at_count { 2 } else { 1 });
            assert_eq!(jobs[0].count_prompt_only, media);
            assert_eq!(jobs.last().unwrap().count_prompt_only, stop_at_count);
            assert!(!cancelled.load(Ordering::Acquire));
            assert!(!original.is_finished());

            let replacement = if replace {
                let mut next = history(route, true, 0);
                next["context_management"] = json!([]);
                Some(tokio::spawn(h.app.clone().oneshot(post(next))))
            } else {
                let response = h
                    .app
                    .clone()
                    .oneshot(
                        Request::delete("/v1/stream?conv_id=existing")
                            .body(Body::empty())
                            .unwrap(),
                    )
                    .await
                    .unwrap();
                assert_eq!(response.status(), StatusCode::NO_CONTENT);
                None
            };

            // Keep the original HTTP request alive and the worker blocked until
            // the cancellation response and worker flag have both been observed.
            let response = tokio::time::timeout(Duration::from_secs(5), original)
                .await
                .unwrap_or_else(|_| {
                    panic!("{route} {stage:?} replace={replace}: request stayed pending")
                })
                .unwrap()
                .unwrap();
            assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
            let body = axum::body::to_bytes(response.into_body(), 4096)
                .await
                .unwrap();
            assert!(
                String::from_utf8_lossy(&body)
                    .contains("stream request was superseded or cancelled")
            );
            assert!(cancelled.load(Ordering::Acquire));

            // DELETE removes the published stream at once. A replacement
            // supersedes it when the replacement dispatches (as
            // `create_or_replace` did), not once it is admitted; that is
            // checked after the replacement completes below. A request still
            // in preflight keeps it
            // (`dropping_stream_request_before_headers_cancels_its_summary`).
            if !replace {
                assert!(installed.is_cancelled());
            }
            h.handle.finish();
            if let Some(replacement) = replacement {
                if memory {
                    h.handle.admit();
                }
                h.handle.token(ANSWER);
                h.handle.finish();
                let (status, body) = tokio::time::timeout(Duration::from_secs(5), async {
                    let response = replacement.await.unwrap().unwrap();
                    let status = response.status();
                    let body = axum::body::to_bytes(response.into_body(), 4096)
                        .await
                        .unwrap();
                    (status, body)
                })
                .await
                .expect("replacement did not complete");
                assert_eq!(status, StatusCode::OK);
                assert_reply(route, true, &String::from_utf8_lossy(&body));
                assert!(installed.is_cancelled());
                assert_eq!(h.drain_prompts().len(), 1);
            } else {
                assert!(h.state.stream_sessions.get("existing", &None).is_none());
                assert!(h.drain_prompts().is_empty());
            }
        }
    }
}

#[tokio::test]
async fn replacement_and_delete_cancel_connected_text_preflight() {
    assert_pending_stream_cancelled(PendingStage::TextSummary).await;
}

#[tokio::test]
async fn replacement_and_delete_cancel_connected_media_overflow_retry() {
    assert_pending_stream_cancelled(PendingStage::MediaRetrySummary).await;
    assert_pending_stream_cancelled(PendingStage::MediaRetryCount).await;
}

#[tokio::test]
async fn replacement_and_delete_cancel_connected_memory_admission() {
    assert_pending_stream_cancelled(PendingStage::MemoryAdmission).await;
}

#[tokio::test]
async fn explicit_threshold_leaves_media_on_a_generation_only_worker() {
    for route in [CHAT, MESSAGES] {
        let mut h = Harness::new(4096);
        h.app = create_app(h.state.clone().with_media_support(
            crate::server::state::ModelMediaSupport {
                image: true,
                ..Default::default()
            },
        ));
        let mut body = history(route, true, 0);
        add_latest_image(route, &mut body);
        trigger(&mut body, 500);
        let (status, reply) = h.post(route, &body, &[ANSWER]).await;
        assert_eq!(status, StatusCode::OK, "{reply}");
        assert!(reply.contains(ANSWER), "{reply}");
        let jobs: Vec<_> = h.options.try_iter().collect();
        assert_eq!(jobs.len(), 1);
        assert!(!jobs[0].count_prompt_only);
    }
}

#[test]
fn mismatched_message_groups_fall_back_to_one_message_per_item() {
    use crate::server::types::request::Role;

    let messages = [Role::System, Role::User, Role::Assistant, Role::User]
        .into_iter()
        .enumerate()
        .map(|(index, role)| super::message(role, format!("message {index}")))
        .collect::<Vec<_>>();
    let texts = |items: &[super::ChatGroup]| {
        super::flatten(items)
            .iter()
            .map(|message| message.content.text())
            .collect::<Vec<_>>()
    };
    let all: Vec<String> = (0..4).map(|index| format!("message {index}")).collect();

    // Groups that cover the conversation keep their shape.
    let grouped = super::group_messages(&messages, Some(&[2, 1]));
    assert_eq!(grouped.len(), 3);
    assert_eq!(texts(&grouped), all);

    // Too few, too many, or an empty group never drops or panics.
    for groups in [&[1][..], &[2, 2], &[0, 3]] {
        let items = super::group_messages(&messages, Some(groups));
        assert_eq!(items.len(), 4, "{groups:?}");
        assert_eq!(texts(&items), all, "{groups:?}");
    }
}
