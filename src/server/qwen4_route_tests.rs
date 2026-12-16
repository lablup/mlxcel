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

//! Synthetic Qwen4 generation shared by the HTTP and in-process regressions.

use std::sync::{Arc, mpsc};

use axum::body::{Body, to_bytes};
use axum::http::{Request, StatusCode, header};
use base64::Engine;
use serde_json::{Value, json};
use tower::ServiceExt;

use crate::server::{AppState, ChatTemplateProcessor, ModelProvider, ServerConfig, create_app};

pub(super) const REASONING: &str = "a <think> b </think> c";
pub(super) const ANSWER: &str = "x <think> y </think> z <|im_end|> w";
const CLOSE: u32 = 100;
/// The `<tool_call>` / `</tool_call>` control ids of the synthetic vocabulary.
const TOOL_OPEN: u32 = 101;
const TOOL_CLOSE: u32 = 102;
/// Written into a scripted answer where the model emits the `<tool_call>`
/// control id; every other byte of the answer is an ordinary piece.
pub(super) const REAL_OPEN: char = '\u{1}';
/// Written into a scripted answer where the model emits `</tool_call>`.
pub(super) const REAL_CLOSE: char = '\u{2}';

/// `body` framed by the real `<tool_call>` / `</tool_call>` control ids.
pub(super) fn real_call(body: &str) -> String {
    format!("{REAL_OPEN}{body}{REAL_CLOSE}")
}

pub(super) fn scripted_qwen4_state(answer_suffix: &str) -> AppState {
    scripted_state(&format!("{ANSWER}{answer_suffix}"), true, &[])
}

pub(super) fn scripted_state(
    answer: &str,
    close_reasoning: bool,
    default_stops: &[&str],
) -> AppState {
    scripted_state_with(Some(REASONING), answer, close_reasoning, default_stops)
}

/// A reply that is `answer` alone, every byte an ordinary piece (plus the
/// `REAL_OPEN` / `REAL_CLOSE` control ids it scripts): no reasoning and no
/// `</think>` control, for a request whose prompt primes no thinking block.
pub(super) fn scripted_answer_state(answer: &str, default_stops: &[&str]) -> AppState {
    scripted_state_with(None, answer, true, default_stops)
}

fn scripted_state_with(
    reasoning: Option<&str>,
    answer: &str,
    close_reasoning: bool,
    default_stops: &[&str],
) -> AppState {
    let dir = tempfile::tempdir().unwrap();
    let vocab: String = std::iter::once(b'\n')
        .chain(b' '..=b'~')
        .enumerate()
        .map(|(rank, byte)| {
            let token = base64::engine::general_purpose::STANDARD.encode([byte]);
            format!("{token} {rank}\n")
        })
        .collect();
    std::fs::write(dir.path().join("tiktoken.model"), vocab).unwrap();
    std::fs::write(
        dir.path().join("config.json"),
        json!({"model_type": "qwen4_moe"}).to_string(),
    )
    .unwrap();
    std::fs::write(
        dir.path().join("tokenizer_config.json"),
        json!({
            "eos_token": "<|im_end|>",
            "added_tokens_decoder": {
                "97": {"content": "<|im_start|>", "special": true},
                "98": {"content": "<|im_end|>", "special": true},
                "99": {"content": "<think>", "special": true},
                "100": {"content": "</think>", "special": true},
                "101": {"content": "<tool_call>", "special": false},
                "102": {"content": "</tool_call>", "special": false}
            }
        })
        .to_string(),
    )
    .unwrap();
    let tokenizer = crate::tokenizer::load_tokenizer(dir.path()).unwrap();
    let tiktoken = tokenizer.tiktoken().expect("synthetic Qwen4 vocabulary");
    let ordinary_ids = |text| tiktoken.encode_without_special_parsing(text).unwrap();
    // The template primes the opening block. Only the close between the two
    // channels is a control id, while the visible spellings use byte ranks.
    let mut ids = reasoning.map(ordinary_ids).unwrap_or_default();
    if close_reasoning {
        if reasoning.is_some() {
            ids.push(CLOSE);
        }
        let mut rest = answer;
        while let Some(at) = rest.find([REAL_OPEN, REAL_CLOSE]) {
            ids.extend(ordinary_ids(&rest[..at]));
            ids.push(if rest[at..].starts_with(REAL_OPEN) {
                TOOL_OPEN
            } else {
                TOOL_CLOSE
            });
            rest = &rest[at + 1..];
        }
        ids.extend(ordinary_ids(rest));
    }

    let (options_tx, _options_rx) = mpsc::channel();
    let (provider, script) = ModelProvider::scripted_streaming_for_route_tests(options_tx);
    for id in ids {
        script.token_with_id(tokenizer.decode(&[id], false).unwrap(), id as i32);
    }
    if close_reasoning {
        script.finish();
    } else {
        script.finish_length();
    }

    let metrics = provider.batch_metrics().clone();
    let mut template = ChatTemplateProcessor::with_template(
        include_str!("../../tests/fixtures/qwen4_moe/chat_template.jinja").into(),
    );
    template.set_default_enable_thinking(true);
    let state = AppState::new(
        Arc::new(provider),
        ServerConfig {
            reasoning_format: crate::server::ReasoningFormat::DeepSeek,
            default_max_tokens: 2048,
            default_stop_sequences: default_stops.iter().map(|s| s.to_string()).collect(),
            ..ServerConfig::default()
        },
        template,
        tokenizer,
        dir.path().to_owned(),
        metrics,
    );
    assert!(crate::server::qwen4_output_markers::ThinkControls::for_state(&state).is_some());
    state
}

pub(super) async fn post(state: AppState, path: &str, body: &Value) -> String {
    let request = Request::post(path)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let response = create_app(state).oneshot(request).await.unwrap();
    let status = response.status();
    let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
    let body = String::from_utf8(bytes.to_vec()).unwrap();
    assert_eq!(status, StatusCode::OK, "{path}: {body}");
    body
}

pub(super) fn sse_json(body: &str) -> impl Iterator<Item = Value> + '_ {
    body.lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .map(|data| serde_json::from_str(data).expect("JSON SSE event"))
}

#[tokio::test]
async fn anthropic_messages_keep_spelled_markers_as_text() {
    for stream in [false, true] {
        let mut request = json!({
            "model": "route-test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 2048,
            "stream": stream,
            "thinking": {"type": "enabled", "budget_tokens": 1024}
        });
        let body = post(scripted_qwen4_state(""), "/v1/messages", &request).await;
        let mut text = String::new();
        let mut thinking = String::new();
        if stream {
            let mut stopped = false;
            for event in sse_json(&body) {
                match event["type"].as_str().unwrap() {
                    "content_block_delta" => {
                        let delta = &event["delta"];
                        match delta["type"].as_str().unwrap() {
                            "thinking_delta" => {
                                thinking.push_str(delta["thinking"].as_str().unwrap())
                            }
                            "text_delta" => text.push_str(delta["text"].as_str().unwrap()),
                            _ => {}
                        }
                    }
                    "message_stop" => stopped = true,
                    "error" => panic!("unexpected Messages stream error: {event}"),
                    _ => {}
                }
            }
            assert!(stopped, "{body}");
        } else {
            let response: Value = serde_json::from_str(&body).unwrap();
            let blocks = response["content"].as_array().unwrap();
            assert_eq!(blocks.len(), 2, "{response}");
            assert_eq!(blocks[0]["type"], "thinking");
            assert_eq!(blocks[1]["type"], "text");
            thinking.push_str(blocks[0]["thinking"].as_str().unwrap());
            text.push_str(blocks[1]["text"].as_str().unwrap());
        }
        assert_eq!(thinking, REASONING, "stream={stream}");
        assert_eq!(text, ANSWER, "stream={stream}");

        request.as_object_mut().unwrap().remove("thinking");
        let chat = post(scripted_qwen4_state(""), "/v1/chat/completions", &request).await;
        if stream {
            let (mut chat_reasoning, mut chat_text) = (String::new(), String::new());
            for event in sse_json(&chat) {
                let delta = &event["choices"][0]["delta"];
                chat_reasoning.push_str(delta["reasoning_content"].as_str().unwrap_or_default());
                chat_text.push_str(delta["content"].as_str().unwrap_or_default());
            }
            assert_eq!((thinking, text), (chat_reasoning, chat_text));
        } else {
            let chat: Value = serde_json::from_str(&chat).unwrap();
            let message = &chat["choices"][0]["message"];
            assert_eq!(message["reasoning_content"], thinking);
            assert_eq!(message["content"], text);
        }
    }
}

#[tokio::test]
async fn anthropic_unclosed_primed_reasoning_stays_in_thinking_block() {
    let body = post(
        scripted_state("", false, &[]),
        "/v1/messages",
        &json!({
            "model": "route-test-model", "messages": [{"role":"user","content":"hi"}],
            "max_tokens":2048, "thinking":{"type":"enabled","budget_tokens":1024}
        }),
    )
    .await;
    let response: Value = serde_json::from_str(&body).unwrap();
    let blocks = response["content"].as_array().unwrap();
    assert_eq!(blocks.len(), 1, "{body}");
    assert_eq!(blocks[0]["type"], "thinking");
    assert_eq!(blocks[0]["thinking"], REASONING);
    assert_eq!(response["stop_reason"], "max_tokens");
}

#[tokio::test]
async fn anthropic_effective_stop_fallback_matches_chat_stream() {
    let body = json!({
        "model":"route-test-model","messages":[{"role":"user","content":"hi"}],
        "max_tokens":2048,"stream":true,"thinking":{"type":"enabled","budget_tokens":1024}
    });
    let stream = post(
        scripted_state(ANSWER, true, &["</answer>"]),
        "/v1/messages",
        &body,
    )
    .await;
    let reasoning: String = sse_json(&stream)
        .filter_map(|j| j["delta"]["thinking"].as_str().map(str::to_owned))
        .collect();
    let chat = post(
        scripted_state(ANSWER, true, &["</answer>"]),
        "/v1/chat/completions",
        &body,
    )
    .await;
    let expected: String = sse_json(&chat)
        .filter_map(|j| {
            j["choices"][0]["delta"]["reasoning_content"]
                .as_str()
                .map(str::to_owned)
        })
        .collect();
    assert_ne!(
        expected, REASONING,
        "angle-bracket fallback must be exercised"
    );
    assert_eq!(reasoning, expected);
}

#[tokio::test]
async fn chat_stream_xml_enum_argument_deltas_match_nonstream() {
    let answer = real_call(concat!(
        "<function=example>",
        "<parameter=p><think></parameter>",
        r#"<parameter=q>["<think>"]</parameter>"#,
        "</function>"
    ));
    let mut request = json!({
        "model": "route-test-model",
        "messages": [{"role": "user", "content": "Call example"}],
        "stream": false,
        "tools": [{
            "type": "function",
            "function": {
                "name": "example",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "p": {"enum": ["<think>", "x"]},
                        "q": {"enum": [r#"["<think>"]"#, "x"]}
                    }
                }
            }
        }]
    });
    let path = "/v1/chat/completions";
    let body = post(scripted_state(&answer, true, &[]), path, &request).await;
    let response: Value = serde_json::from_str(&body).unwrap();
    let calls = response["choices"][0]["message"]["tool_calls"]
        .as_array()
        .unwrap();
    assert_eq!(calls.len(), 1, "{body}");
    let function = &calls[0]["function"];
    assert_eq!(function["name"], "example");
    let arguments = function["arguments"].as_str().unwrap();
    // The second enum distinguishes an exact string match from JSON array parsing.
    assert_eq!(
        serde_json::from_str::<Value>(arguments).unwrap(),
        json!({"p": "<think>", "q": r#"["<think>"]"#})
    );

    request["stream"] = json!(true);
    let body = post(scripted_state(&answer, true, &[]), path, &request).await;
    let mut streamed_arguments = String::new();
    let mut finished_with_tool_calls = false;
    for event in sse_json(&body) {
        assert!(event.get("error").is_none(), "{event}");
        let choice = &event["choices"][0];
        finished_with_tool_calls |= choice["finish_reason"] == "tool_calls";
        if let Some(calls) = choice["delta"]["tool_calls"].as_array() {
            for call in calls {
                assert_eq!(call["index"], 0, "{event}");
                if let Some(fragment) = call["function"]["arguments"].as_str() {
                    streamed_arguments.push_str(fragment);
                }
            }
        }
    }
    assert!(finished_with_tool_calls, "{body}");
    assert_eq!(streamed_arguments, arguments);
}

#[path = "qwen4_tool_call_route_tests.rs"]
mod tool_call_route_tests;
