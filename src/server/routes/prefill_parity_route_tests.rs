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

//! Assistant prefill parity between the streamed and non-streamed Chat
//! Completions replies (#4084): an echoed prefill is literal text on both
//! paths, and a continuation that is one bare JSON call is a call on both,
//! never content.

use axum::http::StatusCode;
use serde_json::{Value, json};

use super::{collect_body, post_json, prefill_round_trip, scripted_app, sse_frames};

const CALL: &str = r#"{"name": "get_time", "arguments": {"tz": "UTC"}}"#;

fn body(prefill: &str, echo: bool, tools: bool) -> impl Fn(bool) -> String {
    let prefill = prefill.to_string();
    move |stream: bool| {
        let mut body = json!({
            "model": "route-test-model",
            "stream": stream,
            "echo": echo,
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": prefill},
            ],
        });
        if tools {
            body["tools"] = json!([{"type": "function", "function": {
                "name": "get_time",
                "parameters": {"type": "object", "properties": {"tz": {"type": "string"}}}
            }}]);
        }
        body.to_string()
    }
}

fn streamed_content(frames: &[Value]) -> String {
    frames
        .iter()
        .filter_map(|frame| frame["choices"][0]["delta"]["content"].as_str())
        .collect()
}

/// The `(name, arguments)` of each call the stream's deltas assemble.
fn streamed_calls(frames: &[Value]) -> Vec<(String, String)> {
    let mut calls: Vec<(String, String)> = Vec::new();
    for frame in frames {
        let Some(deltas) = frame["choices"][0]["delta"]["tool_calls"].as_array() else {
            continue;
        };
        for delta in deltas {
            let index = delta["index"].as_u64().expect("call index") as usize;
            if calls.len() <= index {
                calls.resize(index + 1, Default::default());
            }
            if let Some(name) = delta["function"]["name"].as_str() {
                calls[index].0.push_str(name);
            }
            if let Some(arguments) = delta["function"]["arguments"].as_str() {
                calls[index].1.push_str(arguments);
            }
        }
    }
    calls
}

fn final_calls(reply: &Value) -> Vec<(String, String)> {
    reply["choices"][0]["message"]["tool_calls"]
        .as_array()
        .map(|calls| {
            calls
                .iter()
                .map(|call| {
                    (
                        call["function"]["name"].as_str().unwrap_or("").to_string(),
                        call["function"]["arguments"]
                            .as_str()
                            .unwrap_or("")
                            .to_string(),
                    )
                })
                .collect()
        })
        .unwrap_or_default()
}

fn final_content(reply: &Value) -> String {
    reply["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or("")
        .to_string()
}

/// Item 3: an echoed prefill that spells call markup is literal text. Main
/// ran prefill plus generation through the filter on the non-streamed path
/// only, which hid everything after the prefill's `<tool_call>`.
#[tokio::test]
async fn an_echoed_prefill_is_literal_text_on_both_paths() {
    for tools in [false, true] {
        for (prefill, tokens, expected) in [
            ("<tool_call>", &[" world"][..], "<tool_call> world"),
            ("<think>", &[" a", " b"][..], "<think> a b"),
            ("Use </think> here:", &[" ok"][..], "Use </think> here: ok"),
        ] {
            let (reply, frames) =
                prefill_round_trip("/v1/chat/completions", body(prefill, true, tools), tokens)
                    .await;
            assert_eq!(final_content(&reply), expected, "tools={tools}");
            assert_eq!(streamed_content(&frames), expected, "tools={tools}");
            assert!(final_calls(&reply).is_empty(), "{reply}");
            assert!(streamed_calls(&frames).is_empty(), "{frames:?}");
        }
    }
}

/// Items 3 and 4: after a prefill, a generation that is one bare JSON call
/// is the call on both paths, with or without `echo`, and its JSON is never
/// content. Main returned it as content too (and, with `echo`, as content
/// only on the non-streamed path).
#[tokio::test]
async fn a_bare_json_call_after_a_prefill_is_a_call_on_both_paths() {
    let expected_call = vec![("get_time".to_string(), r#"{"tz": "UTC"}"#.to_string())];
    for echo in [false, true] {
        let expected_content = if echo { "Hello" } else { "" };
        for tokens in [
            &[CALL][..],
            &[
                " ",
                r#"{"name": "get_time","#,
                r#" "arguments": {"tz": "UTC"}}"#,
            ],
        ] {
            let (reply, frames) =
                prefill_round_trip("/v1/chat/completions", body("Hello", echo, true), tokens).await;
            assert_eq!(
                final_content(&reply),
                expected_content,
                "echo={echo} {reply}"
            );
            assert_eq!(streamed_content(&frames), expected_content, "echo={echo}");
            assert_eq!(final_calls(&reply), expected_call, "echo={echo} {reply}");
            assert_eq!(
                streamed_calls(&frames),
                expected_call,
                "echo={echo} {frames:?}"
            );
        }
    }
}

/// Item 1 at the route: a leading bare JSON call followed by other text is
/// content on both paths, and the stream sends no call for it.
#[tokio::test]
async fn a_leading_json_call_followed_by_text_is_never_a_streamed_call() {
    let request = |stream: bool| {
        json!({
            "model": "route-test-model",
            "stream": stream,
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {
                "name": "get_time",
                "parameters": {"type": "object", "properties": {"tz": {"type": "string"}}}
            }}],
        })
        .to_string()
    };
    for tail in [" is the call I would make.", "<function=nope>"] {
        let mut replies = Vec::new();
        for stream in [false, true] {
            let (app, handle, _options) = scripted_app(crate::server::ServerConfig::default());
            handle.token(CALL);
            handle.token(tail);
            handle.finish();
            let response = tower::ServiceExt::oneshot(
                app,
                post_json("/v1/chat/completions", request(stream), None),
            )
            .await
            .expect("router responds");
            assert_eq!(response.status(), StatusCode::OK);
            replies.push(collect_body(response).await);
        }
        let reply: Value = serde_json::from_slice(&replies[0]).expect("json reply");
        let frames = sse_frames(&replies[1]);
        assert!(final_calls(&reply).is_empty(), "{reply}");
        assert!(streamed_calls(&frames).is_empty(), "{frames:?}");
        assert_eq!(streamed_content(&frames), final_content(&reply), "{tail}");
        assert!(final_content(&reply).starts_with(CALL), "{reply}");
    }
}
