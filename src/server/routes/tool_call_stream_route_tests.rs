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

//! Route-level incremental tool-call streaming (#2396): the scripted provider
//! generates a tool call one character per token through the real
//! `/v1/chat/completions` and `/v1/responses` streaming handlers, and the
//! tests read the SSE body a client would.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, mpsc};

use axum::Router;
use axum::body::Body;
use axum::http::{Method, Request, StatusCode, header};
use serde_json::{Value, json};
use tower::ServiceExt;

use crate::server::ServerGenerateOptions;
use crate::server::model_provider::StopKind;
use crate::server::{AppState, ChatTemplateProcessor, ModelProvider, ServerConfig, create_app};
use crate::tokenizer::MlxcelTokenizer;

const HERMES: &str = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"days\": 3}}\n</tool_call>";
const QWEN: &str = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>";

fn tools() -> Value {
    json!([
        {"type": "function", "function": {
            "name": "get_weather",
            "parameters": {"type": "object", "properties": {
                "city": {"type": "string"}, "days": {"type": "integer"}
            }}
        }},
        {"type": "function", "function": {
            "name": "get_time",
            "parameters": {"type": "object", "properties": {"tz": {"type": "string"}}}
        }}
    ])
}

/// An app whose model generates `raw` one character per token.
fn app_generating(raw: &str) -> Router {
    scripted_app(raw, false)
}

fn scripted_app(raw: &str, at_limit: bool) -> Router {
    let (finish_reason, stop_kind) = if at_limit {
        ("length", StopKind::Limit)
    } else {
        ("stop", StopKind::Eos)
    };
    scripted_app_with(raw, finish_reason, stop_kind, ServerConfig::default()).0
}

/// An app whose model generates `raw` one character per token and then ends
/// with `finish_reason` and `stop_kind`, plus the options each generation
/// was dispatched with.
fn scripted_app_with(
    raw: &str,
    finish_reason: &'static str,
    stop_kind: StopKind,
    config: ServerConfig,
) -> (Router, mpsc::Receiver<ServerGenerateOptions>) {
    let (options_tx, options_rx) = mpsc::channel();
    let (provider, handle) = ModelProvider::scripted_streaming_for_route_tests(options_tx);
    for ch in raw.chars() {
        handle.token(&ch.to_string());
    }
    handle.finish_with(finish_reason, stop_kind);
    let provider = Arc::new(provider);
    let batch_metrics = provider.batch_metrics().clone();
    let app = create_app(AppState::new(
        provider,
        config,
        ChatTemplateProcessor::with_template("ok".to_string()),
        MlxcelTokenizer::stub(),
        PathBuf::from("tool-stream-test-model"),
        batch_metrics,
    ));
    (app, options_rx)
}

async fn post_bytes(app: Router, path: &str, body: Value) -> axum::body::Bytes {
    post_expect(app, path, body, StatusCode::OK).await
}

async fn post_expect(
    app: Router,
    path: &str,
    body: Value,
    expected: StatusCode,
) -> axum::body::Bytes {
    let request = Request::builder()
        .method(Method::POST)
        .uri(path)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .expect("request builds");
    let response = app.oneshot(request).await.expect("router responds");
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), 4 * 1024 * 1024)
        .await
        .expect("body collects");
    assert_eq!(
        status,
        expected,
        "{path}: {}",
        String::from_utf8_lossy(&bytes)
    );
    bytes
}

/// The `data:` payloads of an SSE response, with their `event:` names.
async fn post_sse(app: Router, path: &str, body: Value) -> Vec<(Option<String>, Value)> {
    let bytes = post_bytes(app, path, body).await;
    String::from_utf8_lossy(&bytes)
        .split("\n\n")
        .filter_map(|frame| {
            let mut event = None;
            let mut data = None;
            for line in frame.lines() {
                if let Some(name) = line.strip_prefix("event:") {
                    event = Some(name.trim().to_string());
                } else if let Some(payload) = line.strip_prefix("data:") {
                    data = serde_json::from_str(payload.trim()).ok();
                }
            }
            Some((event, data?))
        })
        .collect()
}

#[derive(Debug, Default)]
struct ChatCall {
    id: Option<String>,
    name: Option<String>,
    arguments: String,
    argument_chunks: usize,
}

async fn chat_stream(raw: &str, extra: Value) -> (BTreeMap<u64, ChatCall>, Option<String>) {
    let mut body = json!({
        "model": "tool-stream-test-model",
        "stream": true,
        "messages": [{"role": "user", "content": "weather in Paris?"}],
        "tools": tools()
    });
    if let (Some(body), Some(extra)) = (body.as_object_mut(), extra.as_object()) {
        body.extend(extra.clone());
    }
    let frames = post_sse(app_generating(raw), "/v1/chat/completions", body).await;
    reconstruct_chat(&frames)
}

fn reconstruct_chat(
    frames: &[(Option<String>, Value)],
) -> (BTreeMap<u64, ChatCall>, Option<String>) {
    let mut calls: BTreeMap<u64, ChatCall> = BTreeMap::new();
    let mut finish_reason = None;
    for (_, chunk) in frames {
        let Some(choice) = chunk["choices"].get(0) else {
            continue;
        };
        if let Some(reason) = choice["finish_reason"].as_str() {
            finish_reason = Some(reason.to_string());
        }
        let Some(deltas) = choice["delta"]["tool_calls"].as_array() else {
            continue;
        };
        for delta in deltas {
            let call = calls
                .entry(delta["index"].as_u64().expect("tool call index"))
                .or_default();
            if let Some(id) = delta["id"].as_str() {
                assert!(call.id.is_none(), "a call is started once");
                call.id = Some(id.to_string());
            }
            if let Some(name) = delta["function"]["name"].as_str() {
                call.name = Some(name.to_string());
            }
            if let Some(args) = delta["function"]["arguments"].as_str()
                && !args.is_empty()
            {
                call.arguments.push_str(args);
                call.argument_chunks += 1;
            }
        }
    }
    (calls, finish_reason)
}

const DISCARDED_DSML_SIBLING: &str = concat!(
    r#"<｜DSML｜tool_calls><｜DSML｜invoke name="get_weather">"#,
    r#"<｜DSML｜parameter name="x">1</｜DSML｜parameter>"#,
    r#"<｜DSML｜parameter name="x">2</｜DSML｜parameter></｜DSML｜invoke>"#,
    r#"<｜DSML｜invoke name="get_weather"><｜DSML｜parameter name="y">3</｜DSML｜parameter>"#,
    "</｜DSML｜invoke></｜DSML｜tool_calls>",
);

const DISCARDED_INKLING_SIBLING: &str = concat!(
    "<|message_model|>get_weather<|content_invoke_tool_json|>",
    r#"{"name":"get_weather","args":{"n":1}} junk"#,
    "<|end_message|><|message_model|>get_weather<|content_invoke_tool_json|>",
    r#"{"name":"get_weather","args":{"n":2}}"#,
    "<|end_message|>",
);

#[tokio::test]
async fn chat_keeps_valid_dsml_sibling_after_discarded_start() {
    let (calls, finish_reason) = chat_stream(DISCARDED_DSML_SIBLING, json!({})).await;
    assert_eq!(finish_reason.as_deref(), Some("tool_calls"));
    assert_eq!(calls.len(), 2);
    let speculative = &calls[&0];
    let valid = &calls[&1];
    assert_eq!(speculative.arguments, r#"{"x":1"#);
    assert_eq!(valid.arguments, r#"{"y":3}"#);
    assert_eq!(valid.name.as_deref(), Some("get_weather"));
    assert!(speculative.id.is_some() && valid.id.is_some());
    assert_ne!(speculative.id, valid.id);
}

#[tokio::test]
async fn chat_keeps_valid_inkling_sibling_after_discarded_start() {
    assert_chat_sibling(DISCARDED_INKLING_SIBLING, r#"{"n":2}"#).await;
}

async fn assert_chat_sibling(raw: &str, expected: &str) {
    let body = json!({
        "model": "tool-stream-test-model",
        "messages": [{"role": "user", "content": "weather?"}],
        "tools": tools()
    });
    let response: Value = serde_json::from_slice(
        &post_bytes(app_generating(raw), "/v1/chat/completions", body).await,
    )
    .unwrap();
    let accepted = response["choices"][0]["message"]["tool_calls"]
        .as_array()
        .unwrap();
    assert_eq!(accepted.len(), 1);
    assert_eq!(accepted[0]["function"]["arguments"], expected);
    let (calls, finish_reason) = chat_stream(raw, json!({})).await;
    assert_eq!(finish_reason.as_deref(), Some("tool_calls"));
    assert_eq!(calls.len(), 1);
    let valid = &calls[&0];
    assert_eq!(valid.arguments, expected);
    assert_eq!(valid.name.as_deref(), Some("get_weather"));
    assert!(valid.id.is_some());
}

#[tokio::test]
async fn responses_keeps_valid_dsml_sibling_after_discarded_start() {
    assert_responses_sibling(DISCARDED_DSML_SIBLING, r#"{"x":1"#, r#"{"y":3}"#).await;
}

#[tokio::test]
async fn responses_keeps_valid_inkling_sibling_after_discarded_start() {
    assert_responses_sibling(DISCARDED_INKLING_SIBLING, r#"{"n":1}"#, r#"{"n":2}"#).await;
}

async fn assert_responses_sibling(raw: &str, first: &str, second: &str) {
    let body = json!({
        "model": "tool-stream-test-model",
        "stream": true,
        "input": "weather?",
        "tools": [{"type": "function", "name": "get_weather", "parameters": {"type": "object"}}]
    });
    let frames = post_sse(app_generating(raw), "/v1/responses", body).await;
    let (_, completed) = frames
        .iter()
        .find(|(_, data)| data["type"] == "response.completed")
        .expect("completed response");
    let calls: Vec<_> = completed["response"]["output"]
        .as_array()
        .expect("final items")
        .iter()
        .filter(|item| item["type"] == "function_call")
        .collect();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0]["status"], "incomplete");
    assert_eq!(calls[0]["arguments"], first);
    assert_eq!(calls[1]["status"], "completed");
    assert_eq!(calls[1]["name"], "get_weather");
    assert_eq!(calls[1]["arguments"], second);
    assert_ne!(calls[0]["call_id"], calls[1]["call_id"]);
    assert_ne!(calls[0]["id"], calls[1]["id"]);
    for item in calls {
        assert_eq!(item["name"], "get_weather");
        let done = frames
            .iter()
            .find(|(_, e)| {
                e["type"] == "response.output_item.done" && e["item"]["id"] == item["id"]
            })
            .expect("done item");
        assert_eq!(&done.1["item"], item);
        let arguments: String = frames
            .iter()
            .filter(|(_, e)| {
                e["type"] == "response.function_call_arguments.delta"
                    && e["item_id"] == item["id"]
                    && e["output_index"] == done.1["output_index"]
            })
            .map(|(_, e)| e["delta"].as_str().unwrap())
            .collect();
        assert_eq!(arguments, item["arguments"].as_str().unwrap());
    }
}

#[tokio::test]
async fn anthropic_length_stop_has_no_matched_sequence() {
    let mut body = json!({
        "model": "tool-stream-test-model", "max_tokens": 8,
        "messages": [{"role": "user", "content": "say hello"}],
        "stop_sequences": ["END"]
    });
    let response: Value = serde_json::from_slice(
        &post_bytes(scripted_app("hiEND", true), "/v1/messages", body.clone()).await,
    )
    .unwrap();
    assert_eq!(response["stop_reason"], "max_tokens");
    assert!(response["stop_sequence"].is_null());

    body["stream"] = json!(true);
    let frames = post_sse(scripted_app("hiEND", true), "/v1/messages", body).await;
    let (_, message_delta) = frames
        .iter()
        .find(|(_, frame)| frame["type"] == "message_delta")
        .unwrap();
    assert_eq!(message_delta["delta"]["stop_reason"], "max_tokens");
    assert!(message_delta["delta"]["stop_sequence"].is_null());
}

#[tokio::test]
async fn anthropic_disable_parallel_tool_use_keeps_first_hermes_call() {
    let raw = format!(
        "{HERMES}\n{}",
        HERMES.replace("get_weather", "get_forecast")
    );
    for disabled in [true, false] {
        let mut body = json!({
            "model": "tool-stream-test-model", "max_tokens": 256,
            "messages": [{"role": "user", "content": "weather?"}],
            "tool_choice": {"type": "auto", "disable_parallel_tool_use": disabled},
            "tools": [
                {"name": "get_weather", "input_schema": {"type": "object"}},
                {"name": "get_forecast", "input_schema": {"type": "object"}}
            ]
        });
        let expected = if disabled {
            vec!["get_weather"]
        } else {
            vec!["get_weather", "get_forecast"]
        };
        let response: Value = serde_json::from_slice(
            &post_bytes(app_generating(&raw), "/v1/messages", body.clone()).await,
        )
        .unwrap();
        let calls: Vec<_> = response["content"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|block| block["type"] == "tool_use")
            .map(|block| block["name"].as_str().unwrap())
            .collect();
        assert_eq!(calls, expected);

        body["stream"] = json!(true);
        let frames = post_sse(app_generating(&raw), "/v1/messages", body).await;
        let calls: Vec<_> = frames
            .iter()
            .filter(|(_, data)| data["type"] == "content_block_start")
            .map(|(_, data)| &data["content_block"])
            .filter(|block| block["type"] == "tool_use")
            .map(|block| block["name"].as_str().unwrap())
            .collect();
        assert_eq!(calls, expected);
    }
}

#[tokio::test]
async fn anthropic_emits_only_the_valid_same_name_inkling_sibling() {
    let body = json!({
        "model": "tool-stream-test-model", "max_tokens": 256, "stream": true,
        "messages": [{"role": "user", "content": "weather?"}],
        "tools": [{"name": "get_weather", "input_schema": {"type":"object"}}]
    });
    let mut non_stream_body = body.clone();
    non_stream_body["stream"] = json!(false);
    let response: Value = serde_json::from_slice(
        &post_bytes(
            app_generating(DISCARDED_INKLING_SIBLING),
            "/v1/messages",
            non_stream_body,
        )
        .await,
    )
    .unwrap();
    let accepted: Vec<_> = response["content"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|block| block["type"] == "tool_use")
        .collect();
    assert_eq!(accepted.len(), 1);
    assert_eq!(accepted[0]["input"], json!({"n": 2}));
    let frames = post_sse(
        app_generating(DISCARDED_INKLING_SIBLING),
        "/v1/messages",
        body,
    )
    .await;
    let mut blocks = BTreeMap::new();
    for (_, data) in &frames {
        match data["type"].as_str() {
            Some("content_block_start") if data["content_block"]["type"] == "tool_use" => {
                let index = data["index"].as_u64().unwrap();
                let id = data["content_block"]["id"].as_str().unwrap();
                assert!(blocks.insert(index, (id, String::new())).is_none());
            }
            Some("content_block_delta") if data["delta"]["type"] == "input_json_delta" => {
                let index = data["index"].as_u64().unwrap();
                blocks
                    .get_mut(&index)
                    .unwrap()
                    .1
                    .push_str(data["delta"]["partial_json"].as_str().unwrap());
            }
            _ => {}
        }
    }
    assert_eq!(blocks.len(), 1);
    let calls: Vec<_> = blocks.values().collect();
    assert_eq!(calls[0].1, r#"{"n":2}"#);
    assert!(
        frames
            .iter()
            .any(|(_, data)| data["delta"]["stop_reason"] == "tool_use")
    );
}

#[tokio::test]
async fn chat_streams_tool_call_arguments_in_several_chunks() {
    let (calls, finish_reason) = chat_stream(HERMES, json!({})).await;
    assert_eq!(finish_reason.as_deref(), Some("tool_calls"));
    assert_eq!(calls.len(), 1, "{calls:?}");
    let call = &calls[&0];
    assert_eq!(call.name.as_deref(), Some("get_weather"));
    assert!(call.id.as_deref().is_some_and(|id| id.starts_with("call_")));
    // The concatenated deltas are the model's own argument text.
    assert_eq!(call.arguments, r#"{"city": "Paris", "days": 3}"#);
    assert!(call.argument_chunks > 1, "{call:?}");
}

#[tokio::test]
async fn chat_named_tool_choice_streams_only_the_chosen_call() {
    let raw = format!(
        "<tool_call>{{\"name\": \"get_time\", \"arguments\": {{\"tz\": \"UTC\"}}}}</tool_call>{HERMES}"
    );
    let choice = json!({"tool_choice": {"type": "function", "function": {"name": "get_weather"}}});
    let (calls, finish_reason) = chat_stream(&raw, choice).await;
    assert_eq!(finish_reason.as_deref(), Some("tool_calls"));
    assert_eq!(
        calls.keys().copied().collect::<Vec<_>>(),
        vec![1],
        "{calls:?}"
    );
    assert_eq!(calls[&1].name.as_deref(), Some("get_weather"));
    assert!(calls[&1].argument_chunks > 1);
}

#[tokio::test]
async fn responses_streams_function_call_argument_deltas() {
    let body = json!({
        "model": "tool-stream-test-model",
        "stream": true,
        "input": "weather in Paris?",
        "tools": [{
            "type": "function",
            "name": "get_weather",
            "parameters": {"type": "object", "properties": {
                "city": {"type": "string"}, "days": {"type": "integer"}
            }}
        }]
    });
    let frames = post_sse(app_generating(QWEN), "/v1/responses", body).await;
    let named = |name: &str| -> Vec<&Value> {
        frames
            .iter()
            .filter(|(event, data)| {
                event.as_deref() == Some(name) || data["type"].as_str() == Some(name)
            })
            .map(|(_, data)| data)
            .collect()
    };

    let added = named("response.output_item.added");
    let added: Vec<&Value> = added
        .into_iter()
        .filter(|e| e["item"]["type"] == "function_call")
        .collect();
    assert_eq!(added.len(), 1, "{frames:?}");
    let item_id = added[0]["item"]["id"]
        .as_str()
        .expect("item id")
        .to_string();
    let call_id = added[0]["item"]["call_id"]
        .as_str()
        .expect("call id")
        .to_string();
    assert_eq!(added[0]["item"]["status"], "in_progress");

    let deltas: Vec<&str> = named("response.function_call_arguments.delta")
        .into_iter()
        .filter(|e| e["item_id"] == item_id.as_str())
        .filter_map(|e| e["delta"].as_str())
        .collect();
    assert!(deltas.len() > 1, "{deltas:?}");
    let expected = r#"{"city":"Paris","days":3}"#;
    assert_eq!(deltas.concat(), expected);

    let done = named("response.function_call_arguments.done");
    assert_eq!(done.len(), 1);
    assert_eq!(done[0]["arguments"], expected);
    let item_done: Vec<&Value> = named("response.output_item.done")
        .into_iter()
        .filter(|e| e["item"]["type"] == "function_call")
        .collect();
    assert_eq!(item_done[0]["item"]["arguments"], expected);
    assert_eq!(item_done[0]["item"]["call_id"], call_id.as_str());

    // The completed response carries the call under the streamed call id.
    let completed = named("response.completed");
    let output = completed[0]["response"]["output"]
        .as_array()
        .expect("output items");
    let call = output
        .iter()
        .find(|item| item["type"] == "function_call")
        .expect("function_call item");
    assert_eq!(call["call_id"], call_id.as_str());
    assert_eq!(call["arguments"], expected);
}

/// A call between two prose segments: the completed response lists exactly
/// the items the stream delivered, with the same ids, order and content.
#[tokio::test]
async fn responses_completed_output_matches_the_streamed_items() {
    let raw = format!("Let me check.\n{HERMES}\nDone.");
    let body = json!({
        "model": "tool-stream-test-model",
        "stream": true,
        "input": "weather in Paris?",
        "tools": [{
            "type": "function",
            "name": "get_weather",
            "parameters": {"type": "object", "properties": {
                "city": {"type": "string"}, "days": {"type": "integer"}
            }}
        }]
    });
    let frames = post_sse(app_generating(&raw), "/v1/responses", body).await;
    let of_type = |name: &str| -> Vec<&Value> {
        frames
            .iter()
            .filter(|(event, data)| {
                event.as_deref() == Some(name) || data["type"].as_str() == Some(name)
            })
            .map(|(_, data)| data)
            .collect()
    };
    let item_key = |item: &Value| {
        (
            item["type"].as_str().unwrap_or_default().to_string(),
            item["id"].as_str().unwrap_or_default().to_string(),
        )
    };
    let mut added: Vec<(u64, (String, String))> = of_type("response.output_item.added")
        .into_iter()
        .map(|e| {
            (
                e["output_index"].as_u64().expect("index"),
                item_key(&e["item"]),
            )
        })
        .collect();
    added.sort_by_key(|(index, _)| *index);
    let mut done: Vec<(u64, &Value)> = of_type("response.output_item.done")
        .into_iter()
        .map(|e| (e["output_index"].as_u64().expect("index"), &e["item"]))
        .collect();
    done.sort_by_key(|(index, _)| *index);

    let indices: Vec<u64> = done.iter().map(|(index, _)| *index).collect();
    assert_eq!(indices, (0..done.len() as u64).collect::<Vec<_>>());
    let streamed: Vec<(String, String)> = done.iter().map(|(_, item)| item_key(item)).collect();
    assert_eq!(
        added.iter().map(|(_, key)| key.clone()).collect::<Vec<_>>(),
        streamed
    );
    let kinds: Vec<&str> = streamed.iter().map(|(kind, _)| kind.as_str()).collect();
    assert_eq!(
        kinds,
        ["message", "function_call", "message"],
        "{streamed:?}"
    );

    let completed = of_type("response.completed");
    let output = completed[0]["response"]["output"]
        .as_array()
        .expect("output items");
    let final_items: Vec<(String, String)> = output.iter().map(item_key).collect();
    assert_eq!(final_items, streamed);
    for ((_, streamed_item), final_item) in done.iter().zip(output) {
        assert_eq!(*streamed_item, final_item);
    }
    assert_eq!(output[1]["arguments"], r#"{"city": "Paris", "days": 3}"#);
    let text = completed[0]["response"]["output_text"]
        .as_str()
        .unwrap_or_default();
    let streamed_text: String = of_type("response.output_text.delta")
        .into_iter()
        .filter_map(|e| e["delta"].as_str())
        .collect();
    assert_eq!(text, streamed_text);
    assert!(
        text.starts_with("Let me check.") && text.ends_with("Done."),
        "{text:?}"
    );
}

#[path = "deepseek_v4_generation_route_tests.rs"]
mod deepseek_v4_generation_route_tests;

#[path = "bare_function_route_tests.rs"]
mod bare_function_route_tests;

/// The non-streaming body and the streaming `message_delta` of one Anthropic
/// request against scripted generations ending as `finish_reason`/`stop_kind`.
async fn anthropic_outcomes(
    raw: &str,
    finish_reason: &'static str,
    stop_kind: StopKind,
    config: &ServerConfig,
    mut body: Value,
) -> (Value, Vec<(Option<String>, Value)>) {
    let (app, _) = scripted_app_with(raw, finish_reason, stop_kind.clone(), config.clone());
    let response: Value =
        serde_json::from_slice(&post_bytes(app, "/v1/messages", body.clone()).await).unwrap();
    body["stream"] = json!(true);
    let (app, _) = scripted_app_with(raw, finish_reason, stop_kind, config.clone());
    let frames = post_sse(app, "/v1/messages", body).await;
    (response, frames)
}

fn message_delta(frames: &[(Option<String>, Value)]) -> &Value {
    &frames
        .iter()
        .find(|(_, frame)| frame["type"] == "message_delta")
        .expect("message_delta frame")
        .1["delta"]
}

fn streamed_text(frames: &[(Option<String>, Value)]) -> String {
    frames
        .iter()
        .filter(|(_, frame)| frame["delta"]["type"] == "text_delta")
        .filter_map(|(_, frame)| frame["delta"]["text"].as_str())
        .collect()
}

#[tokio::test]
async fn anthropic_matched_stop_sequence_is_reported_in_both_modes() {
    let body = json!({
        "model": "tool-stream-test-model", "max_tokens": 64,
        "messages": [{"role": "user", "content": "say hello"}],
        "stop_sequences": ["END", "HALT"]
    });
    // The scheduler truncated on "HALT" and excluded it from the text.
    let (response, frames) = anthropic_outcomes(
        "hello",
        "stop",
        StopKind::Word("HALT".to_string()),
        &ServerConfig::default(),
        body,
    )
    .await;
    assert_eq!(response["stop_reason"], "stop_sequence");
    assert_eq!(response["stop_sequence"], "HALT");
    assert_eq!(response["content"][0]["text"], "hello");

    let start = frames
        .iter()
        .find(|(_, frame)| frame["type"] == "message_start")
        .expect("message_start frame");
    assert!(start.1["message"]["stop_reason"].is_null());
    let start_message = start.1["message"].as_object().unwrap();
    assert!(start_message.contains_key("stop_sequence"));
    assert!(start_message["stop_sequence"].is_null());
    let delta = message_delta(&frames);
    assert_eq!(delta["stop_reason"], "stop_sequence");
    assert_eq!(delta["stop_sequence"], "HALT");
    assert_eq!(streamed_text(&frames), "hello");
}

#[tokio::test]
async fn anthropic_unmatched_stop_reports_an_explicit_null_sequence() {
    let body = json!({
        "model": "tool-stream-test-model", "max_tokens": 64,
        "messages": [{"role": "user", "content": "say hello"}],
        "stop_sequences": ["END"]
    });
    let (response, frames) = anthropic_outcomes(
        "hello",
        "stop",
        StopKind::Eos,
        &ServerConfig::default(),
        body,
    )
    .await;
    assert_eq!(response["stop_reason"], "end_turn");
    let object = response.as_object().unwrap();
    assert!(object.contains_key("stop_sequence"));
    assert!(object["stop_sequence"].is_null());
    let delta = message_delta(&frames);
    assert_eq!(delta["stop_reason"], "end_turn");
    assert!(delta["stop_sequence"].is_null());
}

#[tokio::test]
async fn anthropic_scheduler_context_stop_reports_window_exceeded() {
    // No route clamp applies (no window configured), but the scheduler
    // stopped the sequence at the per-slot context bound.
    let body = json!({
        "model": "tool-stream-test-model", "max_tokens": 64,
        "messages": [{"role": "user", "content": "say hello"}]
    });
    let (response, frames) = anthropic_outcomes(
        "hello",
        "length",
        StopKind::ContextExhausted,
        &ServerConfig::default(),
        body,
    )
    .await;
    assert_eq!(response["stop_reason"], "model_context_window_exceeded");
    assert_eq!(
        message_delta(&frames)["stop_reason"],
        "model_context_window_exceeded"
    );
}

#[tokio::test]
async fn anthropic_clamps_max_tokens_to_the_remaining_window() {
    let body = json!({
        "model": "tool-stream-test-model", "max_tokens": 64,
        "messages": [{"role": "user", "content": "say hello"}]
    });
    let (counter, _) = scripted_app_with("", "stop", StopKind::Eos, ServerConfig::default());
    let counted: Value = serde_json::from_slice(
        &post_bytes(counter, "/v1/messages/count_tokens", body.clone()).await,
    )
    .unwrap();
    let prompt_tokens = counted["input_tokens"].as_u64().unwrap() as usize;
    let config = ServerConfig {
        max_kv_size: Some(prompt_tokens + 3),
        ..ServerConfig::default()
    };

    let (response, frames) =
        anthropic_outcomes("abc", "length", StopKind::Limit, &config, body.clone()).await;
    assert_eq!(response["stop_reason"], "model_context_window_exceeded");
    assert_eq!(
        message_delta(&frames)["stop_reason"],
        "model_context_window_exceeded"
    );
    for stream in [false, true] {
        let mut request = body.clone();
        request["stream"] = json!(stream);
        let (app, options_rx) = scripted_app_with("abc", "length", StopKind::Limit, config.clone());
        post_bytes(app, "/v1/messages", request).await;
        assert_eq!(options_rx.recv().unwrap().max_tokens, 3, "stream={stream}");
    }

    // Context shifting lifts the clamp; the requested budget is kept.
    let config = ServerConfig {
        context_shift: true,
        ..config
    };
    let (app, options_rx) = scripted_app_with("abc", "length", StopKind::Limit, config);
    let response: Value =
        serde_json::from_slice(&post_bytes(app, "/v1/messages", body).await).unwrap();
    assert_eq!(options_rx.recv().unwrap().max_tokens, 64);
    assert_eq!(response["stop_reason"], "max_tokens");
}

const MALFORMED_CALL: &str = r#"<tool_call>{"name": 1}</tool_call>"#;

#[tokio::test]
async fn chat_tool_call_parse_error_is_terminal_in_both_modes() {
    let path = "/v1/chat/completions";
    let mut body = json!({
        "model": "tool-stream-test-model", "messages": [{"role": "user", "content": "weather?"}],
        "tools": tools()
    });
    let response: Value = serde_json::from_slice(
        &post_expect(
            app_generating(MALFORMED_CALL),
            path,
            body.clone(),
            StatusCode::INTERNAL_SERVER_ERROR,
        )
        .await,
    )
    .unwrap();
    assert_eq!(response["error"]["type"], "server_error");
    assert_eq!(response["error"]["code"], "tool_call_parse_error");
    assert!(!response["error"]["message"].as_str().unwrap().is_empty());

    body["stream"] = json!(true);
    let bytes = post_bytes(app_generating(MALFORMED_CALL), path, body).await;
    let frames: Vec<_> = std::str::from_utf8(&bytes)
        .unwrap()
        .lines()
        .filter_map(|line| line.strip_prefix("data:").map(str::trim))
        .collect();
    assert_eq!(frames.last(), Some(&"[DONE]"));
    assert_eq!(
        serde_json::from_str::<Value>(frames[frames.len() - 2]).unwrap(),
        response
    );
}

#[tokio::test]
async fn anthropic_tool_call_parse_error_is_terminal_in_both_modes() {
    let path = "/v1/messages";
    let mut body = json!({
        "model": "tool-stream-test-model", "max_tokens": 256,
        "messages": [{"role": "user", "content": "weather?"}],
        "tools": [{"name":"get_weather","input_schema":{"type":"object"}}]
    });
    let response: Value = serde_json::from_slice(
        &post_expect(
            app_generating(MALFORMED_CALL),
            path,
            body.clone(),
            StatusCode::INTERNAL_SERVER_ERROR,
        )
        .await,
    )
    .unwrap();
    assert_eq!(response["type"], "error");
    assert_eq!(response["error"]["type"], "api_error");
    assert!(
        response["error"]["message"]
            .as_str()
            .unwrap()
            .strip_prefix("tool_call_parse_error: ")
            .is_some_and(|detail| !detail.is_empty())
    );
    assert!(response["error"].get("code").is_none());

    body["stream"] = json!(true);
    let frames = post_sse(app_generating(MALFORMED_CALL), path, body).await;
    let (event, data) = frames.last().unwrap();
    assert_eq!(event.as_deref(), Some("error"));
    assert_eq!(data, &response);
}

#[tokio::test]
async fn chat_tool_calls_preserve_length_in_both_modes() {
    let path = "/v1/chat/completions";
    for (raw, expected_calls) in [(HERMES, 1), (r#"<tool_call>{"name":"#, 0)] {
        let mut body = json!({
            "model": "tool-stream-test-model", "messages":[{"role":"user","content":"weather?"}],
            "tools": tools()
        });
        let response: Value =
            serde_json::from_slice(&post_bytes(scripted_app(raw, true), path, body.clone()).await)
                .unwrap();
        assert_eq!(response["choices"][0]["finish_reason"], "length");
        assert_eq!(
            response["choices"][0]["message"]["tool_calls"]
                .as_array()
                .map_or(0, Vec::len),
            expected_calls
        );

        body["stream"] = json!(true);
        let frames = post_sse(scripted_app(raw, true), path, body).await;
        assert!(frames.iter().all(|(_, frame)| frame.get("error").is_none()));
        let (calls, reason) = reconstruct_chat(&frames);
        assert_eq!(reason.as_deref(), Some("length"));
        assert_eq!(calls.len(), expected_calls);
    }
}

/// A call the output limit cut off is returned on the non-streamed route with
/// the arguments the stream sent, which are not valid JSON, and both keep
/// `length` (#4019).
#[tokio::test]
async fn a_call_cut_off_by_the_limit_has_the_same_arguments_in_both_modes() {
    let path = "/v1/chat/completions";
    let raw = r#"<tool_call>{"name": "get_weather", "arguments": {"city": "Pa "#;
    let mut body = json!({
        "model": "tool-stream-test-model", "messages":[{"role":"user","content":"weather?"}],
        "tools": tools()
    });
    let response: Value =
        serde_json::from_slice(&post_bytes(scripted_app(raw, true), path, body.clone()).await)
            .unwrap();
    assert_eq!(response["choices"][0]["finish_reason"], "length");
    let calls = response["choices"][0]["message"]["tool_calls"]
        .as_array()
        .unwrap();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["function"]["name"], "get_weather");
    let final_arguments = calls[0]["function"]["arguments"].as_str().unwrap();
    // The whitespace the reply ends with is argument text the stream sent
    // (#4040).
    assert_eq!(final_arguments, r#"{"city": "Pa "#);
    assert!(serde_json::from_str::<Value>(final_arguments).is_err());

    body["stream"] = json!(true);
    let frames = post_sse(scripted_app(raw, true), path, body).await;
    let (streamed, reason) = reconstruct_chat(&frames);
    assert_eq!(reason.as_deref(), Some("length"));
    assert_eq!(streamed.len(), 1);
    assert_eq!(streamed[&0].arguments, final_arguments);
}

#[tokio::test]
async fn responses_tool_calls_use_the_parse_outcome_in_both_modes() {
    let invalid = format!("Checking.{MALFORMED_CALL}");
    let mixed = format!("{MALFORMED_CALL}{HERMES}");
    for (raw, length, status, call_count) in [
        (invalid.as_str(), false, "failed", 0),
        (mixed.as_str(), false, "completed", 1),
        (HERMES, true, "incomplete", 1),
        (r#"<tool_call>{"name":"#, true, "incomplete", 0),
    ] {
        for stream in [false, true] {
            let body = json!({
                "model": "tool-stream-test-model", "input": "weather?", "stream": stream,
                "tools": [{"type": "function", "name": "get_weather", "parameters": {"type": "object"}}]
            });
            let app = scripted_app(raw, length);
            let path = "/v1/responses";
            let response = if stream {
                let frames = post_sse(app, path, body).await;
                let (name, event) = frames.last().unwrap();
                assert_eq!(name.as_ref().unwrap(), &format!("response.{status}"));
                event["response"].clone()
            } else {
                serde_json::from_slice(&post_bytes(app, path, body).await).unwrap()
            };
            assert_eq!(response["status"], status);
            assert_eq!(
                response["output"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .filter(|item| item["type"] == "function_call")
                    .count(),
                call_count
            );
            if status == "failed" {
                assert_eq!(response["error"]["type"], "server_error");
                assert_eq!(response["error"]["code"], "tool_call_parse_error");
                assert!(!response["error"]["message"].as_str().unwrap().is_empty());
                assert_eq!(response["output_text"], "Checking.");
                assert_eq!(response["output"][0]["content"][0]["text"], "Checking.");
            } else {
                assert!(response["error"].is_null());
            }
            if length {
                assert_eq!(
                    response["incomplete_details"]["reason"],
                    "max_output_tokens"
                );
            }
        }
    }
}

#[tokio::test]
async fn undecodable_call_markup_never_reaches_a_stream() {
    let raw = format!("Checking.{MALFORMED_CALL}");
    for (path, body) in [
        (
            "/v1/chat/completions",
            json!({
                "model": "tool-stream-test-model", "stream": true, "tools": tools(),
                "messages": [{"role": "user", "content": "weather?"}]
            }),
        ),
        (
            "/v1/responses",
            json!({
                "model": "tool-stream-test-model", "stream": true, "input": "weather?",
                "tools": [{"type": "function", "name": "get_weather", "parameters": {"type": "object"}}]
            }),
        ),
        (
            "/v1/messages",
            json!({
                "model": "tool-stream-test-model", "stream": true, "max_tokens": 256,
                "messages": [{"role": "user", "content": "weather?"}],
                "tools": [{"name": "get_weather", "input_schema": {"type": "object"}}]
            }),
        ),
    ] {
        let bytes = post_bytes(app_generating(&raw), path, body).await;
        let text = String::from_utf8_lossy(&bytes);
        assert!(text.contains("tool_call_parse_error"), "{path}: {text}");
        assert!(!text.contains("<tool_call>"), "{path}: {text}");
        assert!(!text.contains("tool_use"), "{path}: {text}");
        assert!(!text.contains("\"tool_calls\""), "{path}: {text}");
        assert!(!text.contains("function_call"), "{path}: {text}");
    }
}

#[tokio::test]
async fn prose_with_a_bracketed_call_is_an_ordinary_answer() {
    let raw = "Count them with [len(items)] in Python.";
    let body = json!({
        "model": "tool-stream-test-model", "tools": tools(),
        "messages": [{"role": "user", "content": "how?"}]
    });
    let response: Value = serde_json::from_slice(
        &post_bytes(app_generating(raw), "/v1/chat/completions", body).await,
    )
    .unwrap();
    assert_eq!(response["choices"][0]["finish_reason"], "stop");
    assert_eq!(response["choices"][0]["message"]["content"], raw);
}

/// #4084: a marker-less bare JSON reply (Llama 3.x, Mistral, Qwen bare) is
/// no longer streamed incrementally. Its calls still reach both streaming
/// routes at end of stream, each once, under its parsed index and its own
/// id, with a tool-call finish and no message text.
#[tokio::test]
async fn bare_json_calls_arrive_whole_at_end_of_stream_on_chat_and_responses() {
    let raw = r#"[{"name": "get_weather", "parameters": {"city": "Paris"}}, {"name": "get_time", "arguments": {"tz": "UTC"}}]"#;
    let expected = [
        ("get_weather", r#"{"city": "Paris"}"#),
        ("get_time", r#"{"tz": "UTC"}"#),
    ];

    let (calls, finish_reason) = chat_stream(raw, json!({})).await;
    assert_eq!(finish_reason.as_deref(), Some("tool_calls"));
    assert_eq!(
        calls.keys().copied().collect::<Vec<_>>(),
        [0, 1],
        "{calls:?}"
    );
    let mut ids = std::collections::HashSet::new();
    for (index, (name, arguments)) in expected.iter().enumerate() {
        let call = &calls[&(index as u64)];
        assert_eq!(call.name.as_deref(), Some(*name), "{call:?}");
        assert_eq!(call.arguments, *arguments, "{call:?}");
        assert_eq!(call.argument_chunks, 1, "sent whole: {call:?}");
        assert!(ids.insert(call.id.clone().expect("call id")), "{calls:?}");
    }

    let body = json!({
        "model": "tool-stream-test-model",
        "stream": true,
        "input": "weather in Paris?",
        "tools": [
            {"type": "function", "name": "get_weather", "parameters": {"type": "object"}},
            {"type": "function", "name": "get_time", "parameters": {"type": "object"}}
        ]
    });
    let frames = post_sse(app_generating(raw), "/v1/responses", body).await;
    let named = |name: &str| -> Vec<&Value> {
        frames
            .iter()
            .filter(|(event, data)| {
                event.as_deref() == Some(name) || data["type"].as_str() == Some(name)
            })
            .map(|(_, data)| data)
            .collect()
    };
    let item_done: Vec<&Value> = named("response.output_item.done")
        .into_iter()
        .filter(|e| e["item"]["type"] == "function_call")
        .collect();
    let streamed: Vec<(&str, &str)> = item_done
        .iter()
        .map(|e| {
            assert_eq!(e["item"]["status"], "completed", "{e}");
            (
                e["item"]["name"].as_str().expect("name"),
                e["item"]["arguments"].as_str().expect("arguments"),
            )
        })
        .collect();
    assert_eq!(streamed, expected, "{frames:?}");
    let output = named("response.completed")[0]["response"]["output"]
        .as_array()
        .expect("output items")
        .clone();
    assert!(
        output.iter().all(|item| item["type"] != "message"),
        "{output:?}"
    );
    let completed: Vec<&str> = output
        .iter()
        .filter(|item| item["type"] == "function_call")
        .map(|item| item["call_id"].as_str().expect("call id"))
        .collect();
    let done_ids: Vec<&str> = item_done
        .iter()
        .map(|e| e["item"]["call_id"].as_str().expect("call id"))
        .collect();
    assert_eq!(completed, done_ids);
}

/// #4084: with a named `tool_choice` the stream sends only the chosen
/// function's calls, so only those bind the final parse to what a stream
/// sent. A reply that streams another function's `<|python_tag|>` call before
/// the chosen function's MiniMax invoke returns the chosen call, streamed and
/// non-streamed alike. Binding to the unchosen call dropped it on both paths.
#[tokio::test]
async fn a_named_tool_choice_keeps_the_chosen_call_in_a_mixed_format_reply() {
    let raw = concat!(
        r#"<|python_tag|>{"name": "get_time", "parameters": {"tz": "UTC"}}"#,
        r#"<invoke name="get_weather"><parameter name="city">Paris</parameter></invoke>"#,
    );
    let choice = json!({"type": "function", "function": {"name": "get_weather"}});

    let (calls, finish_reason) = chat_stream(raw, json!({"tool_choice": choice})).await;
    assert_eq!(finish_reason.as_deref(), Some("tool_calls"), "{calls:?}");
    let streamed: Vec<(Option<&str>, &str)> = calls
        .values()
        .map(|call| (call.name.as_deref(), call.arguments.as_str()))
        .collect();
    assert_eq!(streamed, [(Some("get_weather"), r#"{"city":"Paris"}"#)]);

    let body = json!({
        "model": "tool-stream-test-model",
        "stream": false,
        "messages": [{"role": "user", "content": "weather in Paris?"}],
        "tools": tools(),
        "tool_choice": choice,
    });
    let reply: Value = serde_json::from_slice(
        &post_bytes(app_generating(raw), "/v1/chat/completions", body).await,
    )
    .expect("json reply");
    let choice = &reply["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls", "{reply}");
    let finals: Vec<(&str, &str)> = choice["message"]["tool_calls"]
        .as_array()
        .expect("tool calls")
        .iter()
        .map(|call| {
            (
                call["function"]["name"].as_str().expect("name"),
                call["function"]["arguments"].as_str().expect("arguments"),
            )
        })
        .collect();
    assert_eq!(finals, [("get_weather", r#"{"city":"Paris"}"#)], "{reply}");
}
