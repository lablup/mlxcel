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

//! Route-specific request bodies and reply normalization for
//! `tests/qwen4_reply_provenance_e2e.rs` (issue #3902).
//!
//! Every reply, from any of the three routes, streamed or not, becomes one
//! [`Reply`]: the visible body text, the reasoning text, and the tool calls as
//! `(name, parsed arguments)`. Streamed replies are assembled from their
//! deltas only, never from a final summary event, so a stream that drops or
//! reorders text cannot hide behind a correct `response.completed` payload.

use std::collections::BTreeMap;

use serde_json::{Value, json};

/// One normalized reply.
#[derive(Debug, Clone, PartialEq)]
pub struct Reply {
    pub body: String,
    pub reasoning: String,
    pub calls: Vec<(String, Value)>,
    /// The route reported that the reply hit the token limit
    /// (`finish_reason: "length"`, `status: "incomplete"` or
    /// `response.incomplete`, `stop_reason: "max_tokens"`).
    pub truncated: bool,
}

/// The three public chat routes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Route {
    Chat,
    Responses,
    Messages,
}

impl Route {
    pub const ALL: [Route; 3] = [Route::Chat, Route::Responses, Route::Messages];

    pub fn path(self) -> &'static str {
        match self {
            Route::Chat => "/v1/chat/completions",
            Route::Responses => "/v1/responses",
            Route::Messages => "/v1/messages",
        }
    }
}

/// Reasoning effort of one condition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Effort {
    Off,
    High,
}

impl Effort {
    pub fn label(self) -> &'static str {
        match self {
            Effort::Off => "off",
            Effort::High => "high",
        }
    }
}

const TOOL_NAME: &str = "get_weather";
const TOOL_DESCRIPTION: &str = "Get the current weather for a city.";

fn tool_parameters() -> Value {
    json!({
        "type": "object",
        "properties": {"city": {"type": "string", "description": "The city name."}},
        "required": ["city"]
    })
}

/// The request body for `route`, carrying the same user message, the same
/// declared `get_weather` tool, greedy sampling and the same token budget on
/// every route. The reasoning control is spelled the way each API spells it.
pub fn request_body(
    route: Route,
    prompt: &str,
    effort: Effort,
    stream: bool,
    max_tokens: u32,
) -> Value {
    let messages = json!([{"role": "user", "content": prompt}]);
    let mut body = match route {
        Route::Chat => json!({
            "model": "qwen4-e2e",
            "messages": messages,
            "tools": [{"type": "function", "function": {
                "name": TOOL_NAME,
                "description": TOOL_DESCRIPTION,
                "parameters": tool_parameters()
            }}],
            "max_tokens": max_tokens,
            "reasoning_effort": effort.label(),
        }),
        Route::Responses => json!({
            "model": "qwen4-e2e",
            "input": messages,
            "tools": [{
                "type": "function",
                "name": TOOL_NAME,
                "description": TOOL_DESCRIPTION,
                "parameters": tool_parameters()
            }],
            "max_output_tokens": max_tokens,
            "reasoning": {"effort": effort.label()},
            "store": false,
        }),
        Route::Messages => {
            let mut body = json!({
                "model": "qwen4-e2e",
                "messages": messages,
                "tools": [{
                    "name": TOOL_NAME,
                    "description": TOOL_DESCRIPTION,
                    "input_schema": tool_parameters()
                }],
                "max_tokens": max_tokens,
            });
            match effort {
                Effort::Off => body["thinking"] = json!({"type": "disabled"}),
                // Messages returns thinking blocks only when the request
                // enables thinking (`thinking_enabled`). `adaptive` carries no
                // `budget_tokens`, so no reasoning budget applies, and with
                // `output_config.effort` the template renders effort high,
                // exactly as the other routes' `high` does.
                Effort::High => {
                    body["thinking"] = json!({"type": "adaptive"});
                    body["output_config"] = json!({"effort": "high"});
                }
            }
            body
        }
    };
    body["temperature"] = json!(0.0);
    body["stream"] = json!(stream);
    body
}

/// Normalize one reply body returned by `route`.
pub fn normalize(route: Route, stream: bool, raw: &str) -> Reply {
    match (route, stream) {
        (Route::Chat, false) => chat(&parse(raw)),
        (Route::Chat, true) => chat_stream(raw),
        (Route::Responses, false) => responses(&parse(raw)),
        (Route::Responses, true) => responses_stream(raw),
        (Route::Messages, false) => messages(&parse(raw)),
        (Route::Messages, true) => messages_stream(raw),
    }
}

/// The body text a streamed Chat or Responses reply delivered after its
/// first tool call, in delta order. `None` for a reply without a call, for a
/// non-streamed reply, whose layout the route fixes (Responses puts the
/// `function_call` item before the `message`, Messages puts `text` before
/// `tool_use`) whatever order the model wrote, and for a Messages stream,
/// which emits its `tool_use` blocks when the reply closes.
pub fn text_after_call(route: Route, stream: bool, raw: &str) -> Option<String> {
    if !stream || route == Route::Messages {
        return None;
    }
    let mut after = String::new();
    let mut seen_call = false;
    for event in sse_events(raw) {
        let text = match route {
            Route::Chat => {
                let delta = &event["choices"][0]["delta"];
                seen_call |= delta["tool_calls"].is_array();
                delta["content"].as_str()
            }
            Route::Responses => {
                seen_call |= event["type"] == "response.output_item.added"
                    && event["item"]["type"] == "function_call";
                (event["type"] == "response.output_text.delta")
                    .then(|| event["delta"].as_str())
                    .flatten()
            }
            Route::Messages => None,
        };
        if seen_call {
            after.push_str(text.unwrap_or_default());
        }
    }
    seen_call.then_some(after)
}

fn parse(raw: &str) -> Value {
    serde_json::from_str(raw).unwrap_or_else(|err| panic!("reply is not JSON ({err}): {raw}"))
}

/// The JSON payloads of an SSE body, without the `[DONE]` sentinel.
fn sse_events(raw: &str) -> Vec<Value> {
    raw.lines()
        .filter_map(|line| line.strip_prefix("data:"))
        .map(str::trim)
        .filter(|data| !data.is_empty() && *data != "[DONE]")
        .map(|data| {
            serde_json::from_str(data)
                .unwrap_or_else(|err| panic!("SSE event is not JSON ({err}): {data}"))
        })
        .collect()
}

/// Parse a tool call's argument string; a string that is not JSON is a
/// finding in itself, so it fails loudly rather than comparing as text.
fn arguments(name: &str, raw: &str) -> Value {
    serde_json::from_str(raw)
        .unwrap_or_else(|err| panic!("tool call {name} arguments are not JSON ({err}): {raw:?}"))
}

fn str_field(value: &Value, key: &str) -> String {
    value[key].as_str().unwrap_or_default().to_string()
}

fn chat(response: &Value) -> Reply {
    let message = &response["choices"][0]["message"];
    let calls = message["tool_calls"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|call| {
            let name = str_field(&call["function"], "name");
            let args = arguments(
                &name,
                call["function"]["arguments"].as_str().unwrap_or("{}"),
            );
            (name, args)
        })
        .collect();
    Reply {
        body: str_field(message, "content"),
        reasoning: str_field(message, "reasoning_content"),
        calls,
        truncated: response["choices"][0]["finish_reason"] == "length",
    }
}

fn chat_stream(raw: &str) -> Reply {
    let mut reply = empty();
    let mut calls: BTreeMap<u64, (String, String)> = BTreeMap::new();
    for event in sse_events(raw) {
        assert!(event.get("error").is_none(), "Chat stream error: {event}");
        if event["choices"][0]["finish_reason"] == "length" {
            reply.truncated = true;
        }
        let delta = &event["choices"][0]["delta"];
        reply
            .body
            .push_str(delta["content"].as_str().unwrap_or_default());
        reply
            .reasoning
            .push_str(delta["reasoning_content"].as_str().unwrap_or_default());
        for call in delta["tool_calls"].as_array().into_iter().flatten() {
            let index = call["index"].as_u64().expect("streamed tool call index");
            let entry = calls.entry(index).or_default();
            entry
                .0
                .push_str(call["function"]["name"].as_str().unwrap_or_default());
            entry
                .1
                .push_str(call["function"]["arguments"].as_str().unwrap_or_default());
        }
    }
    reply.calls = finish_calls(calls);
    reply
}

fn responses(response: &Value) -> Reply {
    let mut reply = empty();
    reply.truncated = response["status"] == "incomplete";
    for item in response["output"]
        .as_array()
        .expect("Responses output array")
    {
        match item["type"].as_str().unwrap_or_default() {
            "reasoning" => {
                for part in item["content"].as_array().into_iter().flatten() {
                    reply
                        .reasoning
                        .push_str(part["text"].as_str().unwrap_or_default());
                }
            }
            "function_call" => {
                let name = str_field(item, "name");
                let args = arguments(&name, item["arguments"].as_str().unwrap_or("{}"));
                reply.calls.push((name, args));
            }
            "message" => {
                for part in item["content"].as_array().into_iter().flatten() {
                    if part["type"] == "output_text" {
                        reply
                            .body
                            .push_str(part["text"].as_str().unwrap_or_default());
                    }
                }
            }
            other => panic!("unexpected Responses output item {other:?}: {item}"),
        }
    }
    assert_eq!(
        response["output_text"].as_str().unwrap_or_default(),
        reply.body,
        "Responses output_text disagrees with its message items"
    );
    reply
}

fn responses_stream(raw: &str) -> Reply {
    let mut reply = empty();
    let mut calls: BTreeMap<u64, (String, String)> = BTreeMap::new();
    let mut completed = false;
    for event in sse_events(raw) {
        let index = event["output_index"].as_u64().unwrap_or_default();
        match event["type"].as_str().unwrap_or_default() {
            "response.output_text.delta" => reply.body.push_str(&str_field(&event, "delta")),
            "response.reasoning_text.delta" => {
                reply.reasoning.push_str(&str_field(&event, "delta"))
            }
            "response.output_item.added" if event["item"]["type"] == "function_call" => {
                calls.entry(index).or_default().0 = str_field(&event["item"], "name");
            }
            "response.function_call_arguments.delta" => {
                calls
                    .entry(index)
                    .or_default()
                    .1
                    .push_str(&str_field(&event, "delta"));
            }
            "response.completed" => completed = true,
            kind @ ("response.failed" | "response.error" | "response.incomplete") => {
                // `incomplete` is a length stop; it still carries the reply.
                assert_eq!(
                    kind, "response.incomplete",
                    "Responses stream error: {event}"
                );
                completed = true;
                reply.truncated |= kind == "response.incomplete";
            }
            _ => {}
        }
    }
    assert!(completed, "Responses stream never finished: {raw}");
    reply.calls = finish_calls(calls);
    reply
}

fn messages(response: &Value) -> Reply {
    let mut reply = empty();
    reply.truncated = response["stop_reason"] == "max_tokens";
    for block in response["content"]
        .as_array()
        .expect("Messages content array")
    {
        match block["type"].as_str().unwrap_or_default() {
            "text" => reply.body.push_str(&str_field(block, "text")),
            "thinking" => reply.reasoning.push_str(&str_field(block, "thinking")),
            "tool_use" => reply
                .calls
                .push((str_field(block, "name"), block["input"].clone())),
            other => panic!("unexpected Messages content block {other:?}: {block}"),
        }
    }
    reply
}

fn messages_stream(raw: &str) -> Reply {
    let mut reply = empty();
    // index -> (name, input from the start event, streamed partial JSON)
    let mut calls: BTreeMap<u64, (String, Value, String)> = BTreeMap::new();
    let mut stopped = false;
    for event in sse_events(raw) {
        let index = event["index"].as_u64().unwrap_or_default();
        match event["type"].as_str().unwrap_or_default() {
            "content_block_start" if event["content_block"]["type"] == "tool_use" => {
                let block = &event["content_block"];
                calls.insert(
                    index,
                    (
                        str_field(block, "name"),
                        block["input"].clone(),
                        String::new(),
                    ),
                );
            }
            "content_block_delta" => {
                let delta = &event["delta"];
                match delta["type"].as_str().unwrap_or_default() {
                    "text_delta" => reply.body.push_str(&str_field(delta, "text")),
                    "thinking_delta" => reply.reasoning.push_str(&str_field(delta, "thinking")),
                    "input_json_delta" => calls
                        .get_mut(&index)
                        .expect("input_json_delta for a started tool_use block")
                        .2
                        .push_str(&str_field(delta, "partial_json")),
                    _ => {}
                }
            }
            "message_delta" => {
                reply.truncated |= event["delta"]["stop_reason"] == "max_tokens";
            }
            "message_stop" => stopped = true,
            "error" => panic!("Messages stream error: {event}"),
            _ => {}
        }
    }
    assert!(stopped, "Messages stream never sent message_stop: {raw}");
    reply.calls = calls
        .into_values()
        .map(|(name, start_input, partial)| {
            let input = if partial.is_empty() {
                start_input
            } else {
                arguments(&name, &partial)
            };
            (name, input)
        })
        .collect();
    reply
}

fn finish_calls(calls: BTreeMap<u64, (String, String)>) -> Vec<(String, Value)> {
    calls
        .into_values()
        .map(|(name, raw)| {
            let args = arguments(&name, if raw.is_empty() { "{}" } else { &raw });
            (name, args)
        })
        .collect()
}

fn empty() -> Reply {
    Reply {
        body: String::new(),
        reasoning: String::new(),
        calls: Vec::new(),
        truncated: false,
    }
}
