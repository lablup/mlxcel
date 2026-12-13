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

//! A bare Qwen3-Coder `<function=` block, without the `<tool_call>` wrapper,
//! through the real streaming and non-streaming handlers (#3959): every
//! route that parses tool calls reports the same call and the same visible
//! text in both modes, and a request without tools keeps the block as text.

use serde_json::{Value, json};

use super::{app_generating, post_bytes, post_sse, reconstruct_chat, tools};

const RAW: &str = concat!(
    "Checking.\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n",
    "</function>\nDone."
);
const VISIBLE: &str = "Checking.\n\nDone.";

fn chat_body(stream: bool, with_tools: bool) -> Value {
    let mut body = json!({
        "model": "tool-stream-test-model",
        "stream": stream,
        "messages": [{"role": "user", "content": "weather in Paris?"}],
    });
    if with_tools {
        body["tools"] = tools();
    }
    body
}

#[tokio::test]
async fn chat_streams_a_bare_block_as_the_final_parse_reads_it() {
    let response: Value = serde_json::from_slice(
        &post_bytes(
            app_generating(RAW),
            "/v1/chat/completions",
            chat_body(false, true),
        )
        .await,
    )
    .unwrap();
    let message = &response["choices"][0]["message"];
    assert_eq!(message["content"], VISIBLE, "{response}");
    assert_eq!(message["tool_calls"][0]["function"]["name"], "get_weather");

    let frames = post_sse(
        app_generating(RAW),
        "/v1/chat/completions",
        chat_body(true, true),
    )
    .await;
    let content: String = frames
        .iter()
        .filter_map(|(_, chunk)| chunk["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(content, VISIBLE);
    let (calls, finish) = reconstruct_chat(&frames);
    assert_eq!(finish.as_deref(), Some("tool_calls"));
    assert_eq!(calls.len(), 1, "{calls:?}");
    let call = &calls[&0];
    assert_eq!(call.name.as_deref(), Some("get_weather"));
    let args: Value = serde_json::from_str(&call.arguments).unwrap();
    assert_eq!(args, json!({"city": "Paris"}));
}

#[tokio::test]
async fn chat_without_tools_keeps_a_bare_block_as_text_in_both_modes() {
    let response: Value = serde_json::from_slice(
        &post_bytes(
            app_generating(RAW),
            "/v1/chat/completions",
            chat_body(false, false),
        )
        .await,
    )
    .unwrap();
    assert_eq!(response["choices"][0]["message"]["content"], RAW);

    let frames = post_sse(
        app_generating(RAW),
        "/v1/chat/completions",
        chat_body(true, false),
    )
    .await;
    let content: String = frames
        .iter()
        .filter_map(|(_, chunk)| chunk["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(content, RAW);
}

#[tokio::test]
async fn responses_streams_a_bare_block_as_the_final_parse_reads_it() {
    let body = |stream: bool| {
        json!({
            "model": "tool-stream-test-model",
            "stream": stream,
            "input": "weather in Paris?",
            "tools": [{
                "type": "function",
                "name": "get_weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
            }]
        })
    };
    let response: Value = serde_json::from_slice(
        &post_bytes(app_generating(RAW), "/v1/responses", body(false)).await,
    )
    .unwrap();
    let calls = |output: &Value| -> Vec<String> {
        output
            .as_array()
            .expect("output items")
            .iter()
            .filter(|item| item["type"] == "function_call")
            .map(|item| item["name"].as_str().unwrap_or_default().to_string())
            .collect()
    };
    assert_eq!(calls(&response["output"]), ["get_weather"], "{response}");
    let text = response["output_text"].as_str().unwrap_or_default();
    assert!(
        text.contains("Checking.") && text.contains("Done."),
        "{text:?}"
    );
    assert!(!text.contains("<function="), "{text:?}");

    let frames = post_sse(app_generating(RAW), "/v1/responses", body(true)).await;
    let streamed: String = frames
        .iter()
        .filter(|(event, data)| {
            event.as_deref() == Some("response.output_text.delta")
                || data["type"] == "response.output_text.delta"
        })
        .filter_map(|(_, data)| data["delta"].as_str())
        .collect();
    let completed = frames
        .iter()
        .find(|(_, data)| data["type"] == "response.completed")
        .map(|(_, data)| &data["response"])
        .expect("response.completed");
    assert_eq!(calls(&completed["output"]), ["get_weather"]);
    assert_eq!(completed["output_text"].as_str().unwrap_or_default(), text);
    assert_eq!(streamed, text);
}

#[tokio::test]
async fn anthropic_streams_a_bare_block_as_the_final_parse_reads_it() {
    let mut body = json!({
        "model": "tool-stream-test-model", "max_tokens": 256,
        "messages": [{"role": "user", "content": "weather?"}],
        "tools": [{"name": "get_weather", "input_schema": {"type": "object"}}]
    });
    let response: Value = serde_json::from_slice(
        &post_bytes(app_generating(RAW), "/v1/messages", body.clone()).await,
    )
    .unwrap();
    let blocks = response["content"].as_array().expect("content blocks");
    let text: String = blocks
        .iter()
        .filter(|block| block["type"] == "text")
        .filter_map(|block| block["text"].as_str())
        .collect();
    let calls: Vec<&str> = blocks
        .iter()
        .filter(|block| block["type"] == "tool_use")
        .filter_map(|block| block["name"].as_str())
        .collect();
    assert_eq!(calls, ["get_weather"], "{response}");
    assert!(!text.contains("<function="), "{text:?}");

    body["stream"] = json!(true);
    let frames = post_sse(app_generating(RAW), "/v1/messages", body).await;
    let streamed: String = frames
        .iter()
        .filter(|(_, frame)| frame["delta"]["type"] == "text_delta")
        .filter_map(|(_, frame)| frame["delta"]["text"].as_str())
        .collect();
    let streamed_calls: Vec<&str> = frames
        .iter()
        .filter(|(_, data)| data["type"] == "content_block_start")
        .map(|(_, data)| &data["content_block"])
        .filter(|block| block["type"] == "tool_use")
        .filter_map(|block| block["name"].as_str())
        .collect();
    assert_eq!(streamed_calls, ["get_weather"]);
    assert_eq!(streamed, text);
}
