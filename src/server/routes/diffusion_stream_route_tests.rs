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

use axum::body::Body;
use axum::http::{Request, StatusCode};
use serde_json::{Value, json};
use tower::ServiceExt;

use super::{collect_body, scripted_app, scripted_app_with_state};
use crate::server::ServerConfig;
use crate::server::model_provider::ScriptedStreamHandle;

/// Drive both replacement streams through the actual HTTP routes. Preview
/// tokens are not part of usage or the committed result.
async fn stream_frames(
    chat: bool,
    drive: impl FnOnce(&ScriptedStreamHandle),
) -> Vec<serde_json::Value> {
    let (path, body) = if chat {
        (
            "/v1/chat/completions",
            json!({"messages":[{"role":"user","content":"hi"}]}),
        )
    } else {
        ("/v1/completions", json!({"prompt":"hi"}))
    };
    stream_request_frames(path, body, drive).await
}

fn request(path: &str, body: &Value) -> Request<Body> {
    Request::post(path)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap()
}

async fn stream_request_frames(
    path: &str,
    mut body: Value,
    drive: impl FnOnce(&ScriptedStreamHandle),
) -> Vec<Value> {
    let (app, handle, options_rx) = scripted_app(ServerConfig::default());
    body["model"] = "route-test-model".into();
    body["stream"] = true.into();
    body["diffusing"] = true.into();
    body["stream_options"] = json!({"include_usage":true});
    let response = app.oneshot(request(path, &body)).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    drive(&handle);
    let bytes = String::from_utf8(collect_body(response).await).unwrap();
    assert!(options_rx.try_recv().unwrap().diffusion.diffusing);
    let mut events: Vec<_> = bytes
        .lines()
        .filter_map(|line| line.strip_prefix("data:").map(str::trim))
        .collect();
    assert_eq!(events.pop(), Some("[DONE]"));
    let mut frames: Vec<serde_json::Value> = events
        .into_iter()
        .map(|s| serde_json::from_str(s).unwrap())
        .collect();
    let usage = frames.pop().unwrap();
    assert_eq!(usage["usage"]["completion_tokens"], 1);
    assert_eq!(usage["choices"], serde_json::json!([]));
    frames
}

async fn diffusing_frames(
    chat: bool,
    previews: &[&str],
    committed: &str,
) -> Vec<serde_json::Value> {
    stream_frames(chat, |handle| {
        for text in previews {
            handle.snapshot(text);
        }
        handle.commit(committed);
    })
    .await
}

#[tokio::test]
async fn autoregressive_streams_ignore_diffusing_and_keep_append_semantics() {
    for chat in [false, true] {
        let frames = stream_frames(chat, |handle| {
            handle.token("answer");
            handle.finish();
        })
        .await;
        let finish = &frames.last().unwrap()["choices"][0];
        assert_eq!(finish["finish_reason"], "stop");
        if chat {
            assert_eq!(frames[1]["choices"][0]["delta"]["content"], "answer");
            assert!(finish["delta"]["content"].is_null());
        } else {
            assert_eq!(frames[0]["choices"][0]["text"], "answer");
            assert_eq!(finish["text"], "");
        }
    }
}

#[tokio::test]
async fn diffusing_chat_replaces_both_channels_and_finishes_with_committed_text() {
    let frames = diffusing_frames(
        true,
        &[
            "<think>draft</think>wrong",
            "<think>draft</think>wrong",
            "revised",
        ],
        "<think>sure</think>final",
    )
    .await;
    assert_eq!(frames.len(), 4);
    assert_eq!(frames[0]["choices"][0]["delta"]["role"], "assistant");
    for (frame, (thoughts, answer, finish)) in frames[1..].iter().zip([
        ("draft", "wrong", None),
        ("", "revised", None),
        ("sure", "final", Some("stop")),
    ]) {
        let choice = &frame["choices"][0];
        assert_eq!(choice["delta"]["content"], answer);
        assert_eq!(choice["delta"]["reasoning_content"], thoughts);
        assert_eq!(choice["finish_reason"].as_str(), finish);
    }
}

#[tokio::test]
async fn diffusing_completion_keeps_last_snapshot_even_if_final_text_is_identical() {
    let frames = diffusing_frames(false, &["old", "new"], "new").await;
    assert_eq!(frames.len(), 3);
    for (frame, (text, finish)) in
        frames
            .iter()
            .zip([("old", None), ("new", None), ("new", Some("stop"))])
    {
        let choice = &frame["choices"][0];
        assert_eq!(choice["text"], text);
        assert_eq!(choice["finish_reason"].as_str(), finish);
    }
}

#[tokio::test]
async fn diffusing_without_an_interval_tick_still_returns_a_final_snapshot() {
    for chat in [false, true] {
        let frames = diffusing_frames(chat, &[""], "committed").await;
        assert_eq!(frames.len(), if chat { 2 } else { 1 });
        let choice = &frames.last().unwrap()["choices"][0];
        let text = if chat {
            &choice["delta"]["content"]
        } else {
            &choice["text"]
        };
        assert_eq!(text, "committed");
        assert_eq!(choice["finish_reason"], "stop");
    }
}

/// Compare the same committed generation through the JSON and SSE routes.
/// Give the stream a different preview so the result must come from the commit.
async fn chat_parity(mut body: Value, preview: &str, committed: &str) -> (Value, Vec<Value>) {
    let path = "/v1/chat/completions";
    body["model"] = "route-test-model".into();
    let (app, handle, _options) = scripted_app(ServerConfig::default());
    handle.commit(committed);
    let response = app.oneshot(request(path, &body)).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let reply: Value = serde_json::from_slice(&collect_body(response).await).unwrap();

    let frames = stream_request_frames(path, body, |handle| {
        handle.snapshot(preview);
        handle.commit(committed);
    })
    .await;
    (reply["choices"][0].clone(), frames)
}

#[tokio::test]
async fn diffusing_echo_prefill_preserves_space_at_the_continuation_boundary() {
    let body = json!({"echo":true, "messages":[
        {"role":"user","content":"hi"}, {"role":"assistant","content":"Hello"}
    ]});
    let (reply, frames) = chat_parity(body, " there", " world").await;
    assert_eq!(reply["message"]["content"], "Hello world");
    assert!(
        frames
            .iter()
            .any(|f| f["choices"][0]["delta"]["content"] == "Hello there")
    );
    let finish = &frames.last().unwrap()["choices"][0];
    assert_eq!(finish["finish_reason"], "stop");
    assert_eq!(finish["delta"]["content"], reply["message"]["content"]);
}

#[tokio::test]
async fn diffusing_gemma_tool_call_matches_nonstreaming_without_leaking_syntax() {
    let body = json!({
        "messages":[{"role":"user","content":"What is the weather?"}],
        "tools":[{"type":"function","function":{
            "name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}
        }}]
    });
    let committed = r#"<think>check</think>Looking it up.<|tool_call>call:get_weather{city:<|"|>Paris<|"|>}<tool_call|>"#;
    let (reply, frames) = chat_parity(body, "draft", committed).await;
    let message = &reply["message"];
    assert_eq!(message["content"], "Looking it up.");
    assert_eq!(message["reasoning_content"], "check");
    assert_eq!(reply["finish_reason"], "tool_calls");
    let finish = &frames.last().unwrap()["choices"][0];
    assert_eq!(finish["finish_reason"], reply["finish_reason"]);
    assert_eq!(finish["delta"]["content"], message["content"]);
    assert_eq!(
        finish["delta"]["reasoning_content"],
        message["reasoning_content"]
    );

    let calls: Vec<_> = frames
        .iter()
        .filter_map(|frame| frame["choices"][0]["delta"]["tool_calls"].as_array())
        .flatten()
        .collect();
    assert_eq!(message["tool_calls"].as_array().unwrap().len(), 1);
    let expected = &message["tool_calls"][0]["function"];
    let mut names = Vec::new();
    let mut arguments = String::new();
    for delta in calls {
        assert_eq!(delta["index"], 0);
        if let Some(name) = delta["function"]["name"].as_str() {
            names.push(name);
        }
        if let Some(fragment) = delta["function"]["arguments"].as_str() {
            arguments.push_str(fragment);
        }
    }
    assert_eq!(names, ["get_weather"]);
    assert_eq!(names[0], expected["name"]);
    assert_eq!(arguments, expected["arguments"]);
    let args: Value = serde_json::from_str(&arguments).unwrap();
    assert_eq!(args, json!({"city":"Paris"}));
}

/// Stream `body` from a server that previews, offer 40 drafts while the client
/// reads nothing, end the generation with `end`, then read the whole response.
async fn read_late(path: &str, mut body: Value, end: impl FnOnce(&ScriptedStreamHandle)) -> String {
    let (_, handle, _options, mut state) = scripted_app_with_state(ServerConfig::default());
    state.denoising_previews = true;
    body["model"] = "route-test-model".into();
    body["stream"] = true.into();
    body["diffusing"] = true.into();
    body["stream_options"] = json!({"include_usage":true});
    let response = crate::server::create_app(state)
        .oneshot(request(path, &body))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    for step in 0..40 {
        handle.preview(&format!("draft {step}"));
        // Long enough for the route to take each one it has room for.
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
    end(&handle);
    String::from_utf8(collect_body(response).await).unwrap()
}

/// The frames of a response, which must end in `[DONE]`.
fn frames_before_done(text: &str) -> Vec<Value> {
    let mut events: Vec<_> = text
        .lines()
        .filter_map(|line| line.strip_prefix("data:").map(str::trim))
        .collect();
    assert_eq!(events.pop(), Some("[DONE]"), "{text}");
    events
        .into_iter()
        .map(|event| serde_json::from_str(event).unwrap())
        .collect()
}

/// A client that does not read gets a few drafts and the answer, not the whole
/// text once per step: the previews it has not taken replace each other.
#[tokio::test]
async fn an_unread_preview_stream_queues_only_a_few_drafts() {
    for (path, body) in [
        (
            "/v1/chat/completions",
            json!({"messages":[{"role":"user","content":"hi"}]}),
        ),
        ("/v1/completions", json!({"prompt":"hi"})),
    ] {
        let text = read_late(path, body, |handle| handle.commit("answer")).await;
        let drafts = text.matches("draft ").count();
        // Two queued, one the route waits to queue, one in the slot; a chat
        // chunk names its text once, and the role chunk takes a place.
        assert!((1..=4).contains(&drafts), "{path}: {drafts} drafts\n{text}");
        assert!(text.contains("draft 39"), "{path}: the newest is kept");
        let frames = frames_before_done(&text);
        let [.., finish, usage] = frames.as_slice() else {
            panic!("{path}: {text}");
        };
        assert_eq!(finish["choices"][0]["finish_reason"], "stop", "{path}");
        assert!(finish.to_string().contains("answer"), "{path}");
        assert_eq!(usage["usage"]["completion_tokens"], 1, "{path}");
    }
}

/// Only previews give way on the short queue: the tool calls, the finish chunk
/// and the usage chunk of the answer all arrive, in that order.
#[tokio::test]
async fn an_unread_preview_stream_keeps_tool_calls_finish_and_usage() {
    let body = json!({
        "messages":[{"role":"user","content":"What is the weather?"}],
        "tools":[{"type":"function","function":{
            "name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}
        }}]
    });
    let committed =
        r#"Looking it up.<|tool_call>call:get_weather{city:<|"|>Paris<|"|>}<tool_call|>"#;
    let text = read_late("/v1/chat/completions", body, |handle| {
        handle.commit(committed)
    })
    .await;
    let frames = frames_before_done(&text);
    let calls: Vec<_> = (0..frames.len())
        .filter(|&at| frames[at]["choices"][0]["delta"]["tool_calls"].is_array())
        .collect();
    let finish = frames.len() - 2;
    assert!(!calls.is_empty(), "{text}");
    assert!(calls.iter().all(|&at| at < finish), "{text}");
    let newest = frames
        .iter()
        .position(|frame| frame["choices"][0]["delta"]["content"] == "draft 39")
        .expect("the newest draft");
    assert!(newest < calls[0], "{text}");
    let choice = &frames[finish]["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls");
    assert_eq!(choice["delta"]["content"], "Looking it up.");
    assert_eq!(frames[finish + 1]["usage"]["completion_tokens"], 1);
}

/// A generation that fails behind a full queue still reports the error, after
/// the newest draft and ahead of the finish chunk.
#[tokio::test]
async fn an_unread_preview_stream_keeps_the_error_and_finish_frames() {
    for (path, body) in [
        (
            "/v1/chat/completions",
            json!({"messages":[{"role":"user","content":"hi"}]}),
        ),
        ("/v1/completions", json!({"prompt":"hi"})),
    ] {
        let text = read_late(path, body, |handle| handle.fail("the model failed")).await;
        let frames = frames_before_done(&text);
        let [.., draft, error, finish] = frames.as_slice() else {
            panic!("{path}: {text}");
        };
        assert!(draft.to_string().contains("draft 39"), "{path}: {text}");
        assert!(error["error"].is_object(), "{path}: {text}");
        assert_eq!(finish["choices"][0]["finish_reason"], "error", "{path}");
    }
}
