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
use tower::ServiceExt;

use super::{collect_body, scripted_app};
use crate::server::ServerConfig;
use crate::server::model_provider::ScriptedStreamHandle;

/// Drive both replacement streams through the actual HTTP routes. Preview
/// tokens are not part of usage or the committed result.
async fn stream_frames(
    chat: bool,
    drive: impl FnOnce(&ScriptedStreamHandle),
) -> Vec<serde_json::Value> {
    let (app, handle, options_rx) = scripted_app(ServerConfig::default());
    let mut body = serde_json::json!({
        "model": "route-test-model", "stream": true, "diffusing": true, "stream_options": {"include_usage":true}
    });
    let path = if chat {
        body["messages"] = serde_json::json!([{"role":"user","content":"hi"}]);
        "/v1/chat/completions"
    } else {
        body["prompt"] = "hi".into();
        "/v1/completions"
    };
    let request = Request::post(path)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let response = app.oneshot(request).await.unwrap();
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
