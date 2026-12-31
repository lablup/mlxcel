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

//! What a client leaving does to its generation, on every generation route
//! (#4307): it is cancelled while it runs even with nothing to send, and a
//! request whose generation has ended completes.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tower::ServiceExt;

use super::{
    chat_request, collect_body, get_request, read_until, scripted_app, scripted_app_with_state,
    wait_until,
};
use crate::server::ServerConfig;
use crate::server::listen::{ServeOptions, serve};
use crate::server::model_provider::ScriptedStreamHandle;
use crate::server::transport::{HttpTimeouts, ListenTarget};

const MODEL: &str = "route-test-model";

/// `(path, body)` of every generation route.
fn routes(stream: bool) -> [(&'static str, Value); 5] {
    let messages = json!([{"role": "user", "content": "hi"}]);
    [
        (
            "/v1/chat/completions",
            json!({"model": MODEL, "stream": stream, "messages": messages}),
        ),
        (
            "/v1/completions",
            json!({"model": MODEL, "stream": stream, "prompt": "hi"}),
        ),
        ("/completion", json!({"stream": stream, "prompt": "hi"})),
        (
            "/v1/responses",
            json!({"model": MODEL, "stream": stream, "input": "hi"}),
        ),
        (
            "/v1/messages",
            json!({"model": MODEL, "stream": stream, "max_tokens": 16, "messages": messages}),
        ),
    ]
}

fn post(path: &str, body: &Value, conversation: Option<&str>) -> Request<Body> {
    let mut builder = Request::post(path).header("content-type", "application/json");
    if let Some(id) = conversation {
        builder = builder.header("x-conversation-id", id);
    }
    builder
        .body(Body::from(body.to_string()))
        .expect("request builds")
}

async fn dispatched(handle: &ScriptedStreamHandle, index: usize) -> Arc<AtomicBool> {
    wait_until("the generation is dispatched", || {
        handle.cancellation_flag(index).is_some()
    })
    .await;
    handle.cancellation_flag(index).expect("dispatched")
}

async fn assert_cancelled(what: &str, flag: &AtomicBool) {
    wait_until(&format!("{what} is cancelled"), || {
        flag.load(Ordering::Acquire)
    })
    .await;
}

#[tokio::test]
async fn a_dropped_stream_cancels_its_generation_with_no_send_in_flight() {
    let (app, handle, _options) = scripted_app(ServerConfig::default());
    for (index, (path, body)) in routes(true).into_iter().enumerate() {
        let response = app
            .clone()
            .oneshot(post(path, &body, None))
            .await
            .expect("stream request");
        assert_eq!(response.status(), StatusCode::OK, "{path}");
        let mut body = response.into_body();
        handle.token("alpha");
        read_until(&mut body, &mut Vec::new(), "alpha").await;
        let flag = dispatched(&handle, index).await;
        assert!(!flag.load(Ordering::Acquire), "{path}");
        drop(body);
        // No further token: only the drop can tell the worker.
        assert_cancelled(path, &flag).await;
        handle.finish();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_dropped_handler_cancels_its_non_streaming_generation() {
    for (path, body) in routes(false) {
        let (app, handle, _options, state) = scripted_app_with_state(ServerConfig::default());
        let slots = state.slots.clone();
        let request = tokio::spawn(app.oneshot(post(path, &body, None)));
        let flag = dispatched(&handle, 0).await;
        handle.token("alpha");
        assert!(!flag.load(Ordering::Acquire), "{path}");
        request.abort();
        assert_cancelled(path, &flag).await;
        assert!(request.await.expect_err("aborted").is_cancelled(), "{path}");
        // The generating thread sees the token by itself and gives the slot
        // back, though the worker has not answered yet.
        wait_until("the slot is released", || {
            slots.idle_count() == slots.total()
        })
        .await;
        handle.finish();
    }
}

#[tokio::test]
async fn an_answered_non_streaming_request_was_not_cancelled() {
    let (app, handle, _options) = scripted_app(ServerConfig::default());
    for (path, body) in routes(false) {
        handle.token("alpha");
        handle.finish();
        let response = app
            .clone()
            .oneshot(post(path, &body, None))
            .await
            .expect("request");
        assert_eq!(response.status(), StatusCode::OK, "{path}");
        let text = String::from_utf8(collect_body(response).await).expect("UTF-8");
        assert!(text.contains("alpha"), "{path}: {text}");
    }
}

/// With a resumable session (#1444) the generation runs on, and the session
/// replays what the client missed.
#[tokio::test]
async fn a_dropped_resumable_stream_keeps_generating_and_replays_in_full() {
    let (app, handle, _options) = scripted_app(ServerConfig::default());
    for (index, (path, body)) in routes(true).into_iter().enumerate() {
        let id = format!("conversation-{index}");
        let response = app
            .clone()
            .oneshot(post(path, &body, Some(&id)))
            .await
            .expect("stream request");
        let mut body = response.into_body();
        handle.token("alpha");
        let mut seen = Vec::new();
        read_until(&mut body, &mut seen, "alpha").await;
        let flag = dispatched(&handle, index).await;
        drop(body);
        handle.token("beta");
        handle.finish();
        // The replay follows the session to its end.
        let replay = app
            .clone()
            .oneshot(get_request(
                &format!("/v1/stream?conv_id={id}&from=0"),
                None,
            ))
            .await
            .expect("replay request");
        assert_eq!(replay.status(), StatusCode::OK, "{path}");
        let replay = collect_body(replay).await;
        assert!(replay.starts_with(&seen), "{path}");
        let replay = String::from_utf8(replay).expect("UTF-8");
        assert!(replay.contains("beta"), "{path}: {replay}");
        assert!(!flag.load(Ordering::Acquire), "{path}");
    }
}

/// A chat stream sends its role chunk, the tokens, then the finish chunk over
/// a 100-frame channel. Nobody reads here, so with 99 tokens the finish chunk
/// waits on a full channel after the generation call returned, and with more
/// the last tokens of a finished generation wait. A client leaving at either
/// point leaves a completed request.
#[tokio::test]
async fn a_client_leaving_after_the_last_token_leaves_a_completed_chat() {
    for tokens in [99, 100, 150] {
        let (app, handle, _options, state) = scripted_app_with_state(ServerConfig::default());
        let response = app
            .oneshot(chat_request(None, None, None))
            .await
            .expect("stream request");
        for _ in 0..tokens {
            handle.token("alpha");
        }
        handle.finish();
        wait_until("the generation ends", || handle.answered() == 1).await;
        let recorded = || state.metrics.requests_total.load(Ordering::Relaxed);
        if tokens == 99 {
            wait_until("the generation call returns", || recorded() == 1).await;
        }
        drop(response);
        wait_until("the streaming task exits", || {
            state.completion_controls.len_for_tests() == 0
        })
        .await;
        assert_eq!(recorded(), 1, "{tokens} tokens");
        let counted = state
            .metrics
            .completion_tokens_total
            .load(Ordering::Relaxed);
        assert_eq!(counted, tokens);
        let flag = handle.cancellation_flag(0).expect("dispatched");
        assert!(!flag.load(Ordering::Acquire), "{tokens} tokens");
    }
}

/// Serve `app` on an ephemeral port of the server's own listener.
async fn listen(app: axum::Router) -> String {
    let (tx, rx) = tokio::sync::oneshot::channel();
    tokio::spawn(async move {
        let target = ListenTarget::Tcp {
            host: "127.0.0.1".to_string(),
            port: 0,
        };
        let options = ServeOptions {
            timeouts: HttpTimeouts::from_secs(30),
            reuse_port: false,
            tls: None,
            shutdown: Default::default(),
            drain: Duration::ZERO,
        };
        let mut tx = Some(tx);
        let _ = serve(std::slice::from_ref(&target), app, options, |addr| {
            let _ = tx.take().expect("announced once").send(addr.to_string());
        })
        .await;
    });
    let announced = rx.await.expect("the server announces its address");
    let (_, address) = announced.rsplit_once("://").expect("a URL");
    address.to_string()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_closed_connection_cancels_its_generation_through_the_real_listener() {
    for stream in [true, false] {
        let (app, handle, _options) = scripted_app(ServerConfig::default());
        let address = listen(app).await;
        let mut client = TcpStream::connect(address).await.expect("connect");
        let (path, body) = &routes(stream)[0];
        let body = body.to_string();
        let request = format!(
            "POST {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n\
             Content-Length: {}\r\n\r\n{body}",
            body.len()
        );
        client.write_all(request.as_bytes()).await.expect("write");
        let flag = dispatched(&handle, 0).await;
        handle.token("alpha");
        if stream {
            tokio::time::timeout(Duration::from_secs(10), async {
                let mut seen = Vec::new();
                while !String::from_utf8_lossy(&seen).contains("alpha") {
                    assert_ne!(client.read_buf(&mut seen).await.expect("read"), 0);
                }
            })
            .await
            .expect("the first token arrives");
        }
        assert!(!flag.load(Ordering::Acquire), "stream={stream}");
        drop(client);
        assert_cancelled(&format!("stream={stream}"), &flag).await;
        handle.finish();
    }
}
