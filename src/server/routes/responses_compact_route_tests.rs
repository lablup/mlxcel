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

//! `POST /v1/responses/compact` and capsule replay on `/v1/responses`
//! (issue #2397), through the real router against a scripted model and a
//! one-token-per-byte tokenizer.

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};

use axum::Router;
use axum::body::Body;
use axum::http::{Method, Request, StatusCode, header};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tower::ServiceExt;

use crate::server::conversation_store::{ConversationStore, ConversationStoreConfig};
use crate::server::model_provider::ScriptedStreamHandle;
use crate::server::responses_compaction::SUMMARY_INSTRUCTION;
use crate::server::responses_store::{ResponsesStore, ResponsesStoreConfig};
use crate::server::state::ModelMediaSupport;
use crate::server::{AppState, ChatTemplateProcessor, ModelProvider, ServerConfig, create_app};
use crate::tokenizer::MlxcelTokenizer;

const TEMPLATE: &str = "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}\
{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}";

/// Marks every turn compaction should summarize away.
const OLD: &str = "OLDTURN";
const SUMMARY: &str = "HANDOFF-SUMMARY";

struct Harness {
    app: Router,
    conversations: Arc<ConversationStore>,
    handle: ScriptedStreamHandle,
    prompts: mpsc::Receiver<String>,
    _options: mpsc::Receiver<crate::server::ServerGenerateOptions>,
}

fn harness(config: ServerConfig) -> Harness {
    let (options_tx, options_rx) = mpsc::channel();
    let (prompt_tx, prompt_rx) = mpsc::channel();
    let (provider, handle) =
        ModelProvider::scripted_streaming_for_route_tests_with_prompts(options_tx, prompt_tx);
    let provider = Arc::new(provider);
    let batch_metrics = provider.batch_metrics().clone();
    let conversations = Arc::new(ConversationStore::new(ConversationStoreConfig::default()));
    let state = AppState::new(
        provider,
        config,
        ChatTemplateProcessor::with_template(TEMPLATE.to_string()),
        MlxcelTokenizer::stub_all_byte_fallback(),
        PathBuf::from("compact-test-model"),
        batch_metrics,
    )
    .with_conversation_store(Some(conversations.clone()))
    .with_responses_store(Some(Arc::new(ResponsesStore::new(
        ResponsesStoreConfig::default(),
    ))));
    Harness {
        app: create_app(state),
        conversations,
        handle,
        prompts: prompt_rx,
        _options: options_rx,
    }
}

impl Harness {
    /// POST `body`; `tokens`, when given, script the one generation it runs.
    async fn post(&self, path: &str, body: &Value, tokens: Option<&[&str]>) -> (StatusCode, Value) {
        if let Some(tokens) = tokens {
            for token in tokens {
                self.handle.token(token);
            }
            self.handle.finish();
        }
        let request = Request::builder()
            .method(Method::POST)
            .uri(path)
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(body.to_string()))
            .expect("request builds");
        let response = self
            .app
            .clone()
            .oneshot(request)
            .await
            .expect("router responds");
        let status = response.status();
        let bytes = axum::body::to_bytes(response.into_body(), 4 * 1024 * 1024)
            .await
            .expect("body collects");
        (status, serde_json::from_slice(&bytes).unwrap_or_default())
    }

    /// POST `body` and return the raw SSE frames it answered with.
    async fn post_sse(&self, path: &str, body: &Value, tokens: &[&str]) -> Vec<String> {
        for token in tokens {
            self.handle.token(token);
        }
        self.handle.finish();
        let request = Request::builder()
            .method(Method::POST)
            .uri(path)
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(body.to_string()))
            .expect("request builds");
        let response = self
            .app
            .clone()
            .oneshot(request)
            .await
            .expect("router responds");
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(response.into_body(), 4 * 1024 * 1024)
            .await
            .expect("body collects");
        let text = String::from_utf8(bytes.to_vec()).expect("SSE is UTF-8");
        text.split("\n\n")
            .filter(|frame| !frame.trim().is_empty())
            .map(|frame| frame.to_string())
            .collect()
    }
}

fn history() -> Value {
    let filler = "x".repeat(300);
    json!([
        {"type": "message", "role": "system", "content": "SYS"},
        {"type": "message", "role": "user", "content": format!("{OLD} q1 {filler}")},
        {"type": "message", "role": "assistant", "content": format!("{OLD} a1 {filler}")},
        {"type": "function_call", "call_id": "c1", "name": "lookup", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "c1", "output": format!("{OLD} result {filler}")},
        {"type": "message", "role": "user", "content": "latest question"},
    ])
}

fn compact_body(input: Value) -> Value {
    json!({"model": "compact-test-model", "input": input, "keep_tokens": 32})
}

fn error_code(body: &Value) -> Option<&str> {
    body["error"]["code"].as_str()
}

#[tokio::test]
async fn responses_summary_output_budget_uses_the_model_window_not_the_slot_limit() {
    let slot = 2304;
    let window = 4096;
    let budget = 1900;
    let h = harness(ServerConfig {
        context_size: window,
        max_kv_size: Some(slot),
        ..Default::default()
    });
    let mut body = compact_body(history());
    body["max_output_tokens"] = json!(budget);
    let (status, compacted) = h
        .post("/v1/responses/compact", &body, Some(&[SUMMARY]))
        .await;
    assert_eq!(status, StatusCode::OK, "{compacted}");
    let prompt = h.prompts.try_recv().expect("summary reached the worker");
    // The byte-fallback fixture has one token per byte.
    assert!(prompt.len() < slot);
    assert!((slot + 1..=window).contains(&(prompt.len() + budget)));
}

#[tokio::test]
async fn compact_returns_retained_items_and_one_capsule_that_replays() {
    let h = harness(ServerConfig::default());
    let (status, compacted) = h
        .post(
            "/v1/responses/compact",
            &compact_body(history()),
            Some(&[SUMMARY]),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{compacted}");
    assert_eq!(compacted["object"], "response.compaction");
    let output = compacted["output"].as_array().expect("output array");
    let capsules: Vec<&Value> = output
        .iter()
        .filter(|i| i["type"] == "compaction")
        .collect();
    assert_eq!(capsules.len(), 1, "{output:?}");
    assert_eq!(
        output.last(),
        Some(capsules[0]),
        "the capsule ends the output"
    );
    assert!(
        capsules[0]["id"]
            .as_str()
            .is_some_and(|id| id.starts_with("cmp_"))
    );
    assert_eq!(output[0]["role"], "system", "instructions keep their role");
    assert_eq!(output[1]["content"], "latest question");
    assert_eq!(output.len(), 3, "{output:?}");
    let usage = &compacted["usage"];
    assert_eq!(
        usage["total_tokens"].as_u64(),
        Some(usage["input_tokens"].as_u64().unwrap() + usage["output_tokens"].as_u64().unwrap())
    );
    assert_eq!(usage["output_tokens"], 1, "usage counts the summary pass");

    // One summary pass, over the discarded turns plus the handoff instruction.
    let summary_prompt = h.prompts.try_recv().expect("summary generation ran");
    assert!(summary_prompt.contains(OLD) && summary_prompt.contains(&SUMMARY_INSTRUCTION[..40]));
    assert!(h.prompts.try_recv().is_err(), "exactly one generation");

    // Replay: `[...output, new user message]` renders the summary, not the
    // discarded turns.
    let mut input = output.clone();
    input.push(json!({"type": "message", "role": "user", "content": "follow up"}));
    let body = json!({"model": "compact-test-model", "input": input, "store": true});
    let (status, response) = h.post("/v1/responses", &body, Some(&["ok"])).await;
    assert_eq!(status, StatusCode::OK, "{response}");
    let prompt = h.prompts.try_recv().expect("generation ran");
    for kept in ["SYS", SUMMARY, "latest question", "follow up"] {
        assert!(prompt.contains(kept), "{kept} missing from {prompt}");
    }
    assert!(!prompt.contains(OLD), "discarded turns replayed: {prompt}");

    // A chained turn rehydrates the stored capsule and expands it again.
    let chained = json!({
        "model": "compact-test-model",
        "previous_response_id": response["id"],
        "input": "and then",
        "store": true,
    });
    let (status, body) = h.post("/v1/responses", &chained, Some(&["ok"])).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let prompt = h.prompts.try_recv().expect("generation ran");
    assert!(
        prompt.contains(SUMMARY) && prompt.contains("and then"),
        "{prompt}"
    );
    assert!(!prompt.contains(OLD), "{prompt}");
    let next = json!({"model": "compact-test-model", "previous_response_id": body["id"],
        "input": "third continuation", "store": false});
    let (status, body) = h.post("/v1/responses", &next, Some(&["ok"])).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let prompt = h.prompts.try_recv().expect("third generation ran");
    for kept in [
        "SYS",
        SUMMARY,
        "latest question",
        "follow up",
        "and then",
        "third continuation",
    ] {
        assert!(prompt.contains(kept), "{kept} missing from {prompt}");
    }
    assert!(!prompt.contains(OLD), "{prompt}");

    // A chained turn that resends the system message renders it once: the
    // stored input already carries it in front of the capsule.
    let resent = json!({
        "model": "compact-test-model",
        "previous_response_id": response["id"],
        "input": [
            {"type": "message", "role": "system", "content": "SYS"},
            {"type": "message", "role": "user", "content": "resent"},
        ],
        "store": false,
    });
    let (status, body) = h.post("/v1/responses", &resent, Some(&["ok"])).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let prompt = h.prompts.try_recv().expect("generation ran");
    assert_eq!(prompt.matches("<|system|>SYS").count(), 1, "{prompt}");
    assert!(
        prompt.contains(SUMMARY) && prompt.contains("resent"),
        "{prompt}"
    );
}

/// A 1x1 PNG served by a loopback origin that counts its connections.
const PNG_BASE64: &str =
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO2N1ekAAAAASUVORK5CYII=";

async fn png_origin() -> (String, Arc<AtomicUsize>, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("loopback listener binds");
    let addr = listener.local_addr().expect("listener address");
    let hits = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&hits);
    let png = base64::Engine::decode(&base64::engine::general_purpose::STANDARD, PNG_BASE64)
        .expect("png decodes");
    let server = tokio::spawn(async move {
        while let Ok((mut socket, _)) = listener.accept().await {
            counter.fetch_add(1, Ordering::SeqCst);
            let mut request = [0u8; 2048];
            let _ = socket.read(&mut request).await;
            let head = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                png.len()
            );
            let _ = socket.write_all(head.as_bytes()).await;
            let _ = socket.write_all(&png).await;
        }
    });
    (format!("http://{addr}/cat.png"), hits, server)
}

/// Run one compaction over a two-image history against a provider that
/// counts media on the "worker"; return the image fetches it made and the
/// prompt of every count-only request it sent.
async fn compact_two_image_history() -> (usize, Vec<String>, (usize, Vec<Option<usize>>)) {
    compact_two_image_history_with(true).await
}

/// `scheduler_admission` false models a worker that cannot run the
/// expanded-prompt check (a dedicated loop).
async fn compact_two_image_history_with(
    scheduler_admission: bool,
) -> (usize, Vec<String>, (usize, Vec<Option<usize>>)) {
    let _private = crate::server::media_net::allow_private_media_urls_in_tests();
    let (url, hits, server) = png_origin().await;
    let (options_tx, options_rx) = mpsc::channel();
    let (count_tx, count_rx) = mpsc::channel();
    // Counts media on the "worker" (image soft tokens included) and answers
    // every generation with one token, which serves as the summary.
    let provider = Arc::new(
        ModelProvider::media_expanding_for_route_tests_with_count_prompts(options_tx, 50, count_tx),
    );
    let batch_metrics = provider.batch_metrics().clone();
    if !scheduler_admission {
        batch_metrics.withdraw_prompt_admission_for_tests();
    }
    let state = AppState::new(
        provider,
        ServerConfig::default(),
        ChatTemplateProcessor::with_template(TEMPLATE.to_string()),
        MlxcelTokenizer::stub_all_byte_fallback(),
        PathBuf::from("compact-test-model"),
        batch_metrics,
    )
    .with_media_support(ModelMediaSupport {
        image: true,
        ..ModelMediaSupport::default()
    });
    let window = state.effective_context_size();
    let app = create_app(state);
    let input = json!([
        {"type": "message", "role": "user", "content": [
            {"type": "input_text", "text": format!("{OLD} look {}", "x".repeat(300))},
            {"type": "input_image", "image_url": url},
        ]},
        {"type": "message", "role": "assistant", "content": format!("{OLD} {}", "y".repeat(300))},
        {"type": "message", "role": "user", "content": [
            {"type": "input_text", "text": "and again"},
            {"type": "input_image", "image_url": url},
        ]},
        {"type": "message", "role": "assistant", "content": "seen"},
        {"type": "message", "role": "user", "content": "latest"},
    ]);
    let request = Request::builder()
        .method(Method::POST)
        .uri("/v1/responses/compact")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(compact_body(input).to_string()))
        .expect("request builds");
    let response = app.oneshot(request).await.expect("router responds");
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
        .await
        .expect("body collects");
    assert_eq!(
        status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&bytes)
    );
    server.abort();
    let log: Vec<_> = count_rx.try_iter().collect();
    // The summary generation is the last generating request.
    let checks = log
        .iter()
        .filter(|request| !request.count_only)
        .map(|request| request.check_context)
        .collect();
    let counted = log
        .into_iter()
        .filter(|request| request.count_only)
        .map(|request| request.prompt)
        .collect();
    drop(options_rx);
    (hits.load(Ordering::SeqCst), counted, (window, checks))
}

#[tokio::test]
async fn a_compaction_reads_each_image_url_once() {
    let (hits, _, _) = compact_two_image_history().await;
    assert_eq!(hits, 1, "one fetch for the whole compaction");
}

#[tokio::test]
async fn media_compaction_does_not_count_the_summary_prompt_on_the_worker() {
    let (_, counted, _) = compact_two_image_history().await;
    assert!(
        !counted.is_empty(),
        "the history itself is counted on the worker"
    );
    assert!(
        counted
            .iter()
            .all(|prompt| !prompt.contains(SUMMARY_INSTRUCTION)),
        "the summary prompt was counted on the worker: {counted:?}"
    );
}

#[tokio::test]
async fn media_summary_without_scheduler_admission_is_counted_not_checked() {
    let (_, counted, (_, checks)) = compact_two_image_history_with(false).await;
    assert!(
        counted
            .iter()
            .any(|prompt| prompt.contains(SUMMARY_INSTRUCTION)),
        "the summary prompt must be counted on the worker: {counted:?}"
    );
    assert!(
        checks.iter().all(Option::is_none),
        "no generation may carry an expanded check here: {checks:?}"
    );
}

#[tokio::test]
async fn media_compaction_summary_carries_the_expanded_prompt_check() {
    let (_, _, (window, checks)) = compact_two_image_history().await;
    assert_eq!(
        checks.last().copied().flatten(),
        Some(window),
        "the summary generation must carry the expanded check: {checks:?}"
    );
}

#[tokio::test]
async fn unversioned_alias_compacts_and_counts_the_replayed_prompt() {
    let h = harness(ServerConfig::default());
    let (status, compacted) = h
        .post(
            "/responses/compact",
            &compact_body(history()),
            Some(&[SUMMARY]),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{compacted}");
    let _ = h.prompts.try_recv();
    let input = compacted["output"].clone();
    let (status, original) = h
        .post(
            "/v1/responses/input_tokens",
            &json!({"model": "m", "input": history()}),
            None,
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{original}");
    let (status, replayed) = h
        .post(
            "/v1/responses/input_tokens",
            &json!({"model": "m", "input": input}),
            None,
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{replayed}");
    assert!(replayed["input_tokens"].as_u64() < original["input_tokens"].as_u64());
}

#[tokio::test]
async fn a_summary_that_is_not_shorter_fails_with_context_length_exceeded() {
    let h = harness(ServerConfig::default());
    let long = "z".repeat(3000);
    let (status, body) = h
        .post(
            "/v1/responses/compact",
            &compact_body(history()),
            Some(&[long.as_str()]),
        )
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(error_code(&body), Some("context_length_exceeded"), "{body}");
    assert!(
        body.get("output").is_none(),
        "no compacted context returned"
    );
}

#[tokio::test]
async fn a_summary_cut_at_max_output_tokens_is_refused_without_a_retry() {
    // Only automatic compaction retries; this route keeps the client's budget.
    let h = harness(ServerConfig::default());
    h.handle.token("cut");
    h.handle.finish_length();
    let mut request = compact_body(history());
    request["max_output_tokens"] = json!(64);
    let (status, body) = h.post("/v1/responses/compact", &request, None).await;
    assert_eq!(status, StatusCode::BAD_GATEWAY, "{body}");
    assert_eq!(body["error"]["type"], "server_error", "{body}");
    let message = body["error"]["message"].as_str().expect("message");
    assert!(
        message.contains("max_output_tokens (64)") && message.contains("raise max_output_tokens"),
        "{message}"
    );
    assert_eq!(h.prompts.try_iter().count(), 1, "one summary generation");
}

#[tokio::test]
async fn history_over_one_window_fails_without_generating() {
    let h = harness(ServerConfig {
        context_size: 256,
        ..ServerConfig::default()
    });
    let (status, body) = h
        .post("/v1/responses/compact", &compact_body(history()), None)
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(error_code(&body), Some("context_length_exceeded"), "{body}");
    assert!(h.prompts.try_recv().is_err(), "no summary generation ran");
}

/// The `(prompt, output, window)` figures of a summary-overflow message.
fn summary_overflow_figures(message: &str) -> (usize, usize, usize) {
    let pattern = fancy_regex::Regex::new(
        r"needs (\d+) prompt tokens plus (\d+) output tokens, above the (\d+)-token context window",
    )
    .expect("pattern compiles");
    let captures = pattern
        .captures(message)
        .expect("pattern runs")
        .unwrap_or_else(|| panic!("no summary-overflow figures in {message:?}"));
    let figure = |index: usize| {
        captures
            .get(index)
            .expect("figure captured")
            .as_str()
            .parse::<usize>()
            .expect("figure parses")
    };
    (figure(1), figure(2), figure(3))
}

#[tokio::test]
async fn summary_overflow_error_reports_prompt_output_and_window_tokens() {
    // The history (about 1000 tokens) passes the one-window check, but its
    // summary prompt plus the 1500-token budget does not fit 2048.
    let window = 2048;
    let budget = 1500;
    let h = harness(ServerConfig {
        context_size: window,
        ..ServerConfig::default()
    });
    let mut body = compact_body(history());
    body["max_output_tokens"] = json!(budget);
    let (status, body) = h.post("/v1/responses/compact", &body, None).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(error_code(&body), Some("context_length_exceeded"), "{body}");
    let message = body["error"]["message"].as_str().expect("error message");
    let (prompt, output, context) = summary_overflow_figures(message);
    assert_eq!(output, budget, "{message}");
    assert_eq!(context, window, "{message}");
    assert!(prompt + output > context && prompt < context, "{message}");
    assert!(h.prompts.try_recv().is_err(), "no summary generation ran");
}

#[tokio::test]
async fn bad_capsules_and_budgets_are_invalid_requests() {
    let h = harness(ServerConfig::default());
    let v2 = base64::Engine::encode(
        &base64::engine::general_purpose::URL_SAFE_NO_PAD,
        json!({"v": 2, "summary": "s", "retained": []}).to_string(),
    );
    for capsule in ["%%%not-base64", v2.as_str()] {
        let input = json!([
            {"type": "compaction", "id": "cmp_x", "encrypted_content": capsule},
            {"type": "message", "role": "user", "content": "hi"},
        ]);
        for path in ["/v1/responses", "/v1/responses/compact"] {
            let body = json!({"model": "compact-test-model", "input": input, "store": false});
            let (status, body) = h.post(path, &body, None).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{path}: {body}");
            assert_eq!(
                body["error"]["type"], "invalid_request_error",
                "{path}: {body}"
            );
        }
    }
    let mut body = compact_body(history());
    body["max_output_tokens"] = json!(16385);
    let (status, _) = h.post("/v1/responses/compact", &body, None).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(h.prompts.try_recv().is_err(), "no generation ran");
}

#[test]
fn compact_output_must_fit_the_replay_body_limit() {
    let output = vec![json!({"type":"message", "role":"user", "content":"retained"})];
    let size = serde_json::to_vec(&json!({"model":"m", "input":output}))
        .unwrap()
        .len();
    assert!(super::validate_replay_size(&output, "m", size).is_ok());
    let error = super::validate_replay_size(&output, "m", size - 1)
        .unwrap_err()
        .into_error_response();
    assert_eq!(error.status, StatusCode::BAD_REQUEST);
    assert!(error.error.message.contains("above the"));
}

#[tokio::test]
async fn conversation_compaction_deduplicates_instructions_and_appends_only_new_items() {
    let h = harness(ServerConfig::default());
    let (status, compacted) = h
        .post(
            "/v1/responses/compact",
            &compact_body(history()),
            Some(&[SUMMARY]),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    let _ = h.prompts.try_recv();
    let initial = json!({"model":"compact-test-model", "conversation":"conv_compact", "input":history(), "store":true});
    assert_eq!(
        h.post("/v1/responses", &initial, Some(&["old answer"]))
            .await
            .0,
        StatusCode::OK
    );
    let _ = h.prompts.try_recv();
    let before = h.conversations.get("conv_compact").unwrap().items.len();
    let replay = json!({"model":"compact-test-model", "conversation":"conv_compact", "input":compacted["output"], "store":true});
    let (status, body) = h.post("/v1/responses", &replay, Some(&["ok"])).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let prompt = h.prompts.try_recv().unwrap();
    assert_eq!(prompt.matches("SYS").count(), 1, "{prompt}");
    assert!(!prompt.contains(OLD), "{prompt}");
    let after = h.conversations.get("conv_compact").unwrap().items.len();
    assert_eq!(
        after - before,
        compacted["output"].as_array().unwrap().len() + body["output"].as_array().unwrap().len()
    );
}

#[tokio::test]
async fn unsupported_images_are_rejected_before_compaction_prefetch() {
    let _private = crate::server::media_net::allow_private_media_urls_in_tests();
    let (url, hits, server) = png_origin().await;
    let h = harness(ServerConfig::default());
    let input = json!([{"type":"message", "role":"user", "content":[
        {"type":"input_image", "image_url":url}]}]);
    let (status, body) = h
        .post("/v1/responses/compact", &compact_body(input), None)
        .await;
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{body}");
    assert_eq!(
        hits.load(Ordering::SeqCst),
        0,
        "unsupported media must not fetch"
    );
    server.abort();
}

#[tokio::test]
async fn excessive_images_are_rejected_before_compaction_prefetch() {
    let _private = crate::server::media_net::allow_private_media_urls_in_tests();
    let (url, hits, server) = png_origin().await;
    let (tx, _rx) = mpsc::channel();
    let provider = Arc::new(ModelProvider::media_expanding_for_route_tests(tx, 50));
    let metrics = provider.batch_metrics().clone();
    let state = AppState::new(
        provider,
        ServerConfig::default(),
        ChatTemplateProcessor::with_template(TEMPLATE.to_string()),
        MlxcelTokenizer::stub_all_byte_fallback(),
        PathBuf::from("compact-test-model"),
        metrics,
    )
    .with_media_support(ModelMediaSupport {
        image: true,
        ..ModelMediaSupport::default()
    });
    let count = crate::server::media::current_image_input_limits().max_images_per_request + 1;
    let parts = vec![json!({"type":"input_image", "image_url":url}); count];
    let body = compact_body(json!([{"role":"user", "content":parts}]));
    let response = create_app(state)
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/responses/compact")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert_eq!(
        hits.load(Ordering::SeqCst),
        0,
        "count limit must precede prefetch"
    );
    server.abort();
}

// -- `compaction_trigger` on /v1/responses (issue #2523) -----------------------

/// `input` plus a terminal `compaction_trigger`, as Codex sends it.
fn triggered_body() -> Value {
    let mut items = history().as_array().cloned().expect("history is an array");
    items.push(json!({"type": "compaction_trigger"}));
    json!({"model": "compact-test-model", "input": items})
}

#[tokio::test]
async fn a_compaction_trigger_answers_one_compaction_item_without_generating() {
    let h = harness(ServerConfig::default());
    let (status, response) = h
        .post("/v1/responses", &triggered_body(), Some(&[SUMMARY]))
        .await;
    assert_eq!(status, StatusCode::OK, "{response}");

    let output = response["output"].as_array().expect("output is an array");
    assert_eq!(output.len(), 1, "exactly one item: {output:?}");
    assert_eq!(output[0]["type"], "compaction", "{output:?}");
    assert!(
        output[0]["encrypted_content"]
            .as_str()
            .is_some_and(|content| !content.is_empty())
    );
    assert_eq!(response["status"], "completed", "{response}");

    // The capsule carries the retained turns, so the summary reached it.
    let capsule = output[0]["encrypted_content"].as_str().expect("capsule");
    let decoded = crate::server::responses_compaction::decode_capsule(capsule, 1 << 20)
        .expect("capsule decodes");
    assert!(
        decoded.summary.contains(SUMMARY),
        "summary missing from the capsule: {}",
        decoded.summary
    );

    // One generation — the summary pass — and no answer.
    let prompt = h.prompts.try_recv().expect("the summary pass ran");
    assert!(
        prompt.contains(OLD) && prompt.contains(&SUMMARY_INSTRUCTION[..40]),
        "{prompt}"
    );
    assert!(h.prompts.try_recv().is_err(), "no answer generation");
}

#[tokio::test]
async fn a_compaction_trigger_streams_the_same_single_item() {
    let h = harness(ServerConfig::default());
    let mut body = triggered_body();
    body["stream"] = json!(true);
    let (status, _body) = h.post("/v1/responses", &body, Some(&[SUMMARY])).await;
    // The route answers with an SSE stream, so the JSON body is empty here;
    // the item shape is covered by the unstreamed test above and the event
    // order by `compaction_trigger_stream_events`.
    assert_eq!(status, StatusCode::OK);
    let prompt = h.prompts.try_recv().expect("the summary pass ran");
    assert!(prompt.contains(OLD), "{prompt}");
    assert!(h.prompts.try_recv().is_err(), "no answer generation");
}

#[tokio::test]
async fn a_trigger_that_is_not_last_is_rejected() {
    let h = harness(ServerConfig::default());
    let body = json!({"model": "compact-test-model", "input": [
        {"type": "compaction_trigger"},
        {"type": "message", "role": "user", "content": "late question"},
    ]});
    let (status, response) = h.post("/v1/responses", &body, None).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{response}");
    assert!(
        response["error"]["message"]
            .as_str()
            .is_some_and(|message| message.contains("compaction_trigger must be the last")),
        "{response}"
    );
    assert!(h.prompts.try_recv().is_err(), "nothing generated");
}

#[tokio::test]
async fn a_trigger_without_history_is_rejected() {
    let h = harness(ServerConfig::default());
    let body = json!({"model": "compact-test-model", "input": [
        {"type": "compaction_trigger"},
    ]});
    let (status, response) = h.post("/v1/responses", &body, None).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{response}");
    assert!(
        response["error"]["message"]
            .as_str()
            .is_some_and(|message| message.contains("needs a history")),
        "{response}"
    );
}

#[tokio::test]
async fn a_trigger_refuses_a_chained_request() {
    let h = harness(ServerConfig::default());
    let body = json!({
        "model": "compact-test-model",
        "previous_response_id": "resp_missing",
        "input": [{"type": "compaction_trigger"}],
    });
    let (status, response) = h.post("/v1/responses", &body, None).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{response}");
    assert!(
        response["error"]["message"]
            .as_str()
            .is_some_and(|message| message.contains("full history in input")),
        "{response}"
    );
}

#[tokio::test]
async fn compaction_trigger_stream_events_carry_one_item_and_no_generation() {
    let h = harness(ServerConfig::default());
    let mut body = triggered_body();
    body["stream"] = json!(true);
    // `post` collects the SSE body as JSON, which fails, so read the raw
    // frames instead: the assertion below is on the event names.
    let frames = h.post_sse("/v1/responses", &body, &[SUMMARY]).await;
    let names: Vec<&str> = frames
        .iter()
        .map(|frame| frame.split('\n').next().unwrap_or_default())
        .collect();
    assert_eq!(
        names,
        [
            "event: response.created",
            "event: response.in_progress",
            "event: response.output_item.added",
            "event: response.output_item.done",
            "event: response.completed",
        ],
        "{frames:?}"
    );
    let done = frames
        .iter()
        .find(|frame| frame.contains("event: response.output_item.done"))
        .expect("item done");
    assert!(done.contains("\"type\":\"compaction\""), "{done}");
    let completed = frames
        .iter()
        .find(|frame| frame.contains("event: response.completed"))
        .expect("completed");
    assert!(
        completed.contains("\"status\":\"completed\""),
        "{completed}"
    );
    assert!(
        !completed.contains("\"type\":\"message\""),
        "no generated item in the terminal object: {completed}"
    );
    assert!(h.prompts.try_recv().is_ok(), "the summary pass ran");
    assert!(h.prompts.try_recv().is_err(), "no answer generation");
}

#[tokio::test]
async fn a_second_trigger_is_rejected_by_name() {
    let h = harness(ServerConfig::default());
    let mut body = triggered_body();
    body["input"]
        .as_array_mut()
        .expect("input array")
        .push(json!({"type": "compaction_trigger"}));
    let (status, response) = h.post("/v1/responses", &body, None).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{response}");
    assert!(
        response["error"]["message"]
            .as_str()
            .is_some_and(|message| message.contains("appear once")),
        "{response}"
    );
    assert!(h.prompts.try_recv().is_err(), "nothing generated");
}

#[tokio::test]
async fn the_compact_route_refuses_a_trigger_in_its_input() {
    let h = harness(ServerConfig::default());
    let mut items = history().as_array().cloned().expect("history is an array");
    items.push(json!({"type": "compaction_trigger"}));
    let (status, response) = h
        .post("/v1/responses/compact", &compact_body(json!(items)), None)
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{response}");
    assert!(
        response["error"]["message"]
            .as_str()
            .is_some_and(|message| message.contains("belongs on /v1/responses")),
        "{response}"
    );
    assert!(h.prompts.try_recv().is_err(), "nothing generated");
}

#[tokio::test]
async fn a_background_trigger_is_rejected() {
    let h = harness(ServerConfig::default());
    let mut body = triggered_body();
    body["background"] = json!(true);
    let (status, response) = h.post("/v1/responses", &body, None).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{response}");
    assert!(
        response["error"]["message"]
            .as_str()
            .is_some_and(|message| message.contains("background is not accepted")),
        "{response}"
    );
    assert!(h.prompts.try_recv().is_err(), "nothing generated");
}

/// Every event of one streamed trigger names the same response.
#[tokio::test]
async fn a_streamed_trigger_keeps_one_response_id() {
    let h = harness(ServerConfig::default());
    let mut body = triggered_body();
    body["stream"] = json!(true);
    let frames = h.post_sse("/v1/responses", &body, &[SUMMARY]).await;
    let ids: Vec<String> = frames
        .iter()
        .filter_map(|frame| frame.split_once("data: "))
        .filter_map(|(_, data)| serde_json::from_str::<Value>(data).ok())
        .filter_map(|event| event["response"]["id"].as_str().map(str::to_string))
        .collect();
    assert_eq!(ids.len(), 3, "created, in_progress, completed: {frames:?}");
    assert!(ids.iter().all(|id| id == &ids[0]), "{ids:?}");
}

/// A streamed trigger whose summary pass fails ends with `response.failed`
/// after the opening events, not with a dropped connection.
#[tokio::test]
async fn a_streamed_trigger_reports_a_failed_summary_as_response_failed() {
    let h = harness(ServerConfig::default());
    let mut body = triggered_body();
    body["stream"] = json!(true);
    // An empty summary is not a usable handoff.
    let frames = h.post_sse("/v1/responses", &body, &[]).await;
    let names: Vec<&str> = frames
        .iter()
        .map(|frame| frame.split('\n').next().unwrap_or_default())
        .collect();
    assert_eq!(
        names,
        [
            "event: response.created",
            "event: response.in_progress",
            "event: response.failed",
        ],
        "{frames:?}"
    );
    assert!(frames[2].contains("\"status\":\"failed\""), "{}", frames[2]);
}

/// A streamed compaction ends its own work when the reader leaves: its
/// summary is cancelled without a send, as before the shared disconnect guard
/// (#4307).
#[tokio::test]
async fn dropping_a_streamed_trigger_cancels_its_summary() {
    let h = harness(ServerConfig::default());
    let mut body = triggered_body();
    body["stream"] = json!(true);
    let request = Request::post("/v1/responses")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .expect("request builds");
    let response = h
        .app
        .clone()
        .oneshot(request)
        .await
        .expect("router responds");
    let summary = tokio::time::timeout(std::time::Duration::from_secs(10), async {
        loop {
            if let Some(flag) = h.handle.cancellation_flag(0) {
                return flag;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("the summary is dispatched");
    assert!(!summary.load(Ordering::Acquire));
    drop(response);
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        while !summary.load(Ordering::Acquire) {
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("the summary is cancelled");
    h.handle.finish();
}
