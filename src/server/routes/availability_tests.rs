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

use std::path::PathBuf;
use std::sync::Arc;

use axum::body::Body;
use axum::http::{Method, Request, StatusCode};
use serde_json::{Value, json};
use tower::ServiceExt;

use crate::embeddings::{EmbedOptions, EmbedReply, ImageInput};
use crate::imagegen::{GeneratedImage, ImageRequest, ImageSamplingDefaults, ImageTask};
use crate::rerank::{RerankItem, RerankScores, RerankerKind};
use crate::server::audio_model::{AudioModelKind, AudioModelProvider};
use crate::server::config::EmbeddingServingMode;
use crate::server::embedding_model::{EmbeddingError, EmbeddingModelProvider};
use crate::server::image_model::{ImageError, ImageModelProvider};
use crate::server::rerank_model::{RerankError, RerankModelProvider};
use crate::server::{AppState, ChatTemplateProcessor, ModelProvider, ServerConfig, create_app};
use crate::tokenizer::MlxcelTokenizer;

struct SideEmbeddingProvider;

/// Reports the id it is constructed with, so a test can make a side worker look
/// like the primary served model (#3799) without a real checkpoint.
struct IdEmbeddingProvider(&'static str);

impl EmbeddingModelProvider for IdEmbeddingProvider {
    fn embed_texts(
        &self,
        _texts: Vec<String>,
        _opts: EmbedOptions,
    ) -> Result<EmbedReply, EmbeddingError> {
        unreachable!("availability preflight must prevent embedding dispatch")
    }

    fn embed_tokens(
        &self,
        _token_rows: Vec<Vec<u32>>,
        _opts: EmbedOptions,
    ) -> Result<EmbedReply, EmbeddingError> {
        unreachable!("availability preflight must prevent embedding dispatch")
    }

    fn embed_image(
        &self,
        _image: ImageInput,
        _opts: EmbedOptions,
    ) -> Result<EmbedReply, EmbeddingError> {
        unreachable!("availability preflight must prevent embedding dispatch")
    }

    fn model_id(&self) -> &str {
        self.0
    }

    fn created_at(&self) -> i64 {
        0
    }

    fn dim(&self) -> usize {
        1
    }

    fn multi_vector(&self) -> bool {
        false
    }

    fn vocab_size(&self) -> usize {
        1
    }

    fn max_length(&self) -> usize {
        1
    }

    fn shutdown_and_wait(&self, _timeout: std::time::Duration) -> anyhow::Result<()> {
        Ok(())
    }
}

impl EmbeddingModelProvider for SideEmbeddingProvider {
    fn embed_texts(
        &self,
        _texts: Vec<String>,
        _opts: EmbedOptions,
    ) -> Result<EmbedReply, EmbeddingError> {
        unreachable!("availability preflight must prevent embedding dispatch")
    }

    fn embed_tokens(
        &self,
        _token_rows: Vec<Vec<u32>>,
        _opts: EmbedOptions,
    ) -> Result<EmbedReply, EmbeddingError> {
        unreachable!("availability preflight must prevent embedding dispatch")
    }

    fn embed_image(
        &self,
        _image: ImageInput,
        _opts: EmbedOptions,
    ) -> Result<EmbedReply, EmbeddingError> {
        unreachable!("availability preflight must prevent embedding dispatch")
    }

    fn model_id(&self) -> &str {
        "side-embedding"
    }

    fn created_at(&self) -> i64 {
        0
    }

    fn dim(&self) -> usize {
        1
    }

    fn multi_vector(&self) -> bool {
        false
    }

    fn vocab_size(&self) -> usize {
        1
    }

    fn max_length(&self) -> usize {
        1
    }

    fn shutdown_and_wait(&self, _timeout: std::time::Duration) -> anyhow::Result<()> {
        Ok(())
    }
}

struct SideRerankProvider;

/// Reranker counterpart of `IdEmbeddingProvider` (#3799).
struct IdRerankProvider(&'static str);

impl RerankModelProvider for IdRerankProvider {
    fn rerank(
        &self,
        _query: RerankItem,
        _documents: Vec<RerankItem>,
        _instruction: Option<String>,
    ) -> Result<RerankScores, RerankError> {
        unreachable!("availability preflight must prevent rerank dispatch")
    }

    fn model_id(&self) -> &str {
        self.0
    }

    fn created_at(&self) -> i64 {
        0
    }

    fn kind(&self) -> RerankerKind {
        RerankerKind::GenerativeText
    }

    fn max_length(&self) -> usize {
        1
    }

    fn shutdown_and_wait(&self, _timeout: std::time::Duration) -> anyhow::Result<()> {
        Ok(())
    }
}

impl RerankModelProvider for SideRerankProvider {
    fn rerank(
        &self,
        _query: RerankItem,
        _documents: Vec<RerankItem>,
        _instruction: Option<String>,
    ) -> Result<RerankScores, RerankError> {
        unreachable!("availability preflight must prevent rerank dispatch")
    }

    fn model_id(&self) -> &str {
        "side-reranker"
    }

    fn created_at(&self) -> i64 {
        0
    }

    fn kind(&self) -> RerankerKind {
        RerankerKind::GenerativeText
    }

    fn max_length(&self) -> usize {
        1
    }

    fn shutdown_and_wait(&self, _timeout: std::time::Duration) -> anyhow::Result<()> {
        Ok(())
    }
}

struct SideAudioProvider;

impl AudioModelProvider for SideAudioProvider {
    fn supports(&self, kind: AudioModelKind) -> bool {
        kind == AudioModelKind::Stt
    }

    fn shutdown_and_wait(&self, _timeout: std::time::Duration) -> anyhow::Result<()> {
        Ok(())
    }
}

struct TtsAudioProvider;

impl AudioModelProvider for TtsAudioProvider {
    fn supports(&self, kind: AudioModelKind) -> bool {
        kind == AudioModelKind::Tts
    }

    fn shutdown_and_wait(&self, _timeout: std::time::Duration) -> anyhow::Result<()> {
        Ok(())
    }
}

/// A stub image provider whose id is the one an image-only server reports.
///
/// `generate` answers a terminal error so a request that passed `check_model`
/// never blocks on a diffusion loop; the routes' model check runs before it.
struct SideImageProvider(&'static str);

impl ImageModelProvider for SideImageProvider {
    fn generate(&self, _req: ImageRequest) -> Result<Vec<GeneratedImage>, ImageError> {
        Err(ImageError::Internal(
            "stub image provider reached".to_string(),
        ))
    }

    fn model_id(&self) -> &str {
        self.0
    }

    fn created_at(&self) -> i64 {
        0
    }

    fn family(&self) -> &str {
        "stub"
    }

    fn supports(&self, _task: ImageTask) -> bool {
        true
    }

    fn defaults(&self, _task: ImageTask) -> ImageSamplingDefaults {
        ImageSamplingDefaults {
            steps: 1,
            guidance: 1.0,
        }
    }

    fn size_multiple(&self) -> u32 {
        16
    }

    fn shutdown_and_wait(&self, _timeout: std::time::Duration) -> anyhow::Result<()> {
        Ok(())
    }
}

fn state_with(provider: ModelProvider) -> AppState {
    let provider = Arc::new(provider);
    let batch_metrics = provider.batch_metrics().clone();
    AppState::new(
        provider,
        ServerConfig::default(),
        ChatTemplateProcessor::with_template("ok".to_string()),
        MlxcelTokenizer::stub(),
        PathBuf::from("route-test-model"),
        batch_metrics,
    )
}

async fn post(app: axum::Router, path: &str, body: Value) -> (StatusCode, Value) {
    let response = app
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri(path)
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .expect("request builds"),
        )
        .await
        .expect("route responds");
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("body reads");
    let body = if bytes.is_empty() {
        Value::Null
    } else {
        serde_json::from_slice(&bytes).unwrap_or_else(|err| {
            panic!(
                "status {status}, invalid JSON body {body:?}: {err}",
                body = String::from_utf8_lossy(&bytes)
            )
        })
    };
    (status, body)
}

async fn get(app: axum::Router, path: &str) -> (StatusCode, Value) {
    let response = app
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri(path)
                .body(Body::empty())
                .expect("request builds"),
        )
        .await
        .expect("route responds");
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("body reads");
    let body = serde_json::from_slice(&bytes).expect("health body is JSON");
    (status, body)
}

#[tokio::test]
async fn embedding_only_server_returns_501_on_all_generation_routes() {
    let cases = [
        (
            "/v1/chat/completions",
            json!({"model": "route-test-model", "messages": [{"role": "user", "content": "hello"}]}),
        ),
        (
            "/v1/completions",
            json!({"model": "route-test-model", "prompt": "hello"}),
        ),
        (
            "/v1/responses",
            json!({"model": "route-test-model", "input": "hello"}),
        ),
        (
            "/v1/messages",
            json!({
                "model": "route-test-model",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 1
            }),
        ),
        ("/completion", json!({"prompt": "hello", "n_predict": 1})),
    ];

    for (path, body) in cases {
        let state = state_with(ModelProvider::chat_unavailable_for_route_tests())
            .with_embedding_model(Some(Arc::new(SideEmbeddingProvider)));
        let (status, body) = post(create_app(state), path, body).await;
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{path}: {body}");
        assert_eq!(body["error"]["type"], "not_implemented", "{path}: {body}");
        let message = body["error"]["message"].as_str().expect("message");
        assert!(message.contains("/v1/embeddings"), "{path}: {body}");
        assert!(message.contains("--embedding-model"), "{path}: {body}");
    }
}

#[tokio::test]
async fn rerank_only_server_names_the_served_route_and_flag() {
    let state = state_with(ModelProvider::chat_unavailable_for_route_tests())
        .with_rerank_model(Some(Arc::new(SideRerankProvider)));
    let (status, body) = post(
        create_app(state),
        "/v1/chat/completions",
        json!({"model": "route-test-model", "messages": [{"role": "user", "content": "hello"}]}),
    )
    .await;

    assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{body}");
    let message = body["error"]["message"].as_str().expect("message");
    assert!(message.contains("/v1/rerank"), "{body}");
    assert!(message.contains("--reranker-model"), "{body}");
}

#[tokio::test]
async fn audio_only_server_names_the_served_routes() {
    let state = state_with(ModelProvider::chat_unavailable_for_route_tests())
        .with_audio_model(Some(Arc::new(SideAudioProvider)));
    let (status, body) = post(
        create_app(state),
        "/v1/chat/completions",
        json!({"model": "route-test-model", "messages": [{"role": "user", "content": "hello"}]}),
    )
    .await;

    assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{body}");
    let message = body["error"]["message"].as_str().expect("message");
    assert!(message.contains("/v1/audio/transcriptions"), "{body}");
    assert!(message.contains("/v1/audio/translations"), "{body}");
}

#[tokio::test]
async fn audio_only_server_reports_healthy_after_its_worker_is_ready() {
    let state = state_with(ModelProvider::chat_unavailable_for_route_tests())
        .with_audio_model(Some(Arc::new(SideAudioProvider)));
    let (status, body) = get(create_app(state), "/health").await;

    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body, json!({ "status": "ok" }));
}

/// Issue #3799: `mlxcel serve -m <embedding checkpoint>` without `--embeddings`
/// loads the embedding worker as the primary served model and leaves the chat
/// worker terminally unavailable. `/health` must report that server ready, the
/// same way the audio-only arm above does, or every container probe restarts a
/// working server.
#[tokio::test]
async fn embedding_only_primary_server_reports_healthy() {
    let state = state_with(ModelProvider::chat_unavailable_for_route_tests())
        .with_embedding_model(Some(Arc::new(IdEmbeddingProvider("route-test-model"))));
    let (status, body) = get(create_app(state), "/health").await;

    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body, json!({ "status": "ok" }));
}

/// While the chat worker is still loading (it has not yet refused the
/// embedding checkpoint), a primary embedding server is not ready: only the
/// terminal chat state plus a primary side worker opens the #3799 arm.
#[tokio::test]
async fn embedding_only_primary_server_stays_loading_until_chat_worker_settles() {
    let state = state_with(ModelProvider::loading_chat_worker_for_route_tests())
        .with_embedding_model(Some(Arc::new(IdEmbeddingProvider("route-test-model"))));
    let (status, body) = get(create_app(state), "/health").await;

    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
    assert_eq!(body["error"]["message"], "Loading model", "{body}");
}

/// The reranker half of #3799. No `--reranking` flag, so the mode is `Any` and
/// readiness has to come from the served id, not from `side_model_ready`.
#[tokio::test]
async fn rerank_only_primary_server_reports_healthy() {
    let state = state_with(ModelProvider::chat_unavailable_for_route_tests())
        .with_rerank_model(Some(Arc::new(IdRerankProvider("route-test-model"))));
    let (status, body) = get(create_app(state), "/health").await;

    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body, json!({ "status": "ok" }));
}

/// Acceptance criterion 3 of #3799: a side embedding checkpoint next to a chat
/// model must never mask a chat failure. `SideEmbeddingProvider` reports id
/// `side-embedding`, which is not the served id, so the chat terminal state
/// still decides readiness.
#[tokio::test]
async fn side_embedding_checkpoint_does_not_mask_a_chat_failure() {
    let state = state_with(ModelProvider::chat_unavailable_for_route_tests())
        .with_embedding_model(Some(Arc::new(SideEmbeddingProvider)));
    let (status, body) = get(create_app(state), "/health").await;

    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
    assert_eq!(body["error"]["message"], "Loading model", "{body}");
}

/// Acceptance criterion 2 of #3799: a primary embedding checkpoint whose worker
/// never came up keeps the loading envelope. Same provider shape as the passing
/// test above, minus the worker.
#[tokio::test]
async fn embedding_only_primary_server_without_its_worker_stays_loading() {
    let state = state_with(ModelProvider::chat_unavailable_for_route_tests());
    let (status, body) = get(create_app(state), "/health").await;

    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
    assert_eq!(body["error"]["message"], "Loading model", "{body}");
}

#[tokio::test]
async fn kokoro_server_refuses_generation_and_tokenizer_routes() {
    // A Kokoro server starts with the empty tokenizer, so the routes that
    // read it must refuse rather than answer from a vocabulary with no tokens.
    for (path, body) in [
        (
            "/v1/chat/completions",
            json!({"model": "route-test-model", "messages": [{"role": "user", "content": "hi"}]}),
        ),
        (
            "/v1/completions",
            json!({"model": "route-test-model", "prompt": "hi"}),
        ),
        ("/tokenize", json!({"content": "hi"})),
        ("/detokenize", json!({"tokens": [1]})),
        (
            "/apply-template",
            json!({"messages": [{"role": "user", "content": "hi"}]}),
        ),
    ] {
        let state = state_with(ModelProvider::chat_unavailable_for_route_tests())
            .with_audio_model(Some(Arc::new(TtsAudioProvider)));
        let (status, response) = post(create_app(state), path, body).await;
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{path}: {response}");
        assert_eq!(response["error"]["type"], "not_implemented", "{path}");
        let message = response["error"]["message"].as_str().expect("message");
        assert!(message.contains("/v1/audio/speech"), "{path}: {message}");
    }
}

#[tokio::test]
async fn whisper_server_keeps_the_tokenizer_routes() {
    // Whisper checkpoints ship a real tokenizer, loaded by the chat front.
    let state = state_with(ModelProvider::chat_unavailable_for_route_tests())
        .with_audio_model(Some(Arc::new(SideAudioProvider)));
    let (status, response) = post(create_app(state), "/tokenize", json!({})).await;
    assert_eq!(status, StatusCode::OK, "{response}");
}

#[tokio::test]
async fn exited_chat_worker_returns_503_without_channel_details() {
    let state = state_with(ModelProvider::exited_chat_worker_for_route_tests());
    let (status, body) = post(
        create_app(state),
        "/v1/chat/completions",
        json!({"model": "route-test-model", "messages": [{"role": "user", "content": "hello"}]}),
    )
    .await;

    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
    assert_eq!(body["error"]["type"], "server_error");
    assert!(!body.to_string().contains("closed channel"), "{body}");
    assert!(
        body.to_string().contains("chat worker has exited"),
        "{body}"
    );
}

/// Issue #2337: a count route answers what its generating sibling answers when
/// the server cannot generate, both with no chat model loaded and under
/// `--embeddings` with one loaded. Each pair runs one body through both.
#[tokio::test]
async fn count_routes_refuse_like_their_generating_siblings() {
    let chat =
        json!({"model": "route-test-model", "messages": [{"role": "user", "content": "hello"}]});
    let responses = json!({"model": "route-test-model", "input": "hello"});
    let messages = json!({
        "model": "route-test-model",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 1
    });
    let pairs = [
        (
            "/v1/chat/completions",
            "/v1/chat/completions/input_tokens",
            &chat,
        ),
        (
            "/v1/chat/completions",
            "/chat/completions/input_tokens",
            &chat,
        ),
        ("/v1/responses", "/v1/responses/input_tokens", &responses),
        ("/v1/responses", "/responses/input_tokens", &responses),
        // Issue #2397: compaction generates a summary, so it refuses too.
        ("/v1/responses", "/v1/responses/compact", &responses),
        ("/v1/responses", "/responses/compact", &responses),
        ("/v1/messages", "/v1/messages/count_tokens", &messages),
        ("/v1/messages", "/messages/count_tokens", &messages),
    ];
    let servers: [(&str, fn() -> AppState); 2] = [
        ("no chat model", || {
            state_with(ModelProvider::chat_unavailable_for_route_tests())
                .with_embedding_model(Some(Arc::new(SideEmbeddingProvider)))
        }),
        ("--embeddings", || {
            let (options_tx, _options_rx) = std::sync::mpsc::channel();
            let provider = Arc::new(ModelProvider::recording_for_route_tests(options_tx));
            let batch_metrics = provider.batch_metrics().clone();
            AppState::new(
                provider,
                ServerConfig {
                    embedding_serving_mode:
                        crate::server::config::EmbeddingServingMode::EmbeddingOnly,
                    ..ServerConfig::default()
                },
                ChatTemplateProcessor::with_template("ok".to_string()),
                MlxcelTokenizer::stub(),
                PathBuf::from("route-test-model"),
                batch_metrics,
            )
        }),
    ];

    for (server, state) in servers {
        for (sibling, count, body) in pairs {
            let (sibling_status, sibling_body) =
                post(create_app(state()), sibling, body.clone()).await;
            assert_eq!(
                sibling_status,
                StatusCode::NOT_IMPLEMENTED,
                "{server} {sibling}: {sibling_body}"
            );
            let (status, response) = post(create_app(state()), count, body.clone()).await;
            assert_eq!(status, sibling_status, "{server} {count}: {response}");
            assert_eq!(
                response, sibling_body,
                "{server}: {count} answers what {sibling} answers"
            );
        }
    }
}

// ── image-only serving (#2825) ──────────────────────────────────────────────

/// An image-only server: no chat checkpoint, `--image-model` as the only
/// model, and the image worker registered under the served id (`alias` when
/// given).
fn image_only_state(alias: Option<&str>, image_id: &'static str) -> AppState {
    let provider = ModelProvider::chat_unavailable_for_route_tests();
    let batch_metrics = provider.batch_metrics().clone();
    let config = ServerConfig {
        embedding_serving_mode: EmbeddingServingMode::ImageOnly,
        model_alias: alias.map(str::to_string),
        ..ServerConfig::default()
    };
    AppState::new(
        Arc::new(provider),
        config,
        ChatTemplateProcessor::with_template("ok".to_string()),
        MlxcelTokenizer::stub(),
        PathBuf::from("route-test-model"),
        batch_metrics,
    )
    .with_image_model(Some(Arc::new(SideImageProvider(image_id))))
}

#[tokio::test]
async fn image_only_server_refuses_generation_and_tokenizer_routes() {
    let cases = [
        (
            "/v1/chat/completions",
            json!({"model": "route-test-model", "messages": [{"role": "user", "content": "hi"}]}),
        ),
        (
            "/v1/completions",
            json!({"model": "route-test-model", "prompt": "hi"}),
        ),
        (
            "/v1/responses",
            json!({"model": "route-test-model", "input": "hi"}),
        ),
        (
            "/v1/messages",
            json!({
                "model": "route-test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 1
            }),
        ),
        ("/completion", json!({"prompt": "hi", "n_predict": 1})),
        // These three are not generation routes, but they read the chat
        // checkpoint's tokenizer and template, which do not exist here.
        ("/tokenize", json!({"content": "hi"})),
        ("/detokenize", json!({"tokens": []})),
        (
            "/apply-template",
            json!({"messages": [{"role": "user", "content": "hi"}]}),
        ),
    ];

    for (path, body) in cases {
        let state = image_only_state(None, "route-test-model");
        let (status, body) = post(create_app(state), path, body).await;
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{path}: {body}");
        assert_eq!(body["error"]["type"], "not_implemented", "{path}: {body}");
        let message = body["error"]["message"].as_str().expect("message");
        assert!(message.contains("--image-model"), "{path}: {message}");
        assert!(message.contains("no -m"), "{path}: {message}");
        assert!(
            message.contains("/v1/images/generations"),
            "{path}: {message}"
        );
        assert!(message.contains("/v1/images/edits"), "{path}: {message}");
        assert!(
            message.contains("generation is disabled"),
            "{path}: {message}"
        );
    }
}

#[tokio::test]
async fn image_only_health_follows_the_image_worker() {
    // The image worker loads before the listener binds, so its presence is
    // readiness. Without it, `/health` keeps the loading envelope.
    let (status, body) = get(
        create_app(image_only_state(None, "route-test-model")),
        "/health",
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body, json!({ "status": "ok" }));

    let state = image_only_state(None, "route-test-model");
    let mut state = state;
    state.image_model = None;
    let (status, body) = get(create_app(state), "/health").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
    assert_eq!(body["error"]["message"], "Loading model", "{body}");
}

#[tokio::test]
async fn image_only_models_lists_the_image_id_and_no_completion() {
    let (status, body) = get(
        create_app(image_only_state(Some("flux-alias"), "flux-alias")),
        "/v1/models",
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["data"][0]["id"], "flux-alias", "{body}");
    assert_eq!(body["data"][0]["capabilities"], json!(["image"]), "{body}");
    assert_eq!(body["models"][0]["name"], "flux-alias", "{body}");
    assert_eq!(body["models"][0]["model"], "flux-alias", "{body}");
    assert_eq!(
        body["models"][0]["capabilities"],
        json!(["image"]),
        "{body}"
    );
    assert!(
        !body.to_string().contains("completion"),
        "image-only must never advertise completion: {body}"
    );
}

/// The value a client copies out of `/v1/models` must pass the image routes'
/// `check_model`, with and without `--alias`.
async fn image_generation_model_status(state: AppState, model: &str) -> (StatusCode, Value) {
    let (status, body) = post(
        create_app(state),
        "/v1/images/generations",
        json!({"prompt": "a red cube", "model": model}),
    )
    .await;
    (status, body)
}

#[tokio::test]
async fn a_model_copied_from_models_passes_check_model_without_alias() {
    // No `--alias`: the served id is the image checkpoint's directory name,
    // which the stub provider reports and `display_model_id` inherits.
    let (status, body) = image_generation_model_status(
        image_only_state(None, "route-test-model"),
        "route-test-model",
    )
    .await;
    assert_ne!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(
        !body.to_string().contains("not the served image model"),
        "the id from /v1/models must pass check_model: {body}"
    );
}

#[tokio::test]
async fn a_model_copied_from_models_passes_check_model_with_alias() {
    let state = image_only_state(Some("flux-alias"), "flux-alias");
    let (status, body) = image_generation_model_status(state, "flux-alias").await;
    assert_ne!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(
        !body.to_string().contains("not the served image model"),
        "the aliased id must pass check_model: {body}"
    );

    // A different id is still refused, naming the served one.
    let (status, body) =
        image_generation_model_status(image_only_state(Some("flux-alias"), "flux-alias"), "other")
            .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(
        body.to_string()
            .contains("not the served image model `flux-alias`"),
        "{body}"
    );
}

#[tokio::test]
async fn a_chat_server_with_image_model_keeps_the_tokenizer_routes() {
    // `-m --image-model` stays exactly as it was: no mode, a real chat
    // worker, and a working tokenizer surface.
    let (options_tx, _options_rx) = std::sync::mpsc::channel();
    let provider = Arc::new(ModelProvider::recording_for_route_tests(options_tx));
    let batch_metrics = provider.batch_metrics().clone();
    let state = AppState::new(
        provider,
        ServerConfig::default(),
        ChatTemplateProcessor::with_template("ok".to_string()),
        MlxcelTokenizer::stub(),
        PathBuf::from("route-test-model"),
        batch_metrics,
    )
    .with_image_model(Some(Arc::new(SideImageProvider("image-side"))))
    .with_embedding_model(Some(Arc::new(SideEmbeddingProvider)));

    for (path, body) in [
        ("/tokenize", json!({})),
        ("/detokenize", json!({"tokens": []})),
        (
            "/apply-template",
            json!({"messages": [{"role": "user", "content": "hi"}]}),
        ),
    ] {
        let (status, response) = post(create_app(state.clone()), path, body).await;
        assert_ne!(
            status,
            StatusCode::NOT_IMPLEMENTED,
            "{path}: the chat-server shape must keep this route: {response}"
        );
    }

    // `/v1/models` keeps advertising completion; the image side model does not
    // change the list.
    let (status, body) = get(create_app(state), "/v1/models").await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["data"][0]["id"], "route-test-model", "{body}");
    assert!(
        body["data"][0]["capabilities"]
            .as_array()
            .expect("capabilities")
            .iter()
            .any(|capability| capability == "completion"),
        "the two-model shape still advertises completion: {body}"
    );
}
