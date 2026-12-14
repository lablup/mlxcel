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

//! `/v1/audio/music` through the real router, over the stub music family and
//! over a provider that records what reaches it.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;

use axum::body::Body;
use axum::http::{HeaderMap, Method, Request, StatusCode};
use serde_json::{Value, json};
use tower::ServiceExt;

use super::NO_MUSIC_MODEL_MESSAGE;
use crate::models::embedding_test_support::mlx_test_guard;
use crate::musicgen::testing::{STUB, StubModel, stub_checkpoint};
use crate::musicgen::{
    FAMILIES, GeneratedMusic, InvalidMusicRequest, MusicControl, MusicError, MusicFamily,
    MusicGenerationModel, MusicLoadOptions, MusicOutput, MusicProgress, MusicRequest, MusicSink,
    StreamedMusic, validate_request,
};
use crate::server::audio_model::AudioModelError;
use crate::server::audio_reply::AudioReply;
use crate::server::config::EmbeddingServingMode;
use crate::server::music_model::{MusicModelProvider, MusicWorkerProvider};
use crate::server::{AppState, ChatTemplateProcessor, ModelProvider, ServerConfig, create_app};
use crate::tokenizer::MlxcelTokenizer;

#[path = "music_stream_tests.rs"]
mod stream;

const ID: &str = "stub-music";

fn state(provider: Option<Arc<dyn MusicModelProvider>>, config: ServerConfig) -> AppState {
    let (options_tx, _options_rx) = mpsc::channel();
    let model = Arc::new(ModelProvider::recording_for_route_tests(options_tx));
    let metrics = model.batch_metrics().clone();
    AppState::new(
        model,
        config,
        ChatTemplateProcessor::with_template("ok".to_string()),
        MlxcelTokenizer::stub(),
        PathBuf::from("route-test-model"),
        metrics,
    )
    .with_music_model(provider)
}

fn app(provider: Arc<dyn MusicModelProvider>) -> axum::Router {
    create_app(state(Some(provider), ServerConfig::default()))
}

fn stub_worker() -> Arc<dyn MusicModelProvider> {
    static FAMILY: &[MusicFamily] = &[STUB];
    let dir = stub_checkpoint();
    let options = MusicLoadOptions::default();
    let timeout = Duration::from_secs(30);
    Arc::new(
        MusicWorkerProvider::load_from(dir.path(), options, ID.into(), 2, timeout, FAMILY)
            .expect("the stub loads"),
    )
}

/// Validates with `family`, then answers with `reply`, or blocks until it is
/// cancelled when there is none.
struct Recorder {
    family: &'static MusicFamily,
    reply: Option<fn() -> AudioModelError>,
    requests: Mutex<Vec<MusicRequest>>,
    cancelled: AtomicUsize,
}

impl Recorder {
    fn new(reply: Option<fn() -> AudioModelError>) -> Arc<Self> {
        Arc::new(Self {
            family: &FAMILIES[0],
            reply,
            requests: Mutex::default(),
            cancelled: AtomicUsize::new(0),
        })
    }
}

impl MusicModelProvider for Recorder {
    fn model_id(&self) -> &str {
        ID
    }

    fn created_at(&self) -> i64 {
        5
    }

    fn validate(&self, request: &MusicRequest) -> Result<(), InvalidMusicRequest> {
        validate_request(self.family, request)
    }

    fn generate(
        &self,
        request: MusicRequest,
        cancelled: Arc<AtomicBool>,
    ) -> Result<GeneratedMusic, AudioModelError> {
        self.requests.lock().expect("lock").push(request);
        if let Some(reply) = self.reply {
            return Err(reply());
        }
        let started = std::time::Instant::now();
        while !cancelled.load(Ordering::Acquire) {
            assert!(started.elapsed() < Duration::from_secs(20), "not cancelled");
            std::thread::sleep(Duration::from_millis(1));
        }
        self.cancelled.fetch_add(1, Ordering::SeqCst);
        Err(AudioModelError::Cancelled)
    }

    fn stream(&self, request: MusicRequest) -> Result<AudioReply, AudioModelError> {
        self.requests.lock().expect("lock").push(request);
        Err(self.reply.expect("an error to answer with")())
    }

    fn shutdown_and_wait(&self, _timeout: Duration) -> anyhow::Result<()> {
        Ok(())
    }
}

fn request(method: Method, path: &str, body: &str) -> Request<Body> {
    Request::builder()
        .method(method)
        .uri(path)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .expect("request builds")
}

async fn send(app: axum::Router, request: Request<Body>) -> (StatusCode, HeaderMap, Vec<u8>) {
    let response = app.oneshot(request).await.expect("route responds");
    let (parts, body) = response.into_parts();
    let bytes = axum::body::to_bytes(body, usize::MAX).await.expect("body");
    (parts.status, parts.headers, bytes.to_vec())
}

async fn post(app: axum::Router, body: Value) -> (StatusCode, HeaderMap, Vec<u8>) {
    let request = request(Method::POST, "/v1/audio/music", &body.to_string());
    send(app, request).await
}

/// Status, error type and message of a JSON error.
async fn error(app: axum::Router, body: Value) -> (StatusCode, String, String) {
    let (status, _, bytes) = post(app, body).await;
    let body: Value = serde_json::from_slice(&bytes).expect("a JSON error");
    let text = |name: &str| body["error"][name].as_str().unwrap_or_default().to_string();
    (status, text("type"), text("message"))
}

#[tokio::test]
async fn a_song_is_a_stereo_wav_with_its_seed() {
    let _guard = mlx_test_guard();
    for path in ["/v1/audio/music", "/audio/music"] {
        let body = json!({"prompt": "a song", "seed": 11, "model": ID}).to_string();
        let request = request(Method::POST, path, &body);
        let (status, headers, wav) = send(app(stub_worker()), request).await;
        assert_eq!(status, StatusCode::OK, "{path}");
        assert_eq!(headers["content-type"], "audio/wav");
        assert_eq!(headers["x-mlxcel-seed"], "11");
        assert_eq!(headers["x-mlxcel-music-tokens"], "2");
        assert_eq!((&wav[..4], &wav[8..12]), (&b"RIFF"[..], &b"WAVE"[..]));
        assert_eq!(&wav[22..24], 2u16.to_le_bytes(), "channels");
        assert_eq!(&wav[24..28], 48_000u32.to_le_bytes(), "sample rate");
        assert_eq!(&wav[34..36], 16u16.to_le_bytes(), "bits");
        let samples: Vec<i16> = wav[44..]
            .chunks_exact(2)
            .map(|pair| i16::from_le_bytes([pair[0], pair[1]]))
            .collect();
        assert_eq!(samples.len(), 4);
        // The stub's samples at -16 LUFS, as `musicgen::run` tests them.
        for (sample, expected) in samples.iter().zip([13_841i16, -26_462, 32_767, 7_402]) {
            assert!(sample.abs_diff(expected) <= 1, "{samples:?}");
        }
    }
}

#[tokio::test]
async fn a_request_without_a_seed_is_told_the_one_it_got() {
    let _guard = mlx_test_guard();
    let (status, headers, _) = post(app(stub_worker()), json!({"prompt": "a song"})).await;
    assert_eq!(status, StatusCode::OK);
    let seed = headers["x-mlxcel-seed"].to_str().expect("text");
    seed.parse::<u64>().expect("a seed");
}

#[tokio::test]
async fn every_field_reaches_the_model() {
    let recorder = Recorder::new(Some(|| AudioModelError::Cancelled));
    let score = "X:1\nM:3/4\nK:Dm\nD2 F2 A2|";
    post(
        app(recorder.clone()),
        json!({
            "prompt": "a waltz", "lyrics": "la la", "duration": 20, "bpm": 90.5, "key": "D minor",
            "time_signature": "3/4", "language": "en", "seed": u64::MAX, "use_score": false,
            "steps": 8
        }),
    )
    .await;
    post(
        app(recorder.clone()),
        json!({"prompt": "a waltz", "score": score}),
    )
    .await;
    let requests = recorder.requests.lock().expect("lock");
    assert_eq!(requests.len(), 2);
    let first = &requests[0];
    assert_eq!(first.prompt, "a waltz");
    assert_eq!(first.lyrics, "la la");
    assert_eq!((first.duration, first.bpm), (Some(20.0), Some(90.5)));
    assert_eq!(first.key.as_deref(), Some("D minor"));
    assert_eq!(first.time_signature.as_deref(), Some("3/4"));
    assert_eq!(first.language.as_deref(), Some("en"));
    assert_eq!((first.seed, first.steps), (u64::MAX, Some(8)));
    assert!(!first.use_score);
    assert!(requests[1].use_score);
    assert_eq!(requests[1].score.as_deref(), Some(score));
}

#[tokio::test]
async fn a_bad_request_is_refused_before_the_model_is_asked() {
    let recorder = Recorder::new(Some(|| AudioModelError::Cancelled));
    let long = "a".repeat(5000);
    let cases = [
        (json!({}), "prompt"),
        (json!([]), "invalid request body"),
        (json!({"prompt": 3}), "invalid request body"),
        (json!({"prompt": "a", "tempo": 3}), "tempo"),
        (json!({"prompt": "a", "seed": -1}), "invalid request body"),
        (json!({"prompt": "a", "steps": 2.5}), "invalid request body"),
        (json!({"prompt": "a", "model": "other"}), "stub-music"),
        (json!({"prompt": " "}), "prompt"),
        (json!({"prompt": long}), "prompt"),
        (json!({"prompt": "a", "lyrics": long}), "lyrics"),
        (json!({"prompt": "a", "duration": 0.01}), "duration"),
        (json!({"prompt": "a", "duration": 600.1}), "duration"),
        (json!({"prompt": "a", "bpm": 0}), "bpm"),
        (json!({"prompt": "a", "bpm": 1e9}), "bpm"),
        (json!({"prompt": "a", "steps": 0}), "steps"),
        (json!({"prompt": "a", "steps": 100_000}), "steps"),
        (json!({"prompt": "a", "key": "C\nmajor"}), "key"),
        (
            json!({"prompt": "a", "time_signature": "4\n4"}),
            "time_signature",
        ),
        (json!({"prompt": "a", "language": "en us"}), "language"),
        (json!({"prompt": "a", "score": "no score"}), "score"),
        (
            json!({"prompt": "a", "score": "X:1\n".repeat(100_000)}),
            "score",
        ),
        (
            json!({"prompt": "a", "use_score": false, "score": "X:1\nK:C\n"}),
            "score",
        ),
    ];
    for (body, named) in cases {
        let shown: String = body.to_string().chars().take(80).collect();
        let (status, kind, message) = error(app(recorder.clone()), body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{shown}: {message}");
        assert_eq!(kind, "invalid_request_error", "{shown}");
        assert!(message.contains(named), "{shown}: {message}");
        assert!(message.len() < 400, "{shown}: {message}");
    }
    assert!(recorder.requests.lock().expect("lock").is_empty());
}

#[tokio::test]
async fn a_body_is_bounded_and_the_longest_score_fits() {
    let recorder = Recorder::new(Some(|| AudioModelError::Cancelled));
    let limit = crate::server::app::MUSIC_MAX_BODY_BYTES;
    let score = "X:1\nK:C\nCDEF|";
    let longest = format!("{score}{}", "z|".repeat((256 * 1024 - score.len()) / 2));
    // As a client that escapes every character sends it.
    let escaped: String = longest
        .bytes()
        .map(|byte| format!("\\u{byte:04x}"))
        .collect();
    for path in ["/v1/audio/music", "/audio/music"] {
        let sent = |body: &str| send(app(recorder.clone()), request(Method::POST, path, body));
        let padded = format!(r#"{{"prompt": "a", "lyrics": "{}"}}"#, " ".repeat(limit));
        let (status, _, bytes) = sent(&padded).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{path}");
        let body: Value = serde_json::from_slice(&bytes).expect("a JSON error");
        assert_eq!(body["error"]["type"], "invalid_request_error", "{path}");
        assert!(recorder.requests.lock().expect("lock").is_empty());

        let (status, ..) = sent(&format!(r#"{{"prompt": "a", "score": "{escaped}"}}"#)).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{path}");
        let reached = recorder.requests.lock().expect("lock").pop();
        let score = reached.expect("reached the model").score;
        assert_eq!(score.as_deref(), Some(longest.as_str()), "{path}");
    }
}

#[tokio::test]
async fn every_worker_error_has_its_status() {
    let cases: [(fn() -> AudioModelError, u16); 4] = [
        (|| AudioModelError::QueueFull, 503),
        (|| AudioModelError::Cancelled, 503),
        (|| AudioModelError::Timeout, 504),
        (|| AudioModelError::Inference("broke".into()), 500),
    ];
    for (reply, status) in cases {
        let provider = Recorder::new(Some(reply));
        let (found, _, message) = error(app(provider), json!({"prompt": "a song"})).await;
        assert_eq!(found.as_u16(), status, "{message}");
    }
}

#[tokio::test]
async fn an_error_the_model_finds_late_is_the_clients() {
    let _guard = mlx_test_guard();
    let (status, kind, message) = error(app(stub_worker()), json!({"prompt": "late"})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(kind, "invalid_request_error");
    assert!(message.contains("language"), "{message}");
}

#[tokio::test]
async fn a_client_that_leaves_cancels_its_song() {
    let recorder = Recorder::new(None);
    let body = json!({"prompt": "a song"}).to_string();
    let response = app(recorder.clone()).oneshot(request(Method::POST, "/v1/audio/music", &body));
    let handle = tokio::spawn(response);
    let wait = |done: fn(&Recorder) -> bool| {
        let recorder = recorder.clone();
        async move {
            for _ in 0..4000 {
                if done(&recorder) {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            panic!("waited too long");
        }
    };
    wait(|recorder| !recorder.requests.lock().expect("lock").is_empty()).await;
    assert_eq!(recorder.cancelled.load(Ordering::SeqCst), 0);
    handle.abort();
    wait(|recorder| recorder.cancelled.load(Ordering::SeqCst) == 1).await;
}

/// Songs the slow family began and ended; the prompt `wait` runs until it is
/// cancelled, any other makes the stub's song.
static WAIT_BEGAN: AtomicUsize = AtomicUsize::new(0);
static WAIT_ENDED: AtomicUsize = AtomicUsize::new(0);

struct Slow;

impl MusicGenerationModel for Slow {
    fn generate(
        &mut self,
        request: &MusicRequest,
        control: MusicControl<'_>,
    ) -> Result<MusicOutput, MusicError> {
        if request.prompt != "wait" {
            return StubModel::default().generate(request, control);
        }
        WAIT_BEGAN.fetch_add(1, Ordering::SeqCst);
        let started = std::time::Instant::now();
        loop {
            let progress = MusicProgress {
                stage: "wait",
                index: 0,
            };
            if let Err(cancelled) = control(progress) {
                WAIT_ENDED.fetch_add(1, Ordering::SeqCst);
                return Err(cancelled.into());
            }
            assert!(started.elapsed() < Duration::from_secs(20), "not cancelled");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    fn stream(
        &mut self,
        request: &MusicRequest,
        control: MusicControl<'_>,
        sink: MusicSink<'_>,
    ) -> Result<StreamedMusic, MusicError> {
        if request.prompt == "wait" {
            self.generate(request, control)?;
        }
        StubModel::default().stream(request, control, sink)
    }
}

const SLOW: MusicFamily = MusicFamily {
    load: |_, _| Ok(Box::new(Slow)),
    ..STUB
};

/// The real worker behind the route, with `queue` places and `timeout`.
fn slow_worker(queue: usize, timeout: Duration) -> Arc<dyn MusicModelProvider> {
    static FAMILY: &[MusicFamily] = &[SLOW];
    let dir = stub_checkpoint();
    let options = MusicLoadOptions::default();
    let provider =
        MusicWorkerProvider::load_from(dir.path(), options, ID.into(), queue, timeout, FAMILY);
    Arc::new(provider.expect("the stub loads"))
}

async fn until(what: &str, mut done: impl FnMut() -> bool) {
    for _ in 0..4000 {
        if done() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    panic!("waited too long for {what}");
}

#[tokio::test]
async fn a_slow_song_times_out_and_a_full_queue_is_refused() {
    let _guard = mlx_test_guard();
    let wait = json!({"prompt": "wait"});
    let ended = WAIT_ENDED.load(Ordering::SeqCst);
    // The timeout answers 504 and stops the song; the next song is made.
    let provider = slow_worker(2, Duration::from_millis(200));
    let (status, kind, _) = error(app(provider.clone()), wait.clone()).await;
    assert_eq!(
        (status, kind.as_str()),
        (StatusCode::GATEWAY_TIMEOUT, "server_timeout")
    );
    until("the song to stop", || {
        WAIT_ENDED.load(Ordering::SeqCst) == ended + 1
    })
    .await;
    let song = json!({"prompt": "a song", "seed": 3});
    let mut status = StatusCode::GATEWAY_TIMEOUT;
    for _ in 0..50 {
        // A loaded machine may let the short timeout pass again.
        status = post(app(provider.clone()), song.clone()).await.0;
        if status == StatusCode::OK {
            break;
        }
    }
    assert_eq!(status, StatusCode::OK);

    // One song runs and one waits: a third request is refused, and the
    // one that waits never starts once its client has left.
    let provider = slow_worker(1, Duration::from_secs(30));
    let began = WAIT_BEGAN.load(Ordering::SeqCst);
    let ended = WAIT_ENDED.load(Ordering::SeqCst);
    let running = tokio::spawn(post(app(provider.clone()), wait.clone()));
    until("the first song to start", || {
        WAIT_BEGAN.load(Ordering::SeqCst) == began + 1
    })
    .await;
    let waiting = tokio::spawn(post(app(provider.clone()), wait.clone()));
    tokio::time::sleep(Duration::from_millis(500)).await;
    let (status, _, message) = error(app(provider.clone()), song.clone()).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{message}");
    assert!(!waiting.is_finished(), "the second request must wait");

    waiting.abort();
    running.abort();
    until("the first song to stop", || {
        WAIT_ENDED.load(Ordering::SeqCst) == ended + 1
    })
    .await;
    let mut status = StatusCode::SERVICE_UNAVAILABLE;
    for _ in 0..50 {
        status = post(app(provider.clone()), song.clone()).await.0;
        if status == StatusCode::OK {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        WAIT_BEGAN.load(Ordering::SeqCst),
        began + 1,
        "the waiting song never began"
    );
}

#[tokio::test]
async fn without_a_music_model_the_flag_is_named() {
    let app = create_app(state(None, ServerConfig::default()));
    let (status, _, message) = error(app, json!({"prompt": "a song"})).await;
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
    assert_eq!(message, NO_MUSIC_MODEL_MESSAGE);
    assert!(message.contains("--music-model"));
}

#[tokio::test]
async fn a_chat_server_lists_the_music_model_too() {
    let provider = Recorder::new(None);
    let request = request(Method::GET, "/v1/models", "");
    let (status, _, bytes) = send(app(provider), request).await;
    assert_eq!(status, StatusCode::OK);
    let body: Value = serde_json::from_slice(&bytes).expect("JSON");
    let data = body["data"].as_array().expect("a list");
    assert_eq!(data.len(), 2, "{body}");
    assert_eq!(data[1]["id"], ID);
    assert_eq!(data[1]["capabilities"], json!(["music"]));
    assert_eq!(data[1]["created"], 5);
}

/// A server started with `--music-model` and no `-m`.
fn music_only(provider: Option<Arc<dyn MusicModelProvider>>) -> axum::Router {
    let mut state = state(
        provider,
        ServerConfig {
            embedding_serving_mode: EmbeddingServingMode::MusicOnly,
            model_alias: Some(ID.to_string()),
            ..ServerConfig::default()
        },
    );
    state.model_provider = Arc::new(ModelProvider::chat_unavailable_for_route_tests());
    create_app(state)
}

#[tokio::test]
async fn a_music_only_server_refuses_chat_and_the_tokenizer() {
    let message = json!([{"role": "user", "content": "hi"}]);
    for (path, body) in [
        (
            "/v1/chat/completions",
            json!({"model": ID, "messages": message}),
        ),
        ("/v1/completions", json!({"model": ID, "prompt": "hi"})),
        ("/tokenize", json!({"content": "hi"})),
        ("/detokenize", json!({"tokens": []})),
        ("/apply-template", json!({"messages": message})),
    ] {
        let request = request(Method::POST, path, &body.to_string());
        let (status, _, bytes) = send(music_only(Some(Recorder::new(None))), request).await;
        let text = String::from_utf8_lossy(&bytes);
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{path}: {text}");
        assert!(text.contains("--music-model and no -m"), "{path}: {text}");
        assert!(text.contains("/v1/audio/music"), "{path}: {text}");
        assert!(!text.contains("image"), "{path}: {text}");
    }
}

#[tokio::test]
async fn a_music_only_server_lists_one_model_and_is_ready() {
    let get = |path| request(Method::GET, path, "");
    let ready = || music_only(Some(Recorder::new(None)));
    let (status, _, bytes) = send(ready(), get("/v1/models")).await;
    assert_eq!(status, StatusCode::OK);
    let body: Value = serde_json::from_slice(&bytes).expect("JSON");
    assert_eq!(body["data"].as_array().expect("a list").len(), 1, "{body}");
    assert_eq!(body["data"][0]["id"], ID);
    for list in ["data", "models"] {
        assert_eq!(body[list][0]["capabilities"], json!(["music"]), "{body}");
    }
    assert_eq!(send(ready(), get("/health")).await.0, StatusCode::OK);
    let (status, ..) = send(music_only(None), get("/health")).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
}
