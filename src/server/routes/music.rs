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

//! `POST /v1/audio/music` (and the unprefixed `/audio/music` alias).
//!
//! The body is checked here, before any work reaches the worker. The song runs
//! on the blocking pool through the provider; the worker makes one at a time.
//! When the client disconnects, axum drops this handler's future, and with it
//! the guard that cancels the work. A streamed song is read from its own reply
//! body, and dropping that cancels it.

use axum::Json;
use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderName, header};
use axum::response::{IntoResponse, Response};
use serde::Deserialize;
use serde_json::Value;

use crate::audio::encode_wav_pcm16;
use crate::imagegen::run::random_seed;
use crate::musicgen::MusicRequest;
use crate::server::AppState;
use crate::server::audio_reply::AudioReply;
use crate::server::model_provider::CancelOnDrop;
use crate::server::music_model::MusicModelProvider;
use crate::server::types::ErrorResponse;

/// Message of the `501` returned while no music model is loaded.
pub const NO_MUSIC_MODEL_MESSAGE: &str =
    "This server does not serve music generation. Start it with `--music-model <path>`.";

/// Seed the song was made with; sending it again repeats the song.
const SEED_HEADER: HeaderName = HeaderName::from_static("x-mlxcel-seed");
/// Music tokens the song was decoded from.
const TOKENS_HEADER: HeaderName = HeaderName::from_static("x-mlxcel-music-tokens");

/// The JSON body. An unknown field is an error, so that a misspelled one does
/// not silently change the song.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct MusicBody {
    model: Option<String>,
    prompt: String,
    lyrics: Option<String>,
    duration: Option<f64>,
    bpm: Option<f64>,
    key: Option<String>,
    time_signature: Option<String>,
    language: Option<String>,
    seed: Option<u64>,
    use_score: Option<bool>,
    score: Option<String>,
    steps: Option<u32>,
    stream: Option<bool>,
}

impl MusicBody {
    fn into_request(self) -> MusicRequest {
        MusicRequest {
            prompt: self.prompt,
            lyrics: self.lyrics.unwrap_or_default(),
            duration: self.duration,
            bpm: self.bpm,
            key: self.key,
            time_signature: self.time_signature,
            language: self.language,
            use_score: self.use_score.unwrap_or(true),
            score: self.score,
            steps: self.steps,
            seed: self.seed.unwrap_or_else(random_seed),
        }
    }
}

fn invalid_request(message: impl Into<String>) -> Response {
    ErrorResponse::new(message, "invalid_request_error").into_response()
}

/// POST /v1/audio/music
pub async fn audio_music(State(state): State<AppState>, Json(body): Json<Value>) -> Response {
    let Some(provider) = state.music_model.clone() else {
        return ErrorResponse::not_implemented(NO_MUSIC_MODEL_MESSAGE).into_response();
    };
    let body: MusicBody = match serde_json::from_value(body) {
        Ok(body) => body,
        Err(error) => return invalid_request(format!("invalid request body: {error}")),
    };
    if let Some(model) = body.model.as_deref()
        && !model.is_empty()
        && model != provider.model_id()
    {
        return invalid_request(format!(
            "model `{model}` is not the served music model `{}`",
            provider.model_id()
        ));
    }
    let stream = body.stream.unwrap_or(false);
    let request = body.into_request();
    if let Err(error) = provider.validate(&request) {
        return invalid_request(error.to_string());
    }

    if stream {
        return stream_music(&state, provider.as_ref(), request).await;
    }
    let started = std::time::Instant::now();
    let cancel = CancelOnDrop::default();
    let cancelled = cancel.token();
    let result = tokio::task::spawn_blocking(move || {
        provider.generate(request, cancelled).map(|music| {
            let (seed, song) = (music.seed, music.output);
            let tokens = song.tokens.len();
            let wav = encode_wav_pcm16(&song.samples, song.sample_rate, song.channels);
            drop(song);
            // Copies the file, so not on the runtime's own threads.
            (seed, tokens, AudioReply::finished(&wav))
        })
    })
    .await;
    drop(cancel);
    match result {
        Ok(Ok((seed, tokens, reply))) => {
            let elapsed = started.elapsed().as_millis() as u64;
            state.metrics.record_request(0, 0, elapsed);
            let headers = [
                (header::CONTENT_TYPE, "audio/wav".to_string()),
                (SEED_HEADER, seed.to_string()),
                (TOKENS_HEADER, tokens.to_string()),
            ];
            (headers, Body::new(reply)).into_response()
        }
        Ok(Err(error)) => super::audio::audio_model_error_response(error).into_response(),
        Err(error) => {
            tracing::error!("music task failed: {error}");
            ErrorResponse::internal_server_error("music generation failed").into_response()
        }
    }
}

/// Answer with the song's PCM while it is made. The reply starts with the first
/// audio, so an error before it has its status; a later one breaks the
/// connection off.
async fn stream_music(
    state: &AppState,
    provider: &dyn MusicModelProvider,
    request: MusicRequest,
) -> Response {
    let started = std::time::Instant::now();
    let seed = request.seed;
    let mut reply = match provider.stream(request) {
        Ok(reply) => reply,
        Err(error) => return super::audio::audio_model_error_response(error).into_response(),
    };
    let format = match reply.started().await {
        Ok(format) => format,
        Err(error) => return super::audio::audio_model_error_response(error).into_response(),
    };
    let metrics = state.metrics.clone();
    let reply = reply.on_complete(move || {
        metrics.record_request(0, 0, started.elapsed().as_millis() as u64);
    });
    let content_type = format!(
        "audio/pcm;rate={};channels={}",
        format.sample_rate, format.channels
    );
    let headers = [
        (header::CONTENT_TYPE, content_type),
        (SEED_HEADER, seed.to_string()),
    ];
    (headers, Body::new(reply)).into_response()
}

#[cfg(test)]
#[path = "music_tests.rs"]
mod tests;
