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

//! The music model behind `POST /v1/audio/music`.
//!
//! The route sees only [`MusicModelProvider`]. The shipping provider runs a
//! family of [`crate::musicgen`] on an [`AudioWorker`], which owns the thread,
//! the bounded queue and the timeout. Until `--music-model` loads a checkpoint
//! the [`AppState`](crate::server::AppState) slot is `None` and the route
//! answers `501`.

use std::cell::Cell;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

use anyhow::Result;

use crate::audio::append_pcm16;
use crate::musicgen::{
    FAMILIES, GeneratedMusic, InvalidMusicRequest, MusicCancelled, MusicError, MusicFamily,
    MusicGenerationModel, MusicLoadOptions, MusicProgress, MusicRequest, MusicStage,
    resolve_family, run_request, stream_request, validate_request,
};
use crate::server::audio_model::AudioModelError;
use crate::server::audio_reply::{AudioReply, PcmFormat, ReplyProducer};
use crate::server::audio_worker::{AudioEngine, AudioWorker, MusicCancel};

/// Provider-facing interface of the music route.
pub trait MusicModelProvider: Send + Sync {
    /// Served model id.
    fn model_id(&self) -> &str;

    /// Unix timestamp the model was loaded at.
    fn created_at(&self) -> i64;

    /// Check a request without reaching the worker.
    fn validate(&self, request: &MusicRequest) -> Result<(), InvalidMusicRequest>;

    /// Make a song. Blocks until it is done, so routes call it inside
    /// `spawn_blocking`. Setting `cancelled` stops the work.
    fn generate(
        &self,
        request: MusicRequest,
        cancelled: Arc<AtomicBool>,
    ) -> Result<GeneratedMusic, AudioModelError>;

    /// Make a song whose audio is sent while it is made, as raw PCM. Does not
    /// block; call it on a Tokio runtime. Dropping the reply stops the work.
    /// Only this crate can make a reply that streams: one from
    /// [`AudioReply::finished`] names no format, so the route answers `500`.
    fn stream(&self, request: MusicRequest) -> Result<AudioReply, AudioModelError>;

    /// Ask the worker to exit and wait until it has released the model, up to
    /// `timeout`. A running song is cancelled.
    fn shutdown_and_wait(&self, timeout: Duration) -> Result<()>;
}

/// A music family on its own worker thread.
pub struct MusicWorkerProvider {
    worker: AudioWorker,
    family: &'static MusicFamily,
    model_id: String,
    created_at: i64,
}

impl MusicWorkerProvider {
    /// Load the checkpoint at `path` on a new worker thread.
    ///
    /// # Errors
    ///
    /// When the checkpoint is not a music checkpoint, lacks files, or fails to
    /// load.
    pub fn load(
        path: &Path,
        options: MusicLoadOptions,
        model_id: String,
        queue_depth: usize,
        request_timeout: Duration,
    ) -> Result<Self> {
        Self::load_from(
            path,
            options,
            model_id,
            queue_depth,
            request_timeout,
            FAMILIES,
        )
    }

    /// [`Self::load`] against an explicit family table.
    pub(crate) fn load_from(
        path: &Path,
        options: MusicLoadOptions,
        model_id: String,
        queue_depth: usize,
        request_timeout: Duration,
        families: &'static [MusicFamily],
    ) -> Result<Self> {
        let family = resolve_family(path, &options, families)?;
        let path = path.to_path_buf();
        let worker = AudioWorker::spawn(
            "mlxcel-music-worker",
            queue_depth,
            request_timeout,
            move || {
                (family.load)(&path, &options)
                    .map(|model| MusicEngine { model })
                    // The worker reports only the outermost message.
                    .map_err(|error| anyhow::anyhow!("{error:#}"))
            },
        )?;
        Ok(Self {
            worker,
            family,
            model_id,
            created_at: crate::server::clock::unix_seconds_now(),
        })
    }

    /// Family name of the loaded checkpoint.
    #[must_use]
    pub fn family(&self) -> &'static str {
        self.family.name
    }
}

impl MusicModelProvider for MusicWorkerProvider {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn created_at(&self) -> i64 {
        self.created_at
    }

    fn validate(&self, request: &MusicRequest) -> Result<(), InvalidMusicRequest> {
        validate_request(self.family, request)
    }

    fn generate(
        &self,
        request: MusicRequest,
        cancelled: Arc<AtomicBool>,
    ) -> Result<GeneratedMusic, AudioModelError> {
        self.worker.generate_music(request, cancelled)
    }

    fn stream(&self, request: MusicRequest) -> Result<AudioReply, AudioModelError> {
        self.worker.stream_music(request)
    }

    fn shutdown_and_wait(&self, timeout: Duration) -> Result<()> {
        self.worker.shutdown_and_wait(timeout)
    }
}

struct MusicEngine {
    model: Box<dyn MusicGenerationModel>,
}

/// The one line in the log for a song that was cancelled after it started.
fn log_cancelled(point: MusicProgress) {
    tracing::info!(
        target: "mlxcel::audio",
        stage = point.stage,
        index = point.index,
        "music request cancelled"
    );
}

/// Ends a song once `cancel` is set.
fn control(cancel: &MusicCancel) -> impl FnMut(MusicProgress) -> Result<(), MusicCancelled> {
    |point| {
        if !cancel.is_set() {
            return Ok(());
        }
        log_cancelled(point);
        Err(MusicCancelled)
    }
}

fn model_error(error: MusicError) -> AudioModelError {
    match error {
        MusicError::Invalid(error) => error.into(),
        MusicError::Cancelled(MusicCancelled) => AudioModelError::Cancelled,
        MusicError::Failed(reason) => AudioModelError::Inference(reason),
    }
}

fn log_stages(stages: &[MusicStage]) {
    for stage in stages {
        let drafts = stage.drafts.unwrap_or_default();
        tracing::info!(
            target: "mlxcel::audio",
            stage = stage.name,
            count = stage.count,
            unit = stage.unit,
            elapsed = ?stage.elapsed,
            draft_rounds = drafts.rounds,
            drafts_accepted = drafts.accepted,
            "music stage done"
        );
    }
}

impl AudioEngine for MusicEngine {
    fn generate_music(
        &mut self,
        request: MusicRequest,
        cancel: &MusicCancel,
    ) -> Result<GeneratedMusic, AudioModelError> {
        let music = run_request(self.model.as_mut(), &request, &mut control(cancel))
            .map_err(model_error)?;
        log_stages(&music.output.stages);
        Ok(music)
    }

    fn stream_music(
        &mut self,
        request: MusicRequest,
        cancel: &MusicCancel,
        reply: &mut ReplyProducer,
    ) -> Result<(), AudioModelError> {
        let (mut samples, mut clipped) = (0, 0);
        let mut control = control(cancel);
        let last = Cell::new(None);
        let song = stream_request(
            self.model.as_mut(),
            &request,
            &mut |point| {
                last.set(Some(point));
                control(point)
            },
            &mut |piece| {
                let mut pcm = Vec::with_capacity(piece.samples.len() * 2);
                clipped += append_pcm16(&mut pcm, piece.samples);
                samples += piece.samples.len();
                reply.start(PcmFormat {
                    sample_rate: piece.sample_rate,
                    channels: piece.channels,
                });
                // Only a reply that nobody waits for takes no audio.
                reply.send(&pcm).map_err(|_| {
                    if let Some(point) = last.get() {
                        log_cancelled(point);
                    }
                    MusicCancelled.into()
                })
            },
        )
        .map_err(model_error)?;
        log_stages(&song.stages);
        tracing::info!(
            target: "mlxcel::audio",
            tokens = song.tokens.len(), samples, clipped, "music stream done"
        );
        Ok(())
    }
}

#[cfg(test)]
#[path = "music_model_tests.rs"]
mod tests;
