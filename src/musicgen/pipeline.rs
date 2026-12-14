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

//! The model-independent music request, result and family trait.
//!
//! Used by: `mlxcel generate-music`, the `POST /v1/audio/music` route and its
//! worker, and the ACE-Music family.

use std::time::Duration;

pub use super::stage_draft::DraftCounts;
use super::streaming::{MusicSink, StreamedMusic};

/// A song to write. Values left `None` are the model's choice.
#[derive(Debug, Clone, PartialEq)]
pub struct MusicRequest {
    /// Style, instruments and mood. Required.
    pub prompt: String,
    /// Lyrics with `[Verse]`-style section tags; empty for an instrumental.
    pub lyrics: String,
    /// Seconds. The song may be shorter.
    pub duration: Option<f64>,
    /// Quarter notes per minute.
    pub bpm: Option<f64>,
    /// Such as `F# minor`.
    pub key: Option<String>,
    pub time_signature: Option<String>,
    /// Language code of the lyrics, such as `en`.
    pub language: Option<String>,
    /// Let the model write a score before the music. A given `score` needs it.
    pub use_score: bool,
    /// An ABC score to play instead of one the model writes.
    pub score: Option<String>,
    /// Solver intervals.
    pub steps: Option<u32>,
    pub seed: u64,
}

impl MusicRequest {
    /// A request that leaves everything but the prompt to the model.
    #[must_use]
    pub fn new(prompt: impl Into<String>, seed: u64) -> Self {
        Self {
            prompt: prompt.into(),
            lyrics: String::new(),
            duration: None,
            bpm: None,
            key: None,
            time_signature: None,
            language: None,
            use_score: true,
            score: None,
            steps: None,
            seed,
        }
    }
}

/// A field of [`MusicRequest`] that an error can name. The CLI and the HTTP
/// API spell the fields differently, so each turns this into its own name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MusicField {
    Prompt,
    Lyrics,
    Duration,
    Bpm,
    Key,
    TimeSignature,
    Language,
    Score,
    Steps,
}

impl MusicField {
    /// The field's name in [`MusicRequest`] and in the HTTP body.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Prompt => "prompt",
            Self::Lyrics => "lyrics",
            Self::Duration => "duration",
            Self::Bpm => "bpm",
            Self::Key => "key",
            Self::TimeSignature => "time_signature",
            Self::Language => "language",
            Self::Score => "score",
            Self::Steps => "steps",
        }
    }
}

/// A request that cannot be used as it is.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("invalid `{}`: {reason}", field.name())]
pub struct InvalidMusicRequest {
    pub field: MusicField,
    pub reason: String,
}

impl InvalidMusicRequest {
    pub fn new(field: MusicField, reason: impl Into<String>) -> Self {
        Self {
            field,
            reason: reason.into(),
        }
    }
}

/// What a control callback ends a request with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("music generation was cancelled")]
pub struct MusicCancelled;

/// Why no music was made.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum MusicError {
    /// Some problems show only while the model runs.
    #[error(transparent)]
    Invalid(#[from] InvalidMusicRequest),
    #[error(transparent)]
    Cancelled(#[from] MusicCancelled),
    #[error("{0}")]
    Failed(String),
}

/// Where a model is when it evaluates next.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MusicProgress {
    /// The stage, as [`MusicStage::name`] spells it.
    pub stage: &'static str,
    /// Units of the stage done so far.
    pub index: usize,
}

/// Called before every evaluation of a model (a token, a solver step, a
/// decoder chunk), and by [`super::run_request`] before every chunk of the
/// loudness stage. An error ends the request.
pub type MusicControl<'a> = &'a mut dyn FnMut(MusicProgress) -> Result<(), MusicCancelled>;

/// One stage that ran.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MusicStage {
    pub name: &'static str,
    /// How many of `unit` the stage took.
    pub count: usize,
    /// Plural, such as `tokens`.
    pub unit: &'static str,
    pub elapsed: Duration,
    /// What drafting did, for a stage that drafted.
    pub drafts: Option<DraftCounts>,
}

/// What a model made of a request.
#[derive(Debug, Clone, PartialEq)]
pub struct MusicOutput {
    /// Interleaved samples as the model wrote them; they may exceed full
    /// scale.
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub channels: u16,
    /// The model's plan for the song, as text.
    pub plan: String,
    pub score: Option<String>,
    /// The music tokens the audio was made from.
    pub tokens: Vec<u32>,
    /// In the order they ran.
    pub stages: Vec<MusicStage>,
    /// Anything the user should know.
    pub warnings: Vec<String>,
}

/// A loaded music model. MLX work is thread-affine: load and run it on one
/// thread.
pub trait MusicGenerationModel {
    /// Make the song `request` describes; `request` has passed
    /// [`super::run::validate_request`].
    ///
    /// The same request gives the same music tokens. `control` runs before
    /// every evaluation; when it fails, stop and return
    /// [`MusicError::Cancelled`].
    ///
    /// # Errors
    ///
    /// See [`MusicError`]. The model must stay usable after an error.
    fn generate(
        &mut self,
        request: &MusicRequest,
        control: MusicControl<'_>,
    ) -> Result<MusicOutput, MusicError>;

    /// Make the song and give its audio to `sink` in order while it is being
    /// made. Otherwise as [`Self::generate`]: the same request gives the same
    /// music tokens, though not necessarily the same samples.
    ///
    /// # Errors
    ///
    /// See [`MusicError`]; also whatever `sink` returns. The model must stay
    /// usable after an error.
    fn stream(
        &mut self,
        request: &MusicRequest,
        control: MusicControl<'_>,
        sink: MusicSink<'_>,
    ) -> Result<StreamedMusic, MusicError>;
}

#[cfg(test)]
#[path = "pipeline_tests.rs"]
mod tests;
