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

//! A song that is played while it is made.
//!
//! Used by: the music worker's provider, for `POST /v1/audio/music` with
//! `stream`

use super::pipeline::{MusicControl, MusicError, MusicGenerationModel, MusicRequest, MusicStage};
use super::run::ReleaseCache;

/// Final audio that continues the piece before it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MusicPiece<'a> {
    /// Interleaved samples as the model wrote them; they may exceed full
    /// scale.
    pub samples: &'a [f32],
    pub sample_rate: u32,
    pub channels: u16,
}

/// Takes the pieces of a song. It may block, which pauses the model, and an
/// error from it ends the song.
pub type MusicSink<'a> = &'a mut dyn FnMut(MusicPiece<'_>) -> Result<(), MusicError>;

/// What is known of a streamed song at its end: a
/// [`MusicOutput`](super::MusicOutput) without the audio.
#[derive(Debug, Clone, PartialEq)]
pub struct StreamedMusic {
    /// The model's plan for the song, as text.
    pub plan: String,
    pub score: Option<String>,
    /// The music tokens the audio was made from.
    pub tokens: Vec<u32>,
    /// In the order they began.
    pub stages: Vec<MusicStage>,
    /// Anything the user should know.
    pub warnings: Vec<String>,
}

/// Run a request that passed [`validate_request`](super::validate_request) and
/// check every piece before `sink` gets it.
///
/// The samples keep the model's level: [`run_request`](super::run_request)
/// measures the loudness of the whole song first, which a stream cannot do.
/// MLX's buffer cache is given back however the request ends.
///
/// # Errors
///
/// What the model or `sink` return, and [`MusicError::Failed`] for audio that
/// is malformed, not finite or missing.
pub fn stream_request(
    model: &mut dyn MusicGenerationModel,
    request: &MusicRequest,
    control: MusicControl<'_>,
    sink: MusicSink<'_>,
) -> Result<StreamedMusic, MusicError> {
    let _release = ReleaseCache;
    let mut format = None;
    let mut written = 0;
    let song = model.stream(request, control, &mut |piece| {
        let channels = usize::from(piece.channels);
        let this = (piece.sample_rate, piece.channels);
        if piece.samples.is_empty()
            || channels == 0
            || piece.sample_rate == 0
            || !piece.samples.len().is_multiple_of(channels)
            || *format.get_or_insert(this) != this
        {
            return Err(MusicError::Failed(format!(
                "the model returned malformed audio: {} samples in {channels} channels at {} Hz",
                piece.samples.len(),
                piece.sample_rate
            )));
        }
        if let Some(at) = piece.samples.iter().position(|sample| !sample.is_finite()) {
            return Err(MusicError::Failed(format!(
                "the audio is not finite at sample {}",
                written + at
            )));
        }
        written += piece.samples.len();
        sink(piece)
    })?;
    if written == 0 {
        return Err(MusicError::Failed(
            "the model returned no audio".to_string(),
        ));
    }
    Ok(song)
}

#[cfg(test)]
#[path = "streaming_tests.rs"]
mod tests;
