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

//! Request validation and the run function the CLI and the server share.

use super::pipeline::{
    InvalidMusicRequest, MusicControl, MusicError, MusicField, MusicGenerationModel, MusicOutput,
    MusicRequest,
};
use super::python_text::strip;
use super::registry::MusicFamily;
use crate::audio::peak::{PeakGain, limit_peak};

/// A finished song.
#[derive(Debug, Clone, PartialEq)]
pub struct GeneratedMusic {
    /// What the model made, with `level.gain` applied to the samples.
    pub output: MusicOutput,
    pub seed: u64,
    /// The peak the model wrote and the gain that brought it to full scale.
    pub level: PeakGain,
}

/// Check `request` against what `family` accepts, without a loaded model.
///
/// Texts are bounded before anything reads them.
///
/// Used by: `mlxcel generate-music` and the music worker's provider.
pub fn validate_request(
    family: &MusicFamily,
    request: &MusicRequest,
) -> Result<(), InvalidMusicRequest> {
    let limits = &family.limits;
    let invalid = |field, reason: String| Err(InvalidMusicRequest::new(field, reason));
    let prompt = strip(&request.prompt);
    if prompt.is_empty() {
        return invalid(MusicField::Prompt, "it is required".to_string());
    }
    let characters = prompt.chars().count() + strip(&request.lyrics).chars().count();
    if characters > limits.text_characters {
        return invalid(
            MusicField::Prompt,
            format!(
                "prompt and lyrics have {characters} characters, more than the {} allowed",
                limits.text_characters
            ),
        );
    }
    for (field, value, range) in [
        (MusicField::Duration, request.duration, &limits.duration),
        (MusicField::Bpm, request.bpm, &limits.bpm),
    ] {
        // A NaN is in no range.
        if let Some(value) = value
            && !range.contains(&value)
        {
            return invalid(
                field,
                format!(
                    "{value} is not between {} and {}",
                    range.start(),
                    range.end()
                ),
            );
        }
    }
    if let Some(steps) = request.steps
        && !limits.steps.contains(&steps)
    {
        let (least, most) = (limits.steps.start(), limits.steps.end());
        return invalid(
            MusicField::Steps,
            format!("{steps} is not between {least} and {most}"),
        );
    }
    if let Some(score) = &request.score {
        if !request.use_score {
            return invalid(
                MusicField::Score,
                "a song without a score cannot play one".to_string(),
            );
        }
        let bytes = strip(score).len();
        if bytes == 0 {
            return invalid(MusicField::Score, "it is empty".to_string());
        }
        if bytes > limits.score_bytes {
            return invalid(
                MusicField::Score,
                format!(
                    "{bytes} bytes are more than the {} allowed",
                    limits.score_bytes
                ),
            );
        }
    }
    (family.check_request)(request)
}

/// Run a request that passed [`validate_request`], check what the model
/// returned and keep the samples within full scale.
///
/// MLX's buffer cache, which holds gigabytes after a song, is given back
/// however the request ends.
pub fn run_request(
    model: &mut dyn MusicGenerationModel,
    request: &MusicRequest,
    control: MusicControl<'_>,
) -> Result<GeneratedMusic, MusicError> {
    let _release = ReleaseCache;
    let mut output = model.generate(request, control)?;
    let channels = usize::from(output.channels);
    if output.samples.is_empty()
        || channels == 0
        || output.sample_rate == 0
        || !output.samples.len().is_multiple_of(channels)
    {
        return Err(MusicError::Failed(format!(
            "the model returned malformed audio: {} samples in {channels} channels at {} Hz",
            output.samples.len(),
            output.sample_rate
        )));
    }
    let level = limit_peak(&mut output.samples).map_err(|e| MusicError::Failed(e.to_string()))?;
    Ok(GeneratedMusic {
        output,
        seed: request.seed,
        level,
    })
}

/// Gives MLX's buffer cache back at the end of its scope.
pub(super) struct ReleaseCache;

impl Drop for ReleaseCache {
    fn drop(&mut self) {
        mlxcel_core::clear_memory_cache();
    }
}

#[cfg(test)]
#[path = "run_tests.rs"]
mod tests;
