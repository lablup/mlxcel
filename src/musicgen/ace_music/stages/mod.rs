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

//! ACE-Music's language model stages: from a song request to the plan, the ABC
//! score, the music codes and the text condition of the DiT.
//!
//! [`AceMusicLm::write_song`] runs up to three stages, each a fresh prefill:
//! the plan (YAML between `<think>` and `</think>`), the score, and the music
//! codes. [`driver`] holds what follows what. Sampling one stage is
//! [`crate::musicgen::stage_decode`], which knows no stage of this model.
//!
//! Derived from ACE-Music's `acemusic/lm/stages.py` and
//! `acemusic/lm/contract.py` at commit d51f48d9 (Apache License 2.0). See
//! `NOTICE`. Known differences:
//!
//! - Plan fields are read as text (`language: no` stays `no`).
//! - A prompt over 4,096 characters is cut here, not refused; the family's
//!   limits refuse it earlier.
//! - Lyrics whose language neither the request nor the plan names are an
//!   error; upstream runs a classifier.
//! - Equal seeds repeat a song here, but do not give upstream's song.
//! - A drafted stage takes its own draws and stops at the first that is not
//!   the draft ([`crate::musicgen::stage_draft`]); upstream accepts with
//!   probability `p / q` and draws again from the residual.
//! - `SongRequest::use_abc` is off by default; upstream's `abc` is on.
//! - A tempo read from a supplied score must lie in 0.08 to 300, like a
//!   requested one.
//! - A key, metre or language the plan could not hold as written, a supplied
//!   score that cannot fit the context, and caption and lyrics that fill it
//!   are refused as [`StageError::Request`] before the model runs.
//!
//! `musicgen::ace_music::model` runs it ahead of the DiT and the decoder.

mod draft_options;
mod drafter;
mod driver;
mod language;
mod lm;
mod plan;
mod prompt;
mod request;
mod score;
mod tokens;

use std::path::Path;
use std::time::Duration;

pub use draft_options::DraftOptions;
pub(super) use drafter::{DRAFTER_DIR, check as check_drafter};
pub use plan::PlanMetadata;
pub use request::SongRequest;
pub(super) use request::{BPM, MAX_DURATION_SECONDS, MAX_SCORE_BYTES, MIN_DURATION_SECONDS};

use super::condition::Condition;
use crate::musicgen::pipeline::DraftCounts;

/// Why no song was written.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum StageError {
    /// The request cannot be used as it is; `field` names what to change.
    #[error("invalid `{field}`: {reason}")]
    Request { field: &'static str, reason: String },
    /// The checkpoint could not be loaded.
    #[error("cannot load the ACE-Music language model: {0}")]
    Load(String),
    /// The model ran but did not write a usable song, or MLX failed.
    #[error("ACE-Music generation failed: {0}")]
    Generation(String),
    /// For a caller's callback to end [`AceMusicLm::write_song`] with.
    #[error("ACE-Music generation was cancelled")]
    Cancelled,
}

impl From<String> for StageError {
    fn from(reason: String) -> Self {
        Self::Generation(reason)
    }
}

impl StageError {
    fn request(field: &'static str, reason: impl Into<String>) -> Self {
        Self::Request {
            field,
            reason: reason.into(),
        }
    }
}

/// The stages in the order they run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SongStage {
    Plan,
    Score,
    Music,
}

/// Why a stage ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    /// The model ended the stage itself.
    Stop,
    /// The stage's token limit or the model's context was reached.
    Length,
    /// The request supplied the stage's text; nothing was sampled.
    Given,
}

/// Where the language model is when it runs next.
#[derive(Debug, Clone, Copy)]
pub struct StagePoint<'a> {
    pub stage: SongStage,
    /// Tokens the stage holds; a repeated plan starts over.
    pub tokens: usize,
    /// The unfinished song, in the music stage.
    pub music: Option<MusicSoFar<'a>>,
}

/// A song whose music is still being written. What is here stays as it is.
#[derive(Debug, Clone, Copy)]
pub struct MusicSoFar<'a> {
    /// The finished song's [`Song::condition`].
    pub condition: &'a Condition,
    tokens: &'a [i32],
    first_music: i32,
}

impl MusicSoFar<'_> {
    /// The finished song's [`Song::codes`] from position `from` on, as far as
    /// they are written.
    ///
    /// # Errors
    ///
    /// For a token that is no music token.
    pub fn codes_from(&self, from: usize) -> Result<Vec<u32>, StageError> {
        let new = self.tokens.get(from..).unwrap_or_default();
        tokens::music_codes(new, self.first_music).map_err(StageError::Generation)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageReport {
    pub stage: SongStage,
    pub finish: FinishReason,
    /// Tokens the model wrote, those of rejected plans included.
    pub tokens: usize,
    pub elapsed: Duration,
    /// `None` for a stage that did not draft.
    pub drafts: Option<DraftCounts>,
}

/// What the language model wrote for one request.
#[derive(Debug, Clone, PartialEq)]
pub struct Song {
    /// The plan from `<think>` through `</think>`.
    pub plan: String,
    pub metadata: PlanMetadata,
    /// The ABC score, when the song has one.
    pub score: Option<String>,
    /// Music codes, `0..32768`, 25 per second; never empty.
    pub codes: Vec<u32>,
    /// What the DiT reads beside the codes.
    pub condition: Condition,
    /// One entry per stage that ran or was given, in order.
    pub stages: Vec<StageReport>,
    /// Anything a caller should tell the user.
    pub warnings: Vec<String>,
}

/// The looped language model with its tokenizer.
pub struct AceMusicLm {
    model: lm::StageLm,
    tokenizer: tokens::StageTokenizer,
}

impl AceMusicLm {
    /// Load the `lm` directory of a checkpoint. `depth` overrides how often
    /// the loop runs; `None` takes the checkpoint's own setting.
    ///
    /// # Errors
    ///
    /// When the weights, the loop or the tokenizer are missing or not this
    /// model's.
    pub fn load(dir: &Path, depth: Option<usize>) -> Result<Self, StageError> {
        let tokenizer = tokens::StageTokenizer::load(dir).map_err(StageError::Load)?;
        let model = lm::StageLm::load(dir, depth, tokenizer.ids()).map_err(StageError::Load)?;
        Ok(Self { model, tokenizer })
    }

    /// Load the checkpoint's `drafter` directory and draft as `options` say.
    /// Songs follow the same distribution, faster.
    ///
    /// # Errors
    ///
    /// When the directory holds no drafter for this language model at the
    /// loop depth it was loaded with.
    pub fn load_drafter(&mut self, dir: &Path, options: &DraftOptions) -> Result<(), StageError> {
        self.model
            .load_drafter(dir, options, self.tokenizer.ids())
            .map_err(StageError::Load)
    }

    /// Write the plan, the score and the music codes for `request`.
    ///
    /// The same request and seed give the same song. As in the DiT,
    /// `before_evaluation` runs ahead of each model evaluation, and an error
    /// from it ends the call and is returned, which is how a caller cancels.
    /// A long prefill is run in pieces and asked before each of them.
    /// The song's caches are given back however the call ends, a panic
    /// included.
    ///
    /// # Errors
    ///
    /// [`StageError::Request`] for a request that cannot be used, and
    /// [`StageError::Generation`] when five plans in a row are unusable, the
    /// model writes no music, or MLX fails.
    pub fn write_song(
        &mut self,
        request: &SongRequest,
        mut before_evaluation: impl FnMut(StagePoint<'_>) -> Result<(), StageError>,
    ) -> Result<Song, StageError> {
        let request = request::Prepared::new(request)?;
        let ids = self.tokenizer.ids().clone();
        let model = Released(&mut self.model);
        driver::write_song(
            &mut *model.0,
            &self.tokenizer,
            &ids,
            &request,
            &mut before_evaluation,
        )
    }
}

/// Gives a song's memory back at the end of its scope.
struct Released<'a>(&'a mut lm::StageLm);

impl Drop for Released<'_> {
    fn drop(&mut self) {
        self.0.release();
    }
}

#[cfg(test)]
pub(super) mod drafter_test_support;
#[cfg(test)]
mod driver_test_support;
#[cfg(test)]
#[path = "driver_tests.rs"]
mod driver_tests;
#[cfg(test)]
#[path = "real_tests.rs"]
mod real_tests;
#[cfg(test)]
#[path = "reference_tests.rs"]
mod reference_tests;
#[cfg(test)]
#[path = "request_tests.rs"]
mod request_tests;
