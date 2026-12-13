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

//! A song request, and what its values mean for the stages.

use super::StageError;
use super::language::first_code;
use super::plan::{Given, PlanField, holds_marker};
use super::prompt::UserPrompt;
use super::score::{ScoreValues, complete_bars};
use crate::musicgen::python_text::{general_15, is_line_break, strip};
use crate::musicgen::yaml_fields;

pub(in crate::musicgen::ace_music) const MIN_DURATION_SECONDS: f64 = 0.08;
pub(in crate::musicgen::ace_music) const MAX_DURATION_SECONDS: f64 = 600.0;
const CODES_PER_SECOND: f64 = 25.0;
/// Several times what fits the model's context, where ABC takes 1.3 bytes a
/// token. The driver checks the tokens; this keeps a huge text from getting
/// that far.
pub(in crate::musicgen::ace_music) const MAX_SCORE_BYTES: usize = 256 * 1024;
/// Longest key, metre or language, in characters. A longer one would use up
/// the plan's token limit.
const MAX_VALUE_CHARACTERS: usize = 64;
pub(in crate::musicgen::ace_music) const BPM: std::ops::RangeInclusive<f64> = 0.08..=300.0;

/// What to write a song about. Values left `None` are the model's choice.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SongRequest {
    /// The style, instruments and mood. Required. With the lyrics it must
    /// leave room in the model's 24,576-token context for the plan.
    pub caption: String,
    /// Lyrics with `[Verse]`-style section tags; empty for an instrumental.
    pub lyrics: String,
    /// Let the model write an ABC score before the music. A given `score`
    /// implies it.
    pub use_abc: bool,
    /// An ABC score to play. It needs a `K:` header and a complete bar; what
    /// follows the last complete bar is dropped. Its key, metre and tempo are
    /// used unless set below. At most 256 KiB, and short enough that the
    /// prompt, the plan's 1,024 tokens and some music fit the context;
    /// anything longer is refused as `score` before the model runs.
    pub score: Option<String>,
    /// Seconds, at least 0.08; above 600 means 600. The song may be shorter.
    pub duration: Option<f64>,
    /// Quarter notes per minute, 0.08 to 300.
    pub bpm: Option<f64>,
    /// As the plan spells it: `F# minor`, `B♭ major`. At most 64 characters,
    /// on one line, without `<think>` or `</think>`.
    pub key_scale: Option<String>,
    /// The metre as the plan gives it: its numerator. The limits of
    /// `key_scale` apply.
    pub time_signature: Option<String>,
    /// The language code of the lyrics, such as `en`. Needed when the plan
    /// names none; ignored for lyrics without words. At most 64 characters.
    pub vocal_language: Option<String>,
    pub seed: u64,
}

impl SongRequest {
    /// The checks that need no model: everything [`super::AceMusicLm::write_song`]
    /// refuses before it tokenizes.
    pub fn check(&self) -> Result<(), StageError> {
        Prepared::new(self).map(drop)
    }
}

/// A checked request.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Prepared {
    pub caption: String,
    /// Stripped, otherwise as requested.
    pub lyrics: String,
    pub user: UserPrompt,
    pub use_abc: bool,
    /// Ends with its last complete bar.
    pub score: Option<String>,
    /// Plan values to hold the model to, in the plan's order.
    pub given: Vec<Given>,
    pub duration: Option<f64>,
    pub vocal_language: Option<String>,
    pub music_limit: usize,
    pub seed: u64,
}

impl Prepared {
    pub(super) fn new(request: &SongRequest) -> Result<Self, StageError> {
        let caption = strip(&request.caption);
        if caption.is_empty() {
            return Err(StageError::request("caption", "it is empty"));
        }
        let lyrics = strip(&request.lyrics);
        let score = match request.score.as_deref().map(strip) {
            None | Some("") => None,
            Some(score) if score.len() > MAX_SCORE_BYTES => {
                return Err(StageError::request(
                    "score",
                    format!(
                        "{} bytes are more than the {MAX_SCORE_BYTES} allowed",
                        score.len()
                    ),
                ));
            }
            Some(score) => {
                let score = format!("{score}\n");
                let complete = complete_bars(&score).ok_or_else(|| {
                    StageError::request("score", "it needs a K: header and a complete bar")
                })?;
                Some(complete.to_string())
            }
        };
        let duration = request.duration.map(check_duration).transpose()?;
        let implied = score.as_deref().map(ScoreValues::read).unwrap_or_default();
        let mut given = Vec::new();
        let bpm = match request.bpm {
            Some(bpm) => Some(("bpm", bpm)),
            None => implied.bpm.map(|bpm| ("score", bpm)),
        };
        if let Some((field, bpm)) = bpm {
            if !BPM.contains(&bpm) {
                return Err(StageError::request(
                    field,
                    format!("a tempo of {bpm} is not between 0.08 and 300"),
                ));
            }
            given.push((PlanField::Bpm, bpm.to_string()));
        }
        if let Some(duration) = duration {
            given.push((PlanField::Duration, general_15(duration)));
        }
        for (name, plan_field, requested, implied) in [
            (
                "key_scale",
                PlanField::KeyScale,
                &request.key_scale,
                implied.key_scale,
            ),
            (
                "time_signature",
                PlanField::TimeSignature,
                &request.time_signature,
                implied.time_signature,
            ),
        ] {
            let requested = requested.as_deref().map(strip).filter(|v| !v.is_empty());
            if let Some(value) = requested.map(str::to_string).or(implied) {
                check_plan_value(name, plan_field, &value)?;
                given.push((plan_field, value));
            }
        }
        Ok(Self {
            user: UserPrompt::new(caption, lyrics),
            caption: caption.to_string(),
            lyrics: lyrics.to_string(),
            use_abc: request.use_abc || score.is_some(),
            score,
            given,
            duration,
            vocal_language: vocal_language(request.vocal_language.as_deref())?,
            music_limit: code_budget(duration.unwrap_or(MAX_DURATION_SECONDS)),
            seed: request.seed,
        })
    }
}

/// `floor(seconds * 25)`, at least 2 for every duration [`check_duration`]
/// lets through.
fn code_budget(seconds: f64) -> usize {
    (seconds * CODES_PER_SECOND).floor() as usize
}

fn check_duration(seconds: f64) -> Result<f64, StageError> {
    if !seconds.is_finite() || seconds < MIN_DURATION_SECONDS {
        return Err(StageError::request(
            "duration",
            format!("{seconds} is not a finite number of at least 0.08 seconds"),
        ));
    }
    Ok(seconds.min(MAX_DURATION_SECONDS))
}

fn check_length(name: &'static str, value: &str) -> Result<(), StageError> {
    if value.chars().nth(MAX_VALUE_CHARACTERS).is_some() {
        return Err(StageError::request(
            name,
            format!("it is longer than {MAX_VALUE_CHARACTERS} characters"),
        ));
    }
    Ok(())
}

/// A value the model is held to must read back from the plan as written.
fn check_plan_value(name: &'static str, field: PlanField, value: &str) -> Result<(), StageError> {
    check_length(name, value)?;
    let line = format!("{}: {value}", field.name());
    let read_back = || {
        let fields = yaml_fields::parse(&line).ok()?;
        match fields.as_slice() {
            [written] => Some(written.value.as_ref()?.text == value),
            _ => None,
        }
    };
    if value.contains(is_line_break) || holds_marker(value) || read_back() != Some(true) {
        return Err(StageError::request(
            name,
            format!("{value:?} cannot be written as a plan value"),
        ));
    }
    Ok(())
}

fn vocal_language(requested: Option<&str>) -> Result<Option<String>, StageError> {
    let Some(requested) = requested.map(strip).filter(|value| !value.is_empty()) else {
        return Ok(None);
    };
    check_length("vocal_language", requested)?;
    if first_code(requested) != Some(requested) || requested.contains(char::is_whitespace) {
        return Err(StageError::request(
            "vocal_language",
            format!("{requested:?} is not a language code such as `en`"),
        ));
    }
    Ok(Some(requested.to_string()))
}
