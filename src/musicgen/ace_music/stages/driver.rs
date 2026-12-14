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

//! What follows what: plan, score, music.
//!
//! The loops here are bounded whatever the model writes: five plan attempts,
//! [`GIVEN_PASSES`] passes in each, and a token limit on every stage.
//!
//! Derived from `LMStages.run_stages` in ACE-Music's `acemusic/lm/stages.py`
//! (Apache License 2.0). See `NOTICE`.

use std::time::{Duration, Instant};

use super::plan::{self, CLOSE, Plan, PlanField};
use super::request::{MAX_DURATION_SECONDS, Prepared};
use super::score::complete_bars;
use super::tokens::{TokenIds, music_codes};
use super::{
    Condition, FinishReason, MusicSoFar, Song, SongStage, StageError, StagePoint, StageReport,
    language,
};
use crate::musicgen::pipeline::DraftCounts;
use crate::musicgen::python_text::general_15;
use crate::musicgen::stage_decode::{Stage, StageEnd, StageModel, StageSampling, TextCodec};

const SCORE_OPEN: &str = "\n<abc>\n";
const SCORE_CLOSE: &str = "</abc>";

/// Most tokens a plan may take.
const PLAN_LIMIT: usize = 1024;
const PLAN_ATTEMPTS: u64 = 5;
/// Added to the seed for every further plan attempt.
const PLAN_SEED_STRIDE: u64 = 1_000_003;
/// Most times one plan is cut at a given value and continued. Every pass
/// settles at least one of the at most four given fields, so a plan that needs
/// more holds something that never reads as written.
const GIVEN_PASSES: usize = 8;
/// The shortest duration a plan the model chose itself may name.
const MIN_PLANNED_SECONDS: f64 = 30.0;

pub(super) const fn sampling(stage: SongStage) -> StageSampling {
    match stage {
        SongStage::Plan => StageSampling {
            temperature: 1.0,
            top_k: 30,
            top_p: 0.9,
            penalty: 1.0,
            window: 0,
        },
        SongStage::Score => StageSampling {
            temperature: 0.7,
            top_k: 30,
            top_p: 0.9,
            penalty: 1.005,
            window: 100,
        },
        SongStage::Music => StageSampling {
            temperature: 1.0,
            top_k: 100,
            top_p: 0.95,
            penalty: 1.2,
            window: 50,
        },
    }
}

/// See [`super::AceMusicLm::write_song`].
type BeforeEvaluation<'a> = &'a mut dyn FnMut(StagePoint<'_>) -> Result<(), StageError>;

/// Run every stage for `request`.
pub(super) fn write_song<M, C>(
    model: &mut M,
    codec: &C,
    ids: &TokenIds,
    request: &Prepared,
    before_evaluation: BeforeEvaluation<'_>,
) -> Result<Song, StageError>
where
    M: StageModel<Vocabulary = SongStage>,
    C: TextCodec,
{
    let mut run = Run {
        model,
        codec,
        ids,
        request,
        before_evaluation,
        condition: None,
        stages: Vec::new(),
        warnings: Vec::new(),
    };
    let chat = request.user.chat(request.use_abc);
    let prompt = run.plan_prompt(&chat)?;
    let plan = run.plan(&prompt)?;
    // Asked before the long stages: the plan is final now.
    let vocal_language = language::resolve(
        &request.lyrics,
        request.vocal_language.as_deref(),
        plan.metadata.language.as_deref(),
    )?;
    let (prefix, score) = run.score(&chat, &plan)?;
    let metadata = plan.metadata;
    let condition = Condition {
        caption: metadata
            .caption
            .clone()
            .unwrap_or_else(|| request.caption.clone()),
        lyrics: request.lyrics.clone(),
        duration_seconds: plan.duration_seconds,
        bpm: metadata.bpm.clone(),
        time_signature: metadata.time_signature.clone(),
        key_scale: metadata.key_scale.clone(),
        vocal_language,
    };
    run.condition = Some(&condition);
    let codes = run.music(&prefix)?;
    Ok(Song {
        plan: plan.text,
        score,
        codes,
        condition: condition.clone(),
        metadata,
        stages: run.stages,
        warnings: run.warnings,
    })
}

struct Run<'a, M, C> {
    model: &'a mut M,
    codec: &'a C,
    ids: &'a TokenIds,
    request: &'a Prepared,
    before_evaluation: BeforeEvaluation<'a>,
    /// Set for the music stage.
    condition: Option<&'a Condition>,
    stages: Vec<StageReport>,
    warnings: Vec<String>,
}

/// What a stage has cost so far, over all its passes.
#[derive(Default)]
struct Cost {
    tokens: usize,
    elapsed: Duration,
    drafts: DraftCounts,
}

impl<M, C> Run<'_, M, C>
where
    M: StageModel<Vocabulary = SongStage>,
    C: TextCodec,
{
    /// Continue `tokens`, a stage of `stage` after `prompt`.
    fn decode(
        &mut self,
        stage: SongStage,
        prompt: &[i32],
        tokens: &mut Vec<i32>,
        seed: u64,
        cost: &mut Cost,
    ) -> Result<StageEnd, StageError> {
        let none = [];
        let (marker, stop_tokens, limit): (_, &[i32], _) = match stage {
            SongStage::Plan => (Some(CLOSE), &self.ids.stops, PLAN_LIMIT),
            SongStage::Score => (Some(SCORE_CLOSE), &none, 8192),
            SongStage::Music => (None, &self.ids.stops, self.request.music_limit),
        };
        let (held, started) = (tokens.len(), Instant::now());
        let end = Stage {
            prompt,
            vocabulary: stage,
            sampling: sampling(stage),
            marker,
            stop_tokens,
            limit,
            seed,
        }
        .decode(self.model, self.codec, tokens, |tokens| {
            let music = self.condition.map(|condition| MusicSoFar {
                condition,
                tokens,
                first_music: self.ids.first_music,
            });
            (self.before_evaluation)(StagePoint {
                stage,
                tokens: tokens.len(),
                music,
            })
        })?;
        cost.tokens += tokens.len() - held;
        cost.elapsed += started.elapsed();
        cost.drafts += self.model.take_counts();
        Ok(end)
    }

    fn report(&mut self, stage: SongStage, end: StageEnd, cost: Cost) {
        let finish = match end {
            StageEnd::Marker | StageEnd::StopToken => FinishReason::Stop,
            StageEnd::Length => FinishReason::Length,
        };
        tracing::debug!(?stage, ?finish, tokens = cost.tokens, elapsed = ?cost.elapsed, "ACE-Music stage ended");
        self.stages.push(StageReport {
            stage,
            finish,
            tokens: cost.tokens,
            elapsed: cost.elapsed,
            drafts: (cost.drafts.rounds > 0).then_some(cost.drafts),
        });
    }

    fn warn(&mut self, message: String) {
        tracing::warn!("ACE-Music: {message}");
        self.warnings.push(message);
    }

    fn encode(&self, text: &str) -> Result<Vec<i32>, StageError> {
        self.codec.encode(text).map_err(StageError::Generation)
    }

    fn text(&self, tokens: &[i32]) -> Result<String, StageError> {
        self.codec.decode(tokens).map_err(StageError::Generation)
    }

    /// The plan stage's prompt. A request whose own text fills the context is
    /// refused here, before the model runs.
    fn plan_prompt(&self, chat: &str) -> Result<Vec<i32>, StageError> {
        let (request, context) = (self.request, self.model.context());
        let prompt = self.encode(chat)?;
        if prompt.len() >= context {
            let longer = request.lyrics.len() > request.caption.len();
            return Err(StageError::request(
                if longer { "lyrics" } else { "caption" },
                format!(
                    "the prompt takes {} tokens and the model has {context}",
                    prompt.len()
                ),
            ));
        }
        if let Some(score) = &request.score {
            let taken = self.encode(&format!("{chat}{}", given_score(score)))?.len();
            if taken + PLAN_LIMIT >= context {
                return Err(StageError::request(
                    "score",
                    format!(
                        "the prompt takes {taken} tokens with it; with up to {PLAN_LIMIT} for the \
                         plan, the model's {context} leave no room for music"
                    ),
                ));
            }
        }
        Ok(prompt)
    }

    /// A plan that closes, parses and holds every given value.
    fn plan(&mut self, prompt: &[i32]) -> Result<Plan, StageError> {
        let mut cost = Cost::default();
        let mut attempt = 0;
        loop {
            let offset = attempt * PLAN_SEED_STRIDE;
            let seed = self.request.seed.wrapping_add(offset);
            let reason = match self.plan_attempt(prompt, seed, &mut cost)? {
                Ok(plan) => {
                    self.report(SongStage::Plan, StageEnd::Marker, cost);
                    return Ok(plan);
                }
                Err(reason) => reason,
            };
            attempt += 1;
            if attempt == PLAN_ATTEMPTS {
                return Err(StageError::Generation(format!(
                    "no usable plan in {PLAN_ATTEMPTS} attempts, the last one because {reason}"
                )));
            }
            self.warn(format!(
                "plan attempt {attempt} was not usable and is repeated: {reason}"
            ));
        }
    }

    /// One plan, or why it cannot be used. The outer error ends the run.
    fn plan_attempt(
        &mut self,
        prompt: &[i32],
        seed: u64,
        cost: &mut Cost,
    ) -> Result<Result<Plan, String>, StageError> {
        let request = self.request;
        // The tempo is the plan's first field, so it can be written up front.
        let mut tokens = match request.given.first() {
            Some((PlanField::Bpm, bpm)) => self.encode(&plan::opening(bpm))?,
            _ => Vec::new(),
        };
        for _ in 0..GIVEN_PASSES {
            let end = self.decode(SongStage::Plan, prompt, &mut tokens, seed, cost)?;
            let text = self.text(&tokens)?;
            let Some(closed) = plan::closed(&text) else {
                return Ok(Err(match end {
                    StageEnd::Length => "it reached its length limit unclosed".to_string(),
                    _ => "the model ended it unclosed".to_string(),
                }));
            };
            match plan::given_prefix(closed, &request.given) {
                Some(prefix) => tokens = self.encode(&prefix)?,
                None => return Ok(settle(closed, request.duration)),
            }
        }
        Ok(Err("it does not keep the given values".to_string()))
    }

    /// The music stage's prompt text, and the score it holds.
    fn score(&mut self, chat: &str, plan: &Plan) -> Result<(String, Option<String>), StageError> {
        let plan = &plan.text;
        if let Some(score) = &self.request.score {
            self.stages.push(StageReport {
                stage: SongStage::Score,
                finish: FinishReason::Given,
                tokens: 0,
                elapsed: Duration::ZERO,
                drafts: None,
            });
            let prefix = format!("{chat}{plan}{}", given_score(score));
            return Ok((prefix, Some(format!("{score}\n"))));
        }
        if !self.request.use_abc {
            return Ok((format!("{chat}{plan}\n\n"), None));
        }
        let prompt = self.encode(&format!("{chat}{plan}{SCORE_OPEN}"))?;
        let (mut tokens, mut cost) = (Vec::new(), Cost::default());
        let seed = self.request.seed;
        let end = self.decode(SongStage::Score, &prompt, &mut tokens, seed, &mut cost)?;
        self.report(SongStage::Score, end, cost);
        let text = self.text(&tokens)?;
        let written = match text.find(SCORE_CLOSE) {
            Some(at) => text[..at].to_string(),
            None => {
                let Some(bars) = complete_bars(&text) else {
                    self.warn(
                        "the score has no complete bar; the song continues without one".to_string(),
                    );
                    let chat = self.request.user.chat(false);
                    return Ok((format!("{chat}{plan}\n\n"), None));
                };
                let bars = format!("{bars}\n");
                self.warn("the score was not closed; its complete bars were kept".to_string());
                bars
            }
        };
        let prefix = format!("{chat}{plan}{SCORE_OPEN}{written}{SCORE_CLOSE}\n\n");
        Ok((prefix, Some(written)))
    }

    fn music(&mut self, prefix: &str) -> Result<Vec<u32>, StageError> {
        let prompt = self.encode(prefix)?;
        let (mut tokens, mut cost) = (Vec::new(), Cost::default());
        let seed = self.request.seed.wrapping_add(1);
        let end = self.decode(SongStage::Music, &prompt, &mut tokens, seed, &mut cost)?;
        self.report(SongStage::Music, end, cost);
        if tokens.is_empty() {
            return Err(StageError::Generation(match end {
                StageEnd::Length => format!(
                    "the plan and the score take {} tokens and leave no room for music",
                    prompt.len()
                ),
                _ => "the model wrote no music".to_string(),
            }));
        }
        music_codes(&tokens, self.ids.first_music).map_err(StageError::Generation)
    }
}

/// What a supplied score, which ends with a bar, adds to the music prompt.
fn given_score(score: &str) -> String {
    format!("{SCORE_OPEN}{score}\n{SCORE_CLOSE}\n\n")
}

/// Parse a closed plan and settle its duration: the requested one, or the
/// model's within 30 to 600 seconds, written back when that changed it.
fn settle(text: &str, requested: Option<f64>) -> Result<Plan, String> {
    let plan = Plan::parse(text)?;
    if let Some(requested) = requested {
        // The plan holds the request's first 15 digits. Another value here is
        // a second duration field the model added.
        if general_15(requested).parse() != Ok(plan.duration_seconds) {
            return Err("it names a second duration".to_string());
        }
        return Ok(plan);
    }
    let duration = plan
        .duration_seconds
        .clamp(MIN_PLANNED_SECONDS, MAX_DURATION_SECONDS);
    if duration == plan.duration_seconds {
        return Ok(plan);
    }
    Plan::parse(&plan::replace_duration(text, &general_15(duration))?)
}
