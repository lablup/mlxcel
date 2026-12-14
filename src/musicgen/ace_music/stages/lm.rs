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

//! The looped language model behind [`StageModel`]: one sequence, and an
//! output head per stage that scores only what the stage may emit.

use std::ops::Range;
use std::path::Path;

use mlxcel_core::cache::LayerState;
use mlxcel_core::drafter::dflash::restricted::RestrictedDraft;
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::vocab_subset::VocabSubsetHead;
use mlxcel_core::{MlxArray, UniquePtr};

use super::SongStage;
use super::draft_options::DraftOptions;
use super::drafter::LmDrafter;
use super::tokens::{MUSIC_CODES, TokenIds};
use crate::models::Qwen35Model;
use crate::models::ace_music_loop::LmShape;
use crate::musicgen::stage_decode::{Draw, StageModel, StageSampling, Step};
use crate::musicgen::stage_draft::{DraftCounts, RoundSampling};

/// Tokens between two releases of MLX's buffer cache.
const CACHE_RELEASE_INTERVAL: usize = 256;

pub(super) struct StageLm {
    model: Qwen35Model,
    heads: Heads,
    state: Vec<LayerState>,
    /// The final-norm hidden state of the newest token, `[1, 1, width]`.
    hidden: Option<UniquePtr<MlxArray>>,
    fed: usize,
    context: usize,
    /// Rows of the embedding table.
    rows: i32,
    drafter: Option<LmDrafter>,
    /// The stage of the sequence held, as [`StageModel::enter`] said.
    stage: Option<SongStage>,
    counts: DraftCounts,
}

struct Heads {
    plan: VocabSubsetHead,
    score: VocabSubsetHead,
    music: VocabSubsetHead,
}

impl Heads {
    fn of(&self, stage: SongStage) -> &VocabSubsetHead {
        match stage {
            SongStage::Plan => &self.plan,
            SongStage::Score => &self.score,
            SongStage::Music => &self.music,
        }
    }
}

/// The tokens `stage` may emit, ascending.
pub(super) fn vocabulary(stage: SongStage, ids: &TokenIds) -> Vec<Range<i32>> {
    let (stops, tokens) = match stage {
        // Everything but the music tokens.
        SongStage::Plan => (&[][..], 0..ids.first_music),
        // No special token, so nothing but the marker ends a score.
        SongStage::Score => (&[][..], 0..ids.end_of_text),
        SongStage::Music => (
            &ids.stops[..],
            ids.first_music..ids.first_music + MUSIC_CODES,
        ),
    };
    let stops = stops.iter().map(|&id| id..id + 1);
    stops.chain([tokens]).collect()
}

impl StageLm {
    pub(super) fn load(dir: &Path, depth: Option<usize>, ids: &TokenIds) -> Result<Self, String> {
        let (model, _) = crate::models::ace_music_loop::load(dir, depth)?;
        let context = model
            .position_limit()
            .ok_or("the loop has no position limit")?;
        let table = model.tied_head_table()?;
        let rows = mlxcel_core::array_shape(table.weight())
            .first()
            .copied()
            .unwrap_or(0);
        let head = |stage| VocabSubsetHead::new(table, &vocabulary(stage, ids));
        let heads = Heads {
            plan: head(SongStage::Plan)?,
            score: head(SongStage::Score)?,
            music: head(SongStage::Music)?,
        };
        Ok(Self {
            model,
            heads,
            state: Vec::new(),
            hidden: None,
            fed: 0,
            context,
            rows,
            drafter: None,
            stage: None,
            counts: DraftCounts::default(),
        })
    }

    /// Load the drafter in `dir` and draft with it as `options` say.
    pub(super) fn load_drafter(
        &mut self,
        dir: &Path,
        options: &DraftOptions,
        ids: &TokenIds,
    ) -> Result<(), String> {
        let width = mlxcel_core::array_shape(&self.model.norm.weight);
        let shape = LmShape::new(
            self.model.visit_count(),
            width.first().copied().unwrap_or(0) as usize,
            self.rows as usize,
        );
        let loaded = LmDrafter::load(dir, options, shape, ids);
        // The tensors as stored, of which quantizing leaves gigabytes.
        mlxcel_core::clear_memory_cache();
        let drafter = loaded?;
        self.model.check_taps(drafter.taps())?;
        self.drafter = Some(drafter);
        Ok(())
    }

    /// Give back the sequence's memory, which grows with every token. The
    /// model stays loaded.
    pub(super) fn release(&mut self) {
        self.state = Vec::new();
        self.hidden = None;
        self.stage = None;
        self.counts = DraftCounts::default();
        if let Some(drafter) = &mut self.drafter {
            drafter.follower.reset();
        }
        mlxcel_core::clear_memory_cache();
    }

    /// Whether no sequence is held.
    #[cfg(test)]
    pub(super) fn is_released(&self) -> bool {
        self.state.is_empty() && self.hidden.is_none()
    }

    /// The sequence's drafter, when its stage drafts.
    fn drafting(&self) -> Option<&LmDrafter> {
        let stage = self.stage?;
        self.drafter
            .as_ref()
            .filter(|drafter| drafter.length(stage) > 0)
    }

    /// Count `tokens` more as run, and release MLX's buffer cache now and then.
    fn count_fed(&mut self, tokens: usize) {
        let before = self.fed / CACHE_RELEASE_INTERVAL;
        self.fed += tokens;
        if self.fed / CACHE_RELEASE_INTERVAL > before {
            mlxcel_core::clear_memory_cache();
        }
    }

    fn check_rows(&self, tokens: &[i32]) -> Result<(), String> {
        // MLX does not check a gather, and a request's text can name any token
        // of a tokenizer that has more of them than the table has rows.
        if let Some(token) = tokens.iter().find(|token| !(0..self.rows).contains(*token)) {
            return Err(format!(
                "token {token} is outside the model's table of {} rows",
                self.rows
            ));
        }
        Ok(())
    }

    /// Run `tokens` and keep the last one's hidden state.
    fn run(&mut self, tokens: &[i32]) -> Result<(), String> {
        self.check_rows(tokens)?;
        let input = mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32]);
        let last = tokens.len().checked_sub(1);
        self.hidden = None;
        let hidden = self
            .model
            .forward_layer_state_hidden(&input, &mut self.state, last)?;
        self.hidden = Some(hidden);
        Ok(())
    }

    /// [`Self::run`] for a piece of a drafted stage's prompt, evaluated.
    fn run_followed(&mut self, tokens: &[i32]) -> Result<(), String> {
        self.check_rows(tokens)?;
        let drafter = self.drafter.as_mut().ok_or("no drafter is loaded")?;
        let input = mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32]);
        let last = tokens.len().checked_sub(1);
        self.hidden = None;
        let (hidden, taps) = self.model.forward_layer_state_captured(
            &input,
            &mut self.state,
            last,
            drafter.taps(),
        )?;
        let context = drafter.follower.follow(&taps, tokens.len());
        for array in [&*hidden, context] {
            mlxcel_core::try_eval(array).map_err(|error| error.to_string())?;
        }
        self.hidden = Some(hidden);
        Ok(())
    }

    /// One drafted round: up to `count + 1` tokens after `anchor`, the newest
    /// one.
    fn round(
        &mut self,
        anchor: i32,
        count: usize,
        step: &Step<'_, SongStage>,
    ) -> Result<Vec<i32>, String> {
        self.check_rows(&[anchor])?;
        let history = self.positions(step.vocabulary, step.sampling, step.history);
        let round = RoundSampling {
            sampling: step.sampling,
            history: &history,
            draw: step.draw,
        };
        let drafter = self.drafter.as_mut().ok_or("no drafter is loaded")?;
        // Both hold the prompt and the history, less the newest token.
        let run = self.state.iter().map(LayerState::offset).max();
        if run != i32::try_from(drafter.follower.followed()).ok() {
            return Err("the drafter lost track of the sequence".to_string());
        }
        let draft = drafter.propose(step.vocabulary, anchor, count, &round)?;
        self.verify(anchor, &draft, step.vocabulary, &round)
    }

    /// Run `anchor` and the proposals after it as one block, take the stage's
    /// own draws up to the first that differs from its proposal, and take the
    /// model back to them. The last token returned has not been run.
    fn verify(
        &mut self,
        anchor: i32,
        draft: &RestrictedDraft,
        stage: SongStage,
        round: &RoundSampling<'_>,
    ) -> Result<Vec<i32>, String> {
        self.hidden = None;
        let drafter = self.drafter.as_mut().ok_or("no drafter is loaded")?;
        let anchor = mlxcel_core::from_slice_i32(&[anchor], &[1, 1]);
        let input = mlxcel_core::concatenate_many(&[&anchor, &draft.tokens], 1);
        let block = self
            .model
            .verify_layer_state(&input, &mut self.state, drafter.taps())?;
        let head = self.heads.of(stage);
        let draws = round.draw_block(&head.scores(&block.hidden), draft);
        let taken = draws.settle(draft)?;

        // The anchor and the accepted proposals stay; the last draw is new.
        self.model
            .rollback_layer_state(&mut self.state, &block, taken.len())?;
        drafter.follower.follow(&block.taps, taken.len());
        let tokens = taken
            .iter()
            .map(|&position| usize::try_from(position).ok().and_then(|at| head.token(at)))
            .collect::<Option<Vec<i32>>>()
            .ok_or("drew a position outside the stage's vocabulary")?;
        self.counts += DraftCounts {
            rounds: 1,
            drafted: mlxcel_core::array_shape(&draft.tokens)[1] as usize,
            accepted: tokens.len() - 1,
        };
        self.count_fed(tokens.len());
        Ok(tokens)
    }

    /// The scores of the newest token, `[1, size]`, over `stage`'s tokens.
    fn scores(&self, stage: SongStage) -> Result<UniquePtr<MlxArray>, String> {
        let hidden = self.hidden.as_ref().ok_or("no token was run yet")?;
        let head = self.head(stage);
        let scores = head.scores(hidden);
        Ok(mlxcel_core::reshape(&scores, &[1, head.len() as i32]))
    }

    fn head(&self, stage: SongStage) -> &VocabSubsetHead {
        self.heads.of(stage)
    }

    /// `sampling`'s distribution over every token of `stage`, for the parity
    /// test against the reference.
    #[cfg(test)]
    pub(super) fn distribution(
        &self,
        stage: SongStage,
        sampling: &StageSampling,
        history: &[i32],
    ) -> UniquePtr<MlxArray> {
        let history = self.positions(stage, sampling, history);
        sampling.distribution(&self.scores(stage).expect("scores"), &[&history])
    }

    #[cfg(test)]
    pub(super) fn stage_scores(&self, stage: SongStage) -> UniquePtr<MlxArray> {
        self.scores(stage).expect("scores")
    }

    #[cfg(test)]
    pub(super) fn token(&self, stage: SongStage, index: usize) -> Option<i32> {
        self.head(stage).token(index)
    }

    /// The window's tokens as positions in `stage`'s scores.
    fn positions(&self, stage: SongStage, sampling: &StageSampling, history: &[i32]) -> Vec<i32> {
        let head = self.head(stage);
        history[history.len().saturating_sub(sampling.window)..]
            .iter()
            // A token outside the subset cannot be drawn, so needs no penalty.
            // Its place in the window stays taken.
            .map(|&token| head.index_of(token).map_or(-1, |index| index as i32))
            .collect()
    }
}

impl StageModel for StageLm {
    type Vocabulary = SongStage;

    fn context(&self) -> usize {
        self.context
    }

    fn start<E: From<String>>(
        &mut self,
        prompt: &[i32],
        mut before_evaluation: impl FnMut() -> Result<(), E>,
    ) -> Result<(), E> {
        self.state = self
            .model
            .make_layer_state()
            .ok_or_else(|| "the model keeps no layer state".to_string())?;
        self.fed = 0;
        self.counts = DraftCounts::default();
        let drafting = self.drafting().is_some();
        if let Some(drafter) = &mut self.drafter {
            drafter.follower.reset();
        }
        let chunk = match mlxcel_core::prefill_plan::prefill_chunk_len() {
            0 => prompt.len().max(1),
            chunk => chunk,
        };
        for tokens in prompt.chunks(chunk) {
            before_evaluation()?;
            if drafting {
                self.run_followed(tokens)?;
                continue;
            }
            self.run(tokens)?;
            if let Some(hidden) = &self.hidden {
                mlxcel_core::try_eval(hidden).map_err(|error| error.to_string())?;
            }
        }
        mlxcel_core::clear_memory_cache();
        Ok(())
    }

    fn feed(&mut self, token: i32) -> Result<(), String> {
        self.count_fed(1);
        self.run(&[token])
    }

    fn sample(
        &mut self,
        stage: SongStage,
        sampling: &StageSampling,
        history: &[i32],
        draw: Draw,
    ) -> Result<i32, String> {
        let scores = self.scores(stage)?;
        let history = self.positions(stage, sampling, history);
        let index = sampling.draw(&scores, &history, draw)?;
        self.head(stage)
            .token(index)
            .ok_or_else(|| format!("drew position {index} outside the stage's vocabulary"))
    }

    fn enter(&mut self, stage: SongStage) {
        self.stage = Some(stage);
    }

    /// One token after the prompt and when only one more fits, else a drafted
    /// round where the stage drafts.
    fn advance(&mut self, step: Step<'_, SongStage>) -> Result<Vec<i32>, String> {
        if let Some(anchor) = step.unfed {
            let length = self
                .drafting()
                .map_or(0, |drafter| drafter.length(step.vocabulary));
            let count = length.min(step.most - 1);
            if count > 0 {
                return self.round(anchor, count, &step);
            }
            self.feed(anchor)?;
        }
        let token = self.sample(step.vocabulary, step.sampling, step.history, step.draw)?;
        Ok(vec![token])
    }

    fn take_counts(&mut self) -> DraftCounts {
        std::mem::take(&mut self.counts)
    }
}

#[cfg(test)]
#[path = "lm_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "drafted_tests.rs"]
mod drafted_tests;

#[cfg(test)]
#[path = "drafted_real_tests.rs"]
mod drafted_real_tests;
