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

use std::path::Path;

use mlxcel_core::cache::LayerState;
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::vocab_subset::VocabSubsetHead;
use mlxcel_core::{MlxArray, UniquePtr};

use super::SongStage;
use super::tokens::{MUSIC_CODES, TokenIds};
use crate::models::Qwen35Model;
use crate::musicgen::stage_decode::{Draw, StageModel, StageSampling};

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
}

struct Heads {
    plan: VocabSubsetHead,
    score: VocabSubsetHead,
    music: VocabSubsetHead,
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
        let token = |id: i32| id..id + 1;
        let [end_of_text, turn_end] = ids.stops;
        let heads = Heads {
            // Everything but the music tokens.
            plan: VocabSubsetHead::new(table, std::slice::from_ref(&(0..ids.first_music)))?,
            // No special token, so nothing but the marker ends a score.
            score: VocabSubsetHead::new(table, std::slice::from_ref(&(0..ids.end_of_text)))?,
            music: VocabSubsetHead::new(
                table,
                &[
                    token(end_of_text),
                    token(turn_end),
                    ids.first_music..ids.first_music + MUSIC_CODES,
                ],
            )?,
        };
        Ok(Self {
            model,
            heads,
            state: Vec::new(),
            hidden: None,
            fed: 0,
            context,
            rows,
        })
    }

    /// Give back the sequence's memory, which grows with every token. The
    /// model stays loaded.
    pub(super) fn release(&mut self) {
        self.state = Vec::new();
        self.hidden = None;
        mlxcel_core::clear_memory_cache();
    }

    /// Whether no sequence is held.
    #[cfg(test)]
    pub(super) fn is_released(&self) -> bool {
        self.state.is_empty() && self.hidden.is_none()
    }

    /// Run `tokens` and keep the last one's hidden state.
    fn advance(&mut self, tokens: &[i32]) -> Result<(), String> {
        // MLX does not check a gather, and a request's text can name any token
        // of a tokenizer that has more of them than the table has rows.
        if let Some(token) = tokens.iter().find(|token| !(0..self.rows).contains(*token)) {
            return Err(format!(
                "token {token} is outside the model's table of {} rows",
                self.rows
            ));
        }
        let input = mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32]);
        let last = tokens.len().checked_sub(1);
        self.hidden = None;
        let hidden = self
            .model
            .forward_layer_state_hidden(&input, &mut self.state, last)?;
        self.hidden = Some(hidden);
        Ok(())
    }

    /// The scores of the newest token, `[1, size]`, over `stage`'s tokens.
    fn scores(&self, stage: SongStage) -> Result<UniquePtr<MlxArray>, String> {
        let hidden = self.hidden.as_ref().ok_or("no token was run yet")?;
        let head = self.head(stage);
        let scores = head.scores(hidden);
        Ok(mlxcel_core::reshape(&scores, &[1, head.len() as i32]))
    }

    fn head(&self, stage: SongStage) -> &VocabSubsetHead {
        match stage {
            SongStage::Plan => &self.heads.plan,
            SongStage::Score => &self.heads.score,
            SongStage::Music => &self.heads.music,
        }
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
        let chunk = match mlxcel_core::prefill_plan::prefill_chunk_len() {
            0 => prompt.len().max(1),
            chunk => chunk,
        };
        for tokens in prompt.chunks(chunk) {
            before_evaluation()?;
            self.advance(tokens)?;
            if let Some(hidden) = &self.hidden {
                mlxcel_core::try_eval(hidden).map_err(|error| error.to_string())?;
            }
        }
        mlxcel_core::clear_memory_cache();
        Ok(())
    }

    fn feed(&mut self, token: i32) -> Result<(), String> {
        self.fed += 1;
        if self.fed.is_multiple_of(CACHE_RELEASE_INTERVAL) {
            mlxcel_core::clear_memory_cache();
        }
        self.advance(&[token])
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
}

#[cfg(test)]
#[path = "lm_tests.rs"]
mod tests;
