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

//! Speculative decoding of one stage: a DSpark drafter proposes the next
//! tokens, and the stage's own draws decide.
//!
//! Every position of a verified block draws with the noise its position has in
//! plain decoding ([`Draw`]), from the target's distribution after the drafts
//! before it. The stage takes those draws up to and including the first that
//! differs from its draft. So what it writes never depends on the drafts: they
//! only decide how many tokens one round yields, and the text has the plain
//! text's distribution. Where a verified block computes the very logits of
//! single steps it is the plain text. A block of a large quantized model
//! rounds differently, as another prefill chunk does, so there a draw near a
//! tie can fall the other way and the text goes on from that token.
//!
//! Nothing here knows a target model or a stage. The caller runs the block and
//! rolls it back.
//!
//! Derived from `sampled_round.py` in ACE-Music's `acemusic/backend/mlx/`
//! (Apache License 2.0), which verifies by accepting with probability `p / q`
//! and drawing again from the residual. See `NOTICE`.
//!
//! Used by: ACE-Music song stages

use std::ops::AddAssign;

use mlxcel_core::cache::KVCache;
use mlxcel_core::concatenate_many;
use mlxcel_core::drafter::dflash::DFlashDraftModel;
use mlxcel_core::drafter::dflash::restricted::{RestrictedDraft, RestrictedHead};
use mlxcel_core::{MlxArray, UniquePtr, dtype};

use super::stage_decode::{Draw, Pick, StageSampling, check_probability};

/// How a drafter picks each proposal from its own scores.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DraftRule {
    /// The best-scored token.
    Greedy,
    /// The token the stage would draw there if the drafter's scores were the
    /// target's: same penalty, truncation and noise. Where the two
    /// distributions agree, so do the two draws.
    Coupled,
}

/// What drafting did over some rounds.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DraftCounts {
    /// Verified blocks.
    pub rounds: usize,
    /// Tokens proposed in them.
    pub drafted: usize,
    /// Proposals the stage drew itself.
    pub accepted: usize,
}

impl AddAssign for DraftCounts {
    fn add_assign(&mut self, other: Self) {
        self.rounds += other.rounds;
        self.drafted += other.drafted;
        self.accepted += other.accepted;
    }
}

/// The stage's side of one round: how it samples and what it holds.
pub(crate) struct RoundSampling<'a> {
    pub sampling: &'a StageSampling,
    /// The newest tokens as positions in the scores, at least the sampling's
    /// window of them when the stage holds that many. A negative entry is a
    /// token outside the scores: not penalized, but its place is taken.
    pub history: &'a [i32],
    /// Where the first token after the history draws from.
    pub draw: Draw,
}

impl RoundSampling<'_> {
    /// The probabilities of the token that follows the history and the first
    /// `drafted` proposals, for scores `[1, size]`.
    pub(crate) fn distribution(
        &self,
        scores: &MlxArray,
        drafted: &[&MlxArray],
    ) -> UniquePtr<MlxArray> {
        let window = self.sampling.window;
        let drafted = &drafted[drafted.len().saturating_sub(window)..];
        let held = self.history.len().min(window - drafted.len());
        let held: Vec<i32> = self.history[self.history.len() - held..]
            .iter()
            .copied()
            .filter(|&position| position >= 0)
            .collect();
        let held =
            (!held.is_empty()).then(|| mlxcel_core::from_slice_i32(&held, &[1, held.len() as i32]));
        let parts: Vec<&MlxArray> = held
            .as_deref()
            .into_iter()
            .chain(drafted.iter().copied())
            .collect();
        let window = (!parts.is_empty()).then(|| concatenate_many(&parts, 1));
        self.sampling.distribution_after(scores, window.as_deref())
    }

    pub(crate) fn draw_at(&self, offset: usize) -> Draw {
        Draw {
            position: self.draw.position + offset,
            ..self.draw
        }
    }

    /// Draw one token per row of `scores`, `[1, length, size]`, row `i` after
    /// the first `i` proposals of `draft`. Not evaluated.
    pub(crate) fn draw_block(&self, scores: &MlxArray, draft: &RestrictedDraft) -> BlockDraws {
        let shape = mlxcel_core::array_shape(scores);
        let (length, size) = (shape[1], shape[2]);
        let proposals: Vec<_> = (0..length - 1)
            .map(|at| mlxcel_core::slice(&draft.positions, &[0, at], &[1, at + 1]))
            .collect();
        let proposals: Vec<&MlxArray> = proposals.iter().filter_map(|p| p.as_ref()).collect();
        let picks: Vec<Pick> = (0..length)
            .map(|row| {
                let scores = mlxcel_core::slice(scores, &[0, row, 0], &[1, row + 1, size]);
                let scores = mlxcel_core::reshape(&scores, &[1, size]);
                let at = row as usize;
                Pick::new(
                    &self.distribution(&scores, &proposals[..at]),
                    self.draw_at(at),
                )
            })
            .collect();
        let join = |part: fn(&Pick) -> &UniquePtr<MlxArray>| {
            let parts: Vec<&MlxArray> = picks
                .iter()
                .filter_map(|pick| part(pick).as_ref())
                .collect();
            concatenate_many(&parts, 1)
        };
        BlockDraws {
            positions: join(|pick| &pick.index),
            probabilities: join(|pick| &pick.probability),
        }
    }
}

/// The stage's own draw after each token of a block.
pub(crate) struct BlockDraws {
    positions: UniquePtr<MlxArray>,
    probabilities: UniquePtr<MlxArray>,
}

impl BlockDraws {
    /// Evaluate the round and return the draws the stage takes, as positions:
    /// one more than the proposals it agreed with.
    ///
    /// # Errors
    ///
    /// When MLX fails, or when a taken draw had nothing to draw from.
    pub(crate) fn settle(&self, draft: &RestrictedDraft) -> Result<Vec<i32>, String> {
        // Everything read here in one array of 32-bit words: one wait for the
        // device per round.
        let probabilities = mlxcel_core::view(&self.probabilities, dtype::INT32);
        let round = concatenate_many(&[&draft.positions, &self.positions, &probabilities], 1);
        mlxcel_core::try_eval(&round).map_err(|error| error.to_string())?;
        let words = ints(&round)?;
        let count = words.len() / 3;
        let (proposed, drawn) = words.split_at(count);
        let (drawn, probabilities) = drawn.split_at(count + 1);
        let mut drawn = drawn.to_vec();
        let agreed = proposed
            .iter()
            .zip(&drawn)
            .take_while(|(proposal, draw)| proposal == draw)
            .count();
        drawn.truncate(agreed + 1);
        for &probability in &probabilities[..drawn.len()] {
            check_probability(f32::from_bits(probability as u32))?;
        }
        Ok(drawn)
    }
}

/// The values of an int32 array.
fn ints(array: &MlxArray) -> Result<Vec<i32>, String> {
    let bytes = mlxcel_core::array_evaluated_bytes(array).map_err(|error| error.to_string())?;
    Ok(bytes
        .chunks_exact(4)
        .map(|word| i32::from_ne_bytes([word[0], word[1], word[2], word[3]]))
        .collect())
}

/// A DSpark drafter following one sequence of its target.
pub(crate) struct StageDrafter {
    model: DFlashDraftModel,
    caches: Vec<KVCache>,
    /// Projected target states the drafter has not attended to yet, each
    /// `[1, length, width]`, in order.
    pending: Vec<UniquePtr<MlxArray>>,
    /// Positions the caches and `pending` cover.
    followed: usize,
}

impl StageDrafter {
    /// # Errors
    ///
    /// When `model` is not a complete DSpark drafter whose first row is a
    /// proposal.
    pub(crate) fn new(model: DFlashDraftModel) -> Result<Self, String> {
        if !model.is_dspark() || model.needs_embed_binding() || !model.config.sample_from_anchor {
            return Err(
                "not a DSpark drafter with its own embedding table that drafts from the newest \
                 token"
                    .to_string(),
            );
        }
        Ok(Self {
            model,
            caches: Vec::new(),
            pending: Vec::new(),
            followed: 0,
        })
    }

    /// Forget the sequence. `follow` then starts a new one.
    pub(crate) fn reset(&mut self) {
        self.caches = self.model.make_cache();
        self.pending = Vec::new();
        self.followed = 0;
    }

    /// Positions of the target's sequence the drafter knows.
    pub(crate) fn followed(&self) -> usize {
        self.followed
    }

    /// Append the target's states at the next `length` positions: the first
    /// rows of each tap, `[1, rows, width]`. Returns the projected states for
    /// a caller that evaluates a long prompt piece by piece.
    pub(crate) fn follow(&mut self, taps: &[UniquePtr<MlxArray>], length: usize) -> &MlxArray {
        let kind = mlxcel_core::array_dtype(&self.model.norm.weight);
        let taps: Vec<_> = taps
            .iter()
            .map(|tap| {
                let shape = mlxcel_core::array_shape(tap);
                let rows = mlxcel_core::slice(tap, &[0, 0, 0], &[1, length as i32, shape[2]]);
                mlxcel_core::astype(&rows, kind)
            })
            .collect();
        let taps: Vec<&MlxArray> = taps.iter().filter_map(|tap| tap.as_ref()).collect();
        let context = self.model.project_context(&concatenate_many(&taps, -1));
        self.followed += length;
        self.pending.push(context);
        &self.pending[self.pending.len() - 1]
    }

    /// Propose `count` tokens after `anchor`, the sequence's newest token,
    /// which the target has not run. Not evaluated.
    ///
    /// # Errors
    ///
    /// When the drafter follows no sequence yet.
    pub(crate) fn propose(
        &mut self,
        head: &RestrictedHead,
        anchor: i32,
        count: usize,
        rule: DraftRule,
        round: &RoundSampling<'_>,
    ) -> Result<RestrictedDraft, String> {
        let mut proposed: Vec<UniquePtr<MlxArray>> = Vec::with_capacity(count);
        self.propose_with(head, anchor, count, |step, scores| {
            let position = match rule {
                DraftRule::Greedy => {
                    mlxcel_core::astype(&mlxcel_core::argmax(scores, -1, true), dtype::INT32)
                }
                DraftRule::Coupled => {
                    let before: Vec<&MlxArray> =
                        proposed.iter().filter_map(|p| p.as_ref()).collect();
                    let probs = round.distribution(scores, &before);
                    Pick::new(&probs, round.draw_at(step)).index
                }
            };
            proposed.push(mlxcel_core::copy(&position));
            position
        })
    }

    /// [`Self::propose`] with the choice of each proposal left to `choose`, as
    /// in [`RestrictedHead::chain`].
    pub(crate) fn propose_with(
        &mut self,
        head: &RestrictedHead,
        anchor: i32,
        count: usize,
        choose: impl FnMut(usize, &MlxArray) -> UniquePtr<MlxArray>,
    ) -> Result<RestrictedDraft, String> {
        let markov = self
            .model
            .markov_head()
            .ok_or("the drafter has no Markov head")?;
        let pending: Vec<&MlxArray> = self
            .pending
            .iter()
            .filter_map(|part| part.as_ref())
            .collect();
        if pending.is_empty() || count == 0 {
            return Err("the drafter has nothing to draft from".to_string());
        }
        let context = concatenate_many(&pending, 1);
        let mut inputs = vec![self.model.config.mask_token_id; count];
        inputs[0] = anchor;
        let inputs = mlxcel_core::from_slice_i32(&inputs, &[1, count as i32]);
        let hidden = self.model.hidden(&inputs, &context, &mut self.caches);
        let draft = head.chain(markov, &hidden, anchor, choose);
        self.pending.clear();
        Ok(draft)
    }
}

#[cfg(test)]
#[path = "stage_draft_tests.rs"]
mod tests;
