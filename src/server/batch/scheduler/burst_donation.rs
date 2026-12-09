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

//! Prompt-cache donation of a finished speculative burst, keyed by the tokens
//! its state holds (issue #3794).
//!
//! The classic finishes key a donation by [`SequenceInfo::generated_in_state`]
//! (#1754), which encodes the classic decode's rule that the last sampled
//! token is never forwarded unless generation stopped on a merged EOS. A
//! burst's last committed token may or may not have been forwarded, depending
//! on the verify rollback and on the finish reason, so both burst arms read
//! the answer from the state itself: the attention offset of the sequence's
//! pool entry, before the entry is released.

use super::*;
use mlxcel_core::cache::LayerState;

impl BatchScheduler {
    /// The raw attention offset of `seq_id`'s state, read from its pool
    /// entry: the offset of the first attention layer of a scheduler-owned
    /// state (the offset `qwen4_exp`'s snapshot capture checks), the largest
    /// layer offset when no layer holds attention KV, or the largest dense or
    /// paged KV offset. `None` when the pool entry holds no state at all (a
    /// purely model-owned entry). A family that keeps placeholder caches in
    /// the pool while its real state lives elsewhere (`Glm4MoeLite`'s MTP
    /// slot) reads as offset 0 here, and its donation is declined.
    pub(super) fn sequence_state_offset(&self, seq_id: SequenceId) -> Option<i32> {
        let set = self.engine.pool().get(seq_id)?;
        match set.layer_state() {
            Some(layers) => layers
                .iter()
                .find_map(|layer| layer.as_kv().map(|kv| kv.offset))
                .or_else(|| layers.iter().map(LayerState::offset).max()),
            None => set.caches.iter().map(|cache| cache.offset).max(),
        }
    }

    /// [`Self::donate_finished_sequence_cache`] for a finished speculative
    /// burst row, shared by the B=1 and the batched arm.
    ///
    /// The entry is keyed by `prompt ++ generated[..offset - prompt_len]`,
    /// where `offset` is [`Self::sequence_state_offset`]. When the offset does
    /// not describe a prefix of `prompt ++ generated`
    /// ([`SequenceInfo::burst_generated_in_state`] returns `None`), nothing is
    /// stored and the decline is recorded as
    /// [`PromptCacheRejectReason::StateOffsetMismatch`]; see
    /// [`burst_donation_key`] for the one-past-the-tail exception. A pool
    /// entry that holds no state at all keeps the whole-tail key it donated
    /// under before #3794: the scheduler has no offset to correct it with.
    /// The batched arm's adapters own their caches, so its pool entries read
    /// offset 0 (or an adopted prefix below the prompt) and its rows are
    /// declined and counted rather than stored under a key their state does
    /// not back.
    pub(super) fn donate_finished_burst_cache(
        &mut self,
        seq_id: SequenceId,
        prompt_tokens: &[i32],
        generated_tokens: &[i32],
        healthy_finish: bool,
    ) {
        let considered = healthy_finish
            && self.prompt_cache_active()
            && self.prompt_cache_seq_ctx.contains_key(&seq_id)
            && !self.prompt_cache_prompt_end_stored.contains(&seq_id);
        if !considered {
            // Nothing would be stored; the call still clears the
            // per-sequence bookkeeping the donation owns.
            self.donate_finished_sequence_cache(
                seq_id,
                prompt_tokens,
                generated_tokens,
                healthy_finish,
            );
            return;
        }
        let Some(offset) = self.sequence_state_offset(seq_id) else {
            self.donate_finished_sequence_cache(seq_id, prompt_tokens, generated_tokens, true);
            return;
        };
        let snapshot_family = self.engine.model().supports_snapshot_reuse();
        match burst_donation_key(
            offset,
            prompt_tokens.len(),
            generated_tokens,
            snapshot_family,
        ) {
            Some(held) => {
                self.donate_finished_sequence_cache(seq_id, prompt_tokens, held, true);
            }
            None => {
                tracing::debug!(
                    seq_id = %seq_id,
                    offset,
                    prompt_tokens = prompt_tokens.len(),
                    generated_tokens = generated_tokens.len(),
                    "prompt-cache burst donation declined: the state offset is not a prefix of prompt + committed tail"
                );
                self.batch_observability.record_prompt_cache_reject(
                    PromptCacheRejectReason::StateOffsetMismatch,
                    Some(seq_id.as_u64()),
                    prompt_tokens.len() + generated_tokens.len(),
                );
                self.donate_finished_sequence_cache(seq_id, prompt_tokens, &[], false);
            }
        }
    }
}

/// The committed tokens a finished burst's donation is keyed by, given the
/// raw state `offset`, or `None` to decline it (issue #3794).
///
/// - An offset inside `prompt_len..=prompt_len + generated.len()` keys the
///   entry by the prefix the state holds.
/// - An offset exactly one past the committed tail is an EOS drafted and
///   forwarded inside the last verify block (measured on Gemma 4: offset 107
///   for 106 committed tokens). A detached-KV family donates it under the
///   whole tail, because adoption truncates the KV to the matched length; a
///   snapshot carries the whole state, so a snapshot family declines it.
/// - Anything else is declined: a negative offset, one below the prompt, and
///   a state further past the tail, whose rows past the first uncommitted one
///   could hold a rejected draft at a committed position (the #1754 class).
pub(crate) fn burst_donation_key(
    offset: i32,
    prompt_len: usize,
    generated: &[i32],
    snapshot_family: bool,
) -> Option<&[i32]> {
    let offset = usize::try_from(offset).ok()?;
    if let Some(held) = SequenceInfo::burst_generated_in_state(prompt_len, generated, offset) {
        return Some(held);
    }
    let one_past = prompt_len + generated.len() + 1;
    (offset == one_past && !snapshot_family).then_some(generated)
}
