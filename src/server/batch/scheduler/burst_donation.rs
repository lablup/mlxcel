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
    /// Tokens `seq_id`'s state holds, read from its pool entry: the offset of
    /// the first attention layer of a scheduler-owned state (the offset
    /// `qwen4_exp`'s snapshot capture checks), the largest layer offset when
    /// no layer holds attention KV, or the largest dense or paged KV offset.
    /// `None` when the pool holds no such state for the sequence, as for a
    /// family whose state lives in the model.
    pub(super) fn sequence_state_offset(&self, seq_id: SequenceId) -> Option<usize> {
        let set = self.engine.pool().get(seq_id)?;
        let offset = match set.layer_state() {
            Some(layers) => layers
                .iter()
                .find_map(|layer| layer.as_kv().map(|kv| kv.offset))
                .or_else(|| layers.iter().map(LayerState::offset).max())?,
            None => set.caches.iter().map(|cache| cache.offset).max()?,
        };
        usize::try_from(offset).ok()
    }

    /// [`Self::donate_finished_sequence_cache`] for a finished speculative
    /// burst row, shared by the B=1 and the batched arm.
    ///
    /// The entry is keyed by `prompt ++ generated[..offset - prompt_len]`,
    /// where `offset` is [`Self::sequence_state_offset`]. When the offset does
    /// not describe a prefix of `prompt ++ generated`
    /// ([`SequenceInfo::burst_generated_in_state`] returns `None`), nothing is
    /// stored and the decline is recorded as
    /// [`PromptCacheRejectReason::StateOffsetMismatch`], except that a
    /// detached-KV family whose state runs past the committed tail donates
    /// under the whole tail (its KV holds every committed token). A family whose state
    /// the pool does not hold (offset unreadable, as for a model-owned
    /// `Glm4MoeLite` or a target that keeps its own snapshot hooks) keeps the
    /// whole-tail key it donated under before #3794: the scheduler has no
    /// offset to correct it with.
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
        let committed = prompt_tokens.len() + generated_tokens.len();
        match SequenceInfo::burst_generated_in_state(prompt_tokens.len(), generated_tokens, offset)
        {
            Some(held) => {
                self.donate_finished_sequence_cache(seq_id, prompt_tokens, held, true);
            }
            // A KV state past the committed tail holds every committed token
            // followed by positions nobody committed, such as an EOS drafted
            // and forwarded inside the last verify block (measured on Gemma 4:
            // offset 107 for 106 committed tokens). A detached KV entry keyed
            // by the committed tokens is valid, because adoption truncates the
            // KV to the matched length. A snapshot carries the whole state, so
            // a snapshot family still declines it below.
            None if offset > committed && !self.engine.model().supports_snapshot_reuse() => {
                self.donate_finished_sequence_cache(seq_id, prompt_tokens, generated_tokens, true);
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
