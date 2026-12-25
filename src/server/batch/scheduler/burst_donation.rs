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
    /// The batched arm's adapters own their caches (its `BurstContext` carries
    /// no layer state), so its pool entries read offset 0 (a row with an
    /// adopted prefix never joins a batched window) and its rows are declined
    /// and counted rather than stored under a key their state does not back.
    ///
    /// A chat turn with a history boundary on a snapshot family stores nothing
    /// here (issue #3934), the classic rule of
    /// [`Self::insert_prompt_end_snapshot`] (#3040): the rows past the
    /// boundary were written by the generation-prompt piece and by decode,
    /// which no cold run of the next turn reproduces, yet as the longest
    /// stored prefix an end-of-generation entry beats the boundary snapshot
    /// whenever the next turn's render extends `prompt + reply`, and a #1144
    /// warm-up restoring it re-stores those rows as a `Boundary` entry. The
    /// sequence is recorded in `prompt_cache_prompt_end_stored`, so the
    /// delegation below only clears the bookkeeping. The predicate is the turn
    /// having a boundary, not this burst capturing it
    /// (`burst_boundary_captured`): a regenerated turn captures nothing, yet
    /// its end entry would still be the next turn's longest match. A
    /// request without a boundary stores nothing here either when its burst
    /// captured the prompt end (#4228, #4337: `store_burst_prefill_capture`
    /// records it). Such a request on an MTP target that takes no capture,
    /// detached-KV families and `MLXCEL_PROMPT_CACHE_DECODED_TAIL=1` keep the
    /// end-of-generation entry. A DFlash burst over caches of its own stores
    /// none: its pool entry reads offset 0 and the donation below is declined
    /// (issue #4401). The Qwen4-35B-A3B burst off Metal runs over the pool
    /// entry itself (issue #4421) and follows the rules above, as an MTP burst
    /// on that family does; so does a row such a burst handed to the decode
    /// batch, which `finalize_completed` donates through here.
    ///
    /// `replaced_at` is the first of `generated_tokens` that the thinking budget,
    /// or a `reasoning_end` request, put in place of the model's token, so the
    /// state holds another one there (issue #4453). A snapshot family then stores nothing: a snapshot carries
    /// the whole state. Detached KV is stored under the tokens before the
    /// replaced one, as adoption cuts it to the matched length; without that a
    /// family that stores no entry during its prefill (Gemma 4) would prefill
    /// the whole conversation again after every reply the budget cut.
    pub(super) fn donate_finished_burst_cache(
        &mut self,
        seq_id: SequenceId,
        prompt_tokens: &[i32],
        generated_tokens: &[i32],
        healthy_finish: bool,
        replaced_at: Option<usize>,
    ) {
        let snapshot_family = self.engine.model().supports_snapshot_reuse();
        let healthy_finish = healthy_finish && (replaced_at.is_none() || !snapshot_family);
        if healthy_finish
            && self.prompt_cache_active()
            && self.burst_turn_skips_end_snapshot(seq_id)
        {
            self.log_burst_boundary_gap_once(seq_id, prompt_tokens);
            self.prompt_cache_prompt_end_stored.insert(seq_id);
        }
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
            self.donate_finished_sequence_cache(
                seq_id,
                prompt_tokens,
                generated_tokens,
                replaced_at.is_none(),
            );
            return;
        };
        match burst_donation_key(
            offset,
            prompt_tokens.len(),
            generated_tokens,
            snapshot_family,
        ) {
            Some(held) => {
                let held = &held[..replaced_at.map_or(held.len(), |at| at.min(held.len()))];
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

impl BatchScheduler {
    /// Whether a finished burst's chat turn stores no end-of-generation entry
    /// (issue #3934): a snapshot family, `MLXCEL_PROMPT_CACHE_DECODED_TAIL`
    /// off, and a history boundary in the request's prompt-cache context. The
    /// same predicate [`Self::insert_prompt_end_snapshot`] applies to a
    /// classic finish (#3040).
    fn burst_turn_skips_end_snapshot(&self, seq_id: SequenceId) -> bool {
        self.engine.model().supports_snapshot_reuse()
            && !crate::server::prompt_cache::decoded_tail_snapshot_enabled()
            && self
                .prompt_cache_seq_ctx
                .get(&seq_id)
                .is_some_and(|ctx| ctx.history_prefix_tokens.is_some())
    }

    /// Log at INFO, once per process, that a speculative burst finished a
    /// chat turn without a history-boundary snapshot (issues #3909, #3934).
    ///
    /// The classic prefill stores the state at the chat history boundary
    /// (#1143), and the next chat turn of a snapshot family resumes there. A
    /// burst runs its prefill inside the drafter target. A B=1 MTP burst on a
    /// target whose prefill takes a capture (Mellum, Nemotron-H, Qwen 3.5,
    /// Qwen3.8-Flash-Next), sliced or run to completion (#4337), stores the
    /// boundary snapshot during that prefill (issue #3922) and is recorded in
    /// `burst_boundary_captured`, so it does not log. Neither does a turn
    /// whose adopted prompt-cache prefix already covers the boundary
    /// (`prompt_cache_boundary_adopted`, issue #4401), such as one that
    /// resumed from the #1144 warm-up entry. The B>1 batched burst, a
    /// DFlash burst over caches of its own (every target but Qwen4-35B-A3B
    /// off Metal, issue #4421) and the other drafter targets capture nothing, and the
    /// turn's end-of-generation entry
    /// is not stored either (#3934, the #3040 rule), so the next chat turn
    /// resumes only from a boundary snapshot an earlier request stored, or
    /// prefills cold.
    ///
    /// Called only for a turn [`Self::burst_turn_skips_end_snapshot`] holds,
    /// before the donation removes the turn's prompt-cache context.
    fn log_burst_boundary_gap_once(&self, seq_id: SequenceId, prompt_tokens: &[i32]) {
        use std::sync::atomic::{AtomicBool, Ordering};
        static LOGGED: AtomicBool = AtomicBool::new(false);
        if LOGGED.load(Ordering::Relaxed) {
            return;
        }
        let history = self
            .prompt_cache_seq_ctx
            .get(&seq_id)
            .and_then(|ctx| ctx.history_prefix_tokens.as_deref());
        if burst_misses_history_boundary(
            self.engine.model().supports_snapshot_reuse(),
            self.paged_sliding_family(),
            self.burst_boundary_captured.contains(&seq_id),
            self.prompt_cache_boundary_adopted.contains(&seq_id),
            history,
            prompt_tokens,
        ) && !LOGGED.swap(true, Ordering::Relaxed)
        {
            tracing::info!(
                "prompt-cache: a speculative (--model-draft) chat turn stores no history-boundary \
                 snapshot, and no end-of-generation entry either (its decode-written rows \
                 reproduce no cold run), so the next chat turn resumes from a boundary snapshot an \
                 earlier request stored or prefills cold (logged once per process)"
            );
        }
    }
}

/// Whether a finished burst's chat turn leaves the next turn no snapshot of
/// its own to resume from (issues #3909, #3934): a snapshot family
/// (`snapshot_family`), not a paged sliding family (which anchors on its pool
/// blocks), no boundary snapshot stored by the burst's own prefill
/// (`boundary_captured`, issue #3922), no adopted prompt-cache entry that
/// already covers the boundary (`boundary_adopted`, issue #4401: a turn that
/// resumed from the #1144 next-turn warm-up entry, whose snapshot at this
/// boundary is in the store), and a chat history boundary strictly inside
/// the prompt.
pub(crate) fn burst_misses_history_boundary(
    snapshot_family: bool,
    paged_sliding: bool,
    boundary_captured: bool,
    boundary_adopted: bool,
    history_prefix: Option<&[i32]>,
    prompt_tokens: &[i32],
) -> bool {
    let Some(history) = history_prefix else {
        return false;
    };
    snapshot_family
        && !paged_sliding
        && !boundary_captured
        && !boundary_adopted
        && !history.is_empty()
        && history.len() < prompt_tokens.len()
        && prompt_tokens[..history.len()] == *history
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
