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

//! Re-encoding a row whose decode reaches its model's RoPE table threshold
//! (#4381), one prefill chunk per tick.
//!
//! The rule and its reason are in `mlxcel_core::engine::rope_reencode`. Here a
//! row that holds exactly `threshold` positions leaves the decode batch, gets
//! its KV state emptied and its tokens prefilled again under the second table,
//! and rejoins the batch in the tick its last chunk runs. The other rows
//! decode in every tick meanwhile, so they wait for a chunk at a time, as they
//! do for a new request's chunked prefill. Rows that reach the threshold
//! together take turns.
//!
//! The lookahead pipeline never appends past the threshold for such a row
//! ([`BatchScheduler::rope_reencode_blocks_lookahead`]) and a prompt-lookup
//! block never reaches across it (`ContextBound::rope_threshold`), so the row
//! arrives here with every position committed.

use std::ops::Range;

use mlxcel_core::cache::SequenceId;
use mlxcel_core::engine::{PrefillStep, piece_input};
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::prefill_plan::{PrefillCaps, PrefillInput, PrefillPlan};
use mlxcel_core::{MlxArray, UniquePtr};

use super::planned_prefill::{PieceFailure, prefill_piece_failure, tail_merge_backend};
use super::{BatchScheduler, should_align_prefill};
use crate::multimodal::vlm_runtime::prepared_embedding_refs;

/// Where one row's re-encode stands. A row that never reached the threshold
/// has no entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum RopeReencode {
    /// `live` are the positions to write again; the first `fed` are written.
    Running { live: Range<usize>, fed: usize },
    /// Every position the row holds was written with the second table.
    Done,
}

impl BatchScheduler {
    /// Whether `id` may not take a pipelined append: its next one is due a
    /// re-encode first.
    pub(super) fn rope_reencode_blocks_lookahead(&self, id: SequenceId) -> bool {
        self.engine.rope_reencode_due(id).is_some()
            && self.rope_reencodes.get(&id) != Some(&RopeReencode::Done)
    }

    /// Whether the KV state of a finished row that holds `held` positions
    /// mixes two RoPE tables, or disagrees with the table `held` selects, so
    /// that it must not enter the prompt cache.
    pub(super) fn rope_tables_mixed(&self, id: SequenceId, prompt_len: usize, held: usize) -> bool {
        match self.rope_reencodes.get(&id) {
            Some(RopeReencode::Running { .. }) => true,
            Some(RopeReencode::Done) => self
                .engine
                .model()
                .rope_table_threshold()
                .is_some_and(|threshold| held <= threshold),
            None => self.rope_regime_for(prompt_len) != self.rope_regime_for(held),
        }
    }

    /// Pool blocks the running re-encodes still have to write. They were
    /// released when the re-encode began and are owed to it, like the parked
    /// chunked prefill's (`chunked_prefill_reserved_blocks`).
    pub(super) fn rope_reencode_reserved_blocks(&self) -> mlxcel_core::cache::PagedBlockNeed {
        self.rope_reencodes
            .iter()
            .map(|(&id, state)| match state {
                RopeReencode::Running { live, fed } => self
                    .engine
                    .pool()
                    .paged_need_to_append(id, live.len() - fed),
                RopeReencode::Done => Default::default(),
            })
            .sum()
    }

    /// Start or continue the re-encodes due among `seq_ids` and return the
    /// rows that decode this tick, or `None` when no row is at the threshold
    /// (every tick of a model with one RoPE table).
    pub(super) fn advance_rope_reencodes(
        &mut self,
        seq_ids: &[SequenceId],
    ) -> Option<Vec<SequenceId>> {
        self.engine.model().rope_table_threshold()?;
        let due: Vec<SequenceId> = seq_ids
            .iter()
            .copied()
            .filter(|&id| self.rope_reencode_pending(id))
            .collect();
        let &id = due.first()?;
        let others_decoding = due.len() < seq_ids.len();
        let done = match self.run_rope_reencode_piece(id, others_decoding) {
            Ok(done) => done,
            Err(PieceFailure::Abort(msg)) => {
                self.fail_sequence_with_message(id, &msg);
                false
            }
            Err(PieceFailure::EvalFailed(msg)) => {
                self.fail_sequence_with_message(id, &msg);
                self.eval_failures_exhausted();
                false
            }
        };
        // Reserving blocks for the chunk may have preempted a row.
        Some(
            seq_ids
                .iter()
                .copied()
                .filter(|&row| (done && row == id) || !due.contains(&row))
                .filter(|&row| self.active_batch.get(row).is_some())
                .collect(),
        )
    }

    /// Whether `id` must run a re-encode piece before it decodes again. A
    /// stored lookahead over the row holds an uncommitted position, so the
    /// threshold count is not the committed one until it is unwound.
    fn rope_reencode_pending(&self, id: SequenceId) -> bool {
        let live = self
            .active_batch
            .get(id)
            .is_some_and(|seq| !seq.state.is_finished());
        live && match self.rope_reencodes.get(&id) {
            Some(RopeReencode::Running { .. }) => true,
            Some(RopeReencode::Done) => false,
            None => {
                self.engine.rope_reencode_due(id).is_some()
                    && !self
                        .decode_lookahead
                        .as_ref()
                        .is_some_and(|la| la.ids.contains(&id))
            }
        }
    }

    /// Run the next piece of `id`'s re-encode, beginning it first when it is
    /// only due. Returns whether that was the last piece.
    fn run_rope_reencode_piece(
        &mut self,
        id: SequenceId,
        others_decoding: bool,
    ) -> Result<bool, PieceFailure> {
        let missing = || PieceFailure::Abort("Cache not found for sequence during prefill".into());
        let (live, fed) = match self.rope_reencodes.get(&id) {
            Some(RopeReencode::Running { live, fed }) => (live.clone(), *fed),
            _ => {
                let live = self.engine.rope_reencode_due(id).ok_or_else(missing)?;
                self.engine
                    .begin_rope_reencode(id, &live)
                    .map_err(|err| PieceFailure::Abort(err.to_string()))?;
                self.sync_sequence_storage(id);
                tracing::debug!(
                    seq_id = %id,
                    positions = live.len(),
                    "RoPE table threshold reached: re-encoding the sequence"
                );
                let state = RopeReencode::Running {
                    live: live.clone(),
                    fed: 0,
                };
                self.rope_reencodes.insert(id, state);
                (live, 0)
            }
        };
        let lora = self
            .active_batch
            .get(id)
            .ok_or_else(missing)?
            .lora_scales
            .clone();
        self.ensure_lora_applied(lora.as_ref());

        let (tokens, embeddings) = self.rope_reencode_input(id, &live)?;
        let input_kind = if embeddings.is_some() {
            PrefillInput::Embeddings {
                executor_pads: false,
            }
        } else {
            PrefillInput::Tokens
        };
        let caps = PrefillCaps::for_model(self.engine.model(), should_align_prefill())
            .with_input(input_kind);
        let rest = &tokens[fed..];
        let chunk = self.prefill_chunk_policy.planned_chunk_for_span(
            others_decoding,
            rest.len(),
            tail_merge_backend(),
        );
        let plan = PrefillPlan::new(rest.len(), chunk, caps);
        let piece = plan.pieces().first().ok_or_else(missing)?.clone();
        if !self.reserve_prefill_chunk_blocks(id, piece.padded_len) {
            let total = self.engine.pool().paged_block_budget().unwrap_or_default();
            return Err(PieceFailure::Abort(format!(
                "KV cache budget exhausted: no free blocks in the {total}-block KV cache budget to re-encode the sequence at its RoPE table threshold"
            )));
        }
        let (input, pad_mask) = piece_input(&plan, &piece, &rest[piece.range.clone()], fed as i32);
        // The position after the last re-encoded one is what brought the
        // second table in, so the span is one longer than the state.
        let _span = mlxcel_core::prefill_span::announce(live.end as i32 + 1);
        let outcome = self
            .engine
            .prefill(&PrefillStep {
                seq_id: id,
                input: &input,
                embeddings: embeddings.as_deref(),
                mask: pad_mask.as_deref(),
                last_pos: piece.last_real_pos(),
                trim_excess: piece.trim_after().unwrap_or(0) as i32,
                eval: true,
            })
            .map_err(prefill_piece_failure)?;
        self.record_eval_outcome(outcome.eval)
            .map_err(PieceFailure::EvalFailed)?;
        outcome.trim.map_err(PieceFailure::Abort)?;
        self.sync_sequence_storage(id);
        mlxcel_core::memory::clear_cache_between_steps();

        let fed = fed + piece.len();
        let done = fed == live.len();
        let state = if done {
            tracing::debug!(seq_id = %id, positions = live.len(), "RoPE re-encode finished");
            RopeReencode::Done
        } else {
            RopeReencode::Running { live, fed }
        };
        self.rope_reencodes.insert(id, state);
        Ok(done)
    }

    /// The tokens at `live`, and their embeddings for a multimodal row (whose
    /// single piece takes all of them). After a context shift the window is
    /// the kept prefix followed by the most recent tokens
    /// (`enforce_max_kv_size_for`), which become consecutive positions here.
    #[allow(clippy::type_complexity)]
    fn rope_reencode_input(
        &self,
        id: SequenceId,
        live: &Range<usize>,
    ) -> Result<(Vec<i32>, Option<UniquePtr<MlxArray>>), PieceFailure> {
        let seq = self.active_batch.get(id).ok_or_else(|| {
            PieceFailure::Abort("Cache not found for sequence during prefill".into())
        })?;
        let mismatch = || {
            PieceFailure::Abort(
                "the sequence's tokens do not match its KV state at the RoPE table threshold"
                    .to_string(),
            )
        };
        let keep = self.context_shift_keep(seq.retention).min(live.len());
        let window: Vec<i32> = if live.start == 0 {
            Vec::new()
        } else {
            (0..keep)
                .chain(live.start + keep..live.end)
                .map(|position| position as i32)
                .collect()
        };
        let mut tokens = seq.prompt_tokens.clone();
        let mut embeddings = None;
        if let Some(prepared) = seq.vlm_embeddings.as_ref() {
            let (prompt, mask) = prepared_embedding_refs(prepared)
                .map_err(|err| PieceFailure::Abort(err.to_string()))?;
            if mask.is_some() {
                return Err(PieceFailure::Abort(
                    "a multimodal prompt with its own attention mask cannot be re-encoded at the RoPE table threshold".into(),
                ));
            }
            // The embedding count is the prompt's KV length.
            let prompt_len = mlxcel_core::array_shape(prompt)[1] as usize;
            tokens.resize(prompt_len, 0);
            let generated = live
                .end
                .checked_sub(prompt_len)
                .and_then(|n| seq.generated_tokens.get(..n))
                .ok_or_else(mismatch)?;
            tokens.extend_from_slice(generated);
            let all = self
                .engine
                .model()
                .extend_prompt_embeddings(Some(id), prompt, generated)
                .ok_or_else(mismatch)?;
            embeddings = Some(if window.is_empty() {
                all
            } else {
                let index = mlxcel_core::from_slice_i32(&window, &[window.len() as i32]);
                mlxcel_core::take(&all, &index, 1)
            });
        } else {
            let generated = live
                .end
                .checked_sub(tokens.len())
                .and_then(|n| seq.generated_tokens.get(..n))
                .ok_or_else(mismatch)?;
            tokens.extend_from_slice(generated);
        }
        if !window.is_empty() {
            tokens = window.iter().map(|&p| tokens[p as usize]).collect();
        }
        Ok((tokens, embeddings))
    }
}
