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

//! Token-only speculative decoding inside the batch scheduler: prompt lookup
//! (#2255) and the full-model drafter (#2757).
//!
//! Under [`crate::server::SpeculativeDispatch::PromptLookup`] or
//! [`crate::server::SpeculativeDispatch::FullModel`] each eligible sequence
//! carries a token-only drafter on its [`SequenceInfo`] ([`TokenOnlyRow`]),
//! primed at prefill completion ([`BatchScheduler::prime_prompt_lookup`]): a
//! [`PromptLookupDrafter`] of its own, or a [`DraftModelState`] (its own
//! draft-model KV caches) that pairs with the worker's one loaded draft model
//! (`BatchScheduler::full_model_drafter`) for the duration of each call
//! through [`FullModelDrafter`]. A decode tick asks every gated-in row for a
//! proposal on its committed tokens; a row that proposes runs one
//! [`mlxcel_core::engine::Engine::verify_round`] on its own (the round
//! `mlxcel generate --prompt-lookup` and `--draft-model` run), and every
//! other row takes the regular batched step. There is no run-to-completion
//! burst: at most one verify round per tick per row, so concurrent rows keep
//! getting a token every tick, and B > 1 needs no batched drafter: each row
//! drafts and rolls back on its own caches. An ineligible request
//! (multimodal, structured output, logprobs, a feedback or extended sampler
//! chain, a model whose state a trim cannot roll back) decodes plainly, with
//! a `debug` log naming why.
//!
//! ## Lookahead
//!
//! Proposal-free ticks stay on the lookahead pipeline, mirroring the
//! drafter loop's `pipelined_plain_round` at batch level:
//!
//! 1. With a step n in flight ([`DecodeLookahead`]) and before the step n+1
//!    prime, every gated-in row is asked for a proposal on its committed
//!    tokens.
//! 2. If none proposes, the tick pipelines exactly as without the flag.
//! 3. If any proposes, no prime is submitted: step n is read and committed,
//!    every asked proposal is retracted ([`Drafter::retract_draft`], no
//!    forward followed it), and the next tick runs synchronously, where the
//!    proposing rows verify from their newly committed token and the rest
//!    take the synchronous batched step.
//! 4. A prime after a synchronous tick is submitted only when no row
//!    proposed on that tick and every gated-in row's drafter reports
//!    [`Drafter::pipelines_plain_rounds`].
//!
//! ## Invariants
//!
//! - **I1, synchronous state.** With no lookahead stored, every decoding
//!   row's state holds its prompt and every emitted token but the last. A
//!   verify round appends `k + 1` positions and, before it returns, commits
//!   the accepted `a` proposals plus the current token (`a` on an EOS) and
//!   unwinds the other `k - a`; a round that fails at a position unwinds all
//!   `k + 1` and the row finishes with `FinishReason::Error` (#822).
//!   A stop token inside the accepted block ends the row there: it is not
//!   stored, nothing after it is committed, and the KV holds the prompt and
//!   every stored token.
//! - **I2, one append in flight.** While `decode_lookahead` holds step n,
//!   each of its rows has exactly one uncommitted append (the forward fed by
//!   its last emitted token). Only the steady commit
//!   ([`BatchScheduler::pipelined_steady_decode`],
//!   [`BatchScheduler::commit_lookahead_without_prime`]) commits it, and only
//!   [`BatchScheduler::discard_lookahead`] /
//!   [`BatchScheduler::apply_lookahead_trim`] unwind it. A verify round never
//!   runs while a lookahead is stored: the prompt-lookup tick commits or
//!   unwinds it first.
//! - **I3, no prime past a proposal.** A step n+1 prime is submitted only
//!   after every gated-in row was asked this tick and none proposed.
//! - **I4, drafter context.** A drafter's context is the prompt plus
//!   `generated_tokens[..observed]`; plain-step tokens are reported lazily
//!   ([`TokenOnlyDrafter::observe_emitted`]) before the next
//!   [`Drafter::draft_block`], verify-round tokens through
//!   [`Drafter::accept_verified_tokens`]. Every `draft_block` call is followed
//!   by the forward it was asked for (a verify round, or a plain step fed by
//!   the same token) or by a `retract_draft`.
//! - **I5, the verify gate.** A row is asked only when the tick's active
//!   decode batch is at most `--prompt-lookup-max-batch`, no unified KV
//!   budget is set (verify rounds commit several tokens per tick, as the
//!   speculative bursts that also decline it), the row has room for a
//!   proposal under `max_tokens` and under the context-bound stop (a
//!   proposal is capped so the verify forward never appends past the
//!   positions the plain step that ends the row would hold), and the paged
//!   context limit
//!   ([`PROMPT_LOOKUP_PAGED_CONTEXT_LIMIT`]) does not engage. A row that is
//!   not asked calls no `draft_block`, so its governor records no miss, and
//!   it keeps observing committed tokens, so it resumes when the batch
//!   shrinks. With nobody gated in, the tick is the plain tick.
//! - **I5a, full-model catch-up.** A full-model row's draft caches stay empty
//!   until it is first asked, so a row that stays above the gate runs no draft
//!   forward and holds no draft KV. A gated-in row that owes more than a steady
//!   tail ([`DraftModelState::catch_up_ticks`]: its first ask, or its first ask
//!   after a gated stretch) proposes nothing and decodes plainly, and
//!   [`FullModelDrafter::catch_up`] feeds it one chunk, stopping short of the
//!   current token. At most one row per tick, the first in `seq_ids` order
//!   that owes anything, is fed, so one tick does at most one chunk of catch-up
//!   however wide the gate is, and the others wait and decode plainly. The
//!   chunk is the server's prefill chunk for the tick's width
//!   ([`full_model_catch_up_chunk`]). A row whose budget cannot repay the
//!   catch-up ([`catch_up_repays`]) is not asked, and a cancelled row feeds
//!   nothing and leaves through `finalize_completed` (I8). A full-model row is
//!   also not asked once its context passes `--max-kv-size`, which bounds its
//!   draft KV under `--context-shift`: it keeps its stats and decodes plainly.
//! - **I6, membership changes.** Admission, preemption, block reclaim and
//!   completion tear a stored lookahead down through `discard_lookahead`
//!   (one position) exactly as without the flag, before anything else
//!   touches the caches. A request admitted while a lookahead is in flight is
//!   primed at its own prefill completion, after that teardown, and is first
//!   asked on a later tick. Preemption drops the row's drafter; the
//!   re-prefill primes a fresh one.
//! - **I7, errors.** A verify forward that cannot run, or a position that
//!   fails, finishes only that row with an error after unwinding its
//!   appends; a rewind failure finishes it through
//!   `fail_desynchronized_sequence`, as a failed lookahead teardown does. A
//!   lookahead read that throws (#822) unwinds the in-flight append and the
//!   tick decodes synchronously, which fails the affected rows cleanly.
//! - **I8, cancellation.** A cancelled row is not interrupted mid-round; the
//!   round leaves its state consistent (I1) and `finalize_completed` finishes
//!   it after the tick.
//! - **I9, block budget.** The tick's reservation
//!   ([`BatchScheduler::reserve_decode_step_blocks`]) checks room for one
//!   position per row but holds nothing, and a paged write that finds no block
//!   panics. A verify round therefore runs only with room for its whole block
//!   plus one position for every row still to run this tick, so each of those
//!   rows, and the plain step a refused round falls back to, finds its block
//!   (#4456).
//!
//! ## Verify-width warmup
//!
//! The first eligible prefill on a scheduler (normally the server's startup
//! warmup request, before its finish at prefill returns) runs one verify
//! forward at every width a round can use and unwinds each
//! ([`BatchScheduler::warm_up_prompt_lookup_widths`]), as `mlxcel generate
//! --prompt-lookup` does, so first-use kernel costs do not land mid-decode.
//!
//! ## Paged storage
//!
//! A multi-token verify forward cannot take the paged single-token kernel
//! and goes through the pool intercept and gather, which ADR 0001 measured at
//! two to three times contiguous SDPA past 4096 tokens at batch 4. Measured
//! for prompt lookup, it still gains at 4096 tokens and loses at 8192, so a
//! paged sequence stops verifying past [`PROMPT_LOOKUP_PAGED_CONTEXT_LIMIT`]
//! (4608, including tokenization and continuation headroom for the 4096-target
//! workload) and decodes plainly; dense sequences have no limit.

use mlxcel_core::drafter::{Drafter, DrafterKind, TokenOnlyCounts, TokenOnlyDrafter};
use mlxcel_core::engine::EngineError;
use mlxcel_core::speculative::full_model_drafter::{
    DraftModelState, FullModelDrafter, MIN_CATCH_UP_CHUNK,
};
use mlxcel_core::speculative::prompt_lookup_drafter::PromptLookupDrafter;

use super::block_reclaim::{PagedBlockReclaimer, decode_block_need};
use super::*;
use crate::server::model_provider::SpeculativeStats;
use crate::server::speculative_dispatch::TokenOnlyRounds;

/// Context length past which a sequence on paged storage stops running
/// verify rounds and decodes plainly.
///
/// Measured on GB10 (Qwen3-1.7B 4-bit, B=1, 256 tokens;
/// `docs/benchmark_results/versions/v0.8.0.md#server-prompt-lookup-gb10-2026-10-11`): on paged
/// storage the flag-on / flag-off decode ratio for a copy prompt and an open
/// question was 2.69x / 1.27x at 1024 tokens, 2.79x / 1.64x at 2048 and
/// 1.42x / 1.12x at 4096, then 1.15x / 0.62x at 8192, where the gathered
/// multi-token verify forward costs more than the accepted tokens save.
/// Dense storage needs no limit (2.10x / 0.99x at 8192).
///
/// The original 4096-target copy measurement preceded the 4096-total-token
/// cutoff. The #2264 pre-acceptance diagnostic at source `89581b8d` found
/// actual prompts of 4099, 4101 and 4102 tokens and zero proposals in every
/// flag-on request under that cutoff. Reserving the measured 256-token
/// continuation requires 4102 + 256 = 4358 positions; 4352 is insufficient.
/// 4608 is the smallest 512-token boundary covering that measured envelope,
/// while the 8192-token control remains excluded. This is admission evidence,
/// not a claim that every context up to this limit is profitable. See
/// `https://github.com/lablup/mlxcel/blob/2dc8ed47b30dc204d892328098e8cc34ec02ddc1/docs/benchmark_results/data/server-prompt-lookup-break-even-gb10-2026-10-11/context-diagnostic.md`.
pub(crate) const PROMPT_LOOKUP_PAGED_CONTEXT_LIMIT: Option<usize> = Some(4608);

/// A sequence's token-only drafter state, carried on [`SequenceInfo`]
/// across ticks (see the module docs).
#[derive(Debug)]
pub(crate) struct TokenOnlyRow {
    pub(crate) drafter: RowDrafter,
    /// Generated tokens the drafter has been told about (I4).
    pub(crate) observed: usize,
}

/// The per-row half of a token-only drafter: prompt lookup is whole, a
/// full-model row is its caches and pairs with the scheduler's draft model
/// per call ([`with_row_drafter`]).
#[derive(Debug)]
pub(crate) enum RowDrafter {
    PromptLookup(PromptLookupDrafter),
    FullModel(DraftModelState),
}

impl RowDrafter {
    pub(crate) fn kind(&self) -> DrafterKind {
        match self {
            Self::PromptLookup(_) => DrafterKind::PromptLookup,
            Self::FullModel(_) => DrafterKind::FullModel,
        }
    }

    /// The prompt-lookup drafter of a prompt-lookup row.
    #[cfg(test)]
    pub(crate) fn prompt_lookup(&self) -> Option<&PromptLookupDrafter> {
        match self {
            Self::PromptLookup(drafter) => Some(drafter),
            Self::FullModel(_) => None,
        }
    }

    /// The draft-model state of a full-model row.
    #[cfg(test)]
    pub(crate) fn full_model(&self) -> Option<&DraftModelState> {
        match self {
            Self::PromptLookup(_) => None,
            Self::FullModel(state) => Some(state),
        }
    }

    fn counts(&self) -> TokenOnlyCounts {
        match self {
            Self::PromptLookup(drafter) => drafter.counts(),
            Self::FullModel(state) => {
                let stats = state.stats();
                TokenOnlyCounts {
                    rounds: stats.rounds,
                    drafted_rounds: stats.drafted_rounds,
                    proposed_draft_tokens: stats.proposed_draft_tokens,
                    accepted_draft_tokens: stats.accepted_draft_tokens,
                }
            }
        }
    }
}

impl TokenOnlyRow {
    /// The acceptance counters a finished request reports, `None` when no
    /// verify round ran.
    pub(crate) fn speculative_stats(&self) -> Option<SpeculativeStats> {
        let counts = self.drafter.counts();
        SpeculativeStats::from_counts(
            self.drafter.kind(),
            counts.drafted_rounds,
            counts.proposed_draft_tokens,
            counts.accepted_draft_tokens,
        )
    }
}

/// Run `f` on a row's drafter as the round loop sees it: the prompt-lookup
/// drafter itself, or the worker's draft model paired with the row's caches.
/// `None` when the row is a full-model row and no draft model is loaded.
fn with_row_drafter<R>(
    draft_model: Option<&LoadedModel>,
    row: &mut RowDrafter,
    f: impl FnOnce(&mut dyn TokenOnlyDrafter) -> R,
) -> Option<R> {
    match row {
        RowDrafter::PromptLookup(drafter) => Some(f(drafter)),
        RowDrafter::FullModel(state) => {
            let model = draft_model?;
            let mut drafter = FullModelDrafter::new(model, state);
            Some(f(&mut drafter))
        }
    }
}

/// Proposals a row may verify this tick: never past `max_tokens`, since
/// every accepted proposal is emitted and the round emits one target token
/// too, and never past the context-bound stop
/// ([`ContextBound::verify_room`]), so a prompt that ends just under
/// `--max-kv-size` cannot make the verify forward append positions beyond
/// what the plain step that ends the row would hold.
pub(super) fn proposal_budget(
    seq: &SequenceInfo,
    max_draft: usize,
    context: ContextBound,
) -> usize {
    let remaining = seq.max_tokens.saturating_sub(seq.generated_tokens.len());
    let budget = max_draft.min(remaining.saturating_sub(1));
    match context.verify_room(
        seq.prompt_tokens.len(),
        seq.generated_tokens.len(),
        seq.vlm_embeddings.is_some(),
    ) {
        Some(room) => budget.min(room),
        None => budget,
    }
}

/// Tokens fed per catch-up tick (I5a): the server's prefill chunk for the
/// tick's width, so draft catch-up yields to live rows exactly as a target
/// prefill does. A policy of `0` (`MLXCEL_PREFILL_CHUNK=0`, or
/// `--prefill-chunk-size 0`) disables chunking for the target's prefill and for
/// the offline drafter, but here it takes the adaptive default instead: nothing
/// on this path could interrupt a forward of the whole tail, and the draft has
/// no prompt cache to make it a one-time cost. An explicit size is used as
/// given, past [`MIN_CATCH_UP_CHUNK`], so a very large one is the operator's
/// choice.
pub(super) fn full_model_catch_up_chunk(
    policy: &mlxcel_core::prefill_plan::PrefillChunkPolicy,
    others_decoding: bool,
) -> usize {
    let chunk = match policy.chunk(others_decoding) {
        0 => mlxcel_core::prefill_plan::PrefillChunkPolicy::resolve(None).chunk(others_decoding),
        chunk => chunk,
    };
    chunk.max(MIN_CATCH_UP_CHUNK)
}

/// Whether a full-model row's remaining budget can repay the catch-up it owes
/// (I5a): each catch-up tick emits one plain token and must leave room for one
/// full verify round after it, `max_draft + 1` tokens. A row owing nothing
/// always passes. Re-evaluated every tick: the budget falls and the debt does
/// not, so a row that fails stays failed, and one that started keeps passing
/// unless a gated stretch or a narrower contended chunk grows the debt.
fn catch_up_repays(
    seq: &SequenceInfo,
    state: &DraftModelState,
    max_draft: usize,
    context: ContextBound,
    chunk: usize,
) -> bool {
    let context_len = seq.prompt_tokens.len() + seq.generated_tokens.len();
    let ticks = state.catch_up_ticks(context_len, chunk);
    if ticks == 0 {
        return true;
    }
    let remaining = seq.max_tokens.saturating_sub(seq.generated_tokens.len());
    let runway = context
        .verify_room(
            seq.prompt_tokens.len(),
            seq.generated_tokens.len(),
            seq.vlm_embeddings.is_some(),
        )
        .map_or(remaining, |room| remaining.min(room.saturating_add(1)));
    runway >= ticks.saturating_mul(max_draft + 2)
}

impl BatchScheduler {
    /// [`full_model_catch_up_chunk`] for a tick over `seq_ids`.
    fn catch_up_chunk(&self, seq_ids: &[SequenceId]) -> usize {
        full_model_catch_up_chunk(&self.prefill_chunk_policy, seq_ids.len() > 1)
    }

    /// A fresh row drafter for the dispatch, or why one cannot be built:
    /// a full-model dispatch whose draft model is not loaded, or a draft
    /// model whose state a trim cannot roll back (#2495).
    fn new_row_drafter(&self) -> Result<RowDrafter, String> {
        if let Some((config, _)) = self.speculative_dispatch.prompt_lookup_config() {
            return Ok(RowDrafter::PromptLookup(PromptLookupDrafter::new(*config)));
        }
        if self.speculative_dispatch.full_model_draft_path().is_some() {
            let model = self
                .full_model_drafter
                .as_ref()
                .ok_or_else(|| "the full-model drafter is not loaded".to_string())?;
            return DraftModelState::new(model)
                .map(|state| {
                    RowDrafter::FullModel(state.with_input_vocab(self.full_model_input_vocab))
                })
                .map_err(|err| err.to_string());
        }
        Err("the dispatch runs no token-only drafter".to_string())
    }

    /// The token-only settings when this tick's rows may be asked for
    /// proposals at all (I5): the dispatch runs token-only rounds, the active
    /// decode batch is at most `--prompt-lookup-max-batch`, and no unified
    /// KV budget is set.
    fn prompt_lookup_gate(&self, seq_ids: &[SequenceId]) -> Option<TokenOnlyRounds> {
        let rounds = self.speculative_dispatch.token_only_rounds()?;
        (seq_ids.len() <= rounds.max_batch && self.shared_kv_budget().is_none()).then_some(rounds)
    }

    /// Whether `seq` is gated in this tick (I5), given an open gate.
    fn prompt_lookup_askable(
        &self,
        seq: &SequenceInfo,
        rounds: &TokenOnlyRounds,
        catch_up_chunk: usize,
    ) -> bool {
        if seq.token_only.is_none()
            || seq.state.is_finished()
            || proposal_budget(seq, rounds.max_draft, self.context_bound()) == 0
        {
            return false;
        }
        // I5a: never begin a catch-up the budget cannot repay.
        if let Some(RowDrafter::FullModel(state)) = seq.token_only.as_ref().map(|row| &row.drafter)
            && !catch_up_repays(
                seq,
                state,
                rounds.max_draft,
                self.context_bound(),
                catch_up_chunk,
            )
        {
            return false;
        }
        // I5a: `--context-shift` keeps `proposal_budget` open past the bound
        // and shifts only the target's caches; draft caches have no shift, so
        // a full-model row stops growing them here.
        if self.max_kv_size.is_some_and(|max| {
            seq.prompt_tokens.len() + seq.generated_tokens.len() > max
                && seq
                    .token_only
                    .as_ref()
                    .is_some_and(|row| matches!(row.drafter, RowDrafter::FullModel(_)))
        }) {
            return false;
        }
        let paged_limit_engaged = PROMPT_LOOKUP_PAGED_CONTEXT_LIMIT.is_some_and(|limit| {
            seq.prompt_tokens.len() + seq.generated_tokens.len() > limit
                && self
                    .engine
                    .pool()
                    .get(seq.seq_id)
                    .is_some_and(|set| set.backend == SequenceStateBackend::PagedKvCache)
        });
        !paged_limit_engaged
    }

    /// Whether some row of this tick is gated in, which routes the tick
    /// through [`Self::run_prompt_lookup_tick`]; otherwise it is the plain
    /// tick.
    pub(super) fn prompt_lookup_tick_applies(&self, seq_ids: &[SequenceId]) -> bool {
        let Some(rounds) = self.prompt_lookup_gate(seq_ids) else {
            return false;
        };
        let chunk = self.catch_up_chunk(seq_ids);
        seq_ids.iter().any(|&id| {
            self.active_batch
                .get(id)
                .is_some_and(|seq| self.prompt_lookup_askable(seq, &rounds, chunk))
        })
    }

    /// Rule 4: a gated-in row whose drafter expects a proposal soon keeps the
    /// next tick synchronous, so the proposal is verified without waiting a
    /// step. Read by [`Self::maybe_prime_lookahead`].
    pub(super) fn prompt_lookup_blocks_prime(&self, seq_ids: &[SequenceId]) -> bool {
        let Some(rounds) = self.prompt_lookup_gate(seq_ids) else {
            return false;
        };
        let draft_model = self.full_model_drafter.as_ref();
        let chunk = self.catch_up_chunk(seq_ids);
        seq_ids.iter().any(|&id| {
            self.active_batch.get(id).is_some_and(|seq| {
                self.prompt_lookup_askable(seq, &rounds, chunk)
                    && seq
                        .token_only
                        .as_ref()
                        .is_some_and(|row| match &row.drafter {
                            RowDrafter::PromptLookup(drafter) => !drafter.pipelines_plain_rounds(),
                            // A caught-up full-model row always proposes; it
                            // pipelines while it catches up (I5a), proposing
                            // nothing, and when its draft model is gone and it
                            // decodes plainly.
                            RowDrafter::FullModel(state) => {
                                let context_len =
                                    seq.prompt_tokens.len() + seq.generated_tokens.len();
                                draft_model.is_some()
                                    && state.catch_up_ticks(context_len, chunk) == 0
                            }
                        })
            })
        })
    }

    /// Ask every gated-in row for a proposal on its committed tokens (rule
    /// 1), after telling its drafter about the tokens plain steps emitted
    /// since it last looked (I4). Returns `(row, proposal)` for every row
    /// asked, in `seq_ids` order; an empty proposal is a row that decodes
    /// plainly. A drafter that fails is dropped and its row decodes plainly
    /// from then on. A full-model row still catching up (I5a) is not asked and
    /// not returned: its `draft_block` has not been called, so there is nothing
    /// to retract, and the tick decodes it plainly.
    fn ask_prompt_lookup(&mut self, seq_ids: &[SequenceId]) -> Vec<(SequenceId, Vec<i32>)> {
        let Some(rounds) = self.prompt_lookup_gate(seq_ids) else {
            return Vec::new();
        };
        let context = self.context_bound();
        let chunk = self.catch_up_chunk(seq_ids);
        let mut chunk_fed = false;
        let mut asked = Vec::new();
        for &id in seq_ids {
            let askable = self
                .active_batch
                .get(id)
                .is_some_and(|seq| self.prompt_lookup_askable(seq, &rounds, chunk));
            if !askable {
                continue;
            }
            let draft_model = self.full_model_drafter.as_ref();
            let Some(seq) = self.active_batch.get_mut(id) else {
                continue;
            };
            let budget = proposal_budget(seq, rounds.max_draft, context);
            let SequenceInfo {
                prompt_tokens,
                generated_tokens,
                token_only,
                sampling,
                cancelled,
                ..
            } = seq;
            let (Some(row), Some(&current)) = (token_only.as_mut(), generated_tokens.last()) else {
                continue;
            };
            // I4 keeps `observed <= generated_tokens.len()`; a row that ever
            // breaks it decodes plainly instead of panicking the scheduler
            // thread on the slice.
            let Some(unseen) = generated_tokens.get(row.observed..) else {
                tracing::debug!(seq_id = %id, observed = row.observed, generated = generated_tokens.len(), "token-only drafter: drafter is ahead of the row, decoding plainly");
                *token_only = None;
                continue;
            };
            // I5a: a row owing more than a steady tail feeds one chunk, at most
            // one row per tick, and proposes nothing until it has caught up.
            if let (RowDrafter::FullModel(state), Some(model)) = (&mut row.drafter, draft_model) {
                let context_len = prompt_tokens.len() + generated_tokens.len();
                if state.catch_up_ticks(context_len, chunk) > 0 {
                    let mut drafter = FullModelDrafter::new(model, state);
                    drafter.observe_emitted(unseen);
                    row.observed = generated_tokens.len();
                    if chunk_fed || cancelled.load(Ordering::Relaxed) {
                        continue;
                    }
                    chunk_fed = true;
                    if let Err(err) = drafter.catch_up(chunk) {
                        tracing::debug!(seq_id = %id, error = %err, "token-only drafter: drafter failed, decoding plainly");
                        *token_only = None;
                    }
                    continue;
                }
            }
            let proposal = with_row_drafter(draft_model, &mut row.drafter, |drafter| {
                drafter.observe_emitted(unseen);
                drafter.draft_block(current, None, budget, sampling)
            });
            row.observed = generated_tokens.len();
            match proposal {
                Some(Ok(mut draft)) => {
                    draft.truncate(budget);
                    asked.push((id, draft));
                }
                Some(Err(err)) => {
                    tracing::debug!(seq_id = %id, error = %err, "token-only drafter: drafter failed, decoding plainly");
                    *token_only = None;
                }
                None => {
                    tracing::debug!(seq_id = %id, "token-only drafter: draft model not loaded, decoding plainly");
                    *token_only = None;
                }
            }
        }
        asked
    }

    /// Retract every asked proposal: no forward followed the ask (rule 3).
    fn retract_prompt_lookup(&mut self, asked: &[(SequenceId, Vec<i32>)]) {
        let draft_model = self.full_model_drafter.as_ref();
        for (id, draft) in asked {
            if let Some(row) = self
                .active_batch
                .get_mut(*id)
                .and_then(|seq| seq.token_only.as_mut())
            {
                with_row_drafter(draft_model, &mut row.drafter, |drafter| {
                    drafter.retract_draft(draft);
                });
            }
        }
    }

    /// One decode tick with prompt-lookup rows gated in (see the module
    /// docs for the switch rule and the invariants it keeps).
    pub(super) fn run_prompt_lookup_tick(&mut self, seq_ids: &[SequenceId]) {
        let params = self.lookahead_params(seq_ids);
        match self.decode_lookahead.take() {
            Some(la) if la.ids == seq_ids && params.is_some() && self.lookahead_safe() => {
                let asked = self.ask_prompt_lookup(seq_ids);
                if asked.iter().all(|(_, draft)| draft.is_empty()) {
                    // Rule 2: nobody proposes, so the tick pipelines exactly
                    // as without the flag. The empty asks are consumed by the
                    // step their tokens fed.
                    let _decode_budget = mlxcel_core::DecodeCommandBufferBudget::enter();
                    if let Some(params) = params {
                        self.pipelined_steady_decode(la, seq_ids, &params);
                    }
                    return;
                }
                // Rule 3: no prime; step n is committed and the next tick is
                // synchronous.
                self.retract_prompt_lookup(&asked);
                self.commit_lookahead_without_prime(la, seq_ids);
            }
            Some(la) => {
                // Stale id set or no longer eligible / safe: unwind the one
                // in-flight append (I2) and decode synchronously.
                let failed = self.unwind_stored_lookahead(la);
                let live: Vec<SequenceId> = seq_ids
                    .iter()
                    .copied()
                    .filter(|id| !failed.contains(id))
                    .collect();
                if !live.is_empty() {
                    self.prompt_lookup_sync_tick(&live);
                }
            }
            None => self.prompt_lookup_sync_tick(seq_ids),
        }
    }

    /// A synchronous prompt-lookup tick: proposing rows verify on their own,
    /// every other row takes the batched step, and the next step is primed
    /// only when nobody proposed (rule 4, through
    /// [`Self::maybe_prime_lookahead`]).
    fn prompt_lookup_sync_tick(&mut self, seq_ids: &[SequenceId]) {
        let asked = self.ask_prompt_lookup(seq_ids);
        let proposing: Vec<(SequenceId, Vec<i32>)> = asked
            .into_iter()
            .filter(|(_, draft)| !draft.is_empty())
            .collect();
        let plain: Vec<SequenceId> = seq_ids
            .iter()
            .copied()
            .filter(|id| proposing.iter().all(|(p, _)| p != id))
            .collect();
        if !plain.is_empty() {
            self.dispatch_sync_decode(&plain);
        }
        let verified = !proposing.is_empty();
        let ids: Vec<SequenceId> = proposing.iter().map(|&(id, _)| id).collect();
        for (at, (id, draft)) in proposing.iter().enumerate() {
            self.run_prompt_lookup_round(*id, draft, &ids[at + 1..]);
        }
        if !verified {
            let _decode_budget = mlxcel_core::DecodeCommandBufferBudget::enter();
            self.maybe_prime_lookahead(seq_ids);
        }
    }

    /// Rule 3's read: commit the in-flight step n without submitting step
    /// n+1. The tokens are evaluated through the fallible boundary first
    /// (#822). A throw unwinds the in-flight append and fails only these rows;
    /// a successful readback of the wrong length unwinds and decodes the tick
    /// synchronously (I7).
    pub(super) fn commit_lookahead_without_prime(
        &mut self,
        mut la: DecodeLookahead,
        seq_ids: &[SequenceId],
    ) {
        let graph_read = matches!(la.read, super::graph_pipeline::LookaheadRead::Graph(_));
        let toks = match self.read_lookahead(&mut la) {
            Ok(tokens) => tokens,
            Err(msg) => {
                self.fail_lookahead_readback(la, None, &msg);
                return;
            }
        };
        if toks.len() != seq_ids.len() {
            self.recycle_lookahead_tokens(graph_read, toks);
            let failed = self.apply_lookahead_trim(&la.ids, lookahead_teardown_positions(false));
            drop(la);
            let live: Vec<SequenceId> = seq_ids
                .iter()
                .copied()
                .filter(|id| !failed.contains(id))
                .collect();
            if !live.is_empty() {
                self.dispatch_sync_decode(&live);
            }
            return;
        }
        drop(la);
        // The collect half of the step, as a synchronous step finishes it: a
        // row whose token finishes it (EOS, a stop, `max_tokens`) finishes
        // here and leaves the state a synchronous step leaves.
        self.apply_fused_decode_tokens(seq_ids, &toks);
        self.recycle_lookahead_tokens(graph_read, toks);
        self.batch_observability.record_lookahead_step();
    }

    /// One verify round for row `id` on `draft` (see the module docs). `rest`
    /// is the rows of this tick that run after it, whose blocks the round
    /// must leave (I9).
    fn run_prompt_lookup_round(&mut self, id: SequenceId, draft: &[i32], rest: &[SequenceId]) {
        // A --max-kv-size trim runs before the verify forward, as before a
        // step.
        let retention = self
            .active_batch
            .get(id)
            .map(|seq| seq.retention)
            .unwrap_or_default();
        self.enforce_max_kv_size_for(id, retention);
        // I9: a verify block that would need a paged block the budget cannot
        // give, or one a later row of this tick was counted for, decodes the
        // row plainly instead of reclaiming for speculative work.
        let width = draft.len() + 1;
        let need = self.blocks_to_append(id, width) + decode_block_need(self, rest, 1);
        if !self.has_room(&need) {
            self.retract_prompt_lookup(&[(id, draft.to_vec())]);
            self.decode_single_step(id);
            return;
        }
        let context = self.context_bound();
        let round = {
            let Some(seq) = self.active_batch.get_mut(id) else {
                return;
            };
            let Some(&current) = seq.generated_tokens.last() else {
                return;
            };
            let tokenizer = &self.tokenizer;
            let mut row = step_rows::step_row(seq, tokenizer, context, false);
            self.engine.verify_round(&mut row, current, draft, |_| true)
        };
        let round = match round {
            Ok(round) => round,
            Err(EngineError::Rewind(msg)) => {
                self.fail_desynchronized_sequence(id, &msg);
                return;
            }
            Err(EngineError::Forward(msg)) => {
                // #2727: the verify forward failed before it appended
                // anything; the request gets the model's message as is.
                self.fail_sequence_with_message(id, &msg);
                return;
            }
            Err(err) => {
                Self::abort_sequence_with_error(
                    self.active_batch.get_mut(id),
                    "inference backend",
                    &err.to_string(),
                );
                return;
            }
        };
        self.finish_rows_state(&round.outcomes);
        if !self.apply_row_outcomes(&round.outcomes) || round.error().is_some() {
            return;
        }
        let draft_model = self.full_model_drafter.as_ref();
        let Some(seq) = self.active_batch.get_mut(id) else {
            return;
        };
        let SequenceInfo {
            generated_tokens,
            token_only,
            sampling,
            ..
        } = seq;
        if let Some(row) = token_only.as_mut() {
            let emitted = &generated_tokens[row.observed.min(generated_tokens.len())..];
            let accepted = with_row_drafter(draft_model, &mut row.drafter, |drafter| {
                drafter.accept_verified_tokens(
                    &round.logits,
                    draft,
                    round.accepted,
                    emitted,
                    sampling,
                )
            });
            match accepted {
                Some(Ok(())) => row.observed = generated_tokens.len(),
                Some(Err(err)) => {
                    tracing::debug!(seq_id = %id, error = %err, "token-only drafter: drafter failed, decoding plainly");
                    *token_only = None;
                }
                None => *token_only = None,
            }
        }
    }

    /// Run one verify forward at every width a prompt-lookup round can use
    /// (2 through `max_draft + 1`) on `seq`'s freshly prefilled state and
    /// unwind each, once per scheduler, as `mlxcel generate --prompt-lookup`
    /// does before it decodes: the first forward at a width builds or traces
    /// its kernels, which on GB10 costs more than the rest of a short reply,
    /// and would otherwise land in the middle of the first requests that use
    /// each width. Runs on the first text-only prefill that could run verify
    /// rounds at all; the server's startup warmup request is one. The state
    /// is left as the prefill left it (the prompt, not the first token). A
    /// failure is logged and not retried: the request decodes as it would
    /// have, and its own rounds fail it cleanly if the backend is broken.
    pub(super) fn warm_up_prompt_lookup_widths(&mut self, seq: &SequenceInfo) {
        if self.prompt_lookup_widths_warmed {
            return;
        }
        let Some(rounds) = self.speculative_dispatch.token_only_rounds() else {
            return;
        };
        let max_draft = rounds.max_draft;
        let Ok(mut row) = self.new_row_drafter() else {
            return;
        };
        if seq.vlm_embeddings.is_some()
            || !seq.images.is_empty()
            || !seq.audio.is_empty()
            || self.shared_kv_budget().is_some()
        {
            return;
        }
        let supported = {
            let BatchScheduler {
                engine,
                full_model_drafter,
                ..
            } = self;
            with_row_drafter(full_model_drafter.as_ref(), &mut row, |drafter| {
                engine
                    .verify_rounds_unsupported(seq.seq_id, &seq.sampling, drafter)
                    .is_none()
            })
            .unwrap_or(false)
        };
        if !supported {
            return;
        }
        let Some(&first) = seq.generated_tokens.last() else {
            return;
        };
        // A prompt that ends near the context-bound stop cannot take the
        // widest block (`proposal_budget` would never forward it); leave the
        // warmup to a later, shorter prefill.
        if self
            .context_bound()
            .verify_room(seq.prompt_tokens.len(), seq.generated_tokens.len(), false)
            .is_some_and(|room| room < max_draft)
        {
            return;
        }
        let widest = max_draft + 1;
        if !self.has_room(&self.blocks_to_append(seq.seq_id, widest)) {
            return;
        }
        self.prompt_lookup_widths_warmed = true;
        match self
            .engine
            .warm_up_verify_widths(seq.seq_id, first, max_draft)
        {
            Ok(()) => tracing::debug!(max_draft, "prompt lookup: verify widths warmed up"),
            Err(err) => {
                tracing::warn!(seq_id = %seq.seq_id, error = %err, "prompt lookup: verify-width warmup failed")
            }
        }
    }

    /// Give `seq` its token-only drafter at prefill completion when the
    /// dispatch offers one and the request is eligible; an ineligible
    /// request decodes plainly with a `debug` log naming why. `logits` are
    /// the prefill's last-position logits, in the hidden-state slot the
    /// token-only drafter ignores. A full-model row only records its prompt
    /// here; its first gated-in ticks feed it through the draft model (I5a).
    pub(super) fn prime_prompt_lookup(
        &mut self,
        seq: &mut SequenceInfo,
        logits: &mlxcel_core::MlxArray,
    ) {
        seq.token_only = None;
        if self.speculative_dispatch.token_only_rounds().is_none() {
            return;
        }
        let mut row = match self.new_row_drafter() {
            Ok(row) => row,
            Err(reason) => {
                tracing::debug!(seq_id = %seq.seq_id, "token-only drafter declined: {reason}; decoding plainly");
                return;
            }
        };
        let reason: Option<String> =
            if seq.vlm_embeddings.is_some() || !seq.images.is_empty() || !seq.audio.is_empty() {
                Some("multimodal payload attached".to_string())
            } else if seq.structured.is_some() {
                Some("structured-output constraint attached".to_string())
            } else if seq.logprobs_config.enabled {
                Some("per-token logprobs requested".to_string())
            } else if seq.sampling.needs_extended_chain() {
                Some("the sampler runs the extended chain".to_string())
            } else {
                let BatchScheduler {
                    engine,
                    full_model_drafter,
                    ..
                } = self;
                with_row_drafter(full_model_drafter.as_ref(), &mut row, |drafter| {
                    engine
                        .verify_rounds_unsupported(seq.seq_id, &seq.sampling, drafter)
                        .map(|err| err.to_string())
                })
                .unwrap_or_else(|| Some("the full-model drafter is not loaded".to_string()))
            };
        if let Some(reason) = reason {
            tracing::debug!(seq_id = %seq.seq_id, "token-only drafter declined: {reason}; decoding plainly");
            return;
        }
        let Some(&first) = seq.generated_tokens.last() else {
            return;
        };
        let primed = with_row_drafter(self.full_model_drafter.as_ref(), &mut row, |drafter| {
            drafter.prefill_from_target_hidden(&seq.prompt_tokens, logits, first, &seq.sampling)
        });
        match primed {
            Some(Ok(())) => {}
            Some(Err(err)) => {
                tracing::debug!(seq_id = %seq.seq_id, error = %err, "token-only drafter declined: drafter prefill failed");
                return;
            }
            None => return,
        }
        seq.token_only = Some(Box::new(TokenOnlyRow {
            drafter: row,
            observed: seq.generated_tokens.len(),
        }));
    }
}
