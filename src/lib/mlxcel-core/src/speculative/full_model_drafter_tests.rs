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

//! Cache-alignment guards for [`FullModelDrafter`] (#2757): after every
//! event of the round-loop protocol the draft caches must hold exactly the
//! positions the module docs promise, measured on the caches themselves and
//! not on the bookkeeping that predicts them. The stream-level guards (temp-0
//! byte-identity, chi-square, Markov) run in
//! `engine::speculative_distribution_tests` with this drafter over the stub
//! models there.

use super::*;
use crate::{UniquePtr, dtype, ffi};

const VOCAB: usize = 6;

/// Fills the caches as a real model would, one position per input token.
fn advance_caches(input_ids: &MlxArray, caches: &mut [KVCache]) -> Vec<i32> {
    let shape = ffi::array_shape(input_ids);
    for cache in caches.iter_mut() {
        let k = ffi::ones(&[shape[0], 2, shape[1], 4], dtype::FLOAT32);
        let v = ffi::ones(&[shape[0], 2, shape[1], 4], dtype::FLOAT32);
        cache.update(k, v);
    }
    shape
}

/// A lazy array far past any device's buffer limit, so its evaluation throws
/// the allocation failure a long prompt can hit, without allocating anything.
fn oversized_array() -> UniquePtr<MlxArray> {
    let one = ffi::ones(&[1, 2, 1 << 20, 1 << 22], dtype::FLOAT32);
    ffi::add(&one, &one)
}

/// Greedy next token is `t + step (mod 6)`; two cache layers so a per-layer
/// trim mismatch is visible.
struct Walk {
    step: i32,
    eos: Vec<i32>,
    trimmable: bool,
    /// Store a state tensor whose evaluation throws ([`oversized_array`]).
    oversized_state: bool,
}

impl Walk {
    fn new(step: i32) -> Self {
        Self {
            step,
            eos: Vec::new(),
            trimmable: true,
            oversized_state: false,
        }
    }

    fn next(&self, token: i32) -> i32 {
        (token + self.step).rem_euclid(VOCAB as i32)
    }
}

impl LanguageModel for Walk {
    fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let shape = if self.oversized_state {
            let shape = ffi::array_shape(input_ids);
            for cache in caches.iter_mut() {
                cache.update(oversized_array(), oversized_array());
            }
            shape
        } else {
            advance_caches(input_ids, caches)
        };
        ffi::eval(input_ids);
        let tokens: Vec<i32> = ffi::array_to_raw_bytes(input_ids)
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let mut out = vec![0.0f32; tokens.len() * VOCAB];
        for (i, &tok) in tokens.iter().enumerate() {
            out[i * VOCAB + self.next(tok) as usize] = 8.0;
        }
        ffi::from_slice_f32(&out, &[shape[0], shape[1], VOCAB as i32])
    }

    fn make_caches(&self) -> Vec<KVCache> {
        vec![KVCache::new(), KVCache::new()]
    }

    fn num_layers(&self) -> usize {
        2
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        self.eos.clone()
    }

    fn supports_batching(&self) -> bool {
        self.trimmable
    }

    fn supports_padded_prefill(&self) -> bool {
        true
    }
}

/// Positions every cache layer holds; the layers must agree.
fn cache_len(state: &DraftModelState) -> usize {
    let lens: Vec<i32> = state.caches.iter().map(KVCache::seq_len).collect();
    assert!(
        lens.windows(2).all(|w| w[0] == w[1]),
        "layers disagree: {lens:?}"
    );
    lens[0] as usize
}

fn assert_aligned(state: &DraftModelState, expected: usize) {
    assert_eq!(state.cached_positions(), expected, "bookkeeping");
    assert_eq!(cache_len(state), expected, "caches");
}

/// Prefill, propose, accept a partial block, propose again, accept a full
/// block, and confirm the caches end each step where the invariant says.
#[test]
fn caches_track_the_context_through_partial_and_full_acceptance() {
    let model = Walk::new(1);
    let sampling = SamplingConfig::greedy();
    let hidden = ffi::from_slice_i32(&[0], &[1]);
    let mut state = DraftModelState::new(&model).unwrap();
    let mut drafter = FullModelDrafter::new(&model, &mut state);
    drafter
        .prefill_from_target_hidden(&[1, 2, 3], &hidden, 4, &sampling)
        .unwrap();
    // The prefill only records the context; a row never asked runs no forward.
    assert_aligned(drafter.state, 0);
    assert_eq!(drafter.stats().draft_forwards, 0);

    let draft = drafter.draft_block(4, None, 3, &sampling).unwrap();
    assert_eq!(draft, vec![5, 0, 1]);
    // Fed: the prompt and 4 (current) in one forward, then 5, 0. The last
    // proposal is never fed.
    assert_aligned(drafter.state, 6);
    assert_eq!(drafter.stats().draft_forwards, 3);

    // The target confirms 5 and replaces 0 with 2.
    drafter
        .accept_verified_tokens(&hidden, &draft, 1, &[5, 2], &sampling)
        .unwrap();
    // Context [1,2,3,4,5,2]: caches hold everything but the current token.
    assert_aligned(drafter.state, 5);
    assert_eq!(drafter.stats().accepted_draft_tokens, 1);

    let draft = drafter.draft_block(2, None, 3, &sampling).unwrap();
    assert_eq!(draft, vec![3, 4, 5]);
    assert_aligned(drafter.state, 8);

    // Fully accepted plus the bonus token 0: d_{k-1} = 5 was never fed.
    drafter
        .accept_verified_tokens(&hidden, &draft, 3, &[3, 4, 5, 0], &sampling)
        .unwrap();
    // Context [1,2,3,4,5,2,3,4,5,0]: caches hold through 4, owe 5 and 0.
    assert_aligned(drafter.state, 8);

    // The next ask feeds the owed proposal with the current token in one
    // forward and proposes from the current token.
    let draft = drafter.draft_block(0, None, 2, &sampling).unwrap();
    assert_eq!(draft, vec![1, 2]);
    assert_aligned(drafter.state, 11);
    assert_eq!(drafter.stats().draft_forwards, 3 + 3 + 2);

    let counts = drafter.counts();
    assert_eq!(counts.rounds, 3);
    assert_eq!(counts.drafted_rounds, 3);
    assert_eq!(counts.proposed_draft_tokens, 8);
    assert_eq!(counts.accepted_draft_tokens, 4);
}

/// A retracted ask (the loop ran no forward for it) drops every fed proposal
/// and keeps the current token, so the next ask after one plain step feeds
/// only that step's token.
#[test]
fn retract_drops_the_fed_proposals_and_keeps_the_context() {
    let model = Walk::new(1);
    let sampling = SamplingConfig::greedy();
    let hidden = ffi::from_slice_i32(&[0], &[1]);
    let mut state = DraftModelState::new(&model).unwrap();
    let mut drafter = FullModelDrafter::new(&model, &mut state);
    drafter
        .prefill_from_target_hidden(&[1, 2], &hidden, 3, &sampling)
        .unwrap();
    let draft = drafter.draft_block(3, None, 4, &sampling).unwrap();
    assert_eq!(draft, vec![4, 5, 0, 1]);
    assert_aligned(drafter.state, 2 + 1 + 3);
    drafter.retract_draft(&draft);
    // Context [1,2,3] is fully cached; nothing of the proposal remains.
    assert_aligned(drafter.state, 3);
    assert_eq!(drafter.stats().rounds, 0);
    assert_eq!(drafter.stats().proposed_draft_tokens, 0);

    // A plain step emitted 4 (the drafter's own guess, as it happens).
    drafter.observe_emitted(&[4]);
    let forwards = drafter.stats().draft_forwards;
    let draft = drafter.draft_block(4, None, 2, &sampling).unwrap();
    assert_eq!(draft, vec![5, 0]);
    assert_eq!(drafter.stats().draft_forwards, forwards + 2);
    assert_aligned(drafter.state, 3 + 1 + 1);
}

/// A row that finishes inside the block (EOS, a stop, `max_tokens`) reports
/// fewer tokens than `accepted + 1`, and one whose finishing token equals the
/// next proposal reports more confirmed context than `accepted`; the
/// realignment is against the context, so both leave the caches a prefix of
/// it and the next ask still feeds a non-empty tail.
#[test]
fn early_finishes_realign_against_the_context_not_the_accept_count() {
    let model = Walk::new(1);
    let sampling = SamplingConfig::greedy();
    let hidden = ffi::from_slice_i32(&[0], &[1]);
    let mut state = DraftModelState::new(&model).unwrap();
    let mut drafter = FullModelDrafter::new(&model, &mut state);
    drafter
        .prefill_from_target_hidden(&[0], &hidden, 1, &sampling)
        .unwrap();
    let draft = drafter.draft_block(1, None, 3, &sampling).unwrap();
    assert_eq!(draft, vec![2, 3, 4]);
    assert_aligned(drafter.state, 1 + 1 + 2);

    // The target confirmed 2, then its token 3 finished the row (so it was
    // not counted as accepted). Context [0,1,2,3] is entirely cached.
    drafter
        .accept_verified_tokens(&hidden, &draft, 1, &[2, 3], &sampling)
        .unwrap();
    assert_aligned(drafter.state, 4);
    // Asked anyway: the current token is re-fed from one position back.
    let draft = drafter.draft_block(3, None, 1, &sampling).unwrap();
    assert_eq!(draft, vec![4]);
    assert_aligned(drafter.state, 4);

    // A round that emits only the accepted proposals (the finish fell on
    // the position after them and was not stored).
    drafter
        .accept_verified_tokens(&hidden, &draft, 0, &[], &sampling)
        .unwrap();
    assert_aligned(drafter.state, 4);
    assert_eq!(drafter.state.context, vec![0, 1, 2, 3]);
}

/// A proposal that is a draft-model EOS ends the block early.
#[test]
fn an_eos_proposal_ends_the_block() {
    let mut model = Walk::new(1);
    model.eos = vec![0];
    let sampling = SamplingConfig::greedy();
    let hidden = ffi::from_slice_i32(&[0], &[1]);
    let mut state = DraftModelState::new(&model).unwrap();
    let mut drafter = FullModelDrafter::new(&model, &mut state);
    drafter
        .prefill_from_target_hidden(&[3], &hidden, 4, &sampling)
        .unwrap();
    let draft = drafter.draft_block(4, None, 4, &sampling).unwrap();
    assert_eq!(draft, vec![5, 0]);
    assert_aligned(drafter.state, 1 + 1 + 1);
}

/// A proposal that ends the target's turn ends the block too, when only the
/// sampler's stop list carries it (a turn-end token the draft model does not
/// report itself, #4301). An empty stop list leaves the block at full length.
#[test]
fn a_target_stop_token_proposal_ends_the_block() {
    let model = Walk::new(1);
    let hidden = ffi::from_slice_i32(&[0], &[1]);
    for (stop_token_ids, expected, cached) in [
        (vec![0], vec![5, 0], 1 + 1 + 1),
        (Vec::new(), vec![5, 0, 1, 2], 1 + 1 + 3),
    ] {
        let sampling = SamplingConfig {
            stop_token_ids,
            ..SamplingConfig::greedy()
        };
        let mut state = DraftModelState::new(&model).unwrap();
        let mut drafter = FullModelDrafter::new(&model, &mut state);
        drafter
            .prefill_from_target_hidden(&[3], &hidden, 4, &sampling)
            .unwrap();
        let draft = drafter.draft_block(4, None, 4, &sampling).unwrap();
        assert_eq!(draft, expected);
        assert_aligned(drafter.state, cached);
        assert_eq!(drafter.stats().draft_forwards, expected.len());
    }
}

/// The one shared rule (#2495): a model whose state a trim cannot roll back
/// is refused before any forward, with the same reason a target gets.
#[test]
fn a_draft_model_whose_state_cannot_roll_back_is_refused() {
    let mut model = Walk::new(1);
    model.trimmable = false;
    let err = DraftModelState::new(&model).unwrap_err();
    let FullModelDrafterError::Unsupported(reason) = err;
    assert_eq!(
        Some(reason),
        prompt_lookup_unsupported_reason(&model),
        "the drafter and the target are held to one rule"
    );
}

/// `reset` and a second `prefill` start from empty caches.
#[test]
fn reset_and_reprefill_start_from_empty_caches() {
    let model = Walk::new(2);
    let sampling = SamplingConfig::greedy();
    let hidden = ffi::from_slice_i32(&[0], &[1]);
    let mut state = DraftModelState::new(&model).unwrap();
    let mut drafter = FullModelDrafter::new(&model, &mut state);
    drafter
        .prefill_from_target_hidden(&[1, 2, 3, 4], &hidden, 0, &sampling)
        .unwrap();
    drafter.draft_block(0, None, 2, &sampling).unwrap();
    drafter.reset(&model).unwrap();
    assert_aligned(drafter.state, 0);
    drafter
        .prefill_from_target_hidden(&[1], &hidden, 3, &sampling)
        .unwrap();
    assert_aligned(drafter.state, 0);
    assert_eq!(drafter.draft_block(3, None, 1, &sampling).unwrap(), vec![5]);
}

/// A row gated out of verify rounds catches up on its next ask: every token
/// plain steps emitted is fed then, in prefill-sized chunks past one chunk, and
/// the caches end where the invariant says.
#[test]
fn a_long_uncached_tail_catches_up_in_chunks() {
    let model = Walk::new(1);
    let sampling = SamplingConfig::greedy();
    let hidden = ffi::from_slice_i32(&[0], &[1]);
    let mut state = DraftModelState::new(&model).unwrap();
    let mut drafter = FullModelDrafter::new(&model, &mut state);
    drafter
        .prefill_from_target_hidden(&[1, 2], &hidden, 3, &sampling)
        .unwrap();
    let chunk = crate::prefill_plan::prefill_chunk_len();
    let emitted: Vec<i32> = (0..2 * chunk + 5).map(|i| (i % VOCAB) as i32).collect();
    drafter.observe_emitted(&emitted);
    assert_aligned(drafter.state, 0);

    let current = *emitted.last().unwrap();
    let draft = drafter.draft_block(current, None, 2, &sampling).unwrap();
    assert_eq!(draft.len(), 2);
    // Context 3 + emitted; one proposal is fed on top.
    assert_aligned(drafter.state, 3 + emitted.len() + 1);
    // Tail 2 * chunk + 8: two leading chunks, the last chunk's step, one more.
    assert_eq!(drafter.stats().draft_forwards, 2 + 1 + 1);
}

/// `catch_up` feeds one chunk per call and stops short of the current token, so
/// the caches stay a prefix of the context at every step, and the round after it
/// proposes what one `draft_block` over the whole tail would have proposed.
#[test]
fn catch_up_feeds_one_chunk_per_call_and_leaves_the_same_round() {
    let model = Walk::new(1);
    let sampling = SamplingConfig::greedy();
    let hidden = ffi::from_slice_i32(&[0], &[1]);
    let prompt: Vec<i32> = (0..20).map(|i| i % VOCAB as i32).collect();
    let chunk = 8;

    let mut whole_state = DraftModelState::new(&model).unwrap();
    let whole = {
        let mut drafter = FullModelDrafter::new(&model, &mut whole_state);
        drafter
            .prefill_from_target_hidden(&prompt, &hidden, 20, &sampling)
            .unwrap();
        drafter.draft_block(20, None, 3, &sampling).unwrap()
    };

    let mut state = DraftModelState::new(&model).unwrap();
    let mut drafter = FullModelDrafter::new(&model, &mut state);
    drafter
        .prefill_from_target_hidden(&prompt, &hidden, 20, &sampling)
        .unwrap();
    for (call, expected) in [(1, 8), (2, 16), (3, 20)] {
        drafter.catch_up(chunk).unwrap();
        assert_aligned(drafter.state, expected);
        assert_eq!(drafter.stats().draft_forwards, call);
        assert_eq!(drafter.stats().rounds, 0);
    }
    // Only the current token is left: nothing more to feed.
    drafter.catch_up(chunk).unwrap();
    assert_aligned(drafter.state, 20);
    assert_eq!(drafter.stats().draft_forwards, 3);

    let draft = drafter.draft_block(20, None, 3, &sampling).unwrap();
    assert_eq!(draft, whole);
    assert_eq!(drafter.stats().draft_forwards, 3 + 3);
    assert_aligned(drafter.state, 21 + 2);
}

/// The count of catch-up ticks nets out the token each tick emits, and a steady
/// tail owes nothing. A one-token chunk is clamped, since it would never finish.
#[test]
fn catch_up_ticks_net_the_token_each_tick_emits() {
    let model = Walk::new(1);
    let state = DraftModelState::new(&model).unwrap();
    for (context, chunk, ticks) in [
        (0, 8, 0),
        (2, 8, 0),
        (3, 8, 1),
        (10, 4, 3),
        (41, 8, 6),
        (5, 1, 3),
        (5, 0, 3),
    ] {
        assert_eq!(
            state.catch_up_ticks(context, chunk),
            ticks,
            "context {context}, chunk {chunk}"
        );
    }
}

/// A context id past a smaller draft table is fed as id 0, so no out-of-range
/// embedding lookup runs and the position still counts.
#[test]
fn an_id_past_the_draft_vocabulary_is_fed_as_zero() {
    let model = Walk::new(1);
    let sampling = SamplingConfig::greedy();
    let hidden = ffi::from_slice_i32(&[0], &[1]);
    let mut state = DraftModelState::new(&model)
        .unwrap()
        .with_input_vocab(Some(5));
    let mut drafter = FullModelDrafter::new(&model, &mut state);
    drafter
        .prefill_from_target_hidden(&[1], &hidden, 5, &sampling)
        .unwrap();
    // 5 is past the table: the walk continues from 0, not from 5.
    let draft = drafter.draft_block(5, None, 1, &sampling).unwrap();
    assert_eq!(draft, vec![1]);
    assert_aligned(drafter.state, 2);
}

/// An MLX throw while evaluating the cache state in a catch-up chunk comes
/// back as `DraftFailed`, which the scheduler turns into a row that decodes
/// plainly. Through `eval_state` it would abort the process and this test
/// binary with it (#822).
#[cfg(target_os = "macos")]
#[test]
fn a_cache_state_eval_failure_during_catch_up_is_a_draft_failure() {
    let mut model = Walk::new(1);
    let sampling = SamplingConfig::greedy();
    let hidden = ffi::from_slice_i32(&[0], &[1]);
    let mut state = DraftModelState::new(&model).unwrap();
    model.oversized_state = true;
    let mut drafter = FullModelDrafter::new(&model, &mut state);
    drafter
        .prefill_from_target_hidden(&[1, 2], &hidden, 3, &sampling)
        .unwrap();
    let chunk = crate::prefill_plan::prefill_chunk_len();
    let emitted: Vec<i32> = (0..2 * chunk).map(|i| (i % VOCAB) as i32).collect();
    drafter.observe_emitted(&emitted);
    let current = *emitted.last().unwrap();
    let err = drafter
        .draft_block(current, None, 2, &sampling)
        .expect_err("the state evaluation must fail");
    assert!(matches!(err, DrafterError::DraftFailed { .. }), "{err}");
    // It stopped at the first chunk's state, before the step's own read.
    assert_eq!(drafter.stats().draft_forwards, 1);
}

/// `draft_block` after a `reset` with no re-prime has no context: an error,
/// not an underflow on the held count and a slice panic.
#[test]
fn a_draft_block_after_reset_is_an_error() {
    let model = Walk::new(1);
    let sampling = SamplingConfig::greedy();
    let hidden = ffi::from_slice_i32(&[0], &[1]);
    let mut state = DraftModelState::new(&model).unwrap();
    let mut drafter = FullModelDrafter::new(&model, &mut state);
    drafter
        .prefill_from_target_hidden(&[1, 2], &hidden, 3, &sampling)
        .unwrap();
    drafter.reset(&model).unwrap();
    let err = drafter
        .draft_block(3, None, 2, &sampling)
        .expect_err("no context to draft from");
    assert!(matches!(err, DrafterError::DraftFailed { .. }), "{err}");
    assert_eq!(drafter.stats().drafted_rounds, 0);
    assert_eq!(drafter.stats().draft_forwards, 0);
    assert_aligned(drafter.state, 0);
}

/// The startup rule names which side of the pair failed.
#[test]
fn the_pair_rule_names_the_side_that_cannot_roll_back() {
    let good = Walk::new(1);
    let mut bad = Walk::new(1);
    bad.trimmable = false;
    assert_eq!(full_model_pair_problem(&good, &good), None);
    assert!(
        full_model_pair_problem(&bad, &good)
            .is_some_and(|problem| problem.starts_with("the target"))
    );
    assert!(
        full_model_pair_problem(&good, &bad)
            .is_some_and(|problem| problem.starts_with("the draft model"))
    );
}

/// [`Walk`] with a RoPE table threshold, recording what each forward saw:
/// its width, the offset it started at and the announced span.
struct Spanned {
    walk: Walk,
    threshold: Option<usize>,
    forwards: std::cell::RefCell<Vec<(i32, i32, Option<i32>)>>,
}

impl Spanned {
    fn new(threshold: Option<usize>) -> Self {
        Self {
            walk: Walk::new(1),
            threshold,
            forwards: std::cell::RefCell::new(Vec::new()),
        }
    }

    fn take(&self) -> Vec<(i32, i32, Option<i32>)> {
        self.forwards.take()
    }
}

impl LanguageModel for Spanned {
    fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forwards.borrow_mut().push((
            ffi::array_shape(input_ids)[1],
            caches[0].offset,
            crate::prefill_span::current(),
        ));
        self.walk.forward(input_ids, caches, mask)
    }

    fn make_caches(&self) -> Vec<KVCache> {
        self.walk.make_caches()
    }

    fn num_layers(&self) -> usize {
        self.walk.num_layers()
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        Vec::new()
    }

    fn supports_batching(&self) -> bool {
        true
    }

    fn supports_padded_prefill(&self) -> bool {
        true
    }

    fn rope_table_threshold(&self) -> Option<usize> {
        self.threshold
    }
}

/// Every forward that feeds a part of the context, through `catch_up` and
/// through `draft_block`, sees the whole context's length; the proposals after
/// it are decode steps and see none (#4381).
#[test]
fn context_forwards_announce_the_whole_context() {
    let model = Spanned::new(None);
    let sampling = SamplingConfig::greedy();
    let hidden = ffi::from_slice_i32(&[0], &[1]);
    let mut state = DraftModelState::new(&model).unwrap();
    let mut drafter = FullModelDrafter::new(&model, &mut state);
    let prompt: Vec<i32> = (0..9).map(|t| t % VOCAB as i32).collect();
    drafter
        .prefill_from_target_hidden(&prompt, &hidden, 3, &sampling)
        .unwrap();
    drafter.catch_up(4).unwrap();
    drafter.catch_up(4).unwrap();
    assert_eq!(model.take(), vec![(4, 0, Some(10)), (4, 4, Some(10))]);
    drafter.draft_block(3, None, 2, &sampling).unwrap();
    assert_eq!(model.take(), vec![(2, 8, Some(10)), (1, 10, None)]);
    assert_eq!(crate::prefill_span::current(), None);

    // `draft_block` alone splits a tail longer than one prefill chunk.
    let long: Vec<i32> = (0..crate::prefill_plan::prefill_chunk_len() as i32 + 5)
        .map(|t| t % VOCAB as i32)
        .collect();
    drafter
        .prefill_from_target_hidden(&long, &hidden, 3, &sampling)
        .unwrap();
    drafter.draft_block(3, None, 1, &sampling).unwrap();
    let forwards = model.take();
    assert_eq!(forwards.len(), 2, "{forwards:?}");
    let span = Some(long.len() as i32 + 1);
    assert!(forwards.iter().all(|f| f.2 == span), "{forwards:?}");
}

/// A context that outgrows the draft model's RoPE threshold is fed again from
/// its first token, once, and no block feeds a proposal across the threshold.
#[test]
fn a_context_past_the_rope_threshold_is_fed_again() {
    let model = Spanned::new(Some(6));
    let sampling = SamplingConfig::greedy();
    let hidden = ffi::from_slice_i32(&[0], &[1]);
    let mut state = DraftModelState::new(&model).unwrap();
    let mut drafter = FullModelDrafter::new(&model, &mut state);
    drafter
        .prefill_from_target_hidden(&[1, 2, 3], &hidden, 4, &sampling)
        .unwrap();
    // Context of 4: two fed proposals reach position 6, the third is only
    // proposed.
    let draft = drafter.draft_block(4, None, 8, &sampling).unwrap();
    assert_eq!(draft, vec![5, 0, 1]);
    assert_aligned(drafter.state, 6);
    model.take();
    drafter
        .accept_verified_tokens(&hidden, &draft, 3, &[5, 0, 1, 2], &sampling)
        .unwrap();
    assert_aligned(drafter.state, 0);
    assert_eq!(drafter.state.catch_up_ticks(8, 4), 2, "all eight are owed");

    let draft = drafter.draft_block(2, None, 2, &sampling).unwrap();
    assert_eq!(draft, vec![3, 4]);
    assert_eq!(model.take(), vec![(8, 0, Some(8)), (1, 8, None)]);
    drafter
        .accept_verified_tokens(&hidden, &draft, 2, &[3, 4, 5], &sampling)
        .unwrap();
    // Past the threshold the caches only grow.
    assert_aligned(drafter.state, 9);
}
