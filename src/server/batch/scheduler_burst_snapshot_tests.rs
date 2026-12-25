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

//! A finished speculative burst donates an entry keyed by the tokens its
//! state holds (issue #3794).
//!
//! Both burst arms used to key the donation by the whole committed tail, one
//! token past the attention offset whenever the last committed token was not
//! forwarded. `qwen4_exp` refused that snapshot, so no MTP-drafted request
//! ever stored one, and the dense-KV families stored an entry claiming a token
//! they do not hold. The tiny Gemma 3 cannot run a burst, so these tests stop
//! a classic request mid-decode, take it out of the batch and hand it to
//! [`BatchScheduler::finish_speculative_b1`] the way a burst finish does.
//!
//! The tests of a replaced token (issue #4453) run real bursts, on a tiny
//! Mellum and a tiny Gemma 4, with a thinking budget that forces `</think>`.

use super::scheduler_burst_cancel_tests::{
    Leaving, TickSlice, WrongDrafter, enqueue_chat, result, tick,
};
use super::scheduler_burst_prompt_end_tests::{mellum, serve};
use super::scheduler_completion_snapshot_tests::stored_len_and_offset;
use super::scheduler_model_owned_cache_tests::{cache_ctx, options, prompt, scheduler, test_store};
use super::*;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, mpsc};

use crate::server::batch::speculative_burst::BurstFinalized;
use crate::server::prompt_cache::PromptCacheStore;
use crate::server::thinking_budget::{ThinkingBudget, ThinkingState, ThinkingTokenIds};

/// A scheduler holding one sequence that prefilled `prompt_len` tokens and
/// ran `decode_steps` decode steps, removed from the batch before any
/// completion pass. Returns the scheduler, its store, the sequence and the
/// offset its state holds.
fn stopped_mid_decode(
    prompt_len: usize,
    decode_steps: usize,
) -> (BatchScheduler, Arc<PromptCacheStore>, SequenceInfo, usize) {
    stopped_mid_decode_with_history(prompt_len, decode_steps, None)
}

/// [`stopped_mid_decode`] for a chat turn whose history boundary is the
/// first `history_len` prompt tokens, or a raw completion when `None`.
pub(super) fn stopped_mid_decode_with_history(
    prompt_len: usize,
    decode_steps: usize,
    history_len: Option<usize>,
) -> (BatchScheduler, Arc<PromptCacheStore>, SequenceInfo, usize) {
    let store = test_store();
    let mut sched = scheduler(store.clone());
    let (tx, _rx) = mpsc::channel();
    let mut opts = options();
    opts.ignore_eos = true;
    opts.max_tokens = 64;
    let mut ctx = cache_ctx();
    ctx.history_prefix_tokens = history_len.map(|len| prompt(prompt_len)[..len].to_vec());
    opts.prompt_cache_ctx = Some(ctx);
    sched.enqueue_request(
        "prompt".to_string(),
        Some(prompt(prompt_len)),
        opts,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        tx,
        Arc::new(AtomicBool::new(false)),
        true,
    );
    let mut steps = 0;
    while steps < decode_steps || sched.active_batch.is_empty() {
        match sched.decide_action() {
            BatchSchedulerAction::Prefill(id) => sched.execute_prefill(id),
            BatchSchedulerAction::Decode(ids) => {
                sched.execute_decode_step(&ids);
                steps += 1;
            }
            other => panic!("unexpected scheduler action {other:?}"),
        }
    }
    let seq_id = sched.active_batch.sequence_ids()[0];
    // Trim any pipelined lookahead, as the completion pass does, so the state
    // holds committed tokens only.
    sched.discard_lookahead();
    let seq = sched.active_batch.remove(seq_id).expect("in the batch");
    let offset = sched
        .sequence_state_offset(seq_id)
        .expect("the tiny Gemma 3 state is the pool's");
    let offset = usize::try_from(offset).expect("a non-negative offset");
    (sched, store, seq, offset)
}

pub(super) fn finish_as_burst(sched: &mut BatchScheduler, seq: &SequenceInfo, generated: &[i32]) {
    sched.finish_speculative_b1(BurstFinalized {
        seq_id: seq.seq_id,
        tokens_generated: generated.len(),
        prompt_tokens: seq.prompt_tokens.clone(),
        generated_tokens: generated.to_vec(),
        healthy_finish: true,
        replaced_at: None,
        mtp_profile: None,
        burst_wall_ms: 0.0,
        burst_active_ms: 0.0,
        slices: 1,
    });
}

/// A length finish whose last committed token was never forwarded: the entry
/// stops at the offset, one short of what the request committed.
#[test]
fn burst_length_finish_snapshot_claims_only_the_state_offset() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _tail = crate::server::prompt_cache::decoded_tail::override_decoded_tail_for_test(true);
    let (mut sched, store, seq, offset) = stopped_mid_decode(40, 3);
    let committed = seq.generated_tokens.clone();
    let mut seen = seq.prompt_tokens.clone();
    seen.extend_from_slice(&committed);
    assert_eq!(
        offset + 1,
        seen.len(),
        "the fixture holds every committed token but the last"
    );

    finish_as_burst(&mut sched, &seq, &committed);

    let (stored, snapshot_offset) = stored_len_and_offset(&sched, &store, &seen);
    assert_eq!(stored, offset, "the entry is keyed by what the state holds");
    assert_eq!(stored as i32, snapshot_offset);
}

/// A finish whose last committed token was forwarded (an EOS-truncated
/// verify block): the entry keeps every committed token.
#[test]
fn burst_eos_finish_snapshot_keeps_every_forwarded_token() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _tail = crate::server::prompt_cache::decoded_tail::override_decoded_tail_for_test(true);
    let (mut sched, store, seq, offset) = stopped_mid_decode(40, 3);
    let committed = seq.generated_tokens[..offset - seq.prompt_tokens.len()].to_vec();
    let mut seen = seq.prompt_tokens.clone();
    seen.extend_from_slice(&committed);

    finish_as_burst(&mut sched, &seq, &committed);

    let (stored, snapshot_offset) = stored_len_and_offset(&sched, &store, &seen);
    assert_eq!(stored, seen.len());
    assert_eq!(stored as i32, snapshot_offset);
}

/// A state past the committed tokens describes no prefix of them: nothing is
/// stored and the decline is named.
#[test]
fn burst_state_ahead_of_the_committed_tail_declines_the_donation() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _tail = crate::server::prompt_cache::decoded_tail::override_decoded_tail_for_test(true);
    let (mut sched, store, seq, offset) = stopped_mid_decode(40, 3);
    let held = offset - seq.prompt_tokens.len();
    let committed = seq.generated_tokens[..held - 1].to_vec();
    let inserts_before = store.stats().inserts;

    finish_as_burst(&mut sched, &seq, &committed);

    assert_eq!(store.stats().inserts, inserts_before);
    let obs = sched.batch_observability.snapshot();
    assert_eq!(obs.prompt_cache_reject_state_offset_mismatch, 1);
    assert_eq!(
        obs.prompt_cache_last_reject.map(|r| r.reason),
        Some("state_offset_mismatch")
    );
}

#[test]
fn burst_generated_in_state_cuts_at_the_offset() {
    let generated = [7, 8, 9];
    let cut = |offset| SequenceInfo::burst_generated_in_state(10, &generated, offset);
    assert_eq!(cut(13), Some(&generated[..]), "every committed token held");
    assert_eq!(cut(12), Some(&generated[..2]), "the last one not forwarded");
    assert_eq!(cut(10), Some(&generated[..0]), "the prompt alone");
    assert_eq!(cut(9), None, "below the prompt");
    assert_eq!(cut(14), None, "past the committed tail");
    assert_eq!(cut(11), Some(&generated[..1]), "a mid-tail cut");
}

/// The donation key a finished burst is stored under: the held prefix, the
/// whole tail for exactly one forwarded-but-uncommitted position on a
/// detached-KV family, and nothing otherwise (issue #3794).
#[test]
fn burst_donation_key_accepts_one_position_past_the_tail_and_no_more() {
    use super::burst_donation::burst_donation_key;
    let generated = [7, 8, 9];
    for snapshot in [false, true] {
        let key = |offset| burst_donation_key(offset, 10, &generated, snapshot);
        assert_eq!(key(12), Some(&generated[..2]), "snapshot {snapshot}");
        assert_eq!(key(13), Some(&generated[..]), "snapshot {snapshot}");
        assert_eq!(key(9), None, "below the prompt, snapshot {snapshot}");
        assert_eq!(key(-1), None, "a negative offset, snapshot {snapshot}");
        assert_eq!(key(i32::MIN), None, "snapshot {snapshot}");
        // Two positions past the tail: the second could hold a rejected
        // draft at a committed position, so neither kind of family stores it.
        assert_eq!(key(15), None, "two past the tail, snapshot {snapshot}");
    }
    assert_eq!(
        burst_donation_key(14, 10, &generated, false),
        Some(&generated[..])
    );
    assert_eq!(burst_donation_key(14, 10, &generated, true), None);
}

/// The once-per-process INFO log fires only for a burst chat turn of a
/// snapshot family whose history boundary lies strictly inside the prompt
/// (issues #3909, #3934): such a turn stores no end-of-generation entry, so
/// without a captured boundary it leaves the next turn nothing of its own. A
/// raw completion (no boundary), a detached-KV family, a paged sliding family,
/// a burst whose prefill stored the boundary snapshot (issue #3922), a turn
/// that adopted an entry covering its boundary (issue #4401), and a boundary
/// the prompt does not start with stay silent.
#[test]
fn burst_misses_history_boundary_only_for_snapshot_chat_turns() {
    use super::burst_donation::burst_misses_history_boundary;
    let prompt: Vec<i32> = (0..20).collect();
    let history: Vec<i32> = (0..12).collect();

    assert!(burst_misses_history_boundary(
        true,
        false,
        false,
        false,
        Some(&history),
        &prompt
    ));
    // Raw completion: no history boundary.
    assert!(!burst_misses_history_boundary(
        true, false, false, false, None, &prompt
    ));
    // Detached-KV family: it keeps its end-of-generation entry.
    assert!(!burst_misses_history_boundary(
        false,
        false,
        false,
        false,
        Some(&history),
        &prompt
    ));
    // Paged sliding family anchors on its pool blocks.
    assert!(!burst_misses_history_boundary(
        true,
        true,
        false,
        false,
        Some(&history),
        &prompt
    ));
    // Boundary at the prompt end or past it is no split.
    assert!(!burst_misses_history_boundary(
        true,
        false,
        false,
        false,
        Some(&prompt),
        &prompt
    ));
    assert!(!burst_misses_history_boundary(
        true,
        false,
        false,
        false,
        Some(&[]),
        &prompt
    ));
    // The burst's own prefill stored the boundary snapshot (issue #3922).
    assert!(!burst_misses_history_boundary(
        true,
        false,
        true,
        false,
        Some(&history),
        &prompt
    ));
    // The turn adopted a stored entry covering its boundary, such as the
    // #1144 warm-up entry for this turn (issue #4401): that snapshot is in the
    // store, so the notice would be false.
    assert!(!burst_misses_history_boundary(
        true,
        false,
        false,
        true,
        Some(&history),
        &prompt
    ));
    // A history the prompt does not start with is not this prompt's boundary.
    let mut other = history.clone();
    other[3] = 99;
    assert!(!burst_misses_history_boundary(
        true,
        false,
        false,
        false,
        Some(&other),
        &prompt
    ));
}

/// A scheduler serving the tiny Mellum (a 4-token sliding window, so any
/// longer prompt wraps the rotating ring and no snapshot of it can be
/// truncated) with its bundled MTP head as the drafter, the B=1 burst forced
/// on, and the prompt cache installed.
pub(super) fn mellum_burst_scheduler(
    store: Arc<PromptCacheStore>,
    drafter: &std::path::Path,
) -> BatchScheduler {
    use crate::server::config::{DecodeStorageBackend, PreemptionPolicy, ServerConfig};
    use crate::server::state::BatchMetrics;
    use crate::tokenizer::MlxcelTokenizer;

    let (_tx, rx) = mpsc::channel();
    let mut sched = BatchScheduler::with_config(
        LoadedModel::Mellum(crate::models::mellum_tests::tiny_random_wrapper()),
        MlxcelTokenizer::stub(),
        Vec::new(),
        rx,
        4,
        8,
        Arc::new(BatchMetrics::new()),
        Arc::new(BatchObservability::new()),
        0,
        false,
        PreemptionPolicy::default(),
        ServerConfig::default().max_batch_prefill,
        DecodeStorageBackend::Dense,
    )
    .with_prompt_cache(Some(store))
    .with_speculative_dispatch(crate::server::SpeculativeDispatch::Mtp {
        draft_model_path: drafter.to_path_buf(),
        block_size: 2,
        block_size_source: crate::cli::draft_block_policy::BlockSizeSource::Override,
        user_requested_explicit_kind: true,
    });
    install_thread_local_default_stream(sched.generation_stream.as_ref());
    force_mtp(&mut sched, 2);
    sched
}

/// Force the B=1 verdict without touching the process environment.
pub(super) fn force_mtp(sched: &mut BatchScheduler, block_size: u32) {
    use crate::server::batch::mtp_policy::{MtpPolicy, PolicyKey, PolicyStore};
    sched.mtp_policy = Some(MtpPolicy::from_parts(
        PolicyKey::new("tiny".into(), "tiny".into(), "test".into(), block_size),
        sched.engine.model().supports_batching(),
        false,
        false,
        true,
        Some(true),
        PolicyStore::with_dir(None),
    ));
}

/// Run one request to completion, speculative rounds included: a chat turn
/// when `history` names its history boundary, a raw completion when `None`.
pub(super) fn run_mellum_chat(
    sched: &mut BatchScheduler,
    prompt_tokens: &[i32],
    history: Option<&[i32]>,
    max_tokens: usize,
) -> crate::server::model_provider::GenerationResult {
    let (tx, rx) = mpsc::channel();
    let mut opts = options();
    opts.ignore_eos = true;
    opts.max_tokens = max_tokens;
    let mut ctx = cache_ctx();
    ctx.history_prefix_tokens = history.map(<[i32]>::to_vec);
    opts.prompt_cache_ctx = Some(ctx);
    sched.enqueue_request(
        "prompt".to_string(),
        Some(prompt_tokens.to_vec()),
        opts,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        tx,
        Arc::new(AtomicBool::new(false)),
        true,
    );
    for _ in 0..64 {
        match rx.try_recv() {
            Ok(GenerateEvent::Done(result)) => return result,
            Ok(GenerateEvent::Error(err)) => panic!("unexpected generation error: {err}"),
            Ok(_) | Err(mpsc::TryRecvError::Empty) => {}
            Err(mpsc::TryRecvError::Disconnected) => panic!("response channel closed"),
        }
        match sched.decide_action() {
            BatchSchedulerAction::Prefill(id) => sched.execute_prefill(id),
            BatchSchedulerAction::Decode(ids) => sched.execute_decode_step(&ids),
            BatchSchedulerAction::SpeculativeRound => sched.execute_speculative_slice_round(),
            BatchSchedulerAction::Idle => {}
            other => panic!("unexpected scheduler action {other:?}"),
        }
        sched.finalize_completed();
    }
    panic!("the request did not finish");
}

/// A B=1 MTP burst on a target whose state cannot be truncated stores the
/// history-boundary snapshot during its prefill, and the next chat turn
/// adopts it (issue #3922). Before, the burst stored only its
/// end-of-generation snapshot, whose wrapped sliding ring cannot be cut back
/// to the boundary, so the next turn prefilled cold.
#[test]
fn chat_turn_after_a_burst_adopts_the_boundary_snapshot() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let dir = tempfile::tempdir().expect("tempdir");
    crate::models::mellum_mtp_drafter::tests::write_target_checkpoint(dir.path(), 1);
    let store = test_store();
    let mut sched = mellum_burst_scheduler(store.clone(), dir.path());

    // The history (10 tokens) is longer than the 4-token window.
    let turn1 = prompt(16);
    let history = &turn1[..10];
    let first = run_mellum_chat(&mut sched, &turn1, Some(history), 4);
    assert!(
        first.speculative.is_some(),
        "turn 1 must run as an MTP burst, not classic decode"
    );
    assert_eq!(first.cached_tokens, 0);

    // The next chat turn re-renders the conversation: it shares the history
    // with turn 1 and nothing after it.
    let mut turn2 = history.to_vec();
    turn2.extend([5, 4, 3, 2, 1, 0, 5, 4]);
    let second = run_mellum_chat(&mut sched, &turn2, Some(history), 4);
    assert_eq!(
        second.cached_tokens,
        history.len(),
        "turn 2 resumes from the boundary snapshot turn 1's burst stored"
    );
}

/// The origin and length of the snapshot a lookup of `tokens` would adopt,
/// read without counting a lookup.
pub(super) fn peek_origin(
    sched: &BatchScheduler,
    store: &PromptCacheStore,
    tokens: &[i32],
) -> Option<(SnapshotOrigin, usize)> {
    let ctx = cache_ctx();
    let key =
        BatchScheduler::compose_prompt_cache_key(&ctx, tokens, sched.rope_regime_for(tokens.len()));
    store
        .peek_snapshot_prefix(&key, tokens)
        .map(|(entry, matched)| (entry.origin, matched))
}

/// A burst chat turn with a history boundary stores no end-of-generation
/// entry, so a next turn whose render extends turn 1's prompt and reply
/// adopts the boundary snapshot (issue #3934). Before, the burst stored a
/// `Completion` entry keyed by the prompt and the reply its state covers, the
/// longest stored prefix of turn 2, and turn 2 adopted those decode-written
/// rows (23 tokens here), which no cold run reproduces (#3040).
#[test]
fn extending_chat_turn_after_a_burst_adopts_the_boundary_not_a_completion() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _tail = crate::server::prompt_cache::decoded_tail::override_decoded_tail_for_test(false);
    let dir = tempfile::tempdir().expect("tempdir");
    crate::models::mellum_mtp_drafter::tests::write_target_checkpoint(dir.path(), 1);
    let store = test_store();
    let mut sched = mellum_burst_scheduler(store.clone(), dir.path());

    let turn1 = prompt(16);
    let history = &turn1[..10];
    let first = run_mellum_chat(&mut sched, &turn1, Some(history), 8);
    assert!(first.speculative.is_some(), "turn 1 runs as an MTP burst");

    // Turn 2 renders turn 1's prompt and reply, then its own text.
    let mut history2 = turn1.clone();
    history2.extend_from_slice(&first.generated_token_ids);
    history2.push(4);
    let mut turn2 = history2.clone();
    turn2.extend([3, 2, 1]);
    turn2.extend([5, 6]);
    assert_eq!(
        peek_origin(&sched, &store, &turn2),
        Some((SnapshotOrigin::Boundary, history.len())),
        "turn 1 stored its boundary snapshot and no Completion entry"
    );

    let boundary2 = turn2.len() - 2;
    let second = run_mellum_chat(&mut sched, &turn2, Some(&turn2[..boundary2]), 8);
    assert_eq!(
        second.cached_tokens,
        history.len(),
        "turn 2 resumes from turn 1's history boundary"
    );
}

/// A burst goes on from the token the model produced when the thinking budget
/// puts `</think>` in its place, so its state does not hold the tokens it
/// returned: nothing past the prompt is stored, and the next turn resumes from
/// the history snapshot the prefill took and answers as a cold run does. A
/// budget that never fires changes nothing (issue #4453).
#[test]
fn a_burst_whose_token_was_replaced_stores_no_entry_past_its_prompt() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let _tail = crate::server::prompt_cache::decoded_tail::override_decoded_tail_for_test(true);
    let turn = prompt(16);
    let history = &turn[..10];
    for slice in ["1", "0"] {
        let _env = TickSlice::set(slice);
        let run = |thinking: ThinkingState| {
            let (mut sched, store) = serve(mellum(), true, 512);
            let (rx, _) = enqueue_chat(&mut sched, &turn, 8);
            let id = sched.prefill_queue.iter().next().expect("queued").seq_id;
            sched.prefill_queue.get_mut(id).expect("queued").thinking = thinking;
            for _ in 0..16 {
                tick(&mut sched);
            }
            let answer = result(&rx);
            assert!(answer.speculative.is_some(), "slice {slice}: a burst");
            let next = [&turn[..], &answer.generated_token_ids, &[1, 2]].concat();
            let entry = peek_origin(&sched, &store, &next);
            let reply = run_mellum_chat(&mut sched, &next, Some(history), 8);
            (answer.generated_token_ids, entry, next, reply)
        };
        let (ids, entry, ..) = run(ThinkingState::disabled());
        assert!(
            matches!(entry, Some((SnapshotOrigin::Completion, len)) if len > turn.len()),
            "slice {slice}: this request stores its reply, got {entry:?}"
        );

        let close = (0..8).find(|id| !ids.contains(id)).expect("an unused id");
        let budget = |tokens| {
            let budget = ThinkingBudget::from_raw_i32(tokens).expect("a valid budget");
            ThinkingState::new(Some(ThinkingTokenIds::new(1000, close)), budget, true)
        };
        let (kept, unfired, ..) = run(budget(100));
        assert_eq!((kept, unfired), (ids.clone(), entry), "slice {slice}");

        for tokens in [0, 3, 7] {
            let name = format!("slice {slice}, budget {tokens}");
            let (forced, entry, next, reply) = run(budget(tokens));
            let mut want = ids.clone();
            want[tokens as usize] = close;
            assert_eq!(forced, want, "{name}: one token is replaced");
            assert_eq!(
                entry,
                Some((SnapshotOrigin::Boundary, history.len())),
                "{name}"
            );
            assert_eq!(reply.cached_tokens, history.len(), "{name}");
            let (mut cold, _) = serve(mellum(), true, 512);
            let cold = run_mellum_chat(&mut cold, &next, Some(history), 8);
            assert_eq!(cold.cached_tokens, 0);
            assert_eq!(
                reply.generated_token_ids, cold.generated_token_ids,
                "{name}"
            );
        }
    }
}

/// Detached KV is cut to the matched length when it is adopted, so a family
/// that stores it keeps what comes before a replaced token: the entry's key
/// ends there, and the next turn resumes from it and answers as a cold run
/// does (issue #4453).
#[test]
fn a_replaced_token_ends_the_stored_kv_before_it() {
    use super::scheduler_paged_sliding_tests::{make_scheduler, paged_store};
    const BLOCK: usize = 16;
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let gemma4 = || {
        let store = paged_store(1 << 30);
        let model = crate::models::gemma4_tests::build_synthetic_kv_shared_wrapper_with_window(32);
        let dispatch = crate::server::SpeculativeDispatch::Mtp {
            draft_model_path: "/nonexistent/mlxcel-4453/must-not-load-drafter".into(),
            block_size: 2,
            block_size_source: crate::cli::draft_block_policy::BlockSizeSource::Override,
            user_requested_explicit_kind: true,
        };
        let mut sched = make_scheduler(LoadedModel::Gemma4(model), Some(store.clone()), 0)
            .with_speculative_dispatch(dispatch);
        force_mtp(&mut sched, 2);
        // The block-vs-chain probe of this synthetic model declines on CUDA
        // (GB10), which leaves the request on classic decode. The test is
        // about what a burst stores, so the verdict is seeded, as the paged
        // slab tests seed it for the same model.
        crate::models::speculative_exactness::seed_decision_for_test(
            crate::models::speculative_exactness::ProbeKey {
                family: crate::models::speculative_exactness::ProbeFamily::Gemma4,
                block_size: 2,
                hidden_size: 4,
                num_hidden_layers: 4,
            },
            true,
        );
        let drafter = WrongDrafter(Leaving::new(0, Vec::new()));
        sched
            .speculative_drafter_slot
            .restore_unused(Box::new(drafter));
        (sched, store)
    };
    let turn: Vec<i32> = (0..46).map(|i| 1 + (i * 3) % 7).collect();
    for slice in ["1", "0"] {
        let _env = TickSlice::set(slice);
        let run = |thinking: ThinkingState| {
            let (mut sched, store) = gemma4();
            let (rx, _) = enqueue_chat(&mut sched, &turn, 8);
            let id = sched.prefill_queue.iter().next().expect("queued").seq_id;
            sched.prefill_queue.get_mut(id).expect("queued").thinking = thinking;
            for _ in 0..16 {
                tick(&mut sched);
            }
            let answer = result(&rx);
            assert!(answer.speculative.is_some(), "slice {slice}: a burst");
            let next = [&turn[..], &answer.generated_token_ids, &[1, 2]].concat();
            let ctx = cache_ctx();
            let regime = sched.rope_regime_for(next.len());
            let key = BatchScheduler::compose_prompt_cache_key(&ctx, &next, regime);
            let entry = store
                .lookup_longest_prefix(&key, &next)
                .map(|(entry, _)| entry.tokens.to_vec());
            let reply = run_mellum_chat(&mut sched, &next, None, 8);
            (answer.generated_token_ids, entry, next, reply)
        };
        let (ids, entry, next, _) = run(ThinkingState::disabled());
        let whole = entry.expect("the reply is stored");
        assert!(whole.len() > turn.len() + 4 && next.starts_with(&whole));

        let close = (0..8).find(|id| !ids.contains(id)).expect("an unused id");
        for at in [0, 1, 3] {
            let name = format!("slice {slice}, budget {at}");
            let budget = ThinkingBudget::from_raw_i32(at as i32).expect("a valid budget");
            let pair = ThinkingTokenIds::new(1000, close);
            let (forced, entry, next, reply) = run(ThinkingState::new(Some(pair), budget, true));
            assert_eq!(forced[at], close, "{name}");
            let held = turn.len() + at;
            assert_eq!(entry.as_deref(), Some(&next[..held]), "{name}");
            assert_eq!(reply.cached_tokens, held / BLOCK * BLOCK, "{name}");
            let cold = run_mellum_chat(&mut gemma4().0, &next, None, 8);
            assert_eq!(cold.cached_tokens, 0, "{name}");
            let answers = [reply, cold].map(|result| result.generated_token_ids);
            assert_eq!(answers[0], answers[1], "{name}");
        }
    }
}
