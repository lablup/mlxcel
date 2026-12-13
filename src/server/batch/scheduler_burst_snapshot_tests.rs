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

use super::scheduler_completion_snapshot_tests::stored_len_and_offset;
use super::scheduler_model_owned_cache_tests::{cache_ctx, options, prompt, scheduler, test_store};
use super::*;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, mpsc};

use crate::server::batch::speculative_burst::BurstFinalized;
use crate::server::prompt_cache::PromptCacheStore;

/// A scheduler holding one sequence that prefilled `prompt_len` tokens and
/// ran `decode_steps` decode steps, removed from the batch before any
/// completion pass. Returns the scheduler, its store, the sequence and the
/// offset its state holds.
fn stopped_mid_decode(
    prompt_len: usize,
    decode_steps: usize,
) -> (BatchScheduler, Arc<PromptCacheStore>, SequenceInfo, usize) {
    let store = test_store();
    let mut sched = scheduler(store.clone());
    let (tx, _rx) = mpsc::channel();
    let mut opts = options();
    opts.ignore_eos = true;
    opts.max_tokens = 64;
    opts.prompt_cache_ctx = Some(cache_ctx());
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

fn finish_as_burst(sched: &mut BatchScheduler, seq: &SequenceInfo, generated: &[i32]) {
    sched.finish_speculative_b1(BurstFinalized {
        seq_id: seq.seq_id,
        tokens_generated: generated.len(),
        prompt_tokens: seq.prompt_tokens.clone(),
        generated_tokens: generated.to_vec(),
        healthy_finish: true,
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

/// The once-per-process INFO log fires only for a burst chat turn whose
/// snapshot cannot be truncated (recurrent state or a wrapped sliding ring) and
/// whose history boundary lies strictly inside the prompt (issue #3909). A raw
/// completion (no boundary), a truncatable or dense-KV family, a paged sliding
/// family, and a boundary the prompt does not start with stay silent.
#[test]
fn burst_misses_history_boundary_only_for_snapshot_chat_turns() {
    use super::burst_donation::burst_misses_history_boundary;
    let prompt: Vec<i32> = (0..20).collect();
    let history: Vec<i32> = (0..12).collect();

    assert!(burst_misses_history_boundary(
        true,
        false,
        Some(&history),
        &prompt
    ));
    // Raw completion: no history boundary.
    assert!(!burst_misses_history_boundary(true, false, None, &prompt));
    // Dense-KV family, or a snapshot state that can be cut back (Mellum
    // below its window): the end-of-generation entry is restored truncated.
    assert!(!burst_misses_history_boundary(
        false,
        false,
        Some(&history),
        &prompt
    ));
    // Paged sliding family anchors on its pool blocks.
    assert!(!burst_misses_history_boundary(
        true,
        true,
        Some(&history),
        &prompt
    ));
    // Boundary at the prompt end or past it is no split.
    assert!(!burst_misses_history_boundary(
        true,
        false,
        Some(&prompt),
        &prompt
    ));
    assert!(!burst_misses_history_boundary(
        true,
        false,
        Some(&[]),
        &prompt
    ));
    // A history the prompt does not start with is not this prompt's boundary.
    let mut other = history.clone();
    other[3] = 99;
    assert!(!burst_misses_history_boundary(
        true,
        false,
        Some(&other),
        &prompt
    ));
}
