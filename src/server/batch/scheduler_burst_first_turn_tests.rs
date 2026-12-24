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

//! A three-turn chat served by the B=1 MTP burst stores the snapshots a
//! classic server stores, on every capture family (issue #4337).
//!
//! The first turn has no history boundary, so classic serving stores its
//! prompt-end state (#3040) and no end-of-generation entry. Before #4337 only
//! Qwen3.8-Flash-Next's burst did the same; the Mellum, Nemotron-H and
//! Qwen 3.5 bursts donated the end-of-generation entry that verify and
//! rollback wrote. The #1144 warm-up for turn 2 then restored those rows, the
//! longest stored prefix of turn 2's history, instead of the prompt end
//! classic restores (#4295).
//!
//! Each test runs the same three turns on a classic scheduler and on an MTP
//! scheduler over the same tiny model and compares, per turn, the reply, the
//! cached-token count, the snapshot and state-checkpoint entries and bytes
//! the store holds once the turn finished, and the source the warm-up for the
//! next turn restores.
//! The Mellum and Nemotron-H tests run on the tick slice and on the legacy
//! run-to-completion burst (`MLXCEL_MTP_TICK_SLICE=0`), whose arms of
//! `run_mtp_burst` thread the capture separately.

use super::scheduler_burst_snapshot_tests::{mtp_burst_scheduler, peek_origin, run_mellum_chat};
use super::scheduler_model_owned_cache_tests::{cache_ctx, prompt, test_store};
use super::*;

/// What one turn of [`three_turn_trace`] observed.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Turn {
    generated: Vec<i32>,
    cached_tokens: usize,
    /// What the store holds once the turn finished, before the warm-up runs.
    stored: StoreFootprint,
    /// The stored entry, and the length it matches, that the #1144 warm-up
    /// for the next turn's history restores.
    warmup_source: Option<(SnapshotOrigin, usize)>,
}

/// The snapshot and state-checkpoint entries a store holds, and their bytes,
/// as the store accounts them against its budget. Equal on both schedulers
/// means the burst's captures cost the store what classic serving's
/// snapshots cost it, no more (an extra entry, a wider buffer) and no less.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StoreFootprint {
    snapshot_entries: usize,
    snapshot_bytes: usize,
    checkpoint_entries: usize,
    checkpoint_bytes: usize,
}

impl StoreFootprint {
    fn of(store: &PromptCacheStore) -> Self {
        let stats = store.stats();
        Self {
            snapshot_entries: stats.snapshot_entries,
            snapshot_bytes: stats.snapshot_bytes,
            checkpoint_entries: stats.state_checkpoint_entries,
            checkpoint_bytes: stats.state_checkpoint_bytes,
        }
    }
}

/// Serve three chat turns as a server would: turn 1 without a history
/// boundary, each later turn re-rendering the conversation so far as its
/// history, with the #1144 warm-up for that history run between turns.
/// Returns the per-turn observations and whether every turn ran as a burst.
fn three_turn_trace(sched: &mut BatchScheduler, store: &PromptCacheStore) -> (Vec<Turn>, bool) {
    let mut turns = Vec::new();
    let mut all_speculative = true;
    let mut prompt_tokens = prompt(16);
    let mut history: Option<Vec<i32>> = None;
    for _ in 0..3 {
        let result = run_mellum_chat(sched, &prompt_tokens, history.as_deref(), 6);
        all_speculative &= result.speculative.is_some();
        let stored = StoreFootprint::of(store);
        // The next turn's history as `submit_next_turn_warmup` queues it: the
        // conversation re-rendered with the reply, without a generation
        // prompt.
        let mut next_history = prompt_tokens.clone();
        next_history.extend_from_slice(&result.generated_token_ids);
        next_history.push(4);
        let warmup_source = peek_origin(sched, store, &next_history);
        sched.handle_incoming(ModelRequest::PromptCacheWarmup {
            tokens: next_history.clone(),
            ctx: cache_ctx(),
        });
        assert!(sched.can_run_prompt_cache_warmup());
        sched.run_next_prompt_cache_warmup();
        turns.push(Turn {
            generated: result.generated_token_ids,
            cached_tokens: result.cached_tokens,
            stored,
            warmup_source,
        });
        prompt_tokens = next_history.clone();
        prompt_tokens.extend([3, 2]);
        history = Some(next_history);
    }
    (turns, all_speculative)
}

/// Run [`three_turn_trace`] on a classic and an MTP scheduler built over
/// `model()` and assert they agree on every turn. `tick_slice` picks the MTP
/// path: the tick-cooperative slice, or the legacy run-to-completion burst.
///
/// The caller holds the MLX test guard and pins the decoded-tail switch off.
fn assert_burst_matches_classic(
    name: &str,
    model: impl Fn() -> LoadedModel,
    drafter: &std::path::Path,
    tick_slice: bool,
) {
    let _slice =
        crate::server::batch::speculative_slice::override_mtp_tick_slice_for_test(tick_slice);
    let path = if tick_slice {
        "tick slice"
    } else {
        "legacy burst"
    };

    let classic_store = test_store();
    let mut classic = mtp_burst_scheduler(model(), name, Some(classic_store.clone()), None);
    let (classic_turns, classic_speculative) = three_turn_trace(&mut classic, &classic_store);
    assert!(
        !classic_speculative,
        "{name}: the classic reference runs no burst"
    );

    let mtp_store = test_store();
    let mut mtp = mtp_burst_scheduler(model(), name, Some(mtp_store.clone()), Some(drafter));
    let (mtp_turns, mtp_speculative) = three_turn_trace(&mut mtp, &mtp_store);
    assert!(
        mtp_speculative,
        "{name}: every turn runs as an MTP burst on the {path}"
    );

    // Turn 1 has no history boundary: the warm-up restores the prompt end,
    // the one entry the turn stored.
    assert_eq!(
        classic_turns[0].warmup_source,
        Some((SnapshotOrigin::Completion, 16)),
        "{name}: classic stores the prompt end of turn 1"
    );
    assert_eq!(
        classic_turns[0].stored.snapshot_entries, 1,
        "{name}: classic turn 1 stores one snapshot"
    );
    assert!(
        classic_turns[0].stored.snapshot_bytes > 0,
        "{name}: the store accounts turn 1's snapshot bytes"
    );
    for (turn, (classic, mtp)) in classic_turns.iter().zip(&mtp_turns).enumerate() {
        assert_eq!(
            mtp,
            classic,
            "{name}: turn {} of the MTP burst on the {path} stores what classic serving stores",
            turn + 1
        );
    }
}

/// Mellum (#3263) with its bundled MTP head, on the tick slice and on the
/// legacy burst.
#[test]
fn mellum_three_turn_burst_stores_what_classic_stores() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _tail = crate::server::prompt_cache::decoded_tail::override_decoded_tail_for_test(false);
    let dir = tempfile::tempdir().expect("tempdir");
    crate::models::mellum_mtp_drafter::tests::write_target_checkpoint(dir.path(), 1);
    let model = || LoadedModel::Mellum(crate::models::mellum_tests::tiny_random_wrapper());
    for tick_slice in [true, false] {
        assert_burst_matches_classic("tiny-mellum", model, dir.path(), tick_slice);
    }
}

/// Nemotron-H (#3260) with a split `nemotron_h_mtp` head of the same width,
/// on the tick slice and on the legacy burst.
#[test]
fn nemotron_h_three_turn_burst_stores_what_classic_stores() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _tail = crate::server::prompt_cache::decoded_tail::override_decoded_tail_for_test(false);
    let dir = tempfile::tempdir().expect("tempdir");
    crate::models::nemotron_h_mtp_drafter::tests::write_split_drafter(dir.path());
    let model = || LoadedModel::NemotronH(crate::models::nemotron_h::tests::hybrid_mtp_model());
    for tick_slice in [true, false] {
        assert_burst_matches_classic("tiny-nemotron-h", model, dir.path(), tick_slice);
    }
}

/// Qwen 3.5 (#1165) with a `qwen3_5_mtp` head of the same width.
///
/// Qwen 3.5 MTP engages only where [`Qwen35Model::mtp_exactness_allows`]
/// holds: on Metal, with a gated-delta geometry the chain-parity kernel
/// runs (a key head dim that is a multiple of 32), and a passing
/// block-versus-chain probe. The tiny model's key head dim is 2, so it
/// declines on every backend, and on every arm: the B=1 slice start and the
/// legacy `run_mtp_burst` both check the gate before the drafter loads. No
/// burst runs, so no burst can store a snapshot and the gap is absent; the
/// test then checks that the MTP scheduler served the three turns classically
/// and stored what classic stores. Where the gate admits the model, the full
/// comparison runs instead. The prompt-end capture of the Qwen 3.5 adapter is
/// covered on every backend by `qwen35_prefill_capture_reads_the_prompt_end_state`.
///
/// [`Qwen35Model::mtp_exactness_allows`]: crate::models::qwen3_5::Qwen35Model::mtp_exactness_allows
#[test]
fn qwen35_three_turn_burst_stores_what_classic_stores() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _tail = crate::server::prompt_cache::decoded_tail::override_decoded_tail_for_test(false);
    let dir = tempfile::tempdir().expect("tempdir");
    crate::models::qwen3_5_mtp_yarn_tests::write_tiny_drafter(
        dir.path(),
        serde_json::json!({"rope_theta": 10000.0, "partial_rotary_factor": 0.5}),
    );
    let model =
        || LoadedModel::Qwen35(crate::models::qwen3_5_tests::two_layer_model_with_vocab(16));
    if crate::server::batch::speculative_burst::mtp_capable_target(&model(), 2) {
        for tick_slice in [true, false] {
            assert_burst_matches_classic("tiny-qwen35", model, dir.path(), tick_slice);
        }
        return;
    }
    let classic_store = test_store();
    let mut classic =
        mtp_burst_scheduler(model(), "tiny-qwen35", Some(classic_store.clone()), None);
    let (classic_turns, _) = three_turn_trace(&mut classic, &classic_store);
    assert_eq!(
        classic_turns[0].warmup_source,
        Some((SnapshotOrigin::Completion, 16)),
        "classic stores the prompt end of turn 1"
    );
    for tick_slice in [true, false] {
        let _slice =
            crate::server::batch::speculative_slice::override_mtp_tick_slice_for_test(tick_slice);
        let mtp_store = test_store();
        let mut mtp = mtp_burst_scheduler(
            model(),
            "tiny-qwen35",
            Some(mtp_store.clone()),
            Some(dir.path()),
        );
        let (mtp_turns, mtp_speculative) = three_turn_trace(&mut mtp, &mtp_store);
        assert!(
            !mtp_speculative,
            "the gate declines the tiny Qwen 3.5 (tick slice {tick_slice})"
        );
        assert_eq!(mtp_turns, classic_turns, "tick slice {tick_slice}");
    }
}
