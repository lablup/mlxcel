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

//! A finished speculative burst stores no end-of-generation snapshot for a
//! chat turn with a history boundary (issue #3934), the rule classic serving
//! applies since #3040. A request without a boundary stores its prompt end
//! instead on the targets whose MTP prefill takes a capture (#4337).
//!
//! Every burst arm donates through
//! [`BatchScheduler::donate_finished_burst_cache`]: the B=1 slice and the
//! legacy run-to-completion burst through
//! [`BatchScheduler::finish_speculative_b1`], the B>1 batched burst per row
//! from `try_speculative_burst`. The tests here run the slice and drive the other
//! two arms at the calls they make; `scheduler_burst_prompt_end_tests` runs
//! the run-to-completion burst too.

use super::scheduler_burst_snapshot_tests::{
    finish_as_burst, mellum_burst_scheduler, peek_origin, run_mellum_chat,
    stopped_mid_decode_with_history,
};
use super::scheduler_model_owned_cache_tests::{cache_ctx, prompt, test_store};
use super::*;

/// The tiny Mellum target checkpoint with its bundled MTP head.
fn mellum_checkpoint() -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("tempdir");
    crate::models::mellum_mtp_drafter::tests::write_target_checkpoint(dir.path(), 1);
    dir
}

/// Every MTP arm of the legacy run-to-completion burst threads the prefill
/// capture into its adapter (#4337), on the Mellum, Nemotron-H, Qwen 3.5 and
/// Qwen3.8-Flash-Next targets alike. Before #4337 only the
/// Qwen3.8-Flash-Next arm did, so the other families stored no prompt-end
/// snapshot and kept the verify-written end-of-generation entry. The DFlash
/// burst takes no capture on any target.
///
/// The capture is built only for a pairing the exactness gate admits: a
/// declined pairing serves every request classically, and a capture built
/// for it would copy the prompt prefix and be dropped unfilled. The tiny
/// Qwen 3.5 model declines on every backend (its key head dim is 2), so its
/// legacy burst builds none.
#[test]
fn legacy_burst_takes_the_prefill_capture_for_every_mtp_arm() {
    use super::burst_prefill_capture::{
        legacy_burst_takes_prefill_capture, mtp_prefill_captures_snapshots,
    };
    use crate::models::qwen4_exp::parity_tests::{fixture, tiny_model};
    use crate::server::batch::speculative_burst::mtp_capable_target;

    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let dir = mellum_checkpoint();
    let sched = mellum_burst_scheduler(test_store(), dir.path());
    let mtp = &sched.speculative_dispatch;
    assert!(mtp_prefill_captures_snapshots(sched.engine.model()));
    assert!(legacy_burst_takes_prefill_capture(
        sched.engine.model(),
        mtp
    ));

    let qwen4 = LoadedModel::Qwen4ExpVLM(crate::vision::Qwen4ExpVLModel {
        text_model: tiny_model(&fixture("model")),
        vision_encoder: None,
        text_only_path: None,
        processor: crate::vision::processors::qwen2_vl::Qwen2VLProcessor::new_with_norm(
            16, 2, 2, [0.5; 3], [0.5; 3],
        ),
        image_token_id: 0,
        video_token_id: 0,
        vision_start_token_id: 0,
        spatial_merge_size: 2,
    });
    assert!(mtp_prefill_captures_snapshots(&qwen4));
    assert_eq!(
        legacy_burst_takes_prefill_capture(&qwen4, mtp),
        mtp_capable_target(&qwen4, 2),
        "the Qwen3.8-Flash-Next legacy arm takes the capture where the gate admits it"
    );

    let qwen35 = LoadedModel::Qwen35(crate::models::qwen3_5_tests::two_layer_model());
    assert!(mtp_prefill_captures_snapshots(&qwen35));
    assert!(
        !mtp_capable_target(&qwen35, 2),
        "the tiny Qwen 3.5 model declines MTP on every backend"
    );
    assert!(
        !legacy_burst_takes_prefill_capture(&qwen35, mtp),
        "a pairing the gate declines builds no capture"
    );
    let dflash = crate::server::SpeculativeDispatch::DFlash {
        draft_model_path: dir.path().to_path_buf(),
        block_size: 2,
        block_size_source: crate::cli::draft_block_policy::BlockSizeSource::Override,
        user_requested_explicit_kind: true,
    };
    // The Qwen4-35B-A3B DFlash burst prefills the sequence's pool-owned state
    // off Metal (issue #4421), so it takes the capture where its gate admits
    // the width. A DFlash burst over caches of its own takes none.
    assert_eq!(
        legacy_burst_takes_prefill_capture(&qwen4, &dflash),
        !mlxcel_core::metal_is_available()
            && crate::server::batch::speculative_burst::dflash_target_exactness_allows(
                &qwen4, 2, true
            ) == Some(true),
    );
    assert!(!legacy_burst_takes_prefill_capture(&qwen35, &dflash));
    // A block width below 2 drafts nothing, so no burst fills a capture.
    let width_one = crate::server::SpeculativeDispatch::Mtp {
        draft_model_path: dir.path().to_path_buf(),
        block_size: 1,
        block_size_source: crate::cli::draft_block_policy::BlockSizeSource::Override,
        user_requested_explicit_kind: true,
    };
    assert!(!legacy_burst_takes_prefill_capture(
        sched.engine.model(),
        &width_one
    ));
}

/// A raw completion chain adopts the prompt-end entry the burst captured
/// (#4337), as a classic finish stores it (#3040): the reply rows after the
/// prompt end are not part of the entry. Before #4337 Mellum's burst stored
/// the verify-written end-of-generation entry instead, which covered the
/// reply rows.
#[test]
fn raw_completion_burst_chain_adopts_its_prompt_end_entry() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _tail = crate::server::prompt_cache::decoded_tail::override_decoded_tail_for_test(false);
    let dir = mellum_checkpoint();
    let store = test_store();
    let mut sched = mellum_burst_scheduler(store.clone(), dir.path());

    let first_prompt = prompt(16);
    let first = run_mellum_chat(&mut sched, &first_prompt, None, 8);
    assert!(
        first.speculative.is_some(),
        "the request runs as an MTP burst"
    );

    let mut next = first_prompt.clone();
    next.extend_from_slice(&first.generated_token_ids);
    next.extend([4, 3]);
    let (origin, matched) =
        peek_origin(&sched, &store, &next).expect("the burst stored a prompt-end entry");
    assert_eq!(origin, SnapshotOrigin::Completion);
    assert_eq!(
        matched,
        first_prompt.len(),
        "the entry stops at the prompt end, not prompt + reply"
    );

    let second = run_mellum_chat(&mut sched, &next, None, 4);
    assert_eq!(second.cached_tokens, matched);
}

/// Every capture family opts into the prompt-end capture (#4337), so a first
/// turn stores the prompt end classic serving stores instead of the
/// verify-written end-of-generation entry. Mellum's B=1 burst path is also
/// driven end to end below, and `scheduler_burst_prompt_end_tests` runs all
/// three; this pins the family gate.
#[test]
fn prompt_end_capture_is_enabled_for_every_capture_family() {
    use super::burst_prefill_capture::{
        legacy_burst_takes_prefill_capture, mtp_prefill_captures_prompt_end,
        mtp_prefill_captures_snapshots,
    };

    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mtp = crate::server::SpeculativeDispatch::Mtp {
        draft_model_path: std::path::PathBuf::from("/tmp/test-mtp-drafter"),
        block_size: 2,
        block_size_source: crate::cli::draft_block_policy::BlockSizeSource::Override,
        user_requested_explicit_kind: true,
    };
    let families: Vec<(&str, LoadedModel)> = vec![
        (
            "Mellum",
            LoadedModel::Mellum(crate::models::mellum_tests::tiny_random_wrapper()),
        ),
        (
            "NemotronH",
            LoadedModel::NemotronH(crate::models::nemotron_h::tests::hybrid_mtp_model()),
        ),
        (
            "Qwen35",
            LoadedModel::Qwen35(crate::models::qwen3_5_tests::two_layer_model()),
        ),
    ];
    for (name, model) in &families {
        assert!(
            mtp_prefill_captures_snapshots(model),
            "{name} is a capture family"
        );
        assert!(
            mtp_prefill_captures_prompt_end(model),
            "{name} captures the prompt end of a first turn (#4337)"
        );
        // The legacy arm takes the capture wherever its burst runs, past the
        // exactness gate; the tiny Qwen 3.5 model is declined there.
        assert_eq!(
            legacy_burst_takes_prefill_capture(model, &mtp),
            crate::server::batch::speculative_burst::mtp_capable_target(model, 2),
            "{name}'s legacy MTP arm threads the prefill capture where the gate admits it (#4337)"
        );
    }
}

/// On a family that captures the prompt end (Qwen3.8-Flash-Next #4228, and
/// from #4337 the Mellum, Nemotron-H and Qwen 3.5 families), a burst without
/// a history boundary stores what a classic finish stores
/// (`insert_prompt_end_snapshot`, #3040): the prompt-end state, keyed by the
/// prompt alone, and no end-of-generation entry. The #1144 warm-up for the
/// next turn then restores the prompt end, as on a classic server, instead of
/// the verify-written reply rows.
#[test]
fn prompt_end_capture_burst_stores_the_prompt_end_and_no_end_of_generation_entry() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _tail = crate::server::prompt_cache::decoded_tail::override_decoded_tail_for_test(false);
    let dir = mellum_checkpoint();
    let store = test_store();
    let mut sched = mellum_burst_scheduler(store.clone(), dir.path());

    let first_prompt = prompt(16);
    let first = run_mellum_chat(&mut sched, &first_prompt, None, 8);
    assert!(
        first.speculative.is_some(),
        "the request runs as an MTP burst"
    );
    assert!(
        sched.prompt_cache_prompt_end_stored.is_empty(),
        "the finish consumed the prompt-end bookkeeping"
    );

    let mut next = first_prompt.clone();
    next.extend_from_slice(&first.generated_token_ids);
    next.extend([4, 3]);
    assert_eq!(
        peek_origin(&sched, &store, &next),
        Some((SnapshotOrigin::Completion, first_prompt.len())),
        "the longest stored prefix is the prompt end, not prompt + reply"
    );
    assert_eq!(
        sched
            .batch_observability
            .snapshot()
            .prompt_cache_reject_state_offset_mismatch,
        0
    );
}

/// The #1144 warm-up for the next turn restores the burst turn's boundary
/// snapshot. Before #3934 it restored the turn's `Completion` entry, the
/// longest stored prefix of the next turn's history, and re-stored its
/// decode-written rows as a `Boundary` entry.
#[test]
fn warmup_after_a_burst_chat_turn_restores_the_boundary_snapshot() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _tail = crate::server::prompt_cache::decoded_tail::override_decoded_tail_for_test(false);
    let dir = mellum_checkpoint();
    let store = test_store();
    let mut sched = mellum_burst_scheduler(store.clone(), dir.path());

    let turn1 = prompt(16);
    let history = &turn1[..10];
    let first = run_mellum_chat(&mut sched, &turn1, Some(history), 8);
    assert!(first.speculative.is_some(), "turn 1 runs as an MTP burst");

    // The next turn's history as `submit_next_turn_warmup` queues it: the
    // conversation re-rendered with the reply, without a generation prompt.
    let mut target = turn1.clone();
    target.extend_from_slice(&first.generated_token_ids);
    target.push(4);
    assert_eq!(
        peek_origin(&sched, &store, &target),
        Some((SnapshotOrigin::Boundary, history.len())),
        "the warm-up's restore source is turn 1's boundary snapshot"
    );

    let run = sched
        .batch_observability
        .snapshot()
        .prompt_cache_warmups_run;
    // `ModelProvider::submit_prompt_cache_warmup` sends exactly this message.
    sched.handle_incoming(ModelRequest::PromptCacheWarmup {
        tokens: target.clone(),
        ctx: cache_ctx(),
    });
    assert!(sched.can_run_prompt_cache_warmup());
    sched.run_next_prompt_cache_warmup();
    assert_eq!(
        sched
            .batch_observability
            .snapshot()
            .prompt_cache_warmups_run,
        run + 1,
        "the warm-up restored a snapshot and stored its target"
    );
    assert_eq!(
        peek_origin(&sched, &store, &target),
        Some((SnapshotOrigin::Boundary, target.len()))
    );
}

/// A chat turn finished through `finish_speculative_b1`, the call the B=1
/// slice and the legacy run-to-completion burst make, stores nothing at the
/// finish and records no `state_offset_mismatch` decline. The fixture runs a
/// classic prefill, so the sequence is taken out of
/// `prompt_cache_prompt_end_stored`, where a burst, which never finishes its
/// prefill through the classic path, never puts it.
#[test]
fn chat_turn_burst_finish_stores_no_end_of_generation_entry() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _tail = crate::server::prompt_cache::decoded_tail::override_decoded_tail_for_test(false);
    let (mut sched, store, seq, offset) = stopped_mid_decode_with_history(40, 3, Some(24));
    sched.prompt_cache_prompt_end_stored.remove(&seq.seq_id);
    let committed = seq.generated_tokens[..offset - seq.prompt_tokens.len()].to_vec();
    let mut seen = seq.prompt_tokens.clone();
    seen.extend_from_slice(&committed);
    let inserts_before = store.stats().snapshot_inserts;

    finish_as_burst(&mut sched, &seq, &committed);

    assert_eq!(
        store.stats().snapshot_inserts,
        inserts_before,
        "nothing stored"
    );
    assert_eq!(
        peek_origin(&sched, &store, &seen).map(|(origin, _)| origin),
        Some(SnapshotOrigin::Boundary)
    );
    let obs = sched.batch_observability.snapshot();
    assert_eq!(obs.prompt_cache_reject_state_offset_mismatch, 0);
    assert!(!sched.prompt_cache_prompt_end_stored.contains(&seq.seq_id));
    assert!(!sched.prompt_cache_seq_ctx.contains_key(&seq.seq_id));
}

/// The B>1 batched burst's per-row donation, as `try_speculative_burst` makes
/// it: a chat-turn row stores nothing whatever its state holds, because the
/// skip runs before the state offset is read.
#[test]
fn batched_burst_chat_row_stores_no_end_of_generation_entry() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _tail = crate::server::prompt_cache::decoded_tail::override_decoded_tail_for_test(false);
    let (mut sched, store, seq, offset) = stopped_mid_decode_with_history(40, 3, Some(24));
    sched.prompt_cache_prompt_end_stored.remove(&seq.seq_id);
    let committed = seq.generated_tokens[..offset - seq.prompt_tokens.len()].to_vec();
    let mut seen = seq.prompt_tokens.clone();
    seen.extend_from_slice(&committed);
    let inserts_before = store.stats().snapshot_inserts;

    sched.donate_finished_burst_cache(seq.seq_id, &seq.prompt_tokens, &committed, true, None);
    sched.prompt_cache_seq_ctx.remove(&seq.seq_id);
    sched.release_sequence_caches(seq.seq_id);

    assert_eq!(
        store.stats().snapshot_inserts,
        inserts_before,
        "nothing stored"
    );
    assert_eq!(
        peek_origin(&sched, &store, &seen).map(|(origin, _)| origin),
        Some(SnapshotOrigin::Boundary)
    );
    let obs = sched.batch_observability.snapshot();
    assert_eq!(obs.prompt_cache_reject_state_offset_mismatch, 0);
    assert!(!sched.prompt_cache_prompt_end_stored.contains(&seq.seq_id));
}

/// `MLXCEL_PROMPT_CACHE_DECODED_TAIL=1` keeps the end-of-generation entry
/// for a burst chat turn, as it does for a classic one.
#[test]
fn decoded_tail_keeps_the_burst_chat_turn_end_of_generation_entry() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _tail = crate::server::prompt_cache::decoded_tail::override_decoded_tail_for_test(true);
    let (mut sched, store, seq, offset) = stopped_mid_decode_with_history(40, 3, Some(24));
    let committed = seq.generated_tokens[..offset - seq.prompt_tokens.len()].to_vec();
    let mut seen = seq.prompt_tokens.clone();
    seen.extend_from_slice(&committed);

    finish_as_burst(&mut sched, &seq, &committed);

    assert_eq!(
        peek_origin(&sched, &store, &seen),
        Some((SnapshotOrigin::Completion, seen.len()))
    );
}
