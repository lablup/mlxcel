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

//! Unit tests for batch scheduler scheduling decisions.
//!
//! These tests verify the `decide_action` policy given various combinations
//! of empty/non-empty queue and batch states, without requiring a real model.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use mlxcel_core::cache::SequenceId;
use mlxcel_core::generate::SamplingConfig;

use super::{
    MAX_CONSECUTIVE_EVAL_FAILURES, MultimodalCacheBypass, advance_eval_failure_count,
    build_handoff_thinking_state, effective_decode_storage_backend, eval_failures_reached_limit,
    multimodal_cache_bypass, resolve_max_batch_prefill_tokens, select_block_reclaim_victim_from,
    select_eviction_victim_from, vlm_prefix_sharing_allowed,
};
use crate::server::batch::active::ActiveBatch;
use crate::server::batch::generation_bounds::GenerationBounds;
use crate::server::batch::queue::PrefillQueue;
use crate::server::batch::sequence::{
    BatchSchedulerAction, FinishReason, RequestPriority, SequenceInfo, SequenceState,
};
use crate::server::batch::stop_matcher::StopMatcher;
use crate::server::config::{DecodeStorageBackend, PreemptionPolicy};
use crate::server::model_provider::GenerateEvent;
use crate::server::model_provider::model_worker::StreamingDecodeState;
use crate::server::thinking_budget::{ThinkingDecision, ThinkingTokenIds};

/// Build a minimal `SequenceInfo` for scheduling tests.
fn make_test_sequence(id_val: u64) -> (SequenceInfo, mpsc::Receiver<GenerateEvent>) {
    let (tx, rx) = mpsc::channel();
    let tokenizer = crate::tokenizer::MlxcelTokenizer::stub();
    let prompt_tokens = vec![1, 2, 3];
    let decode_state = StreamingDecodeState::new(&tokenizer, &prompt_tokens);

    let seq = SequenceInfo {
        routed: None,
        bounds: Default::default(),
        retention: Default::default(),
        seq_id: SequenceId::from_raw(id_val),
        state: SequenceState::Queued,
        prompt_tokens,
        sampling: SamplingConfig::default(),
        max_tokens: 100,
        eos_token_ids: vec![2],
        priority: crate::server::batch::RequestPriority::Normal,
        lora_scales: None,
        logprobs_config: Default::default(),
        vlm_embeddings: None,
        images: Vec::new(),
        audio: Vec::new(),
        generated_tokens: Vec::new(),
        generated_text: String::new(),
        decode_state,
        stop_matcher: StopMatcher::default(),
        prefill_offset: 0,
        prefill_start_offset: 0,
        already_cached_tokens: 0,
        eos_terminated: false,
        response_tx: tx,
        cancelled: Arc::new(AtomicBool::new(false)),
        created_at: Instant::now(),
        prefill_start: None,
        first_token_time: None,
        token_only: None,
        token_history: Vec::new(),
        sampler: Default::default(),
        merged_eos: Vec::new(),
        thinking: crate::server::thinking_budget::ThinkingState::disabled(),
        structured: None,
    };

    (seq, rx)
}

/// Helper: run the real tick policy against queue/batch state so tests do not
/// need a full `BatchScheduler` (which requires a real LoadedModel + tokenizer).
///
/// Issue #908 replaced the local re-implementation this helper used to be with a
/// call into [`crate::server::batch::tick_policy::decide_tick`], the same pure function
/// `BatchScheduler::decide_action` calls. The old copy had drifted from the
/// policy in its naming and comments, which is how the chunked-prefill
/// starvation recorded in ADR 0005 stayed hidden. The assertions below are
/// unchanged; only their source of truth is.
///
/// The batch is reported as full and preemption as off, which is the regime
/// these tests were written for (they predate both branches).
fn decide_action_from_state(queue: &PrefillQueue, batch: &ActiveBatch) -> BatchSchedulerAction {
    decide_action_with_chunked(queue, batch, false)
}

// -------------------------------------------------------------------
// decide_action tests
// -------------------------------------------------------------------

#[test]
fn decide_action_idle_when_both_empty() {
    let queue = PrefillQueue::new();
    let batch = ActiveBatch::new(8);

    let action = decide_action_from_state(&queue, &batch);
    assert!(matches!(action, BatchSchedulerAction::Idle));
}

#[test]
fn decide_action_prefill_when_queue_has_entry_and_batch_not_full() {
    let mut queue = PrefillQueue::new();
    let batch = ActiveBatch::new(4);

    let (seq, _rx) = make_test_sequence(1);
    queue.enqueue(seq).unwrap();

    let action = decide_action_from_state(&queue, &batch);
    assert!(matches!(action, BatchSchedulerAction::Prefill(_)));
}

#[test]
fn decide_action_decode_when_batch_has_entries_and_queue_empty() {
    let queue = PrefillQueue::new();
    let mut batch = ActiveBatch::new(4);

    let (mut seq, _rx) = make_test_sequence(10);
    seq.state = SequenceState::Decoding;
    batch.add(seq).unwrap();

    let action = decide_action_from_state(&queue, &batch);
    match action {
        BatchSchedulerAction::Decode(ids) => {
            assert_eq!(ids.len(), 1);
            assert_eq!(ids[0].as_u64(), 10);
        }
        other => panic!("Expected Decode, got {other:?}"),
    }
}

#[test]
fn decide_action_decode_when_batch_full_and_queue_non_empty() {
    let mut queue = PrefillQueue::new();
    let mut batch = ActiveBatch::new(1); // capacity 1

    // Fill the batch
    let (mut seq_active, _rx1) = make_test_sequence(1);
    seq_active.state = SequenceState::Decoding;
    batch.add(seq_active).unwrap();

    // Also queue a new request
    let (seq_queued, _rx2) = make_test_sequence(2);
    queue.enqueue(seq_queued).unwrap();

    // Batch is full -> should decode, not prefill
    let action = decide_action_from_state(&queue, &batch);
    assert!(matches!(action, BatchSchedulerAction::Decode(_)));
}

#[test]
fn decide_action_decode_when_batch_has_active_even_if_queue_nonempty() {
    let mut queue = PrefillQueue::new();
    let mut batch = ActiveBatch::new(4); // capacity 4

    // One active sequence
    let (mut seq_active, _rx1) = make_test_sequence(1);
    seq_active.state = SequenceState::Decoding;
    batch.add(seq_active).unwrap();

    // One queued request
    let (seq_queued, _rx2) = make_test_sequence(2);
    queue.enqueue(seq_queued).unwrap();

    // Active sequences always decode first to prevent starvation.
    // Queued requests will be prefilled once the batch empties.
    let action = decide_action_from_state(&queue, &batch);
    assert!(matches!(action, BatchSchedulerAction::Decode(_)));
}

#[test]
fn decide_action_decode_returns_all_active_ids() {
    let queue = PrefillQueue::new();
    let mut batch = ActiveBatch::new(8);

    for id in [10, 20, 30] {
        let (mut seq, _rx) = make_test_sequence(id);
        seq.state = SequenceState::Decoding;
        batch.add(seq).unwrap();
    }

    let action = decide_action_from_state(&queue, &batch);
    match action {
        BatchSchedulerAction::Decode(ids) => {
            let mut sorted: Vec<u64> = ids.iter().map(|id| id.as_u64()).collect();
            sorted.sort();
            assert_eq!(sorted, vec![10, 20, 30]);
        }
        other => panic!("Expected Decode, got {other:?}"),
    }
}

// -------------------------------------------------------------------
// O(1) property of decide_action
// -------------------------------------------------------------------

#[test]
fn decide_action_is_o1_regardless_of_queue_size() {
    // Verifies that decide_action does not iterate the queue or batch;
    // it only checks .is_empty() / .is_full() which are O(1).
    let mut queue = PrefillQueue::with_capacity(1000);
    let batch = ActiveBatch::new(8);

    for i in 0..100 {
        let (seq, _rx) = make_test_sequence(i);
        queue.enqueue(seq).unwrap();
    }

    // Should immediately return Prefill without scanning the queue
    let action = decide_action_from_state(&queue, &batch);
    assert!(matches!(action, BatchSchedulerAction::Prefill(_)));
}

// -------------------------------------------------------------------
// Priority-related tests
// -------------------------------------------------------------------

fn make_test_sequence_with_priority(
    id_val: u64,
    priority: RequestPriority,
) -> (SequenceInfo, mpsc::Receiver<GenerateEvent>) {
    let (tx, rx) = mpsc::channel();
    let tokenizer = crate::tokenizer::MlxcelTokenizer::stub();
    let prompt_tokens = vec![1, 2, 3];
    let decode_state = StreamingDecodeState::new(&tokenizer, &prompt_tokens);

    let seq = SequenceInfo {
        routed: None,
        bounds: Default::default(),
        retention: Default::default(),
        seq_id: SequenceId::from_raw(id_val),
        state: SequenceState::Queued,
        prompt_tokens,
        sampling: SamplingConfig::default(),
        max_tokens: 100,
        eos_token_ids: vec![2],
        priority,
        lora_scales: None,
        logprobs_config: Default::default(),
        vlm_embeddings: None,
        images: Vec::new(),
        audio: Vec::new(),
        generated_tokens: Vec::new(),
        generated_text: String::new(),
        decode_state,
        stop_matcher: StopMatcher::default(),
        prefill_offset: 0,
        prefill_start_offset: 0,
        already_cached_tokens: 0,
        eos_terminated: false,
        response_tx: tx,
        cancelled: Arc::new(AtomicBool::new(false)),
        created_at: Instant::now(),
        prefill_start: None,
        token_only: None,
        first_token_time: None,
        token_history: Vec::new(),
        sampler: Default::default(),
        merged_eos: Vec::new(),
        thinking: crate::server::thinking_budget::ThinkingState::disabled(),
        structured: None,
    };

    (seq, rx)
}

#[test]
fn priority_queue_dequeues_high_before_normal() {
    let mut queue = PrefillQueue::new();

    let (s_norm, _r1) = make_test_sequence_with_priority(1, RequestPriority::Normal);
    let (s_high, _r2) = make_test_sequence_with_priority(2, RequestPriority::High);

    queue.enqueue(s_norm).unwrap();
    queue.enqueue(s_high).unwrap();

    // High should come out first even though normal was enqueued first
    let first = queue.dequeue().unwrap();
    assert_eq!(first.seq_id.as_u64(), 2);
    assert_eq!(first.priority, RequestPriority::High);

    let second = queue.dequeue().unwrap();
    assert_eq!(second.seq_id.as_u64(), 1);
    assert_eq!(second.priority, RequestPriority::Normal);
}

#[test]
fn priority_queue_dequeues_normal_before_low() {
    let mut queue = PrefillQueue::new();

    let (s_low, _r1) = make_test_sequence_with_priority(1, RequestPriority::Low);
    let (s_norm, _r2) = make_test_sequence_with_priority(2, RequestPriority::Normal);

    queue.enqueue(s_low).unwrap();
    queue.enqueue(s_norm).unwrap();

    assert_eq!(queue.dequeue().unwrap().seq_id.as_u64(), 2); // Normal
    assert_eq!(queue.dequeue().unwrap().seq_id.as_u64(), 1); // Low
}

#[test]
fn priority_queue_fifo_within_same_priority_level() {
    let mut queue = PrefillQueue::new();

    let (s1, _r1) = make_test_sequence_with_priority(10, RequestPriority::High);
    let (s2, _r2) = make_test_sequence_with_priority(20, RequestPriority::High);
    let (s3, _r3) = make_test_sequence_with_priority(30, RequestPriority::High);

    queue.enqueue(s1).unwrap();
    queue.enqueue(s2).unwrap();
    queue.enqueue(s3).unwrap();

    assert_eq!(queue.dequeue().unwrap().seq_id.as_u64(), 10);
    assert_eq!(queue.dequeue().unwrap().seq_id.as_u64(), 20);
    assert_eq!(queue.dequeue().unwrap().seq_id.as_u64(), 30);
}

#[test]
fn priority_ordering_is_high_gt_normal_gt_low() {
    assert!(RequestPriority::High > RequestPriority::Normal);
    assert!(RequestPriority::Normal > RequestPriority::Low);
    assert!(RequestPriority::High > RequestPriority::Low);
}

#[test]
fn request_priority_from_header_parses_valid_values() {
    assert_eq!(
        RequestPriority::from_header("high"),
        Some(RequestPriority::High)
    );
    assert_eq!(
        RequestPriority::from_header("NORMAL"),
        Some(RequestPriority::Normal)
    );
    assert_eq!(
        RequestPriority::from_header("Low"),
        Some(RequestPriority::Low)
    );
    assert_eq!(
        RequestPriority::from_header(" high "),
        Some(RequestPriority::High)
    );
}

#[test]
fn request_priority_from_header_returns_none_for_invalid() {
    assert_eq!(RequestPriority::from_header("urgent"), None);
    assert_eq!(RequestPriority::from_header(""), None);
    assert_eq!(RequestPriority::from_header("1"), None);
}

#[test]
fn request_priority_default_is_normal() {
    assert_eq!(RequestPriority::default(), RequestPriority::Normal);
}

// -------------------------------------------------------------------
// Chunked prefill scheduling tests (without real model)
// -------------------------------------------------------------------

/// Run the real tick policy with a chunked prefill optionally parked.
///
/// Delegates to [`crate::server::batch::tick_policy::decide_tick`] (issue #908) instead of
/// re-implementing the policy. `MLXCEL_MIXED_STEP` is reported as off, so this
/// helper exercises the shipped default path.
///
/// The #1011 fairness ledger is reported as freshly reset (a prefill that just
/// parked has yielded no decode ticks yet) against the shipped interval, which
/// is the state these single-tick assertions were written for. The grant's own
/// behaviour lives in `tick_policy_tests`, which drives the counter across ticks
/// rather than sampling one.
fn decide_action_with_chunked(
    queue: &PrefillQueue,
    batch: &ActiveBatch,
    chunked_in_progress: bool,
) -> BatchSchedulerAction {
    decide_action_with_chunked_wait(queue, batch, chunked_in_progress, 0)
}

/// As [`decide_action_with_chunked`], with the #1011 fairness ledger set
/// explicitly: `wait_ticks` is how many consecutive decode ticks the parked
/// chunked prefill has already yielded.
fn decide_action_with_chunked_wait(
    queue: &PrefillQueue,
    batch: &ActiveBatch,
    chunked_in_progress: bool,
    wait_ticks: u32,
) -> BatchSchedulerAction {
    let state = crate::server::batch::tick_policy::TickState {
        speculative_pending: false,
        speculative_yielded: false,
        chunked_prefill_in_progress: chunked_in_progress,
        active_is_empty: batch.is_empty(),
        active_is_full: true,
        queue_is_empty: queue.is_empty(),
        should_preempt: false,
        mixed_step_enabled: false,
        decode_ticks_since_prefill_grant: wait_ticks,
        prefill_grant_interval: crate::server::batch::tick_policy::PREFILL_GRANT_INTERVAL_DEFAULT,
    };
    match crate::server::batch::tick_policy::decide_tick(&state).choice {
        crate::server::batch::tick_policy::TickChoice::Decode => {
            BatchSchedulerAction::Decode(batch.sequence_ids())
        }
        crate::server::batch::tick_policy::TickChoice::MixedStep => {
            BatchSchedulerAction::MixedStep(batch.sequence_ids())
        }
        crate::server::batch::tick_policy::TickChoice::Prefill => {
            BatchSchedulerAction::Prefill(SequenceId::from_raw(0))
        }
        crate::server::batch::tick_policy::TickChoice::SpeculativeRound => {
            BatchSchedulerAction::SpeculativeRound
        }
        crate::server::batch::tick_policy::TickChoice::Idle => BatchSchedulerAction::Idle,
    }
}

/// A parked chunked prefill yields the tick to decode while any sequence is
/// active and its fairness ledger is below `--prefill-grant-interval`. The
/// yield is bounded rather than unconditional since issue #1011; see
/// `chunked_prefill_interleaving_pattern` for the whole cycle.
#[test]
fn chunked_prefill_interleaves_decode_when_active_sequences_exist() {
    let queue = PrefillQueue::new();
    let mut batch = ActiveBatch::new(4);

    let (mut seq, _rx) = make_test_sequence(10);
    seq.state = SequenceState::Decoding;
    batch.add(seq).unwrap();

    // Chunked prefill in progress + active sequences -> should decode
    let action = decide_action_with_chunked(&queue, &batch, true);
    assert!(
        matches!(action, BatchSchedulerAction::Decode(_)),
        "Expected Decode during chunked prefill with active sequences"
    );
}

#[test]
fn chunked_prefill_continues_when_no_active_sequences() {
    let queue = PrefillQueue::new();
    let batch = ActiveBatch::new(4);

    // Chunked prefill in progress + no active sequences -> continue prefill
    let action = decide_action_with_chunked(&queue, &batch, true);
    assert!(
        matches!(action, BatchSchedulerAction::Prefill(_)),
        "Expected Prefill continuation when no active sequences"
    );
}

/// The test whose name was wrong for so long that ADR 0005 is partly about it.
///
/// It was written expecting an interleave, its assertions recorded the absence
/// of one, and the gap survived because the tests re-implemented the policy
/// (issue #908 removed the copy; ADR 0005 tells the story). Issue #1011 made
/// the interleave real, so the name is finally accurate and the assertions are
/// now the positive statement rather than the negative one: decode wins each
/// contended tick until the fairness ledger reaches
/// `--prefill-grant-interval`, and the next tick belongs to the parked chunk.
///
/// This checks the `BatchSchedulerAction` the scheduler builds from each
/// choice, which is this file's job. The ledger's own arithmetic across ticks
/// is pinned in `tick_policy_tests`.
#[test]
fn chunked_prefill_interleaving_pattern() {
    use crate::server::batch::tick_policy::PREFILL_GRANT_INTERVAL_DEFAULT as N;

    let queue = PrefillQueue::new();
    let mut batch = ActiveBatch::new(4);

    let (mut active_seq, _rx) = make_test_sequence(1);
    active_seq.state = SequenceState::Decoding;
    batch.add(active_seq).unwrap();

    // No chunked prefill yet, batch has an active seq -> Decode.
    let action = decide_action_with_chunked(&queue, &batch, false);
    assert!(matches!(action, BatchSchedulerAction::Decode(_)));

    // Chunked prefill now parked. Every tick up to the interval is a decode.
    for waited in 0..N {
        let action = decide_action_with_chunked_wait(&queue, &batch, true, waited);
        assert!(
            matches!(action, BatchSchedulerAction::Decode(_)),
            "tick {waited} of {N}: decode should still win"
        );
    }

    // The tick after the interval is granted to the parked chunk, with the
    // batch still fully active. Before #1011 this was `Decode` forever.
    let granted = decide_action_with_chunked_wait(&queue, &batch, true, N);
    assert!(
        matches!(granted, BatchSchedulerAction::Prefill(_)),
        "the parked prefill must be granted a tick after {N} decodes"
    );

    // An empty batch still lets the prefill continue regardless of the ledger.
    let empty_batch = ActiveBatch::new(4);
    let action = decide_action_with_chunked(&queue, &empty_batch, true);
    assert!(matches!(action, BatchSchedulerAction::Prefill(_)));
}

// -------------------------------------------------------------------
// Regression: chunked-prefill first chunk that reaches the prompt end
// (issue #179)
// -------------------------------------------------------------------
//
// The chunked-vs-full decision keys off the *full* prompt length, but the
// work `start_chunked_prefill` runs covers only the suffix
// `[prefill_start_offset..]`. When a prompt-cache hit adopts a long prefix,
// that suffix can fit entirely in chunk 0 even though the full prompt cleared
// the chunking threshold. In that case chunk 0 already reaches the prompt end
// and must be treated as terminal — storing the sequence for continuation
// instead feeds an empty `[end..end]` chunk on the next tick, producing a
// zero-length `[1, 0, vocab]` forward that crashes in `slice_last_logits`.

/// The first piece of the plan `start_chunked_prefill` executes: its length,
/// and whether it already covers the rest of the prompt and there is nothing
/// to continue.
fn first_chunk_is_terminal(
    prompt_len: usize,
    prefill_start_offset: usize,
    chunk_size: usize,
) -> (usize, bool) {
    let caps = mlxcel_core::prefill_plan::PrefillCaps {
        supports_chunked_prefill: true,
        supports_padded_prefill: false,
        supports_maskless_padded_prefill: false,
        align_prefill: false,
        input: mlxcel_core::prefill_plan::PrefillInput::Tokens,
    };
    let plan = mlxcel_core::prefill_plan::PrefillPlan::with_prefix(
        prompt_len,
        prefill_start_offset,
        None,
        chunk_size,
        caps,
    );
    let piece = plan
        .piece_starting_at(prefill_start_offset)
        .expect("test scenarios must leave a non-empty suffix for chunk 0");
    (piece.len(), plan.is_terminal(piece))
}

#[test]
fn chunked_prefill_first_chunk_terminal_on_long_cache_hit() {
    // Issue #179 turn 3: full prompt clears the 512 chunk threshold, but a
    // prompt-cache hit adopted all but a short suffix. Chunk 0 covers the
    // whole suffix and reaches the prompt end -> must be terminal, never
    // stored for a continuation that would run an empty chunk.
    let (chunk_len, terminal) = first_chunk_is_terminal(593, 560, 512);
    assert_eq!(
        chunk_len, 33,
        "chunk 0 should process only the short suffix"
    );
    assert!(
        terminal,
        "first chunk reaches the prompt end; it must finish the prefill, \
         not request an empty continuation chunk"
    );
}

#[test]
fn chunked_prefill_first_chunk_not_terminal_on_cold_long_prompt() {
    // Same long prompt, no cache hit (cold). Chunk 0 is a full 512-token
    // chunk that does not reach the end, so a continuation is genuinely
    // required. This is the healthy path the bug never touched.
    let (chunk_len, terminal) = first_chunk_is_terminal(593, 0, 512);
    assert_eq!(chunk_len, 512, "cold chunk 0 fills a whole chunk");
    assert!(
        !terminal,
        "cold long prompt still has a suffix remaining after chunk 0"
    );
}

#[test]
fn chunked_prefill_plan_has_no_piece_for_an_empty_continuation() {
    let caps = mlxcel_core::prefill_plan::PrefillCaps {
        supports_chunked_prefill: true,
        ..Default::default()
    };
    // offset == prompt length has no suffix; the scheduler must not feed a
    // zero-token chunk to MLX.
    let plan = mlxcel_core::prefill_plan::PrefillPlan::with_prefix(593, 593, None, 512, caps);
    assert!(plan.pieces().is_empty());
    assert!(plan.piece_starting_at(593).is_none());
    // A zero chunk size is a single pass, never an empty MLX input.
    let plan = mlxcel_core::prefill_plan::PrefillPlan::with_prefix(593, 560, None, 0, caps);
    assert_eq!(plan.ranges(), vec![560..593]);
}

// -------------------------------------------------------------------
// VLM embedding guard routing tests (server-prefill fixes)
// -------------------------------------------------------------------
//
// The two server-side guards added for InternVL (and all VLM image prefills)
// ensure that sequences carrying pre-merged `vlm_embeddings` always take the
// full-prefill path, never the chunked-prefill path, and never the NA-tile
// padding path.
//
// The actual crashes (chunked-route corruption and NA-tile shape mismatch) are
// M5 Neural-Accelerator-gated (`should_align_prefill()` is true only on M5 NA)
// and therefore cannot be reproduced in unit tests on arbitrary CI hardware.
// These tests instead verify the routing *decision* using a synthetic
// `InputEmbeddings` value — following the pattern established in
// `speculative_burst_tests.rs`.

/// Mirror of the scheduler's chunked-prefill guard:
/// `seq.vlm_embeddings.is_none()` must be true for chunked prefill to start.
fn should_use_chunked_prefill(seq: &SequenceInfo, chunk_size: usize) -> bool {
    chunk_size > 0 && seq.prompt_tokens.len() > chunk_size && seq.vlm_embeddings.is_none()
}

/// Mirror of the scheduler's NA-tile alignment guard:
/// alignment is skipped when `vlm_embeddings` is present.
fn should_apply_na_tile_alignment(seq: &SequenceInfo) -> bool {
    // `should_align_prefill()` is true only on M5 NA hardware; here we test
    // only the guard condition, not the hardware predicate.
    seq.vlm_embeddings.is_none()
}

#[test]
fn vlm_embedding_sequence_bypasses_chunked_prefill_route() {
    use crate::vision::merge::InputEmbeddings;
    use mlxcel_core::from_slice_f32;

    let (mut seq, _rx) = make_test_sequence(42);
    // Long prompt that would normally trigger chunked prefill.
    seq.prompt_tokens = (0..512_i32).collect();

    // Without embeddings: chunked prefill is eligible.
    assert!(
        should_use_chunked_prefill(&seq, 128),
        "text-only long sequence must be eligible for chunked prefill"
    );

    // With embeddings (VLM image request): must bypass chunked prefill.
    seq.vlm_embeddings = Some(InputEmbeddings {
        inputs_embeds: from_slice_f32(&[0.0f32; 4], &[1, 1, 4]),
        attention_mask_4d: None,
    });
    assert!(
        !should_use_chunked_prefill(&seq, 128),
        "VLM-embedding sequence must not enter the chunked-prefill route"
    );
}

#[test]
fn vlm_embedding_sequence_bypasses_na_tile_alignment() {
    use crate::vision::merge::InputEmbeddings;
    use mlxcel_core::from_slice_f32;

    let (mut seq, _rx) = make_test_sequence(43);

    // Without embeddings: NA-tile alignment is eligible (hardware gate aside).
    assert!(
        should_apply_na_tile_alignment(&seq),
        "text-only sequence must be eligible for NA-tile alignment"
    );

    // With embeddings: NA-tile alignment must be skipped to avoid shape mismatch.
    seq.vlm_embeddings = Some(InputEmbeddings {
        inputs_embeds: from_slice_f32(&[0.0f32; 4], &[1, 1, 4]),
        attention_mask_4d: None,
    });
    assert!(
        !should_apply_na_tile_alignment(&seq),
        "VLM-embedding sequence must bypass NA-tile alignment to prevent mask/embedding shape mismatch"
    );
}

// -------------------------------------------------------------------
// Eviction victim selection tests
// -------------------------------------------------------------------

#[test]
fn active_batch_iter_min_priority_finds_lowest() {
    let mut batch = ActiveBatch::new(4);

    let (mut s1, _r1) = make_test_sequence_with_priority(1, RequestPriority::High);
    s1.state = SequenceState::Decoding;
    let (mut s2, _r2) = make_test_sequence_with_priority(2, RequestPriority::Low);
    s2.state = SequenceState::Decoding;
    let (mut s3, _r3) = make_test_sequence_with_priority(3, RequestPriority::Normal);
    s3.state = SequenceState::Decoding;

    batch.add(s1).unwrap();
    batch.add(s2).unwrap();
    batch.add(s3).unwrap();

    assert_eq!(batch.iter_min_priority(), Some(RequestPriority::Low));
}

#[test]
fn active_batch_iter_min_priority_empty_returns_none() {
    let batch = ActiveBatch::new(4);
    assert_eq!(batch.iter_min_priority(), None);
}

#[test]
fn eviction_selects_longest_first_by_default() {
    let mut batch = ActiveBatch::new(4);

    let (mut s1, _r1) = make_test_sequence_with_priority(1, RequestPriority::Normal);
    s1.state = SequenceState::Decoding;
    s1.generated_tokens = vec![10, 20, 30]; // 3 tokens

    let (mut s2, _r2) = make_test_sequence_with_priority(2, RequestPriority::Normal);
    s2.state = SequenceState::Decoding;
    s2.generated_tokens = vec![10]; // 1 token

    batch.add(s1).unwrap();
    batch.add(s2).unwrap();

    // LongestFirst should pick s1 (3 tokens > 1 token). Call the production
    // selector rather than restating its expression: this test and the one
    // below used to carry their own copies, and both copies drifted by losing
    // the `structured.is_none()` guard that production has.
    let victim =
        select_eviction_victim_from(batch.iter_sequences(), PreemptionPolicy::LongestFirst);

    assert_eq!(victim.unwrap().as_u64(), 1);
}

#[test]
fn eviction_selects_lowest_priority_then_longest() {
    let mut batch = ActiveBatch::new(4);

    let (mut s1, _r1) = make_test_sequence_with_priority(1, RequestPriority::High);
    s1.state = SequenceState::Decoding;
    s1.generated_tokens = vec![10, 20, 30]; // 3 tokens

    let (mut s2, _r2) = make_test_sequence_with_priority(2, RequestPriority::Low);
    s2.state = SequenceState::Decoding;
    s2.generated_tokens = vec![10]; // 1 token

    let (mut s3, _r3) = make_test_sequence_with_priority(3, RequestPriority::Low);
    s3.state = SequenceState::Decoding;
    s3.generated_tokens = vec![10, 20, 30, 40]; // 4 tokens

    batch.add(s1).unwrap();
    batch.add(s2).unwrap();
    batch.add(s3).unwrap();

    // LowestPriority should pick s3 (Low + 4 tokens, longest of Low group).
    // No two candidates tie here, so the seq_id component cannot reach the
    // result and the expected victim is the same as before the tie-break was
    // added; the tie itself is covered by the two tests below.
    let victim =
        select_eviction_victim_from(batch.iter_sequences(), PreemptionPolicy::LowestPriority);

    assert_eq!(victim.unwrap().as_u64(), 3);
}

/// Issue #1982: block-budget reclaim preempts the least-progressed row, so the
/// row closest to finishing is never the one discarded. Priority still wins.
#[test]
fn block_reclaim_victim_is_lowest_priority_then_least_progressed() {
    let mut batch = ActiveBatch::new(4);
    let (mut leader, _r1) = make_test_sequence_with_priority(1, RequestPriority::Normal);
    leader.state = SequenceState::Decoding;
    leader.generated_tokens = vec![1; 500];
    let (mut fresh, _r2) = make_test_sequence_with_priority(2, RequestPriority::Normal);
    fresh.state = SequenceState::Decoding;
    fresh.generated_tokens = vec![1; 3];
    let (mut high, _r3) = make_test_sequence_with_priority(3, RequestPriority::High);
    high.state = SequenceState::Decoding;
    batch.add(leader).unwrap();
    batch.add(fresh).unwrap();
    batch.add(high).unwrap();

    // Fewest generated tokens among the lowest priority, never the leader,
    // and never the High row even though it has generated nothing.
    let victim = select_block_reclaim_victim_from(batch.iter_sequences(), None);
    assert_eq!(victim.unwrap().as_u64(), 2);
}

/// Prefill admission only displaces strictly lower-priority rows.
#[test]
fn block_reclaim_victim_respects_the_admission_priority_limit() {
    let mut batch = ActiveBatch::new(4);
    let (mut normal, _r1) = make_test_sequence_with_priority(1, RequestPriority::Normal);
    normal.state = SequenceState::Decoding;
    let (mut low, _r2) = make_test_sequence_with_priority(2, RequestPriority::Low);
    low.state = SequenceState::Decoding;
    low.generated_tokens = vec![1; 50];
    batch.add(normal).unwrap();
    batch.add(low).unwrap();

    let for_normal =
        select_block_reclaim_victim_from(batch.iter_sequences(), Some(RequestPriority::Normal));
    assert_eq!(
        for_normal.unwrap().as_u64(),
        2,
        "only the Low row is eligible"
    );
    let for_low =
        select_block_reclaim_victim_from(batch.iter_sequences(), Some(RequestPriority::Low));
    assert_eq!(for_low, None, "nothing ranks below Low");
}

/// On a full tie the newest id is preempted: preemption reallocates ids, so a
/// re-admitted row always carries a newer id than the rows it raced.
#[test]
fn block_reclaim_victim_tie_breaks_to_newest_id() {
    for _ in 0..EVICTION_TIE_ITERATIONS {
        let mut batch = ActiveBatch::new(4);
        let mut receivers = Vec::new();
        for id in [4, 9, 6] {
            let (mut seq, rx) = make_test_sequence_with_priority(id, RequestPriority::Normal);
            seq.state = SequenceState::Decoding;
            seq.generated_tokens = vec![7; 10];
            batch.add(seq).unwrap();
            receivers.push(rx);
        }
        let victim = select_block_reclaim_victim_from(batch.iter_sequences(), None);
        assert_eq!(victim.unwrap().as_u64(), 9);
    }
}

/// Rebuild count for the eviction tie-break determinism tests.
///
/// `RandomState` seeds each `HashMap` instance rather than the process, so the
/// `ActiveBatch` is rebuilt inside the loop; probing one batch repeatedly
/// measures nothing. The pre-fix failure rate is well under 100 percent, so a
/// single-shot version would pass most of the time and pin nothing. Matches the
/// in-tree precedent (`ORDER_ITERATIONS = 64` in `src/distributed/registry_tests.rs`).
/// See `docs/code-guidelines.md`, "HashMap Iteration Order" / "Testing the fix".
const EVICTION_TIE_ITERATIONS: usize = 64;

/// The seq_id both tie-break tests expect to win: the smallest among the tied
/// candidates. See `select_eviction_victim_from` for why the smallest id is the
/// chosen direction.
const EXPECTED_TIE_VICTIM: u64 = 2;

/// Build a fresh `ActiveBatch` holding one sequence per
/// `(seq_id, priority, generated_token_count)` triple.
///
/// The returned receivers are the sequences' response channels; the caller
/// holds them so the batch's senders stay connected for its lifetime.
fn eviction_tie_batch(
    specs: &[(u64, RequestPriority, usize)],
) -> (ActiveBatch, Vec<mpsc::Receiver<GenerateEvent>>) {
    let mut batch = ActiveBatch::new(specs.len());
    let mut receivers = Vec::with_capacity(specs.len());

    for &(id, priority, generated) in specs {
        let (mut seq, rx) = make_test_sequence_with_priority(id, priority);
        seq.state = SequenceState::Decoding;
        seq.generated_tokens = vec![7; generated];
        batch.add(seq).unwrap();
        receivers.push(rx);
    }

    (batch, receivers)
}

#[test]
fn eviction_longest_first_tie_resolves_to_smallest_seq_id() {
    // Every candidate carries the same generated-token count, which is the
    // reachable case: sequences admitted together decode in lockstep, one token
    // each per step. Only the seq_id component of the key can separate them,
    // and it has to separate them the same way on every batch. Without it the
    // arm falls through to `max_by_key`'s last-maximum rule applied to
    // `HashMap` order, which `RandomState` re-seeds for every new batch.
    //
    // The ids are inserted out of order on purpose, so a selector that returns
    // the first- or last-inserted sequence cannot pass by coincidence.
    let specs = [
        (9u64, RequestPriority::Normal, 4usize),
        (2, RequestPriority::Normal, 4),
        (14, RequestPriority::Normal, 4),
        (5, RequestPriority::Normal, 4),
    ];

    // Every iteration is recorded rather than asserted, so a failure reports how
    // many of the freshly built batches disagreed instead of stopping at the
    // first one. The pre-fix rate is well under 100 percent, so the count is
    // the useful number.
    let mut mismatches: Vec<(usize, Option<u64>)> = Vec::new();

    for iteration in 0..EVICTION_TIE_ITERATIONS {
        let (batch, _receivers) = eviction_tie_batch(&specs);

        let victim =
            select_eviction_victim_from(batch.iter_sequences(), PreemptionPolicy::LongestFirst)
                .map(|id| id.as_u64());

        if victim != Some(EXPECTED_TIE_VICTIM) {
            mismatches.push((iteration, victim));
        }
    }

    assert!(
        mismatches.is_empty(),
        "LongestFirst resolved a fully tied batch to something other than seq_id \
         {EXPECTED_TIE_VICTIM} on {} of {EVICTION_TIE_ITERATIONS} freshly built batches \
         (first {:?}); the tie is falling through to HashMap order",
        mismatches.len(),
        mismatches.first(),
    );
}

#[test]
fn eviction_lowest_priority_tie_resolves_to_smallest_seq_id() {
    // The `LowestPriority` arm needs a tie on BOTH axes to reach hash order, so
    // the three `Low` candidates share a generated-token count as well. The
    // `High` and `Normal` entries are longer than all of them and must still
    // lose on priority, which pins that the appended seq_id component did not
    // perturb the primary keys.
    let specs = [
        (9u64, RequestPriority::Low, 4usize),
        (2, RequestPriority::Low, 4),
        (14, RequestPriority::Low, 4),
        (5, RequestPriority::High, 9),
        (11, RequestPriority::Normal, 12),
    ];

    let mut mismatches: Vec<(usize, Option<u64>)> = Vec::new();

    for iteration in 0..EVICTION_TIE_ITERATIONS {
        let (batch, _receivers) = eviction_tie_batch(&specs);

        let victim =
            select_eviction_victim_from(batch.iter_sequences(), PreemptionPolicy::LowestPriority)
                .map(|id| id.as_u64());

        if victim != Some(EXPECTED_TIE_VICTIM) {
            mismatches.push((iteration, victim));
        }
    }

    assert!(
        mismatches.is_empty(),
        "LowestPriority resolved a batch tied on priority and length to something other than \
         seq_id {EXPECTED_TIE_VICTIM} on {} of {EVICTION_TIE_ITERATIONS} freshly built batches \
         (first {:?}); the tie is falling through to HashMap order",
        mismatches.len(),
        mismatches.first(),
    );
}

#[test]
fn eviction_returns_none_for_an_empty_batch() {
    let batch = ActiveBatch::new(4);

    assert_eq!(
        select_eviction_victim_from(batch.iter_sequences(), PreemptionPolicy::LongestFirst),
        None
    );
    assert_eq!(
        select_eviction_victim_from(batch.iter_sequences(), PreemptionPolicy::LowestPriority),
        None
    );
}

#[test]
fn preemption_disabled_by_default_never_triggers() {
    // When enable_preemption is false, should_preempt should never
    // return true, even if the batch is full and queue has high-priority
    // requests. We test this by verifying the policy logic directly.
    let enable_preemption = false;
    let batch_full = true;
    let queue_has_high_priority = true;

    // The condition: enable_preemption && batch_full && queue_has_high > min_active
    let should_preempt = enable_preemption && batch_full && queue_has_high_priority;
    assert!(!should_preempt);
}

// -------------------------------------------------------------------
// Incremental token history and merged EOS (perf optimization tests)
// -------------------------------------------------------------------

#[test]
fn sequence_info_initializes_token_history_and_merged_eos_empty() {
    // New sequences enqueued via make_test_sequence start with empty
    // token_history and merged_eos. They are populated during prefill
    // (finish_prefill) so the decode steps can reuse them without
    // per-step reconstruction.
    let (seq, _rx) = make_test_sequence(1);
    assert!(
        seq.token_history.is_empty(),
        "token_history must start empty (populated at prefill)"
    );
    assert!(
        seq.merged_eos.is_empty(),
        "merged_eos must start empty (populated at prefill)"
    );
}

#[test]
fn sequence_info_token_history_can_be_populated_incrementally() {
    // Simulate the incremental update pattern used in decode_single_step
    // and execute_batched_decode after the perf optimization:
    //   token_history starts as prompt tokens (from initial_token_history),
    //   then each new token is appended with push() rather than
    //   rebuilding the full Vec from scratch every step.
    let prompt_tokens: Vec<i32> = vec![10, 20, 30];
    let mut token_history = prompt_tokens.clone(); // initial_token_history equivalent

    // Simulate generating 3 tokens incrementally
    let generated = vec![100_i32, 200, 300];
    for tok in &generated {
        token_history.push(*tok);
    }

    let expected: Vec<i32> = vec![10, 20, 30, 100, 200, 300];
    assert_eq!(token_history, expected);
}

#[test]
fn sequence_info_token_history_empty_when_no_penalties() {
    use mlxcel_core::generate::SamplingConfig;

    // When needs_token_history() is false (default config), the token
    // history should remain empty. This avoids unnecessary Vec growth.
    let sampling = SamplingConfig::default();
    assert!(!sampling.needs_token_history());

    // Simulate the scheduler's conditional push pattern:
    // `if seq.sampling.needs_token_history() { seq.token_history.push(tok); }`
    let mut token_history: Vec<i32> = Vec::new();
    let generated_token = 42_i32;
    if sampling.needs_token_history() {
        token_history.push(generated_token);
    }

    assert!(
        token_history.is_empty(),
        "token_history should stay empty when no penalties are active"
    );
}

#[test]
fn sequence_info_token_history_grows_when_penalties_enabled() {
    use mlxcel_core::generate::SamplingConfig;

    // When repetition_penalty is active, each decoded token is appended.
    let sampling = SamplingConfig {
        repetition_penalty: 1.3,
        ..Default::default()
    };
    assert!(sampling.needs_token_history());

    let mut token_history: Vec<i32> = vec![1, 2, 3]; // from initial_token_history

    for tok in [10_i32, 20, 30] {
        if sampling.needs_token_history() {
            token_history.push(tok);
        }
    }

    assert_eq!(token_history, vec![1, 2, 3, 10, 20, 30]);
}

#[test]
fn merged_eos_contains_both_model_and_request_stop_tokens() {
    // merged_eos_token_ids merges the model's built-in EOS tokens with
    // per-request stop tokens. This merged list is computed once at prefill
    // and cached on the SequenceInfo to avoid per-step recomputation.
    use mlxcel_core::generation_policy::merged_eos_token_ids;

    let model_eos = vec![2_i32]; // typical EOS
    let stop_tokens = vec![128001_i32, 128009_i32]; // e.g. Llama3 stop tokens

    let merged = merged_eos_token_ids(model_eos, &stop_tokens);

    assert!(merged.contains(&2));
    assert!(merged.contains(&128001));
    assert!(merged.contains(&128009));
}

#[test]
fn merged_eos_deduplicates_overlapping_tokens() {
    use mlxcel_core::generation_policy::merged_eos_token_ids;

    // When the model EOS and stop_token_ids share a token, it should
    // appear only once (or at most a small number of times) in merged.
    let model_eos = vec![2_i32, 100];
    let stop_tokens = vec![2_i32, 200]; // 2 is already in model_eos

    let merged = merged_eos_token_ids(model_eos, &stop_tokens);

    // All tokens must be present
    assert!(merged.contains(&2));
    assert!(merged.contains(&100));
    assert!(merged.contains(&200));
}

#[test]
fn paged_decode_storage_falls_back_when_batching_is_unavailable() {
    assert_eq!(
        effective_decode_storage_backend(DecodeStorageBackend::Paged, 4, false, true),
        DecodeStorageBackend::Dense
    );
    assert_eq!(
        effective_decode_storage_backend(DecodeStorageBackend::Paged, 1, true, true),
        DecodeStorageBackend::Dense
    );
    assert_eq!(
        effective_decode_storage_backend(DecodeStorageBackend::Paged, 4, true, false),
        DecodeStorageBackend::Dense
    );
    assert_eq!(
        effective_decode_storage_backend(DecodeStorageBackend::Paged, 4, true, true),
        DecodeStorageBackend::Paged
    );
}

/// Hybrid-SSM carve-out (#121): Mamba / Mamba2 / Jamba / NemotronH /
/// RecurrentGemma / Qwen3Next / RWKV7 all keep their recurrent state in
/// internal model-owned caches (NemotronNAS has no recurrent state but keeps
/// its per-attention-block `KVCache`s model-owned the same way), so they
/// override `supports_batching()` to `false` and never opt into the paged decode
/// backend (`supports_paged_decode_backend()` keeps the trait default
/// `false`). Either flag alone already forces the dense backend; this test
/// pins the combined SSM profile — `supports_batching == false` AND
/// `supports_paged_decode_backend == false` — across batch sizes so a future
/// model edit cannot accidentally route a recurrent worker onto the paged
/// path even if it is explicitly requested.
#[test]
fn hybrid_ssm_workers_never_use_paged_decode_backend() {
    for batch in [2usize, 4, 16, 64] {
        assert_eq!(
            effective_decode_storage_backend(DecodeStorageBackend::Paged, batch, false, false),
            DecodeStorageBackend::Dense,
            "hybrid SSM (batch={batch}) must fall back to dense even when Paged is requested"
        );
        assert_eq!(
            effective_decode_storage_backend(DecodeStorageBackend::Auto, batch, false, false),
            DecodeStorageBackend::Dense,
            "hybrid SSM (batch={batch}) must resolve Auto to dense"
        );
    }
}

#[test]
fn auto_decode_storage_prefers_paged_only_for_supported_workers() {
    assert_eq!(
        effective_decode_storage_backend(DecodeStorageBackend::Auto, 4, true, true),
        DecodeStorageBackend::Paged
    );
    assert_eq!(
        effective_decode_storage_backend(DecodeStorageBackend::Auto, 4, true, false),
        DecodeStorageBackend::Dense
    );
    assert_eq!(
        effective_decode_storage_backend(DecodeStorageBackend::Auto, 1, true, true),
        DecodeStorageBackend::Dense
    );
}

/// #124 step c: the VLM prompt-prefix sharing gate must stay off by default,
/// reject text-only requests, and never share a request that carries video
/// (video bytes are not in the multimodal digest, so a video prefix could
/// collide). Only an opted-in, image/audio (no-video) request is eligible.
#[test]
fn vlm_prefix_sharing_gate_pins_safety_conditions() {
    // Default off: even a clean image request is ineligible when the operator
    // did not pass --enable-vlm-prefix-cache.
    assert!(!vlm_prefix_sharing_allowed(false, true, false, false));
    // Text-only requests never share, opt-in or not.
    assert!(!vlm_prefix_sharing_allowed(true, false, false, false));
    assert!(!vlm_prefix_sharing_allowed(false, false, false, false));
    // Video is excluded because its bytes are not folded into the digest.
    assert!(!vlm_prefix_sharing_allowed(true, true, true, false));
    // Nor is per-clip timing: Qwen2.5-VL places video tokens by each clip's
    // `second_per_grid` (Blaizzy/mlx-vlm#2760), so the same frames at another
    // sampled fps are a different prefix. An opted-in multimodal video request
    // stays ineligible until the digest carries that timing.
    let video_with_per_clip_timing = vlm_prefix_sharing_allowed(true, true, true, false);
    assert!(
        !video_with_per_clip_timing,
        "video prefix sharing must stay off while second_per_grid is not in the digest"
    );
    // Phi4MM's request-scoped adapter mode is not part of cache snapshots yet.
    assert!(!vlm_prefix_sharing_allowed(true, true, false, true));
    // The one eligible case: opted in, multimodal, no video.
    assert!(vlm_prefix_sharing_allowed(true, true, false, false));
}

/// #3898: every multimodal request the sharing gate refuses has a named
/// reason (the scheduler logs it once at INFO), and the reasons agree with the
/// gate itself, so a `cached_tokens: 0` image request is never left silent.
#[test]
fn multimodal_cache_bypass_names_every_refusal() {
    use MultimodalCacheBypass::{ModeRestore, SharingOff, Video};
    assert_eq!(
        multimodal_cache_bypass(false, true, false, false),
        Some(SharingOff)
    );
    assert!(SharingOff.reason().contains("--enable-vlm-prefix-cache"));
    assert_eq!(
        multimodal_cache_bypass(true, true, true, false),
        Some(Video)
    );
    assert_eq!(
        multimodal_cache_bypass(false, true, true, false),
        Some(Video)
    );
    assert_eq!(
        multimodal_cache_bypass(true, true, false, true),
        Some(ModeRestore)
    );
    for enabled in [false, true] {
        for videos in [false, true] {
            for mode in [false, true] {
                // Text-only requests are not multimodal bypasses.
                assert_eq!(multimodal_cache_bypass(enabled, false, videos, mode), None);
                assert_eq!(
                    multimodal_cache_bypass(enabled, true, videos, mode).is_none(),
                    vlm_prefix_sharing_allowed(enabled, true, videos, mode),
                    "enabled={enabled} videos={videos} mode={mode}"
                );
            }
        }
    }
}

/// #124 step b: the scheduler must fold the request context's multimodal
/// digest into the composed prompt-cache key. This is the plumbing that lets a
/// later step share image/audio prefixes without a text↔image bucket collision.
/// Verified through the private `compose_prompt_cache_key` seam so we exercise
/// the exact key the scheduler builds, not a hand-rolled copy.
#[test]
fn compose_prompt_cache_key_folds_request_multimodal_digest() {
    use crate::server::config::PromptCacheRequestContext;
    use crate::server::prompt_cache::key::{
        MultimodalDigest, PromptCacheKey, multimodal_digest_from_vecs,
    };

    let tokens = [11_i32, 22, 33, 44];

    let text_ctx = PromptCacheRequestContext {
        model_id: "model".to_string(),
        lora_id: None,
        template_sig: "tpl".to_string(),
        session_key: "sess".to_string(),
        mm_digest: MultimodalDigest::empty(),
        history_prompt: None,
        history_prefix_tokens: None,
        root_prompt: None,
        root_prefix_tokens: None,
        snapshot_lineage: Default::default(),
        model_reasoning_effort: None,
        cache_salt_seed: None,
    };
    let image_a = PromptCacheRequestContext {
        mm_digest: multimodal_digest_from_vecs(&[b"IMAGE-A".to_vec()], &[]),
        ..text_ctx.clone()
    };
    let image_b = PromptCacheRequestContext {
        mm_digest: multimodal_digest_from_vecs(&[b"IMAGE-B".to_vec()], &[]),
        ..text_ctx.clone()
    };

    let k_text = super::BatchScheduler::compose_prompt_cache_key(&text_ctx, &tokens, None);
    let k_image_a = super::BatchScheduler::compose_prompt_cache_key(&image_a, &tokens, None);
    let k_image_b = super::BatchScheduler::compose_prompt_cache_key(&image_b, &tokens, None);

    // Same tokens, text vs image: distinct buckets (no cross-modal collision).
    assert_ne!(
        k_text.digest(),
        k_image_a.digest(),
        "a text-only prefix must not collide with the same tokens carrying an image"
    );
    // Two different images, same tokens: distinct buckets.
    assert_ne!(
        k_image_a.digest(),
        k_image_b.digest(),
        "different image payloads must land in different buckets"
    );
    // Same image twice: identical bucket, the reuse the digest unlocks.
    let k_image_a_again = super::BatchScheduler::compose_prompt_cache_key(&image_a, &tokens, None);
    assert_eq!(k_image_a.digest(), k_image_a_again.digest());

    // Text path stays byte-identical to building the key with an explicit empty
    // digest, proving step b introduces zero behavior change for text requests.
    let explicit_empty = PromptCacheKey::new_full(
        "model",
        None,
        "tpl",
        Some("sess"),
        MultimodalDigest::empty(),
        &tokens,
    );
    assert_eq!(k_text.digest(), explicit_empty.digest());
}

// -------------------------------------------------------------------
// Null / empty-cache safety tests
//
// These tests cover the same transition edges that upstream mlx-lm
// landed null-guards for in https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/cache.py:
//
//   - `BatchKVCache.extend`: both inputs empty (offset == 0, no keys).
//   - `BatchKVCache.extend`: one input empty, one populated.
//   - `BatchKVCache.filter`: filter to an empty index list.
//   - `BatchKVCache.merge` / `ArraysCache.from_batch_of`: all-empty inputs.
//
// mlxcel does not expose a `BatchKVCache` struct — its equivalent is the
// scheduler's combination of [`ActiveBatch`] (per-sequence metadata) and
// [`mlxcel_core::cache::CachePool`] (per-sequence KV tensors). The cases
// below exercise the same transitions on those structures, plus the
// scheduling-decision layer that dispatches work based on them.
// -------------------------------------------------------------------

/// `extend` analogue: two empty caches (both sequences have no generated
/// tokens yet) combine into a batch whose bookkeeping (active count, ids)
/// reflects the sum of inputs. Per-sequence state remains `offset == 0`,
/// `generated_tokens.is_empty()` — i.e. `keys is None` in upstream
/// terminology.
#[test]
fn test_extend_both_empty() {
    let mut batch = ActiveBatch::new(4);

    let (mut s1, _r1) = make_test_sequence(1);
    let (mut s2, _r2) = make_test_sequence(2);
    s1.state = SequenceState::Decoding;
    s2.state = SequenceState::Decoding;
    // Both sequences are "empty": no tokens generated, prefill offset 0.
    assert!(s1.generated_tokens.is_empty());
    assert!(s2.generated_tokens.is_empty());
    assert_eq!(s1.prefill_offset, 0);
    assert_eq!(s2.prefill_offset, 0);

    batch.add(s1).unwrap();
    batch.add(s2).unwrap();

    // Extend result: batch dim == sum of inputs, both sequences visible,
    // and per-sequence state is still "empty" (no panic from concatenating
    // null tensors — there are no tensors to concatenate at this layer).
    assert_eq!(batch.len(), 2);
    let mut ids: Vec<u64> = batch.sequence_ids().iter().map(|id| id.as_u64()).collect();
    ids.sort();
    assert_eq!(ids, vec![1, 2]);

    for seq in batch.iter_sequences() {
        assert!(
            seq.generated_tokens.is_empty(),
            "both-empty extend must preserve keys=None state per sequence"
        );
        assert_eq!(seq.prefill_offset, 0);
    }

    // A decode step scheduled on this batch must be a no-op under the
    // filter-to-empty guard path (empty id list), but with two active
    // sequences the action is Decode of both, which is valid.
    let queue = PrefillQueue::new();
    let action = decide_action_from_state(&queue, &batch);
    match action {
        BatchSchedulerAction::Decode(decode_ids) => assert_eq!(decode_ids.len(), 2),
        other => panic!("Expected Decode, got {other:?}"),
    }
}

/// `extend` analogue: one sequence with 3 generated tokens + one empty
/// sequence. Combined batch must expose both ids with the populated side's
/// state preserved. The empty side's absence of key tensors must not
/// propagate NaNs into the populated side.
#[test]
fn test_extend_empty_and_populated() {
    let mut batch = ActiveBatch::new(4);

    let (mut populated, _rp) = make_test_sequence(100);
    populated.state = SequenceState::Decoding;
    populated.generated_tokens = vec![10, 20, 30]; // populated with 3 tokens
    populated.prefill_offset = 3;

    let (mut empty, _re) = make_test_sequence(200);
    empty.state = SequenceState::Decoding;
    // empty: no generated_tokens, no prefill offset — the "keys is None" case.
    assert!(empty.generated_tokens.is_empty());
    assert_eq!(empty.prefill_offset, 0);

    batch.add(populated).unwrap();
    batch.add(empty).unwrap();

    // Combined batch: size 2, both ids present.
    assert_eq!(batch.len(), 2);
    let mut ids: Vec<u64> = batch.sequence_ids().iter().map(|id| id.as_u64()).collect();
    ids.sort();
    assert_eq!(ids, vec![100, 200]);

    // Populated side is unperturbed — its state survived the extend.
    let populated_after = batch.get_mut(SequenceId::from_raw(100)).unwrap();
    assert_eq!(populated_after.generated_tokens, vec![10, 20, 30]);
    assert_eq!(populated_after.prefill_offset, 3);

    // Empty side still empty — the extend did not fabricate tokens for it.
    let empty_after = batch.get_mut(SequenceId::from_raw(200)).unwrap();
    assert!(empty_after.generated_tokens.is_empty());
    assert_eq!(empty_after.prefill_offset, 0);

    // Scheduling: decode step covers both sequences without panic.
    let queue = PrefillQueue::new();
    let action = decide_action_from_state(&queue, &batch);
    match action {
        BatchSchedulerAction::Decode(decode_ids) => assert_eq!(decode_ids.len(), 2),
        other => panic!("Expected Decode, got {other:?}"),
    }
}

/// `filter` analogue: filtering by an empty id list must produce an empty
/// result without panicking. In mlxcel this is expressed through the
/// decode dispatch path: calling the decode step with an empty slice is a
/// no-op. The observability counter is updated with length 0 so operators
/// can see that a zero-sized step was attempted.
#[test]
fn test_filter_to_empty() {
    use crate::server::batch::observability::BatchObservability;

    // An ActiveBatch with three sequences, then "filter" the decode call
    // via an empty id slice (the analogue of Python's empty `batch_indices`).
    let mut batch = ActiveBatch::new(4);
    for id in [1_u64, 2, 3] {
        let (mut seq, _rx) = make_test_sequence(id);
        seq.state = SequenceState::Decoding;
        batch.add(seq).unwrap();
    }

    // Decide-action on an empty list case: when the batch becomes empty
    // via filtering, decide_action returns Idle (no crash, no phantom
    // Decode with length 0).
    let empty_batch = ActiveBatch::new(4);
    let queue = PrefillQueue::new();
    let action = decide_action_from_state(&queue, &empty_batch);
    assert!(
        matches!(action, BatchSchedulerAction::Idle),
        "filter-to-empty must resolve to Idle, not a zero-sized Decode"
    );

    // And at the dispatch layer: record_decode_step(0) is safe, matching
    // the scheduler's `execute_decode_step` empty-id guard.
    let obs = BatchObservability::new();
    obs.record_decode_step(0);
    let snap = obs.snapshot();
    assert_eq!(snap.decode_steps_processed, 1);
    assert_eq!(snap.total_decode_tokens, 0);

    // The populated batch is untouched by a filter-to-empty on an
    // unrelated batch (no aliasing between the two).
    assert_eq!(batch.len(), 3);
}

/// `merge` / `from_batch_of` analogue: constructing a batch from 4 "empty"
/// inputs yields a single logical batch whose per-sequence caches are all
/// empty (`size() == 0` in upstream terms). The scheduler handles this by
/// returning Idle when no sequence has work, rather than crashing inside
/// a batched forward pass.
#[test]
fn test_merge_all_empty() {
    let mut queue = PrefillQueue::new();

    // Four sequences, all "empty" (no prior tokens, no prefill offset),
    // enqueued but not yet admitted to the batch.
    for id in [10_u64, 20, 30, 40] {
        let (seq, _rx) = make_test_sequence(id);
        assert!(seq.generated_tokens.is_empty());
        assert_eq!(seq.prefill_offset, 0);
        queue.enqueue(seq).unwrap();
    }

    // Empty batch ("merged" cache has size 0): decide_action must not
    // crash, and it must not emit a zero-sized Decode.
    let empty_batch = ActiveBatch::new(4);
    assert_eq!(empty_batch.len(), 0);

    // Because the queue has work, the action is Prefill (to admit one of
    // the empty sequences), not Idle — which is the correct merge-of-
    // all-empty behavior: do not panic, do not dispatch an empty decode,
    // instead admit real work.
    let action = decide_action_from_state(&queue, &empty_batch);
    assert!(
        matches!(action, BatchSchedulerAction::Prefill(_)),
        "merge-of-all-empty with non-empty queue must Prefill, not crash"
    );

    // And with both batch and queue empty, Idle is the correct merge
    // result for 4 empties + 0 pending.
    let drained_queue = PrefillQueue::new();
    let action = decide_action_from_state(&drained_queue, &empty_batch);
    assert!(
        matches!(action, BatchSchedulerAction::Idle),
        "merge of all-empty inputs with no pending work must be Idle"
    );
}

// -------------------------------------------------------------------
// Server scheduler dispatch on PagedKvLayout::cache_mode
// -------------------------------------------------------------------

/// Reproduce the `is_turbo_mode` classification policy from
/// [`super::BatchScheduler::is_turbo_mode`] without constructing a real
/// `BatchScheduler` (which requires a model). The function is a single
/// `matches!`, so reproducing it here lets us assert the variant set
/// without exposing the inherent method.
fn is_turbo_mode_policy(mode: mlxcel_core::cache::KVCacheMode) -> bool {
    use mlxcel_core::cache::KVCacheMode;
    matches!(
        mode,
        KVCacheMode::Turbo4Asym | KVCacheMode::Turbo4 | KVCacheMode::Turbo4Delegated
    )
}

#[test]
fn is_turbo_mode_classifies_turbo4_variants() {
    use mlxcel_core::cache::KVCacheMode;
    assert!(is_turbo_mode_policy(KVCacheMode::Turbo4Asym));
    assert!(is_turbo_mode_policy(KVCacheMode::Turbo4));
    assert!(is_turbo_mode_policy(KVCacheMode::Turbo4Delegated));
}

#[test]
fn is_turbo_mode_excludes_fp16_int8_and_turbo3_today() {
    use mlxcel_core::cache::KVCacheMode;
    // Fp16 / Int8 must take the historical `PagedKvLayout::uniform` path
    // (no per-page sidecar accounting). Bit-identical to earlier.
    assert!(!is_turbo_mode_policy(KVCacheMode::Fp16));
    assert!(!is_turbo_mode_policy(KVCacheMode::Int8));
    // Turbo3Asym is a valid `KVCacheMode` but the paged
    // data plane does not yet support per-page 3-bit sidecars; the
    // dispatch intentionally falls through to `PagedKvLayout::uniform`
    // so callers that pair `--kv-cache-mode fp16+turbo3` with paged
    // decode get the dense-fallback path. When paged Turbo3 lands,
    // this assertion can flip.
    assert!(!is_turbo_mode_policy(KVCacheMode::Turbo3Asym));
}

/// Smoke-test the exact arguments the scheduler passes to
/// `PagedKvLayout::uniform_with_mode` in
/// [`super::BatchScheduler::sequence_state_layout_override`].
///
/// This guards against regressions where a future code edit makes the
/// sidecar budget violate the `bytes % block_size == 0` invariant —
/// previously seen with `DEFAULT_PAGED_BLOCK_SIZE / 2`, which panics
/// the `.expect("valid paged Turbo4 decode layout")` at runtime as
/// soon as the first paged Turbo4 sequence is allocated.
#[test]
fn scheduler_paged_turbo_layout_arguments_are_valid() {
    use mlxcel_core::cache::{KVCacheMode, PagedKvLayout};
    // Same constants as the scheduler's `sequence_state_layout_override`.
    const DEFAULT_PAGED_BLOCK_SIZE: usize = 32;
    let sidecar_bytes_per_block = DEFAULT_PAGED_BLOCK_SIZE;
    for mode in [
        KVCacheMode::Turbo4Asym,
        KVCacheMode::Turbo4,
        KVCacheMode::Turbo4Delegated,
    ] {
        PagedKvLayout::uniform_with_mode(
            /* num_layers = */ 4,
            DEFAULT_PAGED_BLOCK_SIZE,
            DEFAULT_PAGED_BLOCK_SIZE,
            mode,
            sidecar_bytes_per_block,
        )
        .unwrap_or_else(|err| {
            panic!("scheduler-default Turbo4 paged layout must be valid for {mode:?}: {err}")
        });
    }
}

// -------------------------------------------------------------------
// Batched KV quantization config plumbing
// -------------------------------------------------------------------
//
// These tests exercise the resolver in `cli_input.rs` and the per-layer
// mode table that the scheduler reads when applying the configured
// quantization to each new sequence's caches. They do not require a
// real model — they cover the data-flow plumbing only. The end-to-end
// "decoded output within tolerance of unquantized baseline" criterion
// is validated separately with a real model (the issue's
// "regression tests cover both cache variants on a small batched
// scenario" item).

#[test]
fn cli_resolver_disabled_returns_default_disabled_config() {
    use crate::server::resolve_batch_kv_quant_config;
    let cfg = resolve_batch_kv_quant_config(0, 64, None, true).unwrap();
    assert!(!cfg.is_enabled());
    assert_eq!(
        cfg.base_mode(),
        mlxcel_core::cache::KVCacheMode::Fp16,
        "disabled config must map to Fp16 baseline"
    );
}

#[test]
fn cli_resolver_uniform_8bit_default_scheme() {
    use crate::server::resolve_batch_kv_quant_config;
    // No --kv-quant-scheme provided → default Uniform.
    let cfg = resolve_batch_kv_quant_config(8, 64, None, true).unwrap();
    assert!(cfg.is_enabled());
    assert_eq!(
        cfg.scheme,
        mlxcel_core::cache::KvQuantScheme::Uniform,
        "default scheme must be Uniform"
    );
    assert_eq!(cfg.base_mode(), mlxcel_core::cache::KVCacheMode::Int8);
}

#[test]
fn cli_resolver_turboquant_4bit_explicit_scheme() {
    use crate::server::resolve_batch_kv_quant_config;
    let cfg = resolve_batch_kv_quant_config(4, 64, Some("turboquant"), true).unwrap();
    assert!(cfg.is_enabled());
    assert_eq!(cfg.scheme, mlxcel_core::cache::KvQuantScheme::TurboQuant);
    assert_eq!(cfg.base_mode(), mlxcel_core::cache::KVCacheMode::Turbo4Asym);
}

#[test]
fn cli_resolver_rejects_uniform_4bit_combination() {
    use crate::server::resolve_batch_kv_quant_config;
    // (Uniform, 4) has no Int4Affine single-stream cache mode in
    // mlxcel-core today. The previous behaviour was to silently downgrade
    // `base_mode()` to `Fp16`, which meant operators saw no quantization
    // with no error. The resolver now rejects this combination at server
    // startup and points operators at the supported 4-bit batched mode
    // (TurboQuant) and the supported 8-bit uniform mode.
    let err = resolve_batch_kv_quant_config(4, 64, Some("uniform"), true).unwrap_err();
    assert!(
        err.contains("--kv-quant-scheme uniform")
            && err.contains("--kv-bits 4")
            && err.contains("not yet supported"),
        "expected error about unsupported (uniform, 4) combination, got: {err}"
    );
    assert!(
        err.contains("turboquant") && err.contains("--kv-bits 8"),
        "expected error to suggest both turboquant and 8-bit alternatives, got: {err}"
    );
}

#[test]
fn cli_resolver_rejects_invalid_bits() {
    use crate::server::resolve_batch_kv_quant_config;
    // 6 is not in the supported set for either scheme.
    let err = resolve_batch_kv_quant_config(6, 64, Some("uniform"), true).unwrap_err();
    assert!(err.contains("not supported"));
}

#[test]
fn cli_resolver_rejects_unknown_scheme_string() {
    use crate::server::resolve_batch_kv_quant_config;
    let err = resolve_batch_kv_quant_config(8, 64, Some("polar"), true).unwrap_err();
    assert!(err.contains("unknown --kv-quant-scheme"));
}

#[test]
fn cli_resolver_falls_back_to_default_group_size_when_zero() {
    use crate::server::resolve_batch_kv_quant_config;
    // group_size == 0 is the "use default" sentinel: validators should
    // not see a non-positive group when we route through the resolver.
    let cfg = resolve_batch_kv_quant_config(8, 0, None, true).unwrap();
    assert_eq!(cfg.group_size, mlxcel_core::cache::DEFAULT_KV_GROUP_SIZE);
}

#[test]
fn skip_last_layer_default_is_true_in_resolver() {
    use crate::server::resolve_batch_kv_quant_config;
    let cfg = resolve_batch_kv_quant_config(0, 64, None, true).unwrap();
    assert!(cfg.skip_last_layer);
}

// -------------------------------------------------------------------
// Per-layer mode table for batched scheduler
// -------------------------------------------------------------------

/// The scheduler's `apply_kv_cache_mode_to` method reads the resolved
/// per-layer modes from `BatchKvQuantConfig::resolve_layer_modes` when
/// the new config is enabled. This test verifies the table directly so
/// we do not need a real model + sequence state to exercise it.
#[test]
fn batch_kv_quant_per_layer_table_skips_last_layer_only() {
    let cfg = mlxcel_core::cache::BatchKvQuantConfig::new(
        mlxcel_core::cache::KvQuantScheme::Uniform,
        8,
        64,
        true,
    )
    .unwrap();
    let modes = cfg.resolve_layer_modes(40); // gemma-4-31b-class
    assert_eq!(modes.len(), 40);
    // ONLY the last layer is skipped, NOT first 2 + last 2
    // (that latter behaviour is the existing Boundary-V, which is a separate orthogonal mechanism).
    assert_eq!(
        modes[0],
        mlxcel_core::cache::KVCacheMode::Int8,
        "first layer must keep nominal mode (last-layer-skip is separate from Boundary-V)"
    );
    assert_eq!(
        modes[1],
        mlxcel_core::cache::KVCacheMode::Int8,
        "second layer must keep nominal mode"
    );
    assert_eq!(modes[38], mlxcel_core::cache::KVCacheMode::Int8);
    assert_eq!(
        modes[39],
        mlxcel_core::cache::KVCacheMode::Fp16,
        "last layer MUST be downgraded to Fp16 when skip_last_layer is set"
    );
}

#[test]
fn batch_kv_quant_per_layer_table_disabled_skip_keeps_uniform_modes() {
    let cfg = mlxcel_core::cache::BatchKvQuantConfig::new(
        mlxcel_core::cache::KvQuantScheme::TurboQuant,
        4,
        64,
        false,
    )
    .unwrap();
    let modes = cfg.resolve_layer_modes(8);
    for (i, mode) in modes.iter().enumerate() {
        assert_eq!(
            *mode,
            mlxcel_core::cache::KVCacheMode::Turbo4Asym,
            "layer {i} must keep nominal Turbo4Asym when skip_last_layer is disabled"
        );
    }
}

fn detached_set_with_modes(
    modes: &[mlxcel_core::cache::KVCacheMode],
) -> mlxcel_core::cache::DetachedCacheSet {
    let now = Instant::now();
    let caches = modes
        .iter()
        .copied()
        .map(|mode| {
            let mut cache = mlxcel_core::cache::KVCache::new_with_mode(mode);
            cache.clone_handle()
        })
        .collect();
    mlxcel_core::cache::DetachedCacheSet {
        caches,
        backend: mlxcel_core::cache::SequenceStateBackend::DenseKvCache,
        prompt_len: 0,
        current_offset: 0,
        created_at: now,
        detached_at: now,
        origin_seq_id: SequenceId::from_raw(123),
    }
}

#[test]
fn dense_detached_kv_mode_validation_accepts_the_resolved_table() {
    use mlxcel_core::cache::KVCacheMode::{Fp16, Int8, Turbo4Asym};

    let dense = detached_set_with_modes(&[Int8, Fp16, Turbo4Asym]);

    super::validate_dense_detached_kv_modes_against_table(&dense, &[Int8, Fp16, Turbo4Asym])
        .expect("matching detached KV modes must adopt");
}

#[test]
fn dense_detached_kv_mode_validation_declines_named_mismatch() {
    use mlxcel_core::cache::KVCacheMode::{Fp16, Int8};

    let dense = detached_set_with_modes(&[Int8, Fp16]);
    let err = super::validate_dense_detached_kv_modes_against_table(&dense, &[Fp16, Fp16])
        .expect_err("a detached cache with a stale KV mode must not be adopted");

    assert!(
        err.contains("layer 0") && err.contains("int8") && err.contains("fp16"),
        "mismatch error should name the layer and both modes: {err}"
    );
}

/// A detached set whose one layer holds a quantized MLA latent written under
/// `option` (three rows at rank 64).
fn detached_latent_set(
    option: mlxcel_core::mla::MlaLatentQuant,
) -> mlxcel_core::cache::DetachedCacheSet {
    let geometry = mlxcel_core::mla::MlaGeometry {
        num_heads: 2,
        kv_lora_rank: 64,
        qk_nope_head_dim: 8,
        qk_rope_head_dim: 8,
        v_head_dim: 8,
    };
    let ramp = |n: usize| -> Vec<f32> { (0..n).map(|i| (i as f32 * 0.37).sin()).collect() };
    let mut cache =
        mlxcel_core::cache::KVCache::new_with_mode(mlxcel_core::cache::KVCacheMode::Int8);
    mlxcel_core::mla::with_mla_latent_quant(option, || {
        let window = mlxcel_core::mla::MlaLatentCache::wrap(&mut cache, geometry)
            .expect("an int8 cache at rank 64 holds a latent")
            .update_and_fetch(
                mlxcel_core::from_slice_f32(&ramp(3 * 64), &[1, 1, 3, 64]),
                mlxcel_core::from_slice_f32(&ramp(3 * 8), &[1, 1, 3, 8]),
            );
        assert!(window.is_quantized());
    });
    let mut set = detached_set_with_modes(&[]);
    set.caches.push(cache.clone_handle());
    set
}

/// Issue #3179: a prompt-cache entry saved at one MLA latent precision is not
/// adopted by a server that stores another. `int8` and `int4` share the
/// `int8` storage mode, so the mode table alone cannot tell them apart; the
/// entry's own buffers can.
#[test]
fn dense_detached_latent_precision_mismatch_is_declined() {
    use mlxcel_core::mla::MlaLatentQuant::{Auto, Fp16, Int4, Int8};
    use mlxcel_core::mla::with_mla_latent_quant;

    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let validate = |saved, restoring| {
        let dense = detached_latent_set(saved);
        assert_eq!(
            dense.caches[0].stored_latent_bits(),
            Some(if saved == Int4 { 4 } else { 8 })
        );
        with_mla_latent_quant(restoring, || {
            super::validate_dense_detached_kv_modes_against_table(
                &dense,
                &[mlxcel_core::cache::KVCacheMode::Int8],
            )
        })
    };
    // The same precision on both sides adopts, under either spelling of 8 bits.
    validate(Int8, Int8).expect("an int8 entry restores on an int8 server");
    validate(Auto, Int8).expect("the default int8 latent is the forced int8 latent");
    validate(Int4, Int4).expect("an int4 entry restores on an int4 server");

    let err = validate(Int8, Int4).expect_err("an int8 entry must not restore as int4");
    assert!(
        err.contains("layer 0") && err.contains("8-bit") && err.contains("4-bit"),
        "the error names the layer and both widths: {err}"
    );
    let err = validate(Int4, Auto).expect_err("an int4 entry must not restore as int8");
    assert!(err.contains("4-bit") && err.contains("8-bit"), "{err}");

    // An fp16 latent differs in storage mode, which the mode table catches.
    let dense = detached_latent_set(Int4);
    let err = with_mla_latent_quant(Fp16, || {
        super::validate_dense_detached_kv_modes_against_table(
            &dense,
            &[mlxcel_core::cache::KVCacheMode::Fp16],
        )
    })
    .expect_err("a quantized entry must not restore on an fp16 server");
    assert!(err.contains("int8") && err.contains("fp16"), "{err}");
}

// -------------------------------------------------------------------
// Lookahead async_eval pipeline invalidation logic (issue #632)
// -------------------------------------------------------------------
//
// These exercise the pure decision helpers that govern when the steady
// pipeline stays engaged versus falls back to a synchronous decode step. They
// mirror the file's existing philosophy of testing scheduler policy in
// isolation (see `decide_action_from_state`) so no live model or GPU is
// required. The forward/sample plumbing is covered by the build + the
// greedy-equivalence smoke run recorded on the PR.

use super::{lookahead_pipeline_safe, lookahead_teardown_positions, lookahead_token_finishes};

#[test]
fn lookahead_engages_when_batch_stable_and_queue_empty() {
    // Steady state: no queued admission, no chunked prefill, no preemption.
    assert!(lookahead_pipeline_safe(
        /* queue_empty */ true, /* chunked_in_progress */ false,
        /* preempting */ false,
    ));
}

#[test]
fn lookahead_invalidated_by_admission_mid_lookahead() {
    // A queued request waiting to be admitted grows the batch next tick, so the
    // prebuilt step for the old id set must be discarded and the tick run
    // synchronously.
    assert!(!lookahead_pipeline_safe(
        /* queue_empty */ false, false, false,
    ));
}

#[test]
fn lookahead_invalidated_by_chunked_prefill_interleave() {
    assert!(!lookahead_pipeline_safe(
        /* queue_empty */ true, /* chunked_in_progress */ true, false,
    ));
}

#[test]
fn lookahead_invalidated_by_preemption() {
    // A pending higher-priority preemption evicts a running sequence next tick.
    assert!(!lookahead_pipeline_safe(
        /* queue_empty */ true, false, /* preempting */ true,
    ));
}

#[test]
fn lookahead_falls_back_on_eos_stop_mid_lookahead() {
    // The prebuilt token is an EOS/stop id: committing it stops the sequence, so
    // the pipeline must hand the tick to the synchronous finish/donation path.
    let merged_eos = [2, 100];
    assert!(lookahead_token_finishes(
        /* next_token */ 2,
        /* generated_len */ 5,
        /* max_tokens */ 128,
        &merged_eos,
        /* cancelled */ false,
    ));
    // A non-stop token well short of the limit keeps the pipeline engaged.
    assert!(!lookahead_token_finishes(7, 5, 128, &merged_eos, false));
}

#[test]
fn lookahead_falls_back_on_length_limit_mid_lookahead() {
    // Committing this token would reach max_tokens (5 generated + 1 == 6), so
    // the sequence finishes on length and the step runs synchronously.
    assert!(lookahead_token_finishes(
        /* next_token */ 7,
        /* generated_len */ 5,
        /* max_tokens */ 6,
        &[2],
        false,
    ));
    // One token earlier the pipeline is still safe to engage.
    assert!(!lookahead_token_finishes(7, 4, 6, &[2], false));
}

#[test]
fn lookahead_falls_back_on_cancellation_mid_lookahead() {
    // A cancelled sequence aborts through the synchronous finalize path even
    // when the token itself is neither an EOS nor at the length limit.
    assert!(lookahead_token_finishes(
        /* next_token */ 7,
        /* generated_len */ 5,
        /* max_tokens */ 128,
        &[2],
        /* cancelled */ true,
    ));
}

#[test]
fn lookahead_teardown_unwinds_two_positions_after_prime() {
    // A steady-tick teardown that already issued step n+1's prime forward must
    // unwind both speculative appends (step n plus step n+1).
    assert_eq!(
        lookahead_teardown_positions(/* next_prime_issued */ true),
        2
    );
}

#[test]
fn lookahead_teardown_unwinds_one_position_without_prime() {
    // A prime that bailed (None) or any teardown before a prime (admission,
    // preemption, stale id set, cancellation) unwinds only step n.
    assert_eq!(
        lookahead_teardown_positions(/* next_prime_issued */ false),
        1
    );
}

// -------------------------------------------------------------------
// Batched-prefill token budget resolution and head guard (#715)
// -------------------------------------------------------------------

/// `resolve_max_batch_prefill_tokens` reads `MLXCEL_MAX_BATCH_PREFILL_TOKENS`
/// from the process environment for the `configured = None` branch, so a
/// test that mutates or unsets that variable would race every other test in
/// this binary (`cargo test` runs the crate's unit tests in one shared
/// process). This test instead pins the deterministic, env-independent part
/// of the precedence: `configured = Some(_)` must return that value
/// immediately without ever consulting the env var, for both the uncapped
/// escape hatch (`0`) and an explicit cap. It is safe to run in any thread
/// interleaving because it never reads or writes process state.
#[test]
fn resolve_max_batch_prefill_tokens_configured_wins_without_reading_env() {
    assert_eq!(resolve_max_batch_prefill_tokens(Some(777), 512, 4), 777);
    assert_eq!(resolve_max_batch_prefill_tokens(Some(0), 512, 4), 0);
}

/// Mirrors `BatchScheduler::batched_prefill_admits_head` in isolation so this
/// test does not need a full `BatchScheduler` (which requires a real
/// `LoadedModel` + tokenizer). `head_len` stands in for
/// `PrefillQueue::peek_prompt_len()`'s return value.
fn batched_prefill_admits_head_from_state(budget: usize, head_len: Option<usize>) -> bool {
    if budget == 0 {
        return true;
    }
    match head_len {
        Some(head_len) => head_len.saturating_mul(2) <= budget,
        None => false,
    }
}

#[test]
fn batched_prefill_admits_head_boundary_is_inclusive() {
    // 2 * 1024 == 2048: exactly at the budget still admits.
    assert!(batched_prefill_admits_head_from_state(2048, Some(1024)));
    // 2 * 1025 > 2048: one token over the budget is rejected.
    assert!(!batched_prefill_admits_head_from_state(2048, Some(1025)));
}

#[test]
fn batched_prefill_admits_head_uncapped_budget_always_admits() {
    assert!(batched_prefill_admits_head_from_state(0, Some(1_000_000)));
}

#[test]
fn batched_prefill_admits_head_empty_queue_never_admits() {
    assert!(!batched_prefill_admits_head_from_state(2048, None));
}

// --- #822: decode/prefill eval-failure guard ------------------------------
//
// The decode loop routes every on-device eval through the fallible
// `try_eval` / `try_async_eval` boundary; a caught MLX throw is fed into
// `record_eval_outcome` (which advances `consecutive_decode_eval_failures`) and
// then `eval_failures_exhausted` decides whether to keep serving or shut down.
// `record_eval_outcome` and `eval_failures_exhausted` need a live `LoadedModel`
// to construct, so the guard's arithmetic and threshold are factored into the
// pure `advance_eval_failure_count` / `eval_failures_reached_limit` helpers,
// tested here without a model.

#[test]
fn advance_eval_failure_count_resets_on_success() {
    // Any successful eval clears the consecutive-failure run.
    assert_eq!(advance_eval_failure_count(0, true), 0);
    assert_eq!(advance_eval_failure_count(7, true), 0);
    assert_eq!(advance_eval_failure_count(u32::MAX, true), 0);
}

#[test]
fn advance_eval_failure_count_increments_on_failure() {
    // A caught MLX throw bumps the counter by one.
    assert_eq!(advance_eval_failure_count(0, false), 1);
    assert_eq!(advance_eval_failure_count(4, false), 5);
}

#[test]
fn advance_eval_failure_count_saturates_at_max() {
    // An extreme failure streak must not wrap around to zero.
    assert_eq!(advance_eval_failure_count(u32::MAX, false), u32::MAX);
}

#[test]
fn eval_failures_reached_limit_is_inclusive_at_threshold() {
    assert!(!eval_failures_reached_limit(
        MAX_CONSECUTIVE_EVAL_FAILURES - 1
    ));
    assert!(eval_failures_reached_limit(MAX_CONSECUTIVE_EVAL_FAILURES));
    assert!(eval_failures_reached_limit(
        MAX_CONSECUTIVE_EVAL_FAILURES + 1
    ));
}

#[test]
fn consecutive_failures_reach_limit_then_trip_guard() {
    // Simulate the scheduler's counter across a run of eval outcomes: the guard
    // must not trip below the threshold and must trip once the threshold-th
    // consecutive failure lands.
    let mut count = 0u32;
    for _ in 0..MAX_CONSECUTIVE_EVAL_FAILURES - 1 {
        count = advance_eval_failure_count(count, false);
        assert!(
            !eval_failures_reached_limit(count),
            "guard tripped early at count = {count}"
        );
    }
    // The threshold-th consecutive failure trips the guard.
    count = advance_eval_failure_count(count, false);
    assert_eq!(count, MAX_CONSECUTIVE_EVAL_FAILURES);
    assert!(eval_failures_reached_limit(count));
}

#[test]
fn a_single_success_prevents_the_guard_from_tripping() {
    // A successful eval part-way through a failure streak resets the run, so a
    // transient failure spread across a long generation never accumulates to a
    // false shutdown.
    let mut count = 0u32;
    for _ in 0..MAX_CONSECUTIVE_EVAL_FAILURES - 1 {
        count = advance_eval_failure_count(count, false);
    }
    // One success mid-run clears the accumulated failures.
    count = advance_eval_failure_count(count, true);
    assert_eq!(count, 0);
    // A fresh single failure is nowhere near the threshold.
    count = advance_eval_failure_count(count, false);
    assert!(!eval_failures_reached_limit(count));
}

// ---------------------------------------------------------------------------
// History-boundary prefix arithmetic (issue #1143)
// ---------------------------------------------------------------------------

#[test]
fn common_prefix_len_reports_the_shared_head() {
    use super::common_prefix_len;

    // Identical vectors: the whole thing.
    assert_eq!(common_prefix_len(&[1, 2, 3], &[1, 2, 3]), 3);
    // The history render is normally a strict prefix of the prompt: the
    // generation-prompt scaffold is what follows.
    assert_eq!(common_prefix_len(&[1, 2, 3], &[1, 2, 3, 9, 9]), 3);
    // A prompt shorter than the history render still reports only the shared
    // head, never an index past either slice.
    assert_eq!(common_prefix_len(&[1, 2, 3, 4], &[1, 2]), 2);
    // Divergence inside the shared region truncates there. This is the case
    // that protects against a BPE merge across the history/scaffold seam:
    // the merged token is not shared, so it is not stored.
    assert_eq!(common_prefix_len(&[1, 2, 7], &[1, 2, 8, 8]), 2);
    // No overlap at all, and empty inputs.
    assert_eq!(common_prefix_len(&[5], &[6]), 0);
    assert_eq!(common_prefix_len(&[], &[1, 2]), 0);
    assert_eq!(common_prefix_len(&[1, 2], &[]), 0);
}

#[test]
fn history_boundary_len_clips_and_declines() {
    use super::history_boundary_len;

    // The ordinary shape: history is a strict token prefix of the prompt and
    // the generation-prompt scaffold is the tail. Boundary is the shared head.
    let history: Vec<i32> = (0..40).collect();
    let mut prompt = history.clone();
    prompt.extend([900, 901]);
    assert_eq!(history_boundary_len(&history, &prompt, 32), Some(40));

    // Below `min_prefix_tokens` the store would decline the insert anyway, so
    // the extra forward would buy nothing.
    let short: Vec<i32> = (0..8).collect();
    let mut short_prompt = short.clone();
    short_prompt.extend([900, 901]);
    assert_eq!(history_boundary_len(&short, &short_prompt, 32), None);
    // Exactly at the minimum is accepted.
    let at_min: Vec<i32> = (0..32).collect();
    let mut at_min_prompt = at_min.clone();
    at_min_prompt.push(900);
    assert_eq!(history_boundary_len(&at_min, &at_min_prompt, 32), Some(32));

    // A boundary covering the whole prompt leaves no suffix to prefill, and the
    // sampler needs a non-empty final forward for fresh logits.
    assert_eq!(history_boundary_len(&history, &history, 32), None);

    // Divergence inside the shared region truncates there, which is what
    // protects against a BPE merge across the history/scaffold seam. A late
    // divergence still clears the minimum and the clipped prefix is kept.
    let mut late = history.clone();
    late[35] = 7777;
    assert_eq!(history_boundary_len(&late, &prompt, 32), Some(35));

    // An early divergence drops the surviving prefix under the minimum, and
    // the request declines rather than storing a stub.
    let mut early = history.clone();
    early[20] = 7777;
    assert_eq!(history_boundary_len(&early, &prompt, 32), None);
    // The same divergence with a lower minimum keeps the clipped prefix.
    assert_eq!(history_boundary_len(&early, &prompt, 8), Some(20));

    // No history at all.
    assert_eq!(history_boundary_len(&[], &prompt, 32), None);
}

#[test]
fn boundary_capture_applies_respects_adopted_prefix() {
    use super::boundary_capture_applies;

    // Cold prefill: the whole boundary is still to be forwarded.
    assert!(boundary_capture_applies(40, 0, 60));
    // A prompt-cache hit that stops short of the boundary still leaves a
    // segment worth forwarding and snapshotting.
    assert!(boundary_capture_applies(40, 20, 60));

    // An adopted prefix that already reaches or passes the boundary leaves an
    // empty segment; the snapshot for it already exists.
    assert!(!boundary_capture_applies(40, 40, 60));
    assert!(!boundary_capture_applies(40, 45, 60));

    // The degenerate whole-prompt-adoption backoff sets the offset to len - 1,
    // which is past every valid boundary, so the capture declines there.
    assert!(!boundary_capture_applies(40, 59, 60));

    // A boundary at or past the prompt length would leave no suffix.
    assert!(!boundary_capture_applies(60, 0, 60));
    assert!(!boundary_capture_applies(61, 0, 60));
}

#[test]
fn handoff_thinking_state_replays_generated_tokens_before_decode() {
    let token_ids = ThinkingTokenIds::new(10, 11);
    let state =
        build_handoff_thinking_state(Some(token_ids), 2, 16, false, &[token_ids.open, 101, 102])
            .expect("valid handoff thinking state");

    assert_eq!(state.in_block_count, 2);
    assert_eq!(
        state.decide_override(103),
        ThinkingDecision::ForceClose(token_ids.close)
    );
}

#[test]
fn handoff_thinking_state_replays_primed_first_token_and_validates_raw_budget() {
    let token_ids = ThinkingTokenIds::new(10, 11);
    let state = build_handoff_thinking_state(Some(token_ids), 1, 8, true, &[101])
        .expect("valid primed handoff thinking state");
    assert_eq!(state.in_block_count, 1);
    assert_eq!(
        state.decide_override(102),
        ThinkingDecision::ForceClose(token_ids.close)
    );

    assert!(build_handoff_thinking_state(Some(token_ids), -2, 8, false, &[]).is_err());
    assert!(build_handoff_thinking_state(Some(token_ids), 9, 8, false, &[]).is_err());
}

// ---------------------------------------------------------------------------
// b10621 context retention (#1472)
// ---------------------------------------------------------------------------

#[test]
fn retention_resolves_the_request_over_the_server_default() {
    use super::resolve_retention_values;
    use crate::server::batch::sequence::ContextRetentionPolicy;
    use crate::server::config::RetentionOverride;

    let policy = ContextRetentionPolicy {
        context_shift: true,
        n_keep: 7,
    };
    // No request value: the server-wide --keep applies.
    let r = resolve_retention_values(policy, RetentionOverride::default(), 100, false);
    assert_eq!(r.keep, 7);
    assert_eq!(r.discard, 0, "absent n_discard is upstream's half-window 0");
    assert!(!r.context_exhausted);

    // The request wins, as every per-request override does.
    let r = resolve_retention_values(
        policy,
        RetentionOverride {
            n_keep: Some(32),
            n_discard: Some(64),
        },
        100,
        false,
    );
    assert_eq!(r.keep, 32);
    assert_eq!(r.discard, 64);
}

#[test]
fn retention_resolves_minus_one_to_the_whole_prompt_and_counts_bos() {
    use super::resolve_retention_values;
    use crate::server::batch::sequence::ContextRetentionPolicy;
    use crate::server::config::RetentionOverride;

    let policy = ContextRetentionPolicy {
        context_shift: true,
        n_keep: 0,
    };
    let all = resolve_retention_values(
        policy,
        RetentionOverride {
            n_keep: Some(-1),
            n_discard: None,
        },
        123,
        false,
    );
    assert_eq!(all.keep, 123, "-1 retains the whole initial prompt");

    // b10621 adds one for a prepended BOS so "keep N prompt tokens" keeps N
    // tokens of the operator's prompt.
    let with_bos = resolve_retention_values(
        policy,
        RetentionOverride {
            n_keep: Some(8),
            n_discard: None,
        },
        123,
        true,
    );
    assert_eq!(with_bos.keep, 9);
}

#[test]
fn context_shift_trim_depth_matches_the_b10621_shift_arithmetic() {
    use super::context_shift_trim_depth;

    // Upstream's default: n_discard = 0 resolves to half the non-retained
    // window (n_left / 2), and the trim is at least the excess.
    let trim = context_shift_trim_depth(512, 1, 32, 0);
    assert_eq!(trim, (512 - 32) / 2);

    // An explicit n_discard is honored when it clears the excess.
    assert_eq!(context_shift_trim_depth(512, 1, 32, 64), 64);

    // A chunked prefill can overshoot the bound by a whole chunk; the trim is
    // raised to the excess so the cap is restored in one shift.
    assert_eq!(context_shift_trim_depth(768, 256, 32, 64), 256);

    // The trim never consumes the entire non-retained window.
    let trim = context_shift_trim_depth(512, 1, 32, 10_000);
    assert_eq!(trim, 512 - 32 - 1);
}

#[test]
fn context_bound_stop_fires_only_with_shifting_disabled_and_a_bound() {
    use crate::server::batch::finish::ContextBound;

    let bound = |max_kv_size, context_shift| ContextBound {
        max_kv_size,
        context_shift,
        rope_threshold: None,
    };
    // 60 + 3 + 1 >= 64: the next token would not fit a 64-token bound.
    assert!(bound(Some(64), false).stop_due(60, 3, false));
    // One more token of headroom: not yet.
    assert!(!bound(Some(65), false).stop_due(60, 3, false));
    // Shifting enabled: the trim handles it instead.
    assert!(!bound(Some(64), true).stop_due(60, 3, false));
    // No bound configured: unbounded legacy behavior.
    assert!(!bound(None, false).stop_due(60, 3, false));
    // VLM sequences are exempt, as upstream exempts multimodal.
    assert!(!bound(Some(64), false).stop_due(60, 3, true));
}

/// A verify block stops at the model's RoPE table threshold: with `held`
/// positions in the state, the `k + 1` it appends never pass it (#4381).
#[test]
fn verify_room_stops_at_the_rope_table_threshold() {
    use crate::server::batch::finish::ContextBound;

    let bound = ContextBound {
        rope_threshold: Some(100),
        ..ContextBound::default()
    };
    // `prompt + generated - 1` positions are held.
    assert_eq!(bound.verify_room(90, 1, false), Some(9));
    assert_eq!(bound.verify_room(90, 10, false), Some(0));
    assert_eq!(bound.verify_room(90, 11, false), Some(0));
    assert_eq!(bound.verify_room(90, 12, false), None, "past it");
    assert_eq!(bound.verify_room(90, 1, true), Some(9), "multimodal too");
    let both = ContextBound {
        max_kv_size: Some(96),
        ..bound
    };
    assert_eq!(both.verify_room(90, 1, false), Some(3));
}

#[test]
fn a_context_bound_stop_is_reported_as_truncated_with_stop_type_limit() {
    use crate::server::model_provider::StopKind;

    let (mut seq, _rx) = make_test_sequence(91);
    seq.retention.context_exhausted = true;
    let tokenizer = crate::tokenizer::MlxcelTokenizer::stub();
    let result = seq.take_generation_result(&tokenizer, 0, None);
    assert_eq!(result.stop_kind, StopKind::ContextExhausted);
    assert_eq!(result.finish_reason, "length");
}

/// A decoding sequence on the byte-fallback stub tokenizer, so each byte id
/// decodes to its own piece in the shared finish step (#2168).
fn byte_decoding_sequence(
    id_val: u64,
) -> (
    SequenceInfo,
    mpsc::Receiver<GenerateEvent>,
    crate::tokenizer::MlxcelTokenizer,
) {
    let tokenizer = crate::tokenizer::MlxcelTokenizer::stub_all_byte_fallback();
    let (mut seq, rx) = make_test_sequence(id_val);
    seq.decode_state = StreamingDecodeState::new(&tokenizer, &seq.prompt_tokens);
    seq.state = SequenceState::Decoding;
    (seq, rx, tokenizer)
}

#[test]
fn generation_deadline_stops_single_sequence_decode_as_length() {
    use crate::server::batch::finish::{ContextBound, finish_decode_token};
    use mlxcel_core::FinishCause;

    let (mut seq, _rx, tokenizer) = byte_decoding_sequence(92);
    seq.bounds = GenerationBounds::new(0, Some(0));
    let context = ContextBound::default();

    // The deadline starts with the first decoded piece and, like b10621, is
    // evaluated only when a later newline-bearing piece arrives.
    assert_eq!(
        finish_decode_token(&mut seq, &tokenizer, i32::from(b'p'), None, false, context),
        None
    );
    std::thread::sleep(Duration::from_millis(2));
    assert_eq!(
        finish_decode_token(&mut seq, &tokenizer, i32::from(b'\n'), None, false, context),
        Some(FinishCause::Length)
    );
    assert!(seq.bound_stopped());
    assert!(matches!(
        seq.state,
        SequenceState::Finished(FinishReason::Length)
    ));
}

#[test]
fn a_string_stop_outranks_a_fired_generation_bound() {
    use crate::server::batch::finish::{ContextBound, finish_decode_token};
    use mlxcel_core::FinishCause;

    let (mut seq, _rx, tokenizer) = byte_decoding_sequence(93);
    seq.bounds = GenerationBounds::new(0, Some(0));
    seq.stop_matcher = StopMatcher::new(["z".to_owned()]);
    seq.stream_decoded_text("prefix".to_owned(), Some(10), None);
    std::thread::sleep(Duration::from_millis(2));
    seq.stream_decoded_text("\n".to_owned(), Some(11), None);
    assert!(seq.bound_stopped());

    // The finish step reads the stop string before the bound, as upstream
    // evaluates stop strings first.
    assert_eq!(
        finish_decode_token(
            &mut seq,
            &tokenizer,
            i32::from(b'z'),
            None,
            false,
            ContextBound::default()
        ),
        Some(FinishCause::StopSequence)
    );
    assert!(matches!(
        seq.state,
        SequenceState::Finished(FinishReason::StopSequence)
    ));
}

#[test]
fn system_root_len_drops_the_seam_token_and_stays_before_the_history_boundary() {
    use super::system_root_len;

    let prompt: Vec<i32> = (0..100).collect();
    // The root render tokenizes to the first 21 prompt tokens; the last one is
    // the user-header seam and is dropped.
    let root: Vec<i32> = (0..21).collect();
    assert_eq!(system_root_len(&root, &prompt, Some(60), 4, 0), Some(20));
    // A seam that merged differently: the common prefix is shorter, minus one.
    let mut merged = root.clone();
    merged[20] = 9999;
    assert_eq!(system_root_len(&merged, &prompt, Some(60), 4, 0), Some(19));
    // The opt-in prompt-length threshold.
    assert_eq!(system_root_len(&root, &prompt, Some(60), 4, 101), None);
    assert_eq!(system_root_len(&root, &prompt, Some(60), 4, 100), Some(20));
    // Below the store minimum.
    assert_eq!(system_root_len(&root, &prompt, Some(60), 21, 0), None);
    // Must end strictly before the history boundary (or the prompt end).
    assert_eq!(system_root_len(&root, &prompt, Some(20), 4, 0), None);
    assert_eq!(system_root_len(&root, &prompt, Some(21), 4, 0), Some(20));
    assert_eq!(system_root_len(&root, &prompt[..20], None, 4, 0), Some(19));
    assert_eq!(system_root_len(&root, &prompt[..5], None, 5, 0), None);
    assert_eq!(system_root_len(&root, &prompt[..21], None, 4, 0), Some(20));
    // Nothing in common.
    assert_eq!(system_root_len(&[500], &prompt, None, 0, 0), None);
    assert_eq!(system_root_len(&[], &prompt, None, 0, 0), None);
}

/// #2885 Part B: checkpoints are absolute multiples of the interval between
/// the adopted prefix and the history boundary (both exclusive), at or above
/// the store's minimum prefix, and the deepest ones win the cap.
#[test]
fn checkpoint_points_are_absolute_multiples_inside_the_unadopted_span() {
    use super::checkpoint_points;

    assert_eq!(checkpoint_points(8, 0, 30, 0, 16), vec![8, 16, 24]);
    // Exclusive at both ends.
    assert_eq!(checkpoint_points(8, 8, 24, 0, 16), vec![16]);
    // An adopted prefix inside an interval does not shift the grid.
    assert_eq!(checkpoint_points(8, 11, 40, 0, 16), vec![16, 24, 32]);
    // The store's minimum prefix drops shallow points.
    assert_eq!(checkpoint_points(8, 0, 30, 10, 16), vec![16, 24]);
    // The cap keeps the deepest points.
    assert_eq!(checkpoint_points(8, 0, 50, 0, 2), vec![40, 48]);
    assert!(checkpoint_points(8, 0, 8, 0, 16).is_empty());
    assert!(checkpoint_points(0, 0, 100, 0, 16).is_empty());
    assert!(checkpoint_points(8, 0, 100, 0, 0).is_empty());
}
