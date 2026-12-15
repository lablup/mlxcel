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

//! Server-level paged-arm prompt-cache tests for sliding-window families
//! (issue #3256).
//!
//! Exercises the real [`BatchScheduler`] + [`PromptCacheStore`] + [`CachePool`]
//! path on tiny Gemma 3 and Gemma 4 fixtures (window 32, block 16):
//! - Divergence after ring wrap at token `d`: reports
//!   `cached_tokens >= floor_to_block(d) - block_size`, decoded logprobs match
//!   a cold run with the same prefill partition, and the negative control
//!   (restoring `[0, window)` instead of `[d - window, d)`) diverges.
//! - Two sessions with the same system prompt and different questions: the
//!   second reports `cached_tokens >= floor_to_block(system_len) - block_size`.
//! - `sliding_window_evicted` negative control and retained-block release on
//!   eviction.
//! - Store-level eviction policy: under a budget below one sequence's retired
//!   blocks, unanchored retired blocks are evicted before anchored ones and a
//!   hit at an anchor still succeeds.

use std::sync::atomic::AtomicBool;
use std::sync::{Arc, mpsc};
use std::time::Duration;

use super::scheduler_model_owned_cache_tests::{EOS_ID, cache_ctx, options};
use super::*;
use crate::LoadedModel;
use crate::models::gemma3::gemma3_tests::snapshot_prompt_cache::bare_wrapper as tiny_gemma3_sliding;
use crate::models::gemma4_tests::build_synthetic_kv_shared_wrapper_with_window as tiny_gemma4_sliding;
use crate::server::config::{DecodeStorageBackend, PreemptionPolicy, PromptCacheRequestContext};
use crate::server::model_provider::{GenerateEvent, GenerationResult};
use crate::server::prompt_cache::entry::DetachedKvSet;
use crate::server::prompt_cache::{PromptCacheConfig, PromptCacheStore};
use crate::server::state::BatchMetrics;
use crate::tokenizer::MlxcelTokenizer;
use mlxcel_core::sampling::LogprobsConfig;

const WINDOW: usize = 32;
const BLOCK: usize = 16;
const VOCAB: i32 = 8;

fn token_seq(start: i32, len: usize) -> Vec<i32> {
    (0..len)
        .map(|i| ((start + i as i32).rem_euclid(VOCAB - 1)) + 1)
        .collect()
}

fn paged_store(capacity_bytes: usize) -> Arc<PromptCacheStore> {
    Arc::new(PromptCacheStore::with_config(PromptCacheConfig::new(
        true,
        capacity_bytes,
        32,
        Duration::from_secs(600),
        BLOCK,
    )))
}

fn make_scheduler(
    model: LoadedModel,
    store: Option<Arc<PromptCacheStore>>,
    prefill_chunk_size: usize,
) -> BatchScheduler {
    let (_tx, rx) = mpsc::channel();
    let mut sched = BatchScheduler::with_config(
        model,
        MlxcelTokenizer::stub_all_byte_fallback(),
        vec![EOS_ID],
        rx,
        4,
        8,
        Arc::new(BatchMetrics::new()),
        Arc::new(BatchObservability::new()),
        prefill_chunk_size,
        false,
        PreemptionPolicy::default(),
        1,
        DecodeStorageBackend::Paged,
    )
    .with_prompt_cache(store);
    sched.paged_block_size_override = Some(BLOCK);
    install_thread_local_default_stream(sched.generation_stream.as_ref());
    sched
}

fn run_request(
    sched: &mut BatchScheduler,
    prompt_tokens: Vec<i32>,
    max_tokens: usize,
    ctx: Option<PromptCacheRequestContext>,
) -> GenerationResult {
    let mut opts = options();
    opts.max_tokens = max_tokens;
    opts.ignore_eos = true;
    opts.prompt_cache_ctx = ctx;
    opts.logprobs = LogprobsConfig {
        enabled: true,
        top_k: VOCAB as usize,
        ..Default::default()
    };
    let (tx, rx) = mpsc::channel();
    sched.enqueue_request(
        "prompt".to_string(),
        Some(prompt_tokens),
        opts,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        tx,
        Arc::new(AtomicBool::new(false)),
        true,
    );
    let mut collected_logprobs = Vec::new();
    for _ in 0..64 {
        while let Ok(ev) = rx.try_recv() {
            match ev {
                GenerateEvent::TokenWithLogprobs(_, _, lp) => collected_logprobs.push(lp),
                GenerateEvent::Done(mut result) => {
                    if result.logprobs.is_none() && !collected_logprobs.is_empty() {
                        result.logprobs = Some(collected_logprobs);
                    }
                    return result;
                }
                GenerateEvent::Error(err) => panic!("generation failed: {err}"),
                _ => {}
            }
        }
        match sched.decide_action() {
            BatchSchedulerAction::Prefill(id) => sched.execute_prefill(id),
            BatchSchedulerAction::Decode(ids) => sched.execute_decode_step(&ids),
            BatchSchedulerAction::Idle => {}
            other => panic!("unexpected scheduler action {other:?}"),
        }
        sched.finalize_completed();
    }
    loop {
        match rx.recv_timeout(Duration::from_secs(5)) {
            Ok(GenerateEvent::TokenWithLogprobs(_, _, lp)) => collected_logprobs.push(lp),
            Ok(GenerateEvent::Done(mut result)) => {
                if result.logprobs.is_none() && !collected_logprobs.is_empty() {
                    result.logprobs = Some(collected_logprobs);
                }
                return result;
            }
            Ok(GenerateEvent::Error(err)) => panic!("generation failed: {err}"),
            Ok(_) => continue,
            Err(err) => panic!("timed out waiting for generation: {err}"),
        }
    }
}

fn logprob_vector(result: &GenerationResult) -> Vec<Vec<(i32, f32)>> {
    result
        .logprobs
        .as_ref()
        .expect("logprobs requested")
        .iter()
        .map(|step| {
            let mut pairs: Vec<(i32, f32)> = step.top_alternatives.clone();
            pairs.sort_by_key(|&(id, _)| id);
            pairs
        })
        .collect()
}

fn max_logprob_diff(a: &[Vec<(i32, f32)>], b: &[Vec<(i32, f32)>]) -> f32 {
    assert_eq!(a.len(), b.len(), "step count mismatch");
    let mut max_diff = 0.0f32;
    for (step_a, step_b) in a.iter().zip(b) {
        assert_eq!(step_a.len(), step_b.len(), "vocab logprob count mismatch");
        for (&(id_a, lp_a), &(id_b, lp_b)) in step_a.iter().zip(step_b) {
            assert_eq!(id_a, id_b, "token id mismatch");
            max_diff = max_diff.max((lp_a - lp_b).abs());
        }
    }
    max_diff
}

fn assert_divergence_after_wrap(model_name: &str, build_model: impl Fn() -> LoadedModel) {
    // Turn 1: 80 tokens (well past window=32, block=16).
    let mut turn1 = token_seq(0, 80);
    // Make the first 32 tokens distinct in pattern from [32..64) so swapping
    // [0, 32) into [32, 64) produces clearly different attention outputs.
    for (i, tok) in turn1[..32].iter_mut().enumerate() {
        *tok = ((i % 2) as i32) + 1;
    }
    for (i, tok) in turn1[32..64].iter_mut().enumerate() {
        *tok = ((i % 3) as i32) + 4;
    }

    // Turn 2: agrees with turn1 up to d = 66 (past ring wrap), then diverges.
    let d = 66usize;
    let mut turn2 = turn1[..d].to_vec();
    turn2.extend(token_seq(5, 14)); // total 80 tokens; diverges at index 66.
    assert_ne!(
        turn1[d], turn2[d],
        "turn2 must genuinely diverge at token {d}"
    );

    let store = paged_store(4 << 20);
    // Chunk size 64 matches the adopted prefix (64) + suffix (16) partition.
    let mut sched = make_scheduler(build_model(), Some(Arc::clone(&store)), 64);

    let r1 = run_request(&mut sched, turn1.clone(), 1, Some(cache_ctx()));
    assert_eq!(r1.cached_tokens, 0);
    assert_eq!(
        store.stats().entries,
        1,
        "{model_name}: turn 1 must donate a paged KV entry"
    );
    assert_eq!(
        store.stats().snapshot_entries,
        0,
        "{model_name}: FP16 paged sliding must not use snapshots"
    );

    let r2 = run_request(&mut sched, turn2.clone(), 4, Some(cache_ctx()));
    let floor_d = (d / BLOCK) * BLOCK;
    assert!(
        r2.cached_tokens >= floor_d - BLOCK,
        "{model_name}: expected cached_tokens >= {}, got {}",
        floor_d - BLOCK,
        r2.cached_tokens
    );
    assert_eq!(r2.cached_tokens, floor_d);

    // Cold run with the exact same prefill partition ([64, 16]).
    let mut cold_sched = make_scheduler(build_model(), None, 64);
    let cold = run_request(&mut cold_sched, turn2.clone(), 4, None);
    assert_eq!(cold.cached_tokens, 0);

    let adopted_lp = logprob_vector(&r2);
    let cold_lp = logprob_vector(&cold);
    let diff = max_logprob_diff(&adopted_lp, &cold_lp);
    let parity_tol = 1e-4;
    assert!(
        diff < parity_tol,
        "{model_name}: adopted logprobs diverged from cold same-partition run by {diff}"
    );
    assert_eq!(
        r2.generated_token_ids, cold.generated_token_ids,
        "{model_name}: greedy decoded tokens must match cold same-partition run"
    );

    // Negative control: corrupt the stored paged entry so adopting at d=64
    // restores sliding blocks [0, 32) instead of [32, 64), while full layers
    // stay intact. Decoded logprobs MUST fail the same parity check.
    let neg_store = paged_store(4 << 20);
    let mut neg_sched = make_scheduler(build_model(), Some(Arc::clone(&neg_store)), 64);
    let _ = run_request(&mut neg_sched, turn1.clone(), 1, Some(cache_ctx()));
    let neg_ctx = cache_ctx();
    let key = BatchScheduler::compose_prompt_cache_key(
        &neg_ctx,
        &turn1,
        neg_sched.rope_regime_for(turn1.len()),
    );
    let (entry, _) = neg_store
        .lookup_longest_prefix(&key, &turn1)
        .expect("donated paged entry must exist");
    let corrupted = entry
        .detached
        .lock()
        .unwrap()
        .peek_mut()
        .and_then(|set| match set {
            DetachedKvSet::Paged(paged) => {
                Some(paged.replace_sliding_window_with_head_blocks(floor_d))
            }
            DetachedKvSet::Dense(_) => None,
        })
        .unwrap_or(false);
    assert!(
        corrupted,
        "{model_name}: negative control must corrupt sliding blocks"
    );

    let neg = run_request(&mut neg_sched, turn2, 4, Some(cache_ctx()));
    assert_eq!(neg.cached_tokens, floor_d);
    let neg_diff = max_logprob_diff(&logprob_vector(&neg), &cold_lp);
    assert!(
        neg_diff > parity_tol,
        "{model_name}: negative control restoring [0, window) instead of [d-window, d) \
         must fail parity check (neg_diff={neg_diff}, tol={parity_tol})"
    );

    // Clean up stores so every retained paged block is released cleanly.
    while store.evict_one_lru() > 0 {}
    sched.drain_store_paged_releases();
    while neg_store.evict_one_lru() > 0 {}
    neg_sched.drain_store_paged_releases();
}

#[test]
fn gemma3_divergence_after_wrap_reuses_prefix_and_matches_cold_logits() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    assert_divergence_after_wrap("gemma3", || {
        LoadedModel::Gemma3(tiny_gemma3_sliding(WINDOW as i32))
    });
}

#[test]
fn gemma4_divergence_after_wrap_reuses_prefix_and_matches_cold_logits() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    assert_divergence_after_wrap("gemma4", || {
        LoadedModel::Gemma4(tiny_gemma4_sliding(WINDOW))
    });
}

fn assert_two_sessions_same_system_prompt(model_name: &str, build_model: impl Fn() -> LoadedModel) {
    let system_len = 64usize;
    let system_prompt = token_seq(1, system_len);
    let mut session_a = system_prompt.clone();
    session_a.extend(token_seq(2, 48)); // 112 tokens total, well past window=32.

    let mut session_b = system_prompt.clone();
    session_b.extend(token_seq(5, 32)); // 96 tokens total, diverges at token 64.

    let store = paged_store(4 << 20);
    let mut sched = make_scheduler(build_model(), Some(Arc::clone(&store)), 64);

    let mut ctx_a = cache_ctx();
    ctx_a.session_key = "session-a".to_string();
    ctx_a.root_prefix_tokens = Some(system_prompt.clone());
    let r_a = run_request(&mut sched, session_a, 1, Some(ctx_a));
    assert_eq!(r_a.cached_tokens, 0);

    let mut ctx_b = cache_ctx();
    ctx_b.session_key = "session-b".to_string();
    ctx_b.root_prefix_tokens = Some(system_prompt);
    let r_b = run_request(&mut sched, session_b.clone(), 4, Some(ctx_b));
    let floor_sys = (system_len / BLOCK) * BLOCK;
    assert!(
        r_b.cached_tokens >= floor_sys - BLOCK,
        "{model_name}: second session expected cached_tokens >= {}, got {}",
        floor_sys - BLOCK,
        r_b.cached_tokens
    );
    assert_eq!(r_b.cached_tokens, floor_sys);

    let mut cold_sched = make_scheduler(build_model(), None, 64);
    let cold = run_request(&mut cold_sched, session_b, 4, None);
    let diff = max_logprob_diff(&logprob_vector(&r_b), &logprob_vector(&cold));
    assert!(
        diff < 2e-3,
        "{model_name}: second session adopted logprobs diverged from cold run by {diff}"
    );
    while store.evict_one_lru() > 0 {}
    sched.drain_store_paged_releases();
}

#[test]
fn two_sessions_same_system_prompt_reuse_anchored_prefix() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    assert_two_sessions_same_system_prompt("gemma3", || {
        LoadedModel::Gemma3(tiny_gemma3_sliding(WINDOW as i32))
    });
    assert_two_sessions_same_system_prompt("gemma4", || {
        LoadedModel::Gemma4(tiny_gemma4_sliding(WINDOW))
    });
}

#[test]
fn evicted_sliding_window_records_reject_and_releases_retained_blocks() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let turn1 = token_seq(0, 96);
    let mut turn2 = turn1[..48].to_vec();
    turn2.extend(token_seq(4, 16));

    let store = paged_store(4 << 20);
    let mut sched = make_scheduler(
        LoadedModel::Gemma3(tiny_gemma3_sliding(WINDOW as i32)),
        Some(Arc::clone(&store)),
        64,
    );

    let _ = run_request(&mut sched, turn1.clone(), 2, Some(cache_ctx()));
    assert_eq!(store.stats().entries, 1);
    assert!(
        sched
            .engine
            .pool()
            .paged_stats()
            .expect("paged stats")
            .live_blocks
            > 0
    );

    // Evict every retired sliding block from the donated entry so [16, 48) is
    // no longer held.
    let evict_ctx = cache_ctx();
    let key = BatchScheduler::compose_prompt_cache_key(
        &evict_ctx,
        &turn1,
        sched.rope_regime_for(turn1.len()),
    );
    let (entry, _) = store
        .lookup_longest_prefix(&key, &turn1)
        .expect("entry present");
    let mut evicted_ids = Vec::new();
    while let Some((id, _)) = entry.evict_one_retired_block(false) {
        evicted_ids.push(id);
    }
    assert!(
        !evicted_ids.is_empty(),
        "96-token prompt past window=32 must have retired sliding blocks"
    );
    sched
        .engine
        .pool_mut()
        .release_detached_block_ids(&evicted_ids);

    // Diverging at token 48 now hits `sliding_window_evicted`.
    let r2 = run_request(&mut sched, turn2, 1, Some(cache_ctx()));
    assert_eq!(r2.cached_tokens, 0);
    let snap = sched.batch_observability.snapshot();
    assert!(
        snap.prompt_cache_reject_sliding_window_evicted >= 1,
        "expected sliding_window_evicted >= 1, got {}",
        snap.prompt_cache_reject_sliding_window_evicted
    );

    // Evict all entries from the store and drain pending releases: pool live
    // blocks must drop back to 0 with zero leaks.
    while store.evict_one_lru() > 0 {}
    sched.drain_store_paged_releases();
    assert_eq!(
        sched
            .engine
            .pool()
            .paged_stats()
            .expect("paged stats")
            .live_blocks,
        0,
        "all live and retired blocks must be released after store eviction"
    );
}

#[test]
fn store_eviction_drops_unanchored_retired_blocks_before_anchored_ones() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // 112-token prompt (7 blocks of 16) with window=32 and an anchor at token
    // 32 (blocks 0..2). Live tail at 112 holds blocks 5..7 (2 live blocks);
    // retired blocks are 0, 1 (anchored) and 2, 3, 4 (unanchored).
    let anchor_len = 32usize;
    let prompt_a = token_seq(0, 112);

    // First measure exact bytes of the donated entry under a generous budget.
    let probe_store = paged_store(4 << 20);
    let mut probe_sched = make_scheduler(
        LoadedModel::Gemma3(tiny_gemma3_sliding(WINDOW as i32)),
        Some(Arc::clone(&probe_store)),
        64,
    );
    let mut ctx = cache_ctx();
    ctx.history_prefix_tokens = Some(prompt_a[..anchor_len].to_vec());
    let _ = run_request(&mut probe_sched, prompt_a.clone(), 2, Some(ctx.clone()));
    let full_bytes = probe_store.stats().bytes;
    let block_bytes = probe_sched
        .engine
        .pool()
        .paged_pool_ref()
        .and_then(|p| p.real_block_bytes(0))
        .expect("sliding layer real block bytes");
    assert!(block_bytes > 0);
    // Clean up probe pool.
    while probe_store.evict_one_lru() > 0 {}
    probe_sched.drain_store_paged_releases();

    // Budget = full_bytes - 2 * block_bytes: below one sequence's full retired
    // blocks, so the store must shed at least 2 unanchored retired blocks
    // (blocks 2 and 3) while preserving anchored blocks 0 and 1!
    let tight_budget = full_bytes - 2 * block_bytes;
    let tight_store = paged_store(tight_budget);
    let mut sched = make_scheduler(
        LoadedModel::Gemma3(tiny_gemma3_sliding(WINDOW as i32)),
        Some(Arc::clone(&tight_store)),
        64,
    );
    // Keep live retention generous during prefill so the store's own eviction
    // policy is what trims the unanchored retired blocks on insert.
    let _ = run_request(&mut sched, prompt_a.clone(), 2, Some(ctx.clone()));
    sched.drain_store_paged_releases();

    assert_eq!(
        tight_store.stats().entries,
        1,
        "entry must survive after shedding unanchored retired blocks"
    );
    assert!(
        tight_store.stats().bytes <= tight_budget,
        "store bytes {} must stay within tight budget {tight_budget}",
        tight_store.stats().bytes
    );

    // A request diverging right at the anchor (token 32) must still hit!
    let mut prompt_b = prompt_a[..anchor_len].to_vec();
    prompt_b.extend(token_seq(5, 16));
    let r_b = run_request(&mut sched, prompt_b, 2, Some(ctx));
    assert_eq!(
        r_b.cached_tokens, anchor_len,
        "anchored prefix at token {anchor_len} must still hit after unanchored retired eviction"
    );

    // Cleanup verifies zero leaked blocks after eviction.
    while tight_store.evict_one_lru() > 0 {}
    sched.drain_store_paged_releases();
    assert_eq!(
        sched
            .engine
            .pool()
            .paged_stats()
            .expect("paged stats")
            .live_blocks,
        0
    );
}

#[test]
fn tail_window_boundary_block_survives_max_retired_eviction_on_non_aligned_len() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // Use window=31, block=16 with a 78-token prompt + 2 decode steps (1 in
    // state -> len=79, 79 % 16 = 15). Before appending token 78,
    // logical_start = 78 - (31 - 1) = 48 (block_base = 3), retiring block 2
    // ([32, 48)). Adopting at floor_to_block(79) = 64 requires blocks
    // [(64 - 31)/16, 64/16) = 2..4, so block 2 is the tail-window boundary
    // block and must survive even maximum retired-block eviction.
    let window = 31usize;
    let prompt_t1 = token_seq(0, 78);

    let store = paged_store(4 << 20);
    let mut sched = make_scheduler(
        LoadedModel::Gemma3(tiny_gemma3_sliding(window as i32)),
        Some(Arc::clone(&store)),
        64,
    );

    let r1 = run_request(&mut sched, prompt_t1.clone(), 2, Some(cache_ctx()));
    assert_eq!(r1.cached_tokens, 0);
    assert_eq!(store.stats().entries, 1);

    let mut full_t1 = prompt_t1.clone();
    full_t1.push(r1.generated_token_ids[0]);
    assert_eq!(full_t1.len(), 79);

    let lookup_ctx = cache_ctx();
    let key = BatchScheduler::compose_prompt_cache_key(
        &lookup_ctx,
        &full_t1,
        sched.rope_regime_for(full_t1.len()),
    );
    let (entry, _) = store
        .lookup_longest_prefix(&key, &full_t1)
        .expect("donated entry present");

    // Drain every evictable retired block (including anchored, unanchored_only=false).
    let mut evicted_ids = Vec::new();
    while let Some((id, _)) = entry.evict_one_retired_block(false) {
        evicted_ids.push(id);
    }
    assert!(
        !evicted_ids.is_empty(),
        "earlier retired blocks 0..2 must still be evictable"
    );
    sched
        .engine
        .pool_mut()
        .release_detached_block_ids(&evicted_ids);

    // Exact next-turn continuation extending `full_t1` must still adopt at
    // floor_to_block(79) = 64 without hitting `sliding_window_evicted`.
    let mut prompt_t2 = full_t1;
    prompt_t2.extend(token_seq(3, 17));
    let r2 = run_request(&mut sched, prompt_t2, 1, Some(cache_ctx()));
    assert_eq!(
        r2.cached_tokens, 64,
        "entry must remain adoptable at floor_to_block(len)=64 after max retired eviction"
    );
    assert_eq!(
        sched
            .batch_observability
            .snapshot()
            .prompt_cache_reject_sliding_window_evicted,
        0,
        "exact next-turn continuation must not hit sliding_window_evicted"
    );

    while store.evict_one_lru() > 0 {}
    sched.drain_store_paged_releases();
    assert_eq!(
        sched
            .engine
            .pool()
            .paged_stats()
            .expect("paged stats")
            .live_blocks,
        0
    );
}

#[test]
fn multi_turn_tight_budget_evicts_stale_entries_before_newest_anchors_and_system_root() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // Shared system prompt (64 tokens, blocks 0..4; window=32 -> anchor at 63
    // protects blocks 1..4). Four turns grow the conversation past the budget
    // so stale earlier turns must be evicted whole before stripping anchored
    // retired blocks from the newest turn.
    let system_prompt = token_seq(1, 64);
    let mut turn1 = system_prompt.clone();
    turn1.extend(token_seq(2, 48)); // 112 tokens
    let mut turn2 = turn1.clone();
    turn2.extend(token_seq(3, 48)); // 160 tokens
    let mut turn3 = turn2.clone();
    turn3.extend(token_seq(4, 48)); // 208 tokens
    let mut turn4 = turn3.clone();
    turn4.extend(token_seq(5, 48)); // 256 tokens

    // Measure the newest turn's full donated footprint under a generous budget.
    let probe_store = paged_store(8 << 20);
    let mut probe_sched = make_scheduler(
        LoadedModel::Gemma4(tiny_gemma4_sliding(WINDOW)),
        Some(Arc::clone(&probe_store)),
        64,
    );
    let mut probe_ctx = cache_ctx();
    probe_ctx.session_key = "session-a".to_string();
    probe_ctx.root_prefix_tokens = Some(system_prompt.clone());
    probe_ctx.history_prefix_tokens = Some(turn3.clone());
    let _ = run_request(&mut probe_sched, turn4.clone(), 2, Some(probe_ctx));
    let single_entry_bytes = probe_store.stats().bytes;
    while probe_store.evict_one_lru() > 0 {}
    probe_sched.drain_store_paged_releases();

    // Budget holds ~1.6 entries: comfortably holds Turn 4 + its anchors, but
    // cannot hold multiple turns simultaneously.
    let tight_budget = single_entry_bytes + single_entry_bytes / 2;
    let store = paged_store(tight_budget);
    let mut sched = make_scheduler(
        LoadedModel::Gemma4(tiny_gemma4_sliding(WINDOW)),
        Some(Arc::clone(&store)),
        64,
    );

    let make_turn_ctx = |history: &[i32]| {
        let mut ctx = cache_ctx();
        ctx.session_key = "session-a".to_string();
        ctx.root_prefix_tokens = Some(system_prompt.clone());
        ctx.history_prefix_tokens = Some(history.to_vec());
        ctx
    };

    let _ = run_request(
        &mut sched,
        turn1.clone(),
        2,
        Some(make_turn_ctx(&turn1[..96])),
    );
    let _ = run_request(&mut sched, turn2.clone(), 2, Some(make_turn_ctx(&turn1)));
    let _ = run_request(&mut sched, turn3.clone(), 2, Some(make_turn_ctx(&turn2)));
    let _ = run_request(&mut sched, turn4.clone(), 2, Some(make_turn_ctx(&turn3)));
    sched.drain_store_paged_releases();

    assert!(
        store.stats().evictions_lru >= 1,
        "stale whole entries must be evicted before stripping newest entry's anchors"
    );
    assert!(
        store.stats().bytes <= tight_budget,
        "store bytes {} must stay within tight budget {tight_budget}",
        store.stats().bytes
    );

    // 1. Editing Turn 4 (diverging right at Turn 3's history boundary) must hit!
    let mut edited_turn4 = turn3.clone();
    edited_turn4.extend(token_seq(6, 32));
    let r_edit = run_request(&mut sched, edited_turn4, 2, Some(make_turn_ctx(&turn3)));
    assert_eq!(
        r_edit.cached_tokens,
        (turn3.len() / BLOCK) * BLOCK,
        "edited turn must still hit at Turn 3's anchored history boundary"
    );

    // 2. A fresh Session B sharing only the system prompt must still hit at the
    //    system-root anchor even after Turn 1..3 were evicted!
    let mut session_b = system_prompt.clone();
    session_b.extend(token_seq(7, 48));
    let mut ctx_b = cache_ctx();
    ctx_b.session_key = "session-b".to_string();
    ctx_b.root_prefix_tokens = Some(system_prompt.clone());
    let r_b = run_request(&mut sched, session_b, 2, Some(ctx_b));
    let floor_sys = (system_prompt.len() / BLOCK) * BLOCK;
    assert!(
        r_b.cached_tokens >= floor_sys - BLOCK,
        "cross-session request must hit at system-root anchor (got {}, expected >= {})",
        r_b.cached_tokens,
        floor_sys - BLOCK
    );

    while store.evict_one_lru() > 0 {}
    sched.drain_store_paged_releases();
    assert_eq!(
        sched
            .engine
            .pool()
            .paged_stats()
            .expect("paged stats")
            .live_blocks,
        0
    );
}

#[test]
fn single_long_entry_trims_anchored_retired_blocks_to_fit_budget_preserving_system_root() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // System root at 64 (blocks 1..4), plus an intermediate turn anchor at 128
    // (blocks 6..8), plus live tail at 192 (blocks 10..12).
    let system_prompt = token_seq(1, 64);
    let mut turn1 = system_prompt.clone();
    turn1.extend(token_seq(2, 64)); // 128 tokens
    let mut turn2 = turn1.clone();
    turn2.extend(token_seq(3, 64)); // 192 tokens

    // Measure full entry size (with both anchors) and block byte size.
    let probe_store = paged_store(8 << 20);
    let mut probe_sched = make_scheduler(
        LoadedModel::Gemma3(tiny_gemma3_sliding(WINDOW as i32)),
        Some(Arc::clone(&probe_store)),
        64,
    );
    let mut ctx = cache_ctx();
    ctx.root_prefix_tokens = Some(system_prompt.clone());
    ctx.history_prefix_tokens = Some(turn1.clone());
    let _ = run_request(&mut probe_sched, turn2.clone(), 2, Some(ctx.clone()));
    let full_bytes = probe_store.stats().bytes;
    let block_bytes = probe_sched
        .engine
        .pool()
        .paged_pool_ref()
        .and_then(|p| p.real_block_bytes(0))
        .expect("sliding layer real block bytes");
    let num_sliding = probe_sched
        .engine
        .model()
        .layer_state_kinds()
        .expect("layer kinds")
        .iter()
        .filter(|k| matches!(k, mlxcel_core::cache::LayerStateKind::Sliding { .. }))
        .count();
    while probe_store.evict_one_lru() > 0 {}
    probe_sched.drain_store_paged_releases();

    // Unanchored retired blocks are 0, 4, 5, 8, 9 (5 blocks per sliding layer).
    // Intermediate anchor blocks are 6, 7 (2 blocks per sliding layer).
    // Set budget to shed all 5 unanchored blocks + 1 intermediate anchor block
    // per sliding layer, so insert() MUST fall back to evicting anchored
    // retired blocks, while keeping the system-root anchor intact!
    let trim_blocks = 6 * num_sliding;
    let tight_budget = full_bytes.saturating_sub(trim_blocks * block_bytes);
    let store = paged_store(tight_budget);
    let mut sched = make_scheduler(
        LoadedModel::Gemma3(tiny_gemma3_sliding(WINDOW as i32)),
        Some(Arc::clone(&store)),
        64,
    );

    let _ = run_request(&mut sched, turn2.clone(), 2, Some(ctx));
    sched.drain_store_paged_releases();

    assert_eq!(
        store.stats().entries,
        1,
        "single long entry must be trimmed to fit instead of rejected as OversizedEntry"
    );
    assert_eq!(store.stats().rejections_oversized, 0);
    assert!(store.stats().bytes <= tight_budget);

    // System-root anchor must still be intact because non-root anchors are
    // evicted first!
    let mut session_b = system_prompt.clone();
    session_b.extend(token_seq(6, 32));
    let mut ctx_b = cache_ctx();
    ctx_b.session_key = "session-b".to_string();
    let r_b = run_request(&mut sched, session_b, 2, Some(ctx_b));
    let floor_sys = (system_prompt.len() / BLOCK) * BLOCK;
    assert!(
        r_b.cached_tokens >= floor_sys - BLOCK,
        "system-root anchor must survive trimming of non-root anchors (got {}, expected >= {})",
        r_b.cached_tokens,
        floor_sys - BLOCK
    );

    while store.evict_one_lru() > 0 {}
    sched.drain_store_paged_releases();
    assert_eq!(
        sched
            .engine
            .pool()
            .paged_stats()
            .expect("paged stats")
            .live_blocks,
        0
    );
}

#[test]
fn swa_full_preserves_sliding_blocks_across_divergence_where_windowed_evicts() {
    // 160-token prompt (10 blocks of 16 tokens), window = 32 (2 blocks),
    // divergence at block boundary d = 64 (needs sliding blocks [2, 4)).
    let prompt_a = token_seq(1, 160);
    let diverge = 64;
    let mut prompt_b = prompt_a[..diverge].to_vec();
    prompt_b.extend(token_seq(5, 20));
    let expected_reuse_floor = (diverge / BLOCK) * BLOCK - BLOCK;

    // Probe the full entry byte footprint and sliding block size.
    let probe_store = paged_store(64 * 1024 * 1024);
    let mut probe_sched = make_scheduler(
        LoadedModel::Gemma3(tiny_gemma3_sliding(WINDOW as i32)),
        Some(Arc::clone(&probe_store)),
        64,
    );
    let _ = run_request(&mut probe_sched, prompt_a.clone(), 2, Some(cache_ctx()));
    let full_bytes = probe_store.stats().bytes;
    let block_bytes = probe_sched
        .engine
        .pool()
        .paged_pool_ref()
        .and_then(|p| p.real_block_bytes(0))
        .expect("sliding layer real block bytes");
    let num_sliding = probe_sched
        .engine
        .model()
        .layer_state_kinds()
        .expect("layer kinds")
        .iter()
        .filter(|k| matches!(k, mlxcel_core::cache::LayerStateKind::Sliding { .. }))
        .count();
    while probe_store.evict_one_lru() > 0 {}
    probe_sched.drain_store_paged_releases();

    // 1) Windowed default (`--swa-full` off) with a budget small enough to
    // evict retired blocks [0..4): divergence at d = 64 cannot adopt blocks
    // [2, 4) and falls back with `sliding_window_evicted`.
    let tight_budget = full_bytes.saturating_sub(4 * num_sliding * block_bytes);
    let windowed_store = paged_store(tight_budget);
    let mut windowed_sched = make_scheduler(
        LoadedModel::Gemma3(tiny_gemma3_sliding(WINDOW as i32)),
        Some(Arc::clone(&windowed_store)),
        64,
    );
    let _ = run_request(&mut windowed_sched, prompt_a.clone(), 2, Some(cache_ctx()));
    windowed_sched.drain_store_paged_releases();
    assert_eq!(windowed_store.stats().entries, 1);

    let r_windowed = run_request(&mut windowed_sched, prompt_b.clone(), 4, Some(cache_ctx()));
    assert_eq!(
        r_windowed.cached_tokens, 0,
        "windowed mode must fall back when retired blocks for d={diverge} were evicted"
    );
    assert!(
        windowed_sched
            .batch_observability
            .snapshot()
            .prompt_cache_reject_sliding_window_evicted
            >= 1,
        "expected sliding_window_evicted rejection, got {}",
        windowed_sched
            .batch_observability
            .snapshot()
            .prompt_cache_reject_sliding_window_evicted
    );

    // 2) `--swa-full` on: sliding blocks are never retired, so divergence at
    // d = 64 reuses at least `floor_to_block(d) - block_size` with zero
    // `sliding_window_evicted` rejections.
    let full_store = paged_store(full_bytes.saturating_mul(2));
    let mut full_sched = make_scheduler(
        LoadedModel::Gemma3(tiny_gemma3_sliding(WINDOW as i32)),
        Some(Arc::clone(&full_store)),
        64,
    )
    .with_swa_full(true);
    let _ = run_request(&mut full_sched, prompt_a, 2, Some(cache_ctx()));
    assert_eq!(
        full_sched.engine.pool().sliding_retired_footprint().0,
        0,
        "--swa-full must keep retired sliding block count at 0"
    );
    let r_full = run_request(&mut full_sched, prompt_b.clone(), 4, Some(cache_ctx()));
    assert!(
        r_full.cached_tokens >= expected_reuse_floor,
        "--swa-full must reuse >= {expected_reuse_floor} tokens at d={diverge}, got {}",
        r_full.cached_tokens
    );
    assert_eq!(
        full_sched
            .batch_observability
            .snapshot()
            .prompt_cache_reject_sliding_window_evicted,
        0,
        "--swa-full must never record sliding_window_evicted"
    );

    // 3) Both runs' logits must match a cold run with the same prefill
    // partition.
    let mut cold_windowed = make_scheduler(
        LoadedModel::Gemma3(tiny_gemma3_sliding(WINDOW as i32)),
        None,
        64,
    );
    let r_cold_windowed = run_request(&mut cold_windowed, prompt_b.clone(), 4, None);
    let diff_windowed = max_logprob_diff(
        &logprob_vector(&r_windowed),
        &logprob_vector(&r_cold_windowed),
    );
    assert!(
        diff_windowed < 1e-3,
        "windowed fallback logits drifted from cold run (max diff {diff_windowed})"
    );

    let mut cold_full = make_scheduler(
        LoadedModel::Gemma3(tiny_gemma3_sliding(WINDOW as i32)),
        None,
        r_full.cached_tokens,
    );
    let r_cold_full = run_request(&mut cold_full, prompt_b, 4, None);
    let diff_full = max_logprob_diff(&logprob_vector(&r_full), &logprob_vector(&r_cold_full));
    assert!(
        diff_full < 1e-3,
        "--swa-full reuse logits drifted from cold run with same partition (max diff {diff_full})"
    );
    assert_eq!(r_full.text, r_cold_full.text);

    while windowed_store.evict_one_lru() > 0 {}
    windowed_sched.drain_store_paged_releases();
    while full_store.evict_one_lru() > 0 {}
    full_sched.drain_store_paged_releases();
}

#[test]
fn swa_full_warns_once_for_model_without_sliding_layers_and_stays_silent_for_gemma3() {
    use super::scheduler_prompt_lookup_tests::cycle_llama;

    // A non-sliding model (`layer_state_kinds()` is `None`) logs the no-effect
    // warning exactly once across calls and across sleep/wake rebuilds.
    let shared_warned = Arc::new(AtomicBool::new(false));
    let llama_sched = make_scheduler(LoadedModel::Llama(cycle_llama()), None, 64)
        .with_swa_full(true)
        .with_swa_full_model_type(Some("llama".to_string()))
        .with_swa_full_no_effect_warned(Arc::clone(&shared_warned));
    assert!(
        llama_sched.warn_swa_full_no_effect_once(),
        "first call on a model with no sliding layers must log the warning"
    );
    assert!(
        !llama_sched.warn_swa_full_no_effect_once(),
        "second call on the same scheduler must not repeat the warning"
    );

    // Rebuilt after idle sleep with the same shared flag: stays silent.
    let rebuilt_llama = make_scheduler(LoadedModel::Llama(cycle_llama()), None, 64)
        .with_swa_full(true)
        .with_swa_full_model_type(Some("llama".to_string()))
        .with_swa_full_no_effect_warned(shared_warned);
    assert!(
        !rebuilt_llama.warn_swa_full_no_effect_once(),
        "rebuilt scheduler sharing the worker flag must not warn again"
    );

    // With `--swa-full` off, no warning is logged.
    let llama_off = make_scheduler(LoadedModel::Llama(cycle_llama()), None, 64)
        .with_swa_full(false)
        .with_swa_full_model_type(Some("llama".to_string()));
    assert!(!llama_off.warn_swa_full_no_effect_once());

    // A model with scheduler-owned sliding layers (Gemma 3) never warns.
    let gemma3_sched = make_scheduler(
        LoadedModel::Gemma3(tiny_gemma3_sliding(WINDOW as i32)),
        None,
        64,
    )
    .with_swa_full(true)
    .with_swa_full_model_type(Some("gemma3".to_string()));
    assert!(
        !gemma3_sched.warn_swa_full_no_effect_once(),
        "Gemma 3 has scheduler-owned sliding layers and must not warn"
    );
}

/// Batched retired-block eviction takes the same blocks, in the same order,
/// as one call per block, unanchored ones first, and stops once enough bytes
/// are freed. The batch exists because the per-block call filtered the set's
/// whole retained list each time (65 ms for a 4096-token Gemma 4 donation).
#[test]
fn batched_retired_eviction_matches_one_block_at_a_time() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let prompt = token_seq(0, 96);
    let donate = || {
        let store = paged_store(4 << 20);
        let mut sched = make_scheduler(
            LoadedModel::Gemma3(tiny_gemma3_sliding(WINDOW as i32)),
            Some(Arc::clone(&store)),
            64,
        );
        let _ = run_request(&mut sched, prompt.clone(), 2, Some(cache_ctx()));
        let ctx = cache_ctx();
        let key = BatchScheduler::compose_prompt_cache_key(
            &ctx,
            &prompt,
            sched.rope_regime_for(prompt.len()),
        );
        let (entry, _) = store
            .lookup_longest_prefix(&key, &prompt)
            .expect("entry present");
        (sched, entry)
    };

    let (_one_sched, one) = donate();
    let mut singles = Vec::new();
    for unanchored_only in [true, false] {
        while let Some(block) = one.evict_one_retired_block(unanchored_only) {
            singles.push(block);
        }
    }
    assert!(
        singles.len() > 2,
        "96-token prompt past window=32 must retire several sliding blocks"
    );

    let (_batch_sched, batch) = donate();
    // A budget of two blocks' bytes stops after exactly two blocks.
    let two_blocks = singles[0].1 + singles[1].1;
    let first = batch.evict_retired_blocks(true, two_blocks);
    assert_eq!(first, singles[..2].to_vec());
    let mut batched = first;
    for unanchored_only in [true, false] {
        batched.extend(batch.evict_retired_blocks(unanchored_only, usize::MAX));
    }
    assert_eq!(batched, singles);
    assert!(batch.evict_retired_blocks(false, usize::MAX).is_empty());
}
