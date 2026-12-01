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
