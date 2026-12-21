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

//! `cache_salt` through the scheduler, with the store wired as in production
//! (issue #4106).
//!
//! The salt seed reaches the scheduler on the request's prompt-cache context.
//! These tests drive real admissions (dense KV adoption and snapshot restore)
//! and read hits and misses from the `/metrics` counters and the reported
//! `cached_tokens`: the same salt reuses, another salt or no salt does not,
//! and unsalted traffic keeps reusing among itself.

use std::sync::atomic::Ordering;
use std::sync::{Arc, mpsc};
use std::time::Duration;

use super::scheduler_model_owned_cache_tests::{EOS_ID, options, prompt, tiny_gemma3};
use super::scheduler_prompt_cache_metrics_tests::production_scheduler;
use super::scheduler_prompt_lookup_tests::cycle_llama;
use super::*;
use crate::LoadedModel;
use crate::server::config::DecodeStorageBackend;
use crate::server::model_provider::{GenerateEvent, GenerationResult};
use crate::server::prompt_cache::{CacheSalt, CacheSaltSeed, PromptCacheConfig, PromptCacheStore};
use crate::server::state::{BatchMetrics, BatchMetricsCacheAdapter};

fn seed(salt: &str) -> Option<CacheSaltSeed> {
    CacheSalt::parse(salt).unwrap().map(|salt| salt.seed())
}

fn store(metrics: &Arc<BatchMetrics>) -> Arc<PromptCacheStore> {
    Arc::new(PromptCacheStore::with_metrics(
        PromptCacheConfig::new(true, 1 << 20, 32, Duration::from_secs(600), 4),
        Arc::new(BatchMetricsCacheAdapter::new(Arc::clone(metrics))),
    ))
}

/// One request under `salt`, ticked to completion and donated back.
fn run_salted(
    sched: &mut BatchScheduler,
    tokens: &[i32],
    max_tokens: usize,
    salt: Option<CacheSaltSeed>,
) -> GenerationResult {
    let (tx, rx) = mpsc::channel();
    let mut opts = options();
    opts.max_tokens = max_tokens;
    opts.prompt_cache_ctx
        .as_mut()
        .expect("the fixture options carry a cache context")
        .cache_salt_seed = salt;
    sched.enqueue_request(
        "prompt".to_string(),
        Some(tokens.to_vec()),
        opts,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        tx,
        Arc::new(std::sync::atomic::AtomicBool::new(false)),
        true,
    );
    for _ in 0..64 {
        match sched.decide_action() {
            BatchSchedulerAction::Prefill(id) => {
                sched.discard_lookahead();
                sched.execute_prefill(id);
            }
            BatchSchedulerAction::Decode(ids) => sched.execute_decode_step(&ids),
            BatchSchedulerAction::Idle => {}
            other => panic!("unexpected scheduler action {other:?}"),
        }
        sched.finalize_completed();
        if sched.active_batch.is_empty() && sched.prefill_queue.is_empty() {
            break;
        }
    }
    let mut done = None;
    while let Ok(event) = rx.try_recv() {
        match event {
            GenerateEvent::Done(result) => done = Some(result),
            GenerateEvent::Error(err) => panic!("request failed: {err}"),
            _ => {}
        }
    }
    done.expect("the request finished")
}

fn load(counter: &std::sync::atomic::AtomicU64) -> u64 {
    counter.load(Ordering::Relaxed)
}

#[test]
fn dense_adoption_is_partitioned_by_cache_salt() {
    let metrics = Arc::new(BatchMetrics::new());
    let store = store(&metrics);
    let mut sched = production_scheduler(
        LoadedModel::Llama(cycle_llama()),
        Vec::new(),
        DecodeStorageBackend::Dense,
        &metrics,
        Arc::clone(&store),
    );
    assert!(!sched.engine.model().supports_snapshot_reuse());

    let first: Vec<i32> = (0..8).collect();
    let cold = run_salted(&mut sched, &first, 4, seed("org-a"));
    assert_eq!(cold.cached_tokens, 0);
    let mut next = first.clone();
    next.extend_from_slice(&cold.generated_token_ids);
    next.extend([12, 13]);

    // Another salt and no salt find nothing of org-a's conversation.
    assert_eq!(
        run_salted(&mut sched, &next, 1, seed("org-b")).cached_tokens,
        0
    );
    assert_eq!(run_salted(&mut sched, &next, 1, None).cached_tokens, 0);
    assert_eq!(
        load(&metrics.prompt_cache_hits_total),
        0,
        "no cross-salt hit"
    );

    // The same salt reuses it.
    let warm = run_salted(&mut sched, &next, 1, seed("org-a"));
    assert!(warm.cached_tokens > 0, "same salt must hit");
    assert_eq!(load(&metrics.prompt_cache_hits_total), 1);
    assert_eq!(store.stats().hits, 1);

    // Unsalted requests still share among themselves.
    let mut later = next.clone();
    later.extend([14, 15]);
    assert!(run_salted(&mut sched, &later, 1, None).cached_tokens > 0);
    assert_eq!(load(&metrics.prompt_cache_hits_total), 2);
}

#[test]
fn snapshot_restore_is_partitioned_by_cache_salt() {
    let metrics = Arc::new(BatchMetrics::new());
    let store = store(&metrics);
    let mut sched = production_scheduler(
        LoadedModel::Gemma3(tiny_gemma3()),
        vec![EOS_ID],
        DecodeStorageBackend::Paged,
        &metrics,
        Arc::clone(&store),
    );
    assert!(sched.engine.model().supports_snapshot_reuse());

    assert_eq!(
        run_salted(&mut sched, &prompt(40), 1, seed("org-a")).cached_tokens,
        0
    );
    // `prompt(n)` cycles, so a longer prompt extends the stored one.
    assert_eq!(
        run_salted(&mut sched, &prompt(48), 1, seed("org-b")).cached_tokens,
        0
    );
    assert_eq!(
        run_salted(&mut sched, &prompt(48), 1, None).cached_tokens,
        0
    );
    assert_eq!(
        load(&metrics.prompt_cache_snapshot_hits_total),
        0,
        "no cross-salt restore"
    );

    assert!(run_salted(&mut sched, &prompt(56), 1, seed("org-a")).cached_tokens > 0);
    assert_eq!(load(&metrics.prompt_cache_snapshot_hits_total), 1);
}
