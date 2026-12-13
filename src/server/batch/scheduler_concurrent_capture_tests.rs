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

//! A history-boundary snapshot captured while another row is decoding
//! restores exactly like one captured alone (issue #3907).
//!
//! Qwen 3.5 never left-pads (`Qwen35Model::supports_padded_prefill` is
//! false), so a second request of a different length is prefilled alone,
//! between the first row's decode steps, and only then joins the shared
//! decode. Its boundary snapshot is taken after that single-row boundary
//! piece. These tests pin the contract that follows: the stored state is the
//! one a solo request stores, tensor for tensor, and a later request that
//! restores it decodes the tokens and logprobs of a cold solo run with the
//! same boundary split.
//!
//! What they do not claim: the concurrent request's own output is decoded at
//! B=2, and a batched decode step is not guaranteed to reduce in the order of
//! a B=1 step, so that output may differ from the solo run at a near tie.
//! `docs/CONTINUOUS_BATCHING.md` records that difference (the batch-shape
//! paragraph under "One prefill plan, and when a prompt-cache hit reproduces
//! a miss").

use std::sync::atomic::AtomicBool;
use std::sync::{Arc, mpsc};
use std::time::Duration;

use super::scheduler_model_owned_cache_tests::{cache_ctx, options};
use super::*;
use crate::server::model_provider::{GenerateEvent, GenerationResult};
use crate::server::prompt_cache::{PromptCacheConfig, PromptCacheStore};
use mlxcel_core::sampling::{LogprobsConfig, TokenLogprobData};

const VOCAB: usize = 8;
/// Completion tokens of every long-prompt request.
const MAX_TOKENS: usize = 6;
/// The long prompt's history boundary; the rest is the generation scaffold.
const BOUNDARY: usize = 14;

fn store() -> Arc<PromptCacheStore> {
    Arc::new(PromptCacheStore::with_config(PromptCacheConfig::new(
        true,
        1 << 20,
        32,
        Duration::from_secs(600),
        4,
    )))
}

fn scheduler(store: Arc<PromptCacheStore>) -> BatchScheduler {
    let (_tx, rx) = mpsc::channel();
    let sched = BatchScheduler::with_config(
        LoadedModel::Qwen35(crate::models::qwen3_5_tests::two_layer_model()),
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
        1,
        DecodeStorageBackend::Dense,
    )
    .with_prompt_cache(Some(store));
    install_thread_local_default_stream(sched.generation_stream.as_ref());
    sched
}

fn short_prompt() -> Vec<i32> {
    (0..6).map(|i| (i * 3 + 1) % 7).collect()
}

fn long_prompt() -> Vec<i32> {
    let mut tokens: Vec<i32> = (0..BOUNDARY).map(|i| ((i * 5 + 2) % 7) as i32).collect();
    tokens.extend([7, 6, 5]);
    tokens
}

/// One submitted request and what it has streamed so far.
struct Pending {
    rx: mpsc::Receiver<GenerateEvent>,
    logprobs: Vec<TokenLogprobData>,
    done: Option<GenerationResult>,
}

impl Pending {
    fn poll(&mut self) {
        while self.done.is_none() {
            match self.rx.try_recv() {
                Ok(GenerateEvent::TokenWithLogprobs(_, _, lp)) => self.logprobs.push(lp),
                Ok(GenerateEvent::Done(mut result)) => {
                    if result.logprobs.is_none() {
                        result.logprobs = Some(std::mem::take(&mut self.logprobs));
                    }
                    self.done = Some(result);
                }
                Ok(GenerateEvent::Error(err)) => panic!("generation failed: {err}"),
                Ok(_) => {}
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => panic!("response channel closed"),
            }
        }
    }
}

/// Submit `prompt`; a `history` length gives it a history boundary there.
fn submit(
    sched: &mut BatchScheduler,
    prompt: Vec<i32>,
    history: Option<usize>,
    max_tokens: usize,
) -> Pending {
    let mut opts = options();
    opts.max_tokens = max_tokens;
    opts.ignore_eos = true;
    opts.logprobs = LogprobsConfig {
        enabled: true,
        top_k: VOCAB,
        ..Default::default()
    };
    let mut ctx = cache_ctx();
    ctx.history_prefix_tokens = history.map(|len| prompt[..len].to_vec());
    opts.prompt_cache_ctx = Some(ctx);
    let (tx, rx) = mpsc::channel();
    sched.enqueue_request(
        "prompt".to_string(),
        Some(prompt),
        opts,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        tx,
        Arc::new(AtomicBool::new(false)),
        true,
    );
    Pending {
        rx,
        logprobs: Vec::new(),
        done: None,
    }
}

/// Run one scheduler action; returns the decode width when it decoded.
fn tick(sched: &mut BatchScheduler) -> Option<usize> {
    let width = match sched.decide_action() {
        BatchSchedulerAction::Prefill(id) => {
            sched.execute_prefill(id);
            None
        }
        BatchSchedulerAction::Decode(ids) => {
            sched.execute_decode_step(&ids);
            Some(ids.len())
        }
        BatchSchedulerAction::Idle => None,
        other => panic!("unexpected scheduler action {other:?}"),
    };
    sched.finalize_completed();
    width
}

/// Drive the scheduler until every request finished; returns the widest
/// decode step it ran.
fn drive(sched: &mut BatchScheduler, pending: &mut [&mut Pending]) -> usize {
    let mut widest = 0;
    for _ in 0..256 {
        pending.iter_mut().for_each(|p| p.poll());
        if pending.iter().all(|p| p.done.is_some()) {
            return widest;
        }
        widest = widest.max(tick(sched).unwrap_or(0));
    }
    panic!("requests did not finish");
}

/// Generated tokens with every step's full logprob row, bit for bit.
fn trace(pending: &Pending) -> (Vec<i32>, Vec<Vec<(i32, u32)>>) {
    let result = pending.done.as_ref().expect("finished request");
    let rows: Vec<Vec<(i32, u32)>> = result
        .logprobs
        .as_ref()
        .expect("logprobs requested")
        .iter()
        .map(|step| {
            let mut row: Vec<(i32, u32)> = step
                .top_alternatives
                .iter()
                .map(|&(id, lp)| (id, lp.to_bits()))
                .collect();
            row.sort_by_key(|&(id, _)| id);
            row
        })
        .collect();
    let tokens = result.generated_token_ids.clone();
    assert_eq!(tokens.len(), MAX_TOKENS, "every requested token came back");
    assert_eq!(rows.len(), MAX_TOKENS, "one logprob row per token");
    assert!(
        rows.iter().all(|row| row.len() == VOCAB),
        "every logprob row covers the vocabulary"
    );
    (tokens, rows)
}

fn cached_tokens(pending: &Pending) -> usize {
    pending
        .done
        .as_ref()
        .expect("finished request")
        .cached_tokens
}

/// The boundary snapshot `store` holds for the long prompt.
fn boundary_entry(
    sched: &BatchScheduler,
    store: &PromptCacheStore,
) -> Arc<crate::server::prompt_cache::ModelSnapshotEntry> {
    let prompt = long_prompt();
    let ctx = cache_ctx();
    let key = BatchScheduler::compose_prompt_cache_key(
        &ctx,
        &prompt,
        sched.rope_regime_for(prompt.len()),
    );
    let (entry, matched) = store
        .peek_snapshot_prefix(&key, &prompt)
        .expect("the long prompt's boundary snapshot");
    assert_eq!(
        matched, BOUNDARY,
        "the boundary snapshot is the stored prefix"
    );
    entry
}

/// A cold solo run of the long prompt (split at the boundary, decoded at
/// B=1) and the boundary snapshot it stored.
fn solo_reference() -> (
    (Vec<i32>, Vec<Vec<(i32, u32)>>),
    Arc<crate::server::prompt_cache::ModelSnapshotEntry>,
) {
    let store = store();
    let mut sched = scheduler(store.clone());
    let mut long = submit(&mut sched, long_prompt(), Some(BOUNDARY), MAX_TOKENS);
    drive(&mut sched, &mut [&mut long]);
    assert_eq!(cached_tokens(&long), 0, "the reference runs cold");
    (trace(&long), boundary_entry(&sched, &store))
}

#[test]
fn a_boundary_snapshot_captured_beside_a_decoding_row_equals_the_solo_capture() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (_, solo_entry) = solo_reference();

    let store = store();
    let mut sched = scheduler(store.clone());
    // The short row is admitted first and decodes, so the long row's
    // boundary piece runs while another row is live in the batch.
    let mut short = submit(&mut sched, short_prompt(), None, 12);
    for _ in 0..3 {
        tick(&mut sched);
    }
    assert!(short.done.is_none() && sched.active_batch.len() == 1);
    let mut long = submit(&mut sched, long_prompt(), Some(BOUNDARY), MAX_TOKENS);
    let widest = drive(&mut sched, &mut [&mut short, &mut long]);
    assert_eq!(widest, 2, "the two rows shared decode steps");
    assert_eq!(
        cached_tokens(&long),
        0,
        "the concurrent long request ran cold"
    );

    let entry = boundary_entry(&sched, &store);
    entry.with_snapshot(|got| {
        solo_entry.with_snapshot(|want| {
            assert_eq!(got.token_len(), want.token_len());
            let names: Vec<&str> = want.tensor_names().collect();
            assert_eq!(got.tensor_names().collect::<Vec<_>>(), names);
            assert!(!names.is_empty());
            for name in names {
                let (a, b) = (got.tensor(name).unwrap(), want.tensor(name).unwrap());
                assert!(
                    mlxcel_core::item_bool(&mlxcel_core::array_equal(a, b, false)),
                    "snapshot tensor {name} differs from the solo capture"
                );
            }
        })
    });
}

#[test]
fn a_snapshot_captured_beside_a_decoding_row_restores_like_a_cold_solo_run() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (reference, _) = solo_reference();

    let store = store();
    let mut sched = scheduler(store.clone());
    let mut short = submit(&mut sched, short_prompt(), None, 12);
    for _ in 0..3 {
        tick(&mut sched);
    }
    let mut long = submit(&mut sched, long_prompt(), Some(BOUNDARY), MAX_TOKENS);
    let widest = drive(&mut sched, &mut [&mut short, &mut long]);
    assert_eq!(widest, 2, "the two rows shared decode steps");
    assert_eq!(
        cached_tokens(&long),
        0,
        "the concurrent long request ran cold"
    );

    // Sequential rerun on the same server: it restores the boundary captured
    // above and must decode exactly what the cold solo run decoded.
    let mut again = submit(&mut sched, long_prompt(), Some(BOUNDARY), MAX_TOKENS);
    drive(&mut sched, &mut [&mut again]);
    assert_eq!(
        cached_tokens(&again),
        BOUNDARY,
        "the rerun adopts the boundary"
    );
    let (tokens, logprobs) = trace(&again);
    assert_eq!(
        tokens, reference.0,
        "restored tokens match the cold solo run"
    );
    assert_eq!(
        logprobs, reference.1,
        "restored logprobs match the cold solo run bit for bit"
    );
}
