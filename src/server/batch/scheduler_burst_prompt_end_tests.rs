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

//! A B=1 MTP burst leaves the prompt cache holding what classic serving
//! leaves there, on every turn of a chat (issue #4337).
//!
//! The Mellum, Nemotron-H and Qwen 3.5 fixtures each serve the same three
//! turns with and without a drafter, on the tick-cooperative slice and on the
//! run-to-completion burst (`MLXCEL_MTP_TICK_SLICE=0`). After each turn the
//! entry a next prompt would resume from is compared byte for byte, and so are
//! the snapshot and state-checkpoint entries and bytes the store holds. A
//! Qwen 3.5 pairing the exactness gate declines serves the same turns
//! classically and must store the same.

use std::sync::atomic::AtomicBool;
use std::sync::{Arc, mpsc};

use super::pad_trim::set_alignment_override_for_test;
use super::scheduler_burst_cancel_tests::{Leaving, TickSlice, WrongDrafter, enqueue_chat, tick};
use super::scheduler_burst_snapshot_tests::{force_mtp, run_mellum_chat};
use super::scheduler_dflash_routing_tests::scheduler_over;
use super::scheduler_model_owned_cache_tests::{cache_ctx, options, prompt};
use super::*;
use crate::models::speculative_exactness::{ProbeKey, seed_decision_for_test};
use crate::server::prompt_cache::{PromptCacheConfig, PromptCacheStore};

/// A width no other test seeds: the exactness verdicts are process-wide.
const BLOCK_SIZE: u32 = 3;

pub(super) fn mellum() -> LoadedModel {
    LoadedModel::Mellum(crate::models::mellum_tests::tiny_random_wrapper())
}

fn nemotron_h() -> LoadedModel {
    LoadedModel::NemotronH(crate::models::nemotron_h::tests::hybrid_mtp_model())
}

/// The two-layer Qwen 3.5 fixture with 32-wide key heads, the narrowest the
/// gated-delta kernel its MTP verify needs accepts.
fn qwen35() -> LoadedModel {
    let (mut weights, mut config) = crate::models::qwen3_5_tests::two_layer_weights_and_config(8);
    config.linear_key_head_dim = 32;
    for (name, shape) in [("in_proj_qkv", vec![132, 8]), ("conv1d", vec![132, 4, 1])] {
        let len: i32 = shape.iter().product();
        let values: Vec<f32> = (0..len).map(|i| 0.01 + (i % 17) as f32 * 0.003).collect();
        weights.insert(
            format!("model.layers.0.linear_attn.{name}.weight"),
            mlxcel_core::from_slice_f32(&values, &shape),
        );
    }
    let key = ProbeKey {
        family: crate::models::speculative_exactness::ProbeFamily::Qwen35,
        block_size: BLOCK_SIZE,
        hidden_size: config.hidden_size as u32,
        num_hidden_layers: config.num_hidden_layers as u32,
    };
    seed_decision_for_test(key, true);
    LoadedModel::Qwen35(
        crate::models::Qwen35Model::from_weights(&weights, &config).expect("the fixture builds"),
    )
}

pub(super) fn serve(
    model: LoadedModel,
    drafter: bool,
    chunk: usize,
) -> (BatchScheduler, Arc<PromptCacheStore>) {
    let store = Arc::new(PromptCacheStore::with_config(PromptCacheConfig::new(
        true,
        1 << 24,
        32,
        std::time::Duration::from_secs(600),
        4,
    )));
    let dispatch = drafter.then(|| crate::server::SpeculativeDispatch::Mtp {
        draft_model_path: "/nonexistent/mlxcel-4337/must-not-load-drafter".into(),
        block_size: BLOCK_SIZE,
        block_size_source: crate::cli::draft_block_policy::BlockSizeSource::Override,
        user_requested_explicit_kind: true,
    });
    let mut sched = scheduler_over(model, dispatch)
        .with_prompt_cache(Some(store.clone()))
        .with_prefill_chunk_policy(mlxcel_core::prefill_plan::PrefillChunkPolicy::resolve(
            Some(chunk),
        ));
    if drafter {
        force_mtp(&mut sched, BLOCK_SIZE);
        sched
            .speculative_drafter_slot
            .restore_unused(Box::new(WrongDrafter(Leaving::new(0, Vec::new()))));
    }
    (sched, store)
}

/// The snapshot a prompt extending `tokens` resumes from: its origin, its
/// length and every tensor by name. Attention rows past the length are left
/// out: they are spare room in a buffer the snapshot shares with the running
/// request, which decode and verify fill differently.
#[derive(Debug, PartialEq)]
pub(super) struct Stored {
    origin: SnapshotOrigin,
    len: usize,
    tensors: Vec<(String, Vec<u8>)>,
}

pub(super) fn stored(
    sched: &BatchScheduler,
    store: &PromptCacheStore,
    tokens: &[i32],
) -> Option<Stored> {
    let ctx = cache_ctx();
    let key =
        BatchScheduler::compose_prompt_cache_key(&ctx, tokens, sched.rope_regime_for(tokens.len()));
    let (entry, len) = store.peek_snapshot_prefix(&key, tokens)?;
    let mut tensors = entry.with_snapshot(|snapshot| {
        snapshot
            .tensor_names()
            .map(|name| {
                let mut array = mlxcel_core::copy(snapshot.tensor(name).expect("named tensor"));
                let mut end = mlxcel_core::array_shape(&array);
                let attention = name.ends_with(".keys") || name.ends_with(".values");
                if attention && end[2] > len as i32 {
                    end[2] = len as i32;
                    array = mlxcel_core::slice(&array, &[0; 4], &end);
                }
                mlxcel_core::eval(&array);
                (name.to_string(), mlxcel_core::array_to_raw_bytes(&array))
            })
            .collect::<Vec<_>>()
    });
    tensors.sort();
    Some(Stored {
        origin: entry.origin,
        len,
        tensors,
    })
}

/// The snapshot and state-checkpoint entries a store holds, and their bytes,
/// as the store accounts them against its budget. Equal on both schedulers
/// means the burst's captures cost the store what classic serving's snapshots
/// cost it, no more (an extra entry, a wider buffer) and no less.
#[derive(Debug, PartialEq)]
struct Footprint {
    snapshot_entries: usize,
    snapshot_bytes: usize,
    checkpoint_entries: usize,
    checkpoint_bytes: usize,
}

impl Footprint {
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

/// What one turn left behind.
#[derive(Debug, PartialEq)]
struct Turn {
    cached: usize,
    reply: Vec<i32>,
    inserts: u64,
    footprint: Footprint,
    stored: Option<Stored>,
}

/// Three turns, each extending the previous prompt and its reply. `chat` marks
/// the history boundary of turns 2 and 3, as the chat route does; the first
/// turn has none, and a raw completion chain has none at all. `bursts` says
/// whether every turn runs as an MTP burst: false without a drafter, and for a
/// pairing the exactness gate declines.
fn three_turns(
    model: LoadedModel,
    drafter: bool,
    bursts: bool,
    chunk: usize,
    chat: bool,
) -> Vec<Turn> {
    let (mut sched, store) = serve(model, drafter, chunk);
    let mut tokens = prompt(16);
    let mut history = None;
    (0..3)
        .map(|turn| {
            let result = run_mellum_chat(&mut sched, &tokens, history.as_deref(), 7);
            assert_eq!(
                result.speculative.is_some(),
                bursts,
                "turn {turn}: the drafter serves exactly the MTP run"
            );
            assert!(sched.prompt_cache_prompt_end_stored.is_empty());
            tokens.extend_from_slice(&result.generated_token_ids);
            history = chat.then(|| tokens.clone());
            tokens.extend([4, 3, 2, 1, 5]);
            Turn {
                cached: result.cached_tokens,
                reply: result.generated_token_ids,
                inserts: store.stats().snapshot_inserts,
                footprint: Footprint::of(&store),
                stored: stored(&sched, &store, &tokens),
            }
        })
        .collect()
}

/// `bursts` says whether the MTP scheduler's turns run as bursts, or whether
/// the exactness gate declines `model` and they are served classically.
fn assert_bursts_store_what_classic_stores(
    model: fn() -> LoadedModel,
    chunks: &[usize],
    bursts: bool,
) {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let _tail = crate::server::prompt_cache::decoded_tail::override_decoded_tail_for_test(false);
    // Classic serving pads a prefill to the accelerator tile where there is one
    // and a burst does not. The padded shape moves the last bits of the keys and
    // where a rotating window starts in its ring, and both are compared here.
    set_alignment_override_for_test(Some(false));
    for slice in ["1", "0"] {
        let _env = TickSlice::set(slice);
        for &chunk in chunks {
            for chat in [true, false] {
                let classic = three_turns(model(), false, false, chunk, chat);
                let mtp = three_turns(model(), true, bursts, chunk, chat);
                let first = classic[0].stored.as_ref().expect("classic stores turn 1");
                assert_eq!(
                    (first.origin, first.len),
                    (SnapshotOrigin::Completion, 16),
                    "a first turn stores its prompt end"
                );
                assert!(classic[1].cached > 0 && classic[2].cached > classic[1].cached);
                for (turn, (mtp, classic)) in mtp.iter().zip(&classic).enumerate() {
                    assert!(
                        mtp == classic,
                        "slice {slice}, chunk {chunk}, chat {chat}, turn {turn}: \
                         cached {} vs {}, reply {:?} vs {:?}, inserts {} vs {}, \
                         footprint {:?} vs {:?}, entry {:?} vs {:?}",
                        mtp.cached,
                        classic.cached,
                        mtp.reply,
                        classic.reply,
                        mtp.inserts,
                        classic.inserts,
                        mtp.footprint,
                        classic.footprint,
                        mtp.stored.as_ref().map(|s| (s.origin, s.len)),
                        classic.stored.as_ref().map(|s| (s.origin, s.len)),
                    );
                }
            }
        }
    }
    set_alignment_override_for_test(None);
}

#[test]
fn mellum_bursts_store_what_classic_serving_stores() {
    assert_bursts_store_what_classic_stores(mellum, &[512, 5], true);
}

#[test]
fn nemotron_h_bursts_store_what_classic_serving_stores() {
    assert_bursts_store_what_classic_stores(nemotron_h, &[512, 5], true);
}

/// Qwen 3.5 MTP runs on Metal only.
#[test]
fn qwen35_bursts_store_what_classic_serving_stores() {
    if !mlxcel_core::metal_is_available() {
        return;
    }
    assert_bursts_store_what_classic_stores(qwen35, &[512, 5], true);
}

/// The two-layer Qwen 3.5 fixture as it is, with 2-wide key heads: the
/// chain-parity geometry rejects them, so the exactness gate declines its MTP
/// pairing on every backend, as it declines every Qwen 3.5 pairing off Metal.
fn declined_qwen35() -> LoadedModel {
    LoadedModel::Qwen35(crate::models::qwen3_5_tests::two_layer_model())
}

/// A pairing the exactness gate declines serves every turn classically, on
/// the tick slice and on the run-to-completion burst, and stores what classic
/// serving stores. The run-to-completion burst builds no capture for it
/// (`legacy_burst_takes_prefill_capture`).
#[test]
fn a_declined_qwen35_pairing_stores_what_classic_serving_stores() {
    assert_bursts_store_what_classic_stores(declined_qwen35, &[512, 5], false);
}

/// A burst that stored its history snapshot is recorded as such, so its finish
/// does not log that the turn left none. The record was read from the store's
/// KV insert count, which a snapshot does not move.
#[test]
fn a_burst_that_stores_its_history_snapshot_is_recorded() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let _env = TickSlice::set("1");
    let (mut sched, store) = serve(mellum(), true, 512);
    let _answer = enqueue_chat(&mut sched, &prompt(16), 8);
    let id = sched.prefill_queue.iter().next().expect("queued").seq_id;
    tick(&mut sched);
    assert!(sched.speculative_slice.is_some(), "the burst is running");
    assert_eq!(store.stats().snapshot_inserts, 1);
    assert!(sched.burst_boundary_captured.contains(&id));
}

/// Enqueue a chat turn whose history boundary is `history`, without running
/// it. Returns its id, the prefix it adopted and its answer channel.
fn admit_turn(
    sched: &mut BatchScheduler,
    tokens: &[i32],
    history: &[i32],
) -> (SequenceId, usize, mpsc::Receiver<GenerateEvent>) {
    let (tx, rx) = mpsc::channel();
    let mut opts = options();
    opts.ignore_eos = true;
    opts.max_tokens = 3;
    let mut ctx = cache_ctx();
    ctx.history_prefix_tokens = Some(history.to_vec());
    opts.prompt_cache_ctx = Some(ctx);
    sched.enqueue_request(
        "prompt".to_string(),
        Some(tokens.to_vec()),
        opts,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        tx,
        Arc::new(AtomicBool::new(false)),
        true,
    );
    let seq = sched.prefill_queue.iter().last().expect("queued");
    (seq.seq_id, seq.prefill_start_offset, rx)
}

fn finish(sched: &mut BatchScheduler, rx: &mpsc::Receiver<GenerateEvent>) {
    for _ in 0..64 {
        tick(sched);
        for event in rx.try_iter() {
            match event {
                GenerateEvent::Done(_) => return,
                GenerateEvent::Error(err) => panic!("unexpected generation error: {err}"),
                _ => {}
            }
        }
    }
    panic!("the request did not finish");
}

/// A chat turn whose adopted prefix covers its history boundary is recorded at
/// admission (issue #4401), so a burst finishing it does not log that the turn
/// left no boundary snapshot: the snapshot it resumed from is in the store, as
/// for a regenerated turn or one resuming from the #1144 warm-up entry. A cold
/// turn and a turn whose adopted prefix stops short of its own boundary are
/// not recorded, and release clears the record.
#[test]
fn a_turn_whose_adopted_prefix_covers_its_boundary_is_recorded() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let (mut sched, _store) = serve(mellum(), false, 512);
    let tokens = prompt(16);
    let history = &tokens[..10];

    let (cold, adopted, rx) = admit_turn(&mut sched, &tokens, history);
    assert_eq!(adopted, 0, "the store starts empty");
    assert!(!sched.prompt_cache_boundary_adopted.contains(&cold));
    finish(&mut sched, &rx);

    // The cold prefill stored the boundary snapshot; the same turn again
    // resumes from it.
    let (again, adopted, rx) = admit_turn(&mut sched, &tokens, history);
    assert_eq!(adopted, history.len());
    assert!(sched.prompt_cache_boundary_adopted.contains(&again));
    finish(&mut sched, &rx);
    assert!(
        sched.prompt_cache_boundary_adopted.is_empty(),
        "release clears the record"
    );

    // The next turn adopts the same snapshot, which ends before its boundary.
    let mut next = tokens.clone();
    next.extend([4, 3, 2, 1, 5]);
    let (later, adopted, rx) = admit_turn(&mut sched, &next, &next[..tokens.len()]);
    assert_eq!(adopted, history.len());
    assert!(!sched.prompt_cache_boundary_adopted.contains(&later));
    finish(&mut sched, &rx);
}
