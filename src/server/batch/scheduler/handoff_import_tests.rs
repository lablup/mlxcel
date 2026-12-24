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

//! The checks of a handoff payload, and the block budget of its import (#4353),
//! on the one-layer Llama whose reply to token `t` is `t + 1` modulo 16.

use super::super::cycle_llama_scheduler_for_tests;
use super::super::scheduler_model_owned_cache_tests::options;
use super::*;
use crate::distributed::kv_cache_serde::types::{
    SerializablePagedBlock, SerializablePagedLayerState,
};
use crate::distributed::kv_cache_serde::{
    SerializableCacheState, deserialize_cache_state, serialize_cache_state,
};
use crate::server::prompt_cache::{ApcConfig, PromptCacheConfig};
use mlxcel_core::generate::SamplingConfig;
use std::time::Duration;

const VOCAB: i32 = 16;
const BLOCK: usize = DEFAULT_PAGED_BLOCK_SIZE;

/// The payload of an `n`-token prompt.
fn payload(n: usize) -> Bytes {
    let (tx, _rx) = mpsc::channel();
    let prompt = (0..n as i32).map(|i| i % VOCAB).collect();
    let handoff = cycle_llama_scheduler_for_tests().prefill_text_request_for_handoff(
        prompt,
        SamplingConfig::greedy(),
        1000,
        -1,
        false,
        tx,
        Default::default(),
        &mut || false,
    );
    handoff.unwrap().unwrap().0.into()
}

fn request() -> (HandoffRequest, mpsc::Receiver<GenerateEvent>) {
    let (response_tx, rx) = mpsc::channel();
    let request = HandoffRequest {
        max_tokens: 1000,
        sampling: SamplingConfig::greedy(),
        reasoning_budget: -1,
        thinking_enter_block_on_start: false,
        response_tx,
        feedback: None,
    };
    (request, rx)
}

/// Make the `n`-token prompt an active row of `scheduler`.
fn activate(scheduler: &mut BatchScheduler, n: usize) -> mpsc::Receiver<GenerateEvent> {
    let (request, rx) = request();
    scheduler
        .import_handoff(&payload(n), Some(n as u32), request)
        .unwrap();
    rx
}

fn begin(scheduler: &mut BatchScheduler, n: usize) -> anyhow::Result<HandoffImport> {
    let shape = scheduler.ensure_handoff_shape()?;
    let parsed = ParsedHandoff::parse(&payload(n), &shape, Some(n as u32))?;
    scheduler.begin_handoff_import(parsed, request().0)
}

fn live(scheduler: &BatchScheduler) -> usize {
    let pool = scheduler.engine.pool().paged_pool_ref();
    pool.map_or(0, |pool| pool.live_block_count())
}

/// Leave the pool `free` blocks beyond those in use now.
fn allow(scheduler: &mut BatchScheduler, free: usize) {
    let budget = live(scheduler) + free;
    let pool = scheduler.engine.pool_mut();
    pool.set_paged_block_budget(Some(budget));
}

/// The tokens received so far, or the error that ended the row.
fn received(rx: &mpsc::Receiver<GenerateEvent>) -> Result<usize, String> {
    let mut tokens = 0;
    for event in rx.try_iter() {
        match event {
            GenerateEvent::Error(error) => return Err(error),
            GenerateEvent::Token(..) => tokens += 1,
            _ => {}
        }
    }
    Ok(tokens)
}

/// The import has its blocks before its first step, so the pool shows an active
/// row what is really left. When that is too little, the import gives way.
#[test]
fn an_import_gives_way_to_an_active_row() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut scheduler = cycle_llama_scheduler_for_tests();
    // The next token fills the first block, and the one after needs another.
    let active = activate(&mut scheduler, BLOCK - 1);
    let before = live(&scheduler);
    allow(&mut scheduler, 10);
    let mut import = begin(&mut scheduler, 300).unwrap();
    assert_eq!(live(&scheduler), before + 10);
    assert!(!scheduler.step_handoff_import(&mut import).unwrap());

    assert!(scheduler.decode_handoff_step());
    assert!(!scheduler.step_handoff_import(&mut import).unwrap());
    assert!(scheduler.decode_handoff_step());
    assert_eq!(live(&scheduler), before + 1);
    let error = scheduler.step_handoff_import(&mut import).unwrap_err();
    assert_eq!(error.to_string(), LOST_BLOCKS);
    scheduler.abort_handoff_import(import);

    assert!(scheduler.decode_handoff_step());
    assert_eq!(live(&scheduler), before + 1);
    assert!(received(&active).unwrap() > 0);
    // The next import finds the scheduler free.
    let import = begin(&mut scheduler, 200).unwrap();
    scheduler.abort_handoff_import(import);
    assert_eq!(live(&scheduler), before + 1);
}

/// Writes `bytes` of KV per import step until it is dropped.
struct StepBytes;

impl StepBytes {
    fn set(bytes: usize) -> Self {
        TEST_STEP_BYTES.set(bytes);
        Self
    }
}

impl Drop for StepBytes {
    fn drop(&mut self) {
        TEST_STEP_BYTES.set(1);
    }
}

/// A step that writes several blocks of a layer at once restores the same KV as
/// one block per step, also into the scattered rows of finished sequences.
#[test]
fn an_import_restores_the_same_kv_whatever_a_step_writes() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let state = deserialize_cache_state(&payload(300)).unwrap();
    let first = &state.paged_blocks[0];
    let block = first.keys.data.len() + first.values.data.len();
    let sent: Vec<_> = state
        .paged_blocks
        .iter()
        .map(|b| (b.keys.data.clone(), b.values.data.clone()))
        .collect();
    assert_eq!(sent.len(), 10);
    // The last block is partly filled, but the import writes all of it.
    for (bytes, steps) in [(1, 10), (3 * block, 4), (3 * block - 1, 4), (usize::MAX, 1)] {
        let _step = StepBytes::set(bytes);
        let mut scheduler = cycle_llama_scheduler_for_tests();
        let kept: Vec<_> = [BLOCK, 3 * BLOCK, 2 * BLOCK, BLOCK]
            .map(|n| {
                let import = begin(&mut scheduler, n).unwrap();
                let id = import.seq.seq_id;
                let mut import = Some(import);
                while !scheduler
                    .step_handoff_import(import.as_mut().unwrap())
                    .unwrap()
                {}
                scheduler
                    .finish_handoff_import(import.take().unwrap())
                    .unwrap();
                id
            })
            .into();
        scheduler.cancel_handoff(kept[0]);
        scheduler.cancel_handoff(kept[2]);
        let mut import = begin(&mut scheduler, 300).unwrap();
        let mut taken = 1;
        while !scheduler.step_handoff_import(&mut import).unwrap() {
            taken += 1;
        }
        assert_eq!(taken, steps, "{bytes} bytes per step");
        let id = scheduler.finish_handoff_import(import).unwrap();
        let pool = scheduler.engine.pool();
        let restored = crate::distributed::kv_cache_serde::serialize_cache_pool_sequence(
            pool,
            id,
            None,
            Vec::new(),
        )
        .unwrap();
        let restored: Vec<_> = restored
            .paged_blocks
            .iter()
            .map(|b| (b.keys.data.clone(), b.values.data.clone()))
            .collect();
        assert!(restored == sent, "{bytes} bytes per step");
    }
}

/// The import is the first to wait for a decode step in flight, and MLX reports
/// the failure of that step only once. The rows must not go on with its tokens.
#[test]
fn a_decode_step_that_failed_during_an_import_ends_its_rows() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    for in_flight in [true, false] {
        let mut scheduler = cycle_llama_scheduler_for_tests();
        let rows = [activate(&mut scheduler, 4), activate(&mut scheduler, 5)];
        assert!(scheduler.decode_handoff_step());
        let before = live(&scheduler);
        let mut import = begin(&mut scheduler, 300).unwrap();
        assert!(!scheduler.step_handoff_import(&mut import).unwrap());
        assert!(scheduler.decode_handoff_step());
        for row in &rows {
            assert!(received(row).unwrap() > 0);
        }
        assert!(scheduler.decode_lookahead.is_some(), "no step is in flight");
        if !in_flight {
            scheduler.discard_lookahead();
        }
        let failures = scheduler.consecutive_decode_eval_failures;

        SUBMITTED_WORK_FAILURE.set(Some("injected GPU failure".to_owned()));
        let error = scheduler.step_handoff_import(&mut import).unwrap_err();
        assert!(
            error.to_string().contains("injected GPU failure"),
            "{error}"
        );
        scheduler.abort_handoff_import(import);
        for row in &rows {
            let ended = received(row).unwrap_err();
            assert!(ended.contains("injected GPU failure"), "{ended}");
            let more = row
                .try_iter()
                .any(|event| matches!(event, GenerateEvent::Error(_) | GenerateEvent::Token(..)));
            assert!(!more, "the row went on");
        }
        assert_eq!(scheduler.consecutive_decode_eval_failures, failures + 1);
        assert!(scheduler.active_batch.is_empty());
        assert!(live(&scheduler) < before, "the rows kept their blocks");

        // One failure does not stop the node.
        let row = activate(&mut scheduler, 4);
        assert!(scheduler.decode_handoff_step());
        assert!(received(&row).unwrap() > 0);
    }
}

/// An import must leave room for the next token of the active rows and for its
/// own. One that does not fit is refused before it takes a block.
#[test]
fn an_import_without_room_is_refused_before_its_first_block() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // The active row and the import need one more block each if they end at a
    // block boundary.
    for (active, prompt, need) in [
        (BLOCK, 300, 11),
        (BLOCK, 320, 12),
        (BLOCK - 1, 320, 11),
        (BLOCK - 1, 300, 10),
    ] {
        let mut scheduler = cycle_llama_scheduler_for_tests();
        let row = activate(&mut scheduler, active);
        let before = live(&scheduler);
        allow(&mut scheduler, need - 1);
        let refused = begin(&mut scheduler, prompt).err().unwrap().to_string();
        assert!(refused.contains("no room for the handoff"), "{refused}");
        assert_eq!(live(&scheduler), before);
        allow(&mut scheduler, need);
        let import = begin(&mut scheduler, prompt).unwrap();
        scheduler.abort_handoff_import(import);
        assert!(scheduler.decode_handoff_step());
        received(&row).unwrap();
    }
}

/// A cached prefix nobody uses is evicted for an import, as for any prompt.
#[test]
fn an_import_evicts_an_idle_prefix() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let apc = ApcConfig {
        enabled: true,
        block_size: BLOCK,
        ..Default::default()
    };
    let config = PromptCacheConfig::new(true, 1 << 24, 32, Duration::from_secs(600), 4);
    let store = Arc::new(PromptCacheStore::with_config(config.with_apc(apc)));
    let mut scheduler = cycle_llama_scheduler_for_tests().with_prompt_cache(Some(store));
    let (tx, rx) = mpsc::channel();
    let mut opts = options();
    opts.max_tokens = 2;
    scheduler.enqueue_request(
        "prompt".to_owned(),
        Some((0..200).map(|i| i % VOCAB).collect()),
        opts,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        tx,
        Default::default(),
        true,
    );
    for _ in 0..50 {
        match scheduler.decide_action() {
            BatchSchedulerAction::Prefill(id) => {
                scheduler.prepare_admission();
                scheduler.execute_prefill_action(id);
            }
            BatchSchedulerAction::Decode(ids) => scheduler.execute_decode_step(&ids),
            _ => break,
        }
        scheduler.finalize_completed();
    }
    received(&rx).unwrap();
    assert!(scheduler.active_batch.is_empty());
    assert!(live(&scheduler) >= 6, "the prefix was not cached");

    allow(&mut scheduler, 5);
    let import = begin(&mut scheduler, 300).unwrap();
    scheduler.abort_handoff_import(import);
}

/// A decode node cannot prefill, so a row that is preempted for its blocks ends
/// with an error rather than wait in a queue nobody serves.
#[test]
fn a_preempted_row_of_a_decode_node_ends_with_an_error() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut scheduler = cycle_llama_scheduler_for_tests();
    let rows = [
        activate(&mut scheduler, BLOCK),
        activate(&mut scheduler, BLOCK),
    ];
    allow(&mut scheduler, 1);
    assert!(scheduler.decode_handoff_step());
    let ended: Vec<_> = rows.iter().filter_map(|rx| received(rx).err()).collect();
    assert!(
        matches!(ended.as_slice(), [error] if error.contains("KV cache budget")),
        "{ended:?}"
    );
    assert!(scheduler.prefill_queue.is_empty());
    assert_eq!(scheduler.active_batch.len(), 1);
    // One prompt block and the one that both wanted.
    assert_eq!(live(&scheduler), 2);
}

/// [`payload`] of 40 tokens (two blocks), changed by `change`, against `shape`.
fn parse(
    shape: &HandoffShape,
    prompt: Option<u32>,
    change: impl FnOnce(&mut SerializableCacheState),
) -> anyhow::Result<ParsedHandoff> {
    let mut state = deserialize_cache_state(&payload(40)).unwrap();
    change(&mut state);
    ParsedHandoff::parse(
        &serialize_cache_state(&state).unwrap().into(),
        shape,
        prompt,
    )
}

/// A token id is an index into the embedding and the logits.
#[test]
fn a_token_outside_the_vocabulary_is_refused() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let shape = cycle_llama_scheduler_for_tests()
        .ensure_handoff_shape()
        .unwrap();
    assert_eq!(shape.vocab, VOCAB);
    for prompt in [Some(40), None] {
        for id in [0, VOCAB - 1] {
            parse(&shape, prompt, |s| s.token_history[7] = id).unwrap();
            parse(&shape, prompt, |s| s.generated_tokens[0] = id).unwrap();
        }
        for id in [i32::MIN, -1, VOCAB, i32::MAX] {
            for refused in [
                parse(&shape, prompt, |s| s.token_history[7] = id),
                parse(&shape, prompt, |s| s.generated_tokens[0] = id),
            ] {
                let error = refused.err().unwrap().to_string();
                assert!(error.contains("outside the vocabulary"), "{id}: {error}");
            }
        }
    }
}

/// The KV must be that of the ticket's prompt, layer by layer.
#[test]
fn a_block_table_that_does_not_match_the_prompt_is_refused() {
    fn layer(state: &mut SerializableCacheState) -> &mut SerializablePagedLayerState {
        &mut state.paged_state.as_mut().unwrap().layers[0]
    }
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let shape = cycle_llama_scheduler_for_tests()
        .ensure_handoff_shape()
        .unwrap();
    let changes: [(&str, fn(&mut SerializableCacheState)); 5] = [
        ("shorter", |s| layer(s).len = 39),
        ("longer", |s| layer(s).len = 41),
        ("trimmed", |s| layer(s).logical_start = 1),
        ("a block short", |s| {
            layer(s).block_ids.pop();
            layer(s).len = 32;
            s.paged_blocks.pop();
        }),
        ("a block over", |s| {
            let last = s.paged_blocks.last().unwrap();
            let extra = SerializablePagedBlock {
                block_id: 1 << 40,
                layer_idx: 0,
                keys: last.keys.clone(),
                values: last.values.clone(),
            };
            s.paged_blocks.push(extra);
            layer(s).block_ids.push(1 << 40);
        }),
    ];
    for (name, change) in changes {
        assert!(parse(&shape, Some(40), change).is_err(), "{name}");
    }
    // The bookkeeping is derived, whatever the sender wrote.
    let parsed = parse(&shape, Some(40), |s| {
        s.metadata.prompt_len = 7;
        s.metadata.current_offset = -5;
    });
    let metadata = parsed.unwrap().metadata;
    assert_eq!((metadata.prompt_len, metadata.current_offset), (40, 41));
}

/// A layer that reuses another one's KV (cross-layer attention) has none of its
/// own, on both nodes.
#[test]
fn a_layer_without_kv_must_be_empty_in_the_payload_too() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut shape = cycle_llama_scheduler_for_tests()
        .ensure_handoff_shape()
        .unwrap();
    assert_eq!(*shape.kept_layers, [true]);
    let two_layers = |s: &mut SerializableCacheState| {
        let table = s.paged_state.as_mut().unwrap();
        table.bytes_per_block.push(table.bytes_per_block[0]);
        table.layers.push(SerializablePagedLayerState {
            block_ids: Vec::new(),
            len: 0,
            logical_start: 0,
        });
        s.entries.push(s.entries[0].clone());
        s.metadata.num_layers = 2;
    };
    shape.geometry.num_layers = 2;
    shape.kept_layers = [true, false].into();
    parse(&shape, Some(40), two_layers).unwrap();
    for kept in [[true, true], [false, true]] {
        shape.kept_layers = kept.into();
        assert!(parse(&shape, Some(40), two_layers).is_err(), "{kept:?}");
    }
}
