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

//! A client leaving mid-burst, through the scheduler (#4307): its row ends
//! early and is released once, and the rows that shared its burst are
//! answered as if it had stayed.
//!
//! The drafters only propose wrong tokens, so a round commits one token and
//! every burst takes many rounds.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::time::Duration;

use mlxcel_core::MlxArray;
use mlxcel_core::drafter::{Drafter, DrafterError, DrafterKind, SharedKv};
use mlxcel_core::generate::SamplingConfig;

use super::scheduler_dflash_routing_tests::{enqueue_for, scheduler_over};
use super::*;
use crate::server::batch::speculative_burst_tests::{
    missing_drafter_dflash_dispatch, seed_qwen35_exactness_verdict,
};
use crate::server::model_provider::{GenerateEvent, GenerationResult};

const BUDGET: usize = 40;

/// Counts draft calls and sets every flag in `leaving` during call `at`.
struct Leaving {
    calls: AtomicUsize,
    at: usize,
    leaving: Vec<Arc<AtomicBool>>,
}

impl Leaving {
    fn new(at: usize, leaving: Vec<Arc<AtomicBool>>) -> Self {
        Self {
            calls: AtomicUsize::new(0),
            at,
            leaving,
        }
    }

    fn drafted(&self) {
        if self.calls.fetch_add(1, Ordering::Relaxed) + 1 == self.at {
            for flag in &self.leaving {
                flag.store(true, Ordering::Release);
            }
        }
    }
}

/// A batched drafter for the Qwen 3.5 fixture.
struct WrongDrafter(Leaving);

impl Drafter for WrongDrafter {
    fn bind(&mut self, _: &dyn LanguageModel) -> Result<(), DrafterError> {
        Ok(())
    }
    fn set_shared_kv(
        &mut self,
        _: SharedKv<'_>,
        _: usize,
        _: usize,
        _: usize,
    ) -> Result<(), DrafterError> {
        Ok(())
    }
    fn prefer_requested_block_size(&self) -> bool {
        true
    }
    fn draft_block(
        &mut self,
        _: i32,
        _: Option<&MlxArray>,
        width: usize,
        _: &SamplingConfig,
    ) -> Result<Vec<i32>, DrafterError> {
        self.0.drafted();
        Ok(vec![0; width - 1])
    }
    fn draft_block_batched(
        &mut self,
        bonuses: &[i32],
        _: Option<&MlxArray>,
        width: usize,
        _: &SamplingConfig,
    ) -> Result<Vec<Vec<i32>>, DrafterError> {
        self.0.drafted();
        Ok(vec![vec![0; width - 1]; bonuses.len()])
    }
    fn sanitize(&mut self, _: &mut mlxcel_core::weights::WeightMap) -> Result<(), DrafterError> {
        Ok(())
    }
    fn kind(&self) -> DrafterKind {
        DrafterKind::Dflash
    }
}

fn glimmer() -> BatchScheduler {
    let block_size = 7;
    let model = super::scheduler_muse_glimmer_support::tiny_muse_model();
    model.text.seed_window_verdicts(4, block_size);
    scheduler_over(
        LoadedModel::MuseGlimmerVLM(model),
        Some(missing_drafter_dflash_dispatch(block_size as u32)),
    )
}

fn glimmer_drafter(leaving: Leaving) -> Box<dyn Drafter> {
    Box::new(
        crate::models::muse_glimmer::drafter_backoff_tests::ScriptedDrafter {
            propose: Box::new(move |_, i| {
                if i == 1 {
                    leaving.drafted();
                }
                0
            }),
            cost: Duration::ZERO,
            window: None,
            seen: Default::default(),
        },
    )
}

fn qwen() -> BatchScheduler {
    let block_size = 5;
    let model = crate::models::qwen3_5_tests::two_layer_model();
    seed_qwen35_exactness_verdict(&model, block_size, true);
    scheduler_over(
        LoadedModel::Qwen35(model),
        Some(missing_drafter_dflash_dispatch(block_size)),
    )
}

fn result(rx: &mpsc::Receiver<GenerateEvent>) -> GenerationResult {
    let mut results = rx.try_iter().filter_map(|event| match event {
        GenerateEvent::Done(result) => Some(result),
        GenerateEvent::Error(error) => panic!("burst failed: {error}"),
        _ => None,
    });
    let result = results.next().expect("the burst answers the request");
    assert!(results.next().is_none(), "a request is answered once");
    result
}

/// Run `prompts` as one burst in which `leaves`, if any, cancels during draft
/// call `at`, and check every request was released once.
fn run(
    mut sched: BatchScheduler,
    drafter: impl FnOnce(Leaving) -> Box<dyn Drafter>,
    prompts: &[&[i32]],
    leaves: Option<usize>,
    at: usize,
) -> Vec<GenerationResult> {
    let answers: Vec<_> = prompts
        .iter()
        .map(|prompt| enqueue_for(&mut sched, prompt, SamplingConfig::greedy(), BUDGET))
        .collect();
    let (ids, flags): (Vec<_>, Vec<_>) = sched
        .prefill_queue
        .iter()
        .map(|seq| (seq.seq_id, seq.cancelled.clone()))
        .unzip();
    let leaving = leaves.map(|row| flags[row].clone()).into_iter().collect();
    sched
        .speculative_drafter_slot
        .restore_unused(drafter(Leaving::new(at, leaving)));
    let BatchSchedulerAction::Prefill(id) = sched.decide_action() else {
        panic!("queued requests must schedule a prefill");
    };
    sched.execute_prefill_action(id);
    assert!(sched.prefill_queue.is_empty(), "one burst served them all");
    assert!(sched.active_batch.is_empty(), "none decodes classically");
    assert_eq!(
        sched
            .batch_observability
            .sequences_completed
            .load(Ordering::Relaxed),
        prompts.len() as u64,
        "each request completes once"
    );
    for id in ids {
        assert!(sched.engine.pool().get(id).is_none(), "{id} holds a slot");
    }
    assert!(
        sched.speculative_drafter_slot.take().is_some(),
        "the drafter is back for the next burst"
    );
    answers.iter().map(result).collect()
}

fn assert_only_the_cancelled_row_changes(
    sched: fn() -> BatchScheduler,
    drafter: fn(Leaving) -> Box<dyn Drafter>,
    prompts: &[&[i32]],
    at: usize,
) {
    let whole = run(sched(), drafter, prompts, None, at);
    for row in &whole {
        assert_eq!(row.generated_token_ids.len(), BUDGET);
        assert!(row.ran_to_end);
    }
    for leaves in 0..prompts.len() {
        let rows = run(sched(), drafter, prompts, Some(leaves), at);
        for (row, (got, want)) in rows.iter().zip(&whole).enumerate() {
            let (got_ids, want_ids) = (&got.generated_token_ids, &want.generated_token_ids);
            if row == leaves {
                assert!(
                    got_ids.len() < BUDGET,
                    "row {row} ran on: {}",
                    got_ids.len()
                );
                assert_eq!(got_ids[..], want_ids[..got_ids.len()]);
                assert!(!got.ran_to_end);
            } else {
                assert_eq!(got_ids, want_ids, "row {row} without row {leaves}");
                assert_eq!(got.text, want.text);
                assert!(got.ran_to_end);
            }
        }
    }
}

#[test]
fn a_row_leaving_a_glimmer_window_leaves_the_others_unchanged() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    // The window drafts row by row, so a call here is one row's.
    assert_only_the_cancelled_row_changes(
        glimmer,
        glimmer_drafter,
        &[&[1, 2, 3], &[3, 2, 1, 2, 3], &[2, 2]],
        4,
    );
}

#[test]
fn a_row_leaving_an_equal_length_batch_leaves_the_others_unchanged() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    assert_only_the_cancelled_row_changes(
        qwen,
        |leaving| Box::new(WrongDrafter(leaving)),
        &[&[1, 2, 3], &[3, 2, 1], &[2, 2, 1]],
        2,
    );
}

#[test]
fn a_client_leaving_a_single_request_burst_ends_it() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let whole = run(glimmer(), glimmer_drafter, &[&[1, 2, 3]], None, 2);
    let cut = run(glimmer(), glimmer_drafter, &[&[1, 2, 3]], Some(0), 2);
    let ids = &cut[0].generated_token_ids;
    assert!(ids.len() < BUDGET, "ran on: {}", ids.len());
    assert_eq!(ids[..], whole[0].generated_token_ids[..ids.len()]);
    assert!(whole[0].ran_to_end && !cut[0].ran_to_end);
}
