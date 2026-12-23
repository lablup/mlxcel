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

//! A Muse Glimmer window of requests with different prompt lengths and
//! budgets (issue #4260), on the synthetic decoder with a scripted drafter:
//! every row's text is the text of its own B = 1 burst.

use std::time::Duration;

use super::*;
use crate::models::MuseGlimmerTextWrapper;
use crate::models::embedding_test_support::mlx_test_guard;
use crate::models::muse_glimmer::drafter_backoff_tests::{ScriptedDrafter, greedy_chain};
use crate::models::muse_glimmer::speculative_tests::spec_model;
use crate::server::SpeculativeDispatch;
use crate::server::batch::dflash_target::{row_window_admits_prompt, run_dflash_on_target};

fn scripted(cost: Duration) -> Box<dyn Drafter> {
    Box::new(ScriptedDrafter {
        propose: Box::new(|bonus, i| (bonus * 3 + i as i32) % 8),
        cost,
        window: None,
        seen: Default::default(),
    })
}

fn requests() -> Vec<RowRequest> {
    [
        (vec![1, 2, 3], 40),
        (vec![6, 0, 2, 7, 3, 1, 5], 9),
        (vec![4], 23),
        (vec![2, 2, 5, 1], 1),
    ]
    .into_iter()
    .map(|(prompt, max_tokens)| RowRequest {
        prompt,
        prefill_splits: PrefillSplits::NONE,
        max_tokens,
        cancel: Arc::default(),
    })
    .collect()
}

fn window(
    target: &MuseGlimmerTextWrapper,
    rows: &[RowRequest],
    drafter: Box<dyn Drafter>,
) -> Vec<(usize, RowBurst)> {
    let mut slot = WorkerDrafterSlot::from_dispatch(&SpeculativeDispatch::Disabled);
    let mut ended = Vec::new();
    let result = run_dflash_rows_on_target(
        target,
        rows,
        &SamplingConfig::greedy(),
        &[],
        drafter,
        PrefillChunk::process_default(),
        16,
        vec![vec![2, 3, 4]; rows.len() + 1],
        &mut slot,
        &mut |row, burst| ended.push((row, burst)),
    );
    if let Err(outcome) = result {
        match outcome {
            BurstOutcome::Error(reason) => panic!("window failed: {reason}"),
            BurstOutcome::DeclineToClassic => panic!("unexpected decline"),
        }
    }
    assert!(slot.take().is_some(), "the drafter is back in its slot");
    ended
}

#[test]
fn a_ragged_window_serves_each_requests_own_burst_text() {
    let _guard = mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let target = MuseGlimmerTextWrapper::new(spec_model(4));
    let rows = requests();
    let ended = window(&target, &rows, scripted(Duration::ZERO));
    assert_eq!(ended.len(), rows.len());
    let budgets: Vec<usize> = ended.iter().map(|(row, _)| rows[*row].max_tokens).collect();
    assert_eq!(budgets, [1, 9, 23, 40], "short requests end first");
    for (row, burst) in &ended {
        let RowRequest {
            prompt, max_tokens, ..
        } = &rows[*row];
        let mut slot = WorkerDrafterSlot::from_dispatch(&SpeculativeDispatch::Disabled);
        let single = run_dflash_on_target(
            &target,
            prompt,
            &SamplingConfig::greedy(),
            &[],
            &[],
            scripted(Duration::ZERO),
            16,
            *max_tokens,
            &mut slot,
            &AtomicBool::new(false),
            &Default::default(),
            (prompt.len().into(), PrefillSplits::NONE),
            None,
        );
        let Ok(single) = single else {
            panic!("row {row}: B = 1 burst failed");
        };
        assert_eq!(burst.tokens, single.tokens, "row {row}");
        assert_eq!(burst.tokens, greedy_chain(&target, prompt, *max_tokens));
    }
}

/// A window holds every row's prompt context until its first shared draft, so
/// a row keeps only the rows the drafter's context window reads.
#[test]
fn a_window_keeps_only_the_prompt_context_the_drafter_reads() {
    let _guard = mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let target = MuseGlimmerTextWrapper::new(spec_model(4));
    let rows = requests();
    let seen = std::rc::Rc::<std::cell::RefCell<Vec<_>>>::default();
    let drafter = Box::new(ScriptedDrafter {
        propose: Box::new(|bonus, i| (bonus * 3 + i as i32) % 8),
        cost: Duration::ZERO,
        window: Some(3),
        seen: seen.clone(),
    });
    for (row, burst) in window(&target, &rows, drafter) {
        let RowRequest {
            prompt, max_tokens, ..
        } = &rows[row];
        assert_eq!(burst.tokens, greedy_chain(&target, prompt, *max_tokens));
    }
    // Row 3 has a one-token budget and never drafts.
    assert_eq!(seen.borrow()[..3], [(0, 0, 3), (1, 4, 3), (2, 0, 1)]);
}

/// A row cancelled before its own prefill costs none and is not reported; the
/// rows around it keep their own requests' text.
#[test]
fn a_row_cancelled_before_its_prefill_is_skipped() {
    let _guard = mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let target = MuseGlimmerTextWrapper::new(spec_model(4));
    let rows = requests();
    rows[1].cancel.store(true, Ordering::Relaxed);
    let ended = window(&target, &rows, scripted(Duration::ZERO));
    let order: Vec<usize> = ended.iter().map(|(row, _)| *row).collect();
    assert_eq!(order, [3, 2, 0]);
    for (row, burst) in &ended {
        let RowRequest {
            prompt, max_tokens, ..
        } = &rows[*row];
        assert_eq!(burst.tokens, greedy_chain(&target, prompt, *max_tokens));
    }
    for row in &rows {
        row.cancel.store(true, Ordering::Relaxed);
    }
    assert!(window(&target, &rows, scripted(Duration::ZERO)).is_empty());
}

/// Short prompts always join a window; past 4096 tokens a prompt joins only a
/// head at least as long.
#[test]
fn a_window_admits_a_prompt_up_to_the_larger_of_4096_and_its_heads() {
    assert!(row_window_admits_prompt(3, 4096));
    assert!(!row_window_admits_prompt(3, 4097));
    assert!(row_window_admits_prompt(5000, 5000));
    assert!(!row_window_admits_prompt(5000, 5001));
}

/// Item 3 through the server runner: a drafter that does not pay leaves the
/// window on classic steps, with the same text.
#[test]
fn a_window_stops_drafting_when_the_drafter_does_not_pay() {
    let _guard = mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let target = MuseGlimmerTextWrapper::new(spec_model(4));
    let rows: Vec<RowRequest> = requests()
        .into_iter()
        .map(|row| RowRequest {
            max_tokens: 90,
            ..row
        })
        .collect();
    let drafter = Box::new(ScriptedDrafter {
        propose: Box::new(|_, _| 0),
        cost: Duration::from_millis(15),
        window: None,
        seen: Default::default(),
    });
    for (row, burst) in window(&target, &rows, drafter) {
        assert_eq!(burst.tokens, greedy_chain(&target, &rows[row].prompt, 90));
        let stats = burst.speculative.expect("the row reports its drafting");
        assert!(
            stats.draft_n < 90,
            "row {row} drafted {} tokens for 90",
            stats.draft_n
        );
    }
}
