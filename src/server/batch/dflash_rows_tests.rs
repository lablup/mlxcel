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
use crate::server::batch::dflash_target::{
    collect_rows, row_window_admits_prompt, run_dflash_on_target,
};
use mlxcel_core::drafter::dflash::SpeculativeTarget;
use mlxcel_core::prefill_plan::PrefillSplits;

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

/// What one row of a window streamed and reported.
struct RowBurst {
    tokens: Vec<i32>,
    speculative: Option<SpeculativeStats>,
}

fn window(
    target: &MuseGlimmerTextWrapper,
    rows: &[RowRequest],
    drafter: Box<dyn Drafter>,
) -> Vec<(usize, RowBurst)> {
    window_under(target, rows, &SamplingConfig::greedy(), drafter)
}

fn window_under(
    target: &MuseGlimmerTextWrapper,
    rows: &[RowRequest],
    sampling: &SamplingConfig,
    drafter: Box<dyn Drafter>,
) -> Vec<(usize, RowBurst)> {
    let mut slot = WorkerDrafterSlot::from_dispatch(&SpeculativeDispatch::Disabled);
    let mut ended = Vec::new();
    let mut tokens = Vec::new();
    let result = run_dflash_rows_on_target(
        target,
        rows,
        sampling,
        &[],
        drafter,
        PrefillChunk::process_default(),
        16,
        vec![vec![2, 3, 4]; rows.len() + 1],
        &mut slot,
        &mut collect_rows(&mut tokens),
        &mut |row, speculative| ended.push((row, speculative)),
    );
    if let Err(outcome) = result {
        match outcome {
            BurstOutcome::Error(reason) => panic!("window failed: {reason}"),
            BurstOutcome::DeclineToClassic | BurstOutcome::Cancelled => {
                panic!("unexpected end of the window")
            }
        }
    }
    assert!(slot.take().is_some(), "the drafter is back in its slot");
    ended
        .into_iter()
        .map(|(row, speculative)| {
            let tokens = std::mem::take(&mut tokens[row]);
            (
                row,
                RowBurst {
                    tokens,
                    speculative,
                },
            )
        })
        .collect()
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
        let mut single = Vec::new();
        let run = run_dflash_on_target(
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
            &mut collect_rows(&mut single),
        );
        assert!(run.is_ok(), "row {row}: B = 1 burst failed");
        assert_eq!(burst.tokens, single[0], "row {row}");
        assert_eq!(burst.tokens, greedy_chain(&target, prompt, *max_tokens));
    }
}

/// Plain decode of `row` under `sampling`, as the scheduler runs it: the
/// global key sequence seeded at the first draw, one draw per token at its
/// position, from the row's own history.
fn plain(target: &MuseGlimmerTextWrapper, row: &RowRequest, sampling: &SamplingConfig) -> Vec<i32> {
    mlxcel_core::generation_policy::seed_rng_if_needed(sampling);
    let mut caches = target.make_speculative_caches();
    let mut history = row.prompt.clone();
    let mut input = row.prompt.clone();
    for _ in 0..row.max_tokens {
        let ids = mlxcel_core::from_slice_i32(&input, &[1, input.len() as i32]);
        let out = target.prefill_forward_with_capture_layers(&ids, &mut caches, &[]);
        let (token, _) = mlxcel_core::sampling::sample_token_optimized_at(
            out.logits(),
            sampling,
            &history,
            history.len(),
        );
        mlxcel_core::eval(&token);
        input = vec![mlxcel_core::item_i32(&token)];
        history.extend(&input);
    }
    history.split_off(row.prompt.len())
}

fn single_under(
    target: &MuseGlimmerTextWrapper,
    row: &RowRequest,
    sampling: &SamplingConfig,
) -> Vec<i32> {
    let mut slot = WorkerDrafterSlot::from_dispatch(&SpeculativeDispatch::Disabled);
    let mut tokens = Vec::new();
    let run = run_dflash_on_target(
        target,
        &row.prompt,
        sampling,
        &initial_token_history(&row.prompt, sampling.needs_token_history()),
        &[],
        scripted(Duration::ZERO),
        16,
        row.max_tokens,
        &mut slot,
        &AtomicBool::new(false),
        &Default::default(),
        (row.prompt.len().into(), PrefillSplits::NONE),
        None,
        &mut collect_rows(&mut tokens),
    );
    assert!(run.is_ok(), "B = 1 burst failed");
    tokens.remove(0)
}

/// Issue #4306: penalties and a seed hold on every token of a burst and of a
/// window row, not on the first alone, and one row's history stays its own.
#[test]
fn penalized_and_seeded_requests_print_plain_decodes_text() {
    let _guard = mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let target = MuseGlimmerTextWrapper::new(spec_model(4));
    let rows = requests();
    let greedy_penalty = SamplingConfig {
        presence_penalty: 0.5,
        ..SamplingConfig::greedy()
    };
    let seeded = SamplingConfig {
        temperature: 0.8,
        seed: Some(4306),
        ..SamplingConfig::default()
    };
    assert_ne!(
        plain(&target, &rows[0], &greedy_penalty),
        greedy_chain(&target, &rows[0].prompt, rows[0].max_tokens),
        "the penalty must decide some token"
    );
    for sampling in [&greedy_penalty, &seeded] {
        let expected: Vec<Vec<i32>> = rows
            .iter()
            .map(|row| plain(&target, row, sampling))
            .collect();
        for (row, expected) in rows.iter().zip(&expected) {
            assert_eq!(&single_under(&target, row, sampling), expected);
        }
        for (row, burst) in window_under(&target, &rows, sampling, scripted(Duration::ZERO)) {
            assert_eq!(burst.tokens, expected[row], "row {row}");
        }
    }
}

/// A seed with a truncation filter reads the global key sequence, so the burst
/// has to start it from the seed: its text is plain decode's whatever ran
/// before. In a window such a row repeats itself, but is not that text.
#[test]
fn a_filtered_seeded_request_starts_from_its_own_seed() {
    let _guard = mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let target = MuseGlimmerTextWrapper::new(spec_model(4));
    let rows = requests();
    let sampling = SamplingConfig {
        temperature: 0.8,
        top_k: 5,
        seed: Some(4306),
        ..SamplingConfig::default()
    };
    let expected = plain(&target, &rows[0], &sampling);
    let window = |disturb: u64| {
        mlxcel_core::random_seed(disturb);
        let mut ended = window_under(&target, &rows, &sampling, scripted(Duration::ZERO));
        ended.sort_by_key(|(row, _)| *row);
        ended
            .into_iter()
            .map(|(_, burst)| burst.tokens)
            .collect::<Vec<_>>()
    };
    let first = window(1);
    for disturb in [2, 3] {
        mlxcel_core::random_seed(disturb);
        assert_eq!(single_under(&target, &rows[0], &sampling), expected);
        assert_eq!(window(disturb), first);
    }
    assert_eq!(first[0][0], expected[0], "the first token is classic's");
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
