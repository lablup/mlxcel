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

//! Gemma 4 MTP prefills of a client that leaves (issue #4377), and the first
//! token of a seeded, filtered row in a batched window.

use mlxcel_core::drafter::{Drafter, DrafterKind, SharedKv};
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::sampling::LogprobsConfig;
use mlxcel_core::speculative::mtp::{MtpBatchedGenerator, MtpGenerator};
use mlxcel_core::weights::WeightMap;

use super::*;
use crate::models::gemma4_tests::{
    build_synthetic_wrapper_for_linear_mtp_only, build_synthetic_wrapper_with_layer,
};
use crate::models::prefill_test_support::{
    assert_prefill_stops_between_pieces, cancel_during_prefill_forward, take_prefill_forwards,
};

/// Proposes token 0, so a round accepts what the target happens to agree with.
struct ZeroDrafter;

impl Drafter for ZeroDrafter {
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
    fn draft_block(
        &mut self,
        _: i32,
        _: Option<&MlxArray>,
        width: usize,
        _: &SamplingConfig,
    ) -> Result<Vec<i32>, DrafterError> {
        Ok(vec![0; width - 1])
    }
    fn draft_block_batched(
        &mut self,
        bonuses: &[i32],
        _: Option<&MlxArray>,
        width: usize,
        _: &SamplingConfig,
    ) -> Result<Vec<Vec<i32>>, DrafterError> {
        Ok(vec![vec![0; width - 1]; bonuses.len()])
    }
    fn sanitize(&mut self, _: &mut WeightMap) -> Result<(), DrafterError> {
        Ok(())
    }
    fn kind(&self) -> DrafterKind {
        DrafterKind::Mtp
    }
}

fn wrapper(row_wise: bool) -> Gemma4Wrapper {
    let mut wrapper = build_synthetic_wrapper_with_layer("sliding_attention");
    if row_wise {
        wrapper.force_mtp_row_verify_for_test();
    }
    wrapper
}

fn flags(rows: usize, set: &[usize]) -> Vec<Arc<AtomicBool>> {
    let flags: Vec<Arc<AtomicBool>> = (0..rows).map(|_| Arc::default()).collect();
    for &row in set {
        flags[row].store(true, Ordering::Relaxed);
    }
    flags
}

/// The tokens of one batched window, `None` when every row was cancelled.
fn window(
    row_wise: bool,
    chunk: usize,
    prompts: &[Vec<i32>],
    sampler: &SamplingConfig,
    tokens: usize,
    row_cancel: Vec<Arc<AtomicBool>>,
) -> Option<Vec<Vec<i32>>> {
    let wrapper = wrapper(row_wise);
    let adapter =
        Gemma4MtpBatchedTargetAdapter::new(&wrapper, prompts.len()).with_prefill_chunk_size(chunk);
    MtpBatchedGenerator::new(adapter, Box::new(ZeroDrafter), 3)
        .with_row_cancel(row_cancel)
        .run_batched(prompts, sampler, tokens)
        .expect("the window runs")
        .map(|run| run.tokens)
}

#[test]
fn a_linear_prefill_stops_between_pieces() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    assert_prefill_stops_between_pieces(&[3, 3, 1], |cancel| {
        let wrapper = build_synthetic_wrapper_for_linear_mtp_only();
        assert!(wrapper.mtp_requires_linear_singleton());
        Gemma4MtpTargetAdapter::fallback(&wrapper)
            .with_prefill_chunk_size(3)
            .prefill_and_seed(
                &[1, 2, 3, 4, 5, 6, 7],
                &SamplingConfig::greedy(),
                &[],
                &LogprobsConfig::default(),
                cancel,
            )
            .is_some()
    });
}

#[test]
fn a_one_forward_prefill_does_not_start_for_a_cancelled_request() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let finishes = |cancel: &AtomicBool| {
        let wrapper = wrapper(false);
        assert!(!wrapper.mtp_requires_linear_singleton());
        Gemma4MtpTargetAdapter::fallback(&wrapper)
            .prefill_and_seed(
                &[1, 2, 3, 4, 5],
                &SamplingConfig::greedy(),
                &[],
                &LogprobsConfig::default(),
                cancel,
            )
            .is_some()
    };
    take_prefill_forwards();
    assert!(!finishes(&AtomicBool::new(true)));
    assert!(take_prefill_forwards().is_empty());
    assert!(finishes(&AtomicBool::new(false)));
    assert_eq!(take_prefill_forwards(), [5]);
}

/// The windows that prefill in one `[B, L]` forward: equal-length rows, and
/// left-padded ones.
#[test]
fn a_one_forward_window_is_skipped_only_when_every_row_left() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let greedy = SamplingConfig::greedy();
    for prompts in [
        vec![vec![2, 3, 4], vec![5, 6, 7], vec![1, 6, 2]],
        vec![vec![2, 3, 4], vec![5, 6], vec![1, 6, 2, 3]],
    ] {
        let width = prompts.iter().map(Vec::len).max().unwrap();
        let run = |set: &[usize]| {
            take_prefill_forwards();
            let tokens = window(false, 0, &prompts, &greedy, 4, flags(3, set));
            (tokens, take_prefill_forwards())
        };
        assert_eq!(run(&[0, 1, 2]), (None, Vec::new()), "{prompts:?}");
        let (whole, forwards) = run(&[]);
        let whole = whole.expect("no row left");
        assert_eq!(forwards, [width]);
        for left in 0..3 {
            let (tokens, forwards) = run(&[left]);
            let tokens = tokens.expect("two rows stay");
            assert_eq!(forwards, [width], "row {left} left");
            for row in 0..3 {
                let expected: &[i32] = if row == left { &[] } else { &whole[row] };
                assert_eq!(tokens[row], expected, "row {left} left, row {row}");
            }
        }
    }
}

/// A window prefilled row by row. The prompts are 7, 5 and 6 tokens in
/// 3-token pieces, so row 0 has forwards 1 to 3, row 1 has 4 and 5, row 2 has
/// 6 and 7.
#[test]
fn a_row_that_leaves_a_row_by_row_window_stops_its_own_prefill() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let greedy = SamplingConfig::greedy();
    let prompts = vec![
        vec![2, 3, 4, 1, 5, 6, 7],
        vec![5, 6, 7, 1, 2],
        vec![1, 6, 2, 7, 3, 4],
    ];
    let run = |during: Option<(usize, usize)>, set: &[usize]| {
        let row_cancel = flags(3, set);
        take_prefill_forwards();
        if let Some((forward, row)) = during {
            cancel_during_prefill_forward(forward, row_cancel[row].clone());
        }
        let tokens = window(true, 3, &prompts, &greedy, 4, row_cancel);
        (tokens, take_prefill_forwards())
    };
    let (whole, forwards) = run(None, &[]);
    let whole = whole.expect("no row left");
    assert_eq!(forwards, [3, 3, 1, 3, 2, 3, 3]);

    // The one-token forward is the stand-in of the row that left.
    for (during, set, left, forwards) in [
        (None, &[0][..], 0, &[1, 3, 2, 3, 3][..]),
        (Some((1, 0)), &[], 0, &[3, 1, 3, 2, 3, 3]),
        (Some((4, 1)), &[], 1, &[3, 3, 1, 3, 1, 3, 3]),
        (Some((1, 2)), &[], 2, &[3, 3, 1, 3, 2, 1]),
        // Too late to stop the row's prefill, which stays whole.
        (Some((7, 2)), &[], 2, &[3, 3, 1, 3, 2, 3, 3]),
    ] {
        let (tokens, ran) = run(during, set);
        let tokens = tokens.expect("two rows stay");
        assert_eq!(ran, forwards, "row {left} left during {during:?}");
        for row in 0..3 {
            let expected: &[i32] = if row == left { &[] } else { &whole[row] };
            assert_eq!(tokens[row], expected, "row {left} left, row {row}");
        }
    }

    assert_eq!(run(None, &[0, 1, 2]), (None, Vec::new()));
    // The last row to leave ends the window at once.
    assert_eq!(
        run(Some((2, 1)), &[0, 2]),
        (None, vec![1, 3]),
        "row 1 left last"
    );
}

/// Past the sliding window a one-token stand-in cannot be stacked with the
/// other rows. The row that left is then prefilled whole, and the window still
/// answers the others.
#[test]
fn a_row_that_leaves_past_the_sliding_window_does_not_fail_the_others() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let greedy = SamplingConfig::greedy();
    // The synthetic model's window is 8.
    for (len, stand_in) in [(8, true), (9, false)] {
        let prompts: Vec<Vec<i32>> = (0..3)
            .map(|row| (0..len).map(|i| (i * 3 + row * 5 + 1) % 8).collect())
            .collect();
        let run = |set: &[usize]| {
            take_prefill_forwards();
            let tokens = window(true, 0, &prompts, &greedy, 4, flags(3, set));
            (tokens, take_prefill_forwards())
        };
        let whole = run(&[]).0.expect("no row left");
        for left in 0..3 {
            let (tokens, forwards) = run(&[left]);
            let tokens = tokens.expect("two rows stay");
            for row in 0..3 {
                let expected: &[i32] = if row == left { &[] } else { &whole[row] };
                assert_eq!(tokens[row], expected, "{len}: row {left} left, row {row}");
                let ran = if row == left && stand_in {
                    1
                } else {
                    len as usize
                };
                assert_eq!(forwards[row], ran, "{len}: row {left} left, row {row}");
            }
        }
        assert_eq!(run(&[0, 1, 2]), (None, Vec::new()), "{len}");
    }
}

/// A truncation filter puts a sampler outside the keyed scope, so its first
/// token is drawn from the global key sequence.
fn filtered(seed: Option<u64>) -> SamplingConfig {
    SamplingConfig {
        top_k: 0,
        top_p: 0.98,
        min_p: 0.0,
        seed,
        ..SamplingConfig::with_temperature(3.0)
    }
}

/// The first token of `prompt`'s own B = 1 MTP run.
fn alone(row_wise: bool, prompt: &[i32], sampler: &SamplingConfig) -> i32 {
    let wrapper = wrapper(row_wise);
    let mut generator = MtpGenerator::new(
        Gemma4MtpTargetAdapter::fallback(&wrapper),
        Box::new(ZeroDrafter),
        3,
    );
    let (tokens, _, _) = generator
        .generate(
            prompt,
            1,
            sampler,
            &[],
            &AtomicBool::new(false),
            &LogprobsConfig::default(),
        )
        .expect("the run is not cancelled");
    tokens[0]
}

/// Issue #4377: a seeded, filtered row takes the first token of its own run
/// wherever it sits, on all three batched prefills.
#[test]
fn a_seeded_filtered_row_takes_its_own_first_token_in_any_order() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let equal = [vec![2, 3, 4], vec![5, 6, 7], vec![1, 6, 2]];
    let ragged = [vec![2, 3, 4], vec![5, 6], vec![1, 6, 2, 3]];
    for (row_wise, prompts) in [(false, &equal), (false, &ragged), (true, &ragged)] {
        let mut firsts = std::collections::BTreeSet::new();
        for seed in 0..6 {
            let sampler = filtered(Some(seed));
            for order in [[0, 1, 2], [2, 0, 1], [1, 2, 0]] {
                let rows: Vec<Vec<i32>> = order.iter().map(|&row| prompts[row].clone()).collect();
                let expected: Vec<i32> = rows
                    .iter()
                    .map(|prompt| alone(row_wise, prompt, &sampler))
                    .collect();
                mlxcel_core::random_seed(900 + seed);
                let tokens = window(row_wise, 0, &rows, &sampler, 1, Vec::new())
                    .expect("no row is cancelled");
                let got: Vec<i32> = tokens.iter().map(|row| row[0]).collect();
                assert_eq!(got, expected, "row_wise {row_wise}, seed {seed}, {order:?}");
                firsts.extend(got);
            }
        }
        assert!(firsts.len() > 1, "the seeds do not tell the draws apart");
    }
}

/// The stand-in of a row that left takes that row's draw, so an unseeded
/// filtered row after it gets the draw it would have got.
#[test]
fn a_row_that_leaves_does_not_move_the_draws_of_the_others() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let prompts = vec![vec![2, 3, 4, 1], vec![5, 6, 7, 1, 2], vec![1, 6, 2]];
    let mut firsts = std::collections::BTreeSet::new();
    for start in 0..8 {
        let run = |set: &[usize]| {
            mlxcel_core::random_seed(start);
            window(true, 2, &prompts, &filtered(None), 1, flags(3, set)).expect("rows stay")
        };
        let whole = run(&[]);
        for left in 0..3 {
            let tokens = run(&[left]);
            for row in (0..3).filter(|&row| row != left) {
                assert_eq!(tokens[row], whole[row], "row {left} left, row {row}");
            }
        }
        firsts.extend(whole.into_iter().flatten());
    }
    assert!(firsts.len() > 1, "the draws are all the same token");
}
