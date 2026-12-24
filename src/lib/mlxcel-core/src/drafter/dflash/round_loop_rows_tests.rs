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

//! The row-window round loop on a target whose next token is a function of
//! everything the row committed, so a stale cache row, a lost hidden row or a
//! wrong rewind changes the text (issue #4260).

use std::collections::HashMap;
use std::ops::ControlFlow;
use std::time::Duration;

use super::*;
use crate::cache::KVCache;
use crate::drafter::{DrafterKind, RowDrafts, SharedKv};
use crate::weights::WeightMap;

const VOCAB: i32 = 64;

/// The token after `history`.
fn next_token(history: &[i32]) -> i32 {
    let hash = history
        .iter()
        .fold(7_i64, |acc, &t| (acc * 31 + i64::from(t) + 1) % 1_000_003);
    (hash % i64::from(VOCAB - 1)) as i32 + 1
}

/// `tokens` greedy tokens after `prompt`.
fn chain(prompt: &[i32], tokens: usize) -> Vec<i32> {
    let mut history = prompt.to_vec();
    for _ in 0..tokens {
        history.push(next_token(&history));
    }
    history.split_off(prompt.len())
}

struct Target {
    /// Time of one forward, whatever its shape.
    step: Duration,
}

struct Out {
    logits: UniquePtr<MlxArray>,
    hidden: UniquePtr<MlxArray>,
}

impl Target {
    /// One "layer" per row whose cache is the row's token history.
    fn forward(&self, input: &MlxArray, rows: &mut [&mut [Vec<i32>]]) -> Out {
        std::thread::sleep(self.step);
        let shape = ffi::array_shape(input);
        let (n, w) = (shape[0] as usize, shape[1] as usize);
        assert_eq!(n, rows.len());
        let input = ffi::astype(&ffi::contiguous(input, false), crate::dtype::INT32);
        ffi::eval(&input);
        let tokens = super::super::materialize_argmax_i32_vec(&input, n * w);
        let mut logits = vec![0.0_f32; n * w * VOCAB as usize];
        for (r, row) in rows.iter_mut().enumerate() {
            for i in 0..w {
                row[0].push(tokens[r * w + i]);
                logits[(r * w + i) * VOCAB as usize + next_token(&row[0]) as usize] = 1.0;
            }
        }
        let hidden: Vec<f32> = tokens.iter().map(|&t| t as f32).collect();
        Out {
            logits: ffi::from_slice_f32(&logits, &[shape[0], shape[1], VOCAB]),
            hidden: ffi::from_slice_f32(&hidden, &[shape[0], shape[1], 1]),
        }
    }
}

impl SpeculativeTarget for Target {
    type Cache = Vec<i32>;
    type VerifyOut = Out;

    fn capture_layer_ids(&self) -> &[usize] {
        &[0]
    }
    fn verify_forward(&self, input: &MlxArray, caches: &mut [Vec<i32>]) -> Out {
        self.forward(input, &mut [caches])
    }
    fn rollback_partial(&self, caches: &mut [Vec<i32>], _: &Out, accepted: i32, width: i32) {
        let keep = caches[0].len() - (width - accepted - 1) as usize;
        caches[0].truncate(keep);
    }
    fn concat_hidden_for_drafter(&self, out: &Out) -> UniquePtr<MlxArray> {
        ffi::copy(&out.hidden)
    }
    fn verify_logits<'a>(&self, out: &'a Out) -> &'a MlxArray {
        &out.logits
    }
}

impl RowSpeculativeTarget for Target {
    fn verify_forward_rows(
        &self,
        input: &MlxArray,
        rows: &mut [&mut [Vec<i32>]],
        _: &[usize],
    ) -> Out {
        self.forward(input, rows)
    }
    fn classic_step_rows(
        &self,
        input: &MlxArray,
        rows: &mut [&mut [Vec<i32>]],
        _: &[usize],
        _: bool,
    ) -> Out {
        self.forward(input, rows)
    }
}

struct Lm;

impl LanguageModel for Lm {
    fn forward(
        &self,
        _: &MlxArray,
        _: &mut [KVCache],
        _: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        ffi::zeros(&[1, 1, 1], crate::dtype::FLOAT32)
    }
    fn make_caches(&self) -> Vec<KVCache> {
        Vec::new()
    }
    fn num_layers(&self) -> usize {
        0
    }
    fn eos_token_ids(&self) -> Vec<i32> {
        Vec::new()
    }
}

/// Proposes the chain for `right(row, round)` positions, then a wrong token.
/// Keeps every row's context and checks it is exactly the committed tokens
/// before the bonus.
struct RowDrafter {
    right: Box<dyn Fn(usize, usize) -> usize>,
    cost: Duration,
    nonfinite_round: Option<usize>,
    rows: bool,
    round: usize,
    context: HashMap<usize, Vec<i32>>,
    prompts: Vec<Vec<i32>>,
    window: Option<usize>,
    /// Draft inputs that left committed rows out.
    bounded: std::rc::Rc<std::cell::Cell<usize>>,
}

impl RowDrafter {
    fn new(prompts: &[Vec<i32>], right: impl Fn(usize, usize) -> usize + 'static) -> Self {
        Self {
            right: Box::new(right),
            cost: Duration::ZERO,
            nonfinite_round: None,
            rows: true,
            round: 0,
            context: HashMap::new(),
            prompts: prompts.to_vec(),
            window: None,
            bounded: Default::default(),
        }
    }
}

impl Drafter for RowDrafter {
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
    fn configured_block_size(&self) -> Option<usize> {
        Some(4)
    }
    fn draft_block(
        &mut self,
        _: i32,
        _: Option<&MlxArray>,
        _: usize,
        _: &SamplingConfig,
    ) -> Result<Vec<i32>, DrafterError> {
        unreachable!("the window drafts through draft_rows")
    }
    fn drafts_rows(&self) -> bool {
        self.rows
    }
    fn context_window(&self) -> Option<usize> {
        self.window
    }
    fn begin_rows(&mut self, rows: usize) {
        assert_eq!(rows, self.prompts.len());
        self.context.clear();
    }
    fn draft_rows(
        &mut self,
        rows: &[RowDraftInput<'_>],
        width: usize,
        _: &SamplingConfig,
    ) -> Result<RowDrafts, DrafterError> {
        std::thread::sleep(self.cost);
        self.round += 1;
        let mut tokens = Vec::new();
        for input in rows {
            let len = ffi::array_shape(input.hidden)[1] as usize;
            let hidden = ffi::contiguous(input.hidden, false);
            let fresh = crate::utils::array_to_vec_f32(&hidden);
            assert_eq!(fresh.len(), len);
            let context = self.context.entry(input.row).or_default();
            let prompt = &self.prompts[input.row];
            if input.skipped > 0 {
                let window = self.window.expect("rows left out without a window");
                // The oldest kept entry is at most one 4-row round long.
                assert!((window..window + 4).contains(&len), "{len} rows");
                let known = context.len() + input.skipped;
                let mut committed = prompt.clone();
                committed.extend(chain(prompt, known.saturating_sub(prompt.len())));
                committed.truncate(known);
                *context = committed;
                self.bounded.set(self.bounded.get() + 1);
            }
            context.extend(fresh.iter().map(|&t| t as i32));
            let mut history = prompt.clone();
            history.extend(chain(prompt, context.len() - prompt.len()));
            assert_eq!(context, &history, "row {} context", input.row);
            history.push(input.last_bonus);
            let right = (self.right)(input.row, self.round);
            for i in 0..width - 1 {
                let next = next_token(&history);
                // Token 0 is never what the target picks.
                tokens.push(if i < right { next } else { 0 });
                history.push(next);
            }
        }
        let n = rows.len() as i32;
        let finite = i32::from(self.nonfinite_round != Some(self.round));
        Ok(RowDrafts {
            tokens: ffi::from_slice_i32(&tokens, &[n, width as i32 - 1]),
            finite: ffi::from_slice_i32(&vec![finite; rows.len()], &[n]),
        })
    }
    fn sanitize(&mut self, _: &mut WeightMap) -> Result<(), DrafterError> {
        Ok(())
    }
    fn kind(&self) -> DrafterKind {
        DrafterKind::Dflash
    }
}

fn prompts() -> Vec<Vec<i32>> {
    vec![
        vec![3, 1, 4],
        vec![1, 5, 9, 2, 6, 5, 3],
        vec![5],
        vec![8, 9],
    ]
}

/// Widths 2 to 4 for up to four rows.
fn all_widths() -> Vec<Vec<usize>> {
    vec![vec![2, 3, 4]; 5]
}

struct Run {
    /// `(row, output)` in the order the rows ended.
    ended: Vec<(usize, DFlashRowOutput)>,
    summary: DFlashRowsSummary,
}

impl Run {
    /// Every token of `row`, the first bonus included.
    fn text(&self, row: usize) -> Vec<i32> {
        let mut text = chain(&prompts()[row], 1);
        let out = &self.ended.iter().find(|(r, _)| *r == row).expect("ended").1;
        text.extend(&out.tokens);
        text
    }
}

/// One window row per prompt with its budget and cancel flag.
fn window_rows<'a>(budgets: &[usize], cancel: &'a [AtomicBool]) -> Vec<DFlashRow<'a, Vec<i32>>> {
    prompts()
        .into_iter()
        .zip(budgets)
        .zip(cancel)
        .map(|((prompt, &max_tokens), cancel)| {
            let hidden: Vec<f32> = prompt.iter().map(|&t| t as f32).collect();
            DFlashRow {
                first_bonus: next_token(&prompt),
                prompt_len: prompt.len(),
                history: Vec::new(),
                first_hidden: ffi::from_slice_f32(&hidden, &[1, prompt.len() as i32, 1]),
                first_hidden_start: 0,
                caches: vec![prompt],
                max_tokens,
                cancel,
            }
        })
        .collect()
}

fn run_with(
    target: &Target,
    drafter: RowDrafter,
    budgets: &[usize],
    stop: &[i32],
    cancel: &[AtomicBool],
    configure: impl FnOnce(DFlashRowsGenerator) -> DFlashRowsGenerator,
    widths: Vec<Vec<usize>>,
) -> Result<Run, DrafterError> {
    let rows = window_rows(budgets, cancel);
    let mut generator = configure(DFlashRowsGenerator::new(
        Box::new(drafter),
        SamplingConfig::greedy(),
        widths,
    ));
    let mut ended = Vec::new();
    let summary = generator.run(target, &Lm, rows, stop, &mut |row, out| {
        ended.push((row, out));
    })?;
    Ok(Run { ended, summary })
}

fn run(target: &Target, drafter: RowDrafter, budgets: &[usize]) -> Run {
    let cancel: Vec<AtomicBool> = budgets.iter().map(|_| AtomicBool::new(false)).collect();
    run_with(
        target,
        drafter,
        budgets,
        &[],
        &cancel,
        |g| g.with_adaptive_width(true),
        all_widths(),
    )
    .expect("window")
}

const INSTANT: Target = Target {
    step: Duration::ZERO,
};

/// Rows of different prompt lengths and budgets, accepting different counts
/// each round, emit exactly their own chains and end in budget order.
#[test]
fn a_ragged_window_emits_each_rows_own_chain() {
    let budgets = [40, 9, 23, 1];
    for adaptive in [true, false] {
        let cancel = [const { AtomicBool::new(false) }; 4];
        let window = run_with(
            &INSTANT,
            RowDrafter::new(&prompts(), |row, round| (row + round) % 4),
            &budgets,
            &[],
            &cancel,
            |g| g.with_adaptive_width(adaptive),
            all_widths(),
        )
        .expect("window");
        for (row, prompt) in prompts().iter().enumerate() {
            assert_eq!(window.text(row), chain(prompt, budgets[row]), "row {row}");
        }
        let order: Vec<usize> = window.ended.iter().map(|(row, _)| *row).collect();
        assert_eq!(order[0], 3, "a one-token row ends before the first round");
        assert_eq!(order[3], 0, "the longest row ends last");
        assert_eq!(
            window.summary.emitted_tokens,
            budgets.iter().sum::<usize>() - 4
        );
        if !adaptive {
            assert_eq!(window.summary.classic_steps, 0);
            assert!(window.summary.round_shapes.iter().all(|&(_, w)| w == 4));
        }
    }
}

/// Issue #4260 item 3: a drafter that is never right gives way to classic
/// steps in a window too, and the text does not change.
#[test]
fn a_window_whose_drafter_does_not_pay_runs_classic_steps() {
    let target = Target {
        step: Duration::from_millis(2),
    };
    let mut drafter = RowDrafter::new(&prompts(), |_, _| 0);
    drafter.cost = Duration::from_millis(2);
    let budgets = [120; 4];
    let window = run(&target, drafter, &budgets);
    for (row, prompt) in prompts().iter().enumerate() {
        assert_eq!(window.text(row), chain(prompt, 120), "row {row}");
    }
    let DFlashRowsSummary {
        classic_steps,
        drafted_rounds,
        ..
    } = window.summary;
    assert!(
        classic_steps > 5 * drafted_rounds,
        "{classic_steps} classic steps, {drafted_rounds} drafted rounds"
    );
}

/// And one that is right keeps drafting at the widest width.
#[test]
fn a_window_whose_drafter_pays_keeps_drafting() {
    let target = Target {
        step: Duration::from_millis(3),
    };
    let window = run(&target, RowDrafter::new(&prompts(), |_, _| 3), &[120; 4]);
    let DFlashRowsSummary {
        classic_steps,
        drafted_rounds,
        round_shapes,
        ..
    } = window.summary;
    assert!(
        drafted_rounds > 2 * classic_steps,
        "{classic_steps} classic steps, {drafted_rounds} drafted rounds"
    );
    assert!(round_shapes.iter().filter(|&&(_, w)| w == 4).count() > drafted_rounds / 2);
}

/// Every drafted round runs at a width its row count was measured at.
#[test]
fn drafted_widths_stay_on_the_measured_list_of_each_row_count() {
    let mut widths = vec![Vec::new(); 5];
    widths[4] = vec![3];
    widths[2] = vec![2, 4];
    let cancel = [const { AtomicBool::new(false) }; 4];
    let budgets = [60, 20, 60, 40];
    let window = run_with(
        &INSTANT,
        RowDrafter::new(&prompts(), |_, _| 3),
        &budgets,
        &[],
        &cancel,
        |g| g.with_adaptive_width(false),
        widths.clone(),
    )
    .expect("window");
    for (row, prompt) in prompts().iter().enumerate() {
        assert_eq!(window.text(row), chain(prompt, budgets[row]), "row {row}");
    }
    assert!(!window.summary.round_shapes.is_empty());
    for (rows, width) in window.summary.round_shapes {
        assert!(
            widths[rows].contains(&width),
            "{rows} rows at width {width}"
        );
    }
    assert!(window.summary.classic_steps > 0, "three rows never draft");
}

/// Classic steps at a row count without an exact width keep no more hidden
/// rows than the drafter's context window reads, and the drafter still learns
/// the position of what it gets once the window drafts again.
#[test]
fn a_run_without_drafts_holds_no_more_context_than_the_drafter_reads() {
    let mut widths = vec![Vec::new(); 5];
    widths[4] = vec![3];
    widths[2] = vec![2, 4];
    let mut drafter = RowDrafter::new(&prompts(), |_, _| 3);
    drafter.window = Some(8);
    let bounded = drafter.bounded.clone();
    let cancel = [const { AtomicBool::new(false) }; 4];
    let budgets = [90, 20, 90, 60];
    let window = run_with(
        &INSTANT,
        drafter,
        &budgets,
        &[],
        &cancel,
        |g| g.with_adaptive_width(false),
        widths,
    )
    .expect("window");
    for (row, prompt) in prompts().iter().enumerate() {
        assert_eq!(window.text(row), chain(prompt, budgets[row]), "row {row}");
    }
    assert_eq!(bounded.get(), 2, "both rows left after the three-row run");
}

/// A cancelled row leaves at the next round, a stop token ends its row alone.
#[test]
fn cancel_and_stop_tokens_end_one_row() {
    let stop = chain(&prompts()[1], 12)[11];
    let cancel = [const { AtomicBool::new(false) }; 4];
    cancel[2].store(true, Ordering::Relaxed);
    let window = run_with(
        &INSTANT,
        RowDrafter::new(&prompts(), |row, _| row),
        &[30; 4],
        &[stop],
        &cancel,
        |g| g.with_adaptive_width(true),
        all_widths(),
    )
    .expect("window");
    assert_eq!(window.text(2).len(), 1);
    for row in [0, 1, 3] {
        let mut expected = chain(&prompts()[row], 30);
        // A first bonus that is a stop token ends the row, too.
        if let Some(at) = expected.iter().position(|&t| t == stop) {
            expected.truncate(at + 1);
        }
        assert_eq!(window.text(row), expected, "row {row}");
    }
}

/// Issue #4403: the observer gets each row's tokens once, and its answer ends
/// that row alone, reported before the next round, in drafted rounds and in
/// classic steps (no width: never drafts).
#[test]
fn the_observer_ends_a_row_and_leaves_the_others_unchanged() {
    for widths in [all_widths(), vec![Vec::new(); 5]] {
        for ending in 0..4 {
            let cancel = [const { AtomicBool::new(false) }; 4];
            let rows = window_rows(&[30; 4], &cancel);
            let mut generator = DFlashRowsGenerator::new(
                Box::new(RowDrafter::new(&prompts(), |row, _| row)),
                SamplingConfig::greedy(),
                widths.clone(),
            )
            .with_adaptive_width(false);
            let mut seen: Vec<Vec<i32>> = (0..4).map(|r| chain(&prompts()[r], 1)).collect();
            let mut calls = 0;
            let mut ended = Vec::new();
            generator
                .run_observed(
                    &INSTANT,
                    &Lm,
                    rows,
                    &[],
                    &mut |row, tokens, _| {
                        seen[row].extend(tokens);
                        calls += usize::from(row == ending);
                        if row == ending && calls == 2 {
                            ControlFlow::Break(())
                        } else {
                            ControlFlow::Continue(())
                        }
                    },
                    &mut |row, _| ended.push(row),
                )
                .expect("window");
            assert_eq!(calls, 2, "nothing after the break");
            assert_eq!(ended[0], ending, "it leaves first");
            for (row, tokens) in seen.iter().enumerate() {
                let whole = chain(&prompts()[row], 30);
                if row == ending {
                    assert!((3..30).contains(&tokens.len()), "row {row}: {tokens:?}");
                    assert_eq!(tokens[..], whole[..tokens.len()], "row {row}");
                } else {
                    assert_eq!(*tokens, whole, "row {row}");
                }
            }
        }
    }
}

/// A window picks its tokens from logits that carry the request's token bias
/// once, in drafted rounds and in classic steps (no width: never drafts). The
/// target's one-hot logits lead by 1, so a bias of 0.6 changes nothing unless
/// it is applied twice.
#[test]
fn a_window_applies_the_token_bias_once() {
    let budgets = [30; 4];
    let biased = chain(&prompts()[0], 30)[10];
    for widths in [all_widths(), vec![Vec::new(); 5]] {
        let cancel = [const { AtomicBool::new(false) }; 4];
        let window = run_with(
            &INSTANT,
            RowDrafter::new(&prompts(), |_, _| 3),
            &budgets,
            &[],
            &cancel,
            |mut g| {
                g.sampler.token_bias.insert(biased, 0.6);
                g.with_adaptive_width(false)
            },
            widths,
        )
        .expect("window");
        for (row, prompt) in prompts().iter().enumerate() {
            assert_eq!(window.text(row), chain(prompt, budgets[row]), "row {row}");
        }
    }
    // And the bias is applied: past the lead it decides the token.
    let mut generator = DFlashRowsGenerator::new(
        Box::new(RowDrafter::new(&prompts(), |_, _| 3)),
        SamplingConfig::greedy(),
        all_widths(),
    );
    generator.sampler.token_bias.insert(2, 1.5);
    let logits = ffi::from_slice_f32(&[1.0, 0.0, 0.0], &[1, 1, 3]);
    let token = generator.argmax(&logits);
    ffi::eval(&token);
    assert_eq!(ffi::item_i32(&token), 2);
}

/// Non-finite draft scores end drafting for the window, not its requests
/// (issue #4172).
#[test]
fn a_non_finite_draft_leaves_the_window_on_classic_steps() {
    let mut drafter = RowDrafter::new(&prompts(), |_, _| 3);
    drafter.nonfinite_round = Some(2);
    let cancel = [const { AtomicBool::new(false) }; 4];
    let window = run_with(
        &INSTANT,
        drafter,
        &[30; 4],
        &[],
        &cancel,
        |g| g.with_adaptive_width(false),
        all_widths(),
    )
    .expect("window");
    for (row, prompt) in prompts().iter().enumerate() {
        assert_eq!(window.text(row), chain(prompt, 30), "row {row}");
    }
    assert_eq!(window.summary.drafted_rounds, 2);
    assert!(window.summary.classic_steps > 10);
}

#[test]
fn a_drafter_without_row_drafts_is_refused() {
    let mut drafter = RowDrafter::new(&prompts(), |_, _| 3);
    drafter.rows = false;
    let cancel = [const { AtomicBool::new(false) }; 4];
    let result = run_with(
        &INSTANT,
        drafter,
        &[8; 4],
        &[],
        &cancel,
        |g| g,
        all_widths(),
    );
    assert!(result.is_err());
}

/// Issue #4307: a row cancelled during a round leaves the window at the next
/// one, once, and the other rows emit their own chains. Once every row is
/// cancelled no further round runs.
#[test]
fn a_row_cancelled_mid_window_leaves_within_one_round() {
    const ROUND: usize = 2;
    let run = |rows: &'static [usize]| {
        // `RowDrafter` holds a `'static` closure.
        let cancel: &'static [AtomicBool; 4] = Box::leak(Box::default());
        run_with(
            &INSTANT,
            RowDrafter::new(&prompts(), move |row, round| {
                if round == ROUND && rows.contains(&row) {
                    cancel[row].store(true, Ordering::Relaxed);
                }
                3
            }),
            &[40; 4],
            &[],
            cancel,
            |g| g.with_adaptive_width(false),
            all_widths(),
        )
        .expect("window")
    };
    let window = run(&[1]);
    assert_eq!(window.ended.len(), 4, "every row ends once");
    assert_eq!(window.ended[0].0, 1, "the cancelled row ends first");
    let expected = |row: usize, tokens| chain(&prompts()[row], tokens);
    assert_eq!(window.text(1), expected(1, 1 + 4 * ROUND));
    for row in [0, 2, 3] {
        assert_eq!(window.text(row), expected(row, 40), "row {row}");
    }
    let window = run(&[0, 1, 2, 3]);
    assert_eq!(window.ended.len(), 4);
    assert_eq!(window.summary.drafted_rounds, ROUND);
    assert_eq!(window.summary.classic_steps, 0);
}

#[path = "round_loop_rows_sampled_tests.rs"]
mod sampled;
