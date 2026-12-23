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

//! A window under a sampler (issue #4306): every row must emit what plain
//! decode of that request alone emits, or draws from the same distribution,
//! whether a round drafted or stepped and whoever shares the window.

use super::*;

const SOFT_VOCAB: usize = 4;

/// `p(next)` after `history` is `TABLE[(last + len) % 4]`, so a row read at
/// another row's position or context samples from the wrong line.
const TABLE: [[f32; SOFT_VOCAB]; SOFT_VOCAB] = [
    [0.55, 0.25, 0.15, 0.05],
    [0.1, 0.5, 0.3, 0.1],
    [0.25, 0.15, 0.2, 0.4],
    [0.05, 0.15, 0.6, 0.2],
];

fn table_row(history: &[i32]) -> &'static [f32; SOFT_VOCAB] {
    let last = *history.last().expect("a committed token") as usize;
    &TABLE[(last + history.len()) % SOFT_VOCAB]
}

struct SoftTarget;

impl SoftTarget {
    fn forward(&self, input: &MlxArray, rows: &mut [&mut [Vec<i32>]]) -> Out {
        let shape = ffi::array_shape(input);
        let width = shape[1] as usize;
        let input = ffi::astype(&ffi::contiguous(input, false), crate::dtype::INT32);
        let tokens =
            super::super::super::materialize_argmax_i32_vec(&input, shape[0] as usize * width);
        let mut logits = Vec::new();
        for (row, tokens) in rows.iter_mut().zip(tokens.chunks(width)) {
            for &token in tokens {
                row[0].push(token);
                logits.extend(table_row(&row[0]).iter().map(|p| p.ln()));
            }
        }
        Out {
            logits: ffi::from_slice_f32(&logits, &[shape[0], shape[1], SOFT_VOCAB as i32]),
            hidden: ffi::zeros(&[shape[0], shape[1], 1], crate::dtype::FLOAT32),
        }
    }
}

impl SpeculativeTarget for SoftTarget {
    type Cache = Vec<i32>;
    type VerifyOut = Out;

    fn capture_layer_ids(&self) -> &[usize] {
        &[0]
    }
    fn verify_forward(&self, input: &MlxArray, caches: &mut [Vec<i32>]) -> Out {
        self.forward(input, &mut [caches])
    }
    fn rollback_partial(&self, caches: &mut [Vec<i32>], out: &Out, accepted: i32, width: i32) {
        INSTANT.rollback_partial(caches, out, accepted, width);
    }
    fn concat_hidden_for_drafter(&self, out: &Out) -> UniquePtr<MlxArray> {
        ffi::copy(&out.hidden)
    }
    fn verify_logits<'a>(&self, out: &'a Out) -> &'a MlxArray {
        &out.logits
    }
}

impl RowSpeculativeTarget for SoftTarget {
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

/// Proposes `bonus + 1, bonus + 2, ...`, whatever the sampler is.
struct StepDrafter;

impl Drafter for StepDrafter {
    fn bind(&mut self, _: &dyn LanguageModel) -> Result<(), DrafterError> {
        Ok(())
    }
    fn configured_block_size(&self) -> Option<usize> {
        Some(4)
    }
    fn supports_sampled_verify(&self) -> bool {
        true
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
        true
    }
    fn begin_rows(&mut self, _: usize) {}
    fn draft_rows(
        &mut self,
        rows: &[RowDraftInput<'_>],
        width: usize,
        _: &SamplingConfig,
    ) -> Result<RowDrafts, DrafterError> {
        let tokens: Vec<i32> = rows
            .iter()
            .flat_map(|row| (1..width as i32).map(|i| (row.last_bonus + i) % SOFT_VOCAB as i32))
            .collect();
        let n = rows.len() as i32;
        Ok(RowDrafts {
            tokens: ffi::from_slice_i32(&tokens, &[n, width as i32 - 1]),
            finite: ffi::from_slice_i32(&vec![1; rows.len()], &[n]),
        })
    }
    fn sanitize(&mut self, _: &mut WeightMap) -> Result<(), DrafterError> {
        Ok(())
    }
    fn kind(&self) -> DrafterKind {
        DrafterKind::Dflash
    }
}

/// `(prompt, first bonus)`: the lengths differ, and so does the table line
/// each row starts on.
fn soft_rows() -> Vec<(Vec<i32>, i32)> {
    vec![
        (vec![1], 0),
        (vec![3, 0, 2, 1], 2),
        (vec![2, 2, 0, 1, 3, 0, 1], 0),
    ]
}

/// The verify widths of a window that always drafts at `width`, or, at 1,
/// never drafts.
fn only(width: usize) -> Vec<Vec<usize>> {
    vec![if width > 1 { vec![width] } else { Vec::new() }; 5]
}

fn soft_window(
    generator: &mut DFlashRowsGenerator,
    rows: &[(Vec<i32>, i32)],
    max_tokens: usize,
) -> Result<(Vec<Vec<i32>>, DFlashRowsSummary), DrafterError> {
    soft_window_until(generator, rows, &vec![max_tokens; rows.len()], &[])
}

/// [`soft_window`] with a budget per row and stop tokens.
fn soft_window_until(
    generator: &mut DFlashRowsGenerator,
    rows: &[(Vec<i32>, i32)],
    budgets: &[usize],
    stop_tokens: &[i32],
) -> Result<(Vec<Vec<i32>>, DFlashRowsSummary), DrafterError> {
    let cancel = AtomicBool::new(false);
    let history = generator.sampler.needs_token_history();
    let live = rows
        .iter()
        .zip(budgets)
        .map(|((prompt, first_bonus), &max_tokens)| DFlashRow {
            caches: vec![prompt.clone()],
            first_bonus: *first_bonus,
            prompt_len: prompt.len(),
            history: if history { prompt.clone() } else { Vec::new() },
            first_hidden: ffi::zeros(&[1, prompt.len() as i32, 1], crate::dtype::FLOAT32),
            first_hidden_start: 0,
            max_tokens,
            cancel: &cancel,
        })
        .collect();
    let mut tokens = vec![Vec::new(); rows.len()];
    let summary = generator.run(&SoftTarget, &Lm, live, stop_tokens, &mut |row, out| {
        tokens[row] = out.tokens;
    })?;
    Ok((tokens, summary))
}

fn soft_generator(sampler: &SamplingConfig, widths: Vec<Vec<usize>>) -> DFlashRowsGenerator {
    DFlashRowsGenerator::new(Box::new(StepDrafter), sampler.clone(), widths)
        .with_adaptive_width(false)
}

/// Plain decode of one request: one draw per token, at its position, from its
/// own history.
fn plain(sampler: &SamplingConfig, (prompt, first_bonus): &(Vec<i32>, i32), n: usize) -> Vec<i32> {
    let mut history = prompt.clone();
    history.push(*first_bonus);
    for _ in 0..n {
        let logits: Vec<f32> = table_row(&history).iter().map(|p| p.ln()).collect();
        let logits = ffi::from_slice_f32(&logits, &[1, 1, SOFT_VOCAB as i32]);
        let (token, _) =
            crate::sampling::sample_token_optimized_at(&logits, sampler, &history, history.len());
        ffi::eval(&token);
        history.push(ffi::item_i32(&token));
    }
    history.split_off(prompt.len() + 1)
}

/// The tokens of every row have plain sampling's joint distribution at that
/// row's own prompt length, in drafted rounds and in classic steps.
#[test]
fn every_row_keeps_the_plain_sampling_joint_distribution() {
    ffi::random_seed(4306);
    const N: usize = 2500;
    let sampler = SamplingConfig::default(); // temperature 1, no truncation
    let rows = soft_rows();
    for width in [4, 2, 1] {
        let mut generator = soft_generator(&sampler, only(width));
        let mut pairs = vec![[[0usize; SOFT_VOCAB]; SOFT_VOCAB]; rows.len()];
        for _ in 0..N {
            let (tokens, summary) = soft_window(&mut generator, &rows, 3).expect("window");
            assert_eq!(summary.classic_steps > 0, width == 1);
            for (pairs, tokens) in pairs.iter_mut().zip(&tokens) {
                assert_eq!(tokens.len(), 2);
                pairs[tokens[0] as usize][tokens[1] as usize] += 1;
            }
        }
        for (r, (prompt, bonus)) in rows.iter().enumerate() {
            let mut history = prompt.clone();
            history.push(*bonus);
            for (a, second) in pairs[r].iter().enumerate() {
                let first = table_row(&history)[a];
                history.push(a as i32);
                for (b, &count) in second.iter().enumerate() {
                    let p = f64::from(first * table_row(&history)[b]);
                    let freq = count as f64 / N as f64;
                    let sd = (p * (1.0 - p) / N as f64).sqrt();
                    assert!(
                        (freq - p).abs() <= 5.0 * sd + 1e-3,
                        "width {width}, row {r}: P({a}, {b}) = {p:.4}, sampled {freq:.4}"
                    );
                }
                history.pop();
            }
        }
    }
}

/// Greedy with penalties, and seeded sampling with and without them: every
/// row prints plain decode's text from its own history, so no row's tokens
/// reach another's penalties.
#[test]
fn every_row_prints_plain_decodes_text_under_penalties_and_seeds() {
    let greedy = SamplingConfig {
        presence_penalty: 0.8,
        frequency_penalty: 0.1,
        ..SamplingConfig::greedy()
    };
    let seeded = SamplingConfig {
        seed: Some(11),
        ..SamplingConfig::default()
    };
    let seeded_penalty = SamplingConfig {
        repetition_penalty: 1.3,
        ..seeded.clone()
    };
    let rows = soft_rows();
    for (name, sampler) in [
        ("greedy, penalties", &greedy),
        ("seeded", &seeded),
        ("seeded, penalty", &seeded_penalty),
    ] {
        let expected: Vec<_> = rows.iter().map(|row| plain(sampler, row, 40)).collect();
        for width in [4, 3, 2, 1] {
            let (tokens, _) =
                soft_window(&mut soft_generator(sampler, only(width)), &rows, 41).expect("window");
            assert_eq!(tokens, expected, "{name}, width {width}");
        }
    }
    // The penalties decide tokens here, so ignoring them would show.
    let expected = plain(&greedy, &rows[0], 40);
    assert_ne!(expected, plain(&SamplingConfig::greedy(), &rows[0], 40));
}

/// The width policy switches between drafts and classic steps on measured
/// times, so a seeded row outside the keyed scope (a truncation filter reads
/// the global key sequence) must not depend on where it switches, nor on the
/// rows beside it.
#[test]
fn a_filtered_seeded_row_does_not_depend_on_the_switch_or_its_neighbours() {
    let sampler = SamplingConfig {
        top_k: 3,
        seed: Some(5),
        ..SamplingConfig::default()
    };
    let rows = soft_rows();
    let (expected, _) =
        soft_window(&mut soft_generator(&sampler, only(4)), &rows, 41).expect("window");
    for width in [3, 2, 1] {
        ffi::random_seed(width as u64);
        let (tokens, _) =
            soft_window(&mut soft_generator(&sampler, only(width)), &rows, 41).expect("window");
        assert_eq!(tokens, expected, "width {width}");
    }
    let (alone, _) =
        soft_window(&mut soft_generator(&sampler, only(4)), &rows[1..], 41).expect("window");
    assert_eq!(alone, expected[1..]);
}

/// Rows that leave at different times, by budget or by stop token, while the
/// window goes from drafted rounds to classic steps and back: each row still
/// prints its own request's text, so its position and history follow every
/// partial accept and every step.
#[test]
fn rows_that_leave_across_drafts_and_steps_keep_their_text() {
    let penalty = SamplingConfig {
        presence_penalty: 0.8,
        frequency_penalty: 0.1,
        ..SamplingConfig::greedy()
    };
    let seeded = SamplingConfig {
        seed: Some(11),
        ..SamplingConfig::default()
    };
    let seeded_penalty = SamplingConfig {
        repetition_penalty: 1.3,
        ..seeded.clone()
    };
    let filtered = SamplingConfig {
        top_k: 3,
        ..seeded.clone()
    };
    let rows = soft_rows();
    // Three rows draft, two step, the last one drafts again, and the reverse.
    let three_and_one = vec![vec![], vec![2], vec![], vec![4]];
    let only_two = vec![vec![], vec![], vec![3], vec![]];
    for (name, sampler) in [
        ("greedy, penalties", &penalty),
        ("seeded", &seeded),
        ("seeded, penalty", &seeded_penalty),
        ("seeded, filter", &filtered),
    ] {
        // Each row alone, on classic steps only.
        let alone: Vec<Vec<i32>> = rows
            .iter()
            .map(|row| {
                let mut generator = soft_generator(sampler, only(1));
                let (tokens, _) =
                    soft_window(&mut generator, std::slice::from_ref(row), 41).expect("row");
                tokens.concat()
            })
            .collect();
        for widths in [&three_and_one, &only_two] {
            let mut generator = soft_generator(sampler, widths.clone());
            let budgets = [41, 9, 22];
            let (tokens, summary) =
                soft_window_until(&mut generator, &rows, &budgets, &[]).expect("window");
            for ((tokens, alone), budget) in tokens.iter().zip(&alone).zip(budgets) {
                assert_eq!(tokens, &alone[..budget - 1], "{name}, budget {budget}");
            }
            assert!(summary.drafted_rounds > 0 && summary.classic_steps > 0);

            for stop in 0..SOFT_VOCAB as i32 {
                let (tokens, _) =
                    soft_window_until(&mut generator, &rows, &[41; 3], &[stop]).expect("window");
                for ((tokens, alone), (_, bonus)) in tokens.iter().zip(&alone).zip(&rows) {
                    let end = alone.iter().position(|&t| t == stop).map_or(40, |i| i + 1);
                    let end = if *bonus == stop { 0 } else { end };
                    assert_eq!(tokens, &alone[..end], "{name}, stop {stop}");
                }
            }
        }
    }
}

/// A feedback sampler's state cannot follow the rows, so the window refuses
/// it instead of serving the argmax.
#[test]
fn a_feedback_sampler_is_refused() {
    let sampler = SamplingConfig {
        mirostat: 2,
        ..SamplingConfig::default()
    };
    let result = soft_window(&mut soft_generator(&sampler, only(4)), &soft_rows(), 5);
    assert!(result.is_err());
}
