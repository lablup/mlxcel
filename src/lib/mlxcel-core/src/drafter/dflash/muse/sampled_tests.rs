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

//! The assistant under a request that samples or carries penalties (issue
//! #4306), on the real round loops: its proposals do not depend on the
//! sampler, and what a burst or a window row emits is plain decode's.

use std::sync::atomic::AtomicBool;

use super::*;
use crate::drafter::dflash::muse::model::block_input;
use crate::drafter::dflash::round_loop::{DFlashGenerator, SpeculativeTarget};
use crate::drafter::dflash::round_loop_rows::{
    DFlashRow, DFlashRowsGenerator, RowSpeculativeTarget,
};

/// `p(next)` after `history`, a function of its last token and its length.
fn law(history: &[i32]) -> [f32; VOCAB] {
    let last = *history.last().expect("a committed token") as usize;
    let weights: [f32; VOCAB] =
        std::array::from_fn(|next| 1.0 + ((last * 3 + next * 5 + history.len()) % 7) as f32);
    let total: f32 = weights.iter().sum();
    weights.map(|w| w / total)
}

struct LawTarget;

struct LawOut {
    logits: UniquePtr<MlxArray>,
    hidden: UniquePtr<MlxArray>,
}

impl LawTarget {
    fn forward(&self, input: &MlxArray, rows: &mut [&mut [Vec<i32>]]) -> LawOut {
        let shape = ffi::array_shape(input);
        let width = shape[1] as usize;
        let input = ffi::astype(&ffi::contiguous(input, false), crate::dtype::INT32);
        let tokens =
            crate::drafter::dflash::materialize_argmax_i32_vec(&input, shape[0] as usize * width);
        let (mut logits, mut hidden) = (Vec::new(), Vec::new());
        for (row, tokens) in rows.iter_mut().zip(tokens.chunks(width)) {
            for &token in tokens {
                row[0].push(token);
                logits.extend(law(&row[0]).map(f32::ln));
                hidden.extend(features(token));
            }
        }
        let dim = (TARGET_LAYERS * HIDDEN) as i32;
        LawOut {
            logits: ffi::from_slice_f32(&logits, &[shape[0], shape[1], VOCAB as i32]),
            hidden: ffi::from_slice_f32(&hidden, &[shape[0], shape[1], dim]),
        }
    }
}

/// The captured hidden row of `token`.
fn features(token: i32) -> impl Iterator<Item = f32> {
    (0..TARGET_LAYERS * HIDDEN).map(move |j| ((token as usize * 7 + j * 5) % 11) as f32 / 11.0)
}

impl SpeculativeTarget for LawTarget {
    type Cache = Vec<i32>;
    type VerifyOut = LawOut;

    fn capture_layer_ids(&self) -> &[usize] {
        &[0, 1]
    }
    fn verify_forward(&self, input: &MlxArray, caches: &mut [Vec<i32>]) -> LawOut {
        self.forward(input, &mut [caches])
    }
    fn rollback_partial(&self, caches: &mut [Vec<i32>], _: &LawOut, accepted: i32, width: i32) {
        let keep = caches[0].len() - (width - accepted - 1) as usize;
        caches[0].truncate(keep);
    }
    fn concat_hidden_for_drafter(&self, out: &LawOut) -> UniquePtr<MlxArray> {
        ffi::copy(&out.hidden)
    }
    fn verify_logits<'a>(&self, out: &'a LawOut) -> &'a MlxArray {
        &out.logits
    }
}

impl RowSpeculativeTarget for LawTarget {
    fn verify_forward_rows(
        &self,
        input: &MlxArray,
        rows: &mut [&mut [Vec<i32>]],
        _: &[usize],
    ) -> LawOut {
        self.forward(input, rows)
    }
    fn classic_step_rows(
        &self,
        input: &MlxArray,
        rows: &mut [&mut [Vec<i32>]],
        _: &[usize],
        _: bool,
    ) -> LawOut {
        self.forward(input, rows)
    }
}

/// `(prompt, first bonus)` of three requests with different prompt lengths.
fn requests() -> Vec<(Vec<i32>, i32)> {
    vec![
        (vec![3], 1),
        (vec![5, 0, 2, 6], 4),
        (vec![1, 1, 4, 2, 0, 6, 3], 1),
    ]
}

fn prompt_hidden(prompt: &[i32]) -> UniquePtr<MlxArray> {
    let hidden: Vec<f32> = prompt.iter().flat_map(|&token| features(token)).collect();
    let dim = (TARGET_LAYERS * HIDDEN) as i32;
    ffi::from_slice_f32(&hidden, &[1, prompt.len() as i32, dim])
}

fn assistant() -> Box<MuseAssistantDrafter> {
    Box::new(MuseAssistantDrafter::from_model(tiny_model(WINDOW)))
}

/// Every request's tokens after its first bonus, each request as its own
/// burst, and the drafts those bursts accepted.
fn bursts(generator: &mut DFlashGenerator, max_tokens: usize) -> (Vec<Vec<i32>>, u32) {
    let mut accepted = 0;
    let tokens = requests()
        .into_iter()
        .map(|(prompt, first_bonus)| {
            generator.set_prompt_len(prompt.len());
            generator.set_token_history(prompt.clone());
            let hidden = prompt_hidden(&prompt);
            let out = generator
                .run(
                    &LawTarget,
                    &StubTarget::muse(),
                    &mut [prompt],
                    first_bonus,
                    hidden,
                    &[],
                    max_tokens,
                    &AtomicBool::new(false),
                    &crate::sampling::LogprobsConfig::default(),
                )
                .expect("burst");
            accepted += out.accept_lens.iter().sum::<u32>();
            out.tokens
        })
        .collect();
    (tokens, accepted)
}

/// The same requests as one window.
fn window(generator: &mut DFlashRowsGenerator, max_tokens: usize) -> (Vec<Vec<i32>>, u32) {
    let cancel = AtomicBool::new(false);
    let rows = requests()
        .into_iter()
        .map(|(prompt, first_bonus)| DFlashRow {
            first_bonus,
            prompt_len: prompt.len(),
            history: prompt.clone(),
            first_hidden: prompt_hidden(&prompt),
            first_hidden_start: 0,
            caches: vec![prompt],
            max_tokens,
            cancel: &cancel,
        })
        .collect();
    let mut tokens = vec![Vec::new(); requests().len()];
    let mut accepted = 0;
    generator
        .run(
            &LawTarget,
            &StubTarget::muse(),
            rows,
            &[],
            &mut |row, out| {
                accepted += out.accepted_tokens as u32;
                tokens[row] = out.tokens;
            },
        )
        .expect("window");
    (tokens, accepted)
}

fn burst_generator(sampler: &SamplingConfig) -> DFlashGenerator {
    DFlashGenerator::new(assistant(), sampler.clone(), 4, MASK_ID)
}

fn window_generator(sampler: &SamplingConfig) -> DFlashRowsGenerator {
    DFlashRowsGenerator::new(assistant(), sampler.clone(), vec![vec![4]; 4])
        .with_adaptive_width(false)
}

/// The draft is a function of the context alone: at temperature 1 it is the
/// argmax of every masked slot, on every call.
#[test]
fn a_sampling_request_gets_the_argmax_of_every_slot() {
    let sampler = SamplingConfig::default();
    assert!(sampler.temperature > 0.0);
    let contexts = [hidden_rows(3), row_hidden(5, 21)];
    let expected: Vec<Vec<i32>> = contexts
        .iter()
        .map(|context| {
            let mut drafter = assistant();
            drafter.bind(&StubTarget::muse()).expect("bind");
            let block = block_input(1, MASK_ID, 4);
            let mut caches = drafter.model.make_caches();
            let logits = drafter.model.forward(&block, context, &mut caches);
            let argmax = ffi::astype(&ffi::argmax_last_axis(&logits), crate::dtype::INT32);
            crate::drafter::dflash::materialize_argmax_i32_vec(&argmax, 4)[1..].to_vec()
        })
        .collect();
    let mut drafter = assistant();
    for call in 0..6 {
        for (context, expected) in contexts.iter().zip(&expected) {
            drafter.reset(&StubTarget::muse()).expect("reset");
            let tokens = drafter
                .draft_block_array(1, Some(context), 4, &sampler)
                .expect("draft");
            let tokens = ffi::astype(&tokens, crate::dtype::INT32);
            let tokens = crate::drafter::dflash::materialize_argmax_i32_vec(&tokens, 3);
            assert_eq!(&tokens, expected, "call {call}");
        }
        drafter.begin_rows(2);
        let inputs: Vec<RowDraftInput<'_>> = contexts
            .iter()
            .enumerate()
            .map(|(row, hidden)| RowDraftInput {
                row,
                last_bonus: 1,
                skipped: 0,
                hidden,
            })
            .collect();
        let drafts = drafter.draft_rows(&inputs, 4, &sampler).expect("rows");
        let tokens = crate::drafter::dflash::materialize_argmax_i32_vec(&drafts.tokens, 6);
        assert_eq!(tokens, expected.concat(), "call {call}, rows");
    }
}

/// One run of every request: the rows' tokens and the drafts accepted.
type Run<'a> = &'a mut dyn FnMut() -> (Vec<Vec<i32>>, u32);

/// Above temperature 0 the two tokens after the first bonus have plain
/// sampling's joint distribution, for each prompt length, alone and as rows.
#[test]
fn sampled_requests_keep_the_plain_sampling_joint_distribution() {
    ffi::random_seed(1343);
    const N: usize = 2500;
    let sampler = SamplingConfig::default();
    let (mut burst, mut rows) = (burst_generator(&sampler), window_generator(&sampler));
    let runs: [(&str, Run); 2] = [
        ("burst", &mut || bursts(&mut burst, 3)),
        ("window", &mut || window(&mut rows, 3)),
    ];
    for (name, run) in runs {
        let mut pairs = vec![[[0usize; VOCAB]; VOCAB]; requests().len()];
        let mut accepted = 0;
        for _ in 0..N {
            let (tokens, count) = run();
            accepted += count;
            for (pairs, tokens) in pairs.iter_mut().zip(&tokens) {
                pairs[tokens[0] as usize][tokens[1] as usize] += 1;
            }
        }
        assert!(accepted as usize > N / 20, "{name}: {accepted} accepted");
        for (r, (prompt, bonus)) in requests().into_iter().enumerate() {
            let mut history = prompt;
            history.push(bonus);
            for (a, second) in pairs[r].iter().enumerate() {
                let first = law(&history)[a];
                history.push(a as i32);
                for (b, &count) in second.iter().enumerate() {
                    let p = f64::from(first * law(&history)[b]);
                    let freq = count as f64 / N as f64;
                    let sd = (p * (1.0 - p) / N as f64).sqrt();
                    assert!(
                        (freq - p).abs() <= 5.0 * sd + 1e-3,
                        "{name} {r}: P({a}, {b}) = {p:.4}, sampled {freq:.4}"
                    );
                }
                history.pop();
            }
        }
    }
}

/// A greedy request with a presence penalty, and a seeded sampled one, print
/// plain decode's text at B = 1 and as a row.
#[test]
fn penalized_and_seeded_requests_print_plain_decodes_text() {
    let greedy_penalty = SamplingConfig {
        presence_penalty: 0.9,
        ..SamplingConfig::greedy()
    };
    let seeded = SamplingConfig {
        seed: Some(77),
        ..SamplingConfig::default()
    };
    for sampler in [&greedy_penalty, &seeded] {
        let expected: Vec<Vec<i32>> = requests()
            .into_iter()
            .map(|(prompt, bonus)| {
                let start = prompt.len() + 1;
                let mut history = prompt;
                history.push(bonus);
                for _ in 0..30 {
                    let logits = law(&history).map(f32::ln);
                    let logits = ffi::from_slice_f32(&logits, &[1, 1, VOCAB as i32]);
                    let (token, _) = crate::sampling::sample_token_optimized_at(
                        &logits,
                        sampler,
                        &history,
                        history.len(),
                    );
                    ffi::eval(&token);
                    history.push(ffi::item_i32(&token));
                }
                history.split_off(start)
            })
            .collect();
        assert_eq!(bursts(&mut burst_generator(sampler), 31).0, expected);
        assert_eq!(window(&mut window_generator(sampler), 31).0, expected);
    }
}
