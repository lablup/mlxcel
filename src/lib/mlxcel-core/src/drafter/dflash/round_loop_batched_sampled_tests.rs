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

//! The equal-length loop under a sampler (issue #4356): a seeded row's tokens
//! come from its own seed, positions and history, whatever the other rows
//! draft and however many of its own drafts the round keeps.

use super::super::sampled_verify::sample_window_token;
use super::*;
use crate::generate::LanguageModel;
use crate::layers::KVCache;
use crate::weights::WeightMap;

const VOCAB: usize = 4;

/// `p(next | prev)`, row `prev`.
const TABLE: [[f32; VOCAB]; VOCAB] = [
    [0.4, 0.3, 0.2, 0.1],
    [0.1, 0.4, 0.3, 0.2],
    [0.2, 0.25, 0.3, 0.25],
    [0.3, 0.1, 0.2, 0.4],
];

fn table_logits(tokens: &[i32], shape: &[i32]) -> UniquePtr<MlxArray> {
    let logits: Vec<f32> = tokens
        .iter()
        .flat_map(|&prev| TABLE[prev as usize].map(f32::ln))
        .collect();
    ffi::from_slice_f32(&logits, &[shape[0], shape[1], VOCAB as i32])
}

/// A target without a cache: the logits after a token are its table line, so
/// both accept policies can serve it.
struct TableTarget;

struct Out {
    logits: UniquePtr<MlxArray>,
    hidden: UniquePtr<MlxArray>,
}

impl SpeculativeTarget for TableTarget {
    type Cache = ();
    type VerifyOut = Out;

    fn capture_layer_ids(&self) -> &[usize] {
        &[]
    }
    fn verify_forward(&self, input: &MlxArray, _: &mut [()]) -> Out {
        let shape = ffi::array_shape(input);
        let len = (shape[0] * shape[1]) as usize;
        let tokens = super::super::materialize_argmax_i32_vec(input, len);
        Out {
            logits: table_logits(&tokens, &shape),
            hidden: ffi::zeros(&[shape[0], shape[1], 1], crate::dtype::FLOAT32),
        }
    }
    fn rollback_partial(&self, _: &mut [()], _: &Out, _: i32, _: i32) {}
    fn rollback_partial_batched(&self, _: &mut [()], _: &Out, _: &[i32], _: i32) {}
    fn supports_per_row_accepts(&self) -> bool {
        true
    }
    fn row_layout_supported(&self, _: &[()]) -> bool {
        true
    }
    fn concat_hidden_for_drafter(&self, out: &Out) -> UniquePtr<MlxArray> {
        ffi::copy(&out.hidden)
    }
    fn verify_logits<'a>(&self, out: &'a Out) -> &'a MlxArray {
        &out.logits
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
        unreachable!("the loop calls verify_forward")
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

/// Draft `i` (from 1) after `bonus`, one function per row.
type Draft = fn(i32, i32) -> i32;

const STEP: Draft = |bonus, i| (bonus + i) % VOCAB as i32;
const ZEROS: Draft = |_, _| 0;
const THREES: Draft = |_, _| 3;

struct RowDrafter(Vec<Draft>);

impl Drafter for RowDrafter {
    fn bind(&mut self, _: &dyn LanguageModel) -> Result<(), DrafterError> {
        Ok(())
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
        unreachable!("the equal-length loop drafts all rows at once")
    }
    fn draft_block_batched(
        &mut self,
        bonuses: &[i32],
        _: Option<&MlxArray>,
        width: usize,
        _: &SamplingConfig,
    ) -> Result<Vec<Vec<i32>>, DrafterError> {
        Ok(bonuses
            .iter()
            .zip(&self.0)
            .map(|(&bonus, draft)| (1..width as i32).map(|i| draft(bonus, i)).collect())
            .collect())
    }
    fn sanitize(&mut self, _: &mut WeightMap) -> Result<(), DrafterError> {
        Ok(())
    }
    fn kind(&self) -> crate::drafter::DrafterKind {
        crate::drafter::DrafterKind::Dflash
    }
}

const PROMPTS: [[i32; 3]; 3] = [[1, 0, 2], [3, 3, 1], [0, 2, 2]];
const BONUSES: [i32; 3] = [0, 2, 1];
const TOKENS: usize = 40;

/// The rows `rows` of the window above, row `r` drafting with `drafts[r]`.
fn window(
    sampler: &SamplingConfig,
    rows: &[usize],
    drafts: &[Draft],
    width: u32,
    per_row: bool,
) -> DFlashBatchedRunOutput {
    let prompts: Vec<Vec<i32>> = rows.iter().map(|&r| PROMPTS[r].to_vec()).collect();
    let bonuses: Vec<i32> = rows.iter().map(|&r| BONUSES[r]).collect();
    let drafter = RowDrafter(drafts.to_vec());
    DFlashBatchedGenerator::new(Box::new(drafter), sampler.clone(), width, 0)
        .with_per_row_accepts(per_row)
        .run_batched_with_prompt_tokens(
            &TableTarget,
            &Lm,
            &mut [],
            &bonuses,
            ffi::zeros(&[rows.len() as i32, 1, 1], crate::dtype::FLOAT32),
            &[],
            TOKENS + 1,
            &prompts,
        )
        .expect("window")
}

/// Row `r`'s tokens drawn one at a time, each from a penalty state built fresh
/// from the whole history.
fn one_by_one(sampler: &SamplingConfig, r: usize) -> Vec<i32> {
    let mut history = PROMPTS[r].to_vec();
    history.push(BONUSES[r]);
    let start = history.len();
    for _ in 0..TOKENS {
        let logits = table_logits(&history[history.len() - 1..], &[1, 1]);
        let position = history.len();
        let (token, _) = sample_window_token(&logits, sampler, &history, &mut None, position);
        ffi::eval(&token);
        history.push(ffi::item_i32(&token));
    }
    history.split_off(start)
}

/// Every row of every window shape prints `one_by_one`'s tokens; returns the
/// clamped rounds and the accepts seen, so a caller can tell the drafts
/// mattered.
fn assert_rows_stand_alone(name: &str, sampler: &SamplingConfig) -> (usize, u32) {
    let expected: Vec<Vec<i32>> = (0..PROMPTS.len()).map(|r| one_by_one(sampler, r)).collect();
    let (mut clamped, mut accepted) = (0, 0);
    for drafts in [
        [STEP, STEP, STEP],
        [STEP, ZEROS, THREES],
        [THREES, STEP, ZEROS],
    ] {
        for width in [2, 4] {
            for per_row in [false, true] {
                for rows in [&[0, 1, 2][..], &[2, 0], &[1]] {
                    // Whatever used the generator before must not matter.
                    ffi::random_seed(u64::from(width) + rows.len() as u64);
                    let out = window(sampler, rows, &drafts[..rows.len()], width, per_row);
                    for (tokens, &r) in out.tokens.iter().zip(rows) {
                        assert_eq!(
                            tokens, &expected[r],
                            "{name}: row {r} of {rows:?}, width {width}, per row {per_row}"
                        );
                    }
                    clamped += out.clamped_rounds;
                    accepted += out.accept_lens.iter().flatten().sum::<u32>();
                }
            }
        }
    }
    (clamped, accepted)
}

/// A truncation filter puts a seeded row outside the keyed scope, on the
/// global key sequence. The rows shared it, and a clamped round had already
/// taken keys for the tokens it discarded.
#[test]
fn a_filtered_seeded_row_does_not_depend_on_the_other_rows_or_the_accepts() {
    let top_k = SamplingConfig {
        top_k: 3,
        seed: Some(7),
        ..SamplingConfig::default()
    };
    let top_p = SamplingConfig {
        top_k: 0,
        top_p: 0.8,
        ..top_k.clone()
    };
    let penalties = SamplingConfig {
        repetition_penalty: 1.2,
        frequency_penalty: 0.05,
        ..top_k.clone()
    };
    for (name, sampler) in [("top_k", top_k), ("top_p", top_p), ("penalties", penalties)] {
        let (clamped, accepted) = assert_rows_stand_alone(name, &sampler);
        assert!(clamped > 0 && accepted > 0, "{name}: no draft was accepted");
    }
}

/// Each row keeps one penalty state for the whole run. The uniform clamp drops
/// tokens that state has already read, and the next block must go on as a
/// fresh state would.
#[test]
fn a_kept_penalty_state_draws_what_a_fresh_one_draws_after_a_clamp() {
    let greedy = SamplingConfig {
        repetition_penalty: 1.1,
        presence_penalty: 0.2,
        frequency_penalty: 0.1,
        ..SamplingConfig::greedy()
    };
    assert!(greedy.penalty_last_n < 0, "the state serves full histories");
    let keyed = SamplingConfig {
        temperature: 1.0,
        seed: Some(11),
        ..greedy.clone()
    };
    for (name, sampler) in [("greedy", greedy), ("seeded", keyed)] {
        let (clamped, accepted) = assert_rows_stand_alone(name, &sampler);
        assert!(clamped > 0 && accepted > 0, "{name}: no draft was accepted");
    }
}

/// A greedy request may carry a seed. It draws nothing, so it must not restart
/// the key sequence other requests read.
#[test]
fn a_seeded_greedy_window_leaves_the_key_sequence_alone() {
    let temperature_0 = SamplingConfig {
        presence_penalty: 0.2,
        seed: Some(7),
        ..SamplingConfig::greedy()
    };
    let top_k_1 = SamplingConfig {
        temperature: 1.0,
        top_k: 1,
        ..temperature_0.clone()
    };
    let next_draws = || {
        let logits = ffi::zeros(&[1, 1, 4096], crate::dtype::FLOAT32);
        let (token, _) =
            crate::sampling::sample_token_optimized(&logits, &SamplingConfig::default(), &[]);
        ffi::item_i32(&token)
    };
    ffi::random_seed(4356);
    let expected = next_draws();
    for (name, sampler) in [("temperature 0", temperature_0), ("top_k 1", top_k_1)] {
        ffi::random_seed(4356);
        window(&sampler, &[0, 1, 2], &[STEP, STEP, STEP], 4, false);
        let logits = table_logits(&[0, 1], &[2, 1]);
        let prompts = [PROMPTS[0].to_vec(), PROMPTS[1].to_vec()];
        crate::sampling::sample_seed_rows_alone(&logits, &sampler, &prompts);
        assert_eq!(next_draws(), expected, "{name}");
    }
}
