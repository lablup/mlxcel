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

//! Keyed MTP decoding inside a batched window (#4154): a keyed row emits
//! plain keyed decode's tokens alone and next to other rows, for every draft
//! count, and an unkeyed window keeps the argmax verify. The fixtures are the
//! B = 1 ones in `keyed_tests.rs`.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use super::keyed_tests::{
    PROMPT, Proposals, TOKENS, ToyDrafter, argmax_chain, argmax_rows, classic_keyed, dummy,
    keyed_sampler, run_b1, toy_logits,
};
use super::round_loop_batched::MtpBatchedGenerator;
use super::target::{
    MtpBatchedVerifyForwardOutput, MtpBatchedVerifyOutput, MtpTarget, MtpVerifyOutput,
    VerifyCaptured, VerifyForwardOutput, every_row_cancelled,
};
use crate::drafter::DrafterError;
use crate::ffi::MlxArray;
use crate::generate::SamplingConfig;
use crate::sampling::{LogprobsConfig, TokenLogprobData, sample_seed_rows_alone};
use crate::sampling_keyed::keyed_block_tokens;
use cxx::UniquePtr;

/// A batched toy target: row `r`'s forwarded tokens are `caches[r]`.
struct ToyBatchedTarget {
    caches: RefCell<Vec<Vec<i32>>>,
    block_starts: RefCell<Vec<usize>>,
}

impl ToyBatchedTarget {
    fn output(&self) -> MtpBatchedVerifyOutput {
        let lens: Vec<usize> = self.caches.borrow().iter().map(Vec::len).collect();
        MtpBatchedVerifyOutput {
            next_hidden: dummy(),
            next_shared_kv: (0..4).map(|_| dummy()).collect(),
            kv_offset_per_row: lens.clone(),
            bonus_position_per_row: lens.clone(),
            kv_valid_len_per_row: lens.clone(),
            left_padding_per_row: vec![0; lens.len()],
        }
    }
}

impl MtpTarget for ToyBatchedTarget {
    fn prefill_and_seed(
        &self,
        _prompt_tokens: &[i32],
        _sampler: &SamplingConfig,
        _token_history: &[i32],
        _logprobs_config: &LogprobsConfig,
        _cancel: &AtomicBool,
    ) -> Option<(i32, MtpVerifyOutput, Option<TokenLogprobData>)> {
        panic!("the batched toy target is driven through the batched surface");
    }

    fn embed_token(&self, _token_id: i32) -> UniquePtr<MlxArray> {
        dummy()
    }

    fn verify_forward(
        &self,
        _verify_input: &[i32],
        _sampler: &SamplingConfig,
        _logprobs_config: &LogprobsConfig,
        _draw_position: usize,
    ) -> VerifyForwardOutput {
        panic!("the batched toy target is driven through the batched surface");
    }

    fn verify_finalize(
        &self,
        _accepted: usize,
        _block_size: usize,
        _captured: VerifyCaptured,
    ) -> MtpVerifyOutput {
        panic!("the batched toy target is driven through the batched surface");
    }

    fn num_layers(&self) -> usize {
        1
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        Vec::new()
    }

    fn prefill_and_seed_batched(
        &self,
        prompt_tokens_per_row: &[Vec<i32>],
        sampler: &SamplingConfig,
        row_cancel: &[Arc<AtomicBool>],
    ) -> Result<Option<(Vec<i32>, MtpBatchedVerifyOutput)>, DrafterError> {
        if every_row_cancelled(row_cancel) {
            return Ok(None);
        }
        *self.caches.borrow_mut() = prompt_tokens_per_row.to_vec();
        let lasts: Vec<[i32; 1]> = prompt_tokens_per_row
            .iter()
            .map(|p| [*p.last().expect("a non-empty prompt")])
            .collect();
        let rows: Vec<&[i32]> = lasts.iter().map(|l| &l[..]).collect();
        let logits = toy_logits(&rows);
        let bonuses = sample_seed_rows_alone(&logits, sampler, prompt_tokens_per_row);
        Ok(Some((bonuses, self.output())))
    }

    fn verify_forward_batched(
        &self,
        verify_input_per_row: &[Vec<i32>],
        sampler: &SamplingConfig,
        draw_positions: &[usize],
    ) -> Result<MtpBatchedVerifyForwardOutput, DrafterError> {
        let mut caches = self.caches.borrow_mut();
        *self.block_starts.borrow_mut() = caches.iter().map(Vec::len).collect();
        for (cache, input) in caches.iter_mut().zip(verify_input_per_row) {
            cache.extend_from_slice(input);
        }
        let rows: Vec<&[i32]> = verify_input_per_row.iter().map(Vec::as_slice).collect();
        let width = rows.first().map_or(0, |r| r.len());
        let logits = toy_logits(&rows);
        let target_tokens_per_row = keyed_block_tokens(&logits, sampler, draw_positions)
            .unwrap_or_else(|| argmax_rows(&logits, rows.len(), width));
        Ok(MtpBatchedVerifyForwardOutput {
            target_tokens_per_row,
            captured: VerifyCaptured {
                tensors: Vec::new(),
                scalars: Vec::new(),
            },
        })
    }

    fn verify_finalize_batched(
        &self,
        accepted_per_row: &[usize],
        _block_size: usize,
        _captured: VerifyCaptured,
    ) -> Result<MtpBatchedVerifyOutput, DrafterError> {
        {
            let starts = self.block_starts.borrow();
            let mut caches = self.caches.borrow_mut();
            for (r, cache) in caches.iter_mut().enumerate() {
                cache.truncate(starts[r] + accepted_per_row[r] + 1);
            }
        }
        Ok(self.output())
    }
}

fn run_batched(prompts: &[Vec<i32>], sampler: &SamplingConfig, block: usize) -> Vec<Vec<i32>> {
    let target = ToyBatchedTarget {
        caches: RefCell::new(Vec::new()),
        block_starts: RefCell::new(Vec::new()),
    };
    let drafter = ToyDrafter {
        proposals: Proposals::Greedy,
        cache: Rc::new(RefCell::new(Vec::new())),
        reference: Vec::new(),
    };
    let mut generator = MtpBatchedGenerator::new(target, Box::new(drafter), block);
    generator
        .run_batched(prompts, sampler, TOKENS)
        .expect("the toy batched window runs")
        .expect("no row is cancelled")
        .tokens
}

#[test]
fn a_keyed_row_emits_the_same_tokens_alone_and_in_a_batched_window() {
    let sampler = keyed_sampler();
    let prompts = vec![PROMPT.to_vec(), vec![5, 1], vec![8, 2, 11, 6, 0]];
    for block in 2..=5 {
        let window = run_batched(&prompts, &sampler, block);
        for (r, prompt) in prompts.iter().enumerate() {
            let expected = classic_keyed(prompt, &sampler, TOKENS);
            assert_eq!(window[r], expected, "row {r} in the window, block {block}");
            let alone = run_batched(std::slice::from_ref(prompt), &sampler, block);
            assert_eq!(alone[0], expected, "row {r} alone, block {block}");
            if r == 0 {
                assert_eq!(run_b1(&sampler, block, Proposals::Greedy, 0), expected);
            }
        }
    }
}

#[test]
fn an_unkeyed_batched_window_keeps_the_argmax_verify() {
    let filtered = SamplingConfig {
        top_p: 0.9,
        ..keyed_sampler()
    };
    let prompts = vec![PROMPT.to_vec(), vec![5, 1]];
    for row in run_batched(&prompts, &filtered, 3) {
        assert_eq!(row.len(), TOKENS);
        assert_eq!(row[1..], argmax_chain(row[0], TOKENS - 1)[..]);
    }
}
