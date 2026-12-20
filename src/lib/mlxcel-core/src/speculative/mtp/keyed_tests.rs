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

//! Keyed MTP decoding (#4154): a seeded, unfiltered request draws its first
//! bonus and every verify position at its absolute position, so with fixed
//! logits its tokens equal plain keyed decode for every draft count, at B = 1
//! and inside a batched window. Every other sampler keeps the argmax verify.
//!
//! The toy target's next-token logits depend only on the current token, so
//! every path sees the same logits for the same prefix. Its verify and seed
//! draws go through the same helpers the real targets call
//! ([`keyed_block_tokens`], [`sample_token_optimized_at`],
//! [`sample_seed_rows_keyed`]), and it asserts the position the round loop
//! hands it.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::atomic::AtomicBool;

use super::generator::MtpGenerator;
use super::round_loop_batched::MtpBatchedGenerator;
use super::target::{
    MtpBatchedVerifyForwardOutput, MtpBatchedVerifyOutput, MtpTarget, MtpVerifyOutput,
    VerifyCaptured, VerifyForwardOutput,
};
use crate::drafter::dflash::materialize_argmax_i32_vec;
use crate::drafter::{Drafter, DrafterError, DrafterKind, SharedKv};
use crate::ffi::{self, MlxArray};
use crate::generate::{LanguageModel, SamplingConfig};
use crate::sampling::sample_token_optimized_at;
use crate::sampling::{LogprobsConfig, TokenLogprobData, sample_seed_rows_keyed};
use crate::sampling_keyed::keyed_block_tokens;
use crate::weights::WeightMap;
use cxx::UniquePtr;

const VOCAB: i32 = 16;
const PROMPT: [i32; 3] = [3, 9, 4];
const TOKENS: usize = 24;

fn keyed_sampler() -> SamplingConfig {
    SamplingConfig {
        seed: Some(7),
        top_k: 0,
        top_p: 1.0,
        min_p: 0.0,
        ..SamplingConfig::with_temperature(1.0)
    }
}

/// The toy model's next-token logits after `token`.
fn toy_row(token: i32) -> Vec<f32> {
    (0..VOCAB)
        .map(|v| ((token * 7 + v * 13 + 3) % 17) as f32 * 0.25)
        .collect()
}

/// `[rows.len(), width, VOCAB]` logits, row `r` position `k` after `rows[r][k]`.
fn toy_logits(rows: &[&[i32]]) -> UniquePtr<MlxArray> {
    let width = rows.first().map_or(0, |r| r.len());
    let data: Vec<f32> = rows
        .iter()
        .flat_map(|r| r.iter().flat_map(|&t| toy_row(t)))
        .collect();
    ffi::from_slice_f32(&data, &[rows.len() as i32, width as i32, VOCAB])
}

fn argmax_rows(logits: &MlxArray, rows: usize, width: usize) -> Vec<Vec<i32>> {
    let argmax = ffi::argmax_last_axis(logits);
    ffi::eval(&argmax);
    let flat = materialize_argmax_i32_vec(&argmax, rows * width);
    flat.chunks(width).map(<[i32]>::to_vec).collect()
}

/// The greedy continuation of `token`: the toy model's argmax chain.
fn argmax_chain(token: i32, len: usize) -> Vec<i32> {
    let mut out = Vec::with_capacity(len);
    let mut t = token;
    for _ in 0..len {
        let row = toy_row(t);
        t = (0..VOCAB)
            .max_by(|&a, &b| row[a as usize].total_cmp(&row[b as usize]).then(b.cmp(&a)))
            .expect("a non-empty vocabulary");
        out.push(t);
    }
    out
}

/// Plain keyed decode: one keyed draw per position, after the same prefix.
fn classic_keyed(prompt: &[i32], sampler: &SamplingConfig, len: usize) -> Vec<i32> {
    let mut ctx = prompt.to_vec();
    for _ in 0..len {
        let last = *ctx.last().expect("a non-empty prompt");
        let logits = toy_logits(&[&[last]]);
        let (token, _) = sample_token_optimized_at(&logits, sampler, &[], ctx.len());
        ffi::eval(&token);
        ctx.push(ffi::item_i32(&token));
    }
    ctx.split_off(prompt.len())
}

fn dummy() -> UniquePtr<MlxArray> {
    ffi::from_slice_f32(&[0.0; 4], &[1, 1, 4])
}

fn verify_output(cache_len: usize) -> MtpVerifyOutput {
    MtpVerifyOutput {
        next_hidden: dummy(),
        next_shared_kv: (0..4).map(|_| dummy()).collect(),
        kv_offset: cache_len,
        bonus_position: cache_len,
        verify_hidden_full: None,
    }
}

/// A B = 1 toy target: `cache` holds the tokens the target has forwarded.
struct ToyTarget {
    cache: Rc<RefCell<Vec<i32>>>,
    block_start: RefCell<usize>,
}

impl MtpTarget for ToyTarget {
    fn prefill_and_seed(
        &self,
        prompt_tokens: &[i32],
        sampler: &SamplingConfig,
        token_history: &[i32],
        _logprobs_config: &LogprobsConfig,
    ) -> (i32, MtpVerifyOutput, Option<TokenLogprobData>) {
        *self.cache.borrow_mut() = prompt_tokens.to_vec();
        let last = *prompt_tokens.last().expect("a non-empty prompt");
        let logits = toy_logits(&[&[last]]);
        let (token, _) =
            sample_token_optimized_at(&logits, sampler, token_history, prompt_tokens.len());
        ffi::eval(&token);
        (
            ffi::item_i32(&token),
            verify_output(prompt_tokens.len()),
            None,
        )
    }

    fn embed_token(&self, _token_id: i32) -> UniquePtr<MlxArray> {
        dummy()
    }

    fn verify_forward(
        &self,
        verify_input: &[i32],
        sampler: &SamplingConfig,
        _logprobs_config: &LogprobsConfig,
        draw_position: usize,
    ) -> VerifyForwardOutput {
        let mut cache = self.cache.borrow_mut();
        // The bonus sits at `cache.len()`, so its successor is the next one.
        assert_eq!(draw_position, cache.len() + 1, "verify draw position");
        *self.block_start.borrow_mut() = cache.len();
        cache.extend_from_slice(verify_input);
        let logits = toy_logits(&[verify_input]);
        let target_tokens = keyed_block_tokens(&logits, sampler, &[draw_position])
            .unwrap_or_else(|| argmax_rows(&logits, 1, verify_input.len()))
            .remove(0);
        VerifyForwardOutput {
            target_tokens,
            target_logprobs: None,
            captured: VerifyCaptured {
                tensors: Vec::new(),
                scalars: Vec::new(),
            },
        }
    }

    fn verify_finalize(
        &self,
        accepted: usize,
        _block_size: usize,
        _captured: VerifyCaptured,
    ) -> MtpVerifyOutput {
        let keep = *self.block_start.borrow() + accepted + 1;
        let mut cache = self.cache.borrow_mut();
        cache.truncate(keep);
        verify_output(cache.len())
    }

    fn num_layers(&self) -> usize {
        1
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        Vec::new()
    }
}

/// How the toy drafter proposes.
#[derive(Clone, Copy)]
enum Proposals {
    /// The toy model's argmax chain, what an MTP head drafts.
    Greedy,
    /// The plain keyed continuation, wrong at every third position.
    Oracle,
}

/// A toy drafter. `reference` is the prompt followed by the plain keyed
/// continuation, indexed by absolute position (for a batched window, row 0's).
struct ToyDrafter {
    proposals: Proposals,
    cache: Rc<RefCell<Vec<i32>>>,
    reference: Vec<i32>,
}

impl ToyDrafter {
    fn propose(&self, bonus: i32, count: usize, cache_len: usize) -> Vec<i32> {
        match self.proposals {
            Proposals::Greedy => argmax_chain(bonus, count),
            Proposals::Oracle => (0..count)
                .map(|j| {
                    let position = cache_len + 1 + j;
                    let token = self.reference.get(position).copied().unwrap_or(0);
                    if position % 3 == 0 {
                        (token + 1) % VOCAB
                    } else {
                        token
                    }
                })
                .collect(),
        }
    }
}

impl Drafter for ToyDrafter {
    fn bind(&mut self, _target: &dyn LanguageModel) -> Result<(), DrafterError> {
        Ok(())
    }

    fn set_shared_kv(
        &mut self,
        _shared_kv: SharedKv<'_>,
        _kv_offset: usize,
        _position: usize,
        _left_padding: usize,
    ) -> Result<(), DrafterError> {
        Ok(())
    }

    fn draft_block(
        &mut self,
        last_bonus: i32,
        _hidden: Option<&MlxArray>,
        block_size: usize,
        _sampler: &SamplingConfig,
    ) -> Result<Vec<i32>, DrafterError> {
        let cache_len = self.cache.borrow().len();
        Ok(self.propose(last_bonus, block_size - 1, cache_len))
    }

    fn draft_block_batched(
        &mut self,
        last_bonus: &[i32],
        _hidden: Option<&MlxArray>,
        block_size: usize,
        _sampler: &SamplingConfig,
    ) -> Result<Vec<Vec<i32>>, DrafterError> {
        Ok(last_bonus
            .iter()
            .map(|&b| argmax_chain(b, block_size - 1))
            .collect())
    }

    fn sanitize(&mut self, _weights: &mut WeightMap) -> Result<(), DrafterError> {
        Ok(())
    }

    fn kind(&self) -> DrafterKind {
        DrafterKind::Mtp
    }
}

fn run_b1(sampler: &SamplingConfig, block: usize, proposals: Proposals, probes: usize) -> Vec<i32> {
    let cache = Rc::new(RefCell::new(Vec::new()));
    let mut reference = PROMPT.to_vec();
    reference.extend(classic_keyed(&PROMPT, &keyed_sampler(), TOKENS + block));
    let target = ToyTarget {
        cache: Rc::clone(&cache),
        block_start: RefCell::new(0),
    };
    let drafter = ToyDrafter {
        proposals,
        cache,
        reference,
    };
    let mut generator =
        MtpGenerator::new(target, Box::new(drafter), block).with_profile_probe_rounds(probes);
    let (tokens, _, _) = generator.generate(
        &PROMPT,
        TOKENS,
        sampler,
        &[],
        &AtomicBool::new(false),
        &LogprobsConfig::default(),
    );
    tokens
}

#[test]
fn a_keyed_mtp_request_emits_plain_keyed_decode_for_every_draft_count() {
    let sampler = keyed_sampler();
    let expected = classic_keyed(&PROMPT, &sampler, TOKENS);
    assert_ne!(
        expected[1..],
        argmax_chain(expected[0], TOKENS - 1)[..],
        "the fixture must sample, not follow the argmax"
    );
    for block in 2..=5 {
        for proposals in [Proposals::Greedy, Proposals::Oracle] {
            for probes in [0, 2] {
                assert_eq!(
                    run_b1(&sampler, block, proposals, probes),
                    expected,
                    "block {block}, probes {probes}"
                );
            }
        }
    }
}

#[test]
fn an_unkeyed_mtp_request_keeps_the_argmax_verify() {
    let unseeded = SamplingConfig {
        seed: None,
        ..keyed_sampler()
    };
    let filtered = SamplingConfig {
        top_k: 4,
        ..keyed_sampler()
    };
    let greedy = SamplingConfig::greedy();
    for sampler in [unseeded, filtered, greedy] {
        for block in [2, 4] {
            let tokens = run_b1(&sampler, block, Proposals::Greedy, 0);
            assert_eq!(tokens.len(), TOKENS);
            assert_eq!(tokens[1..], argmax_chain(tokens[0], TOKENS - 1)[..]);
        }
    }
}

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
    ) -> (i32, MtpVerifyOutput, Option<TokenLogprobData>) {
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
    ) -> Result<(Vec<i32>, MtpBatchedVerifyOutput), DrafterError> {
        *self.caches.borrow_mut() = prompt_tokens_per_row.to_vec();
        let lasts: Vec<[i32; 1]> = prompt_tokens_per_row
            .iter()
            .map(|p| [*p.last().expect("a non-empty prompt")])
            .collect();
        let rows: Vec<&[i32]> = lasts.iter().map(|l| &l[..]).collect();
        let logits = toy_logits(&rows);
        let bonuses = sample_seed_rows_keyed(&logits, sampler, prompt_tokens_per_row);
        Ok((bonuses, self.output()))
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
