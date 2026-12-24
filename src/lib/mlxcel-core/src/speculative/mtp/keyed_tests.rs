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
//! logits its tokens equal plain keyed decode for every draft count. Every
//! other sampler keeps the argmax verify. `keyed_batched_tests.rs` covers the
//! batched window with these fixtures.
//!
//! The toy target's next-token logits depend only on the current token, so
//! every path sees the same logits for the same prefix. Its verify and seed
//! draws go through the same helpers the real targets call
//! ([`keyed_block_tokens`], [`sample_token_optimized_at`]), and it asserts the
//! position the round loop hands it.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};

use super::generator::MtpGenerator;
use super::target::{MtpTarget, MtpVerifyOutput, VerifyCaptured, VerifyForwardOutput};
use crate::drafter::dflash::materialize_argmax_i32_vec;
use crate::drafter::{Drafter, DrafterError, DrafterKind, SharedKv};
use crate::ffi::{self, MlxArray};
use crate::generate::{LanguageModel, SamplingConfig};
use crate::sampling::sample_token_optimized_at;
use crate::sampling::{LogprobsConfig, TokenLogprobData};
use crate::sampling_keyed::keyed_block_tokens;
use crate::weights::WeightMap;
use cxx::UniquePtr;

pub(super) const VOCAB: i32 = 16;
pub(super) const PROMPT: [i32; 3] = [3, 9, 4];
pub(super) const TOKENS: usize = 24;

pub(super) fn keyed_sampler() -> SamplingConfig {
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
pub(super) fn toy_logits(rows: &[&[i32]]) -> UniquePtr<MlxArray> {
    let width = rows.first().map_or(0, |r| r.len());
    let data: Vec<f32> = rows
        .iter()
        .flat_map(|r| r.iter().flat_map(|&t| toy_row(t)))
        .collect();
    ffi::from_slice_f32(&data, &[rows.len() as i32, width as i32, VOCAB])
}

pub(super) fn argmax_rows(logits: &MlxArray, rows: usize, width: usize) -> Vec<Vec<i32>> {
    let argmax = ffi::argmax_last_axis(logits);
    ffi::eval(&argmax);
    let flat = materialize_argmax_i32_vec(&argmax, rows * width);
    flat.chunks(width).map(<[i32]>::to_vec).collect()
}

/// The greedy continuation of `token`: the toy model's argmax chain.
pub(super) fn argmax_chain(token: i32, len: usize) -> Vec<i32> {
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
pub(super) fn classic_keyed(prompt: &[i32], sampler: &SamplingConfig, len: usize) -> Vec<i32> {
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

pub(super) fn dummy() -> UniquePtr<MlxArray> {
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
    eos: Vec<i32>,
}

impl MtpTarget for ToyTarget {
    fn prefill_and_seed(
        &self,
        prompt_tokens: &[i32],
        sampler: &SamplingConfig,
        token_history: &[i32],
        _logprobs_config: &LogprobsConfig,
        cancel: &AtomicBool,
    ) -> Option<(i32, MtpVerifyOutput, Option<TokenLogprobData>)> {
        if cancel.load(Ordering::Relaxed) {
            return None;
        }
        *self.cache.borrow_mut() = prompt_tokens.to_vec();
        let last = *prompt_tokens.last().expect("a non-empty prompt");
        let logits = toy_logits(&[&[last]]);
        let (token, _) =
            sample_token_optimized_at(&logits, sampler, token_history, prompt_tokens.len());
        ffi::eval(&token);
        Some((
            ffi::item_i32(&token),
            verify_output(prompt_tokens.len()),
            None,
        ))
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
        self.eos.clone()
    }
}

/// How the toy drafter proposes.
#[derive(Clone, Copy)]
pub(super) enum Proposals {
    /// The toy model's argmax chain, what an MTP head drafts.
    Greedy,
    /// The plain keyed continuation, wrong at every third position.
    Oracle,
}

/// A toy drafter. `reference` is the prompt followed by the plain keyed
/// continuation, indexed by absolute position (for a batched window, row 0's).
pub(super) struct ToyDrafter {
    pub(super) proposals: Proposals,
    pub(super) cache: Rc<RefCell<Vec<i32>>>,
    pub(super) reference: Vec<i32>,
}

impl ToyDrafter {
    fn propose(&self, bonus: i32, count: usize, cache_len: usize) -> Vec<i32> {
        match self.proposals {
            Proposals::Greedy => argmax_chain(bonus, count),
            Proposals::Oracle => (0..count)
                .map(|j| {
                    let position = cache_len + 1 + j;
                    let token = self.reference.get(position).copied().unwrap_or(0);
                    if position.is_multiple_of(3) {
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

/// Run one B = 1 MTP request; returns its tokens and the accepted draft count.
fn run_b1_counted(
    sampler: &SamplingConfig,
    block: usize,
    proposals: Proposals,
    probes: usize,
    eos: &[i32],
) -> (Vec<i32>, usize) {
    let cache = Rc::new(RefCell::new(Vec::new()));
    let mut reference = PROMPT.to_vec();
    reference.extend(classic_keyed(&PROMPT, &keyed_sampler(), TOKENS + block));
    let target = ToyTarget {
        cache: Rc::clone(&cache),
        block_start: RefCell::new(0),
        eos: eos.to_vec(),
    };
    let drafter = ToyDrafter {
        proposals,
        cache,
        reference,
    };
    let mut generator =
        MtpGenerator::new(target, Box::new(drafter), block).with_profile_probe_rounds(probes);
    let (tokens, _, _) = generator
        .generate(
            &PROMPT,
            TOKENS,
            sampler,
            &[],
            &AtomicBool::new(false),
            &LogprobsConfig::default(),
        )
        .expect("the run is not cancelled");
    let accepted = generator
        .last_acceptance()
        .map_or(0, |summary| summary.accepted_draft_tokens);
    (tokens, accepted)
}

pub(super) fn run_b1(
    sampler: &SamplingConfig,
    block: usize,
    proposals: Proposals,
    probes: usize,
) -> Vec<i32> {
    run_b1_counted(sampler, block, proposals, probes, &[]).0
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
                let (tokens, accepted) = run_b1_counted(&sampler, block, proposals, probes, &[]);
                assert_eq!(tokens, expected, "block {block}, probes {probes}");
                // The oracle's right drafts are accepted, so the walk accepted
                // keyed draws rather than emitting one token per round.
                if matches!(proposals, Proposals::Oracle) {
                    assert!(accepted > 0, "block {block}: no oracle draft accepted");
                }
            }
        }
    }
}

#[test]
fn a_keyed_mtp_request_stops_at_the_same_eos_as_plain_keyed_decode() {
    let sampler = keyed_sampler();
    let expected = classic_keyed(&PROMPT, &sampler, TOKENS);
    // An end token drawn mid-stream: the MTP request must emit the plain
    // keyed stream up to and including its first occurrence, whether the
    // draw lands on the first bonus, inside a block, or on a block's bonus.
    for eos_at in [0, 5, 11] {
        let eos = expected[eos_at];
        let stop = expected.iter().position(|&t| t == eos).expect("present");
        for block in 2..=5 {
            for proposals in [Proposals::Greedy, Proposals::Oracle] {
                let (tokens, _) = run_b1_counted(&sampler, block, proposals, 0, &[eos]);
                assert_eq!(tokens, expected[..=stop], "eos {eos}, block {block}");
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

/// A seeded sampler with a truncation filter: outside the keyed scope.
pub(super) fn filtered_sampler(seed: Option<u64>) -> SamplingConfig {
    SamplingConfig {
        top_p: 0.95,
        seed,
        ..keyed_sampler()
    }
}

/// The first token plain decode draws after `prompt` under an unkeyed `sampler`:
/// the sequence restarts from the seed, then gives one draw.
pub(super) fn classic_first_token(prompt: &[i32], sampler: &SamplingConfig) -> i32 {
    crate::generation_policy::seed_rng_if_needed(sampler);
    classic_keyed(prompt, sampler, 1)[0]
}

/// Issue #4377: the first token of a seeded filtered request is plain decode's,
/// wherever earlier draws left the global key sequence.
#[test]
fn a_seeded_filtered_request_draws_its_first_token_from_the_seed() {
    let mut firsts = std::collections::BTreeSet::new();
    for seed in 0..8 {
        let sampler = filtered_sampler(Some(seed));
        let expected = classic_first_token(&PROMPT, &sampler);
        firsts.insert(expected);
        for skipped in 0..3 {
            ffi::random_seed(1000 + skipped);
            let tokens = run_b1(&sampler, 3, Proposals::Greedy, 0);
            assert_eq!(tokens[0], expected, "seed {seed} after {skipped}");
        }
    }
    assert!(firsts.len() > 1, "the seeds do not tell the draws apart");
}

/// Restarting the sequence is for the requests that draw from it. A greedy,
/// a keyed and an unseeded request leave it to the rows that share it.
#[test]
fn a_request_that_does_not_read_the_seeded_sequence_leaves_it_alone() {
    let next_draws = || {
        (0..4)
            .map(|_| classic_keyed(&PROMPT, &filtered_sampler(None), 1)[0])
            .collect::<Vec<i32>>()
    };
    for start in 0..4 {
        ffi::random_seed(start);
        let expected = next_draws();
        for sampler in [
            keyed_sampler(),
            SamplingConfig {
                seed: Some(7),
                ..SamplingConfig::greedy()
            },
        ] {
            ffi::random_seed(start);
            run_b1(&sampler, 3, Proposals::Greedy, 0);
            assert_eq!(next_draws(), expected, "sequence {start}");
        }
        ffi::random_seed(start);
        let first = run_b1(&filtered_sampler(None), 3, Proposals::Greedy, 0)[0];
        assert_eq!(
            first, expected[0],
            "an unseeded request takes the next draw"
        );
    }
}
