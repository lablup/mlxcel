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

//! Tests for the Mellum MTP verify modes (issues #3263, #3878) on a tiny
//! model with a 4-token sliding window.
//!
//! A tiny model proves the bookkeeping: cache writes, the undo log, the wrap
//! point and the gate's control flow. It says nothing about which kernels a
//! real checkpoint's shapes dispatch to, so the fully batched plan is held to
//! a tolerance here and its byte-identity is the real-checkpoint probe's to
//! establish. Each gate test uses a block width no other test probes, since
//! the gate's verdict cache is process-wide.

use super::MellumWrapper;
use crate::models::mellum_tests::{logits_of, tiny_random_wrapper};
use crate::models::mtp_block_verify::{
    BlockVerifyPlan, MtpVerifyMode, fault_for_test, plan_for_test,
};
use crate::models::speculative_exactness::BlockChainExactness;

const CHAIN: MtpVerifyMode = MtpVerifyMode::Chain;
const ROWS: MtpVerifyMode = MtpVerifyMode::Block(BlockVerifyPlan::ROWS);
const BATCHED: MtpVerifyMode = MtpVerifyMode::Block(BlockVerifyPlan::BATCHED);

/// The classic chain through the plain `LanguageModel::forward` path (no
/// lookahead scope, no undo log): prefill, then one decode step per token,
/// returning each step's logits.
fn classic_chain(model: &MellumWrapper, prompt: &[i32], tokens: &[i32]) -> Vec<Vec<f32>> {
    let classic = |ids: &[i32]| {
        let ids = mlxcel_core::from_slice_i32(ids, &[1, ids.len() as i32]);
        mlxcel_core::generate::LanguageModel::forward(model, &ids, &mut [], None)
    };
    classic(prompt);
    tokens
        .iter()
        .map(|&token| logits_of(&classic(&[token])))
        .collect()
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

/// The MTP verify, rolled back to any accepted prefix, leaves the state the
/// classic chain over that prefix leaves: the verify rows are the chain's
/// logits and so is the next decode step (issues #3263, #3878). Run for the
/// decode-step chain and for the block forward, from a prompt past the
/// sliding window, one that fills it exactly, and two that put the rotating
/// cache's wrap point in the middle of the block.
#[test]
fn sliding_rollback_after_verify_matches_shorter_forward() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let block = [2, 6, 1];
    let next = [5];
    let prompts: [&[i32]; 4] = [&[1, 5, 2, 7, 3, 6, 4], &[1, 5, 2, 7], &[1, 5, 2], &[1, 5]];
    let mut worst = Vec::new();
    for (mode, tolerance) in [(CHAIN, 0.0), (ROWS, 0.0), (BATCHED, 1e-4)] {
        for prompt in prompts {
            let whole = 0..prompt.len();
            for keep in 0..=block.len() {
                let spec = tiny_random_wrapper();
                spec.mtp_prefill_for_sequence(
                    prompt,
                    std::slice::from_ref(&whole),
                    None,
                    &std::sync::atomic::AtomicBool::new(false),
                )
                .expect("the prefill is not cancelled");
                let (verify_logits, _) = spec.mtp_verify_with_mode(&block, None, mode);
                let verify_logits = logits_of(&verify_logits);
                spec.mtp_rollback_for_sequence(None, (block.len() - keep) as i32)
                    .expect("rollback");
                assert_eq!(
                    spec.mtp_cache_offset_for_sequence(None),
                    (prompt.len() + keep) as i32
                );
                let (spec_next, _) = spec.mtp_verify_with_mode(&next, None, mode);

                let chain = tiny_random_wrapper();
                let mut tokens = block[..keep].to_vec();
                tokens.extend(next);
                let chain_logits = classic_chain(&chain, prompt, &tokens);
                let vocab = chain_logits[0].len();
                let mut diff = max_diff(&logits_of(&spec_next), &chain_logits[keep]);
                for (row, expected) in chain_logits[..keep].iter().enumerate() {
                    let got = &verify_logits[row * vocab..(row + 1) * vocab];
                    diff = diff.max(max_diff(got, expected));
                }
                if diff > tolerance {
                    worst.push((mode, prompt.len(), keep, diff));
                }
            }
        }
    }
    assert!(
        worst.is_empty(),
        "(mode, prompt length, kept rows, max |logit difference|) past tolerance: {worst:?}"
    );
}

/// A block forward that runs every sub-operation per row is the decode
/// chain, so its probe passes, also from a prompt that puts the 4-token
/// window's wrap point inside a block and from prompts past the window, and
/// the gate then serves verify blocks up to that width batched.
#[test]
fn a_passing_probe_proves_every_width_up_to_the_gated_one() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _plan = plan_for_test(BlockVerifyPlan::ROWS);
    let model = tiny_random_wrapper();
    assert_eq!(
        model.probe_block_chain_exactness(5, ROWS),
        BlockChainExactness::Equal
    );
    assert_eq!(
        model.probe_block_chain_exactness(5, CHAIN),
        BlockChainExactness::Equal
    );
    for mode in [CHAIN, ROWS] {
        assert_eq!(
            model.probe_block_chain_exactness_at(5, mode, &[3, 4, 7, 12]),
            BlockChainExactness::Equal,
            "{mode:?} around and past the window"
        );
    }
    assert!(model.mtp_exactness_allows(5));
    for width in 2..=5 {
        assert_eq!(model.mtp_verify_mode(width), ROWS, "width {width}");
    }
    assert_eq!(
        model.mtp_verify_mode(1),
        CHAIN,
        "one token is a decode step"
    );
}

/// With one batched sub-operation forced inexact the batched probe diverges,
/// the gate declines that width for the block forward without declining MTP,
/// and the verify falls back to the decode-step chain, whose rows are the
/// classic chain's byte for byte.
#[test]
fn an_inexact_batched_subop_declines_the_width_and_falls_back_to_the_chain() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // One plan on the ladder, so the decline cannot settle on a narrower one.
    let _plan = plan_for_test(BlockVerifyPlan::BATCHED);
    let _fault = fault_for_test();
    let model = tiny_random_wrapper();
    assert!(
        matches!(
            model.probe_block_chain_exactness(7, BATCHED),
            BlockChainExactness::Diverges { .. }
        ),
        "the perturbed projection must show in the logits"
    );
    assert!(model.mtp_exactness_allows(7), "the chain still serves MTP");
    assert_eq!(model.mtp_verify_mode(7), CHAIN);

    let prompt = [1, 5, 2];
    let block = [2, 6, 1, 4, 3, 7, 5];
    let whole = 0..prompt.len();
    model
        .mtp_prefill_for_sequence(
            &prompt,
            std::slice::from_ref(&whole),
            None,
            &std::sync::atomic::AtomicBool::new(false),
        )
        .expect("the prefill is not cancelled");
    let (logits, _) = model.mtp_verify_for_sequence(&block, None);
    let logits = logits_of(&logits);
    let chain = classic_chain(&tiny_random_wrapper(), &prompt, &block);
    let vocab = chain[0].len();
    for (row, expected) in chain.iter().enumerate() {
        assert_eq!(
            &logits[row * vocab..(row + 1) * vocab],
            expected.as_slice(),
            "verify row {row} is the chain's"
        );
    }
}
