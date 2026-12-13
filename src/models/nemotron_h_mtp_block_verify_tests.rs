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

//! Tests for the Nemotron-H verify-mode gate (issue #3878) on the tiny
//! Mamba / attention / MoE model. The rollback equivalence of both modes is
//! `tests::mamba_rollback_matches_shorter_forward`. Each test uses a block
//! width no other test probes, since the gate's verdict cache is
//! process-wide.

use super::tests::hybrid_mtp_model;
use crate::models::mtp_block_verify::{
    BlockVerifyPlan, MtpVerifyMode, fault_for_test, plan_for_test,
};
use crate::models::speculative_exactness::BlockChainExactness;
use mlxcel_core::prefill_plan::PrefillChunk;

const CHAIN: MtpVerifyMode = MtpVerifyMode::Chain;
const ROWS: MtpVerifyMode = MtpVerifyMode::Block(BlockVerifyPlan::ROWS);
const BATCHED: MtpVerifyMode = MtpVerifyMode::Block(BlockVerifyPlan::BATCHED);

fn raw_bytes(a: &mlxcel_core::MlxArray) -> Vec<u8> {
    let a = mlxcel_core::contiguous(a, false);
    mlxcel_core::eval(&a);
    mlxcel_core::array_to_raw_bytes(&a)
}

/// A block forward that runs every sub-operation per row is the decode
/// chain, so its probe passes and the gate then serves verify blocks up to
/// that width batched.
#[test]
fn a_passing_probe_proves_every_width_up_to_the_gated_one() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _plan = plan_for_test(BlockVerifyPlan::ROWS);
    let model = hybrid_mtp_model();
    assert_eq!(
        model.probe_block_chain_exactness(9, ROWS),
        BlockChainExactness::Equal
    );
    assert!(model.mtp_exactness_allows(9));
    for width in 2..=9 {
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
    let model = hybrid_mtp_model();
    assert!(
        matches!(
            model.probe_block_chain_exactness(11, BATCHED),
            BlockChainExactness::Diverges { .. }
        ),
        "the perturbed projection must show in the logits"
    );
    assert!(model.mtp_exactness_allows(11), "the chain still serves MTP");
    assert_eq!(model.mtp_verify_mode(11), CHAIN);

    let prompt = [1, 2, 3];
    let block = [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14];
    let ids = |tokens: &[i32]| mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32]);
    mlxcel_core::generate::LanguageModel::reset_runtime_state(&model);
    model
        .forward_prefill_with_hidden_for_sequence(&prompt, None, PrefillChunk::process_default())
        .unwrap();
    let out = model
        .forward_speculative_for_sequence(&block, None)
        .unwrap();

    let mut chain = super::NemotronHModel::make_caches(&model);
    let _ = model.last_logits_with_caches(&ids(&prompt), &mut chain, prompt.len() - 1);
    for (row, token) in block.iter().enumerate() {
        let expected = model.forward_with_caches(&ids(&[*token]), &mut chain);
        let got = mlxcel_core::slice(&out.logits, &[0, row as i32, 0], &[1, row as i32 + 1, 16]);
        assert_eq!(
            raw_bytes(&got),
            raw_bytes(&expected),
            "verify row {row} is the chain's"
        );
    }
}
