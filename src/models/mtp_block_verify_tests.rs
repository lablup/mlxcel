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

//! Tests for [`super`] (the shared batched MTP verify pieces).

use super::*;

#[test]
fn widths_keep_narrower_proofs_after_a_wider_decline() {
    let widths = BlockVerifyWidths::default();
    assert_eq!(widths.verdict(1), BlockWidthVerdict::Declined);
    assert_eq!(widths.verdict(2), BlockWidthVerdict::Unknown);
    widths.prove(4, BlockVerifyPlan::BATCHED);
    widths.decline(8);
    assert_eq!(widths.plan(), Some(BlockVerifyPlan::BATCHED));
    assert_eq!(widths.verdict(3), BlockWidthVerdict::Proven);
    assert_eq!(widths.verdict(4), BlockWidthVerdict::Proven);
    assert_eq!(widths.verdict(6), BlockWidthVerdict::Unknown);
    assert_eq!(widths.verdict(8), BlockWidthVerdict::Declined);
    assert_eq!(widths.verdict(9), BlockWidthVerdict::Declined);
    // A decline at or below a proven width cannot unprove it.
    widths.decline(3);
    assert_eq!(widths.verdict(3), BlockWidthVerdict::Proven);
    // A narrower plan proven later is what every proven width runs.
    widths.prove(5, BlockVerifyPlan::ROW_PROJECTIONS);
    assert_eq!(widths.plan(), Some(BlockVerifyPlan::ROW_PROJECTIONS));
    assert_eq!(widths.verdict(5), BlockWidthVerdict::Proven);
}

#[test]
fn row_groups_reassemble_the_block() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let block = mlxcel_core::from_slice_f32(&[1.0, 2.0, 3.0, 4.0, 5.0], &[1, 5, 1]);
    for group in [1, 2, 5, 9] {
        let out = by_row_groups(&block, 1, group, |part, _| mlxcel_core::copy(part));
        assert_eq!(
            mlxcel_core::utils::array_to_vec_f32(&out),
            vec![1.0, 2.0, 3.0, 4.0, 5.0],
            "group {group}"
        );
    }
    let batched = block_or_rows(true, &block, 1, |part, _| mlxcel_core::copy(part));
    assert_eq!(mlxcel_core::array_shape(&batched), vec![1, 5, 1]);
}

#[test]
fn the_ladder_runs_from_most_to_least_batched() {
    let plans = candidate_plans();
    assert_eq!(
        plans,
        vec![
            BlockVerifyPlan::BATCHED,
            BlockVerifyPlan::ROW_ROUTER,
            BlockVerifyPlan::ROW_ROPE,
            BlockVerifyPlan::ROW_PROJECTIONS,
        ]
    );
    // Each rung batches a subset of the one above it.
    for pair in plans.windows(2) {
        assert_eq!(pair[0].intersect(pair[1]), pair[1]);
    }
    // The rung for a family with RoPE keeps the projections and the head
    // over the block.
    let row_rope = BlockVerifyPlan::ROW_ROPE;
    assert!(row_rope.projections && row_rope.head && row_rope.norms && row_rope.mlp);
    assert!(!row_rope.rope && !row_rope.router);
}
