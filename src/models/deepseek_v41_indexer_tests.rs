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

use super::{SharedReads, select_candidate_blocks, shared_reads};
use crate::models::deepseek_v41::ModelArgs;
use mlxcel_core::utils::array_to_vec_f32;

fn published_args() -> ModelArgs {
    ModelArgs {
        // The reference's `__post_init__` default, truncated to 40 layers.
        compress_ratios: [vec![0, 0], vec![2; 18], vec![1; 20]].concat(),
        num_hidden_layers: 40,
        kv_source_layer_ids: vec![2, 8, 14, 20],
        index_source_layer_ids: vec![2, 8, 14, 20, 24, 28, 32, 36],
        candidate_source_layer_id: 20,
        candidate_topk_blocks: 2048,
        ..ModelArgs::default()
    }
}

fn mask_values(mask: &mlxcel_core::MlxArray) -> Vec<f32> {
    array_to_vec_f32(&mlxcel_core::astype(mask, mlxcel_core::dtype::FLOAT32))
}

#[test]
fn shared_reads_resolve_the_published_layer_lists() {
    let args = published_args();
    let empty = SharedReads::default();

    assert_eq!(shared_reads(&args, 0), empty);
    assert_eq!(shared_reads(&args, 1), empty);
    assert_eq!(shared_reads(&args, 40), empty);

    // First KV and index source.
    assert_eq!(
        shared_reads(&args, 2),
        SharedReads {
            compress_kv: Some(2),
            index_k: Some(2),
            candidates: None,
            topk_idx: None,
        }
    );

    // A non-index layer reads the latest KV source and the latest top-k.
    assert_eq!(
        shared_reads(&args, 7),
        SharedReads {
            compress_kv: Some(2),
            index_k: None,
            candidates: None,
            topk_idx: Some(2),
        }
    );

    // The candidate source reads its own keys and emits the block mask.
    assert_eq!(
        shared_reads(&args, 20),
        SharedReads {
            compress_kv: Some(20),
            index_k: Some(20),
            candidates: None,
            topk_idx: None,
        }
    );

    // A later index layer reads the candidate source's block mask.
    assert_eq!(
        shared_reads(&args, 24),
        SharedReads {
            compress_kv: Some(20),
            index_k: Some(20),
            candidates: Some(20),
            topk_idx: None,
        }
    );

    // The last index source is 36; layer 37 is not an index source and reads
    // its top-k.
    assert_eq!(
        shared_reads(&args, 37),
        SharedReads {
            compress_kv: Some(20),
            index_k: None,
            candidates: None,
            topk_idx: Some(36),
        }
    );
}

#[test]
fn candidate_selection_always_keeps_the_newest_block() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // 4 blocks of 8. Block 3 (the newest) carries the lowest score, so only
    // the unconditional keep can select it.
    let mut scores = Vec::new();
    for block in 0..4 {
        let value = match block {
            0 => 10.0,
            1 => 5.0,
            2 => 1.0,
            _ => f32::NEG_INFINITY,
        };
        scores.extend(std::iter::repeat_n(value, 8));
    }
    let scores = mlxcel_core::from_slice_f32(&scores, &[1, 1, 32]);
    let lens = mlxcel_core::from_slice_i32(&[32], &[1]);
    let mask = select_candidate_blocks(&scores, &lens, 8, 1);
    let got = mask_values(&mask);
    assert_eq!(got.len(), 32);
    for (index, value) in got.iter().enumerate() {
        let expected = if index >= 24 { 1.0 } else { 0.0 };
        assert_eq!(*value, expected, "index {index}: {got:?}");
    }
}

#[test]
fn candidate_selection_takes_the_highest_scoring_other_blocks() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut scores = Vec::new();
    for (block, value) in [1.0_f32, 10.0, 5.0, f32::NEG_INFINITY].iter().enumerate() {
        let _ = block;
        scores.extend(std::iter::repeat_n(*value, 8));
    }
    let scores = mlxcel_core::from_slice_f32(&scores, &[1, 1, 32]);
    let lens = mlxcel_core::from_slice_i32(&[32], &[1]);
    let mask = select_candidate_blocks(&scores, &lens, 8, 2);
    let got = mask_values(&mask);
    // Newest block 3 plus the highest-scoring block 1.
    for index in 0..32 {
        let expected = if (8..16).contains(&index) || index >= 24 {
            1.0
        } else {
            0.0
        };
        assert_eq!(got[index], expected, "index {index}: {got:?}");
    }
}

#[test]
fn candidate_selection_newest_is_the_last_visible_block() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // 20 visible entries -> newest block is block 2 (entries 16..23).
    let mut scores = Vec::new();
    for (block, value) in [10.0_f32, 5.0, f32::NEG_INFINITY, f32::NEG_INFINITY]
        .iter()
        .enumerate()
    {
        let _ = block;
        scores.extend(std::iter::repeat_n(*value, 8));
    }
    let scores = mlxcel_core::from_slice_f32(&scores, &[1, 1, 32]);
    let lens = mlxcel_core::from_slice_i32(&[20], &[1]);
    let mask = select_candidate_blocks(&scores, &lens, 8, 1);
    let got = mask_values(&mask);
    for index in 0..32 {
        let expected = if (16..24).contains(&index) { 1.0 } else { 0.0 };
        assert_eq!(got[index], expected, "index {index}: {got:?}");
    }
}

#[test]
fn candidate_selection_pads_a_partial_final_block() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let scores = mlxcel_core::full_f32(&[1, 1, 9], 1.0, mlxcel_core::dtype::FLOAT32);
    let lens = mlxcel_core::from_slice_i32(&[9], &[1]);
    let mask = select_candidate_blocks(&scores, &lens, 8, 1);
    assert_eq!(mask_values(&mask), [0., 0., 0., 0., 0., 0., 0., 0., 1.]);
}
