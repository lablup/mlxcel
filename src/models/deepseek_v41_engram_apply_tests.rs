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

use super::{Engram, EngramTable};
use mlxcel_core::layers::{Embedding, Linear, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::utils::array_to_vec_f32;

fn deterministic(count: usize, scale: f32, offset: f32) -> Vec<f32> {
    (0..count)
        .map(|i| offset + scale * ((i % 7) as f32 - 3.0))
        .collect()
}

fn test_engram() -> Engram {
    let rows = 8;
    let head_dim = 8;
    let table = mlxcel_core::from_slice_f32(
        &deterministic(rows * head_dim, 0.25, 1.0),
        &[rows as i32, head_dim as i32],
    );
    let dim = 4;
    let hc_mult = 2;
    let n_cols = 4;
    let out = hc_mult * dim + dim;
    let wkv = mlxcel_core::from_slice_f32(
        &deterministic(out * n_cols * head_dim, 0.1, 0.0),
        &[out as i32, (n_cols * head_dim) as i32],
    );
    let q_weight = mlxcel_core::from_slice_f32(&[1.0; 8], &[hc_mult as i32, dim as i32]);
    let k_weight = mlxcel_core::from_slice_f32(&[1.0; 8], &[hc_mult as i32, dim as i32]);
    Engram {
        layer_hash_index: 0,
        dim: dim as i32,
        hc_mult: hc_mult as i32,
        head_dim: head_dim as i32,
        eps: 1e-6,
        table: EngramTable::Resident(UnifiedEmbedding::Regular(Embedding::new(table))),
        wkv: UnifiedLinear::Regular(Linear::new(wkv, None)),
        q_weight,
        k_weight,
    }
}

fn tokens(values: &[f32], shape: &[i32]) -> mlxcel_core::UniquePtr<mlxcel_core::MlxArray> {
    mlxcel_core::from_slice_f32(values, shape)
}

#[test]
fn disabling_engram_leaves_the_stream_untouched() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let engram = test_engram();
    let x = tokens(&deterministic(16, 0.5, 2.0), &[1, 2, 2, 4]);
    let hash = mlxcel_core::from_slice_i64(&[0, 1, 2, 3, 4, 5, 6, 7], &[1, 2, 4]);
    let off = engram.forward_with_enabled(&x, &hash, None, false);
    assert_eq!(array_to_vec_f32(&off), array_to_vec_f32(&x));
}

#[test]
fn enabling_engram_changes_the_residual_at_decided_positions() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let engram = test_engram();
    let x = tokens(&deterministic(16, 0.5, 2.0), &[1, 2, 2, 4]);
    let hash = mlxcel_core::from_slice_i64(&[0, 1, 2, 3, 4, 5, 6, 7], &[1, 2, 4]);
    let on = array_to_vec_f32(&engram.forward(&x, &hash, None));
    let off = array_to_vec_f32(&engram.forward_with_enabled(&x, &hash, None, false));
    assert_eq!(on.len(), off.len());

    // Both positions `[B, L]` differ: 2 copies * 4 dims per position.
    for position in 0..2 {
        let start = position * 2 * 4;
        let end = start + 2 * 4;
        assert!(
            on[start..end] != off[start..end],
            "position {position} did not change"
        );
    }
}

#[test]
fn a_false_token_mask_shuts_the_gate() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let engram = test_engram();
    let x = tokens(&deterministic(16, 0.5, 2.0), &[1, 2, 2, 4]);
    let hash = mlxcel_core::from_slice_i64(&[0, 1, 2, 3, 4, 5, 6, 7], &[1, 2, 4]);
    let mask = mlxcel_core::from_slice_i32(&[1, 0], &[1, 2]);
    let mask = mlxcel_core::astype(&mask, mlxcel_core::dtype::BOOL);
    let masked = array_to_vec_f32(&engram.forward(&x, &hash, Some(&mask)));
    let original = array_to_vec_f32(&x);
    // Position 1 is masked: its 8 values pass through unchanged.
    assert_eq!(masked[8..16], original[8..16]);
    assert!(masked[0..8] != original[0..8]);
}
