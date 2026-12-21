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

//! Query-row attention for Gemma 4 MTP verify on the row-wise geometries.
//!
//! The row-wise attention itself is shared with Muse Glimmer and lives in
//! [`crate::models::speculative_verify_attention`].
pub(super) use crate::models::speculative_verify_attention::attend_verify_rows;
#[cfg(test)]
pub(super) use crate::models::speculative_verify_attention::{attend_query_rows, attend_ring_rows};
use mlxcel_core::{MlxArray, UniquePtr, layers::RMSNorm, utils::slice_axis};

/// Masked sibling/padding slots change the physical reduction width. This
/// correction establishes chain parity only for a single chronological row.
pub(super) fn linear_verify_layout(
    batch: i32,
    tree_positions: Option<&[i32]>,
    padded_or_divergent: bool,
) -> bool {
    batch == 1
        && !padded_or_divergent
        && tree_positions.is_none_or(|positions| {
            positions
                .iter()
                .enumerate()
                .all(|(index, position)| *position == index as i32)
        })
}

impl super::Attention {
    /// Project one head branch (Q or K) of a verify block row by row, each
    /// row through exactly the call classic decode makes for that token.
    ///
    /// On CUDA, MLX rotates a `B = 1, L = 1` row-contiguous input with its
    /// `rope_single` kernel and anything wider with the general `rope` kernel,
    /// and the two disagree in the last float bit (measured on GB10, #2160).
    /// After bf16 rounding that flips a few query or key elements per layer,
    /// which is enough to break verify-vs-chain byte identity. Rotating each
    /// row at `offset + row` as its own `L = 1` call reproduces decode's
    /// kernel choice; norm and projection are row-wise already.
    pub(super) fn head_rows_like_decode(
        &self,
        raw: &MlxArray,
        norm: &RMSNorm,
        heads: i32,
        offset: i32,
    ) -> UniquePtr<MlxArray> {
        let width = mlxcel_core::array_shape(raw)[1];
        let rows: Vec<UniquePtr<MlxArray>> = (0..width)
            .map(|row| {
                let raw_row = slice_axis(raw, 1, row, row + 1);
                self.head_branch(&raw_row, norm, heads, offset + row)
            })
            .collect();
        let rows: Vec<&MlxArray> = rows
            .iter()
            .map(|row| row.as_ref().expect("head branch result is non-null"))
            .collect();
        mlxcel_core::concatenate_many(&rows, 2)
    }

    /// The uniform `reshape -> norm -> transpose -> RoPE` chain, `[B, L, H*D]`
    /// in and `[B, H, L, D]` out: the compiled proportional chain on
    /// full-attention layers, the op-at-a-time chain otherwise.
    pub(super) fn head_branch(
        &self,
        raw: &MlxArray,
        norm: &RMSNorm,
        heads: i32,
        offset: i32,
    ) -> UniquePtr<MlxArray> {
        if let Some(ref freqs) = self.proportional_rope_freqs {
            let rotated_dims = 2
                * ((self.proportional_partial_rotary_factor as f64 * self.head_dim as f64 / 2.0)
                    .floor() as i32)
                    .max(0);
            return mlxcel_core::compiled_q_path_proportional(
                raw,
                &norm.weight,
                freqs,
                norm.eps,
                heads,
                self.head_dim,
                rotated_dims,
                offset,
            );
        }
        let shape = mlxcel_core::array_shape(raw);
        let heads_in = mlxcel_core::reshape(raw, &[shape[0], shape[1], heads, self.head_dim]);
        let normed = norm.forward(&heads_in);
        let transposed = mlxcel_core::transpose_axes(&normed, &[0, 2, 1, 3]);
        self.apply_rope(&transposed, offset)
    }
}

#[cfg(test)]
#[path = "gemma4_attention_tests.rs"]
mod tests;
