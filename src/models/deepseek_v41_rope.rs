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

//! DeepSeek-V4.1 interleaved (traditional) RoPE.
//!
//! Unlike V4's proportional RoPE, which rotates the whole head through an
//! inf-padded table, V4.1 rotates only the **trailing** `qk_rope_head_dim`
//! lanes of the head and concatenates the untouched leading lanes back. The
//! frequency table is the same YaRN-corrected divisor table V4 computes
//! (`deepseek_v4::rope::v4_rope_base_freqs`), applied here with
//!
//! * `offset = positions`, `scale = 1` for token positions, and
//! * `offset = first_group`, `scale = ratio` for compressed rows, so pooled
//!   group `j` lands on the angle of absolute position `(first + j) * ratio`.
//!
//! The attention output is rotated inversely before the grouped output
//! projection. Window-only layers (`compress_ratio == 0`) use `rope_theta`
//! with no YaRN block; compressing layers use `compress_rope_theta` with the
//! checkpoint's `rope_scaling`.

use mlxcel_core::{MlxArray, UniquePtr};

use crate::models::deepseek_v4::RopeScalingV4;
use crate::models::deepseek_v4::rope::v4_rope_base_freqs;

pub(crate) struct V41Rope {
    /// Rotated trailing lane count.
    dims: i32,
    /// Divisor table (`pos / freqs` is the rotation angle).
    freqs: UniquePtr<MlxArray>,
    /// Negated table for the inverse rotation.
    inverse_freqs: UniquePtr<MlxArray>,
}

impl V41Rope {
    pub(crate) fn new(
        dims: usize,
        base: f32,
        scaling: Option<&RopeScalingV4>,
    ) -> Result<Self, String> {
        let dims_i32 = i32::try_from(dims).map_err(|_| "rope dims overflow".to_string())?;
        let base_freqs = v4_rope_base_freqs(dims_i32, base, scaling)?;
        let negated: Vec<f32> = base_freqs.iter().map(|f| -f).collect();
        Ok(Self {
            dims: dims_i32,
            freqs: mlxcel_core::from_slice_f32(&base_freqs, &[base_freqs.len() as i32]),
            inverse_freqs: mlxcel_core::from_slice_f32(&negated, &[negated.len() as i32]),
        })
    }

    /// Rotate the trailing `dims` lanes of `x` (`[..., L, head_dim]`) at
    /// `offset`, scaled by `scale`.
    ///
    /// MLX's fast RoPE rotates along the second-to-last axis, which it treats
    /// as the sequence axis. A query or attention-output tensor is
    /// `[B, L, H, D]`, so `L` is not that axis; the reference `_apply_rope`
    /// transposes to `[B, H, L, D]` before rotating and back after, and this
    /// must do the same or every position rotates along the head axis. The KV,
    /// latent and index-key tensors are `[B, T, D]` and rotate along `T`
    /// directly. The rotated lanes are cast to f32 for the rotation and back,
    /// as the reference does.
    pub(crate) fn apply(
        &self,
        x: &MlxArray,
        offset: i32,
        scale: f32,
        inverse: bool,
    ) -> UniquePtr<MlxArray> {
        if self.dims == 0 {
            return mlxcel_core::copy(x);
        }
        let rank = mlxcel_core::array_shape(x).len();
        let transposed = if rank == 4 {
            Some(mlxcel_core::transpose_axes(x, &[0, 2, 1, 3]))
        } else {
            None
        };
        let input: &MlxArray = match &transposed {
            Some(t) => t,
            None => x,
        };
        let x_dtype = mlxcel_core::array_dtype(input);
        let freqs = if inverse {
            &self.inverse_freqs
        } else {
            &self.freqs
        };
        let head_dim = *mlxcel_core::array_shape(input)
            .last()
            .expect("V41Rope input must have a last axis");
        let out = if head_dim == self.dims {
            let rotary = mlxcel_core::astype(input, mlxcel_core::dtype::FLOAT32);
            let rotary =
                mlxcel_core::fast_rope_with_freqs(&rotary, self.dims, true, scale, offset, freqs);
            mlxcel_core::astype(&rotary, x_dtype)
        } else {
            let split = head_dim - self.dims;
            let head = mlxcel_core::utils::slice_axis(input, -1, 0, split);
            let tail = mlxcel_core::utils::slice_axis(input, -1, split, head_dim);
            let tail = mlxcel_core::astype(&tail, mlxcel_core::dtype::FLOAT32);
            let tail =
                mlxcel_core::fast_rope_with_freqs(&tail, self.dims, true, scale, offset, freqs);
            let tail = mlxcel_core::astype(&tail, x_dtype);
            mlxcel_core::concatenate(&head, &tail, -1)
        };
        match transposed {
            Some(_) => mlxcel_core::transpose_axes(&out, &[0, 2, 1, 3]),
            None => out,
        }
    }
}

#[cfg(test)]
#[path = "deepseek_v41_rope_tests.rs"]
mod deepseek_v41_rope_tests;
