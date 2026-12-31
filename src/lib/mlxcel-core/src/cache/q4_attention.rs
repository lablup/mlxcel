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

//! Attention that reads [`KVCacheMode::Q4`] rows in place (issue #4134).
//!
//! The fetch path dequantizes the whole live window into a dense K and V per
//! layer. Under MLX's lazy, pipelined decode those windows of every layer of
//! two steps are in flight together, which at 128k tokens on Muse Glimmer 1.0
//! is 3.3 GB of transients against 1.2 GB the 4-bit rows save. A decode step,
//! or a short verify block, instead computes
//!
//! ```text
//! scores = (q * scale) @ dequant(K)^T     quantized_matmul, transpose = true
//! probs  = softmax(scores + causal mask)  f32
//! out    = probs @ dequant(V)             quantized_matmul, transpose = false
//! ```
//!
//! straight from the packed rows, as mlx-lm's quantized attention does, so no
//! dense window exists; the transient is the `[Hq * L, S]` score matrix.
//!
//! Every query row is its own one-row product against its KV head's rows
//! (batch `[B, Hkv, n_rep * L]`, the packed rows broadcast over the inner
//! axis). That keeps MLX on its vector kernels: a 16-row non-transposed
//! product over a 128k-row V takes 5.2 ms per layer on an M3 Ultra, the
//! batched one-row form 0.46 ms. It also makes each row's arithmetic
//! independent of how many rows the step carries, so a verify block and the
//! same tokens decoded one at a time produce the same values, which the
//! DFlash exactness probe requires. That holds as long as the backend runs a
//! one-row product on one kernel at every batch size: Metal does, and CUDA
//! keeps the f32 score product on `qmv` from eight batch entries on (#4394,
//! where it used to switch to `qmm_naive` and move the last bits) and the
//! non-transposed value product on `qmm_naive` at every size.
//!
//! The scores span the whole step-grown buffer, not only the live window:
//! slicing the packed rows would make MLX copy them, and every slot past a
//! row's own position is masked to `-inf`. Prefill chunks (more than
//! [`Q4_ATTENTION_MAX_QUERY`] rows) and masked steps keep the
//! dequantize-and-SDPA route, where the window is small next to the chunk's
//! own work.

use cxx::UniquePtr;

use super::{KVCache, KVCacheMode, Q4_KV_BITS, Q4_KV_GROUP_SIZE};
use crate::dtype;
use crate::ffi::{self, MlxArray};

/// Largest query block (rows per sequence) the in-place Q4 attention serves:
/// decode and the DFlash verify widths. A longer block is a prefill chunk,
/// whose `[Hq * L, S]` f32 score matrix would outgrow the dense window.
pub const Q4_ATTENTION_MAX_QUERY: i32 = 16;

const AFFINE: &str = "affine";

/// The affine scales and biases of a Q4 sidecar `[B, H, S, 2 * G]`, each
/// `[B, H, 1, S, G]` (broadcast over the query rows), in `dtype`.
fn split_sidecar(sidecar: &MlxArray, dtype: i32) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
    let (scales, biases) = super::q4_kv::affine_params(sidecar, dtype);
    (ffi::expand_dims(&scales, 2), ffi::expand_dims(&biases, 2))
}

/// `x @ dequant(w)^T` (`transpose`) or `x @ dequant(w)` over Q4 rows.
fn q4_matmul(
    x: &MlxArray,
    packed: &MlxArray,
    scales: &MlxArray,
    biases: &MlxArray,
    transpose: bool,
) -> UniquePtr<MlxArray> {
    // SAFETY: `biases` is a live array for the duration of the call; the
    // bridge reads it and does not keep the pointer.
    unsafe {
        ffi::quantized_matmul(
            x,
            packed,
            scales,
            biases as *const MlxArray,
            transpose,
            Q4_KV_GROUP_SIZE,
            Q4_KV_BITS,
            AFFINE,
        )
    }
}

/// Additive causal mask `[L, 1, cap]`: query row `i` (buffer slot
/// `first + i`) sees slots `0..=first + i`.
fn causal_slot_mask(first: i32, l: i32, cap: i32) -> UniquePtr<MlxArray> {
    let cols = ffi::reshape(&ffi::arange_i32(0, cap, 1), &[1, 1, cap]);
    let last = ffi::reshape(&ffi::arange_i32(first, first + l, 1), &[l, 1, 1]);
    let visible = ffi::less_equal(&cols, &last);
    let zero = ffi::full_f32(&[1], 0.0, dtype::FLOAT32);
    let hidden = ffi::full_f32(&[1], f32::NEG_INFINITY, dtype::FLOAT32);
    ffi::where_cond(&visible, &zero, &hidden)
}

impl KVCache {
    /// Whether [`Self::update_and_q4_attention`] serves an unmasked step of
    /// `q_len` query rows on this cache: a dense Q4 cache and a decode step or
    /// a short verify block.
    #[must_use]
    pub fn q4_attention_available(&self, q_len: i32) -> bool {
        self.mode == KVCacheMode::Q4
            && self.paged_backing.is_none()
            && (1..=Q4_ATTENTION_MAX_QUERY).contains(&q_len)
    }

    /// Append the step's K/V and attend over the packed rows in place.
    ///
    /// `q` is `[B, Hq, L, D]` and `new_keys` / `new_values` are
    /// `[B, Hkv, L, D]` with RoPE and Q/K norm applied; the step is causal
    /// within itself (row `i` sees the cache plus rows `0..=i`). Returns
    /// `[B, Hq, L, D]` in `q`'s dtype. Callers check
    /// [`Self::q4_attention_available`] first.
    ///
    /// Used by: `KVCache::attend` and Muse Glimmer's global layers
    /// (`MuseLayerCache::in_place_kv`).
    pub fn update_and_q4_attention(
        &mut self,
        q: &MlxArray,
        new_keys: UniquePtr<MlxArray>,
        new_values: UniquePtr<MlxArray>,
        scale: f32,
    ) -> UniquePtr<MlxArray> {
        let qs = ffi::array_shape(q);
        let (b, hq, l, d) = (qs[0], qs[1], qs[2], qs[3]);
        let hkv = ffi::array_shape(&new_keys)[1];
        let out_dtype = ffi::array_dtype(q);
        self.update(new_keys, new_values);

        let first = self.buffer_idx() - l;
        let (Some(keys), Some(values), Some(k_side), Some(v_side)) = (
            self.keys.as_ref(),
            self.values.as_ref(),
            self.key_scales.as_ref(),
            self.val_scales.as_ref(),
        ) else {
            panic!("Q4 cache holds no rows after an append");
        };
        let cap = ffi::array_shape(keys)[2];
        let n_rep = hq / hkv;
        let rows = n_rep * l;

        // [B, Hq, L, D] -> [B, Hkv, n_rep * L, 1, D]: query head h reads KV
        // head h / n_rep, and every (head, position) row is a one-row product.
        let q32 = crate::multiply_scalar(&ffi::astype(q, dtype::FLOAT32), scale);
        let q32 = ffi::reshape(&q32, &[b, hkv, rows, 1, d]);
        let keys = ffi::expand_dims(keys, 2);
        let (k_scales, k_biases) = split_sidecar(k_side, dtype::FLOAT32);
        let scores = q4_matmul(&q32, &keys, &k_scales, &k_biases, true);
        // [B, Hkv, n_rep, L, 1, cap] + [L, 1, cap]
        let scores = ffi::reshape(&scores, &[b, hkv, n_rep, l, 1, cap]);
        let scores = ffi::add(&scores, &causal_slot_mask(first, l, cap));
        let probs = ffi::softmax_precise(&scores, -1);
        let probs = ffi::reshape(&probs, &[b, hkv, rows, 1, cap]);
        let values = ffi::expand_dims(values, 2);
        let (v_scales, v_biases) = split_sidecar(v_side, dtype::FLOAT32);
        let out = q4_matmul(&probs, &values, &v_scales, &v_biases, false);
        let out = ffi::reshape(&out, &[b, hq, l, d]);
        if out_dtype == dtype::FLOAT32 {
            out
        } else {
            ffi::astype(&out, out_dtype)
        }
    }
}
