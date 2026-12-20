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

//! Affine 4-bit K/V rows in a [`KVCache`] under [`KVCacheMode::Q4`]
//! (issue #4134).
//!
//! Each new row of K and of V is quantized on append with the MLX affine codec
//! (`mx.quantize`, 4 bits, groups of [`Q4_KV_GROUP_SIZE`]) and the live window
//! is dequantized on fetch, so the attention kernels read the activation dtype
//! exactly as under `Fp16`. Decode steps and short verify blocks skip the
//! fetch and attend over the packed rows in place (`cache/q4_attention.rs`). This is the layout `muse-inference` stores Muse
//! Glimmer's global layers in on Metal (`q4_gs32_zpf16`): one FP16 scale and
//! one FP16 zero point (MLX's `bias`) per group of 32 coordinates.
//!
//! The four per-token buffers reuse the slots a per-head `Int8` cache already
//! has, with each scale slot holding the group scales and biases side by side,
//! so `trim`, `trim_front`, `gather_positions`, detach/adopt and the prompt
//! cache move them with the rows without Q4-specific code (the same reuse the
//! quantized MLA latent makes, `cache/latent_quant.rs`):
//!
//! | slot         | holds                        | shape                    | dtype  |
//! |--------------|------------------------------|--------------------------|--------|
//! | `keys`       | packed K                     | `[B, H, L, D / 8]`       | uint32 |
//! | `values`     | packed V                     | `[B, H, L, D / 8]`       | uint32 |
//! | `key_scales` | K scales, then K biases      | `[B, H, L, 2 * D / 32]`  | fp16   |
//! | `val_scales` | V scales, then V biases      | `[B, H, L, 2 * D / 32]`  | fp16   |
//!
//! At head dim 128 a token costs 64 + 16 bytes per head for each of K and V,
//! 31% of the 256 FP16 bytes.
//!
//! Used by: [`KVCache::update`] and [`KVCache::update_and_fetch`] when
//! `mode == KVCacheMode::Q4`.

use cxx::UniquePtr;

use super::{KVCache, KVCacheMode, direct_prefill_cache_store_enabled};
use crate::concatenate;
use crate::dtype;
use crate::ffi::{self, MlxArray};

/// Coordinates per affine group of a [`KVCacheMode::Q4`] row.
pub const Q4_KV_GROUP_SIZE: i32 = 32;

/// Bits per coordinate of a [`KVCacheMode::Q4`] row.
pub const Q4_KV_BITS: i32 = 4;

/// Coordinates one packed `uint32` word holds.
const Q4_VALUES_PER_WORD: i32 = 32 / Q4_KV_BITS;

const AFFINE: &str = "affine";

/// Whether a head dim can be stored under [`KVCacheMode::Q4`]: a positive
/// multiple of the group size.
///
/// Used by: the families that opt into Q4 (Muse Glimmer), to keep a layer with
/// another head dim at FP16 rather than panic on its first append.
#[must_use]
pub const fn q4_supports_head_dim(head_dim: i32) -> bool {
    head_dim > 0 && head_dim % Q4_KV_GROUP_SIZE == 0
}

/// Sidecar width of a Q4 row whose packed width is `packed_width`: one scale
/// and one bias per group.
#[must_use]
pub const fn q4_sidecar_width(packed_width: i32) -> i32 {
    2 * (packed_width * Q4_VALUES_PER_WORD / Q4_KV_GROUP_SIZE)
}

/// Quantize rows `[B, H, T, D]` into the packed rows `[B, H, T, D / 8]` and
/// the sidecar `[B, H, T, 2 * D / 32]` (scales, then biases).
///
/// The codec runs in f32, so a group's range is not rounded before its scale
/// is derived; the scale and bias are then stored FP16. An all-constant group
/// gets a zero scale and reads back as its bias.
///
/// # Panics
///
/// When `D` is not a positive multiple of [`Q4_KV_GROUP_SIZE`]. Callers
/// choose `Q4` only for such layers ([`q4_supports_head_dim`]).
pub(crate) fn quantize_q4_rows(x: &MlxArray) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
    let shape = ffi::array_shape(x);
    assert!(
        shape.len() == 4 && q4_supports_head_dim(shape[3]),
        "Q4 KV rows need shape [B, H, T, D] with D a multiple of {Q4_KV_GROUP_SIZE}, got {shape:?}"
    );
    let (b, h, t, d) = (shape[0], shape[1], shape[2], shape[3]);
    let flat = ffi::reshape(&ffi::astype(x, dtype::FLOAT32), &[b * h * t, d]);
    let q = ffi::quantize_weights(&flat, Q4_KV_GROUP_SIZE, Q4_KV_BITS);
    let unflatten = |a: UniquePtr<MlxArray>| ffi::reshape(&a, &[b, h, t, -1]);
    let packed = unflatten(ffi::quantized_weights_w(&q));
    let scales = ffi::astype(&ffi::quantized_weights_scales(&q), dtype::FLOAT16);
    let biases = ffi::astype(&ffi::quantized_weights_biases(&q), dtype::FLOAT16);
    let sidecar = unflatten(concatenate(&scales, &biases, 1));
    (packed, sidecar)
}

/// Dequantize packed rows `[B, H, S, D / 8]` with their sidecar
/// `[B, H, S, 2 * D / 32]` back to `[B, H, S, D]` in `out_dtype`.
///
/// MLX's dequantize computes in, and returns, the scales' dtype. The small
/// sidecar is cast to `out_dtype` first, so the window is produced in the
/// attention dtype directly instead of as an FP16 copy cast afterwards: that
/// second full-window buffer per layer is what the cast would cost.
pub(crate) fn dequantize_q4_rows(
    packed: &MlxArray,
    sidecar: &MlxArray,
    out_dtype: i32,
) -> UniquePtr<MlxArray> {
    let s = ffi::array_shape(packed);
    let rows = s[0] * s[1] * s[2];
    let groups = q4_sidecar_width(s[3]) / 2;
    let mut side = ffi::reshape(sidecar, &[rows, 2 * groups]);
    if ffi::array_dtype(&side) != out_dtype {
        side = ffi::astype(&side, out_dtype);
    }
    let scales = ffi::contiguous(&ffi::slice(&side, &[0, 0], &[rows, groups]), false);
    let biases = ffi::contiguous(&ffi::slice(&side, &[0, groups], &[rows, 2 * groups]), false);
    let flat = ffi::reshape(packed, &[rows, s[3]]);
    // SAFETY: `biases` is a live array for the duration of the call; the
    // bridge reads it and does not keep the pointer.
    let dense = unsafe {
        ffi::dequantize(
            &flat,
            &scales,
            &*biases as *const MlxArray,
            Q4_KV_GROUP_SIZE,
            Q4_KV_BITS,
            AFFINE,
        )
    };
    ffi::reshape(&dense, &[s[0], s[1], s[2], -1])
}

impl KVCache {
    /// `Q4` append: quantize the new rows and write them, with their sidecars,
    /// into the step-grown buffers at the next buffer slot.
    ///
    /// Used by: [`KVCache::update`] dispatch when `mode == KVCacheMode::Q4`.
    pub(super) fn update_q4(
        &mut self,
        new_keys: UniquePtr<MlxArray>,
        new_values: UniquePtr<MlxArray>,
    ) {
        let (k_rows, k_side) = quantize_q4_rows(&new_keys);
        let (v_rows, v_side) = quantize_q4_rows(&new_values);
        self.append_quantized_rows([k_rows, v_rows, k_side, v_side]);
    }

    /// The live window `[0, live_len)` dequantized to `out_dtype`.
    ///
    /// The whole step-grown buffer is dequantized and the result is sliced to
    /// the live window. Slicing the packed rows first would hand MLX a strided
    /// view that the flattening reshape has to copy; the buffer itself is
    /// contiguous, and the at most `step - 1` spare slots it adds are cheaper
    /// than that copy. The spare and logically trimmed slots dequantize to
    /// values no reader sees.
    ///
    /// Used by: [`KVCache::update_and_fetch`] when `mode == KVCacheMode::Q4`.
    pub(super) fn q4_window(
        &self,
        live_len: i32,
        out_dtype: i32,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        let window = |rows: &Option<UniquePtr<MlxArray>>,
                      side: &Option<UniquePtr<MlxArray>>,
                      name: &str|
         -> UniquePtr<MlxArray> {
            let (Some(rows), Some(side)) = (rows.as_ref(), side.as_ref()) else {
                panic!("Q4 cache has no {name} after an append");
            };
            let dense = dequantize_q4_rows(rows, side, out_dtype);
            let s = ffi::array_shape(&dense);
            if s[2] == live_len {
                dense
            } else {
                ffi::slice(&dense, &[0, 0, 0, 0], &[s[0], s[1], live_len, s[3]])
            }
        };
        (
            window(&self.keys, &self.key_scales, "keys"),
            window(&self.values, &self.val_scales, "values"),
        )
    }

    /// Write `[keys, values, key_scales, val_scales]` rows at buffer slot
    /// `buffer_idx()`, growing all four buffers by whole `step`s when the write
    /// does not fit. Each buffer keeps the dtype and last-axis width of the
    /// rows it receives.
    ///
    /// Operates in buffer-slot coordinates and advances the monotonic
    /// `offset`, like `update_int8`, so a `trim_front` live window stays
    /// RoPE-correct and a logical `trim` leaves stale slots the next write
    /// overwrites.
    fn append_quantized_rows(&mut self, rows: [UniquePtr<MlxArray>; 4]) {
        let new_seq_len = ffi::array_shape(&rows[0])[2];
        let prev = self.buffer_idx();

        if prev == 0 && self.keys.is_none() && direct_prefill_cache_store_enabled() {
            let [k, v, ks, vs] = rows;
            self.keys = Some(ffi::contiguous(&k, false));
            self.values = Some(ffi::contiguous(&v, false));
            self.key_scales = Some(ffi::contiguous(&ks, false));
            self.val_scales = Some(ffi::contiguous(&vs, false));
            self.offset += new_seq_len;
            return;
        }

        if self.keys.is_none() || prev + new_seq_len > self.buffer_seq_len() {
            let n_steps = (self.step + new_seq_len - 1) / self.step;
            let grow = n_steps * self.step;
            let slots = [
                &mut self.keys,
                &mut self.values,
                &mut self.key_scales,
                &mut self.val_scales,
            ];
            for (slot, row) in slots.into_iter().zip(rows.iter()) {
                let rs = ffi::array_shape(row);
                let extra = ffi::zeros(&[rs[0], rs[1], grow, rs[3]], ffi::array_dtype(row));
                *slot = Some(match slot.take() {
                    Some(buf) => {
                        // Normalize to the live prefix first: after a logical
                        // `trim` the buffer can hold stale slots past `prev`.
                        let bs = ffi::array_shape(&buf);
                        let live = if bs[2] == prev {
                            buf
                        } else {
                            ffi::slice(&buf, &[0, 0, 0, 0], &[bs[0], bs[1], prev, bs[3]])
                        };
                        concatenate(&live, &extra, 2)
                    }
                    None => extra,
                });
            }
        }

        self.offset += new_seq_len;
        let live_len = self.buffer_idx();
        let slots = [
            &mut self.keys,
            &mut self.values,
            &mut self.key_scales,
            &mut self.val_scales,
        ];
        for (slot, row) in slots.into_iter().zip(rows.iter()) {
            let buf = slot.take().expect("Q4 buffer allocated above");
            let bs = ffi::array_shape(&buf);
            *slot = Some(ffi::slice_update(
                &buf,
                row,
                &[0, 0, prev, 0],
                &[bs[0], bs[1], live_len, bs[3]],
            ));
        }
    }
}

impl KVCacheMode {
    /// Whether this mode stores affine 4-bit rows ([`KVCacheMode::Q4`]).
    #[must_use]
    pub const fn is_q4(self) -> bool {
        matches!(self, Self::Q4)
    }
}
