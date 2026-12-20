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

//! 4-bit K/V rows in a [`KVCache`] under [`KVCacheMode::Q4`] (issue #4134).
//!
//! The codec is `muse-inference`'s `q4_gs32_zpf16`, which is also Muse
//! Glimmer 1.5's trained `kv_fake_quant` round trip (`fractional_q4_qdq` in the
//! reference). Per group of [`Q4_KV_GROUP_SIZE`] coordinates:
//!
//! ```text
//! span   = max - min                  (|max| for a constant group)
//! scale  = fp16(max(span / 15, 2^-24))
//! zero   = fp16(min / scale)          the FP16 zero point, in units of scale
//! code   = clamp(rtne(x / scale - zero), 0, 15)
//! x'     = (code + zero) * scale
//! ```
//!
//! Codes are packed eight to a `uint32`, low nibble first, which is the layout
//! MLX's affine kernels read, so `dequantize` and `quantized_matmul` decode a
//! row with `bias = zero * scale`. Each new row of K and of V is quantized on
//! append. Decode steps and short verify blocks attend over the packed rows
//! in place (`cache/q4_attention.rs`); a prefill chunk dequantizes the live
//! window on fetch, in the activation dtype.
//!
//! The four per-token buffers reuse the slots a per-head `Int8` cache already
//! has, with each scale slot holding the group scales and zero points side by
//! side, so `trim`, `trim_front`, `gather_positions`, detach/adopt and the
//! prompt cache move them with the rows without Q4-specific code (the same
//! reuse the quantized MLA latent makes, `cache/latent_quant.rs`):
//!
//! | slot         | holds                        | shape                    | dtype  |
//! |--------------|------------------------------|--------------------------|--------|
//! | `keys`       | packed K codes               | `[B, H, L, D / 8]`       | uint32 |
//! | `values`     | packed V codes               | `[B, H, L, D / 8]`       | uint32 |
//! | `key_scales` | K scales, then K zero points | `[B, H, L, 2 * D / 32]`  | fp16   |
//! | `val_scales` | V scales, then V zero points | `[B, H, L, 2 * D / 32]`  | fp16   |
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

/// Smallest scale the codec stores: the smallest positive FP16 subnormal.
const MIN_SCALE: f32 = 1.0 / 16_777_216.0;

/// Round an f32 array through FP16 and back.
fn through_fp16(x: &MlxArray) -> UniquePtr<MlxArray> {
    ffi::astype(&ffi::astype(x, dtype::FLOAT16), dtype::FLOAT32)
}

fn f32_scalar(value: f32) -> UniquePtr<MlxArray> {
    ffi::full_f32(&[1], value, dtype::FLOAT32)
}

/// The 4-bit codes `[rows, D]` (f32 values 0..=15), FP16 scales and FP16 zero
/// points `[rows, D / 32]` of rows `[rows, D]`, by the module's formula.
fn q4_codes(flat: &MlxArray, rows: i32, d: i32) -> [UniquePtr<MlxArray>; 3] {
    let groups = d / Q4_KV_GROUP_SIZE;
    let x = ffi::reshape(
        &ffi::astype(flat, dtype::FLOAT32),
        &[rows, groups, Q4_KV_GROUP_SIZE],
    );
    let low = ffi::min_axis(&x, -1, true);
    let high = ffi::max_axis(&x, -1, true);
    let span = ffi::subtract(&high, &low);
    let span = ffi::where_cond(
        &ffi::greater(&span, &f32_scalar(0.0)),
        &span,
        &ffi::abs(&high),
    );
    let scale = ffi::maximum(
        &ffi::multiply(&span, &f32_scalar(1.0 / 15.0)),
        &f32_scalar(MIN_SCALE),
    );
    let scale = through_fp16(&scale);
    let zero = through_fp16(&ffi::divide(&low, &scale));
    let codes = ffi::clip(
        &ffi::round(&ffi::subtract(&ffi::divide(&x, &scale), &zero)),
        &f32_scalar(0.0),
        &f32_scalar(15.0),
    );
    [
        ffi::reshape(&codes, &[rows, d]),
        ffi::reshape(&scale, &[rows, groups]),
        ffi::reshape(&zero, &[rows, groups]),
    ]
}

/// Pack codes `[rows, D]` eight to a `uint32`, low nibble first.
fn pack_codes(codes: &MlxArray, rows: i32, d: i32) -> UniquePtr<MlxArray> {
    let words = d / Q4_VALUES_PER_WORD;
    let codes = ffi::reshape(
        &ffi::astype(codes, dtype::UINT32),
        &[rows, words, Q4_VALUES_PER_WORD],
    );
    let shifts: Vec<i32> = (0..Q4_VALUES_PER_WORD)
        .map(|i| 1 << (Q4_KV_BITS * i))
        .collect();
    let weights = ffi::astype(
        &ffi::from_slice_i32(&shifts, &[1, 1, Q4_VALUES_PER_WORD]),
        dtype::UINT32,
    );
    ffi::sum_axis_native_dtype(&ffi::multiply(&codes, &weights), -1, false)
}

/// Quantize rows `[B, H, T, D]` into the packed codes `[B, H, T, D / 8]` and
/// the sidecar `[B, H, T, 2 * D / 32]` (FP16 scales, then FP16 zero points).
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
    let rows = b * h * t;
    let [codes, scale, zero] = q4_codes(&ffi::reshape(x, &[rows, d]), rows, d);
    let packed = ffi::reshape(&pack_codes(&codes, rows, d), &[b, h, t, -1]);
    let sidecar = ffi::astype(&concatenate(&scale, &zero, 1), dtype::FLOAT16);
    (packed, ffi::reshape(&sidecar, &[b, h, t, -1]))
}

/// The MLX affine `(scales, biases)` of a sidecar `[..., 2 * G]`, each
/// `[..., G]`, contiguous and in `dtype`: `bias = zero * scale`, computed in
/// f32 before the cast.
pub(crate) fn affine_params(
    sidecar: &MlxArray,
    dtype: i32,
) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
    let s = ffi::array_shape(sidecar);
    let last = s.len() - 1;
    let groups = s[last] / 2;
    let side = ffi::astype(sidecar, dtype::FLOAT32);
    let half = |from: i32| {
        let mut start = vec![0; s.len()];
        let mut stop = s.clone();
        start[last] = from;
        stop[last] = from + groups;
        ffi::slice(&side, &start, &stop)
    };
    let scales = half(0);
    let biases = ffi::multiply(&half(groups), &scales);
    let cast = |a: UniquePtr<MlxArray>| {
        let a = if dtype == dtype::FLOAT32 {
            a
        } else {
            ffi::astype(&a, dtype)
        };
        ffi::contiguous(&a, false)
    };
    (cast(scales), cast(biases))
}

/// Dequantize packed rows `[B, H, S, D / 8]` with their sidecar
/// `[B, H, S, 2 * D / 32]` back to `[B, H, S, D]` in `out_dtype`.
///
/// MLX's dequantize computes in, and returns, the scales' dtype. The scales
/// and biases stay f32 and the window is rounded to `out_dtype` once, as the
/// reference round trip (`(code + zero) * scale` in f32, then the input
/// dtype) does: BF16 affine parameters would drop three bits of each FP16
/// scale and round `zero * scale` before the sum, which moves the
/// dequantized K/V of a BF16 model (Glimmer 1.5) off its trained values.
/// The f32 window lives only for one global layer of a prefill chunk; decode
/// steps attend in place (`cache/q4_attention.rs`).
pub(crate) fn dequantize_q4_rows(
    packed: &MlxArray,
    sidecar: &MlxArray,
    out_dtype: i32,
) -> UniquePtr<MlxArray> {
    let s = ffi::array_shape(packed);
    let rows = s[0] * s[1] * s[2];
    let groups = q4_sidecar_width(s[3]) / 2;
    let side = ffi::reshape(sidecar, &[rows, 2 * groups]);
    let (scales, biases) = affine_params(&side, dtype::FLOAT32);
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
    let dense = if out_dtype == dtype::FLOAT32 {
        dense
    } else {
        ffi::astype(&dense, out_dtype)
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

impl KVCache {
    /// Stack caches of one history along the batch axis: the rows of
    /// `caches[i]` become batch row `i` of the returned cache, which keeps
    /// the first cache's other state. FP16 and [`KVCacheMode::Q4`] caches
    /// only; a Q4 cache stacks its scale sidecars with its packed rows.
    ///
    /// Every cache must hold the same mode, offset and live window in
    /// buffers of one shape, which equal-length rows prefilled the same way
    /// do. The stacked arrays are new, so no row's in-place write marker can
    /// match them.
    ///
    /// Used by: Muse Glimmer's batched DFlash prefill
    /// (`muse_glimmer_batched_speculative::stack_row_caches`).
    pub fn stack_batch_rows(mut caches: Vec<KVCache>) -> Result<KVCache, String> {
        let Some(head) = caches.first() else {
            return Err("no caches to stack".to_string());
        };
        let (mode, offset, live_start) = (head.mode, head.offset, head.live_start);
        if !matches!(mode, KVCacheMode::Fp16 | KVCacheMode::Q4) {
            return Err(format!("{mode:?} storage cannot be stacked"));
        }
        for cache in &caches {
            if cache.mode != mode {
                return Err("rows mix KV storage modes".to_string());
            }
            if cache.paged_backing.is_some() {
                return Err("pool-backed rows cannot be stacked".to_string());
            }
            if cache.offset != offset || cache.live_start != live_start {
                return Err("rows hold different live windows".to_string());
            }
        }
        let stack = |pick: fn(&KVCache) -> Option<&MlxArray>| -> Result<_, String> {
            let parts: Option<Vec<&MlxArray>> = caches.iter().map(pick).collect();
            let parts = parts.ok_or("a row cache holds no keys or values")?;
            let shape = ffi::array_shape(parts[0]);
            if parts.iter().any(|a| ffi::array_shape(a) != shape) {
                return Err("row caches differ in shape".to_string());
            }
            Ok(crate::concatenate_many(&parts, 0))
        };
        let keys = stack(|c| c.keys.as_deref())?;
        let values = stack(|c| c.values.as_deref())?;
        let sidecars = if mode == KVCacheMode::Q4 {
            Some((
                stack(|c| c.key_scales.as_deref())?,
                stack(|c| c.val_scales.as_deref())?,
            ))
        } else {
            None
        };
        let mut first = caches.swap_remove(0);
        first.keys = Some(keys);
        first.values = Some(values);
        if let Some((key_scales, val_scales)) = sidecars {
            first.key_scales = Some(key_scales);
            first.val_scales = Some(val_scales);
        }
        Ok(first)
    }
}

impl KVCacheMode {
    /// Whether this mode stores affine 4-bit rows ([`KVCacheMode::Q4`]).
    #[must_use]
    pub const fn is_q4(self) -> bool {
        matches!(self, Self::Q4)
    }
}
