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

//! DeepSeek-V4.1 activation fake quantization.
//!
//! V4.1 was trained with quantized-activation simulation, and the reference
//! runtime re-applies it at inference on four paths. Skipping it is more
//! precise but diverges from the reference the checkpoints were trained
//! against, so every path is implemented exactly:
//!
//! * **window KV**: FP8 e4m3, blocks of 32, ue8m0 (power-of-two) scales over
//!   the whole head vector including the RoPE tail;
//! * **compressed KV latents**: FP4 e2m1, blocks of 16, **e4m3** scales;
//! * **indexer queries and keys**: FP4 e2m1, blocks of 32, ue8m0 scales;
//! * **engram row embeddings**: FP8 e4m3, blocks of 32, ue8m0 scales.
//!
//! The reference supplies `mx.to_fp8` / `mx.from_fp8` (and a fused Metal
//! kernel) for the e4m3 round trip. `mlxcel-core` exposes neither, so the
//! e4m3 rounding is reproduced with plain ops: the reference kernel rounds to
//! the nearest mantissa step `2**(max(exponent - 3, -9))` with
//! round-to-nearest-even. The scale functions mirror the reference's IEEE bit
//! manipulation (`_log2_ceil_bits` / `_pow2`) so a power-of-two boundary
//! rounds the same way.
//!
//! FP4 rounding is round-to-nearest-even on the e2m1 grid
//! `{0, .5, 1, 1.5, 2, 3, 4, 6}`; the reference's threshold table encodes
//! exactly that, and is transcribed unchanged.

use mlxcel_core::{MlxArray, UniquePtr};

/// Largest e4m3 value.
pub(crate) const FP8_MAX: f32 = 448.0;
/// Largest e2m1 value.
pub(crate) const FP4_MAX: f32 = 6.0;

fn scalar_f32(value: f32, dtype: i32) -> UniquePtr<MlxArray> {
    mlxcel_core::full_f32(&[1], value, dtype)
}

fn scalar_i32(value: i32) -> UniquePtr<MlxArray> {
    mlxcel_core::from_slice_i32(&[value], &[1])
}

fn scalar_u32(value: i32) -> UniquePtr<MlxArray> {
    mlxcel_core::astype(&scalar_i32(value), mlxcel_core::dtype::UINT32)
}

/// Reshape the last axis into `(n / block, block)`, refusing a width that the
/// block does not divide (the reference raises there too).
fn blockify(x: &MlxArray, block: i32) -> Result<UniquePtr<MlxArray>, String> {
    if block <= 0 {
        return Err(format!(
            "DeepSeek-V4.1 fake quantization needs a positive block size, got {block}"
        ));
    }
    let shape = mlxcel_core::array_shape(x);
    let n = *shape
        .last()
        .ok_or_else(|| "DeepSeek-V4.1 fake quantization needs a non-empty last axis".to_string())?;
    if n % block != 0 {
        return Err(format!(
            "DeepSeek-V4.1 fake quantization needs a last axis divisible by {block}, got {n}"
        ));
    }
    let mut out = shape.clone();
    let last = out.len() - 1;
    out[last] = n / block;
    out.push(block);
    Ok(mlxcel_core::reshape(x, &out))
}

const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// Round to the nearest e2m1 value, ties to even, keeping the sign.
pub(crate) fn e2m1_round(v: &MlxArray) -> UniquePtr<MlxArray> {
    let mag = mlxcel_core::abs(v);
    let f32_dtype = mlxcel_core::dtype::FLOAT32;
    let mut idx = mlxcel_core::zeros(&mlxcel_core::array_shape(v), mlxcel_core::dtype::INT32);
    // Ties at .25/1.25/2.5/5 round down, ties at .75/1.75/3.5 round up.
    for threshold in [0.25_f32, 1.25, 2.5, 5.0] {
        let t = scalar_f32(threshold, f32_dtype);
        let above = mlxcel_core::astype(&mlxcel_core::greater(&mag, &t), mlxcel_core::dtype::INT32);
        idx = mlxcel_core::add(&idx, &above);
    }
    for threshold in [0.75_f32, 1.75, 3.5] {
        let t = scalar_f32(threshold, f32_dtype);
        let at_or_above = mlxcel_core::astype(
            &mlxcel_core::greater_equal(&mag, &t),
            mlxcel_core::dtype::INT32,
        );
        idx = mlxcel_core::add(&idx, &at_or_above);
    }
    let lut = mlxcel_core::from_slice_f32(&E2M1, &[8]);
    let rounded = mlxcel_core::take(&lut, &idx, 0);
    mlxcel_core::multiply(&mlxcel_core::sign(v), &rounded)
}

/// Round to the nearest integer, ties to even, in f32.
///
/// `mlxcel-core` only exposes MLX's `round`, whose tie rule is not the IEEE
/// round-to-nearest-even the e4m3 kernel uses, so this builds it from
/// `floor` / `remainder` explicitly.
fn round_half_even(x: &MlxArray) -> UniquePtr<MlxArray> {
    let f32_dtype = mlxcel_core::dtype::FLOAT32;
    let x = mlxcel_core::astype(x, f32_dtype);
    let fl = mlxcel_core::floor(&x);
    let frac = mlxcel_core::subtract(&x, &fl);
    let half = scalar_f32(0.5, f32_dtype);
    let above_half = mlxcel_core::greater(&frac, &half);
    let at_half = mlxcel_core::equal(&frac, &half);
    // `floor` is integral: odd means `floor / 2` is not exact.
    let two = scalar_f32(2.0, f32_dtype);
    let half_floor = mlxcel_core::divide(&fl, &two);
    let twice = mlxcel_core::multiply(&mlxcel_core::floor(&half_floor), &two);
    let is_odd = mlxcel_core::not_equal(&fl, &twice);
    let ties_up = mlxcel_core::logical_and(&at_half, &is_odd);
    let increment = mlxcel_core::logical_or(&above_half, &ties_up);
    let one = scalar_f32(1.0, f32_dtype);
    let zero = scalar_f32(0.0, f32_dtype);
    let step = mlxcel_core::where_cond(&increment, &one, &zero);
    mlxcel_core::add(&fl, &step)
}

/// Round a float32 value to the nearest e4m3 representable value.
///
/// Clause: e4m3 has a 3-bit mantissa, a minimum subnormal step of `2**-9`,
/// and saturates at 448.
pub(crate) fn round_to_e4m3(x: &MlxArray) -> UniquePtr<MlxArray> {
    let f32_dtype = mlxcel_core::dtype::FLOAT32;
    let x = mlxcel_core::astype(x, f32_dtype);
    let max = scalar_f32(FP8_MAX, f32_dtype);
    let neg_max = scalar_f32(-FP8_MAX, f32_dtype);
    let x = mlxcel_core::clip(&x, &neg_max, &max);
    let ax = mlxcel_core::abs(&x);
    // floor(log2(ax)), with log2(0) = -inf handled by the max below.
    let exponent = mlxcel_core::floor(&mlxcel_core::log2(&ax));
    let three = scalar_f32(3.0, f32_dtype);
    let subnormal = scalar_f32(-9.0, f32_dtype);
    let step_exp = mlxcel_core::maximum(&mlxcel_core::subtract(&exponent, &three), &subnormal);
    let two = scalar_f32(2.0, f32_dtype);
    let step = mlxcel_core::power(&two, &step_exp);
    let scaled = mlxcel_core::divide(&x, &step);
    let rounded = round_half_even(&scaled);
    let out = mlxcel_core::multiply(&rounded, &step);
    mlxcel_core::clip(&out, &neg_max, &max)
}

/// `2 ** ceil(log2(x))` for positive normal f32, via IEEE bits (reference
/// `_pow2(_log2_ceil_bits(x))`).
fn pow2_ceil_log2(x: &MlxArray) -> UniquePtr<MlxArray> {
    let bits = mlxcel_core::view(x, mlxcel_core::dtype::UINT32);
    let exp_bits = mlxcel_core::bitwise_and(
        &mlxcel_core::right_shift(&bits, &scalar_u32(23)),
        &scalar_u32(0xFF),
    );
    let exp = mlxcel_core::subtract(
        &mlxcel_core::astype(&exp_bits, mlxcel_core::dtype::INT32),
        &scalar_i32(127),
    );
    let man = mlxcel_core::astype(
        &mlxcel_core::bitwise_and(&bits, &scalar_u32(0x7F_FFFF)),
        mlxcel_core::dtype::INT32,
    );
    let nonzero = mlxcel_core::astype(
        &mlxcel_core::not_equal(&man, &scalar_i32(0)),
        mlxcel_core::dtype::INT32,
    );
    let e = mlxcel_core::add(&exp, &nonzero);
    let shifted = mlxcel_core::left_shift(&mlxcel_core::add(&e, &scalar_i32(127)), &scalar_i32(23));
    mlxcel_core::view(
        &mlxcel_core::astype(&shifted, mlxcel_core::dtype::UINT32),
        mlxcel_core::dtype::FLOAT32,
    )
}

fn max_abs(blocks: &MlxArray) -> UniquePtr<MlxArray> {
    mlxcel_core::max_axis(&mlxcel_core::abs(blocks), -1, true)
}

/// `2 ** ceil(log2(amax / max_value))` with `amax` floored first.
fn ue8m0_scale(amax: &MlxArray, floor: f32, max_value: f32) -> UniquePtr<MlxArray> {
    let f32_dtype = mlxcel_core::dtype::FLOAT32;
    let floored = mlxcel_core::maximum(amax, &scalar_f32(floor, f32_dtype));
    let inv = scalar_f32(1.0 / max_value, f32_dtype);
    pow2_ceil_log2(&mlxcel_core::multiply(&floored, &inv))
}

fn finish(x: &MlxArray, shape: &[i32], dtype: i32) -> UniquePtr<MlxArray> {
    mlxcel_core::astype(&mlxcel_core::reshape(x, shape), dtype)
}

/// FP8 e4m3 round trip with power-of-two (ue8m0) block scales.
pub(crate) fn fake_quant_fp8_ue8m0(
    x: &MlxArray,
    block: i32,
) -> Result<UniquePtr<MlxArray>, String> {
    let dtype = mlxcel_core::array_dtype(x);
    let shape = mlxcel_core::array_shape(x);
    let blocks = blockify(&mlxcel_core::astype(x, mlxcel_core::dtype::FLOAT32), block)?;
    let scale = ue8m0_scale(&max_abs(&blocks), 1e-4, FP8_MAX);
    let max = scalar_f32(FP8_MAX, mlxcel_core::dtype::FLOAT32);
    let neg_max = scalar_f32(-FP8_MAX, mlxcel_core::dtype::FLOAT32);
    let scaled = mlxcel_core::clip(&mlxcel_core::divide(&blocks, &scale), &neg_max, &max);
    let q = mlxcel_core::multiply(&round_to_e4m3(&scaled), &scale);
    Ok(finish(&q, &shape, dtype))
}

fn fp4_roundtrip(
    x: &MlxArray,
    block: i32,
    floor: f32,
    scale: UniquePtr<MlxArray>,
) -> Result<UniquePtr<MlxArray>, String> {
    let dtype = mlxcel_core::array_dtype(x);
    let shape = mlxcel_core::array_shape(x);
    let blocks = blockify(&mlxcel_core::astype(x, mlxcel_core::dtype::FLOAT32), block)?;
    let scale = if floor >= 0.0 {
        mlxcel_core::maximum(&scale, &scalar_f32(floor, mlxcel_core::dtype::FLOAT32))
    } else {
        scale
    };
    let max = scalar_f32(FP4_MAX, mlxcel_core::dtype::FLOAT32);
    let neg_max = scalar_f32(-FP4_MAX, mlxcel_core::dtype::FLOAT32);
    let scaled = mlxcel_core::clip(&mlxcel_core::divide(&blocks, &scale), &neg_max, &max);
    let q = mlxcel_core::multiply(&e2m1_round(&scaled), &scale);
    Ok(finish(&q, &shape, dtype))
}

/// FP4 e2m1 round trip with ue8m0 block scales (indexer q/k path).
pub(crate) fn fake_quant_fp4_ue8m0(
    x: &MlxArray,
    block: i32,
) -> Result<UniquePtr<MlxArray>, String> {
    let blocks = blockify(&mlxcel_core::astype(x, mlxcel_core::dtype::FLOAT32), block)?;
    let scale = ue8m0_scale(&max_abs(&blocks), 6.0 * 2.0_f32.powi(-126), FP4_MAX);
    fp4_roundtrip(x, block, -1.0, scale)
}

/// FP4 e2m1 round trip with e4m3 block scales (compressed-KV path).
pub(crate) fn fake_quant_fp4_e4m3(x: &MlxArray, block: i32) -> Result<UniquePtr<MlxArray>, String> {
    let f32_dtype = mlxcel_core::dtype::FLOAT32;
    let blocks = blockify(&mlxcel_core::astype(x, f32_dtype), block)?;
    let floored = mlxcel_core::maximum(
        &max_abs(&blocks),
        &scalar_f32(6.0 * 2.0_f32.powi(-9), f32_dtype),
    );
    let amax = mlxcel_core::divide(&floored, &scalar_f32(FP4_MAX, f32_dtype));
    let scale = round_to_e4m3(&amax);
    fp4_roundtrip(x, block, -1.0, scale)
}

#[cfg(test)]
#[path = "deepseek_v41_fakequant_tests.rs"]
mod deepseek_v41_fakequant_tests;
