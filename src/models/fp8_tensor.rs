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

//! Per-tensor FP8 checkpoints: detection and a byte-preserving rewrite to
//! MLX's native `mxfp8`.
//!
//! Mistral's own releases (`mistralai/Mistral-Medium-3.5-128B`) and the
//! ModelOpt per-tensor FP8 layers already reconstructed by
//! [`crate::models::modelopt_mixed_precision`] store every converted
//! projection as two tensors:
//!
//! * `<name>.weight`: raw `E4M3` bytes, one per weight element,
//! * `<name>.weight_scale_inv`: a single `bfloat16` scalar per tensor
//!   (`weight_block_size: null` in the config).
//!
//! The true weight is `e4m3_decode(byte) * scale`. MLX maps `F8_E4M3` to
//! `uint8`, so the bytes arrive intact and nothing applies the scale: without
//! this pass every projection is wrong by its own per-tensor factor.
//!
//! Unlike the block ([`crate::models::fp8_block`]) and compressed-tensors
//! ([`crate::models::fp8_ct`]) routes, this one does not dequantize. The
//! E4M3 bytes already are `w / scale`, so viewing them as `uint32` and setting
//! every E8M0 group scale byte to `127 + floor(log2(scale))` decodes to
//! `w / residual`, and the residual (`scale / 2^floor(log2(scale))`, in
//! `[1, 2)`) is applied as a scalar multiply on the matmul output by
//! [`mlxcel_core::layers::QuantizedWeight::global_scale`]. That is exact: the
//! weight bytes are untouched, the power-of-two part of the scale is a pure
//! exponent shift, and a per-tensor scalar commutes with the matmul.
//!
//! Dequantizing was rejected on memory (about 256 GB for the 128B
//! checkpoint), and so was upstream's unit-scale convention
//! (ml-explore/mlx-lm#1986): it leaves the matmul output `1 / scale` times too
//! large, which bf16 absorbs and f16 does not. On Apple Silicon mlxcel runs
//! f16 activations, so `1 / 1.35e-4 = 7400` overflows the f16 max of 65504 at
//! the first projection.
//!
//! This module deliberately lives outside `sanitize.rs`: that file is already
//! 4.7k lines, and this is a self-contained pre-pass with its own tests.
//!
//! Used by: the Mistral 3 Pixtral-family context
//! (`src/loading/vlm_pixtral.rs`), the text-only Mistral 3 routes
//! (`Ministral3Model::load` and `::load_from_text_config`), and the dtype
//! policy funnels in `src/loading/vlm.rs` and `src/models/sanitize.rs`.

use mlxcel_core::dtype;
use mlxcel_core::weights::WeightMap;
use serde_json::Value;

/// Suffix of the vendor per-tensor FP8 scale sidecar.
pub const PER_TENSOR_FP8_SCALE_SUFFIX: &str = ".weight_scale_inv";

/// Suffix of the static activation scale the checkpoint carries and mlxcel
/// never consumes.
///
/// The forward pass keeps the activation dtype and reads no activation scale,
/// so leaving the tensor would surface as an unexpected key.
pub const PER_TENSOR_FP8_ACTIVATION_SUFFIX: &str = ".activation_scale";

/// The MLX quantization block a rewritable checkpoint is loaded with.
///
/// MLX fixes `mxfp8` at group size 32 and 8 bits (`fp_quantize` in
/// `mlx/ops.cpp` throws for anything else), so these are constants rather than
/// tunables. They match [`crate::models::fp8_block`]'s, but are restated here
/// because this route never calls that module's requantizer.
pub const MXFP8_GROUP_SIZE: i32 = 32;
/// See [`MXFP8_GROUP_SIZE`].
pub const MXFP8_BITS: i32 = 8;
/// See [`MXFP8_GROUP_SIZE`].
pub const MXFP8_MODE: &str = "mxfp8";

/// The E8M0 byte that decodes to `1.0` (127 is the exponent bias; 255 is NaN).
const E8M0_ONE: i32 = 127;
/// Lowest usable E8M0 byte.
const E8M0_MIN: i32 = 0;
/// Highest usable E8M0 byte: 255 is the NaN encoding, so 254 is the ceiling.
const E8M0_MAX: i32 = 254;

/// Is this key one of the per-tensor FP8 sidecars this module consumes?
///
/// Used as the bf16-to-f16 exemption predicate: a scale read through f16
/// loses more than 1% of its value once it is small enough to be an f16
/// subnormal (below about 6.1e-5), which is the whole sampled range on the
/// released checkpoint (1.35e-4 to 4.8e-4, and 1.0e-6 on the unit test's
/// synthetic case).
#[must_use]
pub fn is_per_tensor_fp8_sidecar(key: &str) -> bool {
    key.ends_with(PER_TENSOR_FP8_SCALE_SUFFIX) || key.ends_with(PER_TENSOR_FP8_ACTIVATION_SUFFIX)
}

/// Whether `config` declares a per-tensor FP8 checkpoint this module rewrites.
///
/// Accepted: `quant_method: "fp8"` (case-insensitive) at the top level or in
/// `text_config`, `fmt` absent or `"e4m3"`, and `weight_block_size` absent or
/// `null`. A declared block geometry is a different layout and belongs to
/// [`crate::models::fp8_block`]; returning `false` here leaves it to that
/// route rather than applying a per-tensor scale to block-scaled tensors.
#[must_use]
pub fn per_tensor_fp8_declared(config: &Value) -> bool {
    [Some(config), config.get("text_config")]
        .into_iter()
        .flatten()
        .filter_map(|scope| scope.get("quantization_config"))
        .any(per_tensor_fp8_declaration)
}

fn per_tensor_fp8_declaration(quantization_config: &Value) -> bool {
    let quant_method = quantization_config
        .get("quant_method")
        .and_then(Value::as_str)
        .unwrap_or_default();
    if !quant_method.eq_ignore_ascii_case("fp8") {
        return false;
    }
    // `fmt` names the float format for the vendor spelling; only e4m3 has a
    // decoder in mlxcel (and only e4m3 is what MLX's mxfp8 stores).
    let float_format = quantization_config.get("fmt").and_then(Value::as_str);
    if !matches!(float_format, None | Some("e4m3")) {
        return false;
    }
    match quantization_config.get("weight_block_size") {
        None | Some(Value::Null) => true,
        Some(_) => false,
    }
}

/// Insert the `mxfp8` `quantization` block when the checkpoint needs it.
///
/// Returns whether a block was inserted. An explicit `quantization` already
/// present always wins (a pre-converted checkpoint is untouched), mirroring
/// [`crate::models::fp8_block::merge_fp8_block_quantization`].
pub fn merge_per_tensor_fp8_quantization(config: &mut Value) -> Result<bool, String> {
    if !per_tensor_fp8_declared(config) {
        return Ok(false);
    }
    insert_mxfp8_block(config)
}

/// Insert the `mxfp8` block into `target` when `declaring` declares a
/// per-tensor FP8 checkpoint.
///
/// For a route that parses a nested config on its own: the text-only Mistral 3
/// loader reads `text_config`, while the checkpoint declares its
/// `quantization_config` on the wrapper beside it, so checking the nested
/// config alone never sees the declaration. An explicit `quantization` on
/// `target` still wins.
pub fn merge_per_tensor_fp8_quantization_into(
    declaring: &Value,
    target: &mut Value,
) -> Result<bool, String> {
    if !per_tensor_fp8_declared(declaring) {
        return Ok(false);
    }
    insert_mxfp8_block(target)
}

fn insert_mxfp8_block(config: &mut Value) -> Result<bool, String> {
    super::fp8_block::merge_quantization_block(
        config,
        serde_json::json!({
            "group_size": MXFP8_GROUP_SIZE,
            "bits": MXFP8_BITS,
            "mode": MXFP8_MODE,
        }),
    )
}

/// The power of two an E8M0 group scale carries for `scale`, and the residual
/// left for the output multiplier.
///
/// `scale = 2^exponent * residual` with `residual` in `[1, 2)`. The residual
/// is what `{p}.global_scale` holds; folding the exponent into the group-scale
/// byte is exact, and leaving the residual out of it keeps it a single scalar
/// per tensor, which multiplies the matmul output without touching a weight
/// byte.
///
/// Returns `None` for a scale that is not a positive finite number: no E8M0
/// byte can carry it, and guessing one would silently mis-scale the tensor.
///
/// The split reads the f32 bit pattern instead of `log2`, so it is exact for
/// every input: an exact power of two always gets residual `1.0` (a rounded
/// `log2` could land one ulp either side of the integer and give residual
/// `2.0` or `0.5`), and an f32 subnormal is normalized from its leading bit.
fn split_scale(scale: f32) -> Option<(i32, f32)> {
    if !scale.is_finite() || scale <= 0.0 {
        return None;
    }
    const MANTISSA_BITS: u32 = 23;
    const MANTISSA_MASK: u32 = (1 << MANTISSA_BITS) - 1;
    const ONE_BITS: u32 = 127 << MANTISSA_BITS;
    let bits = scale.to_bits();
    let biased = (bits >> MANTISSA_BITS) as i32;
    let mantissa = bits & MANTISSA_MASK;
    if biased == 0 {
        // Subnormal: the value is `mantissa * 2^-149`, and `mantissa` is
        // nonzero because the scale is positive.
        let leading = 31 - mantissa.leading_zeros() as i32;
        let residual = mantissa as f32 / (1u32 << leading) as f32;
        return Some((leading - 149, residual));
    }
    Some((biased - 127, f32::from_bits(ONE_BITS | mantissa)))
}

/// Rewrite every per-tensor FP8 tensor in `weights` into an MLX-native
/// `mxfp8` pair.
///
/// For each `<name>.weight` / `<name>.weight_scale_inv` pair the sidecar is
/// removed, `<name>.weight` is viewed as `uint32` (`[out, in / 4]`),
/// `<name>.scales` is added as `uint8` `[out, in / 32]` holding the same E8M0
/// byte in every group, and `<name>.global_scale` is added as `f32 [1]`
/// holding the residual. `<name>.activation_scale` is dropped.
///
/// The E4M3 bytes are not re-encoded: the scale only moves from a float the
/// forward pass cannot read into the layout MLX executes. Returns how many
/// tensors were rewritten.
///
/// Errors name the key for a scale that is not a positive finite number, a
/// weight whose last axis is not divisible by 32, or a `weight_scale_inv` that
/// is not a single value (that is a block layout for
/// [`crate::models::fp8_block`]).
pub fn rewrite_per_tensor_fp8(weights: &mut WeightMap) -> Result<usize, String> {
    let mut prefixes: Vec<String> = weights
        .keys()
        .filter_map(|key| key.strip_suffix(PER_TENSOR_FP8_SCALE_SUFFIX))
        .map(str::to_string)
        .collect();
    // Deterministic order so a failure names the same tensor on every run.
    prefixes.sort();
    if prefixes.is_empty() {
        reject_unscaled_fp8_weights(weights)?;
        return Ok(0);
    }
    super::fp8_block::require_native_mxfp8("per-tensor FP8")?;

    let mut rewritten = 0usize;
    for prefix in prefixes {
        let scale_key = format!("{prefix}{PER_TENSOR_FP8_SCALE_SUFFIX}");
        let weight_key = format!("{prefix}.weight");
        let scale = weights
            .get(&scale_key)
            .ok_or_else(|| format!("Internal error: FP8 scale {scale_key} disappeared"))?;
        if mlxcel_core::array_size(scale) != 1 {
            return Err(format!(
                "{scale_key} holds {} values; a per-tensor FP8 scale is one value, so this is a \
                 block layout (see fp8_block)",
                mlxcel_core::array_size(scale)
            ));
        }
        // `item_f32` reinterprets the buffer rather than casting it, so the
        // scalar is cast to f32 first: the sidecar is bf16 on the wire.
        let as_f32 = mlxcel_core::astype(scale, dtype::FLOAT32);
        mlxcel_core::eval(&as_f32);
        let value = mlxcel_core::item_f32(&as_f32);
        let Some((exponent, residual)) = split_scale(value) else {
            // `split_scale` decomposes every positive finite f32, subnormals
            // included, so this branch means zero, a negative value or a
            // non-finite one. A subnormal sidecar can still land here when the
            // backend flushes it to zero on the cast above, so the value read
            // is part of the message: it tells a reader which case they hit.
            return Err(format!(
                "{scale_key} reads as {value:e}, which is not a positive finite scale (a \
                 subnormal flushed to zero by the backend also reads as 0); no E8M0 group scale \
                 can carry it, since mxfp8 encodes 2^-127..=2^127 (bytes {E8M0_MIN}..={E8M0_MAX})"
            ));
        };
        let byte = E8M0_ONE + exponent;
        if !(E8M0_MIN..=E8M0_MAX).contains(&byte) {
            return Err(format!(
                "{scale_key} = 2^{exponent} is outside the E8M0 range mxfp8 can carry \
                 (bytes {E8M0_MIN}..={E8M0_MAX})"
            ));
        }

        let raw = weights
            .get(&weight_key)
            .map(|w| mlxcel_core::copy(w))
            .ok_or_else(|| {
                format!(
                    "{scale_key} has no matching {weight_key} in the checkpoint; the scale cannot \
                     be applied to anything"
                )
            })?;
        if mlxcel_core::array_dtype(&raw) != dtype::UINT8 {
            return Err(format!(
                "{weight_key} has dtype {}; a per-tensor FP8 weight is raw E4M3 bytes (uint8)",
                mlxcel_core::array_dtype(&raw)
            ));
        }
        let shape = mlxcel_core::array_shape(&raw);
        let [out_features, in_features] = shape[..] else {
            return Err(format!(
                "{weight_key} has shape {shape:?}; a per-tensor FP8 weight is a two-dimensional \
                 [out, in] plane"
            ));
        };
        if out_features <= 0 || in_features <= 0 || in_features % MXFP8_GROUP_SIZE != 0 {
            return Err(format!(
                "{weight_key} has shape {shape:?}; its last axis must be a positive multiple of \
                 the mxfp8 group size {MXFP8_GROUP_SIZE}"
            ));
        }
        let groups_shape = [out_features, in_features / MXFP8_GROUP_SIZE];
        // Both factors are positive i32 values, so the product fits in i64;
        // the scale plane is 1/32 of the weight bytes the checkpoint already
        // holds, so this allocation is bounded by data that was read.
        let groups = usize::try_from(i64::from(groups_shape[0]) * i64::from(groups_shape[1]))
            .map_err(|_| format!("{weight_key} has shape {shape:?}, too large to address"))?;
        let scale_bytes = vec![byte as u8; groups];

        weights.insert(
            weight_key,
            mlxcel_core::view(&mlxcel_core::contiguous(&raw, false), dtype::UINT32),
        );
        weights.insert(
            format!("{prefix}.scales"),
            mlxcel_core::from_bytes(&scale_bytes, &groups_shape, dtype::UINT8),
        );
        weights.insert(
            format!("{prefix}.global_scale"),
            mlxcel_core::from_slice_f32(&[residual], &[1]),
        );
        weights.remove(&scale_key);
        weights.remove(&format!("{prefix}{PER_TENSOR_FP8_ACTIVATION_SUFFIX}"));
        rewritten += 1;
    }
    reject_unscaled_fp8_weights(weights)?;
    Ok(rewritten)
}

/// Refuse a raw one-byte `.weight` that has no scale after the rewrite.
///
/// In a declared per-tensor FP8 checkpoint such a tensor is an E4M3 plane whose
/// `weight_scale_inv` is missing. Loaded as is, `UnifiedLinear` would treat the
/// bytes as a dense `uint8` matrix and every output would be wrong without an
/// error, so the load stops and names the tensor.
fn reject_unscaled_fp8_weights(weights: &WeightMap) -> Result<(), String> {
    let mut unscaled: Vec<&str> = weights
        .iter()
        .filter(|(key, value)| {
            key.strip_suffix(".weight").is_some_and(|prefix| {
                mlxcel_core::array_dtype(value) == dtype::UINT8
                    && !weights.contains_key(&format!("{prefix}.scales"))
            })
        })
        .map(|(key, _)| key.as_str())
        .collect();
    unscaled.sort_unstable();
    match unscaled.first() {
        None => Ok(()),
        Some(first) => Err(format!(
            "{first} holds raw E4M3 bytes but the checkpoint has no {first}_scale_inv beside it \
             ({} such tensors); a per-tensor FP8 weight cannot be used without its scale",
            unscaled.len()
        )),
    }
}

#[cfg(test)]
#[path = "fp8_tensor_tests.rs"]
mod fp8_tensor_tests;
