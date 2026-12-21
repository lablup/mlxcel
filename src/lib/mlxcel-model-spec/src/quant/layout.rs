// Copyright 2025-2026 Lablup Inc. and Jeongkyu Shin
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

//! Shape-only quantization layout rules.
//!
//! What a packed plane's shapes (and its scale dtype) say about its bits,
//! group size and block-float mode. These rules read no tensor data, so they
//! live here and `mlxcel-core` keeps thin `MlxArray` wrappers over them
//! (issue #4193); the OpenXLA loader applies the same rules to safetensors
//! headers.

/// Affine widths a loaded checkpoint may use: MLX's own set plus 1 bit, which
/// mlxcel runs with its own kernels (issue #1370).
///
/// Kept apart from `mlxcel_core::layers::SUPPORTED_AFFINE_BITS` because that
/// constant answers a producer's question ("what can MLX's affine quantize
/// kernel emit"), which 1 bit is not: `split-mtp` and gemma4's per-module
/// override validation read it and must keep refusing a width nothing in the
/// tree can produce.
///
/// Used by: [`infer_quantization_bits`]
pub const LOADABLE_AFFINE_BITS: [i32; 7] = [1, 2, 3, 4, 5, 6, 8];

/// Infer actual per-tensor quantization bits from weight and scales shapes.
///
/// MLX stores affine-quantized linears as:
/// - `weight`: u32 packed, shape `(..., out_features, packed_in_features)`
/// - `scales`: float, shape `(..., out_features, num_groups)`
///
/// with the invariant `packed_in_features * 32 == bits * num_groups * group_size`.
///
/// When `caller_bits` is consistent with the observed shapes, it is returned
/// unchanged. When it is not (e.g. per-layer override where a gate is stored
/// at 8-bit while the rest of the model is 4-bit), this infers the actual bits
/// by trusting `group_size` and solving the invariant.
///
/// This mirrors the upstream `nn.quantize(class_predicate=...)` pattern used
/// by mlx-lm/mlx-vlm, which emits per-path bit overrides in `config.quantization`
/// (e.g. Qwen3.5/3.6 MoE router gates).
///
/// Returns an error only when the inferred bits are not in
/// [`LOADABLE_AFFINE_BITS`] — in that case `group_size` itself is likely
/// wrong.
pub fn infer_quantization_bits(
    weight_shape: &[i32],
    scales_shape: &[i32],
    group_size: i32,
    caller_bits: i32,
) -> Result<i32, String> {
    let (Some(&packed_in), Some(&num_groups)) = (weight_shape.last(), scales_shape.last()) else {
        return Ok(caller_bits);
    };
    if group_size <= 0 || packed_in <= 0 || num_groups <= 0 {
        return Ok(caller_bits);
    }

    let numerator = packed_in.checked_mul(32).ok_or_else(|| {
        format!(
            "Quantized weight shape overflow: packed_in={}, weight.shape={:?}",
            packed_in, weight_shape
        )
    })?;
    let denominator = num_groups.checked_mul(group_size).ok_or_else(|| {
        format!(
            "Quantized scales shape overflow: num_groups={}, group_size={}",
            num_groups, group_size
        )
    })?;
    if denominator == 0 || numerator % denominator != 0 {
        return Err(format!(
            "Quantized weight shape inconsistency: weight.shape={:?}, scales.shape={:?}, \
             group_size={}: cannot derive integer bits",
            weight_shape, scales_shape, group_size
        ));
    }
    let inferred_bits = numerator / denominator;
    if inferred_bits == caller_bits {
        return Ok(caller_bits);
    }
    if !LOADABLE_AFFINE_BITS.contains(&inferred_bits) {
        let accepted = LOADABLE_AFFINE_BITS
            .iter()
            .map(i32::to_string)
            .collect::<Vec<_>>()
            .join(",");
        return Err(format!(
            "Quantized weight shape inconsistency: inferred bits={} not in {{{}}}; \
             weight.shape={:?}, scales.shape={:?}, group_size={}, caller_bits={}",
            inferred_bits, accepted, weight_shape, scales_shape, group_size, caller_bits
        ));
    }
    Ok(inferred_bits)
}

/// The `(mode, group_size, bits)` a bias-free block-float plane's shapes
/// describe, or `None` when the scales are not the byte plane block-float
/// stores (affine scales are floating point).
///
/// `scales_are_bytes` says whether the scale plane's dtype is `uint8`, the
/// only dtype MLX stores E8M0 / E4M3 block scales in. MLX packs
/// `bits * in / 32` words per row and stores `in / group_size` scales, so
/// `words / groups = bits * group_size / 32` is 2 for NVFP4 (4-bit, group 16),
/// 4 for MXFP4 (4-bit, group 32) and 8 for MXFP8 (8-bit, group 32). Those three
/// are the only bias-free modes MLX runs, and each has a distinct ratio, so the
/// ratio alone identifies the layer.
///
/// The dtype / shape-only form of `mlxcel_core::layers`'s
/// `infer_plane_block_float_layout`, which reads the same three facts off its
/// `MlxArray`s and calls this.
#[must_use]
pub fn block_float_layout(
    scales_are_bytes: bool,
    weight_shape: &[i32],
    scales_shape: &[i32],
) -> Option<(&'static str, i32, i32)> {
    if !scales_are_bytes {
        return None;
    }
    let words = *weight_shape.last()?;
    let groups = *scales_shape.last()?;
    if words < 1 || groups < 1 || words % groups != 0 {
        return None;
    }
    match words / groups {
        2 => Some(("nvfp4", 16, 4)),
        4 => Some(("mxfp4", 32, 4)),
        8 => Some(("mxfp8", 32, 8)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn affine_bits_are_solved_from_shapes_when_the_declaration_disagrees() {
        // A 6-bit override inside a 4-bit model: in=4096, gs=64.
        assert_eq!(
            infer_quantization_bits(&[1024, 768], &[1024, 64], 64, 4),
            Ok(6)
        );
        assert_eq!(
            infer_quantization_bits(&[1024, 512], &[1024, 64], 64, 4),
            Ok(4)
        );
        // Degenerate shapes trust the caller.
        assert_eq!(infer_quantization_bits(&[], &[], 64, 4), Ok(4));
        assert_eq!(infer_quantization_bits(&[0, 0], &[0, 0], 64, 4), Ok(4));
        // A width nothing loads is a hard error, not a silent fallback.
        assert!(infer_quantization_bits(&[16, 7], &[16, 1], 32, 4).is_err());
        assert!(infer_quantization_bits(&[16, 112], &[16, 32], 16, 4).is_err());
    }

    #[test]
    fn block_float_layout_reads_the_mode_off_the_word_to_group_ratio() {
        assert_eq!(
            block_float_layout(true, &[2048, 256], &[2048, 128]),
            Some(("nvfp4", 16, 4))
        );
        assert_eq!(
            block_float_layout(true, &[32, 2880, 360], &[32, 2880, 90]),
            Some(("mxfp4", 32, 4))
        );
        assert_eq!(
            block_float_layout(true, &[64, 512], &[64, 64]),
            Some(("mxfp8", 32, 8))
        );
        // Floating scales are affine whatever the ratio.
        assert_eq!(block_float_layout(false, &[2048, 256], &[2048, 128]), None);
        // A ratio no block-float mode has.
        assert_eq!(block_float_layout(true, &[64, 48], &[64, 16]), None);
        assert_eq!(block_float_layout(true, &[64, 50], &[64, 16]), None);
        assert_eq!(block_float_layout(true, &[], &[64, 16]), None);
    }
}
