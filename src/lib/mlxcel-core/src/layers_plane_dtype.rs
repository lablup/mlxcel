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

//! Load-time dtype checks for packed quantized planes (issue #4119).
//!
//! MLX validates a packed plane's dtypes inside `quantized_matmul`,
//! `dequantize` and `gather_qmm`, at the first forward, and those calls cross
//! the cxx bridge as `UniquePtr<MlxArray>` rather than `Result`, so a throw
//! there aborts the process instead of failing the load. Every packed-plane
//! loader runs these two checks so the same mistake is a load error wherever
//! the plane lands.

use crate::dtype;

/// Refuse a packed quantized plane whose weight is not `uint32`.
///
/// MLX's `validate_quantized_input` throws "The weight matrix should be
/// uint32" otherwise (issues #4107, #4110, #4119).
///
/// Used by: [`super::UnifiedLinear::from_weights_with_mode`],
///          [`super::QuantizedEmbedding::from_weights_with_mode`],
///          [`super::FusedQKVLinear`]'s quantized path,
///          [`super::QuantizedMultiLinear::from_weights`], `mla::absorb`'s
///          quantized `kv_b_proj` fold (issue #4115), `mla::kv_b_split`, the
///          MoE expert-plane loaders in the model crate
///          (`switch_layers::check_expert_plane_dtypes`), the DeepSeek v4.1
///          engram table, and the DeepSeek v3 / v3.2, Bailing hybrid, Kimi
///          Linear, LongCat ngram and Youtu VL `kv_b_proj` sanitize sites
pub fn check_packed_weight_dtype(weight_name: &str, dt: i32) -> Result<(), String> {
    if dt != dtype::UINT32 {
        return Err(format!(
            "unexpected {weight_name} dtype {}: a packed quantized plane must be uint32",
            dtype::name(dt)
        ));
    }
    Ok(())
}

/// Refuse a bias-free (block-float) plane whose scales are not `uint8`.
///
/// A plane without `.biases` can only be mxfp4, nvfp4 or mxfp8, and MLX's
/// `validate_mode_with_type` throws "Scale type must be uint8" for any of
/// them whose scales are another dtype. An affine plane, which ships
/// `.biases`, keeps its float scales and does not reach this check.
///
/// Used by: [`super::UnifiedLinear::from_weights_with_mode`],
///          [`super::QuantizedEmbedding::from_weights_with_mode`],
///          [`super::FusedQKVLinear`]'s quantized path,
///          [`super::QuantizedMultiLinear::from_weights`], the MoE
///          expert-plane loaders in the model crate
///          (`switch_layers::check_expert_plane_dtypes`) and the DeepSeek v4.1
///          engram table
pub fn check_block_float_scales_dtype(
    weight_name: &str,
    scales_name: &str,
    dt: i32,
) -> Result<(), String> {
    if dt != dtype::UINT8 {
        return Err(format!(
            "unexpected {scales_name} dtype {}: {weight_name} ships no .biases plane, so it is \
             block-float, whose scales MLX requires to be uint8; it throws \"Scale type must be \
             uint8\" inside quantized_matmul, an uncatchable abort at the first forward rather \
             than a load error",
            dtype::name(dt)
        ));
    }
    Ok(())
}
