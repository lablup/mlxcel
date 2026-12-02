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

//! Qwen3-VL Vision Encoder
//!
//! Evolution of Qwen2-VL vision encoder with:
//! - LayerNorm + GELU MLP (like Qwen2-VL, not Qwen2.5-VL's RMSNorm + SwiGLU)
//! - Learned position embeddings with bilinear interpolation (new)
//! - DeepStack multi-layer visual injection
//! - No windowed attention (simpler than Qwen2.5-VL)
//! - cu_seqlens = h * w per frame (not multiplied by spatial_merge_unit)
//! - Fused SDPA head-dim padding to match upstream MLX kernel preferences
//!
//! Used by: Qwen3-VL, Qwen3-VL MoE, Qwen3.5 / 3.6 VLM, Qwen3-Omni MoE, Cohere Compass, Qwen3.8-Flash-Next
//! Reference: https://github.com/Blaizzy/mlx-vlm/blob/main/mlx_vlm/models/qwen3_vl/vision.py

use super::qwen2_vl::{VisionRotaryEmbedding, concat_many};
use mlxcel_core::layers::{LayerNorm, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::utils::GeluActivation;
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use serde::Deserialize;

/// Test-only observation points for localizing Qwen3-VL vision-tower parity.
#[cfg(any(test, feature = "test-utils"))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Qwen3VLVisionStage {
    InputPatches,
    PatchEmbed,
    PositionEmbedding,
    AfterPositionEmbedding,
    RotaryPositionEmbedding,
    BlockAttention { layer: usize },
    BlockAfterAttention { layer: usize },
    BlockMlp { layer: usize },
    BlockOutput { layer: usize },
    DeepStack { stack: usize, layer: usize },
    PreMerger,
    PostMerger,
}

#[cfg(any(test, feature = "test-utils"))]
impl Qwen3VLVisionStage {
    pub fn label(&self) -> String {
        match self {
            Self::InputPatches => "input_patches".to_string(),
            Self::PatchEmbed => "patch_embed".to_string(),
            Self::PositionEmbedding => "position_embedding".to_string(),
            Self::AfterPositionEmbedding => "after_position_embedding".to_string(),
            Self::RotaryPositionEmbedding => "rotary_position_embedding".to_string(),
            Self::BlockAttention { layer } => format!("block_{layer:02}_attention"),
            Self::BlockAfterAttention { layer } => format!("block_{layer:02}_after_attention"),
            Self::BlockMlp { layer } => format!("block_{layer:02}_mlp"),
            Self::BlockOutput { layer } => format!("block_{layer:02}_output"),
            Self::DeepStack { stack, layer } => format!("deepstack_{stack}_after_block_{layer:02}"),
            Self::PreMerger => "pre_merger".to_string(),
            Self::PostMerger => "post_merger".to_string(),
        }
    }
}

/// Qwen3-VL vision encoder configuration
#[derive(Debug, Clone, Deserialize)]
pub struct Qwen3VLVisionConfig {
    #[serde(default = "default_depth")]
    pub depth: usize,
    pub hidden_size: usize,
    #[serde(default = "default_intermediate_size")]
    pub intermediate_size: usize,
    #[serde(default = "default_out_hidden_size")]
    pub out_hidden_size: usize,
    #[serde(default = "default_num_heads")]
    pub num_heads: usize,
    #[serde(default = "default_patch_size")]
    pub patch_size: usize,
    #[serde(default = "default_spatial_merge_size")]
    pub spatial_merge_size: usize,
    #[serde(default = "default_temporal_patch_size")]
    pub temporal_patch_size: usize,
    #[serde(alias = "in_chans", default = "default_in_channels")]
    pub in_channels: usize,
    #[serde(default = "default_num_position_embeddings")]
    pub num_position_embeddings: usize,
    #[serde(default)]
    pub deepstack_visual_indexes: Vec<usize>,
    /// Quantization group_size (inherited from top-level config)
    #[serde(default)]
    pub quant_group_size: i32,
    /// Quantization bits (inherited from top-level config)
    #[serde(default)]
    pub quant_bits: i32,
}

fn default_depth() -> usize {
    32
}
fn default_intermediate_size() -> usize {
    3420
}
fn default_out_hidden_size() -> usize {
    1536
}
fn default_num_heads() -> usize {
    16
}
fn default_patch_size() -> usize {
    14
}
fn default_spatial_merge_size() -> usize {
    2
}
fn default_temporal_patch_size() -> usize {
    2
}
fn default_in_channels() -> usize {
    3
}
fn default_num_position_embeddings() -> usize {
    2304
}

// Helper: load LayerNorm from weights.
fn load_layer_norm(weights: &WeightMap, prefix: &str, eps: f32) -> Result<LayerNorm, String> {
    let weight_key = format!("{}.weight", prefix);
    let bias_key = format!("{}.bias", prefix);

    let weight = weights
        .get(&weight_key)
        .map(|w| mlxcel_core::copy(w))
        .ok_or_else(|| format!("Weight not found: {}", weight_key))?;
    let bias = weights.get(&bias_key).map(|b| mlxcel_core::copy(b));

    Ok(LayerNorm::new(weight, bias, eps))
}

// PatchEmbed - Conv3d degenerated to Linear (same as Qwen2-VL/2.5-VL).
struct PatchEmbed {
    proj_weight: UniquePtr<MlxArray>,
    proj_bias: Option<UniquePtr<MlxArray>>,
    in_channels: usize,
    temporal_patch_size: usize,
    patch_size: usize,
}

impl PatchEmbed {
    fn from_weights(
        weights: &WeightMap,
        config: &Qwen3VLVisionConfig,
        prefix: &str,
    ) -> Result<Self, String> {
        let weight_key = format!("{}.proj.weight", prefix);
        let w = weights
            .get(&weight_key)
            .ok_or_else(|| format!("Missing {}", weight_key))?;

        let shape = mlxcel_core::array_shape(w);
        let out_features = config.hidden_size as i32;
        let in_features = (config.in_channels
            * config.temporal_patch_size
            * config.patch_size
            * config.patch_size) as i32;

        // Handle Conv3d weight shape -> 2D Linear weight
        let w_reshaped = if shape.len() == 5 {
            // MLX Conv3d weight: [out, kT, kH, kW, in_channels]
            // Reorder weight to [out, T, C, H, W] to match input layout
            let w_reordered = mlxcel_core::transpose_axes(w, &[0, 1, 4, 2, 3]);
            mlxcel_core::reshape(&w_reordered, &[out_features, in_features])
        } else if shape.len() == 2 {
            mlxcel_core::copy(w)
        } else {
            return Err(format!("Unexpected patch_embed weight shape: {:?}", shape));
        };

        let bias_key = format!("{}.proj.bias", prefix);
        let proj_bias = weights.get(&bias_key).map(|b| mlxcel_core::copy(b));

        Ok(Self {
            proj_weight: w_reshaped,
            proj_bias,
            in_channels: config.in_channels,
            temporal_patch_size: config.temporal_patch_size,
            patch_size: config.patch_size,
        })
    }

    fn forward(&self, hidden_states: &MlxArray) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(hidden_states);
        let total_elements = shape[0];
        let n = total_elements / self.temporal_patch_size as i32;
        let in_features =
            (self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size)
                as i32;

        let h = mlxcel_core::reshape(
            hidden_states,
            &[n, self.temporal_patch_size as i32, shape[1]],
        );
        let h = mlxcel_core::reshape(&h, &[n, in_features]);

        let wt = mlxcel_core::transpose(&self.proj_weight);
        let result = mlxcel_core::matmul(&h, &wt);
        match &self.proj_bias {
            Some(b) => mlxcel_core::add(&result, b),
            None => result,
        }
    }
}

// Learned Position Embeddings with Bilinear Interpolation.
//
// The table is held as a `UnifiedEmbedding`, so an export that quantizes
// `pos_embed` (affine `.scales`/`.biases` beside a packed `.weight`) is
// dequantized row by row on lookup instead of being gathered as packed words
// (#2388, Blaizzy/mlx-vlm#2304). `hidden_size` therefore comes from the config:
// a quantized table's second dimension is its packed width.
struct PositionEmbedding {
    table: UnifiedEmbedding, // [num_position_embeddings, hidden_size]
    hidden_size: i32,
    num_grid_per_side: i32, // sqrt(num_position_embeddings)
}

impl PositionEmbedding {
    fn from_weights(
        weights: &WeightMap,
        prefix: &str,
        config: &Qwen3VLVisionConfig,
    ) -> Result<Self, String> {
        let table = UnifiedEmbedding::from_weights(
            weights,
            prefix,
            config.quant_group_size,
            config.quant_bits,
        )?;

        let num_grid_per_side = (config.num_position_embeddings as f64).sqrt() as i32;

        Ok(Self {
            table,
            hidden_size: config.hidden_size as i32,
            num_grid_per_side,
        })
    }

    /// Fast bilinear interpolation of position embeddings
    /// Returns: [total_merged_tokens, hidden_size]
    fn fast_pos_embed_interpolate(
        &self,
        grid_thw: &[(i32, i32, i32)],
        spatial_merge_size: usize,
    ) -> UniquePtr<MlxArray> {
        let grid = self.num_grid_per_side;
        let merge = spatial_merge_size as i32;

        // Build index and weight arrays for all 4 bilinear corners
        let mut idx_lists: [Vec<i32>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut weight_lists: [Vec<f32>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];

        for &(_, h, w) in grid_thw {
            // Compute interpolation indices/weights for this image
            let h_step = if h > 1 {
                (grid - 1) as f32 / (h - 1) as f32
            } else {
                0.0
            };
            let w_step = if w > 1 {
                (grid - 1) as f32 / (w - 1) as f32
            } else {
                0.0
            };

            for hi in 0..h {
                let h_idx = hi as f32 * h_step;
                let h_floor = h_idx.floor() as i32;
                let h_ceil = (h_floor + 1).min(grid - 1);
                let dh = h_idx - h_floor as f32;

                for wi in 0..w {
                    let w_idx = wi as f32 * w_step;
                    let w_floor = w_idx.floor() as i32;
                    let w_ceil = (w_floor + 1).min(grid - 1);
                    let dw = w_idx - w_floor as f32;

                    // 4 corners: (floor_h, floor_w), (floor_h, ceil_w), (ceil_h, floor_w), (ceil_h, ceil_w)
                    idx_lists[0].push(h_floor * grid + w_floor);
                    idx_lists[1].push(h_floor * grid + w_ceil);
                    idx_lists[2].push(h_ceil * grid + w_floor);
                    idx_lists[3].push(h_ceil * grid + w_ceil);

                    weight_lists[0].push((1.0 - dh) * (1.0 - dw));
                    weight_lists[1].push((1.0 - dh) * dw);
                    weight_lists[2].push(dh * (1.0 - dw));
                    weight_lists[3].push(dh * dw);
                }
            }
        }

        let total_hw: i32 = idx_lists[0].len() as i32;

        // Build [4, total_hw] index tensor and [4, total_hw] weight tensor
        let mut all_idx = Vec::with_capacity((4 * total_hw) as usize);
        let mut all_wt = Vec::with_capacity((4 * total_hw) as usize);
        for i in 0..4 {
            all_idx.extend_from_slice(&idx_lists[i]);
            all_wt.extend_from_slice(&weight_lists[i]);
        }

        let idx_tensor = mlxcel_core::from_slice_i32(&all_idx, &[4, total_hw]);
        let wt_tensor = mlxcel_core::from_slice_f32(&all_wt, &[4, total_hw]);

        // Look up embeddings: [4, total_hw] -> [4, total_hw, hidden_size].
        // Keep the interpolation multiply/add in float32 even when the learned table is stored
        // as bf16/f16; the Transformers oracle applies float interpolation weights to the
        // embedding rows instead of quantizing the bilinear weights to the table dtype.
        let idx_flat = mlxcel_core::flatten(&idx_tensor);
        let embeds = self.table.forward(&idx_flat);
        let embeds = mlxcel_core::astype(&embeds, mlxcel_core::dtype::FLOAT32);
        let hidden_size = self.hidden_size;
        let embeds = mlxcel_core::reshape(&embeds, &[4, total_hw, hidden_size]);

        // Multiply by weights: [4, total_hw, 1] * [4, total_hw, hidden_size]
        let wt_expanded = mlxcel_core::reshape(&wt_tensor, &[4, total_hw, 1]);
        let weighted = mlxcel_core::multiply(&embeds, &wt_expanded);

        // Sum 4 corners -> [total_hw, hidden_size]
        let c0 = mlxcel_core::slice(&weighted, &[0, 0, 0], &[1, total_hw, hidden_size]);
        let c1 = mlxcel_core::slice(&weighted, &[1, 0, 0], &[2, total_hw, hidden_size]);
        let c2 = mlxcel_core::slice(&weighted, &[2, 0, 0], &[3, total_hw, hidden_size]);
        let c3 = mlxcel_core::slice(&weighted, &[3, 0, 0], &[4, total_hw, hidden_size]);
        let c0 = mlxcel_core::squeeze_axis(&c0, 0);
        let c1 = mlxcel_core::squeeze_axis(&c1, 0);
        let c2 = mlxcel_core::squeeze_axis(&c2, 0);
        let c3 = mlxcel_core::squeeze_axis(&c3, 0);

        let sum01 = mlxcel_core::add(&c0, &c1);
        let sum23 = mlxcel_core::add(&c2, &c3);
        let patch_pos_embeds = mlxcel_core::add(&sum01, &sum23);

        // Split by images, permute with spatial_merge_size, tile by temporal
        let mut split_start = 0;
        let mut result_parts: Vec<UniquePtr<MlxArray>> = Vec::new();

        for &(t, h, w) in grid_thw {
            let hw = h * w;
            let part = mlxcel_core::slice(
                &patch_pos_embeds,
                &[split_start, 0],
                &[split_start + hw, hidden_size],
            );
            split_start += hw;

            // Tile by temporal dimension
            let tiled = if t > 1 {
                mlxcel_core::tile(&part, &[t, 1])
            } else {
                mlxcel_core::copy(part.as_ref().unwrap())
            };

            // Reshape and permute for spatial merge:
            // [t*h*w, D] -> [t, h, w, D] -> [t, h/m, m, w/m, m, D] -> [t, h/m, w/m, m, m, D] -> flatten
            let feature_dim = hidden_size;
            let h_merged = h / merge;
            let w_merged = w / merge;

            let reshaped = mlxcel_core::reshape(&tiled, &[t, h, w, feature_dim]);
            let reshaped = mlxcel_core::reshape(
                &reshaped,
                &[t, h_merged, merge, w_merged, merge, feature_dim],
            );
            // transpose: [t, h/m, m, w/m, m, D] -> [t, h/m, w/m, m, m, D]
            let permuted = mlxcel_core::transpose_axes(&reshaped, &[0, 1, 3, 2, 4, 5]);
            let flattened = mlxcel_core::reshape(&permuted, &[-1, feature_dim]);

            result_parts.push(flattened);
        }

        if result_parts.len() == 1 {
            result_parts.into_iter().next().unwrap()
        } else {
            concat_many(&result_parts, 0)
        }
    }
}

// Vision Attention - fused QKV, same as Qwen2-VL.
//
// Qwen3-VL uses head dimensions (e.g. 72/96) that do not always map to the
// fused MLX SDPA kernel's preferred widths. Matching upstream `mlx-vlm`, pad
// the head dimension to the next supported fused width, run attention, then
// slice the result back to the original size.
fn fused_sdpa_target_dim(head_dim: i32) -> i32 {
    const SUPPORTED_FUSED_HEAD_DIMS: [i32; 3] = [64, 80, 128];
    SUPPORTED_FUSED_HEAD_DIMS
        .into_iter()
        .find(|&candidate| head_dim <= candidate)
        .unwrap_or(head_dim)
}

fn sdpa_pad_width(ndim: usize, original_dim: i32, target_dim: i32) -> Option<Vec<i32>> {
    if target_dim <= original_dim {
        return None;
    }

    let mut pad_width = vec![0; ndim * 2];
    pad_width[ndim * 2 - 1] = target_dim - original_dim;
    Some(pad_width)
}

fn ensure_fused_sdpa(
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    scale: f32,
    mask: Option<&MlxArray>,
) -> UniquePtr<MlxArray> {
    let head_dim = *mlxcel_core::array_shape(q)
        .last()
        .expect("vision attention queries should have a head dimension");
    let target_dim = fused_sdpa_target_dim(head_dim);
    let mask_ptr = mask.map_or(std::ptr::null(), |mask| mask as *const MlxArray);

    if let Some(pad_width) = sdpa_pad_width(mlxcel_core::array_ndim(q), head_dim, target_dim) {
        let q = mlxcel_core::pad(q, &pad_width, 0.0);
        let k = mlxcel_core::pad(k, &pad_width, 0.0);
        let v = mlxcel_core::pad(v, &pad_width, 0.0);
        let attn =
            unsafe { mlxcel_core::layers::attention_from_ptr(&q, &k, &v, scale, mask_ptr, 0.0, 0) };
        mlxcel_core::slice_last_dim(&attn, 0, head_dim)
    } else {
        unsafe { mlxcel_core::layers::attention_from_ptr(q, k, v, scale, mask_ptr, 0.0, 0) }
    }
}

struct VisionAttention {
    qkv: UnifiedLinear,
    proj: UnifiedLinear,
    num_heads: i32,
    head_dim: i32,
    scale: f32,
}

#[cfg(any(test, feature = "xla-diagnostics", feature = "xla-diagnostics-cpu"))]
fn diagnostic_dense_linear_from_weight_f32(
    input: &MlxArray,
    weight: &MlxArray,
    bias: Option<&MlxArray>,
) -> UniquePtr<MlxArray> {
    let input = mlxcel_core::astype(input, mlxcel_core::dtype::FLOAT32);
    let weight = mlxcel_core::astype(weight, mlxcel_core::dtype::FLOAT32);
    let weight = mlxcel_core::transpose(&weight);
    let output = mlxcel_core::matmul(&input, &weight);
    match bias {
        Some(bias) => {
            let bias = mlxcel_core::astype(bias, mlxcel_core::dtype::FLOAT32);
            mlxcel_core::add(&output, &bias)
        }
        None => output,
    }
}

/// Run one checkpoint projection with the exact affine-to-F32 host widening
/// used by the IREE loader, followed by an MLX dense F32 matmul. This is
/// diagnostics-only: production eager inference keeps its fused QMM path.
#[cfg(any(feature = "xla-diagnostics", feature = "xla-diagnostics-cpu"))]
fn diagnostic_dense_linear_f32(
    linear: &UnifiedLinear,
    input: &MlxArray,
) -> Result<UniquePtr<MlxArray>, String> {
    let (weight, bias) = match linear {
        UnifiedLinear::Quantized { weight, bias } => {
            if weight.mode != "affine" {
                return Err(format!(
                    "Qwen3-VL host-dequant control requires affine weights, got {}",
                    weight.mode
                ));
            }
            if weight.global_scale.is_some() {
                return Err(
                    "Qwen3-VL IREE host-dequant control does not accept a global-scale sidecar"
                        .to_string(),
                );
            }
            let weight_shape = mlxcel_core::array_shape(&weight.weight);
            let [out, in_packed] = weight_shape.as_slice() else {
                return Err(format!(
                    "Qwen3-VL packed projection must be rank 2, got {weight_shape:?}"
                ));
            };
            let out = usize::try_from(*out)
                .map_err(|_| "Qwen3-VL packed projection rows must be non-negative".to_string())?;
            let in_packed = usize::try_from(*in_packed)
                .map_err(|_| "Qwen3-VL packed projection width must be non-negative".to_string())?;
            let bits = usize::try_from(weight.bits)
                .map_err(|_| "Qwen3-VL quantization bits must be non-negative".to_string())?;
            let group_size = usize::try_from(weight.group_size)
                .map_err(|_| "Qwen3-VL quantization group size must be non-negative".to_string())?;
            let biases = weight.biases.as_deref().ok_or_else(|| {
                "Qwen3-VL affine projection is missing quantization biases".to_string()
            })?;
            let scales_dtype = mlxcel_core::array_dtype(&weight.scales);
            let biases_dtype = mlxcel_core::array_dtype(biases);
            let scales_bf16 = match (scales_dtype, biases_dtype) {
                (mlxcel_core::dtype::BFLOAT16, mlxcel_core::dtype::BFLOAT16) => true,
                (mlxcel_core::dtype::FLOAT16, mlxcel_core::dtype::FLOAT16) => false,
                _ => {
                    return Err(format!(
                        "Qwen3-VL affine metadata must use matching F16 or BF16, got {scales_dtype}/{biases_dtype}"
                    ));
                }
            };
            let values = mlxcel_xla::dequantize_affine_f32_diagnostic(
                &mlxcel_core::array_to_raw_bytes(&weight.weight),
                &mlxcel_core::array_to_raw_bytes(&weight.scales),
                &mlxcel_core::array_to_raw_bytes(biases),
                out,
                in_packed,
                bits,
                group_size,
                scales_bf16,
            )?;
            let values_per_word = 32usize
                .checked_div(bits)
                .filter(|value| *value > 0)
                .ok_or_else(|| format!("invalid Qwen3-VL affine bit width {bits}"))?;
            let width = in_packed
                .checked_mul(values_per_word)
                .ok_or_else(|| "Qwen3-VL dequantized projection width overflowed".to_string())?;
            let out_i32 = i32::try_from(out)
                .map_err(|_| "Qwen3-VL projection rows do not fit i32".to_string())?;
            let width_i32 = i32::try_from(width)
                .map_err(|_| "Qwen3-VL projection width does not fit i32".to_string())?;
            (
                mlxcel_core::from_slice_f32(&values, &[out_i32, width_i32]),
                bias.as_deref(),
            )
        }
        UnifiedLinear::HadamardQuantized { .. } => {
            return Err(
                "Qwen3-VL IREE host-dequant control does not support rotated Hadamard planes"
                    .to_string(),
            );
        }
        UnifiedLinear::Regular(linear) => (
            mlxcel_core::astype(&linear.weight, mlxcel_core::dtype::FLOAT32),
            linear.bias.as_deref(),
        ),
    };
    Ok(diagnostic_dense_linear_from_weight_f32(
        input, &weight, bias,
    ))
}

/// Expanded f32 tables shared by every attention block in one tower forward.
struct VisionRotaryTables {
    cos: UniquePtr<MlxArray>,
    sin: UniquePtr<MlxArray>,
}

impl VisionRotaryTables {
    fn new(freqs: &MlxArray) -> Self {
        debug_assert_eq!(mlxcel_core::array_shape(freqs).len(), 2);
        // [patches, head_dim / 2] -> [patches, 1, head_dim].
        let freqs = mlxcel_core::expand_dims(freqs, 1);
        Self {
            cos: mlxcel_core::tile(&mlxcel_core::cos(&freqs), &[1, 1, 2]),
            sin: mlxcel_core::tile(&mlxcel_core::sin(&freqs), &[1, 1, 2]),
        }
    }

    // Eager rotary application reusing the hoisted f32 tables. Wrapping this in
    // `mlx::core::compile` was measured and rejected on both backends (#3634):
    // - NVIDIA GB10 (CUDA, 6 paired runs): first-use regressed +1222..1230 ms
    //   even with primed disk caches; warm deltas crossed zero (-0.65 / -0.44 ms).
    // - Apple M1 Ultra (Metal, 4 paired runs vs hoisted eager): 256x256 warm
    //   regressed +0.27 ms [+0.06, +0.86] in 4/4 pairs (first +2.26 ms);
    //   640x384 first +6.17 ms, warm -0.34 ms [-0.94, +2.30] (crosses zero).
    fn apply(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let orig_dtype = mlxcel_core::array_dtype(x);
        let x_f32 = mlxcel_core::astype(x, mlxcel_core::dtype::FLOAT32);
        let rotated = super::qwen2_vl::rotate_half(&x_f32);
        let term1 = mlxcel_core::multiply(&x_f32, &self.cos);
        let term2 = mlxcel_core::multiply(&rotated, &self.sin);
        let output = mlxcel_core::add(&term1, &term2);
        mlxcel_core::astype(&output, orig_dtype)
    }
}

impl VisionAttention {
    fn from_weights(
        weights: &WeightMap,
        config: &Qwen3VLVisionConfig,
        prefix: &str,
        gs: i32,
        bits: i32,
    ) -> Result<Self, String> {
        let qkv = UnifiedLinear::from_weights(weights, &format!("{}.attn.qkv", prefix), gs, bits)?;
        let proj =
            UnifiedLinear::from_weights(weights, &format!("{}.attn.proj", prefix), gs, bits)?;
        let head_dim = (config.hidden_size / config.num_heads) as i32;

        Ok(Self {
            qkv,
            proj,
            num_heads: config.num_heads as i32,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
        })
    }

    fn forward(
        &self,
        x: &MlxArray,
        cu_seqlens: &[i32],
        rotary_pos_emb: &VisionRotaryTables,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let seq_length = shape[0];

        let qkv = self.qkv.forward(x);
        let qkv = mlxcel_core::reshape(&qkv, &[seq_length, 3, self.num_heads, self.head_dim]);
        let qkv = mlxcel_core::transpose_axes(&qkv, &[1, 0, 2, 3]);

        let q = mlxcel_core::slice(
            &qkv,
            &[0, 0, 0, 0],
            &[1, seq_length, self.num_heads, self.head_dim],
        );
        let k = mlxcel_core::slice(
            &qkv,
            &[1, 0, 0, 0],
            &[2, seq_length, self.num_heads, self.head_dim],
        );
        let v = mlxcel_core::slice(
            &qkv,
            &[2, 0, 0, 0],
            &[3, seq_length, self.num_heads, self.head_dim],
        );
        let q = mlxcel_core::squeeze_axis(&q, 0);
        let k = mlxcel_core::squeeze_axis(&k, 0);
        let v = mlxcel_core::squeeze_axis(&v, 0);

        let q = rotary_pos_emb.apply(&q);
        let k = rotary_pos_emb.apply(&k);

        // [seq, heads, head_dim] -> [1, heads, seq, head_dim]
        let q = mlxcel_core::transpose_axes(&q, &[1, 0, 2]);
        let k = mlxcel_core::transpose_axes(&k, &[1, 0, 2]);
        let v = mlxcel_core::transpose_axes(&v, &[1, 0, 2]);
        let q = mlxcel_core::expand_dims(&q, 0);
        let k = mlxcel_core::expand_dims(&k, 0);
        let v = mlxcel_core::expand_dims(&v, 0);

        // Per-segment attention
        let num_segments = cu_seqlens.len() - 1;
        let mut attn_outputs = Vec::with_capacity(num_segments);

        for seg in 0..num_segments {
            let start = cu_seqlens[seg];
            let end = cu_seqlens[seg + 1];

            let q_seg = mlxcel_core::slice(
                &q,
                &[0, 0, start, 0],
                &[1, self.num_heads, end, self.head_dim],
            );
            let k_seg = mlxcel_core::slice(
                &k,
                &[0, 0, start, 0],
                &[1, self.num_heads, end, self.head_dim],
            );
            let v_seg = mlxcel_core::slice(
                &v,
                &[0, 0, start, 0],
                &[1, self.num_heads, end, self.head_dim],
            );

            let attn = ensure_fused_sdpa(&q_seg, &k_seg, &v_seg, self.scale, None);
            attn_outputs.push(attn);
        }

        let output = if attn_outputs.len() == 1 {
            attn_outputs.into_iter().next().unwrap()
        } else {
            concat_many(&attn_outputs, 2)
        };

        let output = mlxcel_core::squeeze_axis(&output, 0);
        let output = mlxcel_core::transpose_axes(&output, &[1, 0, 2]);
        let output = mlxcel_core::reshape(&output, &[seq_length, -1]);

        self.proj.forward(&output)
    }

    #[cfg(any(feature = "xla-diagnostics", feature = "xla-diagnostics-cpu"))]
    fn forward_dequantized_f32(
        &self,
        x: &MlxArray,
        cu_seqlens: &[i32],
        rotary_pos_emb: &MlxArray,
    ) -> Result<UniquePtr<MlxArray>, String> {
        let shape = mlxcel_core::array_shape(x);
        let seq_length = shape[0];

        let qkv = diagnostic_dense_linear_f32(&self.qkv, x)?;
        let qkv = mlxcel_core::reshape(&qkv, &[seq_length, 3, self.num_heads, self.head_dim]);
        let qkv = mlxcel_core::transpose_axes(&qkv, &[1, 0, 2, 3]);

        let q = mlxcel_core::slice(
            &qkv,
            &[0, 0, 0, 0],
            &[1, seq_length, self.num_heads, self.head_dim],
        );
        let k = mlxcel_core::slice(
            &qkv,
            &[1, 0, 0, 0],
            &[2, seq_length, self.num_heads, self.head_dim],
        );
        let v = mlxcel_core::slice(
            &qkv,
            &[2, 0, 0, 0],
            &[3, seq_length, self.num_heads, self.head_dim],
        );
        let q = mlxcel_core::squeeze_axis(&q, 0);
        let k = mlxcel_core::squeeze_axis(&k, 0);
        let v = mlxcel_core::squeeze_axis(&v, 0);

        let q = super::qwen2_vl::apply_rotary_pos_emb_vision(&q, rotary_pos_emb);
        let k = super::qwen2_vl::apply_rotary_pos_emb_vision(&k, rotary_pos_emb);

        let q = mlxcel_core::expand_dims(&mlxcel_core::transpose_axes(&q, &[1, 0, 2]), 0);
        let k = mlxcel_core::expand_dims(&mlxcel_core::transpose_axes(&k, &[1, 0, 2]), 0);
        let v = mlxcel_core::expand_dims(&mlxcel_core::transpose_axes(&v, &[1, 0, 2]), 0);
        let mut attn_outputs = Vec::with_capacity(cu_seqlens.len().saturating_sub(1));
        for segment in cu_seqlens.windows(2) {
            let [start, end] = segment else {
                unreachable!("windows(2) always yields two boundaries");
            };
            let q_segment = mlxcel_core::slice(
                &q,
                &[0, 0, *start, 0],
                &[1, self.num_heads, *end, self.head_dim],
            );
            let k_segment = mlxcel_core::slice(
                &k,
                &[0, 0, *start, 0],
                &[1, self.num_heads, *end, self.head_dim],
            );
            let v_segment = mlxcel_core::slice(
                &v,
                &[0, 0, *start, 0],
                &[1, self.num_heads, *end, self.head_dim],
            );
            attn_outputs.push(ensure_fused_sdpa(
                &q_segment, &k_segment, &v_segment, self.scale, None,
            ));
        }

        let output = if attn_outputs.len() == 1 {
            attn_outputs
                .into_iter()
                .next()
                .expect("one attention segment")
        } else {
            concat_many(&attn_outputs, 2)
        };
        let output = mlxcel_core::squeeze_axis(&output, 0);
        let output = mlxcel_core::transpose_axes(&output, &[1, 0, 2]);
        let output = mlxcel_core::reshape(&output, &[seq_length, -1]);
        diagnostic_dense_linear_f32(&self.proj, &output)
    }
}

#[cfg(test)]
#[path = "qwen3_vl_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "qwen3_vl_stage_observer_tests.rs"]
mod stage_observer_tests;

#[cfg(test)]
#[path = "qwen3_vl_stage_dump_tests.rs"]
mod stage_dump_tests;

#[cfg(test)]
#[path = "qwen3_vl_pos_embed_tests.rs"]
mod pos_embed_tests;

// Vision MLP - GELU (like Qwen2-VL, NOT SwiGLU like Qwen2.5-VL).
// Weight keys: linear_fc1, linear_fc2 (not fc1/fc2 or gate_proj/up_proj/down_proj).
struct VisionMLP {
    linear_fc1: UnifiedLinear,
    linear_fc2: UnifiedLinear,
}

/// Hugging Face's `gelu_pytorch_tanh`, which Qwen3-VL vision checkpoints use
/// inside transformer blocks. The patch mergers intentionally keep exact GELU.
///
/// Evaluated in F32 to match the qualified IREE graph and cast back so the eager
/// encoder preserves its caller-visible dtype; the shared `mlxcel_core` helper
/// computes the same op sequence the private copy did (#2423).
const QWEN3_VL_BLOCK_GELU: GeluActivation = GeluActivation::TanhF32;

impl VisionMLP {
    fn from_weights(weights: &WeightMap, prefix: &str, gs: i32, bits: i32) -> Result<Self, String> {
        Ok(Self {
            linear_fc1: UnifiedLinear::from_weights(
                weights,
                &format!("{}.mlp.linear_fc1", prefix),
                gs,
                bits,
            )?,
            linear_fc2: UnifiedLinear::from_weights(
                weights,
                &format!("{}.mlp.linear_fc2", prefix),
                gs,
                bits,
            )?,
        })
    }

    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let h = self.linear_fc1.forward(x);
        let h = QWEN3_VL_BLOCK_GELU.apply(&h);
        self.linear_fc2.forward(&h)
    }

    #[cfg(any(feature = "xla-diagnostics", feature = "xla-diagnostics-cpu"))]
    fn forward_dequantized_f32(&self, x: &MlxArray) -> Result<UniquePtr<MlxArray>, String> {
        let hidden = diagnostic_dense_linear_f32(&self.linear_fc1, x)?;
        let hidden = QWEN3_VL_BLOCK_GELU.apply(&hidden);
        diagnostic_dense_linear_f32(&self.linear_fc2, &hidden)
    }
}

// VisionBlock - LayerNorm + GELU MLP.
struct VisionBlock {
    norm1: LayerNorm,
    norm2: LayerNorm,
    attn: VisionAttention,
    mlp: VisionMLP,
}

impl VisionBlock {
    fn from_weights(
        weights: &WeightMap,
        config: &Qwen3VLVisionConfig,
        prefix: &str,
        gs: i32,
        bits: i32,
    ) -> Result<Self, String> {
        Ok(Self {
            norm1: load_layer_norm(weights, &format!("{}.norm1", prefix), 1e-6)?,
            norm2: load_layer_norm(weights, &format!("{}.norm2", prefix), 1e-6)?,
            attn: VisionAttention::from_weights(weights, config, prefix, gs, bits)?,
            mlp: VisionMLP::from_weights(weights, prefix, gs, bits)?,
        })
    }

    fn forward(
        &self,
        hidden_states: &MlxArray,
        cu_seqlens: &[i32],
        rotary_pos_emb: &VisionRotaryTables,
    ) -> UniquePtr<MlxArray> {
        self.forward_with_observer(hidden_states, cu_seqlens, rotary_pos_emb, |_, _| {})
    }

    fn forward_with_observer<F>(
        &self,
        hidden_states: &MlxArray,
        cu_seqlens: &[i32],
        rotary_pos_emb: &VisionRotaryTables,
        mut observe: F,
    ) -> UniquePtr<MlxArray>
    where
        F: FnMut(VisionBlockDiagnosticStage, &MlxArray),
    {
        observe(VisionBlockDiagnosticStage::Input, hidden_states);
        let norm1 = self.norm1.forward(hidden_states);
        observe(VisionBlockDiagnosticStage::Norm1, &norm1);
        let attention = self.attn.forward(&norm1, cu_seqlens, rotary_pos_emb);
        observe(VisionBlockDiagnosticStage::Attention, &attention);
        let residual = mlxcel_core::add(hidden_states, &attention);
        observe(VisionBlockDiagnosticStage::PostAttentionResidual, &residual);
        let norm2 = self.norm2.forward(&residual);
        observe(VisionBlockDiagnosticStage::Norm2, &norm2);
        let mlp = self.mlp.forward(&norm2);
        observe(VisionBlockDiagnosticStage::Mlp, &mlp);
        let output = mlxcel_core::add(&residual, &mlp);
        observe(VisionBlockDiagnosticStage::Output, &output);
        output
    }

    #[cfg(any(feature = "xla-diagnostics", feature = "xla-diagnostics-cpu"))]
    fn forward_dequantized_f32(
        &self,
        hidden_states: &MlxArray,
        cu_seqlens: &[i32],
        rotary_pos_emb: &MlxArray,
    ) -> Result<UniquePtr<MlxArray>, String> {
        let norm1 = self.norm1.forward(hidden_states);
        let attention = self
            .attn
            .forward_dequantized_f32(&norm1, cu_seqlens, rotary_pos_emb)?;
        let residual = mlxcel_core::add(hidden_states, &attention);
        let norm2 = self.norm2.forward(&residual);
        let mlp = self.mlp.forward_dequantized_f32(&norm2)?;
        Ok(mlxcel_core::add(&residual, &mlp))
    }

    #[cfg(any(test, feature = "test-utils"))]
    fn forward_observed<F>(
        &self,
        hidden_states: &MlxArray,
        cu_seqlens: &[i32],
        rotary_pos_emb: &VisionRotaryTables,
        layer: usize,
        observe: &mut F,
    ) -> UniquePtr<MlxArray>
    where
        F: FnMut(Qwen3VLVisionStage, &MlxArray),
    {
        let normed = self.norm1.forward(hidden_states);
        let attn_out = self.attn.forward(&normed, cu_seqlens, rotary_pos_emb);
        observe(Qwen3VLVisionStage::BlockAttention { layer }, &attn_out);

        let h = mlxcel_core::add(hidden_states, &attn_out);
        observe(Qwen3VLVisionStage::BlockAfterAttention { layer }, &h);

        let normed = self.norm2.forward(&h);
        let mlp_out = self.mlp.forward(&normed);
        observe(Qwen3VLVisionStage::BlockMlp { layer }, &mlp_out);

        let h = mlxcel_core::add(&h, &mlp_out);
        observe(Qwen3VLVisionStage::BlockOutput { layer }, &h);
        h
    }
}

#[derive(Clone, Copy)]
enum VisionBlockDiagnosticStage {
    Input,
    Norm1,
    Attention,
    PostAttentionResidual,
    Norm2,
    Mlp,
    Output,
}

impl VisionBlockDiagnosticStage {
    #[cfg(any(test, feature = "xla-diagnostics", feature = "xla-diagnostics-cpu"))]
    const COUNT: usize = 7;

    #[cfg(any(test, feature = "xla-diagnostics", feature = "xla-diagnostics-cpu"))]
    fn index(self) -> usize {
        match self {
            Self::Input => 0,
            Self::Norm1 => 1,
            Self::Attention => 2,
            Self::PostAttentionResidual => 3,
            Self::Norm2 => 4,
            Self::Mlp => 5,
            Self::Output => 6,
        }
    }
}

// PatchMerger - LayerNorm + GELU MLP (projection to text hidden size).
// Weight keys: norm, linear_fc1, linear_fc2 (not ln_q/mlp.0/mlp.2).
// Has use_postshuffle_norm parameter:
// - Main merger: use_postshuffle_norm=false → norm on hidden_size, then reshape.
// - DeepStack mergers: use_postshuffle_norm=true → reshape first, then norm.
struct PatchMerger {
    norm: LayerNorm,
    linear_fc1: UnifiedLinear,
    linear_fc2: UnifiedLinear,
    hidden_size: usize,
    use_postshuffle_norm: bool,
}

impl PatchMerger {
    fn from_weights(
        weights: &WeightMap,
        prefix: &str,
        context_dim: usize,
        spatial_merge_size: usize,
        use_postshuffle_norm: bool,
        gs: i32,
        bits: i32,
    ) -> Result<Self, String> {
        let hidden_size = context_dim * spatial_merge_size * spatial_merge_size;
        let norm_dim = if use_postshuffle_norm {
            hidden_size
        } else {
            context_dim
        };
        // Load LayerNorm with the appropriate dimension
        let _ = norm_dim; // norm dimension is determined by weight shape
        let norm = load_layer_norm(weights, &format!("{}.norm", prefix), 1e-6)?;
        let linear_fc1 =
            UnifiedLinear::from_weights(weights, &format!("{}.linear_fc1", prefix), gs, bits)?;
        let linear_fc2 =
            UnifiedLinear::from_weights(weights, &format!("{}.linear_fc2", prefix), gs, bits)?;

        Ok(Self {
            norm,
            linear_fc1,
            linear_fc2,
            hidden_size,
            use_postshuffle_norm,
        })
    }

    #[cfg(any(test, feature = "test-utils"))]
    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        self.forward_with_observer(x, |_, _| {})
    }

    fn forward_with_observer<F>(&self, x: &MlxArray, mut observe: F) -> UniquePtr<MlxArray>
    where
        F: FnMut(PatchMergerStage, &MlxArray),
    {
        let h = if self.use_postshuffle_norm {
            // DeepStack: reshape first, then norm
            let reshaped = mlxcel_core::reshape(x, &[-1, self.hidden_size as i32]);
            self.norm.forward(&reshaped)
        } else {
            // Main merger: norm first, then reshape
            let normed = self.norm.forward(x);
            mlxcel_core::reshape(&normed, &[-1, self.hidden_size as i32])
        };
        observe(PatchMergerStage::NormalizedShuffled, &h);
        let h = self.linear_fc1.forward(&h);
        observe(PatchMergerStage::Fc1, &h);
        let h = mlxcel_core::gelu(&h);
        observe(PatchMergerStage::Activation, &h);
        self.linear_fc2.forward(&h)
    }
}

#[derive(Clone, Copy)]
enum PatchMergerStage {
    NormalizedShuffled,
    Fc1,
    Activation,
}

#[cfg(any(feature = "xla-diagnostics", feature = "xla-diagnostics-cpu"))]
impl PatchMergerStage {
    fn index(self) -> usize {
        match self {
            Self::NormalizedShuffled => 0,
            Self::Fc1 => 1,
            Self::Activation => 2,
        }
    }
}

// Qwen3-VL Vision Encoder Output (includes deepstack features).
/// Output from Qwen3-VL vision encoder including DeepStack features
pub struct Qwen3VLVisionEncoderOutput {
    pub hidden_states: UniquePtr<MlxArray>,
    pub deepstack_features: Vec<UniquePtr<MlxArray>>,
}

#[cfg(any(feature = "xla-diagnostics", feature = "xla-diagnostics-cpu"))]
pub struct Qwen3VLVisionEncoderDiagnosticOutput {
    pub output: Qwen3VLVisionEncoderOutput,
    pub patch_embeddings: UniquePtr<MlxArray>,
    pub position_embeddings: UniquePtr<MlxArray>,
    pub positioned_embeddings: UniquePtr<MlxArray>,
    /// Encoder block outputs in layer order. The final entry is the main
    /// merger input; configured DeepStack inputs are the corresponding
    /// `deepstack_visual_indexes` entries.
    pub block_hidden_states: Vec<UniquePtr<MlxArray>>,
    /// Input, norm1, attention, post-attention residual, norm2, MLP, and
    /// output for encoder block 0.
    pub block_0_states: Vec<UniquePtr<MlxArray>>,
    /// The same ordered stages for encoder block 2.
    pub block_2_states: Vec<UniquePtr<MlxArray>>,
    /// Normalized/shuffled input, first linear output, and GELU output.
    pub main_merger_states: Vec<UniquePtr<MlxArray>>,
    /// The same ordered merger stages for each DeepStack branch.
    pub deepstack_merger_states: Vec<Vec<UniquePtr<MlxArray>>>,
}

/// Same-input eager controls for distinguishing fused QMM accumulation from
/// explicitly dequantized dense F32 projection arithmetic.
#[cfg(any(feature = "xla-diagnostics", feature = "xla-diagnostics-cpu"))]
pub struct Qwen3VLVisionBlockProjectionControls {
    pub fused_qmm: UniquePtr<MlxArray>,
    pub host_dequant_dense_f32: UniquePtr<MlxArray>,
}

#[cfg_attr(
    not(any(feature = "xla-diagnostics", feature = "xla-diagnostics-cpu")),
    allow(dead_code)
)]
#[derive(Clone, Copy)]
enum VisionStage {
    PatchEmbedding,
    PositionEmbedding,
    PositionedEmbedding,
    Block(usize),
    Block0(VisionBlockDiagnosticStage),
    Block2(VisionBlockDiagnosticStage),
    MainMerger(PatchMergerStage),
    DeepStackMerger(usize, PatchMergerStage),
}

// Qwen3-VL Vision Encoder.
/// Qwen3-VL Vision Model with learned position embeddings and DeepStack
///
/// Used by: Qwen3-VL, Qwen3-VL MoE, Qwen3.5 / 3.6 VLM, Qwen3-Omni MoE, Cohere Compass, Qwen3.8-Flash-Next
pub struct Qwen3VLVisionEncoder {
    patch_embed: PatchEmbed,
    pos_embed: PositionEmbedding,
    rotary_pos_emb: VisionRotaryEmbedding,
    blocks: Vec<VisionBlock>,
    merger: PatchMerger,
    deepstack_merger_list: Vec<PatchMerger>,
    deepstack_visual_indexes: Vec<usize>,
    spatial_merge_size: usize,
}

impl Qwen3VLVisionEncoder {
    pub fn from_weights(
        weights: &WeightMap,
        config: &Qwen3VLVisionConfig,
        prefix: &str,
    ) -> Result<Self, String> {
        let gs = config.quant_group_size;
        let bits = config.quant_bits;

        let patch_embed =
            PatchEmbed::from_weights(weights, config, &format!("{}.patch_embed", prefix))?;
        let pos_embed =
            PositionEmbedding::from_weights(weights, &format!("{}.pos_embed", prefix), config)?;

        let head_dim = config.hidden_size / config.num_heads;
        let rotary_pos_emb = VisionRotaryEmbedding::new(head_dim / 2);

        let mut blocks = Vec::with_capacity(config.depth);
        for i in 0..config.depth {
            blocks.push(VisionBlock::from_weights(
                weights,
                config,
                &format!("{}.blocks.{}", prefix, i),
                gs,
                bits,
            )?);
        }

        // Main merger: use_postshuffle_norm=false
        let merger = PatchMerger::from_weights(
            weights,
            &format!("{}.merger", prefix),
            config.hidden_size,
            config.spatial_merge_size,
            false,
            gs,
            bits,
        )?;

        // DeepStack mergers: use_postshuffle_norm=true
        let mut deepstack_merger_list = Vec::with_capacity(config.deepstack_visual_indexes.len());
        for i in 0..config.deepstack_visual_indexes.len() {
            deepstack_merger_list.push(PatchMerger::from_weights(
                weights,
                &format!("{}.deepstack_merger_list.{}", prefix, i),
                config.hidden_size,
                config.spatial_merge_size,
                true,
                gs,
                bits,
            )?);
        }

        Ok(Self {
            patch_embed,
            pos_embed,
            rotary_pos_emb,
            blocks,
            merger,
            deepstack_merger_list,
            deepstack_visual_indexes: config.deepstack_visual_indexes.clone(),
            spatial_merge_size: config.spatial_merge_size,
        })
    }

    /// The flattened `[out, in * kT * kH * kW]` patch-embedding weight the tower
    /// multiplies patches by (loader layout tests, #2388).
    #[cfg(test)]
    pub(crate) fn patch_embed_weight(&self) -> &MlxArray {
        &self.patch_embed.proj_weight
    }

    /// Compute 2D rotary position embeddings from grid_thw
    fn rot_pos_emb(&self, grid_thw: &[(i32, i32, i32)]) -> UniquePtr<MlxArray> {
        let mut all_pos_ids: Vec<UniquePtr<MlxArray>> = Vec::new();
        let mut max_grid_dim: i32 = 0;
        let merge = self.spatial_merge_size as i32;

        for &(t, h, w) in grid_thw {
            if h > max_grid_dim {
                max_grid_dim = h;
            }
            if w > max_grid_dim {
                max_grid_dim = w;
            }

            // Create block indices and intra-block indices
            let merged_h = h / merge;
            let merged_w = w / merge;

            // Build position IDs with merge-size grouping
            // block_rows * merge + intra_row, block_cols * merge + intra_col
            let total = merged_h * merged_w * merge * merge;
            let mut h_coords = Vec::with_capacity(total as usize);
            let mut w_coords = Vec::with_capacity(total as usize);

            for bh in 0..merged_h {
                for bw in 0..merged_w {
                    for ih in 0..merge {
                        for iw in 0..merge {
                            h_coords.push(bh * merge + ih);
                            w_coords.push(bw * merge + iw);
                        }
                    }
                }
            }

            // Stack [total, 2] and tile by temporal
            let h_arr = mlxcel_core::from_slice_i32(&h_coords, &[total, 1]);
            let w_arr = mlxcel_core::from_slice_i32(&w_coords, &[total, 1]);
            let stacked = mlxcel_core::concatenate(&h_arr, &w_arr, 1);

            let tiled = if t > 1 {
                mlxcel_core::tile(&stacked, &[t, 1])
            } else {
                stacked
            };
            all_pos_ids.push(tiled);
        }

        let pos_ids = if all_pos_ids.len() == 1 {
            all_pos_ids.into_iter().next().unwrap()
        } else {
            concat_many(&all_pos_ids, 0)
        };

        let rotary_table = self.rotary_pos_emb.forward(max_grid_dim);
        let pos_ids_flat = mlxcel_core::flatten(&pos_ids);
        let all_freqs = mlxcel_core::take(&rotary_table, &pos_ids_flat, 0);
        let total_shape = mlxcel_core::array_shape(&pos_ids);
        let total_tokens = total_shape[0];
        let freq_shape = mlxcel_core::array_shape(&all_freqs);
        let half_dim = freq_shape[1];
        let all_freqs = mlxcel_core::reshape(&all_freqs, &[total_tokens, 2, half_dim]);
        mlxcel_core::reshape(&all_freqs, &[total_tokens, 2 * half_dim])
    }

    /// Compute cu_seqlens from grid_thw
    /// Qwen3-VL: cu_seqlens = h * w per frame (NOT multiplied by spatial_merge_unit)
    fn compute_cu_seqlens(grid_thw: &[(i32, i32, i32)]) -> Vec<i32> {
        let mut cu_seqlens = vec![0i32];
        let mut cumulative = 0i32;
        for &(t, h, w) in grid_thw {
            let seq_per_frame = h * w;
            for _ in 0..t {
                cumulative += seq_per_frame;
                cu_seqlens.push(cumulative);
            }
        }
        cu_seqlens
    }

    /// Forward pass returning hidden_states and deepstack features
    pub fn forward_with_grid(
        &self,
        hidden_states: &MlxArray,
        grid_thw: &[(i32, i32, i32)],
    ) -> Qwen3VLVisionEncoderOutput {
        self.forward_with_diagnostic_observer(hidden_states, grid_thw, |_, _| {})
    }

    #[cfg(any(feature = "xla-diagnostics", feature = "xla-diagnostics-cpu"))]
    pub fn forward_with_grid_diagnostics(
        &self,
        hidden_states: &MlxArray,
        grid_thw: &[(i32, i32, i32)],
    ) -> Qwen3VLVisionEncoderDiagnosticOutput {
        let mut patch_embeddings = None;
        let mut position_embeddings = None;
        let mut positioned_embeddings = None;
        let mut block_hidden_states = Vec::with_capacity(self.blocks.len());
        let mut block_0_states = Vec::with_capacity(VisionBlockDiagnosticStage::COUNT);
        let mut block_2_states = Vec::with_capacity(VisionBlockDiagnosticStage::COUNT);
        let mut main_merger_states = Vec::with_capacity(3);
        let mut deepstack_merger_states = (0..self.deepstack_merger_list.len())
            .map(|_| Vec::with_capacity(3))
            .collect::<Vec<_>>();
        let output =
            self.forward_with_diagnostic_observer(hidden_states, grid_thw, |stage, hidden| {
                match stage {
                    VisionStage::PatchEmbedding => {
                        patch_embeddings = Some(mlxcel_core::copy(hidden));
                    }
                    VisionStage::PositionEmbedding => {
                        position_embeddings = Some(mlxcel_core::copy(hidden));
                    }
                    VisionStage::PositionedEmbedding => {
                        positioned_embeddings = Some(mlxcel_core::copy(hidden));
                    }
                    VisionStage::Block(layer) => {
                        debug_assert_eq!(layer, block_hidden_states.len());
                        block_hidden_states.push(mlxcel_core::copy(hidden));
                    }
                    VisionStage::Block0(stage) => {
                        debug_assert_eq!(stage.index(), block_0_states.len());
                        let snapshot = mlxcel_core::copy(hidden);
                        mlxcel_core::eval(&snapshot);
                        block_0_states.push(snapshot);
                    }
                    VisionStage::Block2(stage) => {
                        debug_assert_eq!(stage.index(), block_2_states.len());
                        let snapshot = mlxcel_core::copy(hidden);
                        mlxcel_core::eval(&snapshot);
                        block_2_states.push(snapshot);
                    }
                    VisionStage::MainMerger(stage) => {
                        debug_assert_eq!(stage.index(), main_merger_states.len());
                        main_merger_states.push(mlxcel_core::copy(hidden));
                    }
                    VisionStage::DeepStackMerger(branch, stage) => {
                        debug_assert_eq!(stage.index(), deepstack_merger_states[branch].len());
                        deepstack_merger_states[branch].push(mlxcel_core::copy(hidden));
                    }
                }
            });
        Qwen3VLVisionEncoderDiagnosticOutput {
            output,
            patch_embeddings: patch_embeddings.expect("observer captures patch embeddings"),
            position_embeddings: position_embeddings
                .expect("observer captures interpolated position embeddings"),
            positioned_embeddings: positioned_embeddings
                .expect("observer captures positioned embeddings"),
            block_hidden_states,
            block_0_states,
            block_2_states,
            main_merger_states,
            deepstack_merger_states,
        }
    }

    /// Re-run only the two LayerNorm operators of one vision block on supplied
    /// F32 activations. The Qwen3-VL oracle uses this to compare eager MLX and
    /// IREE with identical inputs, separating normalization arithmetic from
    /// upstream quantized-matmul drift.
    #[cfg(any(feature = "xla-diagnostics", feature = "xla-diagnostics-cpu"))]
    pub fn block_layer_norms_from_f32(
        &self,
        layer: usize,
        norm1_input: &[f32],
        norm2_input: &[f32],
        rows: usize,
    ) -> Result<[UniquePtr<MlxArray>; 2], String> {
        let block = self
            .blocks
            .get(layer)
            .ok_or_else(|| format!("Qwen3-VL diagnostic block {layer} is out of range"))?;
        let weight_shape = mlxcel_core::array_shape(&block.norm1.weight);
        let [width] = weight_shape.as_slice() else {
            return Err(format!(
                "Qwen3-VL block {layer} norm1 weight must be rank 1, got {weight_shape:?}"
            ));
        };
        let norm2_weight_shape = mlxcel_core::array_shape(&block.norm2.weight);
        if norm2_weight_shape != weight_shape {
            return Err(format!(
                "Qwen3-VL block {layer} norm widths disagree: norm1={weight_shape:?}, norm2={norm2_weight_shape:?}"
            ));
        }
        let width = usize::try_from(*width)
            .map_err(|_| format!("Qwen3-VL block {layer} norm width must be non-negative"))?;
        let expected = rows
            .checked_mul(width)
            .ok_or_else(|| "Qwen3-VL diagnostic LayerNorm shape overflowed".to_string())?;
        for (name, input) in [("norm1", norm1_input), ("norm2", norm2_input)] {
            if input.len() != expected {
                return Err(format!(
                    "Qwen3-VL block {layer} {name} diagnostic input has {} values, expected {expected}",
                    input.len()
                ));
            }
        }
        let rows = i32::try_from(rows)
            .map_err(|_| "Qwen3-VL diagnostic LayerNorm row count does not fit i32".to_string())?;
        let width = i32::try_from(width)
            .map_err(|_| "Qwen3-VL diagnostic LayerNorm width does not fit i32".to_string())?;
        let norm1_input = mlxcel_core::from_slice_f32(norm1_input, &[rows, width]);
        let norm2_input = mlxcel_core::from_slice_f32(norm2_input, &[rows, width]);
        Ok([
            block.norm1.forward(&norm1_input),
            block.norm2.forward(&norm2_input),
        ])
    }

    /// Re-run one vision block on an exact supplied F32 input through both the
    /// production eager fused-QMM path and a diagnostics-only host-dequantized
    /// dense-F32 path. All non-linear operators are shared, so the two outputs
    /// isolate the block's four checkpoint projections.
    #[cfg(any(feature = "xla-diagnostics", feature = "xla-diagnostics-cpu"))]
    pub fn block_projection_controls_from_f32(
        &self,
        layer: usize,
        input: &[f32],
        grid_thw: &[(i32, i32, i32)],
    ) -> Result<Qwen3VLVisionBlockProjectionControls, String> {
        let block = self
            .blocks
            .get(layer)
            .ok_or_else(|| format!("Qwen3-VL diagnostic block {layer} is out of range"))?;
        let weight_shape = mlxcel_core::array_shape(&block.norm1.weight);
        let [width] = weight_shape.as_slice() else {
            return Err(format!(
                "Qwen3-VL block {layer} norm1 weight must be rank 1, got {weight_shape:?}"
            ));
        };
        let width = usize::try_from(*width)
            .map_err(|_| format!("Qwen3-VL block {layer} width must be non-negative"))?;
        if width == 0 || !input.len().is_multiple_of(width) {
            return Err(format!(
                "Qwen3-VL block {layer} diagnostic input has {} values, not complete rows of width {width}",
                input.len()
            ));
        }
        let rows = input.len() / width;
        let rows_i32 = i32::try_from(rows)
            .map_err(|_| "Qwen3-VL diagnostic block row count does not fit i32".to_string())?;
        let width_i32 = i32::try_from(width)
            .map_err(|_| "Qwen3-VL diagnostic block width does not fit i32".to_string())?;
        let cu_seqlens = Self::compute_cu_seqlens(grid_thw);
        let grid_rows = cu_seqlens.last().copied().unwrap_or_default();
        if grid_rows != rows_i32 {
            return Err(format!(
                "Qwen3-VL block {layer} diagnostic grid covers {grid_rows} rows, input has {rows}"
            ));
        }
        let rotary_pos_emb = self.rot_pos_emb(grid_thw);
        let tables = VisionRotaryTables::new(&rotary_pos_emb);
        let input = mlxcel_core::from_slice_f32(input, &[rows_i32, width_i32]);

        Ok(Qwen3VLVisionBlockProjectionControls {
            fused_qmm: block.forward(&input, &cu_seqlens, &tables),
            host_dequant_dense_f32: block.forward_dequantized_f32(
                &input,
                &cu_seqlens,
                &rotary_pos_emb,
            )?,
        })
    }

    fn forward_with_diagnostic_observer<F>(
        &self,
        hidden_states: &MlxArray,
        grid_thw: &[(i32, i32, i32)],
        mut observe: F,
    ) -> Qwen3VLVisionEncoderOutput
    where
        F: FnMut(VisionStage, &MlxArray),
    {
        // 1. Patch embedding
        let mut h = self.patch_embed.forward(hidden_states);
        observe(VisionStage::PatchEmbedding, &h);

        // 2. Add learned position embeddings with bilinear interpolation
        let pos_embeds = self
            .pos_embed
            .fast_pos_embed_interpolate(grid_thw, self.spatial_merge_size);
        let pos_embeds = mlxcel_core::astype(&pos_embeds, mlxcel_core::array_dtype(&h));
        observe(VisionStage::PositionEmbedding, &pos_embeds);
        h = mlxcel_core::add(&h, &pos_embeds);
        observe(VisionStage::PositionedEmbedding, &h);

        // 3. Compute rotary position embeddings
        let rotary_pos_emb = self.rot_pos_emb(grid_thw);

        // Ensure shapes match
        let h_shape = mlxcel_core::array_shape(&h);
        let seq_len = h_shape[0];
        h = mlxcel_core::reshape(&h, &[seq_len, -1]);
        let rotary_pos_emb = VisionRotaryTables::new(&rotary_pos_emb);

        // 4. Compute cu_seqlens (h * w per frame)
        let cu_seqlens = Self::compute_cu_seqlens(grid_thw);

        // 5. Run vision blocks and extract deepstack features
        let mut deepstack_features: Vec<UniquePtr<MlxArray>> = Vec::new();

        for (layer_num, block) in self.blocks.iter().enumerate() {
            h = match layer_num {
                0 => block.forward_with_observer(
                    &h,
                    &cu_seqlens,
                    &rotary_pos_emb,
                    |stage, hidden| observe(VisionStage::Block0(stage), hidden),
                ),
                2 => block.forward_with_observer(
                    &h,
                    &cu_seqlens,
                    &rotary_pos_emb,
                    |stage, hidden| observe(VisionStage::Block2(stage), hidden),
                ),
                _ => block.forward(&h, &cu_seqlens, &rotary_pos_emb),
            };
            observe(VisionStage::Block(layer_num), &h);

            if let Some(ds_idx) = self
                .deepstack_visual_indexes
                .iter()
                .position(|&idx| idx == layer_num)
            {
                let ds_feature = self.deepstack_merger_list[ds_idx].forward_with_observer(
                    &h,
                    |stage, hidden| {
                        observe(VisionStage::DeepStackMerger(ds_idx, stage), hidden);
                    },
                );
                deepstack_features.push(ds_feature);
            }
        }

        // 6. Apply main merger
        h = self.merger.forward_with_observer(&h, |stage, hidden| {
            observe(VisionStage::MainMerger(stage), hidden);
        });

        Qwen3VLVisionEncoderOutput {
            hidden_states: h,
            deepstack_features,
        }
    }

    /// Test-only observed forward pass for stage-by-stage oracle comparison.
    #[cfg(any(test, feature = "test-utils"))]
    pub fn forward_with_grid_observer<F>(
        &self,
        hidden_states: &MlxArray,
        grid_thw: &[(i32, i32, i32)],
        mut observe: F,
    ) -> Qwen3VLVisionEncoderOutput
    where
        F: FnMut(Qwen3VLVisionStage, &MlxArray),
    {
        observe(Qwen3VLVisionStage::InputPatches, hidden_states);
        let mut h = self.patch_embed.forward(hidden_states);
        observe(Qwen3VLVisionStage::PatchEmbed, &h);

        let pos_embeds = self
            .pos_embed
            .fast_pos_embed_interpolate(grid_thw, self.spatial_merge_size);
        observe(Qwen3VLVisionStage::PositionEmbedding, &pos_embeds);

        let pos_embeds_for_add = mlxcel_core::astype(&pos_embeds, mlxcel_core::array_dtype(&h));
        h = mlxcel_core::add(&h, &pos_embeds_for_add);
        observe(Qwen3VLVisionStage::AfterPositionEmbedding, &h);

        let rotary_pos_emb = self.rot_pos_emb(grid_thw);
        observe(Qwen3VLVisionStage::RotaryPositionEmbedding, &rotary_pos_emb);

        let h_shape = mlxcel_core::array_shape(&h);
        let seq_len = h_shape[0];
        h = mlxcel_core::reshape(&h, &[seq_len, -1]);
        let rotary_pos_emb = VisionRotaryTables::new(&rotary_pos_emb);
        let cu_seqlens = Self::compute_cu_seqlens(grid_thw);
        let mut deepstack_features: Vec<UniquePtr<MlxArray>> = Vec::new();

        for (layer_num, block) in self.blocks.iter().enumerate() {
            h = block.forward_observed(&h, &cu_seqlens, &rotary_pos_emb, layer_num, &mut observe);

            if let Some(ds_idx) = self
                .deepstack_visual_indexes
                .iter()
                .position(|&idx| idx == layer_num)
            {
                let ds_feature = self.deepstack_merger_list[ds_idx].forward(&h);
                observe(
                    Qwen3VLVisionStage::DeepStack {
                        stack: ds_idx,
                        layer: layer_num,
                    },
                    &ds_feature,
                );
                deepstack_features.push(ds_feature);
            }
        }

        observe(Qwen3VLVisionStage::PreMerger, &h);
        h = self.merger.forward(&h);
        observe(Qwen3VLVisionStage::PostMerger, &h);

        Qwen3VLVisionEncoderOutput {
            hidden_states: h,
            deepstack_features,
        }
    }
}
