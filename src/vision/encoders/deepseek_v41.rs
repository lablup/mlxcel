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

//! DeepSeek-V4.1 vision tower (`ViT`) and space-to-depth `Aligner`.
//!
//! Ported from mlx-vlm `mlx_vlm/models/deepseek_v41/vision.py`, itself built on
//! the 2D RoPE of `mlx_vlm/models/deepseek_v4/vision.py`. Each image is a
//! single row of `n_h * n_w` 14x14 patches projected to `vision_hidden_size`,
//! then run through `vision_num_layers` pre-norm blocks with full bidirectional
//! attention and 2D (row, column) RoPE. The Aligner groups each `r x r` block of
//! ViT tokens into one language-dim row, zero-padding a partial trailing block.
//!
//! `ViT::forward` emits one row per patch; `Aligner::forward` consumes the flat
//! `n_h * n_w` grid and returns the rounded-up `h_out * w_out` rows that the
//! prompt reserved for the image span.

use mlxcel_core::layers::{Linear, RMSNorm};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};

use crate::vision::processors::deepseek_v41::{MAX_DOWNSAMPLE_RATIO, MAX_PATCH_SIZE};

/// RMSNorm epsilon of every ViT block and the final norm.
pub const VISION_NORM_EPS: f32 = 1e-6;

/// Upper bound on the block count; the published tower has 32. This only keeps
/// a bad config from sizing a `Vec` and a build loop without bound.
const MAX_VISION_LAYERS: usize = 1024;

/// Vision tower dimensions, parsed from `vision_config`.
#[derive(Debug, Clone, PartialEq)]
pub struct DeepSeekV41VisionConfig {
    pub num_layers: usize,
    pub hidden_size: usize,
    pub num_heads: usize,
    pub intermediate_size: usize,
    pub patch_size: usize,
    pub rope_theta: f32,
    pub downsample_ratio: usize,
}

impl Default for DeepSeekV41VisionConfig {
    fn default() -> Self {
        Self {
            num_layers: 32,
            hidden_size: 1024,
            num_heads: 16,
            intermediate_size: 2816,
            patch_size: 14,
            rope_theta: 10_000.0,
            downsample_ratio: 3,
        }
    }
}

impl DeepSeekV41VisionConfig {
    /// Per-head width.
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_heads
    }

    /// RoPE width: half of the head dimension, rotated as a half-split pair.
    pub fn rope_dim(&self) -> usize {
        self.head_dim() / 2
    }

    /// Validate the scalars that size allocations or divides.
    pub fn validate(&self) -> Result<(), String> {
        if self.num_layers == 0 {
            return Err("DeepSeek-V4.1 vision_num_layers must be positive".into());
        }
        if self.num_layers > MAX_VISION_LAYERS {
            return Err(format!(
                "DeepSeek-V4.1 vision_num_layers {} exceeds the supported maximum {}",
                self.num_layers, MAX_VISION_LAYERS
            ));
        }
        if self.hidden_size == 0 || self.num_heads == 0 {
            return Err("DeepSeek-V4.1 vision hidden size and head count must be positive".into());
        }
        if !self.hidden_size.is_multiple_of(self.num_heads) {
            return Err(format!(
                "DeepSeek-V4.1 vision_hidden_size {} must divide into {} heads",
                self.hidden_size, self.num_heads
            ));
        }
        if !self.head_dim().is_multiple_of(4) {
            return Err(format!(
                "DeepSeek-V4.1 vision head dimension {} must be a multiple of 4",
                self.head_dim()
            ));
        }
        if self.intermediate_size == 0 {
            return Err("DeepSeek-V4.1 vision_intermediate_size must be positive".into());
        }
        if self.patch_size == 0 {
            return Err("DeepSeek-V4.1 vision_patch_size must be positive".into());
        }
        if self.patch_size > MAX_PATCH_SIZE as usize {
            return Err(format!(
                "DeepSeek-V4.1 vision_patch_size {} exceeds the supported maximum {}",
                self.patch_size, MAX_PATCH_SIZE
            ));
        }
        if self.downsample_ratio == 0 {
            return Err("DeepSeek-V4.1 vision_downsample_ratio must be positive".into());
        }
        if self.downsample_ratio > MAX_DOWNSAMPLE_RATIO as usize {
            return Err(format!(
                "DeepSeek-V4.1 vision_downsample_ratio {} exceeds the supported maximum {}",
                self.downsample_ratio, MAX_DOWNSAMPLE_RATIO
            ));
        }
        if !(self.rope_theta.is_finite() && self.rope_theta > 0.0) {
            return Err(format!(
                "DeepSeek-V4.1 vision_rope_theta must be > 0, got {}",
                self.rope_theta
            ));
        }
        Ok(())
    }
}

fn scalar_f32(value: f32) -> UniquePtr<MlxArray> {
    mlxcel_core::full_f32(&[1], value, mlxcel_core::dtype::FLOAT32)
}

/// Declared shape of a weight. Missing tensors are an error, never a panic.
fn weight_shape(weights: &WeightMap, name: &str) -> Result<Vec<i32>, String> {
    weights
        .get(name)
        .map(|value| mlxcel_core::array_shape(value))
        .ok_or_else(|| format!("Weight not found: {name}"))
}

/// Refuse a tensor whose shape does not match the config before any forward
/// runs. `Linear::from_weights` only checks presence, and an infallible matmul
/// with a mismatched inner dimension aborts the process at graph-build time.
fn expect_shape(weights: &WeightMap, name: &str, expected: &[i32]) -> Result<(), String> {
    let shape = weight_shape(weights, name)?;
    if shape != expected {
        return Err(format!(
            "{name}: expected {expected:?}, checkpoint ships {shape:?}"
        ));
    }
    Ok(())
}

/// 2D RoPE tables for a `n_h x n_w` patch grid, `[n_h*n_w, 1, rope_dim]`.
///
/// The frequency table interleaves the row and column positions the way the
/// reference does: `stack([hpos, wpos])` then `reshape(-1, 2, 1)`, so the first
/// half of the frequencies rotate by the row and the second half by the column.
/// `apply_rotary` then splits each head in half, so cos/sin carry `rope_dim`
/// lanes and each half of the head uses the whole table.
pub fn vision_cos_sin(
    n_h: i32,
    n_w: i32,
    rope_dim: usize,
    theta: f32,
) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
    let dim = rope_dim as f32;
    let idx = mlxcel_core::arange_f32(0.0, dim, 2.0);
    let expo = mlxcel_core::divide_scalar(&idx, dim);
    let powered = mlxcel_core::power(&scalar_f32(theta), &expo);
    let inv_freq = mlxcel_core::divide(
        &mlxcel_core::full_f32(&[1], 1.0, mlxcel_core::dtype::FLOAT32),
        &powered,
    );

    let rows = mlxcel_core::arange_f32(0.0, n_h as f32, 1.0);
    let cols = mlxcel_core::arange_f32(0.0, n_w as f32, 1.0);
    let hpos = mlxcel_core::broadcast_to(&mlxcel_core::reshape(&rows, &[n_h, 1]), &[n_h, n_w]);
    let wpos = mlxcel_core::broadcast_to(&mlxcel_core::reshape(&cols, &[1, n_w]), &[n_h, n_w]);
    // [n_h, n_w, 2] then [n_h*n_w, 2, 1].
    let stacked = mlxcel_core::concatenate(
        &mlxcel_core::expand_dims(&hpos, -1),
        &mlxcel_core::expand_dims(&wpos, -1),
        -1,
    );
    let positions = mlxcel_core::reshape(&stacked, &[n_h * n_w, 2, 1]);
    // [N, 2, rope_dim/2] -> [N, rope_dim].
    let freqs = mlxcel_core::multiply(&positions, &inv_freq);
    let freqs = mlxcel_core::reshape(&freqs, &[n_h * n_w, rope_dim as i32]);
    let cos = mlxcel_core::expand_dims(&mlxcel_core::cos(&freqs), 1);
    let sin = mlxcel_core::expand_dims(&mlxcel_core::sin(&freqs), 1);
    (cos, sin)
}

/// Half-split rotation: `[x1*cos - x2*sin, x2*cos + x1*sin]`.
///
/// `x` is `[N, heads, head_dim]`, `cos`/`sin` are `[N, 1, head_dim/2]`.
pub fn apply_rotary(x: &MlxArray, cos: &MlxArray, sin: &MlxArray) -> UniquePtr<MlxArray> {
    let dtype = mlxcel_core::array_dtype(x);
    let x = mlxcel_core::astype(x, mlxcel_core::dtype::FLOAT32);
    let shape = mlxcel_core::array_shape(&x);
    let head_dim = *shape.last().expect("rotary input needs a last axis");
    let half = head_dim / 2;
    let x1 = mlxcel_core::utils::slice_axis(&x, -1, 0, half);
    let x2 = mlxcel_core::utils::slice_axis(&x, -1, half, head_dim);
    let out1 = mlxcel_core::subtract(
        &mlxcel_core::multiply(&x1, cos),
        &mlxcel_core::multiply(&x2, sin),
    );
    let out2 = mlxcel_core::add(
        &mlxcel_core::multiply(&x2, cos),
        &mlxcel_core::multiply(&x1, sin),
    );
    let out = mlxcel_core::concatenate(&out1, &out2, -1);
    mlxcel_core::astype(&out, dtype)
}

struct PatchEmbed {
    proj: Linear,
}

impl PatchEmbed {
    fn from_weights(weights: &WeightMap, prefix: &str) -> Result<Self, String> {
        Ok(Self {
            proj: Linear::from_weights(weights, &format!("{prefix}.proj"))?,
        })
    }

    /// `patches` is `[N, 3 * patch * patch]`; project each flattened patch.
    fn forward(&self, patches: &MlxArray) -> UniquePtr<MlxArray> {
        self.proj.forward(patches)
    }
}

struct VisionAttention {
    n_heads: i32,
    head_dim: i32,
    scale: f32,
    wqkv: Linear,
    wo: Linear,
}

impl VisionAttention {
    fn from_weights(
        weights: &WeightMap,
        config: &DeepSeekV41VisionConfig,
        prefix: &str,
    ) -> Result<Self, String> {
        let head_dim = i32::try_from(config.head_dim())
            .map_err(|_| "DeepSeek-V4.1 vision head_dim exceeds i32".to_string())?;
        Ok(Self {
            n_heads: i32::try_from(config.num_heads)
                .map_err(|_| "DeepSeek-V4.1 vision head count exceeds i32".to_string())?,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
            wqkv: Linear::from_weights(weights, &format!("{prefix}.wqkv"))?,
            wo: Linear::from_weights(weights, &format!("{prefix}.wo"))?,
        })
    }

    fn forward(&self, x: &MlxArray, cos: &MlxArray, sin: &MlxArray) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let n = shape[0];
        let hidden = *shape.last().expect("attention input needs a last axis");
        let qkv = self.wqkv.forward(x);
        let q = mlxcel_core::reshape(
            &mlxcel_core::utils::slice_axis(&qkv, -1, 0, hidden),
            &[n, self.n_heads, self.head_dim],
        );
        let k = mlxcel_core::reshape(
            &mlxcel_core::utils::slice_axis(&qkv, -1, hidden, 2 * hidden),
            &[n, self.n_heads, self.head_dim],
        );
        let v = mlxcel_core::reshape(
            &mlxcel_core::utils::slice_axis(&qkv, -1, 2 * hidden, 3 * hidden),
            &[n, self.n_heads, self.head_dim],
        );
        let q = apply_rotary(&q, cos, sin);
        let k = apply_rotary(&k, cos, sin);
        // [heads, N, head_dim] x [heads, head_dim, N] -> [heads, N, N].
        let q = mlxcel_core::transpose_axes(&q, &[1, 0, 2]);
        let k = mlxcel_core::transpose_axes(&k, &[1, 2, 0]);
        let v = mlxcel_core::transpose_axes(&v, &[1, 0, 2]);
        let scores = mlxcel_core::matmul(&q, &k);
        let scores = mlxcel_core::multiply_scalar(&scores, self.scale);
        let probs = mlxcel_core::softmax_precise(&scores, -1);
        let out = mlxcel_core::matmul(&probs, &v);
        let out = mlxcel_core::transpose_axes(&out, &[1, 0, 2]);
        let out = mlxcel_core::reshape(&out, &[n, hidden]);
        self.wo.forward(&out)
    }
}

struct VisionMlp {
    w1: Linear,
    w2: Linear,
    intermediate: i32,
}

impl VisionMlp {
    fn from_weights(
        weights: &WeightMap,
        config: &DeepSeekV41VisionConfig,
        prefix: &str,
    ) -> Result<Self, String> {
        Ok(Self {
            w1: Linear::from_weights(weights, &format!("{prefix}.w1"))?,
            w2: Linear::from_weights(weights, &format!("{prefix}.w2"))?,
            intermediate: i32::try_from(config.intermediate_size)
                .map_err(|_| "DeepSeek-V4.1 vision intermediate size exceeds i32".to_string())?,
        })
    }

    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let projected = self.w1.forward(x);
        let gate = mlxcel_core::utils::slice_axis(&projected, -1, 0, self.intermediate);
        let up = mlxcel_core::utils::slice_axis(
            &projected,
            -1,
            self.intermediate,
            2 * self.intermediate,
        );
        let gated = mlxcel_core::multiply(&mlxcel_core::utils::silu(&gate), &up);
        self.w2.forward(&gated)
    }
}

struct VisionBlock {
    norm1: RMSNorm,
    attn: VisionAttention,
    norm2: RMSNorm,
    mlp: VisionMlp,
}

impl VisionBlock {
    fn from_weights(
        weights: &WeightMap,
        config: &DeepSeekV41VisionConfig,
        prefix: &str,
    ) -> Result<Self, String> {
        let hidden = i32::try_from(config.hidden_size)
            .map_err(|_| "DeepSeek-V4.1 vision hidden size exceeds i32".to_string())?;
        let intermediate = i32::try_from(config.intermediate_size)
            .map_err(|_| "DeepSeek-V4.1 vision intermediate size exceeds i32".to_string())?;
        let three_hidden = hidden
            .checked_mul(3)
            .ok_or_else(|| "DeepSeek-V4.1 vision qkv width overflows i32".to_string())?;
        let two_intermediate = intermediate
            .checked_mul(2)
            .ok_or_else(|| "DeepSeek-V4.1 vision MLP width overflows i32".to_string())?;
        expect_shape(weights, &format!("{prefix}.norm1.weight"), &[hidden])?;
        expect_shape(weights, &format!("{prefix}.norm2.weight"), &[hidden])?;
        expect_shape(
            weights,
            &format!("{prefix}.attn.wqkv.weight"),
            &[three_hidden, hidden],
        )?;
        expect_shape(
            weights,
            &format!("{prefix}.attn.wo.weight"),
            &[hidden, hidden],
        )?;
        expect_shape(
            weights,
            &format!("{prefix}.mlp.w1.weight"),
            &[two_intermediate, hidden],
        )?;
        expect_shape(
            weights,
            &format!("{prefix}.mlp.w2.weight"),
            &[hidden, intermediate],
        )?;
        let norm = || -> Result<RMSNorm, String> {
            let weight = weights
                .get(&format!("{prefix}.norm1.weight"))
                .map(|w| mlxcel_core::copy(w))
                .ok_or_else(|| format!("Weight not found: {prefix}.norm1.weight"))?;
            Ok(RMSNorm::new(weight, VISION_NORM_EPS))
        };
        let norm2_weight = weights
            .get(&format!("{prefix}.norm2.weight"))
            .map(|w| mlxcel_core::copy(w))
            .ok_or_else(|| format!("Weight not found: {prefix}.norm2.weight"))?;
        Ok(Self {
            norm1: norm()?,
            attn: VisionAttention::from_weights(weights, config, &format!("{prefix}.attn"))?,
            norm2: RMSNorm::new(norm2_weight, VISION_NORM_EPS),
            mlp: VisionMlp::from_weights(weights, config, &format!("{prefix}.mlp"))?,
        })
    }

    fn forward(&self, x: &MlxArray, cos: &MlxArray, sin: &MlxArray) -> UniquePtr<MlxArray> {
        let attn = self.attn.forward(&self.norm1.forward(x), cos, sin);
        let x = mlxcel_core::add(x, &attn);
        let mlp = self.mlp.forward(&self.norm2.forward(&x));
        mlxcel_core::add(&x, &mlp)
    }
}

/// DeepSeek-V4.1 ViT: full bidirectional attention over one image with 2D RoPE.
pub struct DeepSeekV41Vit {
    rope_dim: usize,
    rope_theta: f32,
    patch_embed: PatchEmbed,
    blocks: Vec<VisionBlock>,
    norm: RMSNorm,
}

impl DeepSeekV41Vit {
    /// Load the `vision.` tower from a sanitized weight map.
    pub fn from_weights(
        weights: &WeightMap,
        config: &DeepSeekV41VisionConfig,
    ) -> Result<Self, String> {
        config.validate()?;
        let hidden = i32::try_from(config.hidden_size)
            .map_err(|_| "DeepSeek-V4.1 vision hidden size exceeds i32".to_string())?;
        let patch = i32::try_from(config.patch_size)
            .map_err(|_| "DeepSeek-V4.1 vision patch size exceeds i32".to_string())?;
        let patch_dim = patch
            .checked_mul(patch)
            .and_then(|value| value.checked_mul(3))
            .ok_or_else(|| "DeepSeek-V4.1 vision patch width overflows i32".to_string())?;
        expect_shape(
            weights,
            "vision.patch_embed.proj.weight",
            &[hidden, patch_dim],
        )?;
        expect_shape(weights, "vision.norm.weight", &[hidden])?;
        let mut blocks = Vec::with_capacity(config.num_layers);
        for layer in 0..config.num_layers {
            blocks.push(VisionBlock::from_weights(
                weights,
                config,
                &format!("vision.blocks.{layer}"),
            )?);
        }
        let norm_weight = weights
            .get("vision.norm.weight")
            .map(|w| mlxcel_core::copy(w))
            .ok_or_else(|| "Weight not found: vision.norm.weight".to_string())?;
        Ok(Self {
            rope_dim: config.rope_dim(),
            rope_theta: config.rope_theta,
            patch_embed: PatchEmbed::from_weights(weights, "vision.patch_embed")?,
            blocks,
            norm: RMSNorm::new(norm_weight, VISION_NORM_EPS),
        })
    }

    /// `patches` is `[n_h*n_w, 3*patch*patch]`; returns `[n_h*n_w, hidden]`.
    pub fn forward(&self, patches: &MlxArray, n_h: i32, n_w: i32) -> UniquePtr<MlxArray> {
        let mut x = self.patch_embed.forward(patches);
        let (cos, sin) = vision_cos_sin(n_h, n_w, self.rope_dim, self.rope_theta);
        for block in &self.blocks {
            x = block.forward(&x, &cos, &sin);
        }
        self.norm.forward(&x)
    }
}

/// Space-to-depth reordering shared by the Aligner and its tests.
///
/// `x` is `[n_h * n_w, d]` in row-major ViT order. A partial trailing block is
/// zero-padded, and each `r x r` block is emitted channel-major: all `r*r`
/// neighbours of channel 0, then channel 1, and so on.
pub(crate) fn space_to_depth(
    x: &MlxArray,
    n_h: i32,
    n_w: i32,
    downsample_ratio: i32,
    dim: i32,
) -> UniquePtr<MlxArray> {
    let r = downsample_ratio;
    let h_out = (n_h + r - 1) / r;
    let w_out = (n_w + r - 1) / r;
    let x = mlxcel_core::reshape(x, &[n_h, n_w, dim]);
    let pad_h = h_out * r - n_h;
    let pad_w = w_out * r - n_w;
    let x = if pad_h != 0 || pad_w != 0 {
        // `x` is `[n_h, n_w, dim]`; pad the row and column axes only.
        mlxcel_core::pad(&x, &[0, pad_h, 0, pad_w, 0, 0], 0.0)
    } else {
        x
    };
    // [h_out, r, w_out, r, d] -> [h_out, w_out, d, r, r].
    let x = mlxcel_core::reshape(&x, &[h_out, r, w_out, r, dim]);
    let x = mlxcel_core::transpose_axes(&x, &[0, 2, 4, 1, 3]);
    mlxcel_core::reshape(&x, &[h_out * w_out, dim * r * r])
}

/// Space-to-depth downsample of the ViT grid into language-dim embeddings.
pub struct DeepSeekV41Aligner {
    downsample_ratio: i32,
    vision_hidden: i32,
    w1: Linear,
    w2: Linear,
}

impl DeepSeekV41Aligner {
    /// `downsample_ratio` groups tokens; the text hidden size comes from the
    /// projection weight shape, so the loader does not have to thread it.
    pub fn from_weights(
        weights: &WeightMap,
        config: &DeepSeekV41VisionConfig,
        text_hidden: i32,
    ) -> Result<Self, String> {
        config.validate()?;
        let vision_hidden = i32::try_from(config.hidden_size)
            .map_err(|_| "DeepSeek-V4.1 vision hidden size exceeds i32".to_string())?;
        let downsample_ratio = i32::try_from(config.downsample_ratio)
            .map_err(|_| "DeepSeek-V4.1 vision downsample ratio exceeds i32".to_string())?;
        let grouped = vision_hidden
            .checked_mul(downsample_ratio)
            .and_then(|value| value.checked_mul(downsample_ratio))
            .ok_or_else(|| "DeepSeek-V4.1 Aligner input width overflows i32".to_string())?;
        // `w1` consumes the channel-major `r * r` neighbourhood of each block;
        // `w2` projects the Aligner width into the text hidden size.
        let w1 = weight_shape(weights, "aligner.w1.weight")?;
        if w1.len() != 2 || w1[1] != grouped {
            return Err(format!(
                "aligner.w1.weight: expected [_, {grouped}], checkpoint ships {w1:?}"
            ));
        }
        expect_shape(weights, "aligner.w2.weight", &[text_hidden, w1[0]])?;
        Ok(Self {
            downsample_ratio,
            vision_hidden,
            w1: Linear::from_weights(weights, "aligner.w1")?,
            w2: Linear::from_weights(weights, "aligner.w2")?,
        })
    }

    /// `x` is `[n_h*n_w, vision_hidden]`; returns `[h_out*w_out, hidden_size]`.
    pub fn forward(&self, x: &MlxArray, n_h: i32, n_w: i32) -> UniquePtr<MlxArray> {
        let grouped = space_to_depth(x, n_h, n_w, self.downsample_ratio, self.vision_hidden);
        // `nn.GELU(approx="precise")` is the exact erf GELU.
        let projected = self.w1.forward(&grouped);
        self.w2.forward(&mlxcel_core::gelu(&projected))
    }
}

#[cfg(test)]
#[path = "deepseek_v41_tests.rs"]
mod deepseek_v41_tests;
