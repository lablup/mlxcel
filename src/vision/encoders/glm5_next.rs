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

// Portions of this file are derived from mlx-vlm
// (https://github.com/Blaizzy/mlx-vlm), Copyright 2025 Prince Canuma,
// licensed under the MIT License. See the top-level NOTICE.

//! GLM-5 Next vision tower (issue #2403).
//!
//! The GLM-4V tower without its learned position embeddings and post-conv
//! norm, with three changes:
//! - per-head `q_norm` / `k_norm` (RMSNorm) before the 2D rotary,
//! - limited SwiGLU (`silu(min(gate, limit)) * clip(up, +-limit)`) in every
//!   block MLP and in the patch merger,
//! - a biased qkv / proj / MLP (`attention_bias`).
//!
//! ```text
//! x = conv3d_patch_embed(pixels)                  [N, hidden]   (kernel == stride)
//! x = blocks(x, rotary(h, w in merge order), per-frame attention)
//! x = conv2d_downsample(rms_norm(x) as [N/4, 2, 2, hidden])   [N/4, out_hidden]
//! y = down(limited_swiglu(gate(z), up(z))),  z = gelu(layer_norm(proj(x)))
//! ```
//!
//! Videos run with one `[1, h, w]` grid per temporal group, so attention never
//! crosses a temporal group.
//!
//! Reference: references/mlx-vlm/mlx_vlm/models/glm5_next/vision.py

use super::VisionEncoderOutput;
use super::qwen2_vl::{VisionRotaryEmbedding, apply_rotary_pos_emb_vision, concat_many};
use crate::models::deepseek_v4::moe::limited_swiglu;
use mlxcel_core::layers::{LayerNorm, RMSNorm, UnifiedLinear};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use serde::Deserialize;

fn default_depth() -> usize {
    24
}
fn default_hidden_size() -> usize {
    1024
}
fn default_num_heads() -> usize {
    16
}
fn default_in_channels() -> usize {
    3
}
fn default_patch_size() -> usize {
    14
}
fn default_rms_norm_eps() -> f32 {
    1e-5
}
fn default_two() -> usize {
    2
}
fn default_out_hidden_size() -> usize {
    4096
}
fn default_intermediate_size() -> usize {
    4096
}
fn default_projection_intermediate_size() -> usize {
    10240
}
fn default_swiglu_limit() -> f32 {
    10.0
}
fn default_true() -> bool {
    true
}

/// `vision_config` of a `glm5_next` checkpoint.
#[derive(Debug, Clone, Deserialize)]
pub struct Glm5NextVisionConfig {
    #[serde(default = "default_depth")]
    pub depth: usize,
    #[serde(default = "default_hidden_size")]
    pub hidden_size: usize,
    #[serde(default = "default_num_heads")]
    pub num_heads: usize,
    #[serde(default = "default_in_channels")]
    pub in_channels: usize,
    #[serde(default = "default_patch_size")]
    pub patch_size: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_two")]
    pub spatial_merge_size: usize,
    #[serde(default = "default_two")]
    pub temporal_patch_size: usize,
    #[serde(default = "default_out_hidden_size")]
    pub out_hidden_size: usize,
    #[serde(default = "default_intermediate_size")]
    pub intermediate_size: usize,
    #[serde(default = "default_projection_intermediate_size")]
    pub projection_intermediate_size: usize,
    #[serde(default = "default_swiglu_limit")]
    pub swiglu_limit: f32,
    #[serde(default = "default_true")]
    pub attention_bias: bool,
    #[serde(skip, default = "default_group_size")]
    pub quant_group_size: i32,
    #[serde(skip, default = "default_bits")]
    pub quant_bits: i32,
}

fn default_group_size() -> i32 {
    64
}
fn default_bits() -> i32 {
    4
}

impl Glm5NextVisionConfig {
    /// Refuse geometry the forward pass would abort on inside MLX.
    pub fn validate(&self) -> Result<(), String> {
        for (field, value) in [
            ("depth", self.depth),
            ("hidden_size", self.hidden_size),
            ("num_heads", self.num_heads),
            ("in_channels", self.in_channels),
            ("patch_size", self.patch_size),
            ("spatial_merge_size", self.spatial_merge_size),
            ("temporal_patch_size", self.temporal_patch_size),
            ("out_hidden_size", self.out_hidden_size),
        ] {
            if value == 0 {
                return Err(format!(
                    "glm5_next vision_config: `{field}` must be positive"
                ));
            }
        }
        if !self.hidden_size.is_multiple_of(self.num_heads)
            || !(self.hidden_size / self.num_heads).is_multiple_of(4)
        {
            return Err(format!(
                "glm5_next vision_config: `hidden_size` ({}) must split into `num_heads` ({}) \
                 heads whose width is a multiple of 4 (the 2D rotary)",
                self.hidden_size, self.num_heads
            ));
        }
        Ok(())
    }
}

fn take(weights: &WeightMap, key: &str) -> Result<UniquePtr<MlxArray>, String> {
    weights
        .get(key)
        .map(|w| mlxcel_core::copy(w))
        .ok_or_else(|| format!("Missing weight: {key}"))
}

fn rms(weights: &WeightMap, prefix: &str, eps: f32) -> Result<RMSNorm, String> {
    Ok(RMSNorm::new(
        take(weights, &format!("{prefix}.weight"))?,
        eps,
    ))
}

/// Conv3d with kernel == stride, applied as a linear over each patch.
struct PatchEmbed {
    /// `[hidden, C * T * P * P]` in the processor's `(C, T, P, P)` order.
    weight: UniquePtr<MlxArray>,
    bias: Option<UniquePtr<MlxArray>>,
}

impl PatchEmbed {
    fn from_weights(
        weights: &WeightMap,
        config: &Glm5NextVisionConfig,
        prefix: &str,
    ) -> Result<Self, String> {
        let key = format!("{prefix}.proj.weight");
        let w = take(weights, &key)?;
        let shape = mlxcel_core::array_shape(&w);
        let c = config.in_channels as i32;
        let t = config.temporal_patch_size as i32;
        let p = config.patch_size as i32;
        let o = config.hidden_size as i32;
        // MLX Conv3d `[O, T, P, P, C]` (after sanitize).
        if shape != [o, t, p, p, c] {
            return Err(format!(
                "{key}: shape {shape:?}, expected [hidden_size, temporal_patch_size, patch_size, \
                 patch_size, in_channels] = [{o}, {t}, {p}, {p}, {c}]"
            ));
        }
        let w = mlxcel_core::transpose_axes(&w, &[0, 4, 1, 2, 3]);
        let weight = mlxcel_core::reshape(&w, &[o, c * t * p * p]);
        let bias = weights
            .get(&format!("{prefix}.proj.bias"))
            .map(|b| mlxcel_core::copy(b));
        Ok(Self { weight, bias })
    }

    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let x = mlxcel_core::astype(x, mlxcel_core::array_dtype(&self.weight));
        let out = mlxcel_core::matmul(&x, &mlxcel_core::transpose(&self.weight));
        match &self.bias {
            Some(b) => mlxcel_core::add(&out, b),
            None => out,
        }
    }
}

struct Attention {
    qkv: UnifiedLinear,
    proj: UnifiedLinear,
    q_norm: RMSNorm,
    k_norm: RMSNorm,
    num_heads: i32,
    head_dim: i32,
    scale: f32,
}

impl Attention {
    fn from_weights(
        weights: &WeightMap,
        config: &Glm5NextVisionConfig,
        prefix: &str,
    ) -> Result<Self, String> {
        let (gs, bits) = (config.quant_group_size, config.quant_bits);
        let head_dim = (config.hidden_size / config.num_heads) as i32;
        Ok(Self {
            qkv: UnifiedLinear::from_weights(weights, &format!("{prefix}.qkv"), gs, bits)?,
            proj: UnifiedLinear::from_weights(weights, &format!("{prefix}.proj"), gs, bits)?,
            q_norm: rms(weights, &format!("{prefix}.q_norm"), config.rms_norm_eps)?,
            k_norm: rms(weights, &format!("{prefix}.k_norm"), config.rms_norm_eps)?,
            num_heads: config.num_heads as i32,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
        })
    }

    fn forward(&self, x: &MlxArray, cu_seqlens: &[i32], rotary: &MlxArray) -> UniquePtr<MlxArray> {
        let n = mlxcel_core::array_shape(x)[0];
        let qkv = self.qkv.forward(x);
        let qkv = mlxcel_core::reshape(&qkv, &[n, 3, self.num_heads, self.head_dim]);
        let part = |i: i32| {
            let s = mlxcel_core::utils::slice_axis(&qkv, 1, i, i + 1);
            mlxcel_core::squeeze_axis(&s, 1)
        };
        let q = self.q_norm.forward(&part(0));
        let k = self.k_norm.forward(&part(1));
        let v = part(2);
        let q = apply_rotary_pos_emb_vision(&q, rotary);
        let k = apply_rotary_pos_emb_vision(&k, rotary);
        // [N, H, D] -> [1, H, N, D]
        let to_heads =
            |t: &MlxArray| mlxcel_core::expand_dims(&mlxcel_core::transpose_axes(t, &[1, 0, 2]), 0);
        let (q, k, v) = (to_heads(&q), to_heads(&k), to_heads(&v));
        let mut outputs = Vec::with_capacity(cu_seqlens.len().saturating_sub(1));
        for window in cu_seqlens.windows(2) {
            let (start, end) = (window[0], window[1]);
            let qs = mlxcel_core::utils::slice_axis(&q, 2, start, end);
            let ks = mlxcel_core::utils::slice_axis(&k, 2, start, end);
            let vs = mlxcel_core::utils::slice_axis(&v, 2, start, end);
            outputs.push(unsafe {
                // SAFETY: a null mask pointer is the unmasked case.
                mlxcel_core::layers::attention_from_ptr(
                    &qs,
                    &ks,
                    &vs,
                    self.scale,
                    std::ptr::null(),
                    0.0,
                    0,
                )
            });
        }
        let out = if outputs.len() == 1 {
            outputs.pop().expect("one segment")
        } else {
            concat_many(&outputs, 2)
        };
        let out = mlxcel_core::squeeze_axis(&out, 0);
        let out = mlxcel_core::transpose_axes(&out, &[1, 0, 2]);
        let out = mlxcel_core::reshape(&out, &[n, -1]);
        self.proj.forward(&out)
    }
}

/// `down(limited_swiglu(gate(x), up(x)))`.
struct LimitedMlp {
    gate_proj: UnifiedLinear,
    up_proj: UnifiedLinear,
    down_proj: UnifiedLinear,
    limit: f32,
}

impl LimitedMlp {
    fn from_weights(
        weights: &WeightMap,
        prefix: &str,
        gs: i32,
        bits: i32,
        limit: f32,
    ) -> Result<Self, String> {
        Ok(Self {
            gate_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.gate_proj"),
                gs,
                bits,
            )?,
            up_proj: UnifiedLinear::from_weights(weights, &format!("{prefix}.up_proj"), gs, bits)?,
            down_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.down_proj"),
                gs,
                bits,
            )?,
            limit,
        })
    }

    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let gate = self.gate_proj.forward(x);
        let up = self.up_proj.forward(x);
        self.down_proj
            .forward(&limited_swiglu(&gate, &up, self.limit))
    }
}

struct Block {
    norm1: RMSNorm,
    norm2: RMSNorm,
    attn: Attention,
    mlp: LimitedMlp,
}

impl Block {
    fn forward(&self, x: &MlxArray, cu_seqlens: &[i32], rotary: &MlxArray) -> UniquePtr<MlxArray> {
        let h = mlxcel_core::add(
            x,
            &self
                .attn
                .forward(&self.norm1.forward(x), cu_seqlens, rotary),
        );
        mlxcel_core::add(&h, &self.mlp.forward(&self.norm2.forward(&h)))
    }
}

/// GLM-5 Next vision tower and projector.
pub struct Glm5NextVisionEncoder {
    patch_embed: PatchEmbed,
    rotary: VisionRotaryEmbedding,
    blocks: Vec<Block>,
    post_layernorm: RMSNorm,
    /// `[out_hidden, merge * merge * hidden]` (MLX Conv2d `[O, kH, kW, C]`).
    downsample_weight: UniquePtr<MlxArray>,
    downsample_bias: Option<UniquePtr<MlxArray>>,
    merger_proj: UnifiedLinear,
    merger_norm: LayerNorm,
    merger_mlp: LimitedMlp,
    merge: i32,
    hidden: i32,
    out_hidden: i32,
    dtype: i32,
}

impl Glm5NextVisionEncoder {
    pub fn from_weights(
        weights: &WeightMap,
        config: &Glm5NextVisionConfig,
        prefix: &str,
    ) -> Result<Self, String> {
        config.validate()?;
        let (gs, bits) = (config.quant_group_size, config.quant_bits);
        let patch_embed =
            PatchEmbed::from_weights(weights, config, &format!("{prefix}.patch_embed"))?;
        let mut blocks = Vec::with_capacity(config.depth);
        for i in 0..config.depth {
            let p = format!("{prefix}.blocks.{i}");
            blocks.push(Block {
                norm1: rms(weights, &format!("{p}.norm1"), config.rms_norm_eps)?,
                norm2: rms(weights, &format!("{p}.norm2"), config.rms_norm_eps)?,
                attn: Attention::from_weights(weights, config, &format!("{p}.attn"))?,
                mlp: LimitedMlp::from_weights(
                    weights,
                    &format!("{p}.mlp"),
                    gs,
                    bits,
                    config.swiglu_limit,
                )?,
            });
        }
        let merge = config.spatial_merge_size as i32;
        let hidden = config.hidden_size as i32;
        let out_hidden = config.out_hidden_size as i32;
        let down_key = format!("{prefix}.downsample.weight");
        let down = take(weights, &down_key)?;
        let down_shape = mlxcel_core::array_shape(&down);
        if down_shape != [out_hidden, merge, merge, hidden] {
            return Err(format!(
                "{down_key}: shape {down_shape:?}, expected [out_hidden_size, merge, merge, \
                 hidden_size] = [{out_hidden}, {merge}, {merge}, {hidden}]"
            ));
        }
        let downsample_weight = mlxcel_core::reshape(&down, &[out_hidden, merge * merge * hidden]);
        let downsample_bias = weights
            .get(&format!("{prefix}.downsample.bias"))
            .map(|b| mlxcel_core::copy(b));
        let merger_norm = LayerNorm::new(
            take(
                weights,
                &format!("{prefix}.merger.post_projection_norm.weight"),
            )?,
            weights
                .get(&format!("{prefix}.merger.post_projection_norm.bias"))
                .map(|b| mlxcel_core::copy(b)),
            1e-5,
        );
        let dtype = mlxcel_core::array_dtype(&patch_embed.weight);
        Ok(Self {
            patch_embed,
            rotary: VisionRotaryEmbedding::new(config.hidden_size / config.num_heads / 2),
            blocks,
            post_layernorm: rms(
                weights,
                &format!("{prefix}.post_layernorm"),
                config.rms_norm_eps,
            )?,
            downsample_weight,
            downsample_bias,
            merger_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.merger.proj"),
                gs,
                bits,
            )?,
            merger_norm,
            merger_mlp: LimitedMlp::from_weights(
                weights,
                &format!("{prefix}.merger"),
                gs,
                bits,
                config.swiglu_limit,
            )?,
            merge,
            hidden,
            out_hidden,
            dtype,
        })
    }

    /// The tower's parameter dtype (pixels are cast to it).
    pub fn dtype(&self) -> i32 {
        self.dtype
    }

    /// `[total, head_dim / 2]` rotary angles over (h, w) ids in merge order.
    fn rotary_table(&self, grid_thw: &[(i32, i32, i32)]) -> UniquePtr<MlxArray> {
        let m = self.merge;
        let mut pair_ids = Vec::new();
        let mut max_grid = 1;
        for &(t, h, w) in grid_thw {
            max_grid = max_grid.max(h).max(w);
            let mut frame = Vec::with_capacity((h * w * 2) as usize);
            for hb in 0..h / m {
                for wb in 0..w / m {
                    for hi in 0..m {
                        for wi in 0..m {
                            frame.push(hb * m + hi);
                            frame.push(wb * m + wi);
                        }
                    }
                }
            }
            for _ in 0..t {
                pair_ids.extend_from_slice(&frame);
            }
        }
        let total = (pair_ids.len() / 2) as i32;
        let table = self.rotary.forward(max_grid);
        let idx = mlxcel_core::from_slice_i32(&pair_ids, &[total * 2]);
        let freqs = mlxcel_core::take(&table, &idx, 0);
        let half = mlxcel_core::array_shape(&freqs)[1];
        mlxcel_core::reshape(&freqs, &[total, 2 * half])
    }

    fn cu_seqlens(grid_thw: &[(i32, i32, i32)]) -> Vec<i32> {
        let mut cu = vec![0];
        for &(t, h, w) in grid_thw {
            for _ in 0..t {
                let last = *cu.last().expect("non-empty");
                cu.push(last + h * w);
            }
        }
        cu
    }

    /// Validate `pixels` `[sum t*h*w, C*T*P*P]` against `grid_thw`.
    pub fn check_grid(
        &self,
        pixels: &MlxArray,
        grid_thw: &[(i32, i32, i32)],
    ) -> Result<(), String> {
        let rows = mlxcel_core::array_shape(pixels)[0] as i64;
        let want: i64 = grid_thw
            .iter()
            .map(|&(t, h, w)| i64::from(t) * i64::from(h) * i64::from(w))
            .sum();
        if rows != want {
            return Err(format!(
                "glm5_next vision: {rows} patch rows for grids {grid_thw:?} ({want} patches)"
            ));
        }
        if let Some(&(t, h, w)) = grid_thw
            .iter()
            .find(|&&(t, h, w)| t < 1 || h % self.merge != 0 || w % self.merge != 0)
        {
            return Err(format!(
                "glm5_next vision: grid [{t}, {h}, {w}] is not a positive multiple of the merge \
                 size {}",
                self.merge
            ));
        }
        Ok(())
    }

    /// Tower forward. `grid_thw` lists `(t, h, w)` in patch units; videos pass
    /// one `(1, h, w)` entry per temporal group.
    pub fn forward_with_grid(
        &self,
        pixels: &MlxArray,
        grid_thw: &[(i32, i32, i32)],
    ) -> VisionEncoderOutput {
        let mut h = self.patch_embed.forward(pixels);
        let rotary = self.rotary_table(grid_thw);
        let cu = Self::cu_seqlens(grid_thw);
        for block in &self.blocks {
            h = block.forward(&h, &cu, &rotary);
        }
        let h = self.post_layernorm.forward(&h);
        let h = mlxcel_core::reshape(&h, &[-1, self.merge * self.merge * self.hidden]);
        let h = mlxcel_core::matmul(&h, &mlxcel_core::transpose(&self.downsample_weight));
        let h = match &self.downsample_bias {
            Some(b) => mlxcel_core::add(&h, b),
            None => h,
        };
        let h = mlxcel_core::reshape(&h, &[-1, self.out_hidden]);
        let h = self.merger_proj.forward(&h);
        let h = mlxcel_core::gelu(&self.merger_norm.forward(&h));
        VisionEncoderOutput {
            hidden_states: self.merger_mlp.forward(&h),
        }
    }
}

impl super::VisionEncoder for Glm5NextVisionEncoder {
    fn forward(&self, _pixel_values: &MlxArray) -> VisionEncoderOutput {
        panic!("GLM-5 Next vision tower requires grid_thw; use forward_with_grid()");
    }
}
