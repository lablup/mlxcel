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
// Derived from mlx-vlm's LFM3-VL (MIT project), Copyright 2026 The
// HuggingFace Team. See NOTICE.

//! LFM3-VL vision tower.
//!
//! Port of `mlx_vlm/models/lfm3_vl/vision.py`: a linear temporal patchifier,
//! gated depthwise spatial convolutions interleaved with bidirectional
//! attention layers that carry axial (row/column) RoPE, all at the checkpoint's
//! vision widths. Each temporal frame is run through the whole stack on its own
//! `h * w` patches, so attention never crosses a frame or an image boundary.
//!
//! Patch rows arrive in merge-block order (raster over `(h / 2, w / 2)` blocks,
//! then the 2x2 positions inside each block), which is the order the processor
//! emits and the order [`grid_positions`] reproduces for the RoPE table.
//!
//! Used by: `vision::lfm3_vl::Lfm3VlModel`, `loading::load_lfm3_vl`.

use mlxcel_core::layers::{RMSNorm, UnifiedLinear};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use serde::Deserialize;

use crate::models::lfm3::Lfm3Mlp;

/// Axial RoPE parameters (`rope_parameters` of `vision_config`).
#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct Lfm3VlRopeParameters {
    pub rope_type: String,
    pub rope_theta: f32,
}

impl Default for Lfm3VlRopeParameters {
    fn default() -> Self {
        Self {
            rope_type: "axial".into(),
            rope_theta: 1e6,
        }
    }
}

/// LFM3-VL vision-tower config (the `vision_config` sub-object).
#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct Lfm3VlVisionConfig {
    pub hidden_size: i32,
    pub intermediate_size: i32,
    pub num_hidden_layers: usize,
    pub num_attention_heads: i32,
    pub num_key_value_heads: i32,
    pub in_channels: i32,
    pub patch_size: i32,
    pub temporal_patch_size: i32,
    pub spatial_merge_size: i32,
    pub conv_kernel_size: i32,
    pub norm_eps: f32,
    pub layer_types: Vec<String>,
    pub rope_parameters: Lfm3VlRopeParameters,
}

impl Default for Lfm3VlVisionConfig {
    fn default() -> Self {
        Self {
            hidden_size: 1024,
            intermediate_size: 2560,
            num_hidden_layers: 14,
            num_attention_heads: 16,
            num_key_value_heads: 8,
            in_channels: 3,
            patch_size: 16,
            temporal_patch_size: 2,
            spatial_merge_size: 2,
            conv_kernel_size: 3,
            norm_eps: 1e-5,
            layer_types: vec!["conv".into(); 14],
            rope_parameters: Lfm3VlRopeParameters::default(),
        }
    }
}

impl Lfm3VlVisionConfig {
    /// Reject a config the tower cannot run, naming the offending field.
    pub fn validate(&self) -> Result<(), String> {
        if self.layer_types.len() != self.num_hidden_layers || self.layer_types.is_empty() {
            return Err(
                "vision layer_types must contain num_hidden_layers entries (at least one)".into(),
            );
        }
        if let Some(kind) = self
            .layer_types
            .iter()
            .find(|kind| !matches!(kind.as_str(), "conv" | "full_attention"))
        {
            return Err(format!("Unsupported LFM3 vision layer type: {kind}"));
        }
        if self.rope_parameters.rope_type != "axial" {
            return Err(format!(
                "LFM3 vision requires axial rotary embeddings (rope_type: {})",
                self.rope_parameters.rope_type
            ));
        }
        if !self.rope_parameters.rope_theta.is_finite() || self.rope_parameters.rope_theta <= 0. {
            return Err("vision rope_theta must be positive".into());
        }
        if self.hidden_size <= 0
            || self.num_attention_heads <= 0
            || self.num_key_value_heads <= 0
            || self.hidden_size % self.num_attention_heads != 0
            || self.num_attention_heads % self.num_key_value_heads != 0
        {
            return Err("invalid hidden_size / attention head counts".into());
        }
        if self.head_dim() % 2 != 0 {
            return Err("vision head_dim must be even for axial rotary embeddings".into());
        }
        if self.patch_size <= 0
            || self.temporal_patch_size <= 0
            || self.spatial_merge_size <= 0
            || self.conv_kernel_size <= 0
            || self.in_channels <= 0
            || self.intermediate_size <= 0
        {
            return Err("vision patch, merge and convolution sizes must be positive".into());
        }
        if !self.norm_eps.is_finite() || self.norm_eps <= 0. {
            return Err("vision norm_eps must be positive".into());
        }
        Ok(())
    }

    #[must_use]
    pub fn head_dim(&self) -> i32 {
        self.hidden_size / self.num_attention_heads
    }

    #[must_use]
    pub fn patch_dim(&self) -> i32 {
        self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size
    }
}

/// Patch coordinates in merge-block order for an `h x w` patch grid.
///
/// `np.meshgrid(arange(h), arange(w), indexing="ij")` raster, reshaped to
/// `(h/m, m, w/m, m, 2)` and transposed to `(h/m, w/m, m, m, 2)`, so the blocks
/// come first and the 2x2 in-block positions vary fastest. The processor emits
/// patch rows in exactly this order.
#[must_use]
pub fn grid_positions(height: i32, width: i32, merge: i32) -> Vec<(i32, i32)> {
    let (h, w, m) = (height.max(0), width.max(0), merge.max(1));
    let mut out = Vec::with_capacity((h * w).max(0) as usize);
    for block_y in 0..h / m {
        for block_x in 0..w / m {
            for inner_y in 0..m {
                for inner_x in 0..m {
                    out.push((block_y * m + inner_y, block_x * m + inner_x));
                }
            }
        }
    }
    out
}

/// Axial RoPE `(cos, sin)` tables, each `h * w * head_dim` row-major.
///
/// `spatial_dim = head_dim / 2`; the first `spatial_dim / 2` frequencies are
/// `theta ** (-arange(0, spatial_dim, 2) / spatial_dim)`. Each patch's
/// `(row, col)` is multiplied by every frequency, the two `head_dim / 2`-long
/// halves concatenated, and the resulting `head_dim` angles duplicated twice
/// so the rotate-half application over the whole head matches the reference.
#[must_use]
pub fn axial_rope_tables(
    height: i32,
    width: i32,
    head_dim: i32,
    theta: f32,
    merge: i32,
) -> (Vec<f32>, Vec<f32>) {
    let hidden = head_dim.max(0) as usize;
    let spatial_dim = hidden / 2;
    let half = spatial_dim / 2;
    let inv_freq = (0..half)
        .map(|i| {
            let exponent = (2 * i) as f64 / spatial_dim as f64;
            f64::from(theta).powf(-exponent) as f32
        })
        .collect::<Vec<_>>();
    let coords = grid_positions(height, width, merge);
    let mut cos = vec![0f32; coords.len() * hidden];
    let mut sin = vec![0f32; coords.len() * hidden];
    for (row, &(y, x)) in coords.iter().enumerate() {
        // angles = (coords[..., None] * inv_freq).reshape(N, 32): the row
        // coordinates fill the first half, then the column coordinates.
        let mut angles = vec![0f32; spatial_dim];
        for (i, &freq) in inv_freq.iter().enumerate() {
            angles[i] = y as f32 * freq;
            angles[half + i] = x as f32 * freq;
        }
        let base = row * hidden;
        for (i, (cos_slot, sin_slot)) in cos[base..base + hidden]
            .iter_mut()
            .zip(sin[base..base + hidden].iter_mut())
            .enumerate()
        {
            let angle = angles[i % spatial_dim];
            *cos_slot = angle.cos();
            *sin_slot = angle.sin();
        }
    }
    (cos, sin)
}

fn load_rms_norm(weights: &WeightMap, prefix: &str, eps: f32) -> Result<RMSNorm, String> {
    let name = format!("{prefix}.weight");
    let weight = weights
        .get(&name)
        .ok_or_else(|| format!("Missing weight: {name}"))?;
    Ok(RMSNorm::new(mlxcel_core::copy(weight), eps))
}

fn slice_last(x: &MlxArray, start: i32, stop: i32) -> UniquePtr<MlxArray> {
    let shape = mlxcel_core::array_shape(x);
    let rank = shape.len();
    let mut starts = vec![0i32; rank];
    let mut stops = shape.clone();
    starts[rank - 1] = start;
    stops[rank - 1] = stop;
    mlxcel_core::slice(x, &starts, &stops)
}

struct VisionAttention {
    q_proj: UnifiedLinear,
    k_proj: UnifiedLinear,
    v_proj: UnifiedLinear,
    out_proj: UnifiedLinear,
    q_layernorm: RMSNorm,
    k_layernorm: RMSNorm,
    heads: i32,
    kv_heads: i32,
    dim: i32,
    scale: f32,
}

impl VisionAttention {
    fn from_weights(
        weights: &WeightMap,
        prefix: &str,
        cfg: &Lfm3VlVisionConfig,
        gs: i32,
        bits: i32,
    ) -> Result<Self, String> {
        let linear = |name: &str| {
            UnifiedLinear::from_weights(weights, &format!("{prefix}.{name}"), gs, bits)
        };
        let dim = cfg.head_dim();
        Ok(Self {
            q_proj: linear("q_proj")?,
            k_proj: linear("k_proj")?,
            v_proj: linear("v_proj")?,
            out_proj: linear("out_proj")?,
            q_layernorm: load_rms_norm(weights, &format!("{prefix}.q_layernorm"), cfg.norm_eps)?,
            k_layernorm: load_rms_norm(weights, &format!("{prefix}.k_layernorm"), cfg.norm_eps)?,
            heads: cfg.num_attention_heads,
            kv_heads: cfg.num_key_value_heads,
            dim,
            scale: (dim as f32).powf(-0.5),
        })
    }

    /// Rotate-half over the whole head: `(x[:d/2] cos - x[d/2:] sin,
    /// x[d/2:] cos + x[:d/2] sin)`, with the rotation in f32 as upstream does.
    fn rotate(&self, x: &MlxArray, cos: &MlxArray, sin: &MlxArray) -> UniquePtr<MlxArray> {
        let dtype = mlxcel_core::array_dtype(x);
        let f32_x = mlxcel_core::astype(x, mlxcel_core::dtype::FLOAT32);
        let half = self.dim / 2;
        let first = slice_last(&f32_x, 0, half);
        let second = slice_last(&f32_x, half, self.dim);
        let cos_first = slice_last(cos, 0, half);
        let cos_second = slice_last(cos, half, self.dim);
        let sin_first = slice_last(sin, 0, half);
        let sin_second = slice_last(sin, half, self.dim);
        let rotated_first = mlxcel_core::subtract(
            &mlxcel_core::multiply(&first, &cos_first),
            &mlxcel_core::multiply(&second, &sin_first),
        );
        let rotated_second = mlxcel_core::add(
            &mlxcel_core::multiply(&second, &cos_second),
            &mlxcel_core::multiply(&first, &sin_second),
        );
        let out = mlxcel_core::concatenate(&rotated_first, &rotated_second, -1);
        mlxcel_core::astype(&out, dtype)
    }

    /// `x`: `[1, n, hidden]`, `cos`/`sin`: `[n, dim]`. Bidirectional, no mask.
    fn forward(&self, x: &MlxArray, cos: &MlxArray, sin: &MlxArray) -> UniquePtr<MlxArray> {
        let n = mlxcel_core::array_shape(x)[1];
        let heads_shape = |heads: i32| [1, n, heads, self.dim];
        let q = self.q_layernorm.forward(&mlxcel_core::reshape(
            &self.q_proj.forward(x),
            &heads_shape(self.heads),
        ));
        let k = self.k_layernorm.forward(&mlxcel_core::reshape(
            &self.k_proj.forward(x),
            &heads_shape(self.kv_heads),
        ));
        let v = mlxcel_core::reshape(&self.v_proj.forward(x), &heads_shape(self.kv_heads));
        // [n, dim] -> [1, n, 1, dim] so the tables broadcast over heads/batch.
        let cos = mlxcel_core::reshape(cos, &[1, n, 1, self.dim]);
        let sin = mlxcel_core::reshape(sin, &[1, n, 1, self.dim]);
        let q = self.rotate(&q, &cos, &sin);
        let k = self.rotate(&k, &cos, &sin);
        // [1, n, heads, dim] -> [1, heads, n, dim]
        let transpose = |t: &MlxArray| mlxcel_core::transpose_axes(t, &[0, 2, 1, 3]);
        let (q, k, v) = (transpose(&q), transpose(&k), transpose(&v));
        let out = unsafe {
            mlxcel_core::layers::attention_from_ptr(
                &q,
                &k,
                &v,
                self.scale,
                std::ptr::null(),
                0.0,
                0,
            )
        };
        let out = mlxcel_core::transpose_axes(&out, &[0, 2, 1, 3]);
        let out = mlxcel_core::reshape(&out, &[1, n, self.heads * self.dim]);
        self.out_proj.forward(&out)
    }
}

/// Reorder `[1, h*w, C]` merge-block-order rows into the raster
/// `[1, h, w, C]` grid the depthwise convolution consumes.
pub(crate) fn reorder_merge_to_raster(
    x: &MlxArray,
    height: i32,
    width: i32,
    merge: i32,
) -> UniquePtr<MlxArray> {
    let m = merge.max(1);
    let c = *mlxcel_core::array_shape(x).last().unwrap_or(&0);
    let x = mlxcel_core::reshape(x, &[height / m, width / m, m, m, c]);
    let x = mlxcel_core::transpose_axes(&x, &[0, 2, 1, 3, 4]);
    mlxcel_core::reshape(&x, &[1, height, width, c])
}

/// Inverse of [`reorder_merge_to_raster`]: `[1, h, w, C]` -> `[1, h*w, C]`.
pub(crate) fn reorder_raster_to_merge(
    grid: &MlxArray,
    height: i32,
    width: i32,
    merge: i32,
) -> UniquePtr<MlxArray> {
    let m = merge.max(1);
    let c = *mlxcel_core::array_shape(grid).last().unwrap_or(&0);
    let out = mlxcel_core::reshape(grid, &[height / m, m, width / m, m, c]);
    let out = mlxcel_core::transpose_axes(&out, &[0, 2, 1, 3, 4]);
    mlxcel_core::reshape(&out, &[1, height * width, c])
}

struct VisionConv {
    in_proj: UnifiedLinear,
    spatial_conv_weight: UniquePtr<MlxArray>,
    out_proj: UnifiedLinear,
    merge: i32,
    kernel: i32,
}

impl VisionConv {
    fn from_weights(
        weights: &WeightMap,
        prefix: &str,
        cfg: &Lfm3VlVisionConfig,
        gs: i32,
        bits: i32,
    ) -> Result<Self, String> {
        let linear = |name: &str| {
            UnifiedLinear::from_weights(weights, &format!("{prefix}.{name}"), gs, bits)
        };
        let name = format!("{prefix}.spatial_conv.weight");
        let weight = weights
            .get(&name)
            .ok_or_else(|| format!("Missing weight: {name}"))?;
        let shape = mlxcel_core::array_shape(weight);
        if shape
            != [
                cfg.hidden_size,
                cfg.conv_kernel_size,
                cfg.conv_kernel_size,
                1,
            ]
        {
            return Err(format!(
                "{name}: expected depthwise MLX layout [{} , {}, {}, 1], got {shape:?}",
                cfg.hidden_size, cfg.conv_kernel_size, cfg.conv_kernel_size
            ));
        }
        Ok(Self {
            in_proj: linear("in_proj")?,
            spatial_conv_weight: mlxcel_core::copy(weight),
            out_proj: linear("out_proj")?,
            merge: cfg.spatial_merge_size,
            kernel: cfg.conv_kernel_size,
        })
    }

    /// `x`: `[1, h*w, hidden]`. Returns `[1, h*w, hidden]`.
    fn forward(
        &self,
        x: &MlxArray,
        height: i32,
        width: i32,
    ) -> Result<UniquePtr<MlxArray>, String> {
        let m = self.merge;
        if height <= 0 || width <= 0 || height % m != 0 || width % m != 0 {
            return Err(format!(
                "LFM3 vision conv grid {height}x{width} is not a multiple of merge size {m}"
            ));
        }
        let hidden = *mlxcel_core::array_shape(x)
            .last()
            .ok_or_else(|| "LFM3 vision conv input has no last axis".to_string())?;
        let projected = self.in_proj.forward(x);
        let b = slice_last(&projected, 0, hidden);
        let c = slice_last(&projected, hidden, 2 * hidden);
        let v = slice_last(&projected, 2 * hidden, 3 * hidden);
        let bv = mlxcel_core::multiply(&b, &v);
        // Merge-block order -> raster [1, h, w, hidden].
        let grid = reorder_merge_to_raster(&bv, height, width, m);
        let pad = self.kernel / 2;
        let conv = mlxcel_core::conv2d(
            &grid,
            &self.spatial_conv_weight,
            1,
            1,
            pad,
            pad,
            1,
            1,
            hidden,
        );
        // raster -> merge-block order
        let out = reorder_raster_to_merge(&conv, height, width, m);
        Ok(self.out_proj.forward(&mlxcel_core::multiply(&c, &out)))
    }
}

enum Mixer {
    Conv(VisionConv),
    Attention(VisionAttention),
}

struct VisionLayer {
    mixer: Mixer,
    operator_norm: RMSNorm,
    ffn_norm: RMSNorm,
    feed_forward: Lfm3Mlp,
}

impl VisionLayer {
    fn from_weights(
        weights: &WeightMap,
        prefix: &str,
        cfg: &Lfm3VlVisionConfig,
        index: usize,
        gs: i32,
        bits: i32,
    ) -> Result<Self, String> {
        let mixer = if cfg.layer_types[index] == "full_attention" {
            Mixer::Attention(VisionAttention::from_weights(
                weights,
                &format!("{prefix}.self_attn"),
                cfg,
                gs,
                bits,
            )?)
        } else {
            Mixer::Conv(VisionConv::from_weights(
                weights,
                &format!("{prefix}.conv"),
                cfg,
                gs,
                bits,
            )?)
        };
        Ok(Self {
            mixer,
            operator_norm: load_rms_norm(
                weights,
                &format!("{prefix}.operator_norm"),
                cfg.norm_eps,
            )?,
            ffn_norm: load_rms_norm(weights, &format!("{prefix}.ffn_norm"), cfg.norm_eps)?,
            feed_forward: Lfm3Mlp::from_weights(
                weights,
                &format!("{prefix}.feed_forward"),
                gs,
                bits,
            )?,
        })
    }

    fn forward(
        &self,
        x: &MlxArray,
        height: i32,
        width: i32,
        cos: &MlxArray,
        sin: &MlxArray,
    ) -> Result<UniquePtr<MlxArray>, String> {
        let h = self.operator_norm.forward(x);
        let h = match &self.mixer {
            Mixer::Attention(attn) => attn.forward(&h, cos, sin),
            Mixer::Conv(conv) => conv.forward(&h, height, width)?,
        };
        let x = mlxcel_core::add(x, &h);
        let h = self.feed_forward.forward(&self.ffn_norm.forward(&x));
        Ok(mlxcel_core::add(&x, &h))
    }
}

/// LFM3-VL vision tower.
pub struct Lfm3VlVisionTower {
    patchifier: UnifiedLinear,
    embedding_norm: RMSNorm,
    layers: Vec<VisionLayer>,
    cfg: Lfm3VlVisionConfig,
    dtype: i32,
}

impl Lfm3VlVisionTower {
    /// Load from the `vision_tower.*` weights. `gs`/`bits` let a future
    /// quantized tower load through the same path; the released checkpoints
    /// keep the tower at source precision, and `UnifiedLinear` loads a plain
    /// tensor when no `.scales` companion is present.
    pub fn from_weights(
        weights: &WeightMap,
        prefix: &str,
        cfg: &Lfm3VlVisionConfig,
        gs: i32,
        bits: i32,
    ) -> Result<Self, String> {
        cfg.validate()?;
        let patchifier =
            UnifiedLinear::from_weights(weights, &format!("{prefix}.patchifier"), gs, bits)?;
        let embedding_norm =
            load_rms_norm(weights, &format!("{prefix}.embedding_norm"), cfg.norm_eps)?;
        let dtype = weights
            .get(&format!("{prefix}.embedding_norm.weight"))
            .map_or(mlxcel_core::dtype::FLOAT32, |weight| {
                mlxcel_core::array_dtype(weight)
            });
        let layers = (0..cfg.num_hidden_layers)
            .map(|index| {
                VisionLayer::from_weights(
                    weights,
                    &format!("{prefix}.layers.{index}"),
                    cfg,
                    index,
                    gs,
                    bits,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            patchifier,
            embedding_norm,
            layers,
            cfg: cfg.clone(),
            dtype,
        })
    }

    /// `pixel_values`: `[sum(t*h*w), patch_dim]` in merge-block order per
    /// temporal frame; `grid_thw` holds one `(t, h, w)` per media item.
    /// Returns `[sum(t*h*w), hidden_size]`, frames concatenated in order.
    pub fn forward(
        &self,
        pixel_values: &MlxArray,
        grid_thw: &[(i32, i32, i32)],
    ) -> Result<UniquePtr<MlxArray>, String> {
        let rows = mlxcel_core::array_shape(pixel_values)[0];
        let expected: i64 = grid_thw
            .iter()
            .map(|&(t, h, w)| i64::from(t.max(0)) * i64::from(h.max(0)) * i64::from(w.max(0)))
            .sum();
        if expected != i64::from(rows) {
            return Err(format!(
                "LFM3-VL pixel patch count {rows} does not match grid_thw ({expected})"
            ));
        }
        let patch_dim = self.cfg.patch_dim();
        let n_patches = self.cfg.hidden_size;
        let mut frames: Vec<UniquePtr<MlxArray>> = Vec::new();
        let mut offset = 0i32;
        for &(t, h, w) in grid_thw {
            if t <= 0 || h <= 0 || w <= 0 {
                return Err(format!(
                    "LFM3-VL grid_thw contains non-positive {t}x{h}x{w}"
                ));
            }
            if h % self.cfg.spatial_merge_size != 0 || w % self.cfg.spatial_merge_size != 0 {
                return Err(format!(
                    "LFM3-VL patch grid {h}x{w} is not a multiple of merge size {}",
                    self.cfg.spatial_merge_size
                ));
            }
            let (cos, sin) = axial_rope_tables(
                h,
                w,
                self.cfg.head_dim(),
                self.cfg.rope_parameters.rope_theta,
                self.cfg.spatial_merge_size,
            );
            let cos = mlxcel_core::from_slice_f32(&cos, &[h * w, self.cfg.head_dim()]);
            let sin = mlxcel_core::from_slice_f32(&sin, &[h * w, self.cfg.head_dim()]);
            for _ in 0..t {
                let n = h * w;
                let patches =
                    mlxcel_core::slice(pixel_values, &[offset, 0], &[offset + n, patch_dim]);
                let patches = mlxcel_core::reshape(&patches, &[1, n, patch_dim]);
                let patches = mlxcel_core::astype(&patches, self.dtype);
                let mut x = self
                    .embedding_norm
                    .forward(&self.patchifier.forward(&patches));
                for layer in &self.layers {
                    x = layer.forward(&x, h, w, &cos, &sin)?;
                }
                debug_assert_eq!(mlxcel_core::array_shape(&x), vec![1, n, n_patches]);
                frames.push(x);
                offset += n;
            }
        }
        if offset != rows {
            return Err(format!(
                "LFM3-VL consumed {offset} patch row(s) but the tensor holds {rows}"
            ));
        }
        let mut iter = frames.into_iter();
        let first = iter
            .next()
            .ok_or_else(|| "LFM3-VL grid_thw is empty".to_string())?;
        let combined = iter.fold(first, |acc, next| mlxcel_core::concatenate(&acc, &next, 1));
        // [1, sum(t*h*w), hidden] -> [sum(t*h*w), hidden], as upstream returns.
        Ok(mlxcel_core::reshape(&combined, &[rows, n_patches]))
    }
}

#[cfg(test)]
#[path = "lfm3_vl_tests.rs"]
mod tests;
