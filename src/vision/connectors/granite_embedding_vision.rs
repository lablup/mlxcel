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

//! Granite Embedding Vision R2 window Q-Former connector.
//!
//! Maps one image's SigLIP2 NaFlex features `(h * w, 1152)` on an `h x w`
//! patch grid to `nh * (nw + 1)` text-width rows, where `downsample_rate =
//! "q/w"` ("2/4" in the released checkpoint) gives `nh = h / w * q` and
//! `nw = w_patches / w * q`:
//!
//! 1. `norm` (LayerNorm, eps 1e-6) over the patch features.
//! 2. Keys: the normed grid cut into `w x w` windows, plus the learned
//!    `image_positions` `(1, w*w, 1152)`.
//! 3. Queries: the normed grid mean-pooled over `(w/q) x (w/q)` blocks to
//!    `nh x nw`, cut into `q x q` windows, plus the learned `query`
//!    `(1, q*q, 1152)`.
//! 4. A BLIP-2 Q-Former: `layernorm` on the queries, then
//!    `qformer_config.num_hidden_layers` post-norm layers (self-attention,
//!    cross-attention to the window's keys, GELU FFN), all with
//!    `qformer_config.layer_norm_eps`.
//! 5. Un-window to `nh x nw`, `out_linear` (1152 -> 768), plus the learned
//!    `pos_embed` grid (`projector_pos_embed_grid_size`^2 rows) resized to
//!    `nh x nw` with antialiased bilinear in float32.
//! 6. A learned `newline` vector appended after every row.
//!
//! Unlike the Granite 4 Vision projector this runs on rectangular grids of
//! any window-aligned size, so the windowing helpers here take both sides.
//!
//! Used by: Granite Embedding Vision R2 (`models::granite_embedding_vision`).
//! Reference: mlx-vlm `mlx_vlm/models/granite_embedding_vision/connector.py`
//! (https://github.com/Blaizzy/mlx-vlm, MIT license) and IBM's Apache-2.0
//! checkpoint implementation
//! (https://huggingface.co/ibm-granite/granite-embedding-748m-vision-r2).

use mlxcel_core::layers::{LayerNorm, UnifiedLinear};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};

use super::granite4_vision::WindowQFormerLayer;
use crate::vision::encoders::kimi_vl::pos_emb::{Learnable2DInterpPosEmb, PosEmbResample};

/// Epsilon of the connector's input `norm` (an explicit `1e-6` upstream).
const NORM_EPS: f32 = 1e-6;

/// Connector geometry read from `config.json`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GraniteEmbeddingConnectorConfig {
    /// Query window side `q` (`downsample_rate` numerator).
    pub query_side: i32,
    /// Key window side `w` (`downsample_rate` denominator).
    pub window_side: i32,
    /// Vision (and Q-Former) width.
    pub vision_hidden: i32,
    /// Text width the connector projects to.
    pub text_hidden: i32,
    pub num_heads: i32,
    pub num_layers: usize,
    pub qformer_eps: f32,
    /// Side of the learned `pos_embed` grid; `None` when
    /// `use_projector_pos_embed` is false.
    pub pos_embed_grid: Option<i32>,
    pub use_image_newline: bool,
}

impl GraniteEmbeddingConnectorConfig {
    /// Image tokens the connector emits for an `h x w` patch grid. The caller
    /// has already checked that both sides are window-aligned.
    pub fn num_image_tokens(&self, h: i32, w: i32) -> usize {
        let nh = (h / self.window_side * self.query_side) as usize;
        let nw = (w / self.window_side * self.query_side) as usize;
        nh * (nw + usize::from(self.use_image_newline))
    }
}

fn load_layer_norm(weights: &WeightMap, prefix: &str, eps: f32) -> Result<LayerNorm, String> {
    let weight = weights
        .get(&format!("{prefix}.weight"))
        .map(|w| mlxcel_core::copy(w))
        .ok_or_else(|| format!("Weight not found: {prefix}.weight"))?;
    let bias = weights
        .get(&format!("{prefix}.bias"))
        .map(|w| mlxcel_core::copy(w));
    Ok(LayerNorm::new(weight, bias, eps))
}

/// `(rows * cols, C)` on a `rows x cols` grid -> `(windows, side * side, C)`,
/// windows in row-major order (`_window` upstream).
fn window(x: &MlxArray, rows: i32, cols: i32, side: i32) -> UniquePtr<MlxArray> {
    let c = *mlxcel_core::array_shape(x).last().unwrap_or(&0);
    let x = mlxcel_core::reshape(x, &[rows / side, side, cols / side, side, c]);
    let x = mlxcel_core::transpose_axes(&x, &[0, 2, 1, 3, 4]);
    mlxcel_core::reshape(&x, &[(rows / side) * (cols / side), side * side, c])
}

/// Inverse of [`window`]: `(windows, side * side, C)` -> `(rows, cols, C)`.
fn unwindow(x: &MlxArray, rows: i32, cols: i32, side: i32) -> UniquePtr<MlxArray> {
    let c = *mlxcel_core::array_shape(x).last().unwrap_or(&0);
    let x = mlxcel_core::reshape(x, &[rows / side, cols / side, side, side, c]);
    let x = mlxcel_core::transpose_axes(&x, &[0, 2, 1, 3, 4]);
    mlxcel_core::reshape(&x, &[rows, cols, c])
}

/// The Granite Embedding Vision R2 connector.
pub struct GraniteEmbeddingConnector {
    config: GraniteEmbeddingConnectorConfig,
    norm: LayerNorm,
    query: UniquePtr<MlxArray>,
    image_positions: UniquePtr<MlxArray>,
    qformer_layernorm: LayerNorm,
    layers: Vec<WindowQFormerLayer>,
    out_linear: UnifiedLinear,
    pos_embed: Option<Learnable2DInterpPosEmb>,
    newline: Option<UniquePtr<MlxArray>>,
}

impl GraniteEmbeddingConnector {
    /// Load from `{prefix}.*` (`connector` in the released checkpoint).
    /// The `pos_embed` table must already sit under `{prefix}.pos_embed.weight`
    /// (the model's sanitize renames the bare parameter).
    pub fn from_weights(
        weights: &WeightMap,
        prefix: &str,
        config: GraniteEmbeddingConnectorConfig,
        gs: i32,
        bits: i32,
    ) -> Result<Self, String> {
        let GraniteEmbeddingConnectorConfig {
            query_side: q,
            window_side: w,
            vision_hidden,
            text_hidden,
            num_heads,
            ..
        } = config;
        if num_heads <= 0 || vision_hidden % num_heads != 0 {
            return Err(format!(
                "Q-Former width {vision_hidden} is not divisible by {num_heads} attention heads"
            ));
        }
        let query = crate::vision::weights::load_dense_param(
            weights,
            &format!("{prefix}.query"),
            &[1, q * q, vision_hidden],
            Some((gs, bits)),
        )?;
        let image_positions = crate::vision::weights::load_dense_param(
            weights,
            &format!("{prefix}.image_positions"),
            &[1, w * w, vision_hidden],
            Some((gs, bits)),
        )?;
        let layers = (0..config.num_layers)
            .map(|i| {
                WindowQFormerLayer::from_weights(
                    weights,
                    &format!("{prefix}.qformer.encoder.layer.{i}"),
                    num_heads,
                    vision_hidden / num_heads,
                    config.qformer_eps,
                    gs,
                    bits,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let pos_embed = config
            .pos_embed_grid
            .map(|side| {
                Learnable2DInterpPosEmb::from_weights(
                    weights,
                    &format!("{prefix}.pos_embed"),
                    side,
                    side,
                    text_hidden,
                    gs,
                    bits,
                )
                .map(|table| table.with_resample(PosEmbResample::BilinearAntialias))
            })
            .transpose()?;
        let newline = if config.use_image_newline {
            Some(crate::vision::weights::load_dense_param(
                weights,
                &format!("{prefix}.newline"),
                &[text_hidden],
                Some((gs, bits)),
            )?)
        } else {
            None
        };
        Ok(Self {
            config,
            norm: load_layer_norm(weights, &format!("{prefix}.norm"), NORM_EPS)?,
            query,
            image_positions,
            qformer_layernorm: load_layer_norm(
                weights,
                &format!("{prefix}.qformer.layernorm"),
                config.qformer_eps,
            )?,
            layers,
            out_linear: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.out_linear"),
                gs,
                bits,
            )?,
            pos_embed,
            newline,
        })
    }

    /// Geometry this connector was loaded with.
    pub fn config(&self) -> &GraniteEmbeddingConnectorConfig {
        &self.config
    }

    /// `features`: `(h * w, vision_hidden)` for one image on an `h x w`
    /// window-aligned grid. Returns `(num_image_tokens(h, w), text_hidden)`.
    pub fn forward(
        &self,
        features: &MlxArray,
        h: i32,
        w: i32,
    ) -> Result<UniquePtr<MlxArray>, String> {
        let (q, win) = (self.config.query_side, self.config.window_side);
        let rows = mlxcel_core::array_shape(features)[0];
        if h <= 0 || w <= 0 || h % win != 0 || w % win != 0 || h * w != rows {
            return Err(format!(
                "invalid or unaligned patch grid {h}x{w} for window {win} over {rows} features"
            ));
        }
        let c = self.config.vision_hidden;
        let x = self.norm.forward(features);
        let dtype = mlxcel_core::array_dtype(&x);
        let (nh, nw, ratio) = (h / win * q, w / win * q, win / q);

        // Queries: mean over each `ratio x ratio` block, then `q x q` windows.
        // Both axes are averaged in float32 and rounded back once, as the
        // reference's single `mean(axis=(1, 3))` rounds once.
        let blocks = mlxcel_core::astype(
            &mlxcel_core::reshape(&x, &[nh, ratio, nw, ratio, c]),
            mlxcel_core::dtype::FLOAT32,
        );
        let down = mlxcel_core::mean_axis(&mlxcel_core::mean_axis(&blocks, 3, false), 1, false);
        let down = mlxcel_core::astype(&mlxcel_core::reshape(&down, &[nh * nw, c]), dtype);
        let queries = window(&down, nh, nw, q);
        let queries = mlxcel_core::add(&queries, &mlxcel_core::astype(&self.query, dtype));

        // Keys: `win x win` windows of the full-resolution grid.
        let keys = window(&x, h, w, win);
        let keys = mlxcel_core::add(&keys, &mlxcel_core::astype(&self.image_positions, dtype));

        let mut hidden = self.qformer_layernorm.forward(&queries);
        for layer in &self.layers {
            hidden = layer.forward(&hidden, &keys);
        }

        let grid = unwindow(&hidden, nh, nw, q);
        let mut out = self.out_linear.forward(&grid); // (nh, nw, text_hidden)
        let d = self.config.text_hidden;
        if let Some(pos_embed) = &self.pos_embed {
            let out_dtype = mlxcel_core::array_dtype(&out);
            let pe = mlxcel_core::reshape(&pos_embed.pos_for(nh, nw), &[nh, nw, d]);
            out = mlxcel_core::add(&out, &mlxcel_core::astype(&pe, out_dtype));
        }
        if let Some(newline) = &self.newline {
            let out_dtype = mlxcel_core::array_dtype(&out);
            let newline = mlxcel_core::astype(newline, out_dtype);
            let column =
                mlxcel_core::broadcast_to(&mlxcel_core::reshape(&newline, &[1, 1, d]), &[nh, 1, d]);
            out = mlxcel_core::concatenate(&out, &column, 1);
        }
        let tokens = self.config.num_image_tokens(h, w) as i32;
        Ok(mlxcel_core::reshape(&out, &[tokens, d]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(newline: bool) -> GraniteEmbeddingConnectorConfig {
        GraniteEmbeddingConnectorConfig {
            query_side: 2,
            window_side: 4,
            vision_hidden: 8,
            text_hidden: 4,
            num_heads: 2,
            num_layers: 1,
            qformer_eps: 1e-12,
            pos_embed_grid: None,
            use_image_newline: newline,
        }
    }

    #[test]
    fn image_token_count_matches_the_reference_processor() {
        // `(h // window * q) * (w // window * q + newline)`.
        assert_eq!(config(true).num_image_tokens(4, 4), 2 * 3);
        assert_eq!(config(true).num_image_tokens(24, 48), 12 * 25);
        assert_eq!(config(false).num_image_tokens(24, 48), 12 * 24);
        // Extreme aspect ratio: a single window row.
        assert_eq!(config(true).num_image_tokens(4, 180), 2 * 91);
    }

    #[test]
    fn window_and_unwindow_are_inverse_on_rectangular_grids() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        // 4 x 8 grid, one channel, values 0..32 in row-major order.
        let values: Vec<f32> = (0..32).map(|v| v as f32).collect();
        let x = mlxcel_core::from_slice_f32(&values, &[32, 1]);
        let windows = window(&x, 4, 8, 2);
        assert_eq!(mlxcel_core::array_shape(&windows), vec![8, 4, 1]);
        // The first window is the top-left 2x2 block, the second the block
        // to its right.
        let flat = mlxcel_core::utils::array_to_vec_f32(&windows);
        assert_eq!(&flat[..8], &[0.0, 1.0, 8.0, 9.0, 2.0, 3.0, 10.0, 11.0]);
        let back = unwindow(&windows, 4, 8, 2);
        assert_eq!(mlxcel_core::utils::array_to_vec_f32(&back), values);
    }
}
