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

//! LFM3-VL multimodal projector.
//!
//! Port of `MultiModalProjector` from `mlx_vlm/models/lfm3_vl/lfm3_vl.py`. The
//! tower returns `[rows, vision_hidden]`; a per-patch `LayerNorm` runs first,
//! then every four consecutive merge-ordered patches are flattened into one
//! `downsample_factor^2 * vision_hidden` row, projected `Linear -> GELU ->
//! Linear` into the text hidden size. Four consecutive merge-ordered patches
//! are exactly one 2x2 merge block, so the token order matches the vision
//! tower's output order.
//!
//! Used by: `vision::lfm3_vl::Lfm3VlModel`.

use mlxcel_core::layers::{LayerNorm, UnifiedLinear};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};

fn load_layer_norm(weights: &WeightMap, prefix: &str, eps: f32) -> Result<LayerNorm, String> {
    let name = format!("{prefix}.weight");
    let weight = weights
        .get(&name)
        .ok_or_else(|| format!("Missing weight: {name}"))?;
    let bias = weights
        .get(&format!("{prefix}.bias"))
        .map(|bias| mlxcel_core::copy(bias));
    Ok(LayerNorm::new(mlxcel_core::copy(weight), bias, eps))
}

/// LFM3-VL `multi_modal_projector`.
pub struct Lfm3VlProjector {
    layer_norm: LayerNorm,
    linear_1: UnifiedLinear,
    linear_2: UnifiedLinear,
    input_dim: i32,
    patches_per_token: i32,
}

impl Lfm3VlProjector {
    /// Load from `multi_modal_projector.*`. `projector_bias` is validated by
    /// the loader; `UnifiedLinear` reads the optional `.bias` companions the
    /// released checkpoints ship.
    pub fn from_weights(
        weights: &WeightMap,
        prefix: &str,
        vision_hidden: i32,
        downsample_factor: i32,
        layer_norm_eps: f32,
        gs: i32,
        bits: i32,
    ) -> Result<Self, String> {
        let input_dim = vision_hidden
            .checked_mul(downsample_factor)
            .and_then(|dim| dim.checked_mul(downsample_factor))
            .ok_or_else(|| "LFM3-VL projector input dim overflows".to_string())?;
        let weight_shape = weights
            .get(&format!("{prefix}.linear_1.weight"))
            .map(|weight| mlxcel_core::array_shape(weight))
            .ok_or_else(|| format!("Missing weight: {prefix}.linear_1.weight"))?;
        if weight_shape.last().copied() != Some(input_dim) {
            return Err(format!(
                "{prefix}.linear_1.weight expects {} input features, but the vision tower \
                 produces {input_dim}",
                weight_shape.last().copied().unwrap_or(0)
            ));
        }
        Ok(Self {
            layer_norm: load_layer_norm(weights, &format!("{prefix}.layer_norm"), layer_norm_eps)?,
            linear_1: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.linear_1"),
                gs,
                bits,
            )?,
            linear_2: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.linear_2"),
                gs,
                bits,
            )?,
            input_dim,
            patches_per_token: downsample_factor.max(1) * downsample_factor.max(1),
        })
    }

    /// `vision_out`: `[rows, vision_hidden]` in merge-block order. Returns
    /// `[rows / downsample_factor^2, text_hidden]`.
    pub fn forward(&self, vision_out: &MlxArray) -> Result<UniquePtr<MlxArray>, String> {
        let shape = mlxcel_core::array_shape(vision_out);
        let rows = *shape
            .first()
            .ok_or_else(|| "LFM3-VL projector input has no rows".to_string())?;
        if rows % self.patches_per_token != 0 {
            return Err(format!(
                "LFM3-VL projector received {rows} patch rows, not a multiple of the \
                 {} patches per token",
                self.patches_per_token
            ));
        }
        let tokens = rows / self.patches_per_token;
        let normalized = self.layer_norm.forward(vision_out);
        let grouped = mlxcel_core::reshape(&normalized, &[tokens, self.input_dim]);
        let x = self.linear_1.forward(&grouped);
        let x = mlxcel_core::gelu(&x);
        Ok(self.linear_2.forward(&x))
    }
}

#[cfg(test)]
mod tests {
    // `expect_err` requires Debug on the Ok payload, which the projector does
    // not implement; this is an error-path assertion.
    #![allow(clippy::err_expect)]

    use super::*;
    use crate::models::embedding_test_support::mlx_test_guard;

    fn extract_f32(arr: &MlxArray) -> Vec<f32> {
        let f = mlxcel_core::astype(arr, mlxcel_core::dtype::FLOAT32);
        mlxcel_core::eval(&f);
        mlxcel_core::array_to_raw_bytes(&f)
            .chunks_exact(4)
            .map(|c| f32::from_ne_bytes(c.try_into().unwrap()))
            .collect()
    }

    #[test]
    fn projector_groups_each_merge_block_into_one_token() {
        let _guard = mlx_test_guard();
        let (vision_hidden, downsample, hidden) = (4i32, 2i32, 3i32);
        let input_dim = vision_hidden * downsample * downsample;
        let mut weights = WeightMap::new();
        weights.insert(
            "p.layer_norm.weight".into(),
            mlxcel_core::ones(&[vision_hidden], mlxcel_core::dtype::FLOAT32),
        );
        weights.insert(
            "p.layer_norm.bias".into(),
            mlxcel_core::zeros(&[vision_hidden], mlxcel_core::dtype::FLOAT32),
        );
        // linear_1 selects each input feature into the first `input_dim` outputs.
        let identity = (0..input_dim * input_dim)
            .map(|i| {
                if i / input_dim == i % input_dim {
                    1.0
                } else {
                    0.0
                }
            })
            .collect::<Vec<_>>();
        weights.insert(
            "p.linear_1.weight".into(),
            mlxcel_core::from_slice_f32(&identity, &[input_dim, input_dim]),
        );
        weights.insert(
            "p.linear_1.bias".into(),
            mlxcel_core::zeros(&[input_dim], mlxcel_core::dtype::FLOAT32),
        );
        let small = (0..hidden * input_dim)
            .map(|i| i as f32 * 0.01)
            .collect::<Vec<_>>();
        weights.insert(
            "p.linear_2.weight".into(),
            mlxcel_core::from_slice_f32(&small, &[hidden, input_dim]),
        );
        weights.insert(
            "p.linear_2.bias".into(),
            mlxcel_core::zeros(&[hidden], mlxcel_core::dtype::FLOAT32),
        );
        let projector =
            Lfm3VlProjector::from_weights(&weights, "p", vision_hidden, downsample, 1e-6, 64, 4)
                .unwrap();
        // Two merge blocks of four rows each.
        let rows = 8i32;
        let values = (0..rows * vision_hidden)
            .map(|i| i as f32)
            .collect::<Vec<_>>();
        let input = mlxcel_core::from_slice_f32(&values, &[rows, vision_hidden]);
        let out = projector.forward(&input).unwrap();
        mlxcel_core::eval(&out);
        assert_eq!(mlxcel_core::array_shape(&out), vec![2, hidden]);
        // Row 0 of the output depends on input features 0..16 (the first block).
        let flat = extract_f32(&out);
        assert!(flat.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn projector_rejects_a_linear_1_width_mismatch() {
        let mut weights = WeightMap::new();
        weights.insert(
            "p.layer_norm.weight".into(),
            mlxcel_core::ones(&[4], mlxcel_core::dtype::FLOAT32),
        );
        weights.insert(
            "p.linear_1.weight".into(),
            mlxcel_core::zeros(&[16, 15], mlxcel_core::dtype::FLOAT32),
        );
        weights.insert(
            "p.linear_2.weight".into(),
            mlxcel_core::zeros(&[3, 16], mlxcel_core::dtype::FLOAT32),
        );
        let err = Lfm3VlProjector::from_weights(&weights, "p", 4, 2, 1e-6, 64, 4)
            .err()
            .expect("expected an error");
        assert!(err.contains("input features"), "{err}");
    }
}
