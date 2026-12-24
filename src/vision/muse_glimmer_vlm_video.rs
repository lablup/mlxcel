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

//! Muse Glimmer video pair encoding (issues #4131 and #4323).

use image::DynamicImage;
use mlxcel_core::{MlxArray, UniquePtr};

use super::muse_glimmer_vlm::MuseGlimmerVlmModel;
use super::processors::muse_glimmer_video::NO_VIDEO_PROCESSOR;

impl MuseGlimmerVlmModel {
    /// Encode one sampled frame pair at the clip's `(height, width)` into its
    /// projected `[(height / cell) * (width / cell), text_hidden]` features.
    ///
    /// The pair runs through the tower as one temporal patch grid. On Glimmer
    /// 1.5 (compression 4, 56-pixel cells) the reference then averages every
    /// 2x2 block of tower outputs (its shared pooling plan,
    /// `vision/precompute.py` `precompute_video_inputs`) before the image
    /// path's 2x2 pixel shuffle and fusion. On 1.0 (compression 1, 28-pixel
    /// cells) the tower output goes to that image path unpooled, as
    /// transformers' `get_video_features` does.
    pub fn encode_video_pair(
        &self,
        first: &DynamicImage,
        second: &DynamicImage,
        height: u32,
        width: u32,
    ) -> Result<UniquePtr<MlxArray>, String> {
        let video = self
            .video_processor
            .as_ref()
            .ok_or_else(|| NO_VIDEO_PROCESSOR.to_string())?;
        let cell = video.cell as u32;
        if height == 0 || width == 0 || !height.is_multiple_of(cell) || !width.is_multiple_of(cell)
        {
            return Err(format!(
                "Muse Glimmer video frames must be positive multiples of {cell} pixels, got \
                 {width}x{height}"
            ));
        }
        let values = video.pair_pixel_values(&self.image_processor, first, second, height, width);
        let patch = video.patch_size as u32;
        let (grid_h, grid_w) = ((height / patch) as i32, (width / patch) as i32);
        let patch_dim = (2 * 3 * video.patch_size * video.patch_size) as i32;
        let pixels = mlxcel_core::from_slice_f32(&values, &[grid_h * grid_w, patch_dim]);
        let grid = [(1, grid_h, grid_w)];
        let tower = self.vision_tower.forward(&pixels, &grid)?;
        if video.compression_ratio == 1 {
            return self.vision_fusion.forward(&tower, &grid);
        }
        let pooled = pool_2x2_mean(&tower, grid_h, grid_w)?;
        self.vision_fusion
            .forward(&pooled, &[(1, grid_h / 2, grid_w / 2)])
    }
}

/// Average each 2x2 block of a row-major `[grid_h * grid_w, hidden]` grid.
pub(crate) fn pool_2x2_mean(
    features: &MlxArray,
    grid_h: i32,
    grid_w: i32,
) -> Result<UniquePtr<MlxArray>, String> {
    let shape = mlxcel_core::array_shape(features);
    if shape.len() != 2 || shape[0] != grid_h * grid_w || grid_h % 2 != 0 || grid_w % 2 != 0 {
        return Err(format!(
            "Muse Glimmer video pooling needs [{grid_h} * {grid_w}, hidden] with even sides, \
             got {shape:?}"
        ));
    }
    let hidden = shape[1];
    let blocks = mlxcel_core::reshape(features, &[grid_h / 2, 2, grid_w / 2, 2, hidden]);
    let summed = mlxcel_core::sum_axis(&mlxcel_core::sum_axis(&blocks, 3, false), 1, false);
    let quarter = mlxcel_core::from_slice_f32(&[0.25], &[1]);
    let quarter = mlxcel_core::astype(&quarter, mlxcel_core::array_dtype(&summed));
    let mean = mlxcel_core::multiply(&summed, &quarter);
    Ok(mlxcel_core::reshape(
        &mean,
        &[(grid_h / 2) * (grid_w / 2), hidden],
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pooling_averages_each_2x2_block_in_row_major_order() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        // A 4x4 grid with one hidden unit, values = row * 4 + col.
        let values: Vec<f32> = (0..16).map(|v| v as f32).collect();
        let features = mlxcel_core::from_slice_f32(&values, &[16, 1]);
        let pooled = pool_2x2_mean(&features, 4, 4).unwrap();
        mlxcel_core::eval(&pooled);
        let got: Vec<f32> = mlxcel_core::array_to_raw_bytes(&pooled)
            .chunks_exact(4)
            .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        // Block (0,0) = mean(0,1,4,5) = 2.5, (0,1) = mean(2,3,6,7) = 4.5, ...
        assert_eq!(got, vec![2.5, 4.5, 10.5, 12.5]);
        assert!(pool_2x2_mean(&features, 3, 4).is_err());
    }
}
