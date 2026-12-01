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

//! LLaVA-OneVision image and video wrapper.

use anyhow::{Result, ensure};
use image::DynamicImage;
use mlxcel_core::cache::SequenceId;
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::layers::KVCache;
use mlxcel_core::{MlxArray, UniquePtr};

use super::connectors::MultiModalConnector;
use super::connectors::mlp::MLPProjector;
use super::encoders::VisionEncoder;
use super::encoders::siglip::SigLipVisionModel;
use super::merge::{self, InputEmbeddings};
use super::processors::anyres::{
    AnyResProcessor, AnyResTileInfo, onevision_image_tokens, onevision_resize, onevision_token_hw,
    unpadded_token_hw,
};
use crate::models::Qwen2Model;

/// SigLIP-so400m + GELU projector + Qwen2 LLaVA-OneVision model.
pub struct LlavaOnevisionVLModel {
    pub text_model: Qwen2Model,
    pub vision_tower: SigLipVisionModel,
    pub projector: MLPProjector,
    pub image_newline: UniquePtr<MlxArray>,
    pub processor: AnyResProcessor,
    pub image_token_index: i32,
    pub video_token_index: i32,
    pub feature_side: i32,
    pub base_tokens: i32,
    pub max_num_patches: i32,
    pub eos_token_ids: Vec<i32>,
}

impl LlavaOnevisionVLModel {
    /// Number of placeholder rows required for one image.
    pub fn image_token_count(&self, image: &DynamicImage) -> i32 {
        let info = self
            .processor
            .tile_info(image.height() as i32, image.width() as i32);
        onevision_image_tokens(
            &info,
            self.feature_side,
            self.base_tokens,
            self.max_num_patches,
        )
    }

    /// Number of placeholder rows required for one sampled video clip.
    pub fn video_token_count(&self, frames: usize) -> i32 {
        let pooled = (self.feature_side + 1) / 2;
        frames as i32 * pooled * pooled + 1
    }

    /// Build the text embedding stream for mixed images and video clips.
    pub fn media_embeddings(
        &self,
        input_ids: &MlxArray,
        images: &[DynamicImage],
        videos: &[Vec<DynamicImage>],
    ) -> Result<InputEmbeddings> {
        let mut embeddings = self.text_model.embed_tokens.forward(input_ids);

        if !images.is_empty() {
            let (pixels, infos) = self.processor.preprocess_with_tiles(images);
            let features =
                self.image_features(&pixels, &infos, mlxcel_core::array_dtype(&embeddings))?;
            self.ensure_feature_count(input_ids, self.image_token_index, &features, "image")?;
            embeddings =
                merge::merge_llava(self.image_token_index, &features, &embeddings, input_ids)
                    .inputs_embeds;
        }

        if !videos.is_empty() {
            ensure!(
                videos.iter().all(|clip| !clip.is_empty()),
                "video clips must contain at least one sampled frame"
            );
            let pixels = self.processor.preprocess_video_clips(videos);
            let counts: Vec<usize> = videos.iter().map(Vec::len).collect();
            let features =
                self.video_features(&pixels, &counts, mlxcel_core::array_dtype(&embeddings))?;
            self.ensure_feature_count(input_ids, self.video_token_index, &features, "video")?;
            embeddings =
                merge::merge_llava(self.video_token_index, &features, &embeddings, input_ids)
                    .inputs_embeds;
        }

        Ok(InputEmbeddings {
            inputs_embeds: embeddings,
            attention_mask_4d: None,
        })
    }

    fn projected_features(&self, pixels: &MlxArray, dtype: i32) -> UniquePtr<MlxArray> {
        let pixels = mlxcel_core::astype(pixels, dtype);
        let selected = self.vision_tower.forward(&pixels).hidden_states;
        self.projector.forward(&selected)
    }

    fn image_features(
        &self,
        pixels: &MlxArray,
        infos: &[AnyResTileInfo],
        dtype: i32,
    ) -> Result<UniquePtr<MlxArray>> {
        let projected = self.projected_features(pixels, dtype);
        let shape = mlxcel_core::array_shape(&projected);
        let tile_count: i32 = infos.iter().map(|info| info.num_tiles).sum();
        ensure!(
            shape.len() == 3 && shape[0] == tile_count && shape[1] == self.base_tokens,
            "expected {tile_count} image tiles with {} patches each, received feature shape {shape:?}",
            self.base_tokens
        );
        let d = shape[2];
        let mut offset = 0;
        let mut packed = Vec::with_capacity(infos.len());
        for info in infos {
            let tiles = mlxcel_core::slice(
                &projected,
                &[offset, 0, 0],
                &[offset + info.num_tiles, self.base_tokens, d],
            );
            offset += info.num_tiles;
            packed.push(pack_image_features(
                &tiles,
                info,
                self.feature_side,
                self.max_num_patches,
                &self.image_newline,
            )?);
        }
        concatenate_rows(packed)
    }

    fn video_features(
        &self,
        pixels: &MlxArray,
        clip_frames: &[usize],
        dtype: i32,
    ) -> Result<UniquePtr<MlxArray>> {
        let projected = self.projected_features(pixels, dtype);
        pool_video_features(
            &projected,
            clip_frames,
            self.feature_side,
            &self.image_newline,
        )
    }

    fn ensure_feature_count(
        &self,
        input_ids: &MlxArray,
        token: i32,
        features: &MlxArray,
        kind: &str,
    ) -> Result<()> {
        let target = mlxcel_core::from_slice_i32(&[token], &[1]);
        let hits = mlxcel_core::astype(
            &mlxcel_core::equal(input_ids, &target),
            mlxcel_core::dtype::INT32,
        );
        let count = mlxcel_core::sum_all(&hits);
        mlxcel_core::eval(&count);
        let tokens = mlxcel_core::item_i32(&count);
        let rows = mlxcel_core::array_shape(features)[0];
        ensure!(
            tokens == rows,
            "LLaVA-OneVision {kind} features and {kind} tokens do not match: tokens {tokens}, features {rows}"
        );
        Ok(())
    }
}

fn pack_image_features(
    tiles: &MlxArray,
    info: &AnyResTileInfo,
    side: i32,
    max_num_patches: i32,
    image_newline: &MlxArray,
) -> Result<UniquePtr<MlxArray>> {
    let shape = mlxcel_core::array_shape(tiles);
    ensure!(
        shape.len() == 3 && shape[1] == side * side,
        "unexpected image tile feature shape {shape:?}"
    );
    let (base_tokens, d) = (shape[1], shape[2]);
    let dtype = mlxcel_core::array_dtype(tiles);
    let newline = mlxcel_core::astype(image_newline, dtype);
    let base = mlxcel_core::slice(tiles, &[0, 0, 0], &[1, base_tokens, d]);
    let base = mlxcel_core::reshape(&base, &[base_tokens, d]);
    if info.num_tiles <= 1 {
        return Ok(mlxcel_core::concatenate(
            &base,
            &mlxcel_core::reshape(&newline, &[1, d]),
            0,
        ));
    }

    let (nth, ntw) = (info.n_tiles_h, info.n_tiles_w);
    let grid = mlxcel_core::slice(tiles, &[1, 0, 0], &[1 + nth * ntw, base_tokens, d]);
    let grid = mlxcel_core::reshape(&grid, &[nth, ntw, side, side, d]);
    let grid = mlxcel_core::transpose_axes(&grid, &[4, 0, 2, 1, 3]);
    let (gh, gw) = (nth * side, ntw * side);
    let grid = mlxcel_core::reshape(&grid, &[d, gh, gw]);
    let (unpad_h, unpad_w) = unpadded_token_hw(info.orig_h, info.orig_w, nth, ntw, side);
    let unpad_rows = info.orig_w as f64 / info.orig_h as f64 > gw as f64 / gh as f64;
    let grid = if unpad_rows {
        let pad = (gh - unpad_h) / 2;
        mlxcel_core::slice(&grid, &[0, pad, 0], &[d, pad + unpad_h, gw])
    } else {
        let pad = (gw - unpad_w) / 2;
        mlxcel_core::slice(&grid, &[0, 0, pad], &[d, gh, pad + unpad_w])
    };
    let (h, w) = onevision_token_hw(info, side, max_num_patches);
    let grid = if (h, w) == (unpad_h, unpad_w) {
        grid
    } else {
        let nhwc = mlxcel_core::transpose_axes(&grid, &[1, 2, 0]);
        let nhwc = mlxcel_core::expand_dims(&nhwc, 0);
        let resized = onevision_resize(&nhwc, (h, w))?;
        let hwc = mlxcel_core::reshape(&resized, &[h, w, d]);
        mlxcel_core::transpose_axes(&hwc, &[2, 0, 1])
    };
    let newline = mlxcel_core::reshape(&newline, &[d, 1, 1]);
    let newline = mlxcel_core::broadcast_to(&newline, &[d, h, 1]);
    let grid = mlxcel_core::concatenate(&grid, &newline, 2);
    let grid = mlxcel_core::reshape(&grid, &[d, h * (w + 1)]);
    let grid = mlxcel_core::transpose_axes(&grid, &[1, 0]);
    Ok(mlxcel_core::concatenate(&base, &grid, 0))
}

fn pool_video_features(
    projected: &MlxArray,
    clip_frames: &[usize],
    side: i32,
    image_newline: &MlxArray,
) -> Result<UniquePtr<MlxArray>> {
    let shape = mlxcel_core::array_shape(projected);
    ensure!(
        shape.len() == 3 && shape[1] == side * side,
        "unexpected video feature shape {shape:?}"
    );
    let (frames, d) = (shape[0], shape[2]);
    let pooled = (side + 1) / 2;
    let grids = mlxcel_core::reshape(projected, &[frames, side, side, d]);
    let dtype = mlxcel_core::array_dtype(&grids);
    let grids = onevision_resize(&grids, (pooled, pooled))?;
    let grids = mlxcel_core::reshape(&grids, &[frames, pooled * pooled, d]);
    let newline = mlxcel_core::astype(image_newline, dtype);
    let newline = mlxcel_core::reshape(&newline, &[1, d]);
    let mut clips = Vec::with_capacity(clip_frames.len());
    let mut start = 0i32;
    for &count in clip_frames {
        let end = start + count as i32;
        let clip = mlxcel_core::slice(&grids, &[start, 0, 0], &[end, pooled * pooled, d]);
        let clip = mlxcel_core::reshape(&clip, &[count as i32 * pooled * pooled, d]);
        clips.push(mlxcel_core::concatenate(&clip, &newline, 0));
        start = end;
    }
    ensure!(
        start == frames,
        "video frame split accounts for {start} of {frames} frames"
    );
    concatenate_rows(clips)
}

fn concatenate_rows(arrays: Vec<UniquePtr<MlxArray>>) -> Result<UniquePtr<MlxArray>> {
    ensure!(
        !arrays.is_empty(),
        "cannot concatenate an empty media feature list"
    );
    let rows: Vec<_> = arrays.iter().map(|array| &**array).collect();
    Ok(mlxcel_core::concatenate_many(&rows, 0))
}

impl LanguageModel for LlavaOnevisionVLModel {
    fn batched_decode_kind(&self) -> mlxcel_core::generate::BatchedDecodeKind {
        self.text_model.batched_decode_kind()
    }
    fn forward(
        &self,
        ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.text_model.forward(ids, caches, mask)
    }
    fn make_caches(&self) -> Vec<KVCache> {
        self.text_model.make_caches()
    }
    fn num_layers(&self) -> usize {
        self.text_model.num_layers()
    }
    fn eos_token_ids(&self) -> Vec<i32> {
        self.eos_token_ids.clone()
    }
    fn output_suppressed_token_ids(&self) -> Vec<i32> {
        vec![self.image_token_index, self.video_token_index]
    }
    fn embed_tokens(&self, ids: &MlxArray) -> Option<UniquePtr<MlxArray>> {
        Some(self.text_model.embed_tokens.forward(ids))
    }
    fn last_row_logits(
        &self,
        ids: &MlxArray,
        embeds: Option<&MlxArray>,
        seq: Option<SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        pos: usize,
    ) -> Option<UniquePtr<MlxArray>> {
        Some(mlxcel_core::generate::last_row_logits_from(
            &self.text_model,
            ids,
            embeds,
            seq,
            caches,
            mask,
            pos,
        ))
    }
    fn forward_with_embeddings(
        &self,
        ids: &MlxArray,
        embeds: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.text_model
            .forward_with_embeddings(ids, embeds, caches, mask)
    }
    fn forward_with_embeddings_and_sequence_id(
        &self,
        ids: &MlxArray,
        embeds: Option<&MlxArray>,
        seq: Option<SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.text_model
            .forward_with_embeddings_and_sequence_id(ids, embeds, seq, caches, mask)
    }
    fn forward_batched(
        &self,
        ids: &MlxArray,
        caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.text_model.forward_batched(ids, caches, mask)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlxcel_core::utils::array_to_vec_f32;

    #[test]
    fn onevision_packs_and_downsamples_a_two_by_three_tile_grid() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let info = AnyResTileInfo {
            orig_h: 4,
            orig_w: 6,
            n_tiles_h: 2,
            n_tiles_w: 3,
            num_tiles: 7,
        };
        let mut features = vec![100., 101., 102., 103.];
        // Raster values are y * 10 + x, stored as six row-major 2x2 tiles.
        for tile_y in 0..2 {
            for tile_x in 0..3 {
                for y in 0..2 {
                    for x in 0..2 {
                        features.push(((tile_y * 2 + y) * 10 + tile_x * 2 + x) as f32);
                    }
                }
            }
        }
        let tiles = mlxcel_core::from_slice_f32(&features, &[7, 4, 1]);
        let newline = mlxcel_core::from_slice_f32(&[-1.], &[1]);
        // Cap the six tiles at one tile's area. The 4x6 map becomes 1x2
        // with a singleton output row, which mlx-vlm samples at source row zero.
        let packed = pack_image_features(&tiles, &info, 2, 1, &newline).unwrap();
        let expanded_count = onevision_image_tokens(&info, 2, 4, 1);
        assert_eq!(expanded_count, 7);
        assert_eq!(mlxcel_core::array_shape(&packed), [expanded_count, 1]);
        assert_eq!(
            array_to_vec_f32(&packed),
            [100., 101., 102., 103., 1., 4., -1.]
        );

        // A two-tile cap resizes the same grid to 2x3 at half-pixel offsets.
        let packed = pack_image_features(&tiles, &info, 2, 2, &newline).unwrap();
        assert_eq!(onevision_image_tokens(&info, 2, 4, 2), 12);
        assert_eq!(
            array_to_vec_f32(&packed),
            [
                100., 101., 102., 103., 5.5, 7.5, 9.5, -1., 25.5, 27.5, 29.5, -1.
            ]
        );
    }

    #[test]
    fn onevision_single_image_tile_gets_one_newline() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let info = AnyResTileInfo {
            orig_h: 2,
            orig_w: 2,
            n_tiles_h: 0,
            n_tiles_w: 0,
            num_tiles: 1,
        };
        let tiles = mlxcel_core::from_slice_f32(&[0., 1., 2., 3.], &[1, 4, 1]);
        let newline = mlxcel_core::from_slice_f32(&[-1.], &[1]);
        let packed = pack_image_features(&tiles, &info, 2, 9, &newline).unwrap();
        assert_eq!(onevision_image_tokens(&info, 2, 4, 9), 5);
        assert_eq!(array_to_vec_f32(&packed), [0., 1., 2., 3., -1.]);
    }

    #[test]
    fn onevision_anyres_max_9_uses_python_floor_division_at_the_boundary() {
        let info = AnyResTileInfo {
            orig_h: 50,
            orig_w: 162,
            n_tiles_h: 2,
            n_tiles_w: 6,
            num_tiles: 13,
        };
        assert_eq!(onevision_token_hw(&info, 27, 9), (44, 145));
    }

    #[test]
    fn onevision_pools_odd_frame_grids_and_appends_one_newline_per_clip() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let values: Vec<_> = (0..3 * 729).map(|value| value as f32).collect();
        let frames = mlxcel_core::from_slice_f32(&values, &[3, 729, 1]);
        let newline = mlxcel_core::from_slice_f32(&[-1.], &[1]);
        let packed = pool_video_features(&frames, &[2, 1], 27, &newline).unwrap();
        assert_eq!(mlxcel_core::array_shape(&packed), [3 * 14 * 14 + 2, 1]);
        let pooled = array_to_vec_f32(&packed);
        assert_eq!(pooled.iter().filter(|&&v| v == -1.).count(), 2);
        assert_eq!(pooled[392], -1.);
        assert_eq!(pooled[589], -1.);
        for (frame, offset) in [0, 196, 393].into_iter().enumerate() {
            for y in 0..14 {
                for x in 0..14 {
                    let coord = |index: usize| (index as f32 + 0.5) * (27. / 14.) - 0.5;
                    let expected = (frame * 729) as f32 + coord(y) * 27. + coord(x);
                    assert!((pooled[offset + y * 14 + x] - expected).abs() < 0.001);
                }
            }
        }
    }
}
