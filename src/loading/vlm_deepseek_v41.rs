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

//! DeepSeek-V4.1 VLM loader: the text decoder plus the ViT tower, the
//! space-to-depth Aligner and the learned span markers.
//!
//! The published MLX packs use the mlx-vlm key layout (`language_model.*` for
//! the decoder, top-level `vision.*`, `aligner.*`, `image_start`,
//! `image_newline`, `image_end`). The shared sanitizer strips the wrapper
//! prefix and renames the decoder keys; the vision path is kept so the tower,
//! the Aligner and `.gate.bias_vl` reach their owners.

use anyhow::{Context, Result};
use std::path::Path;

use crate::LoadedModel;
use crate::models;
use crate::vision;
use crate::vision::encoders::deepseek_v41::{DeepSeekV41Aligner, DeepSeekV41Vit};

use super::{load_vlm_weights_common, read_sanitized_vlm_config};

/// Load a DeepSeek-V4.1 checkpoint that carries a vision tower.
pub(crate) fn load_deepseek_v41_vlm(model_path: &Path) -> Result<LoadedModel> {
    let (_, full_config) = read_sanitized_vlm_config(model_path)?;
    let args: models::deepseek_v41::ModelArgs =
        serde_json::from_value(full_config).context("Failed to parse the DeepSeek-V4.1 config")?;
    let args = args.normalized().map_err(anyhow::Error::msg)?;
    let token_map =
        models::deepseek_v41::load_engram_token_map(model_path).map_err(anyhow::Error::msg)?;
    let offload =
        models::deepseek_v41::engram_offload_enabled() && !args.engram_layer_ids.is_empty();

    let raw = if offload {
        // Skip the engram tables at load; the row-offloaded path reads only the
        // requested rows from the shards.
        mlxcel_core::weights::load_weights_from_dir_index_filtered(model_path, |key| {
            !key.contains(".engram.embed.")
        })
        .map_err(anyhow::Error::msg)?
    } else {
        load_vlm_weights_common(model_path, None)?
    };
    let sanitized = models::deepseek_v41::DeepSeekV41Model::sanitize_for_vision(&raw, &args)
        .map_err(anyhow::Error::msg)?;
    models::deepseek_v41::DeepSeekV41Model::validate_vision_weights(&sanitized, &args, offload)
        .map_err(anyhow::Error::msg)?;

    let image_token_id = i32::try_from(args.image_token_id)
        .context("DeepSeek-V4.1 image_token_id does not fit in i32")?;
    let text_model = models::deepseek_v41::DeepSeekV41Model::build_from_sanitized(
        &sanitized,
        &args,
        token_map.as_deref(),
        offload.then_some(model_path),
        Some(image_token_id),
    )
    .map_err(anyhow::Error::msg)?;

    let vision_config = args.vision_config();
    let processor = args.image_processor();
    processor.validate().map_err(anyhow::Error::msg)?;
    let n_embed =
        i32::try_from(args.hidden_size).context("DeepSeek-V4.1 hidden_size does not fit in i32")?;
    let vision_tower = DeepSeekV41Vit::from_weights(&sanitized, &vision_config)
        .map_err(|e| anyhow::anyhow!("Failed to load the DeepSeek-V4.1 ViT: {e}"))?;
    let aligner = DeepSeekV41Aligner::from_weights(&sanitized, &vision_config, n_embed)
        .map_err(|e| anyhow::anyhow!("Failed to load the DeepSeek-V4.1 Aligner: {e}"))?;

    let shape = [n_embed];
    let image_start = vision::weights::load_dense_param(&sanitized, "image_start", &shape, None)
        .map_err(anyhow::Error::msg)?;
    let image_newline =
        vision::weights::load_dense_param(&sanitized, "image_newline", &shape, None)
            .map_err(anyhow::Error::msg)?;
    let image_end = vision::weights::load_dense_param(&sanitized, "image_end", &shape, None)
        .map_err(anyhow::Error::msg)?;

    let eos_token_id = args.eos_token_ids().first().copied().unwrap_or(1);
    Ok(LoadedModel::DeepSeekV41VLM(
        vision::deepseek_v41_vl::DeepSeekV41VlModel {
            text_model,
            vision: vision_tower,
            aligner,
            image_start,
            image_end,
            image_newline,
            processor,
            image_token_id,
            eos_token_id,
            n_embed,
        },
    ))
}
