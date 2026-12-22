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

//! Qwen3.8-Flash-Next (`qwen4_exp`) and Qwen4-35B-A3B (`qwen4_moe`) loader.

use std::path::Path;

use anyhow::Result;
use mlxcel_core::weights::WeightMap;
use serde_json::Value;

use crate::LoadedModel;
use crate::models;
use crate::vision;

use super::qwen::text_only_vision_config;
use super::qwen3_vision::load_qwen3_vl_vision_encoder;
use super::{
    inherit_qwen_vision_quantization, load_vlm_weights_common, parse_required_vlm_subconfig,
    qwen_vl_processor_with_norm, qwen35_vl_token_ids, read_sanitized_vlm_config,
};

/// Upstream's `VisionConfig.__post_init__` refuses deepstack features: the
/// text model has nowhere to inject them.
fn reject_deepstack(full_config: &Value) -> Result<()> {
    let indexes = full_config
        .get("vision_config")
        .and_then(|vision| vision.get("deepstack_visual_indexes"));
    match indexes {
        None | Some(Value::Null) => Ok(()),
        Some(Value::Array(items)) if items.is_empty() => Ok(()),
        Some(other) => Err(anyhow::anyhow!(
            "Qwen4-Exp does not use deepstack visual features, but \
             vision_config.deepstack_visual_indexes={other} was set"
        )),
    }
}

/// The merger's output rows are the width of the features scattered over the
/// placeholder embeddings. Any width but the text `hidden_size` makes that
/// scatter throw inside MLX on the first image or video request, which aborts
/// the process; a missing merger is left to the encoder loader to report.
fn check_merger_width(vision: &WeightMap, hidden_size: usize) -> Result<()> {
    const MERGER_OUTPUT: &str = "vision_tower.merger.linear_fc2.weight";
    let Some(weight) = vision.get(MERGER_OUTPUT) else {
        return Ok(());
    };
    let shape = mlxcel_core::array_shape(weight);
    if shape.first().map(|&rows| rows as usize) != Some(hidden_size) {
        anyhow::bail!(
            "Qwen4-Exp {MERGER_OUTPUT} has shape {shape:?}: the vision features must be \
             text_config.hidden_size = {hidden_size} wide"
        );
    }
    Ok(())
}

/// Whether the checkpoint carries a vision tower to load.
///
/// The mlx-lm text-only conversion of Qwen4-35B-A3B
/// (`mlx-community/Qwen4-35B-A3B-4bit-text`) keeps `model_type: qwen4_moe`
/// and drops `vision_config` together with the tower's tensors; a
/// `language_model_only: true` config says the same thing outright. A config
/// that still describes a tower whose tensors are gone is refused rather than
/// served as a model that silently ignores images.
fn has_vision_tower(full_config: &Value, vision: &WeightMap) -> Result<bool> {
    let language_model_only = full_config
        .get("language_model_only")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let declares_vision = full_config
        .get("vision_config")
        .is_some_and(Value::is_object);
    if language_model_only || !declares_vision {
        return Ok(false);
    }
    if vision.is_empty() {
        anyhow::bail!(
            "Qwen4-Exp config.json has a vision_config, but the checkpoint stores no \
             vision_tower.* tensors; remove vision_config (or set language_model_only) to load \
             it as a text-only model"
        );
    }
    Ok(true)
}

/// mlx-lm stores the patch embedding as a 2-D `Linear` over patches flattened
/// in PyTorch's `[C, T, H, W]` order (`VisionModel` in
/// ml-explore/mlx-lm#2141). Reshape it to the MLX Conv3d layout
/// `[out, T, H, W, C]` that the Qwen3-VL tower loader reads.
fn restore_mlx_lm_patch_embed(
    vision: &mut WeightMap,
    config: &vision::encoders::qwen3_vl::Qwen3VLVisionConfig,
) -> Result<()> {
    const KEY: &str = "vision_tower.patch_embed.proj.weight";
    let Some(weight) = vision.get(KEY) else {
        return Ok(());
    };
    let shape = mlxcel_core::array_shape(weight);
    if shape.len() != 2 {
        return Ok(());
    }
    let dim = |name: &str, value: usize| {
        i32::try_from(value)
            .map_err(|_| anyhow::anyhow!("Qwen4-Exp vision config {name} = {value} is too large"))
    };
    let (channels, frames, patch) = (
        dim("in_channels", config.in_channels)?,
        dim("temporal_patch_size", config.temporal_patch_size)?,
        dim("patch_size", config.patch_size)?,
    );
    let columns = channels
        .checked_mul(frames)
        .and_then(|value| value.checked_mul(patch))
        .and_then(|value| value.checked_mul(patch))
        .ok_or_else(|| {
            anyhow::anyhow!(
                "Qwen4-Exp vision config in_channels * temporal_patch_size * patch_size^2 \
                 ({channels} * {frames} * {patch}^2) overflows"
            )
        })?;
    if shape[1] != columns {
        anyhow::bail!(
            "Qwen4-Exp {KEY} has shape {shape:?}, but the vision config implies \
             in_channels * temporal_patch_size * patch_size^2 = {columns} input columns"
        );
    }
    let conv = mlxcel_core::reshape(weight, &[shape[0], channels, frames, patch, patch]);
    let conv = mlxcel_core::transpose_axes(&conv, &[0, 2, 3, 4, 1]);
    vision.insert(KEY.to_string(), mlxcel_core::contiguous(&conv, false));
    Ok(())
}

/// Diagnostic override of the norm-storage decision (issue #3767).
const NORM_STORAGE_ENV: &str = "MLXCEL_QWEN4_NORM_STORAGE";

/// `MLXCEL_QWEN4_NORM_STORAGE=zero_centered|folded` skips the layout
/// detection and reads the zero-centered norms as stored that way. It exists
/// for A/B validation: the reverted arm of a logit trace, or a conversion
/// whose detection is in doubt. Unset, the layout decides. Any other value is
/// a load error rather than a silently ignored typo.
fn norm_storage_override(value: Option<&str>) -> Result<Option<models::qwen4_exp::NormStorage>> {
    use models::qwen4_exp::NormStorage;
    match value.map(str::trim) {
        None | Some("") => Ok(None),
        Some("zero_centered") => Ok(Some(NormStorage::ZeroCentered)),
        Some("folded") => Ok(Some(NormStorage::Folded)),
        Some(other) => anyhow::bail!(
            "{NORM_STORAGE_ENV}={other:?} is not recognized; use `zero_centered` (norms stored \
             as w), `folded` (stored as 1 + w), or leave it unset to detect from the key layout"
        ),
    }
}

pub(crate) fn load_qwen4_exp_vlm(model_path: &Path) -> Result<LoadedModel> {
    use vision::encoders::qwen3_vl::Qwen3VLVisionConfig;

    let (_config_str, full_config) = read_sanitized_vlm_config(model_path)?;
    // Vendor block FP8 (issue #3768) is decided from config.json before
    // anything reads the tensors: the text config needs the mxfp8 block, and
    // expert streaming must not read E4M3 bytes as packed experts. The vision
    // config keeps the original JSON, since the tower ships dense.
    let fp8 =
        models::qwen4_exp::fp8::detect(&full_config).map_err(|error| anyhow::anyhow!(error))?;
    // A ModelOpt pack (issue #4163) is decided the same way and is exclusive
    // with vendor FP8 by `quant_method`: its NVFP4 experts load at (16, 4).
    let modelopt = models::qwen4_exp::modelopt::detect(&full_config)
        .map_err(|error| anyhow::anyhow!(error))?;
    let text_source = match modelopt {
        Some(plan) => models::qwen4_exp::modelopt::text_config_source(&full_config, plan),
        None => models::qwen4_exp::fp8::text_config_source(&full_config, fp8),
    }
    .map_err(|error| anyhow::anyhow!(error))?;
    let mut text_config = models::qwen4_exp::text_config_from_full(&text_source)
        .map_err(|error| anyhow::anyhow!(error))?;
    drop(text_source);
    text_config.model_dir = Some(model_path.to_path_buf());
    reject_deepstack(&full_config)?;

    text_config.expert_stream = models::qwen4_exp::stream::ExpertStream::resolve(
        model_path,
        text_config.raw.num_hidden_layers,
        text_config.raw.num_experts,
        text_config.raw.num_experts_per_tok,
        models::qwen4_exp::stream::resident_weight_bytes(model_path),
    )
    .map_err(|error| anyhow::anyhow!(error))?;

    let forced_norm_storage =
        norm_storage_override(std::env::var(NORM_STORAGE_ENV).ok().as_deref())?;
    if let Some(forced) = forced_norm_storage {
        tracing::warn!(
            "{NORM_STORAGE_ENV} is set: reading the zero-centered norms as {forced:?} without \
             checking the checkpoint layout"
        );
    }
    let skip_ngram_weight_scale = models::qwen4_exp::fp8::skip_ngram_scale_override(
        std::env::var(models::qwen4_exp::fp8::SKIP_NGRAM_SCALE_ENV)
            .ok()
            .as_deref(),
    )
    .map_err(|error| anyhow::anyhow!(error))?;
    let weights = load_vlm_weights_common(model_path, None)?;
    let models::qwen4_exp::SanitizedWeights {
        text,
        mut vision,
        norm_storage,
        split_injects,
        mlx_lm_vision,
    } = models::qwen4_exp::sanitize_weights_with(
        weights,
        &text_config,
        models::qwen4_exp::SanitizeOptions {
            optiq_marker: full_config
                .get("optiq_vision")
                .is_some_and(Value::is_object),
            norm_storage_override: forced_norm_storage,
            fp8_block: fp8.map(|detected| detected.block_rows),
            skip_ngram_weight_scale,
            modelopt,
        },
    )
    .map_err(|error| anyhow::anyhow!(error))?;
    if modelopt.is_some_and(|plan| plan.fp8_ngram_table) {
        // The converted table is mxfp8 under the experts' NVFP4 default.
        models::qwen4_exp::modelopt::assign_ngram_shard_quantization(
            &mut text_config.quantization,
            text.keys().map(String::as_str),
        );
    }
    tracing::debug!(
        ?norm_storage,
        merged_injects = split_injects.len(),
        mlx_lm_vision,
        "Qwen4-Exp checkpoint layout"
    );
    for (inject, source) in &split_injects {
        text_config.quantization.inherit(inject, source);
    }
    models::qwen4_exp::quant_advice::warn_coarse_hyper_connections(
        &text_config.raw.model_type,
        &text_config.quantization,
        text.keys().map(String::as_str),
    );
    let text_model = models::Qwen4ExpModel::from_weights(&text, &text_config)
        .map_err(|error| anyhow::anyhow!("Failed to load Qwen4-Exp text model: {error}"))?;
    drop(text);

    let has_vision = has_vision_tower(&full_config, &vision)?;
    let mut vision_config: Qwen3VLVisionConfig = if has_vision {
        parse_required_vlm_subconfig(&full_config, "vision_config", "Qwen4-Exp vision config")?
    } else {
        text_only_vision_config(&full_config, "Qwen4-Exp vision config")?
    };
    inherit_qwen_vision_quantization(&mut vision_config, &full_config);

    let vision_encoder = if has_vision {
        check_merger_width(&vision, text_config.raw.hidden_size)?;
        if mlx_lm_vision {
            restore_mlx_lm_patch_embed(&mut vision, &vision_config)?;
        }
        Some(
            load_qwen3_vl_vision_encoder(&mut vision, &vision_config, "vision_tower").map_err(
                |error| anyhow::anyhow!("Failed to load Qwen4-Exp vision encoder: {error}"),
            )?,
        )
    } else {
        None
    };
    let processor =
        qwen_vl_processor_with_norm(model_path, &vision_config, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5])?;
    let token_ids = qwen35_vl_token_ids(&full_config, text_config.raw.vocab_size)?;

    Ok(LoadedModel::Qwen4ExpVLM(vision::Qwen4ExpVLModel {
        text_model,
        vision_encoder,
        text_only_path: (!has_vision).then(|| model_path.display().to_string()),
        processor,
        image_token_id: token_ids.image_token_id,
        video_token_id: token_ids.video_token_id,
        vision_start_token_id: token_ids.vision_start_token_id,
        spatial_merge_size: vision_config.spatial_merge_size,
    }))
}

#[cfg(test)]
#[path = "vlm_qwen4_exp_tests.rs"]
mod tests;
