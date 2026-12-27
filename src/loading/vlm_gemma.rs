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

//! Gemma-family VLM loaders.
//!
//! Families:
//! - Gemma3 VLM
//! - Gemma3n VLM
//!
//! This file keeps Gemma-specific weight sanitation, metadata defaults, and
//! wrapper assembly out of the generic VLM router.

use anyhow::Result;
#[cfg(feature = "xla-iree")]
use mlxcel_core::layers::UnifiedEmbedding;
use mlxcel_core::weights::WeightMap;
use serde_json::Value;
use std::path::Path;

use crate::LoadedModel;
use crate::models;
#[cfg(feature = "xla-iree")]
use crate::multimodal::host_preprocessor::{Gemma3IreeHostPreprocessor, HostPreprocessorError};
use crate::vision;

#[cfg(feature = "xla-iree")]
use super::load_vlm_weights_common_filtered_canonical;
use super::{
    load_vlm_weights_common, parse_required_vlm_subconfig, parse_vlm_config,
    read_optional_model_json, read_sanitized_vlm_config, strip_language_model_prefix,
};

struct Gemma3nMetadata {
    vision_hidden_size: usize,
    image_size: usize,
    image_token_id: i32,
    boi_token_id: i32,
    eoi_token_id: i32,
    vision_rms_eps: f32,
    audio_token_id: i32,
    boa_token_id: i32,
    eoa_token_id: i32,
    audio_soft_tokens_per_clip: usize,
}

fn gemma3n_metadata(config: &Value) -> Gemma3nMetadata {
    Gemma3nMetadata {
        vision_hidden_size: config
            .get("vision_config")
            .and_then(|vc| vc.get("hidden_size"))
            .and_then(|v| v.as_u64())
            .unwrap_or(2048) as usize,
        image_size: config
            .get("vision_config")
            .and_then(|vc| vc.get("image_size"))
            .and_then(|v| v.as_u64())
            .unwrap_or(256) as usize,
        image_token_id: config
            .get("image_token_id")
            .or_else(|| config.get("image_token_index"))
            .and_then(|v| v.as_i64())
            .unwrap_or(262_145) as i32,
        boi_token_id: config
            .get("boi_token_id")
            .and_then(|v| v.as_i64())
            .unwrap_or(255_999) as i32,
        eoi_token_id: config
            .get("eoi_token_id")
            .and_then(|v| v.as_i64())
            .unwrap_or(262_144) as i32,
        vision_rms_eps: config
            .get("vision_config")
            .and_then(|vc| vc.get("rms_norm_eps"))
            .and_then(|v| v.as_f64())
            .unwrap_or(1e-6) as f32,
        audio_token_id: config
            .get("audio_token_id")
            .and_then(|value| value.as_i64())
            .unwrap_or(262_273) as i32,
        boa_token_id: config
            .get("boa_token_id")
            .and_then(|value| value.as_i64())
            .unwrap_or(256_000) as i32,
        eoa_token_id: config
            .get("eoa_token_id")
            .and_then(|value| value.as_i64())
            .unwrap_or(262_272) as i32,
        audio_soft_tokens_per_clip: config
            .get("audio_soft_tokens_per_image")
            .and_then(|value| value.as_u64())
            .unwrap_or(crate::audio::gemma3n::GEMMA3N_AUDIO_SOFT_TOKENS as u64)
            as usize,
    }
}

fn gemma3n_needs_conv_transpose(raw_weights: &WeightMap) -> bool {
    raw_weights
        .get("model.vision_tower.timm_model.blocks.0.0.conv_exp.weight")
        .map(|w| {
            let shape = mlxcel_core::array_shape(w);
            shape.len() == 4 && shape[1] > shape[2]
        })
        .unwrap_or(false)
}

fn gemma3n_language_model_prefix(weights: &WeightMap) -> &'static str {
    if weights.contains_key("language_model.model.embed_tokens.weight") {
        "language_model.model"
    } else {
        "language_model"
    }
}

fn sanitize_gemma3n_weights(raw_weights: WeightMap) -> WeightMap {
    let needs_transpose = gemma3n_needs_conv_transpose(&raw_weights);
    // bf16→f16 conversion for M5 is handled by load_vlm_weights_common in vlm.rs.
    let mut weights = WeightMap::new();

    for (key, value) in raw_weights {
        // Strip the Hugging Face `model.` root with the rule the OpenXLA audio
        // loader resolves too (#4191).
        let new_key = mlxcel_model_spec::tensor_names::TensorFamily::Gemma3n.to_canonical(&key);

        let value = if needs_transpose {
            let shape = mlxcel_core::array_shape(&value);
            // The PyTorch-to-MLX conv axes are shared with the OpenXLA audio
            // loader (#4191).
            let conv2d = mlxcel_model_spec::layout::TORCH_TO_MLX_CONV2D_AXES.map(|a| a as i32);
            let conv1d = mlxcel_model_spec::layout::TORCH_TO_MLX_CONV1D_AXES.map(|a| a as i32);
            if shape.len() == 4 {
                mlxcel_core::transpose_axes(&value, &conv2d)
            } else if shape.len() == 3 && new_key.ends_with(".lconv1d.depthwise_conv1d.weight") {
                mlxcel_core::transpose_axes(&value, &conv1d)
            } else {
                mlxcel_core::copy(&value)
            }
        } else {
            mlxcel_core::copy(&value)
        };

        weights.insert(new_key, value);
    }

    weights
}

/// Parse a Gemma 3 VLM `config.json` as the eager model reads it.
///
/// The shipped Gemma 3 configs omit `vision_config.hidden_act`; the SigLIP
/// default is the tanh GELU (#2423), and the serde default of the shared
/// [`VLMConfig`](vision::config::VLMConfig) alone would leave the tower on
/// exact erf.
///
/// Used by: [`load_gemma3_vlm`], and the eager reference of the pinned
/// eager-MLX-versus-IREE boundary gate (`xla_tests::reference_boundary`), which
/// has to build the tower the loader builds.
fn parse_gemma3_vlm_config(full_config: &Value) -> Result<vision::config::VLMConfig> {
    let mut vlm_config: vision::config::VLMConfig = serde_json::from_value(full_config.clone())
        .map_err(|e| anyhow::anyhow!("Failed to parse VLM config: {}", e))?;
    if let Some(raw_vision) = full_config.get("vision_config") {
        vlm_config
            .vision_config
            .default_missing_hidden_act_to_siglip(raw_vision);
    }
    Ok(vlm_config)
}

/// Bring a Gemma 3 VLM checkpoint's weights to the names and formats the
/// loader reads: the `language_model.` prefix, the tied embedding, and for an
/// NVFP4 export from NVIDIA ModelOpt or compressed-tensors (llm-compressor)
/// the repack of each quantized linear to MLX native NVFP4, as the text-only,
/// Qwen3.5 VLM and Qwen2.5-VL routes do. Without the repack the text model
/// does not find a compressed-tensors export's `weight` at all
/// (`NeoChen1024/gemma-3-12b-it-NVFP4` stores it as `weight_packed`), and
/// reads a ModelOpt export's packed codes as they are.
///
/// Returns the weights and whether the checkpoint was such an export
/// (declared in `quantization_config` or in `hf_quant_config.json`), so the
/// caller can give the text config that layout.
///
/// Used by: [`load_gemma3_vlm`]
fn prepare_gemma3_vlm_weights(
    raw_weights: WeightMap,
    full_config: &Value,
    model_path: &Path,
) -> Result<(WeightMap, bool)> {
    let mut weights = strip_language_model_prefix(raw_weights);
    models::sanitize_tied_embeddings(&mut weights, full_config);
    let external_nvfp4 = models::is_modelopt_nvfp4_text_checkpoint(Some(full_config), model_path);
    if external_nvfp4 {
        models::sanitize_modelopt_nvfp4_weights(&mut weights, Some(full_config))
            .map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    Ok((weights, external_nvfp4))
}

/// Load a Gemma3 VLM model (text + vision tower + projector).
pub(crate) fn load_gemma3_vlm(model_path: &Path) -> Result<LoadedModel> {
    use vision::connectors::avg_pool::AvgPoolProjector;
    use vision::encoders::siglip::SigLipVisionModel;
    use vision::processors::siglip::SigLipProcessor;

    let (_config_str, full_config) = read_sanitized_vlm_config(model_path)?;
    let vlm_config = parse_gemma3_vlm_config(&full_config)?;
    let mut text_config: models::gemma3::ModelArgs =
        serde_json::from_value(vlm_config.text_config.clone())
            .map_err(|e| anyhow::anyhow!("Failed to parse text_config: {}", e))?;

    let (weights, external_nvfp4) = prepare_gemma3_vlm_weights(
        load_vlm_weights_common(model_path, None)?,
        &full_config,
        model_path,
    )?;
    if external_nvfp4 {
        text_config.declare_modelopt_nvfp4_layout();
    }

    let text_model = models::Gemma3Model::from_weights(&weights, &text_config)
        .map_err(|e| anyhow::anyhow!("Failed to load text model: {}", e))?;
    let text_wrapper = models::Gemma3Wrapper::new(text_model);

    let vision_encoder = SigLipVisionModel::from_weights(
        &weights,
        &vlm_config.vision_config,
        "vision_tower.vision_model",
    )
    .map_err(|e| anyhow::anyhow!("Failed to load vision encoder: {}", e))?;

    let mm_tokens_per_image = vlm_config.get_mm_tokens_per_image();
    let connector = AvgPoolProjector::from_weights(
        &weights,
        "multi_modal_projector",
        vlm_config.vision_config.hidden_size,
        vlm_config.vision_config.image_size,
        vlm_config.vision_config.patch_size,
        mm_tokens_per_image,
        vlm_config.vision_config.layer_norm_eps,
    )
    .map_err(|e| anyhow::anyhow!("Failed to load projector: {}", e))?;

    let processor = SigLipProcessor::new(vlm_config.vision_config.image_size);
    let vision_module = vision::VisionModule {
        encoder: Box::new(vision_encoder),
        connector: Box::new(connector),
        processor: Box::new(processor),
        image_token_id: vlm_config.image_token_index,
        pad_token_id: vlm_config.pad_token_id,
        hidden_size: if vlm_config.hidden_size > 0 {
            vlm_config.hidden_size
        } else {
            text_config.hidden_size
        },
        boi_token_id: vlm_config.boi_token_index,
        eoi_token_id: vlm_config.eoi_token_index,
        mm_tokens_per_image,
        merge_strategy: vision::MergeStrategy::Gemma3,
        has_bos: true,
        separator_token_id: None,
        suffix_tokens: Vec::new(),
        // Gemma3 VLM: Python Gemma3Processor wraps image tokens as:
        //   \n\n<start_of_image><image>x256<end_of_image>\n\n
        // Token 108 = "\n\n" in the Gemma3 vocabulary. However, the chat
        // template may already include surrounding \n tokens, so we only add
        // the extra \n\n wrapping when expanding BOI tokens from the template.
        block_prefix_tokens: vec![108],
        block_suffix_tokens: vec![108],
        pixtral_layout: None,
        newline_runs: std::sync::OnceLock::new(),
    };

    let vlm = vision::VisionLanguageModel {
        text_model: Box::new(LoadedModel::Gemma3(text_wrapper)),
        vision: vision_module,
    };

    Ok(LoadedModel::Gemma3VLM(vlm))
}

#[cfg(feature = "xla-iree")]
fn is_gemma3_text_embedding_weight(name: &str) -> bool {
    name.strip_prefix("language_model.")
        .unwrap_or(name)
        .starts_with("model.embed_tokens.")
}

/// Load the bounded Gemma3 host producer paired with the resident IREE
/// SigLIP/averaging-projector module. Only the text embedding table is retained
/// in MLX; no language layer or host vision tower is constructed.
#[cfg(feature = "xla-iree")]
pub(crate) fn load_gemma3_iree_host_preprocessor(
    model_path: &Path,
    device: &str,
) -> Result<Gemma3IreeHostPreprocessor, HostPreprocessorError> {
    use vision::config::VLMConfig;
    use vision::processors::siglip::SigLipProcessor;

    let (_config_str, full_config) = read_sanitized_vlm_config(model_path)
        .map_err(|error| HostPreprocessorError::InvalidConfig(error.to_string()))?;
    if !full_config
        .get("vision_config")
        .is_some_and(Value::is_object)
        || !full_config.get("text_config").is_some_and(Value::is_object)
    {
        return Err(HostPreprocessorError::FamilyMismatch {
            actual: "unqualified gemma3 config without vision_config/text_config".to_string(),
        });
    }
    let vlm_config: VLMConfig = serde_json::from_value(full_config.clone())
        .map_err(|error| HostPreprocessorError::InvalidConfig(error.to_string()))?;
    if vlm_config.model_type != "gemma3"
        || vlm_config
            .text_config
            .get("model_type")
            .and_then(Value::as_str)
            != Some("gemma3_text")
    {
        return Err(HostPreprocessorError::FamilyMismatch {
            actual: format!(
                "model_type={:?}, text_model_type={:?}",
                vlm_config.model_type,
                vlm_config
                    .text_config
                    .get("model_type")
                    .and_then(Value::as_str)
            ),
        });
    }
    let text_config: models::gemma3::ModelArgs =
        serde_json::from_value(vlm_config.text_config.clone())
            .map_err(|error| HostPreprocessorError::InvalidConfig(error.to_string()))?;

    let weights = load_vlm_weights_common_filtered_canonical(model_path, |name| {
        is_gemma3_text_embedding_weight(name)
    })
    .map(strip_language_model_prefix)
    .map_err(|error| HostPreprocessorError::WeightLoad(error.to_string()))?;
    let quant_group_size = full_config
        .get("quantization")
        .and_then(|value| value.get("group_size"))
        .and_then(Value::as_i64)
        .unwrap_or(64) as i32;
    let quant_bits = full_config
        .get("quantization")
        .and_then(|value| value.get("bits"))
        .and_then(Value::as_i64)
        .unwrap_or(4) as i32;
    let text_embeddings = UnifiedEmbedding::from_weights(
        &weights,
        "model.embed_tokens",
        quant_group_size,
        quant_bits,
    )
    .map_err(|error| {
        HostPreprocessorError::WeightLoad(format!(
            "missing or invalid Gemma3 text embedding table: {error}"
        ))
    })?;
    let tokens_per_image = vlm_config.get_mm_tokens_per_image();
    let processor = SigLipProcessor::new(vlm_config.vision_config.image_size);
    let projector = mlxcel_xla::IreeVisionProjector::load(model_path, device)
        .map_err(HostPreprocessorError::Iree)?;
    // The newline-run table the image-block merge needs, probed once here
    // rather than per request (issue #2761).
    let tokenizer = crate::tokenizer::load_tokenizer(model_path).map_err(|error| {
        HostPreprocessorError::InvalidConfig(format!("Gemma3 tokenizer: {error}"))
    })?;
    let mut encode = |text: &str, add_special: bool| -> Vec<i32> {
        tokenizer
            .encode(text, add_special)
            .ok()
            .and_then(|ids| ids.into_iter().map(|id| i32::try_from(id).ok()).collect())
            .unwrap_or_default()
    };
    let newline_runs = crate::multimodal::gemma3_vlm_prompt::newline_run_token_ids(&mut encode);
    crate::multimodal::gemma3_vlm_prompt::warn_if_newline_runs_empty(&newline_runs);

    Gemma3IreeHostPreprocessor::from_parts(
        Box::new(processor),
        text_embeddings,
        projector,
        vlm_config.image_token_index,
        vlm_config.pad_token_id,
        vlm_config.boi_token_index,
        vlm_config.eoi_token_index,
        tokens_per_image,
        text_config.hidden_size,
        vlm_config.vision_config.image_size,
        text_config.max_position_embeddings,
        device.to_string(),
        newline_runs,
    )
}

#[cfg(all(feature = "xla-iree", any(test, feature = "xla-reference-diagnostics")))]
#[path = "vlm_gemma_xla_tests.rs"]
mod xla_tests;

#[cfg(feature = "xla-reference-diagnostics")]
pub use xla_tests::reference_boundary::run_gemma3_eager_mlx_iree_prepared_boundary;

#[cfg(all(test, feature = "xla-backend"))]
#[path = "vlm_gemma_xla_mask_tests.rs"]
mod xla_mask_tests;

#[cfg(all(test, feature = "xla-iree", feature = "test-utils"))]
#[path = "vlm_gemma3_margin_tests.rs"]
mod margin_tests;

/// Load a Gemma3n VLM model.
pub(crate) fn load_gemma3n_vlm(model_path: &Path) -> Result<LoadedModel> {
    use vision::encoders::gemma3n::load_gemma3n_vision;
    use vision::processors::siglip::SigLipProcessor;

    let (config_str, full_config) = read_sanitized_vlm_config(model_path)?;
    let top_args: models::gemma3n::ModelArgs = parse_vlm_config(&config_str, "Gemma3n config")?;
    let text_config = top_args.text_args();
    let metadata = gemma3n_metadata(&full_config);
    // Audio feature-extractor metadata belongs to preprocessor_config when
    // both sidecars exist; processor_config is the compatibility fallback.
    let processor_config = read_optional_model_json(model_path, "preprocessor_config.json")
        .or_else(|| read_optional_model_json(model_path, "processor_config.json"));

    let mut weights = sanitize_gemma3n_weights(load_vlm_weights_common(model_path, None)?);
    models::sanitize_tied_embeddings(&mut weights, &full_config);

    let language_model = models::gemma3n::Gemma3nLanguageModel::from_weights(
        &weights,
        &text_config,
        gemma3n_language_model_prefix(&weights),
    )
    .map_err(|e| anyhow::anyhow!("Failed to load text model: {}", e))?;

    let text_model = models::Gemma3nModel {
        language_model,
        config: text_config.clone(),
    };

    let vision_tower = load_gemma3n_vision(&weights, "vision_tower.timm_model")
        .map_err(|e| anyhow::anyhow!("Failed to load vision tower: {}", e))?;

    let group_size = text_config
        .quantization
        .as_ref()
        .map(|q| q.group_size as i32)
        .unwrap_or(64);
    let bits = text_config
        .quantization
        .as_ref()
        .map(|q| q.bits as i32)
        .unwrap_or(4);

    let embed_vision = models::gemma3n::Gemma3nMultimodalEmbedder::from_weights(
        &weights,
        "embed_vision",
        metadata.vision_hidden_size,
        text_config.hidden_size,
        metadata.vision_rms_eps,
        group_size,
        bits,
    )
    .map_err(|e| anyhow::anyhow!("Failed to load multimodal embedder: {}", e))?;

    let processor = SigLipProcessor::new_rescale_only(metadata.image_size);

    let mut vlm = vision::Gemma3nVLModel::new(
        text_model,
        vision_tower,
        embed_vision,
        processor,
        metadata.image_token_id,
        metadata.boi_token_id,
        metadata.eoi_token_id,
        metadata.vision_hidden_size,
    );

    // Audio is optional at load time. Text/vision-only converted checkpoints
    // can omit the entire audio namespace without failing model startup.
    if let Some(audio_config_value) = full_config.get("audio_config")
        && !audio_config_value.is_null()
        && weights.contains_key("audio_tower.subsample_conv_projection.conv_0.conv.weight")
    {
        let audio_config: crate::audio::gemma3n::Gemma3nAudioConfig =
            serde_json::from_value(audio_config_value.clone()).map_err(|error| {
                anyhow::anyhow!("Failed to parse Gemma3n audio_config: {error}")
            })?;
        let audio_tower = crate::audio::gemma3n::Gemma3nAudioEncoder::from_weights(
            &weights,
            "audio_tower",
            &audio_config,
            group_size,
            bits,
        )
        .map_err(|error| anyhow::anyhow!("Failed to load Gemma3n audio tower: {error}"))?;
        let embed_audio = models::gemma3n::Gemma3nAudioEmbedder::from_weights(
            &weights,
            "embed_audio",
            &audio_config,
            text_config.hidden_size,
            group_size,
            bits,
        )
        .map_err(|error| anyhow::anyhow!("Failed to load Gemma3n audio embedder: {error}"))?;
        let audio_preprocess_policy = crate::audio::AudioFamilyPolicy::from_gemma3n_configs(
            &full_config,
            processor_config.as_ref(),
            metadata.audio_soft_tokens_per_clip,
        )
        .map_err(|error| anyhow::anyhow!("Failed to load Gemma3n audio policy: {error}"))?;
        vlm.set_audio(
            audio_tower,
            embed_audio,
            metadata.audio_token_id,
            metadata.boa_token_id,
            metadata.eoa_token_id,
            metadata.audio_soft_tokens_per_clip,
            audio_preprocess_policy,
        );
    }

    Ok(LoadedModel::Gemma3nVLM(vlm))
}

/// Sanitize Gemma4 audio weights: transpose conv weights from PyTorch to MLX format.
fn sanitize_gemma4_audio_weights(weights: &mut mlxcel_core::weights::WeightMap) {
    let audio_keys: Vec<String> = weights
        .keys()
        .filter(|k| k.starts_with("audio_tower."))
        .cloned()
        .collect();

    for key in audio_keys {
        let shape = {
            let w = weights.get(&key).unwrap();
            mlxcel_core::array_shape(w)
        };

        // Conv2d: PyTorch [out, in, kH, kW] -> MLX [out, kH, kW, in].
        // Skip already-channel-last checkpoints to avoid double-converting the
        // shape (issue #428): the mlx-community gemma4 weights ship channel-last.
        if key.contains("subsample_conv_projection")
            && key.contains("conv.weight")
            && shape.len() == 4
            && !crate::loading::conv2d_weight_is_channel_last(&shape)
        {
            let w = weights.remove(&key).unwrap();
            let transposed = mlxcel_core::transpose_axes(&w, &[0, 2, 3, 1]);
            weights.insert(key, transposed);
        }
        // Conv1d depthwise: PyTorch [out, in, kW] -> MLX [out, kW, in].
        // The Conformer lconv1d is depthwise (in == 1), so the channel-last
        // form is [out, kW, 1]; skip it when already converted (issue #428).
        else if key.contains("depthwise_conv1d.weight")
            && shape.len() == 3
            && !crate::loading::conv1d_weight_is_channel_last(&shape)
        {
            let w = weights.remove(&key).unwrap();
            let transposed = mlxcel_core::transpose_axes(&w, &[0, 2, 1]);
            weights.insert(key, transposed);
        }
    }
}

/// Load a Gemma4 VLM model.
pub(crate) fn load_gemma4_vlm(model_path: &Path) -> Result<LoadedModel> {
    models::switch_layers::with_owned_stack_cache(
        |m| build_gemma4_vlm(model_path, m),
        anyhow::Error::msg,
    )
}

fn build_gemma4_vlm(model_path: &Path, materialized: &mut bool) -> Result<LoadedModel> {
    let (config_str, full_config) = read_sanitized_vlm_config(model_path)?;
    let args: models::gemma4::ModelArgs = parse_vlm_config(&config_str, "Gemma4 config")?;
    args.validate_text_config()
        .map_err(|e| anyhow::anyhow!("Gemma4 config: {e}"))?;
    let (mut weights, weight_backing) = models::load_gemma4_vlm_weights_with_backing(model_path)
        .map_err(|e| anyhow::anyhow!("Failed to load Gemma4 VLM weights: {}", e))?;
    // ModelOpt NVFP4 exports nest weights under `model.` and pack the text
    // decoder as ModelOpt FP4 triplets. Remap the keys (text decoder AND the
    // `model.vision_tower.` / `model.embed_vision.` front-end) and repack the
    // quantized language-model groups so the vision tower and text model both
    // bind on the VLM path (issue #749). This is a no-op for MLX-community
    // Gemma 4 VLM checkpoints: they carry no `model.language_model.` keys and no
    // `weight_scale_2` sidecars, so both stages inside skip immediately.
    models::sanitize_gemma4_nvfp4_weights(&mut weights, Some(&full_config), materialized)
        .map_err(|e| anyhow::anyhow!("Failed to load Gemma4 VLM weights: {}", e))?;
    // Drop k_proj/v_proj/k_norm weight entries for KV-shared layers before
    // building the model.  The weight loader already materialized them via
    // eval_all, but releasing the entries here prevents the model constructor
    // from holding duplicate references and frees the backing VRAM after load.
    // Mirrors upstream mlx-lm PR #1240 (commit df1d3f3).
    models::strip_gemma4_kv_shared_weights(&mut weights, &full_config);
    models::sanitize_tied_embeddings(&mut weights, &full_config);

    // Sanitize audio conv weights (PyTorch -> MLX format)
    sanitize_gemma4_audio_weights(&mut weights);

    let text_model = models::Gemma4Model::from_weights(&weights, &args)
        .map_err(|e| anyhow::anyhow!("Failed to load Gemma4 text model: {}", e))?;

    let vision_config: vision::encoders::gemma4::Gemma4VisionConfig =
        parse_required_vlm_subconfig(&full_config, "vision_config", "Gemma4 vision config")?;

    let text_quant = args.text_args().quantization;
    let group_size = text_quant
        .as_ref()
        .map(|q| q.group_size as i32)
        .unwrap_or(64);
    let bits = text_quant.as_ref().map(|q| q.bits as i32).unwrap_or(4);

    let vision_tower = vision::encoders::gemma4::Gemma4VisionModel::from_weights(
        &weights,
        "vision_tower",
        &vision_config,
        group_size,
        bits,
    )
    .map_err(|e| anyhow::anyhow!("Failed to load Gemma4 vision tower: {}", e))?;

    // The RMS norm is applied BEFORE the projection on the vision encoder's
    // output dim (`vision_config.hidden_size`), matching upstream mlx-vlm
    // after the `embedding_post_projection_norm` -> `embedding_pre_projection_norm`
    // rename. This is a BREAKING change for pre-rename Gemma 4 VLM checkpoints;
    // users must re-download `mlx-community/gemma-4-*-it-4bit` or equivalent.
    let embed_vision = vision::gemma4_multimodal_embedder::Gemma4MultimodalEmbedder::from_weights(
        &weights,
        "embed_vision",
        vision_config.hidden_size,
        vision_config.rms_norm_eps(),
        group_size,
        bits,
    )
    .map_err(|e| anyhow::anyhow!("Failed to load Gemma4 multimodal embedder: {}", e))?;

    let processor_config = read_optional_model_json(model_path, "processor_config.json");
    let image_processor_config = processor_config
        .as_ref()
        .and_then(|config| config.get("image_processor").cloned());
    let max_soft_tokens = image_processor_config
        .as_ref()
        .and_then(|cfg| cfg.get("max_soft_tokens"))
        .and_then(|value| value.as_u64())
        .unwrap_or(vision_config.default_output_length as u64) as usize;
    let patch_size = image_processor_config
        .as_ref()
        .and_then(|cfg| cfg.get("patch_size"))
        .and_then(|value| value.as_u64())
        .unwrap_or(vision_config.patch_size as u64) as usize;
    let pooling_kernel_size = image_processor_config
        .as_ref()
        .and_then(|cfg| cfg.get("pooling_kernel_size"))
        .and_then(|value| value.as_u64())
        .unwrap_or(vision_config.pooling_kernel_size as u64) as usize;

    let processor = vision::processors::gemma4::Gemma4Processor::new(
        patch_size,
        max_soft_tokens,
        pooling_kernel_size,
    );

    let mut vlm = vision::Gemma4VLModel::new(
        models::Gemma4Wrapper::new(text_model),
        vision_tower,
        embed_vision,
        processor,
        full_config
            .get("image_token_id")
            .and_then(|value| value.as_i64())
            .unwrap_or(258_880) as i32,
        full_config
            .get("boi_token_id")
            .and_then(|value| value.as_i64())
            .unwrap_or(255_999) as i32,
        full_config
            .get("eoi_token_id")
            .and_then(|value| value.as_i64())
            .unwrap_or(258_882) as i32,
    );
    vlm.set_weight_backing(weight_backing);

    // Load audio tower if audio_config is present
    if let Some(audio_config_val) = full_config.get("audio_config")
        && !audio_config_val.is_null()
    {
        let audio_config: crate::audio::AudioConfig =
            serde_json::from_value(audio_config_val.clone())
                .map_err(|e| anyhow::anyhow!("Failed to parse audio_config: {}", e))?;

        // Only load if audio weights actually exist
        if weights.contains_key("audio_tower.output_proj.weight") {
            let audio_tower = crate::audio::AudioEncoder::from_weights(
                &weights,
                "audio_tower",
                &audio_config,
                group_size,
                bits,
            )
            .map_err(|e| anyhow::anyhow!("Failed to load audio tower: {}", e))?;

            // Audio embedder: RMS norm on the audio encoder's output dim
            // (`audio_config.hidden_size`) BEFORE projection, matching the
            // reordered upstream Gemma 4 multimodal embedder. See the note on
            // `embed_vision` above for migration guidance.
            let embed_audio =
                vision::gemma4_multimodal_embedder::Gemma4MultimodalEmbedder::from_weights(
                    &weights,
                    "embed_audio",
                    audio_config.hidden_size,
                    audio_config.rms_norm_eps,
                    group_size,
                    bits,
                )
                .map_err(|e| anyhow::anyhow!("Failed to load audio embedder: {}", e))?;

            let audio_token_id = full_config
                .get("audio_token_id")
                .and_then(|v| v.as_i64())
                .unwrap_or(258_881) as i32;
            let boa_token_id = full_config
                .get("boa_token_id")
                .and_then(|v| v.as_i64())
                .unwrap_or(256_000) as i32;
            let eoa_token_id = full_config
                .get("eoa_token_id")
                .and_then(|v| v.as_i64())
                .unwrap_or(258_883) as i32;

            vlm.set_audio(
                audio_tower,
                embed_audio,
                audio_token_id,
                boa_token_id,
                eoa_token_id,
            );

            // Mel front-end config: honor a `feature_extractor` block from
            // processor_config.json when the checkpoint ships one; the
            // published Gemma 4 E-series checkpoints do not, so this
            // resolves to the reference defaults (fft_length 512).
            vlm.audio_extractor_config =
                crate::audio::AudioFeatureExtractorConfig::from_processor_config(
                    processor_config.as_ref(),
                );

            eprintln!(
                "Loaded Gemma4 audio encoder ({} Conformer layers)",
                audio_config.num_hidden_layers
            );
        }
    }

    Ok(LoadedModel::Gemma4VLM(vlm))
}

#[cfg(test)]
#[path = "vlm_gemma_tests.rs"]
mod tests;
