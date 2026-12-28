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

//! Shared model-loading entry points and routing helpers.
//!
//! Family-specific registries live in sibling modules while this file keeps the
//! public `load_model*` APIs thin and focused on route selection. Model kind
//! and route policy live in `src/model_metadata.rs`.
//!
//! Rationale:
//! - keep directory and weight loading policy in one place
//! - keep family-specific construction out of the public router
//! - make new model additions update policy tables before implementation code

use anyhow::Result;
use serde::de::DeserializeOwned;
use std::fmt::Display;
use std::path::{Path, PathBuf};

use crate::LoadedModel;
use crate::distributed::{
    ShardConfig, TensorParallelErnie45Model, TensorParallelGemma3Model, TensorParallelGemma4Model,
    TensorParallelHunyuanV1DenseModel, TensorParallelLlamaModel, TensorParallelQwen3Model,
    TensorParallelQwen3MoeModel, TensorParallelQwen35Model, validate_supported_runtime,
};
use crate::lora;
use crate::model_metadata::{
    DirectoryLoadRoute, ModelLoadPolicy, WeightLoadRoute, is_ministral3_config, is_mistral4_config,
    model_load_policy,
};
use crate::models::{self, ModelType, get_model_type, sanitize_config_json};
use crate::tokenizer::{self, MlxcelTokenizer};
use mlxcel_core::weights::{MAX_CONFIG_JSON_BYTES, WeightMap};

pub(crate) mod config_backed;
mod materialize;
pub(crate) mod muse_glimmer_dflash2;
pub(crate) mod muse_glimmer_fractional_q4;
pub(crate) mod muse_glimmer_vision_packed;
pub(crate) mod nonstandard;
mod sidecar;
pub(crate) mod special;
mod stop_tokens;
mod vlm;

use self::config_backed::{
    try_load_config_backed_model_from_dir, try_load_config_backed_model_from_weights,
};
use self::materialize::with_weight_materialization;
use self::nonstandard::try_load_nonstandard_model_from_dir;
use self::sidecar::{MAX_TOKENIZER_JSON_BYTES, read_sidecar};
use self::special::try_load_special_model_from_weights;
/// The common VLM weight load (dtype policy included), for model-level tests
/// that check it on a synthetic checkpoint (#3217).
#[cfg(test)]
pub(crate) use self::vlm::load_vlm_weights_common;
use self::vlm::*;

// The decoder config the KV cache rules read (`execution::config_fields`).
pub(crate) use self::vlm::deepseek_vl2_language_config;

// Re-exported at the crate root for the CLI's lazy `--output-audio` load.
#[cfg(feature = "xla-iree")]
pub(crate) use self::vlm::load_gemma3_iree_host_preprocessor;
pub(crate) use self::vlm::load_llava_host_preprocessor;
#[cfg(feature = "xla-iree")]
pub(crate) use self::vlm::load_llava_iree_host_preprocessor;
#[cfg(feature = "xla-backend")]
pub(crate) use self::vlm::load_molmo_host_preprocessor;
#[cfg(feature = "xla-iree")]
pub(crate) use self::vlm::load_molmo_iree_host_preprocessor;
pub use self::vlm::load_qwen3_omni_speech;
#[cfg(feature = "xla-iree")]
pub(crate) use self::vlm::load_qwen3_vl_iree_host_preprocessor;
#[cfg(feature = "xla-iree")]
pub(crate) use self::vlm::load_youtu_vl_iree_host_preprocessor;
#[cfg(feature = "xla-reference-diagnostics")]
pub use self::vlm::run_gemma3_eager_mlx_iree_prepared_boundary;
#[cfg(any(feature = "xla-diagnostics", feature = "xla-diagnostics-cpu"))]
pub use self::vlm::{
    Molmo2XlaVisionReference, Molmo2XlaVisionReferenceProjection, Molmo2XlaVisionReferenceStage,
    load_molmo2_xla_vision_reference,
};
#[cfg(feature = "xla-iree")]
pub(crate) use self::vlm::{
    Phi4MMXlaVisionComponents, load_molmo2_xla_text_embeddings, load_phi4mm_xla_media_components,
    load_phi4mm_xla_text_embeddings,
};
pub(crate) use self::vlm::{load_muse_glimmer_text, load_muse_glimmer_text_model};
// Qwen3-VL-Embedding reuses the generative Qwen3-VL stack verbatim (vision
// tower, DeepStack mergers, M-RoPE text decoder) and only replaces the head
// with pooling, so its loader goes through the same entry point rather than
// duplicating the weight remap and the token-id resolution.
pub(crate) use self::vlm::load_qwen3_vl;
// LiquidAI d1 decisions (`src/decision/d1.rs`) run on the LFM2-VL stack
// unchanged and only replace the head with an answer-slot readout.
pub(crate) use self::vlm::load_lfm2_vl;
pub(crate) use self::vlm::load_lfm3_omni;
pub(crate) use self::vlm::load_lfm3_omni_decision;
pub(crate) use self::vlm::load_lfm3_vl;
pub(crate) use self::vlm::load_lfm3_vl_decision;
// The LFM3-Omni model composes the LFM3-VL sanitize chain and d1 guard, and
// its own loader reuses them (issue #3216).
pub(crate) use self::vlm::{
    is_lfm3_d1_config, sanitize_lfm3_vl_weights, validate_lfm3_vl_quantization,
};
// The Nemotron-H MTP drafter reads its head through the VLM loader's dtype
// policy (issue #3260).
pub(crate) use self::vlm::load_vlm_weights_common_index_filtered;
// Clef decisions (`src/decision/clef.rs`) run on the Qwen3.5 VLM stack
// unchanged and only add a joint schema head over its post-norm hidden.
pub(crate) use self::vlm::load_qwen3_5_vlm;
#[cfg(feature = "xla-iree")]
pub(crate) use self::vlm::{
    load_qwen2_5_vl_iree_host_preprocessor, load_qwen2_vl_iree_host_preprocessor,
};

/// Resolve model path: if a file is given, use its parent directory.
///
/// This provides compatibility with callers that pass a specific model file
/// (e.g. `/path/to/model.safetensors`) instead of the model directory.
fn resolve_model_dir(model_path: &Path) -> PathBuf {
    if model_path.is_file() {
        model_path.parent().unwrap_or(model_path).to_path_buf()
    } else {
        model_path.to_path_buf()
    }
}

fn parse_eos_token_ids(config: &serde_json::Value) -> Vec<i32> {
    match config.get("eos_token_id") {
        Some(serde_json::Value::Number(n)) => {
            if let Some(id) = n.as_i64()
                && let Ok(id) = i32::try_from(id)
            {
                return vec![id];
            }
            Vec::new()
        }
        Some(serde_json::Value::Array(arr)) => arr
            .iter()
            .filter_map(|v| v.as_i64())
            .filter_map(|n| i32::try_from(n).ok())
            .collect(),
        _ => Vec::new(),
    }
}

/// A config's `eos_token_id` (an integer or a list of integers) as token ids,
/// refusing an integer that is not a valid id: a negative id can never match
/// a sampled token, and one past `i32::MAX` would wrap to a different token
/// if narrowed with `as` (#3299). Non-integer entries are skipped, as
/// [`parse_eos_token_ids`] skips them. The error names the offending value.
///
/// Used by: `models::limite_config::ModelArgs::validate`,
/// `models::xing4_0::Xing40Config` deserialization,
/// `models::glm::ModelArgs::eos_token_ids`.
pub(crate) fn checked_eos_token_ids(value: Option<&serde_json::Value>) -> Result<Vec<i32>, String> {
    let items: &[serde_json::Value] = match value {
        Some(serde_json::Value::Array(items)) => items,
        Some(v @ serde_json::Value::Number(_)) => std::slice::from_ref(v),
        _ => return Ok(Vec::new()),
    };
    let mut ids = Vec::with_capacity(items.len());
    for item in items {
        let serde_json::Value::Number(n) = item else {
            continue;
        };
        if !(n.is_i64() || n.is_u64()) {
            continue;
        }
        let id = n
            .as_i64()
            .and_then(|id| i32::try_from(id).ok())
            .filter(|id| *id >= 0)
            .ok_or_else(|| format!("eos_token_id {n} is outside 0..={}", i32::MAX))?;
        ids.push(id);
    }
    Ok(ids)
}

fn tokenizer_eos_token_content(config: &serde_json::Value) -> Option<&str> {
    match config.get("eos_token")? {
        serde_json::Value::String(token) => Some(token.as_str()),
        serde_json::Value::Object(obj) => obj.get("content")?.as_str(),
        _ => None,
    }
}

fn parse_tokenizer_config_eos_token_ids(config: &serde_json::Value) -> Vec<i32> {
    let ids = parse_eos_token_ids(config);
    if !ids.is_empty() {
        return ids;
    }

    let Some(eos_token) = tokenizer_eos_token_content(config) else {
        return Vec::new();
    };
    let Some(decoder) = config
        .get("added_tokens_decoder")
        .and_then(serde_json::Value::as_object)
    else {
        return Vec::new();
    };

    decoder
        .iter()
        .filter_map(|(id, token)| {
            let content = match token {
                serde_json::Value::String(content) => Some(content.as_str()),
                serde_json::Value::Object(obj) => obj.get("content")?.as_str(),
                _ => None,
            }?;
            if content == eos_token {
                id.parse::<i32>().ok()
            } else {
                None
            }
        })
        .collect()
}

/// The ids of the tokenizer's `eos_token` looked up in `tokenizer.json`, for a
/// `tokenizer_config.json` that names the token but whose
/// `added_tokens_decoder` does not resolve it.
///
/// Recent `transformers` releases write no such table at all: the added tokens
/// live only in `tokenizer.json`. The Qwen3.5 conversions on the Hub are such
/// checkpoints. Their tokenizer config says `eos_token: "<|im_end|>"`, while
/// the only id the model config declares (`text_config.eos_token_id`) is
/// `<|endoftext|>`, so the end-of-turn token was not a stop id, was printed,
/// and generation ran on until the model happened to emit `<|endoftext|>`.
/// Only `added_tokens` is deserialized; the vocabulary, which is most of the
/// file, is skipped. A token that exists only in the vocabulary is not found.
///
/// Used by: [`read_eos_token_ids`]
fn tokenizer_json_eos_token_ids(
    model_dir: &Path,
    tokenizer_config: &serde_json::Value,
) -> Vec<i32> {
    let Some(eos_token) = tokenizer_eos_token_content(tokenizer_config) else {
        return Vec::new();
    };
    tokenizer_json_added_tokens(model_dir)
        .into_iter()
        .filter(|(content, _)| content == eos_token)
        .map(|(_, id)| id)
        .collect()
}

/// The `added_tokens` of `tokenizer.json` as `(content, id)` pairs, in file
/// order. Only `added_tokens` is deserialized; the vocabulary, which is most
/// of the file, is skipped. Entries without content or with an id outside
/// `0..=i32::MAX` are dropped; a missing or malformed file yields nothing, and
/// so does one over [`MAX_TOKENIZER_JSON_BYTES`], with a warning.
///
/// Used by: [`tokenizer_json_eos_token_ids`], `stop_tokens::with_family_stop_ids`
fn tokenizer_json_added_tokens(model_dir: &Path) -> Vec<(String, i32)> {
    // Optional fields: one entry of an unexpected shape must not discard the
    // whole list.
    #[derive(serde::Deserialize)]
    struct AddedToken {
        #[serde(default)]
        id: Option<i64>,
        #[serde(default)]
        content: Option<String>,
    }
    #[derive(serde::Deserialize)]
    struct AddedTokens {
        #[serde(default)]
        added_tokens: Vec<AddedToken>,
    }

    let Some(content) = read_sidecar(&model_dir.join("tokenizer.json"), MAX_TOKENIZER_JSON_BYTES)
    else {
        return Vec::new();
    };
    let Ok(tokenizer) = serde_json::from_str::<AddedTokens>(&content) else {
        return Vec::new();
    };
    tokenizer
        .added_tokens
        .into_iter()
        .filter_map(|token| {
            let id = i32::try_from(token.id?).ok().filter(|id| *id >= 0)?;
            Some((token.content?, id))
        })
        .collect()
}

/// Sampling and stop-token defaults read from `generation_config.json`.
///
/// Fields are optional because many checkpoints omit some or all sampling
/// knobs. Callers should overlay these onto their historical defaults only
/// when the user did not explicitly provide that knob.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GenerationConfigDefaults {
    pub eos_token_ids: Vec<i32>,
    /// Opt-in defaults for prefix-causal document parsing.
    pub repetition_penalty: Option<f32>,
    pub max_new_tokens: Option<usize>,
    pub full_repetition_history: bool,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<i32>,
    /// `min_p`, which Transformers' `generate` also reads from this file.
    pub min_p: Option<f32>,
    /// Transformers' `presence_penalty`, which `generate` applies on every
    /// step (Raon-1 sets 1.5). Read for the server default only; `mlxcel
    /// generate` keeps 0.0 (issue #3457). A negative value is ignored.
    pub presence_penalty: Option<f32>,
}

fn parse_generation_config_defaults(config: &serde_json::Value) -> GenerationConfigDefaults {
    GenerationConfigDefaults {
        eos_token_ids: parse_eos_token_ids(config),
        temperature: parse_finite_f32_field(config, "temperature"),
        top_p: parse_finite_f32_field(config, "top_p"),
        top_k: parse_i32_field(config, "top_k"),
        min_p: parse_finite_f32_field(config, "min_p"),
        presence_penalty: parse_presence_penalty(config),
        ..Default::default()
    }
}

/// `presence_penalty` when it is a finite, non-negative number. Anything else
/// present (negative, non-numeric) is ignored with a warning, so the server
/// keeps its 0.0 default rather than rewarding repetition.
fn parse_presence_penalty(config: &serde_json::Value) -> Option<f32> {
    let raw = config.get("presence_penalty")?;
    match parse_finite_f32_field(config, "presence_penalty") {
        Some(value) if value >= 0.0 => Some(value),
        _ if raw.is_null() => None,
        _ => {
            tracing::warn!(
                "generation_config.json presence_penalty {raw} is not a finite non-negative \
                 number; ignoring it"
            );
            None
        }
    }
}

fn parse_finite_f32_field(config: &serde_json::Value, key: &str) -> Option<f32> {
    let value = config.get(key)?.as_f64()?;
    if value.is_finite() {
        Some(value as f32)
    } else {
        None
    }
}

fn parse_i32_field(config: &serde_json::Value, key: &str) -> Option<i32> {
    let value = config.get(key)?.as_i64()?;
    i32::try_from(value).ok()
}

pub(super) fn parse_model_config<T: DeserializeOwned>(config_str: &str) -> Result<T> {
    // Published `config.json` files carry Python's bare `Infinity` / `NaN`
    // (for example Nemotron's `time_step_limit: [0.0, Infinity]`), which
    // strict JSON rejects. Sanitize here so every caller is tolerant; the
    // rewrite is idempotent for callers that already sanitized (#4207).
    let sanitized = sanitize_config_json(config_str);
    serde_json::from_str(&sanitized).map_err(|e| anyhow::anyhow!("Failed to parse config: {}", e))
}

/// Layout-detection guard for conv weights loaded from a checkpoint.
///
/// Several loaders transpose conv weights from PyTorch to MLX channel-last
/// layout while sanitizing a checkpoint. Pre-converted `mlx-community`
/// checkpoints already store these weights channel-last, so an unconditional
/// transpose double-converts and corrupts the shape (see issue #428). These
/// helpers detect the layout from the shape so the transpose fires only for
/// genuine PyTorch-layout weights, which is safe in both directions: a true
/// PyTorch weight is still transposed and an already-MLX weight is left as-is.
///
/// Returns `true` when a 4D conv2d weight is already in MLX channel-last
/// `[out, kH, kW, in]` layout (skip the transpose). PyTorch layout is
/// `[out, in, kH, kW]`.
///
/// Heuristic: in channel-last layout the output-channel count is the leading
/// dim and dominates both spatial dims, and the two kernel dims are equal
/// (square kernels are the norm for these patch/subsample/backbone convs).
/// PyTorch layout puts `in` in dim 1, which generally breaks `dim1 == dim2`
/// (e.g. `[128, 1, 3, 3]` has `dim1=1 != dim2=3`) or `out >= dim1` once the
/// in-channel count exceeds the output count. This mirrors the validated
/// `should_transpose_phi3_patch_embedding` predicate.
#[must_use]
pub(crate) fn conv2d_weight_is_channel_last(shape: &[i32]) -> bool {
    shape.len() == 4 && shape[0] >= shape[1] && shape[0] >= shape[2] && shape[1] == shape[2]
}

/// Returns `true` when a 3D depthwise conv1d weight is already in MLX
/// channel-last `[out, kW, in]` layout (skip the transpose). PyTorch layout is
/// `[out, in, kW]`.
///
/// This predicate is valid only for depthwise kernels, where the in-channel
/// count per group is `1`. In that case channel-last `[out, kW, 1]` carries the
/// `1` in the trailing dim, while PyTorch `[out, 1, kW]` carries it in the
/// middle dim. Detecting `shape[2] == 1 && shape[1] > 1` therefore distinguishes
/// the two depthwise layouts unambiguously: the confirmed Gemma 4 audio kernel
/// `[1024, 5, 1]` is recognized as already-MLX (skip), and its PyTorch form
/// `[1024, 1, 5]` as needing the transpose.
///
/// It does NOT generalize to pointwise conv1d (`kernel == 1`): PyTorch pointwise
/// `[out, in, 1]` and MLX depthwise `[out, kW, 1]` share the same shape
/// signature and cannot be told apart from shape alone. Callers that may receive
/// pointwise weights must scope this guard to depthwise keys.
#[must_use]
pub(crate) fn conv1d_weight_is_channel_last(shape: &[i32]) -> bool {
    shape.len() == 3 && shape[2] == 1 && shape[1] > 1
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Qwen35VlmKind {
    Dense,
    Moe,
}

fn qwen35_vlm_kind(model_type: ModelType) -> Option<Qwen35VlmKind> {
    match model_type {
        ModelType::Qwen35VLM => Some(Qwen35VlmKind::Dense),
        ModelType::Qwen35MoeVLM => Some(Qwen35VlmKind::Moe),
        _ => None,
    }
}

fn require_qwen35_vlm_kind(model_type: ModelType) -> Result<Qwen35VlmKind> {
    qwen35_vlm_kind(model_type).ok_or_else(|| {
        anyhow::anyhow!(
            "Expected a Qwen3.5 VLM variant but got model type: {:?}",
            model_type
        )
    })
}

fn try_load_vlm_model_from_dir(
    model_type: ModelType,
    model_path: &Path,
) -> Result<Option<LoadedModel>> {
    Ok(match model_type {
        ModelType::Llama4VLM => Some(load_llama4_vlm(model_path)?),
        ModelType::MllamaVLM => Some(load_mllama_vlm(model_path)?),
        ModelType::Qwen35VLM | ModelType::Qwen35MoeVLM => {
            Some(match require_qwen35_vlm_kind(model_type)? {
                Qwen35VlmKind::Dense => load_qwen3_5_vlm(model_path)?,
                Qwen35VlmKind::Moe => load_qwen3_5_moe_vlm(model_path)?,
            })
        }
        ModelType::Qwen4ExpVLM => Some(load_qwen4_exp_vlm(model_path)?),
        ModelType::SenseNovaLoopVLM => Some(load_sensenova_loop_vlm(model_path)?),
        ModelType::Gemma3VLM => Some(load_gemma3_vlm(model_path)?),
        ModelType::Gemma4VLM => Some(load_gemma4_vlm(model_path)?),
        ModelType::Gemma4Unified => Some(load_gemma4_unified(model_path)?),
        ModelType::LlavaOnevisionVLM => Some(load_llava_onevision_vlm(model_path)?),
        ModelType::LlavaVLM => Some(load_llava_vlm(model_path)?),
        ModelType::GraniteVisionVLM => Some(load_granite_vision_vlm(model_path)?),
        ModelType::Granite4VisionVLM => Some(load_granite4_vision_vlm(model_path)?),
        ModelType::GraniteDoclingVLM => Some(load_granite_docling_vlm(model_path)?),
        ModelType::DeepSeekOcrVLM => Some(load_deepseekocr_vlm(model_path)?),
        ModelType::DeepSeekOcr2VLM => Some(load_deepseekocr_2_vlm(model_path)?),
        ModelType::UnlimitedOcrVLM => Some(load_unlimited_ocr_vlm(model_path)?),
        ModelType::DeepSeekVL2 => Some(load_deepseek_vl2_vlm(model_path)?),
        ModelType::DeepSeekV41VLM => Some(load_deepseek_v41_vlm(model_path)?),
        ModelType::Glm5NextVLM => Some(load_glm5_next_vlm(model_path)?),
        ModelType::FastVLM => Some(load_fastvlm_vlm(model_path)?),
        ModelType::Ernie45MoeVLM => Some(load_ernie4_5_moe_vlm(model_path)?),
        ModelType::HunyuanVLM => Some(load_hunyuan_vlm(model_path)?),
        ModelType::MiniMaxM3VL => Some(load_minimax_m3_vl(model_path)?),
        ModelType::MuseGlimmerVLM => Some(load_muse_glimmer_vlm(model_path)?),
        ModelType::InklingVLM => Some(load_inkling_vlm(model_path)?),
        ModelType::Inkling2VLM => Some(load_inkling2_vlm(model_path)?),
        ModelType::LlavaBunnyVLM => Some(load_llava_bunny_vlm(model_path)?),
        ModelType::AyaVisionVLM => Some(load_aya_vision_vlm(model_path)?),
        ModelType::PaliGemmaVLM => Some(load_paligemma_vlm(model_path)?),
        ModelType::PixtralVLM => Some(load_pixtral_vlm(model_path)?),
        ModelType::Mistral3VLM => Some(load_mistral3_vlm(model_path)?),
        ModelType::Qwen2VL => Some(load_qwen2_vl(model_path)?),
        ModelType::Qwen25VL => Some(load_qwen2_5_vl(model_path)?),
        ModelType::Qwen3VL => Some(load_qwen3_vl(model_path)?),
        ModelType::Qwen3VLMoe => Some(load_qwen3_vl_moe(model_path)?),
        ModelType::Qwen3OmniMoe => Some(load_qwen3_omni_moe(model_path)?),
        ModelType::CohereCompassVLM => Some(load_cohere_compass_vlm(model_path)?),
        ModelType::PaddleOcrVL => Some(load_paddleocr_vl(model_path)?),
        ModelType::Step3p7 => Some(load_step3p7_vl(model_path)?),
        ModelType::DotsOcrVL => Some(load_dots_ocr_vl(model_path)?),
        ModelType::OxrVL => Some(load_oxr_vl(model_path)?),
        ModelType::FalconOcrVL => Some(load_falcon_ocr_vl(model_path)?),
        ModelType::JinaVLM => Some(load_jina_vlm(model_path)?),
        ModelType::Glm4v => Some(load_glm4v(model_path)?),
        ModelType::Glm4vMoe => Some(load_glm4v_moe(model_path)?),
        ModelType::GlmOcr => Some(load_glm_ocr(model_path)?),
        ModelType::MiniCPMOVLM => Some(load_minicpmo_vlm(model_path)?),
        ModelType::MiniCPMV46VLM | ModelType::MiniCPMV47VLM | ModelType::MiniCPMOcrVLM => {
            Some(load_minicpmv4_6_vlm(model_path)?)
        }
        ModelType::Moondream3VLM => Some(load_moondream3_vlm(model_path)?),
        ModelType::Moondream2VLM => Some(load_moondream2_vlm(model_path)?),
        ModelType::Florence2VLM => Some(load_florence2_vlm(model_path)?),
        ModelType::NemotronParseVLM => Some(load_nemotron_parse_vlm(model_path)?),
        ModelType::NemotronParseV35VLM => Some(vlm::load_nemotron_parse_v35(model_path)?),
        ModelType::NemotronVoiceChat => Some(LoadedModel::NemotronVoiceChat(
            crate::models::NemotronVoiceChatModel::load(model_path)?,
        )),
        ModelType::Gemma3nVLM => Some(load_gemma3n_vlm(model_path)?),
        ModelType::Phi4MMVLM => Some(load_phi4mm_vlm(model_path)?),
        ModelType::Phi4SigLipVLM => Some(load_phi4_siglip_vlm(model_path)?),
        ModelType::Phi3VLM => Some(load_phi3_vlm(model_path)?),
        ModelType::MolmoVLM => Some(load_molmo_vlm(model_path)?),
        ModelType::Molmo2VLM => Some(load_molmo2_vlm(model_path)?),
        ModelType::MolmoPointVLM => Some(load_molmo_point_vlm(model_path)?),
        ModelType::MiMoV2VLM => Some(load_mimo_v2_vlm(model_path)?),
        ModelType::NemotronHNanoOmniVLM => Some(load_nemotron_h_nano_omni_vlm(model_path)?),
        ModelType::YoutuVLM => Some(load_youtu_vl_vlm(model_path)?),
        ModelType::InternVLChatVLM | ModelType::InternVLHfVLM => {
            Some(load_internvl_vlm(model_path)?)
        }
        ModelType::KimiVL | ModelType::KimiK25 => Some(load_kimi_vl_vlm(model_path)?),
        ModelType::KimiK3VLM => Some(load_kimi_k3_vlm(model_path)?),
        ModelType::LlmJpVLM => Some(load_llmjp_vl(model_path)?),
        ModelType::MageVLM => Some(load_mage_vl(model_path)?),
        ModelType::GotOcrVLM => Some(load_got_ocr_vlm(model_path)?),
        ModelType::LocateAnythingVLM => Some(load_locateanything_vlm(model_path)?),
        ModelType::SmolVLM => Some(load_smolvlm_vlm(model_path)?),
        ModelType::Idefics2 => Some(load_idefics2_vlm(model_path)?),
        ModelType::Lfm2VL => Some(load_lfm2_vl(model_path)?),
        ModelType::Lfm3VL => Some(load_lfm3_vl(model_path)?),
        ModelType::Lfm3Omni => Some(load_lfm3_omni(model_path)?),
        ModelType::Plamo2VLM => Some(load_plamo2_vl(model_path)?),
        _ => None,
    })
}

fn load_pair_from_dir<T, U, E, F>(path_str: &str, load: F) -> Result<T>
where
    F: FnOnce(String) -> std::result::Result<(T, U), E>,
    E: Display,
{
    let (model, _) = load(path_str.to_owned()).map_err(|e| anyhow::anyhow!("{}", e))?;
    Ok(model)
}

fn model_path_str(model_path: &Path) -> Result<&str> {
    model_path
        .to_str()
        .ok_or_else(|| anyhow::anyhow!("Model path contains invalid UTF-8: {:?}", model_path))
}

fn load_mistral3_text_directory_variant(path_str: &str) -> Result<LoadedModel> {
    Ok(LoadedModel::Ministral3(models::Ministral3Wrapper::new(
        load_pair_from_dir(path_str, models::Ministral3Model::load_from_text_config)?,
    )))
}

fn load_mistral3_mistral4_directory_variant(path_str: &str) -> Result<LoadedModel> {
    Ok(LoadedModel::Mistral4(load_pair_from_dir(
        path_str,
        models::Mistral4Model::load_from_text_config,
    )?))
}

fn load_mistral3_llama_directory_variant(path_str: &str) -> Result<LoadedModel> {
    Ok(LoadedModel::Llama(load_pair_from_dir(
        path_str,
        models::Llama3Model::load,
    )?))
}

/// The prefix a Mistral 3 wrapper checkpoint stores its decoder under. Nothing
/// strips it on the pre-loaded-weights route.
fn wrapper_language_prefix(weights: &WeightMap) -> &'static str {
    if weights.contains_key("language_model.model.embed_tokens.weight") {
        "language_model."
    } else {
        ""
    }
}

fn load_llama_family_from_weights(
    model_type: ModelType,
    model_path: &Path,
    config_str: &str,
    config: &serde_json::Value,
    weights: &mut WeightMap,
) -> Result<LoadedModel> {
    // This route holds the FP8 planes as raw bytes, and adapters may already be
    // fused into them, so the rewrite the directory route runs comes too late.
    if model_type == ModelType::Mistral3 && models::per_tensor_fp8_declared(config) {
        anyhow::bail!(
            "a per-tensor FP8 Mistral 3 checkpoint cannot be loaded with LoRA adapters; \
             use a float or MLX-quantized export of it"
        );
    }

    if model_type == ModelType::Mistral3 && is_ministral3_config(config) {
        let text_config = models::ministral3::wrapper_text_config(config)
            .map_err(|err| anyhow::anyhow!("{}", err))?;
        let args: models::ministral3::ModelArgs = serde_json::from_value(text_config)
            .map_err(|err| anyhow::anyhow!("Failed to parse text_config: {}", err))?;
        let prefix = wrapper_language_prefix(weights);
        let model = models::Ministral3Model::from_weights_with_prefix(weights, &args, prefix)
            .map_err(|err| anyhow::anyhow!("{}", err))?;
        return Ok(LoadedModel::Ministral3(models::Ministral3Wrapper::new(
            model,
        )));
    }

    if model_type == ModelType::Mistral3 && is_mistral4_config(config) {
        let text_config = models::mistral4::wrapper_text_config(config)
            .map_err(|err| anyhow::anyhow!("{}", err))?;
        let args: models::mistral4::Mistral4Config = serde_json::from_value(text_config)
            .map_err(|err| anyhow::anyhow!("Failed to parse text_config: {}", err))?;
        let prefix = wrapper_language_prefix(weights);
        let model = models::Mistral4Model::build_from_checkpoint(weights, &args, prefix)
            .map_err(|err| anyhow::anyhow!("{}", err))?;
        return Ok(LoadedModel::Mistral4(model));
    }

    let mut args: models::llama3::ModelArgs = parse_model_config(config_str)?;
    args.set_checkpoint_label(model_path);
    let model = models::Llama3Model::from_weights(weights, &args)
        .map_err(|err| anyhow::anyhow!("{}", err))?;
    Ok(LoadedModel::Llama(model))
}

/// Read generation defaults from generation_config.json.
///
/// Returns an empty default set when the file is missing, unreadable, or
/// malformed so legacy callers keep their built-in sampling defaults. A file
/// that exists but is refused (over [`MAX_CONFIG_JSON_BYTES`], or not a regular
/// file) is reported once.
pub fn read_generation_config_defaults(model_dir: &Path) -> GenerationConfigDefaults {
    // An empty path (image-only serving, #2825) would resolve to the process
    // working directory; there is no checkpoint there to read.
    if model_dir.as_os_str().is_empty() {
        return GenerationConfigDefaults::default();
    }
    let config_path = model_dir.join("generation_config.json");
    let Some(content) = read_sidecar(&config_path, MAX_CONFIG_JSON_BYTES) else {
        return GenerationConfigDefaults::default();
    };
    let Ok(config) = serde_json::from_str::<serde_json::Value>(&content) else {
        return GenerationConfigDefaults::default();
    };
    let mut defaults = parse_generation_config_defaults(&config);
    if vlm::read_sanitized_vlm_config(model_dir)
        .is_ok_and(|(_, cfg)| models::nemotron_parse_v35::config::is_prefix_decoder(&cfg))
    {
        defaults.repetition_penalty =
            parse_finite_f32_field(&config, "repetition_penalty").filter(|p| *p > 0.);
        defaults.max_new_tokens = config["max_new_tokens"]
            .as_u64()
            .and_then(|n| usize::try_from(n).ok());
        defaults.full_repetition_history = true;
        if config["do_sample"] == false {
            defaults.temperature = Some(0.);
        }
    }
    defaults
}

/// Read EOS token IDs from the checkpoint sidecars.
///
/// Returns the order-preserving, de-duplicated union of the ids declared by
/// `generation_config.json`, then tokenizer-owned metadata in
/// `tokenizer_config.json`, then `config.json` (#2384, matching
/// ml-explore/mlx-lm#1414 and Blaizzy/mlx-vlm#2112). A checkpoint whose
/// generation config lists only one of the model's stop ids therefore still
/// stops on the others. Each `eos_token_id` field can be either a single
/// integer or an array of integers. Tokenizer configs that declare only an
/// `eos_token` string are resolved through `added_tokens_decoder`, or through
/// the `added_tokens` of `tokenizer.json` when that table is absent or does
/// not list the token. The family's turn-end tokens from the shared stop table
/// (`mlxcel_model_spec::stop_tokens`, #4190) follow, resolved through the
/// tokenizer. Returns an empty vec if no source declares an id.
pub fn read_eos_token_ids(model_dir: &Path) -> Vec<i32> {
    let model_dir = resolve_model_dir(model_dir);
    let mut ids = read_generation_config_defaults(&model_dir).eos_token_ids;
    let mut seen: std::collections::HashSet<i32> = std::collections::HashSet::new();
    ids.retain(|id| seen.insert(*id));

    for (file_name, parser) in [
        (
            "tokenizer_config.json",
            parse_tokenizer_config_eos_token_ids as fn(&serde_json::Value) -> Vec<i32>,
        ),
        ("config.json", parse_eos_token_ids),
    ] {
        let Some(content) = read_sidecar(&model_dir.join(file_name), MAX_CONFIG_JSON_BYTES) else {
            continue;
        };
        let content = if file_name == "config.json" {
            sanitize_config_json(&content)
        } else {
            content
        };
        let Ok(config) = serde_json::from_str::<serde_json::Value>(&content) else {
            continue;
        };
        let mut declared = parser(&config);
        if declared.is_empty() && file_name == "tokenizer_config.json" {
            declared = tokenizer_json_eos_token_ids(&model_dir, &config);
        }
        for id in declared {
            if seen.insert(id) {
                ids.push(id);
            }
        }
    }

    // The family's chat turn-end tokens (#4190): a Gemma 3 or ChatML
    // checkpoint whose sidecars name only `<eos>` or `<|endoftext|>` still
    // stops at `<end_of_turn>` or `<|im_end|>`.
    stop_tokens::with_family_stop_ids(&model_dir, ids)
}

/// The EOS ids a model reports when its args declare `declared` (#2729): the
/// declared ids in order, then each id [`read_eos_token_ids`] resolves from the
/// checkpoint sidecars that is not already present. Loaders whose args miss
/// the sidecar ids (LLaVA's `text_config`, the tensor-parallel Llama runtime's
/// top-level `config.json`) then report the same set as the
/// `loading::special` loaders.
pub(crate) fn merged_eos_token_ids(declared: Vec<i32>, model_dir: &Path) -> Vec<i32> {
    let mut ids = declared;
    for id in read_eos_token_ids(model_dir) {
        if !ids.contains(&id) {
            ids.push(id);
        }
    }
    ids
}

/// Read the model's vocabulary size from `config.json`.
///
/// Consulted top-level first, then `text_config` (vision-language
/// checkpoints nest the language model there). The remote pipeline
/// coordinator uses it to validate the logits a stage returns before they
/// become model output (#2637). Returns `None` when `config.json` is missing
/// or declares no `vocab_size`; the coordinator then skips the vocab check
/// but still enforces rank and batch shape. The JSON is sanitized like every
/// other `config.json` reader (`Infinity`, `NaN`), so a checkpoint whose
/// config carries those tokens still gets the vocab check.
pub fn read_vocab_size(model_dir: &Path) -> Option<usize> {
    let model_dir = resolve_model_dir(model_dir);
    let content = std::fs::read_to_string(model_dir.join("config.json")).ok()?;
    let config: serde_json::Value = serde_json::from_str(&sanitize_config_json(&content)).ok()?;
    config
        .get("vocab_size")
        .or_else(|| config.get("text_config")?.get("vocab_size"))
        .and_then(serde_json::Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .filter(|v| *v > 0)
}

/// Read the language model's hidden size from `config.json`.
///
/// Consulted in `text_config` first (vision-language checkpoints nest the
/// language model there, and a top-level `hidden_size` may then describe
/// another tower), then the top level, like [`context_window_from_config`].
/// A pipeline stage bounds the hidden states it accepts from a peer with it.
/// Returns `None` when `config.json` is missing or declares no positive
/// `hidden_size`.
pub fn read_hidden_size(model_dir: &Path) -> Option<usize> {
    let model_dir = resolve_model_dir(model_dir);
    let content = std::fs::read_to_string(model_dir.join("config.json")).ok()?;
    let config: serde_json::Value = serde_json::from_str(&sanitize_config_json(&content)).ok()?;
    let positive = |obj: &serde_json::Value| {
        obj.get("hidden_size")
            .and_then(serde_json::Value::as_u64)
            .filter(|v| *v > 0)
    };
    config
        .get("text_config")
        .and_then(positive)
        .or_else(|| positive(&config))
        .and_then(|v| usize::try_from(v).ok())
}

/// Read the model's context window from `config.json`.
///
/// Mirrors llama.cpp's `n_ctx_train`: the value generation treats as the upper
/// bound when no explicit token budget is given (`-n -1` / `--n-predict -1`).
/// Vision-language checkpoints nest the language-model config under
/// `text_config`, so that object is consulted first, then the top level.
///
/// Returns `None` when `config.json` is missing/unreadable or exposes no
/// context length; callers fall back to
/// [`crate::cli::max_tokens::DEFAULT_CONTEXT_WINDOW_FALLBACK`].
pub fn read_model_context_window(model_dir: &Path) -> Option<usize> {
    // An empty path (image-only serving, #2825) would resolve to the process
    // working directory; there is no checkpoint there to read.
    if model_dir.as_os_str().is_empty() {
        return None;
    }
    let config_path = resolve_model_dir(model_dir).join("config.json");
    let content = std::fs::read_to_string(&config_path).ok()?;
    let config: serde_json::Value = parse_model_config(&content).ok()?;
    let declared = context_window_from_config(&config);
    if models::ace_music_loop::is_ace_music_lm(&resolve_model_dir(model_dir), &config) {
        // The loop's position table ends long before `max_position_embeddings`.
        let limit = models::ace_music_loop::CONTEXT_POSITIONS;
        return Some(declared.map_or(limit, |window| window.min(limit)));
    }
    declared
}

/// Pure extraction of the context window from a parsed `config.json` value.
///
/// Split out from [`read_model_context_window`] so the key precedence (and the
/// VLM `text_config` nesting) can be unit-tested without touching the
/// filesystem.
pub fn context_window_from_config(config: &serde_json::Value) -> Option<usize> {
    const KEYS: [&str; 3] = [
        "max_position_embeddings",
        "n_positions",
        "max_sequence_length",
    ];
    let decoder = crate::execution::config_fields::nested_text_config(config);
    for obj in decoder.into_iter().chain(std::iter::once(config)) {
        for key in KEYS {
            if let Some(value) = obj.get(key).and_then(serde_json::Value::as_u64)
                && value > 0
            {
                return usize::try_from(value).ok();
            }
        }
        // Lille 130M's only context key is `block_size`. The key name is too
        // generic to read for every family, so it is honored only when this
        // config declares the Lille model type.
        if is_lille_130m(obj)
            && let Some(value) = obj.get("block_size").and_then(serde_json::Value::as_u64)
            && value > 0
        {
            return usize::try_from(value).ok();
        }
    }
    None
}

/// Whether a config object declares the Lille 130M model type (either
/// spelling; detection lowercases `model_type` the same way).
fn is_lille_130m(config: &serde_json::Value) -> bool {
    config
        .get("model_type")
        .and_then(serde_json::Value::as_str)
        .is_some_and(|t| matches!(t.to_lowercase().as_str(), "lille-130m" | "lille_130m"))
}

/// Force CUDA graph capture off for model families whose captured decode
/// collapses on this hardware: Gemma 4 (issue #688).
///
/// DeepSeek-V2 (and DeepSeek-VL2, whose language tower is the same MLA
/// backbone) sat on this lever from #829 to #831, attributed to the same class
/// of hazard. That attribution was wrong: the collapse was the broken RMSNorm
/// overlay mlxcel carried at `overlays/cuda/mlx/backend/cuda/rms_norm.cu`, whose
/// two-stage reduction read past its shared scratch on the `kv_a_layernorm`
/// axis (`kv_lora_rank == 512` at bf16), making the applied normalizer depend
/// on residual shared memory at single-row decode. Deleting the overlay (#831)
/// made greedy decode on deepseek-v2-lite-4bit deterministically coherent AND
/// byte-identical with capture on versus off (12/12 runs each, two prompt
/// lengths), while the overlay build reproduced the recorded flakiness with
/// capture on (4/12 coherent) and full determinism with capture off. There is
/// no graph-capture hazard for DeepSeek-V2; the family runs with CUDA graphs.
/// Full analysis: docs/upstream/mlx-cuda-rmsnorm-small-axis-regression.md.
///
/// Gemma 4 stays: its norm axes (head_dim 256, hidden 2816/3840/5376 at bf16)
/// never select the overlay's broken dispatch geometry, so the #688 collapse
/// has a different, still-unidentified root cause.
///
/// mlxcel's Gemma 4 incremental (single-query, KV-cache) decode has a CUDA-graph
/// read-before-write hazard: greedy (temperature 0) decode is nondeterministic
/// run to run and collapses to `<pad>` after 1-3 tokens on CUDA, while Apple
/// mlx_lm decodes the same model and prompt coherently. Prefill and the first
/// token are correct; the collapse is in the incremental decode graph. The
/// hazard is not a single op: disabling the head_dim-256 `sdpa_vector` decode
/// kernel (`MLXCEL_SDPA_VECTOR_LARGE_D=0`), the maskless single-query attention
/// path (`MLXCEL_DISABLE_SINGLE_QUERY_MASKLESS=1`), or `mx.compile`
/// (`MLX_DISABLE_COMPILE=1`) each only lengthens the coherent prefix; only
/// turning off CUDA graph capture removes it entirely, restoring deterministic,
/// coherent, mlx_lm-matching decode. Gemma 3, Qwen 3.5 and other families do not
/// exhibit the collapse and keep graph capture on.
///
/// This writes `MLX_USE_CUDA_GRAPHS=0` before the first GPU eval so MLX's
/// process-wide `use_cuda_graphs()` static (read once, on the first graph-eligible
/// eval) picks it up. An explicit operator value (either direction) is respected.
/// Loads of unaffected families are untouched.
///
/// The sound home for this write is the main startup thread, upstream of any
/// worker spawn: the server path calls
/// [`maybe_disable_cuda_graphs_for_model_for_path`] from `start_server` before the
/// generation or pipeline worker is created (issue #688 M1/M2 hardening), and the
/// CLI `generate`/`run` path loads on the main thread. The per-load-site calls that
/// invoke this helper remain as idempotent defense-in-depth.
///
/// Invariant: this env-based lever assumes one model per process. The server is
/// single-model-per-process today (no in-process hot-swap in `start_server`), so a
/// non-hazard-family eval never latches `use_cuda_graphs = true` before a later
/// hazard-family (Gemma 4) load. If in-process model hot-swap is
/// ever added, a non-hazard-family model loaded first would make a subsequent
/// hazard-family `set_var` a silent no-op (the static is already latched) and this
/// approach would need revisiting.
fn maybe_disable_cuda_graphs_for_model(model_type: ModelType) {
    // Families whose CUDA-graph-captured decode collapses on this hardware and
    // must run with graph capture off. Gemma 4 (issue #688) only. DeepSeek-V2
    // and DeepSeek-VL2 were removed in #831: their collapse was the broken
    // RMSNorm overlay, not graph capture, and with the overlay deleted their
    // captured decode is deterministic and coherent. Other families (Gemma 3,
    // Qwen 3.5, etc.) are unaffected and keep capture on.
    let hazard = match model_type {
        ModelType::Gemma4 | ModelType::Gemma4VLM | ModelType::Gemma4Unified => {
            Some(("Gemma 4", "#688"))
        }
        _ => None,
    };
    let Some((family, issue)) = hazard else {
        return;
    };
    // Respect an explicit operator override (either direction).
    if std::env::var_os("MLX_USE_CUDA_GRAPHS").is_some() {
        return;
    }
    let capability = mlxcel_core::hardware::cuda_compute_capability();
    if cuda_graph_hazard_cleared_on(capability) {
        tracing::info!(
            "{family} detected on compute capability {}.{}: keeping CUDA graph capture \
             on; the decode collapse from issue {issue} does not reproduce there.",
            capability.map_or(0, |c| c.0),
            capability.map_or(0, |c| c.1)
        );
        return;
    }
    // SAFETY: set_var mutates the process-global environment and is unsound under
    // Rust 2024 only when another thread runs getenv/setenv concurrently. The
    // authoritative write is hoisted to the main startup thread, upstream of any
    // worker spawn and of the first GPU eval that latches MLX's `use_cuda_graphs`
    // static: `maybe_disable_cuda_graphs_for_model_for_path` runs in `start_server`
    // for every serve path (batched, legacy, tensor-parallel, XLA, in-process and
    // remote pipeline-parallel), and the CLI `generate`/`run` path loads on the main
    // thread. On the server path this per-load-site call runs inside the spawned
    // worker, but by then the main-thread write has already set `MLX_USE_CUDA_GRAPHS`,
    // so the `var_os` guard above returns early and no set_var executes off the main
    // thread. This write is therefore reached only on a main-thread load (CLI,
    // benches) or if a future entry bypasses the hoist. It mirrors the established
    // one-shot startup env writes `mlxcel_core::ensure_persistent_ptx_cache`,
    // `hardware::apply_metal_ops_per_buffer_default`, and
    // `TurboKvCacheArgs::apply_to_environment`, all written upstream of runtime
    // bring-up.
    unsafe { mlxcel_core::native_env::set_native_var("MLX_USE_CUDA_GRAPHS", "0") };
    mlxcel_core::native_env::log_effective_native_env();
    tracing::info!(
        "{family} detected: disabling CUDA graph capture (MLX_USE_CUDA_GRAPHS=0) to \
         avoid the decode-path graph hazard from issue {issue}. Set MLX_USE_CUDA_GRAPHS \
         explicitly to override."
    );
}

/// Whether the Gemma 4 CUDA-graph hazard (#688) is known not to apply on a
/// device of this compute capability, so capture can stay on.
///
/// Compute capability 10.x (B200 sm_100, B300 sm_103): on a B200 at the
/// commit that added this, greedy Gemma 4 31B NVFP4 output through
/// `mlxcel-server` was token-identical with capture on and off (8 prompts,
/// 200 tokens, first and repeated passes), and captured decode ran 63.2 against
/// 51.7 tok/s (79.4 against 61.7 with the tensor-core NVFP4 GEMV). The
/// collapse was observed on GB10 (12.1), which keeps capture off, as does every
/// other or unknown capability.
pub(crate) fn cuda_graph_hazard_cleared_on(capability: Option<(u32, u32)>) -> bool {
    matches!(capability, Some((10, _)))
}

/// Path-based entry to [`maybe_disable_cuda_graphs_for_model`] for the main-thread
/// hoist (issue #688 M1/M2 hardening).
///
/// Peeks the on-disk model type and, for a Gemma 4 checkpoint, performs the
/// `MLX_USE_CUDA_GRAPHS=0` write on the calling (main startup) thread, before any
/// generation or pipeline worker is spawned and before the first GPU eval. A
/// detection error (unreadable or absent `config.json`) is a no-op, which preserves
/// the baseline for non-model paths and defers to the per-load-site calls. Kept as a
/// thin wrapper so the Gemma-4 detection, operator-override guard, idempotency, and
/// logging all stay in the single [`maybe_disable_cuda_graphs_for_model`] helper.
pub(crate) fn maybe_disable_cuda_graphs_for_model_for_path(model_path: &Path) {
    if let Ok(model_type) = get_model_type(model_path) {
        maybe_disable_cuda_graphs_for_model(model_type);
    }
}

/// Load a model from a directory (or file — parent directory will be used)
///
/// The weights are resident when this returns, except modality towers, under
/// the default weight materialization policy (#1564, `materialize.rs`).
pub fn load_model(model_path: &Path) -> Result<(LoadedModel, MlxcelTokenizer)> {
    with_weight_materialization(|| load_model_unscoped(model_path))
}

fn load_model_unscoped(model_path: &Path) -> Result<(LoadedModel, MlxcelTokenizer)> {
    let model_path = resolve_model_dir(model_path);
    let model_path = model_path.as_path();
    let model_type = get_model_type(model_path)?;
    maybe_disable_cuda_graphs_for_model(model_type);

    // Whisper is an encoder-decoder ASR model, not a text generator. It is
    // wired into the speech-to-text audio endpoints at server startup rather
    // than the LanguageModel path, so fail clearly here instead of attempting
    // a text-model load.
    if model_type == ModelType::Whisper {
        anyhow::bail!(
            "Whisper is a speech-to-text model served through the /v1/audio/* \
             endpoints, not a text-generation model. The mlxcel-server populates \
             its speech-to-text slot from this checkpoint automatically."
        );
    }

    // Kokoro is a speech synthesizer with no text-generation path; the server
    // wires it to `/v1/audio/speech` at startup.
    if model_type == ModelType::Kokoro {
        anyhow::bail!(
            "Kokoro is a text-to-speech model served through /v1/audio/speech, not a \
             text-generation model. The mlxcel-server populates its text-to-speech slot from \
             this checkpoint automatically."
        );
    }

    // Embedding checkpoints have no `lm_head` and no causal decode path; they
    // are served by the embedding worker (`/v1/embeddings`, `mlxcel embed`),
    // so fail here with the route instead of a missing-tensor symptom.
    if crate::model_metadata::is_embedding_model_type(model_type) {
        anyhow::bail!(
            "{} is an embedding model served through /v1/embeddings (and `mlxcel embed`), \
             not a text-generation model. Start mlxcel-server with -m <this checkpoint> or \
             --embedding-model <path> to serve it; chat generation is not available from it.",
            model_type.display_name()
        );
    }

    // Reranker checkpoints have a relevance head instead of an `lm_head` and
    // score a query/document pair rather than decoding, so they are served by
    // the rerank worker (`/v1/rerank`, `mlxcel rerank`).
    if crate::model_metadata::is_reranker_model_type(model_type) {
        anyhow::bail!(
            "{} is a reranker served through /v1/rerank (and `mlxcel rerank`), not a \
             text-generation model. Start mlxcel-server with -m <this checkpoint> or \
             --reranker-model <path> to serve it; chat generation is not available from it.",
            model_type.display_name()
        );
    }

    let path_str = model_path_str(model_path)?;

    let policy = if model_type == ModelType::Mistral3 {
        let config_path = model_path.join("config.json");
        let config_str = std::fs::read_to_string(&config_path)?;
        let config: serde_json::Value = parse_model_config(&config_str)?;
        (model_load_policy(model_type, Some(&config))?, Some(config))
    } else {
        (model_load_policy(model_type, None)?, None)
    };

    let model = match policy {
        (
            ModelLoadPolicy {
                directory_route: DirectoryLoadRoute::Mistral3TextWrapper,
                ..
            },
            Some(_),
        ) => load_mistral3_text_directory_variant(path_str)?,
        (
            ModelLoadPolicy {
                directory_route: DirectoryLoadRoute::Mistral3Mistral4Wrapper,
                ..
            },
            Some(_),
        ) => load_mistral3_mistral4_directory_variant(path_str)?,
        (
            ModelLoadPolicy {
                directory_route: DirectoryLoadRoute::Mistral3LlamaFallback,
                ..
            },
            Some(_),
        ) => load_mistral3_llama_directory_variant(path_str)?,
        (
            ModelLoadPolicy {
                directory_route: DirectoryLoadRoute::Vlm,
                ..
            },
            _,
        ) => try_load_vlm_model_from_dir(model_type, model_path)?.ok_or_else(|| {
            anyhow::anyhow!("Missing directory loader for model type: {:?}", model_type)
        })?,
        (
            ModelLoadPolicy {
                directory_route: DirectoryLoadRoute::Nonstandard,
                ..
            },
            _,
        ) => try_load_nonstandard_model_from_dir(model_type, model_path, path_str)?.ok_or_else(
            || anyhow::anyhow!("Missing directory loader for model type: {:?}", model_type),
        )?,
        (
            ModelLoadPolicy {
                directory_route: DirectoryLoadRoute::ConfigBacked,
                ..
            },
            _,
        ) => try_load_config_backed_model_from_dir(model_type, path_str)?.ok_or_else(|| {
            anyhow::anyhow!("Missing directory loader for model type: {:?}", model_type)
        })?,
        (
            ModelLoadPolicy {
                directory_route:
                    DirectoryLoadRoute::Mistral3TextWrapper
                    | DirectoryLoadRoute::Mistral3Mistral4Wrapper
                    | DirectoryLoadRoute::Mistral3LlamaFallback,
                ..
            },
            None,
        ) => {
            unreachable!("Mistral3 routes require config context")
        }
    };

    let tokenizer = tokenizer::load_tokenizer(model_path)?;
    Ok((model, tokenizer))
}

pub fn load_model_with_tensor_parallel(
    model_path: &Path,
    adapter_path: Option<&Path>,
    shard_config: &ShardConfig,
) -> Result<(LoadedModel, MlxcelTokenizer)> {
    if shard_config.tp_size == 1 {
        return match adapter_path {
            Some(adapter) => load_model_with_adapter(model_path, adapter),
            None => load_model(model_path),
        };
    }

    // The sharded runtimes stay outside the weight materialization scope
    // (#1564) and keep first-use materialization: each rank holds a slice of
    // every checkpoint tensor, and materializing the unsliced sources at load
    // has not been measured on a multi-GPU host.
    let model_path = resolve_model_dir(model_path);
    let model_path = model_path.as_path();
    let support = validate_supported_runtime(model_path, shard_config.clone(), adapter_path)?;
    maybe_disable_cuda_graphs_for_model(support.summary.model_type);
    let model = match support.summary.model_type {
        ModelType::Llama | ModelType::Qwen2 => LoadedModel::TensorParallelLlama(
            TensorParallelLlamaModel::from_model_dir(model_path, shard_config.clone())?,
        ),
        ModelType::Qwen3 => LoadedModel::TensorParallelQwen3(
            TensorParallelQwen3Model::from_model_dir(model_path, shard_config.clone())?,
        ),
        ModelType::Qwen3Moe => LoadedModel::TensorParallelQwen3Moe(
            TensorParallelQwen3MoeModel::from_model_dir(model_path, shard_config.clone())?,
        ),
        ModelType::Qwen35 | ModelType::Qwen35VLM => LoadedModel::TensorParallelQwen35(
            TensorParallelQwen35Model::from_model_dir(model_path, shard_config.clone())?,
        ),
        ModelType::Gemma3 => LoadedModel::TensorParallelGemma3(
            TensorParallelGemma3Model::from_model_dir(model_path, shard_config.clone())?,
        ),
        ModelType::Gemma4 | ModelType::Gemma4VLM => LoadedModel::TensorParallelGemma4(
            TensorParallelGemma4Model::from_model_dir(model_path, shard_config.clone())?,
        ),
        ModelType::Ernie45 => LoadedModel::TensorParallelErnie45(
            TensorParallelErnie45Model::from_model_dir(model_path, shard_config.clone())?,
        ),
        ModelType::HunyuanV1Dense => LoadedModel::TensorParallelHunyuanV1Dense(
            TensorParallelHunyuanV1DenseModel::from_model_dir(model_path, shard_config.clone())?,
        ),
        other => anyhow::bail!(
            "tensor-parallel runtime does not support model type: {:?}",
            other
        ),
    };

    let tokenizer = tokenizer::load_tokenizer(model_path)?;
    Ok((model, tokenizer))
}

/// Load a model with LoRA adapter weights fused in
///
/// This loads the base model weights, fuses them with LoRA adapter weights,
/// then constructs the model from the fused weights.
pub fn load_model_with_adapter(
    model_path: &Path,
    adapter_path: &Path,
) -> Result<(LoadedModel, MlxcelTokenizer)> {
    with_weight_materialization(|| load_model_with_adapter_unscoped(model_path, adapter_path))
}

fn load_model_with_adapter_unscoped(
    model_path: &Path,
    adapter_path: &Path,
) -> Result<(LoadedModel, MlxcelTokenizer)> {
    let model_path = resolve_model_dir(model_path);
    let model_path = model_path.as_path();
    // Disable CUDA graphs for Gemma 4 before any weight realisation (issue #688).
    maybe_disable_cuda_graphs_for_model(get_model_type(model_path)?);
    reject_adapter_unsupported_family(model_path)?;
    lora::reject_tied_output_head_adapter(model_path, adapter_path)?;
    // Load base weights
    let base_weights = mlxcel_core::weights::load_weights_from_dir(model_path)
        .map_err(|e| anyhow::anyhow!("{}", e))?;

    // Fuse with adapter weights
    let mut fused_weights = lora::apply_lora_adapters(&base_weights, adapter_path)?;
    // The fused map holds its own handles. This one would keep every per-expert
    // source alive while a family sanitizer stacks and evaluates them (#4211).
    drop(base_weights);

    // Build model from fused weights
    let model = load_model_from_weights(model_path, &mut fused_weights)?;

    let tokenizer = tokenizer::load_tokenizer(model_path)?;
    Ok((model, tokenizer))
}

/// Load a model with a b10621 multi-adapter LoRA specification fused in
/// (issue #1439).
///
/// Adapters fuse one after another in specification order (`--lora` entries
/// first, then `--lora-scaled` entries, each list in its written order); the
/// deltas add, so the result is order-independent, but a failure names the
/// adapter that caused it deterministically. A spec with `apply == false`
/// (`--lora-init-without-apply`) is validated by loading its configuration
/// and skipped at fusion, which is b10621's scale-0.0 initial state.
pub fn load_model_with_adapter_specs(
    model_path: &Path,
    specs: &[lora::LoraAdapterSpec],
    runtime: Option<&lora::RuntimeLoraSet>,
) -> Result<(LoadedModel, MlxcelTokenizer)> {
    with_weight_materialization(|| {
        load_model_with_adapter_specs_unscoped(model_path, specs, runtime)
    })
}

fn load_model_with_adapter_specs_unscoped(
    model_path: &Path,
    specs: &[lora::LoraAdapterSpec],
    runtime: Option<&lora::RuntimeLoraSet>,
) -> Result<(LoadedModel, MlxcelTokenizer)> {
    let model_path = resolve_model_dir(model_path);
    let model_path = model_path.as_path();
    maybe_disable_cuda_graphs_for_model(get_model_type(model_path)?);
    reject_adapter_unsupported_family(model_path)?;
    let runtime_paths = runtime.into_iter().flat_map(|set| {
        set.adapters
            .iter()
            .map(|adapter| adapter.spec.path.as_path())
    });
    for adapter_path in specs
        .iter()
        .map(|spec| spec.path.as_path())
        .chain(runtime_paths)
    {
        lora::reject_tied_output_head_adapter(model_path, adapter_path)?;
    }
    let mut weights = mlxcel_core::weights::load_weights_from_dir(model_path)
        .map_err(|e| anyhow::anyhow!("{}", e))?;
    if let Some(set) = runtime {
        let model = load_runtime_adapted_model(model_path, &mut weights, set)?;
        let tokenizer = tokenizer::load_tokenizer(model_path)?;
        return Ok((model, tokenizer));
    }
    for spec in specs {
        if !spec.apply {
            // Validate without applying: the configuration must parse so a
            // broken adapter still fails at startup, matching the "load"
            // half of upstream's --lora-init-without-apply.
            let _ = lora::AdapterConfig::load(&spec.path).map_err(|e| {
                anyhow::anyhow!("LoRA adapter {} failed to load: {e}", spec.path.display())
            })?;
            continue;
        }
        // Not re-wrapped with the adapter path: every failure inside
        // `apply_lora_adapters_scaled` already names the directory it came
        // from, so a wrapper here only printed it twice.
        weights = lora::apply_lora_adapters_scaled(&weights, &spec.path, spec.scale)?;
    }
    let model = load_model_from_weights(model_path, &mut weights)?;
    let tokenizer = tokenizer::load_tokenizer(model_path)?;
    Ok((model, tokenizer))
}

/// Build the model with the unfused runtime adapters in `set` attached (#1439).
///
/// The per-layer terms are staged for the construction below to claim; the
/// base weights stay untouched, so scale zero serves the base model
/// byte-identically and the serving layer can change scales afterwards. The
/// staging slot is drained whether or not construction succeeds, so a failed
/// load cannot leak terms into the next one on this thread, and a term no
/// constructor claimed fails the load with every such layer named (#1577).
///
/// Used by: [`load_model_with_adapter_specs`]
fn load_runtime_adapted_model(
    model_path: &Path,
    weights: &mut WeightMap,
    set: &lora::RuntimeLoraSet,
) -> Result<LoadedModel> {
    lora::stage_runtime_adapters(weights, set)?;
    let model = load_model_from_weights(model_path, weights);
    let unclaimed = lora::finish_runtime_staging();
    let model = model?;
    lora::ensure_runtime_terms_claimed(&unclaimed)?;
    Ok(model)
}

/// Refuse an adapter for a family that cannot take one, before any fusion runs.
///
/// The same verdict is taken again inside [`load_model_from_weights`], which is
/// where it has always lived, but that runs *after* fusion. The ordering was
/// harmless while fusion skipped whatever it could not apply. Now that an
/// unmapped adapter tensor fails the load (#1328), a family that refuses
/// adapters outright would answer with a line per adapter tensor instead of the
/// one sentence that explains the situation, and the operator would never see
/// it. Checking here also means the base weights are never read for a load that
/// cannot succeed.
///
/// Used by: [`load_model_with_adapter`], [`load_model_with_adapter_specs`]
fn reject_adapter_unsupported_family(model_path: &Path) -> Result<()> {
    let model_type = get_model_type(model_path)?;
    let config_path = model_path.join("config.json");
    let config_str = sanitize_config_json(&std::fs::read_to_string(&config_path)?);
    let config_value: serde_json::Value = parse_model_config(&config_str)?;
    let policy = model_load_policy(model_type, Some(&config_value))?;
    if let Some(message) = policy.capabilities.adapter_unsupported_message {
        return Err(anyhow::anyhow!(message));
    }
    Ok(())
}

/// Build a model from pre-loaded weights (used by adapter loading)
fn load_model_from_weights(model_path: &Path, weights: &mut WeightMap) -> Result<LoadedModel> {
    let model_type = get_model_type(model_path)?;
    maybe_disable_cuda_graphs_for_model(model_type);
    let config_path = model_path.join("config.json");
    let config_str = std::fs::read_to_string(&config_path)?;
    let config_str = sanitize_config_json(&config_str);

    // Sanitize tied embeddings: copy embed_tokens → lm_head if needed
    let config_value: serde_json::Value = parse_model_config(&config_str)?;
    models::sanitize_tied_embeddings(weights, &config_value);

    let policy = model_load_policy(model_type, Some(&config_value))?;

    if let Some(message) = policy.capabilities.adapter_unsupported_message {
        return Err(anyhow::anyhow!(message));
    }

    let weight_route = policy
        .weight_route
        .ok_or_else(|| anyhow::anyhow!("Missing adapter weight route for {:?}", model_type))?;

    let mut model = match weight_route {
        WeightLoadRoute::LlamaFamily => load_llama_family_from_weights(
            model_type,
            model_path,
            &config_str,
            &config_value,
            weights,
        )?,
        WeightLoadRoute::Special => {
            try_load_special_model_from_weights(model_type, model_path, &config_str, weights)?
                .ok_or_else(|| {
                    anyhow::anyhow!("Missing weight loader for model type: {:?}", model_type)
                })?
        }
        WeightLoadRoute::ConfigBacked => {
            try_load_config_backed_model_from_weights(model_type, &config_str, weights)?
                .ok_or_else(|| {
                    anyhow::anyhow!("Missing weight loader for model type: {:?}", model_type)
                })?
        }
    };

    // The weight route sees no directory, so MIR is recognized here as
    // `DeepSeekV4Model::load` does on the directory route.
    if let LoadedModel::DeepSeekV4(model) = &mut model
        && models::mir::is_mir_checkpoint(model_path)
    {
        model.enable_mir().map_err(anyhow::Error::msg)?;
    }

    Ok(model)
}

#[cfg(test)]
#[path = "generation_config_tests.rs"]
mod generation_config_tests;

#[cfg(test)]
#[path = "tests.rs"]
mod tests;

#[cfg(test)]
#[path = "adapter_load_tests.rs"]
mod adapter_load_tests;

#[cfg(test)]
#[path = "adapter_embedding_tests.rs"]
mod adapter_embedding_tests;
