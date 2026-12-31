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

//! Nemotron-Labs-Diffusion (`model_type: nemotron_labs_diffusion`).
//!
//! `nvidia/Nemotron-Labs-Diffusion-3B` (and the 8B / 14B siblings) is a
//! text-only language model trained for both autoregressive and
//! block-diffusion decoding. Its encoder is a Ministral 3 decoder stack (GQA,
//! SwiGLU, YaRN RoPE, the Llama 4 per-position attention scale) stored under
//! `encoder.*`, with an untied `diffusion_head` as the vocabulary projection
//! and a `mask_token_id` for the diffusion canvas. The reference is mlx-vlm's
//! `models/nemotron_labs_diffusion`.
//!
//! All three of the reference's decode modes are ported:
//!
//! - **Autoregressive** (the checkpoint's `default_generation_mode: "ar"`,
//!   and the default here). The model is a causal Ministral 3 decoder, so the
//!   weights load into [`Ministral3Model`] (`encoder.` -> `model.`,
//!   `diffusion_head.` -> `lm_head.`) and the ordinary engine, batch scheduler
//!   and server drive it through [`Ministral3Wrapper`].
//! - **Block diffusion** (block length 32), mlx-vlm's `generate_blocks`. Each
//!   block starts with the autoregressive next token followed by mask
//!   tokens; every denoising step attends bidirectionally over the frozen
//!   prefix plus the block and reveals the masked positions its sampler
//!   keeps ([`sampler`]: `native`, `fixed`, `confidence_threshold_ref`,
//!   `confidence_threshold_bound`, `cumulative_error`), optionally mixing in
//!   causal hidden states (`ar_weight`). See [`generate`].
//! - **Self-speculative** (`linear_speculative`), mlx-vlm's
//!   `linear_spec_generate`: a bidirectional forward with the checkpoint's
//!   `linear_spec_lora` adapter drafts a window and a causal forward
//!   verifies it. See [`linear_spec`].
//!
//! The model-owned loops share the block forwards in [`forward`].

pub mod forward;
pub mod generate;
pub mod linear_spec;
pub mod lora;
pub mod mode_request;
pub mod options;
pub mod sampler;
mod sampling;

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use mlxcel_core::layers::KVCache;
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use serde::{Deserialize, Deserializer};
use serde_json::Value;

use crate::models::ministral3::{self, Ministral3Model, Ministral3Wrapper};

pub use forward::NldAttention;
#[cfg(test)]
pub(crate) use forward::eager_attention;
pub use generate::NldDiffusionSettings;
pub use lora::NldDraftLora;
pub use mode_request::{
    GenerationModeFamily, MODE_REFUSAL_ADVICE, NldModeRequest, refuse_sampled_mir_mode,
    validate_mode_request,
};
pub use options::{
    NldFinishReason, NldGenerateOptions, NldGenerationMode, NldGenerationStats, NldSpecRound,
    NldStepTrace,
};
pub use sampler::{NldSampler, RevealRule};

/// Prefill chunk for the block-diffusion engine's eager attention. The
/// reference runs the prompt in one pass; chunking bounds the `[heads, chunk,
/// keys]` f32 score tensor. The arithmetic per row is the same, though a
/// row's rounding can differ with the matmul shapes. The fast attention
/// path prefills in [`FAST_PREFILL_CHUNK`] chunks.
pub(crate) const PREFILL_CHUNK: usize = 512;

/// Prefill chunk for the fast attention path. Attention runs through MLX's
/// native causal SDPA, so the score tensor is not the limit; the MLP
/// activations scale with the chunk, and a single pass over a prompt as long
/// as the context would not be bounded. Prompts up to this length (every
/// parity-test prompt) still prefill in one pass, as the reference does.
pub(crate) const FAST_PREFILL_CHUNK: usize = 2048;

/// Diffusion-specific fields of `config.json`, on top of the Ministral 3
/// decoder fields. Defaults are mlx-vlm's `ModelConfig` defaults.
#[derive(Debug, Clone, Deserialize)]
pub struct NldConfig {
    pub vocab_size: usize,
    #[serde(default = "default_mask_token_id")]
    pub mask_token_id: i64,
    #[serde(default)]
    pub eos_token_id: Option<Value>,
    #[serde(default = "default_generation_mode")]
    pub default_generation_mode: String,
    #[serde(default = "default_diffusion_steps")]
    pub default_diffusion_steps: usize,
    /// `None` when the key is absent, `Some(None)` when it is `null`.
    #[serde(default, deserialize_with = "present")]
    pub default_diffusion_threshold: Option<Option<f32>>,
    #[serde(default = "default_diffusion_sampler")]
    pub default_diffusion_sampler: String,
    /// `None` when the key is absent, `Some(None)` when it is `null`.
    #[serde(default, deserialize_with = "present")]
    pub default_diffusion_min_threshold: Option<Option<f32>>,
    #[serde(default)]
    pub default_diffusion_sampling_scaling_factor: Option<f32>,
    #[serde(default = "default_dlm_paradigm")]
    pub dlm_paradigm: String,
}

/// Deserialize a key that is present, keeping an explicit `null` apart from
/// an absent key (which `#[serde(default)]` leaves as the outer `None`).
fn present<'de, D, T>(deserializer: D) -> Result<Option<Option<T>>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(deserializer).map(Some)
}

fn default_diffusion_sampler() -> String {
    "native".to_string()
}

fn default_mask_token_id() -> i64 {
    100
}

fn default_generation_mode() -> String {
    "ar".to_string()
}

fn default_diffusion_steps() -> usize {
    32
}

fn default_dlm_paradigm() -> String {
    "bidirectional".to_string()
}

/// mlx-vlm's `ModelConfig.eos_token_id` default.
const DEFAULT_EOS_TOKEN_ID: i32 = 11;

impl NldConfig {
    /// `eos_token_id` as a list (an int, a list of ints, or the default 11).
    pub fn eos_token_ids(&self) -> Vec<i32> {
        match &self.eos_token_id {
            Some(Value::Number(n)) => n.as_i64().map(|v| vec![v as i32]).unwrap_or_default(),
            Some(Value::Array(items)) => items
                .iter()
                .filter_map(Value::as_i64)
                .map(|v| v as i32)
                .collect(),
            _ => vec![DEFAULT_EOS_TOKEN_ID],
        }
    }

    /// The confidence threshold a generation without its own uses: the
    /// config value, 0.9 when the key is absent (the reference dataclass
    /// default), and 0.95 when it is `null` (`mlx_vlm.generate` then passes
    /// no threshold and `generate_blocks` uses its own default).
    pub fn diffusion_threshold(&self) -> f32 {
        match self.default_diffusion_threshold {
            None => options::DEFAULT_THRESHOLD,
            Some(None) => options::NULL_CONFIG_THRESHOLD,
            Some(Some(value)) => value,
        }
    }

    /// The `confidence_threshold_bound` lower bound a generation without its
    /// own uses: the config value, 0.45 when the key is absent, and 0.5 when
    /// it is `null` (`generate_blocks`' fallback).
    pub fn diffusion_min_threshold(&self) -> f32 {
        match self.default_diffusion_min_threshold {
            None => options::DEFAULT_MIN_THRESHOLD,
            Some(None) => options::NULL_CONFIG_MIN_THRESHOLD,
            Some(Some(value)) => value,
        }
    }
}

/// Turn a Nemotron-Labs-Diffusion `config.json` into the Ministral 3 config
/// the decoder stack loads from, plus the diffusion fields.
///
/// - `rope_parameters` falls back to `rope_scaling`, then to a default rope at
///   the top-level `rope_theta` (mlx-vlm `ModelConfig.__post_init__`); its
///   `rope_theta` defaults to the top-level one.
/// - Only `default` and `yarn` ropes are accepted, the two Ministral 3
///   implements.
/// - The reference applies the Llama 4 attention scale only when both
///   `llama_4_scaling_beta` and `original_max_position_embeddings` are set.
///   Otherwise the scale is 1, which is a zero beta here; a missing
///   `original_max_position_embeddings` takes mlx-lm's YaRN default of 4096.
/// - Every layer is full attention: the reference ignores `sliding_window`
///   and `layer_types`, so both are dropped.
/// - `attention_bias` and `mlp_bias` must be false (every published
///   checkpoint): the reference supports projection biases, the Ministral 3
///   decoder does not load them.
pub fn normalize_config(raw: &Value) -> Result<(ministral3::ModelArgs, NldConfig), String> {
    let mut cfg = raw.clone();
    let obj = cfg
        .as_object_mut()
        .ok_or("Nemotron-Labs-Diffusion config.json is not a JSON object")?;
    for key in ["attention_bias", "mlp_bias"] {
        if obj.get(key).and_then(Value::as_bool) == Some(true) {
            return Err(format!(
                "Nemotron-Labs-Diffusion: {key} = true is not supported (the Ministral 3 decoder has no projection biases)"
            ));
        }
    }
    let rope_theta = obj
        .get("rope_theta")
        .and_then(Value::as_f64)
        .unwrap_or(1_000_000.0);
    let mut rope = obj
        .get("rope_parameters")
        .filter(|v| v.is_object())
        .or_else(|| obj.get("rope_scaling").filter(|v| v.is_object()))
        .cloned()
        .unwrap_or_else(|| serde_json::json!({}));
    let rope_obj = rope.as_object_mut().expect("rope parameters are an object");
    rope_obj
        .entry("rope_type")
        .or_insert_with(|| Value::from("default"));
    rope_obj
        .entry("rope_theta")
        .or_insert_with(|| Value::from(rope_theta));
    let rope_type = rope_obj
        .get("type")
        .or_else(|| rope_obj.get("rope_type"))
        .and_then(Value::as_str)
        .unwrap_or("default")
        .to_string();
    if rope_type != "default" && rope_type != "yarn" {
        return Err(format!(
            "Nemotron-Labs-Diffusion: unsupported rope_type {rope_type:?} (expected \"default\" or \"yarn\")"
        ));
    }
    let has_beta = rope_obj
        .get("llama_4_scaling_beta")
        .is_some_and(|v| !v.is_null());
    let has_original_max = rope_obj
        .get("original_max_position_embeddings")
        .is_some_and(|v| !v.is_null());
    if !has_original_max {
        rope_obj.insert(
            "original_max_position_embeddings".to_string(),
            Value::from(4096),
        );
    }
    if !(has_beta && has_original_max) {
        rope_obj.insert("llama_4_scaling_beta".to_string(), Value::from(0.0));
    }
    obj.insert("rope_parameters".to_string(), rope);
    obj.remove("sliding_window");
    obj.remove("layer_types");
    obj.entry("tie_word_embeddings")
        .or_insert(Value::Bool(false));

    let args: ministral3::ModelArgs = serde_json::from_value(cfg.clone()).map_err(|e| {
        format!("Nemotron-Labs-Diffusion: failed to parse config.json as a Ministral 3 config: {e}")
    })?;
    let nld: NldConfig = serde_json::from_value(cfg)
        .map_err(|e| format!("Nemotron-Labs-Diffusion: failed to parse config.json: {e}"))?;
    if nld.dlm_paradigm != "bidirectional" && nld.dlm_paradigm != "autoregressive" {
        return Err(format!(
            "Nemotron-Labs-Diffusion: unsupported dlm_paradigm {:?}",
            nld.dlm_paradigm
        ));
    }
    if nld.mask_token_id < 0 || nld.mask_token_id >= nld.vocab_size as i64 {
        return Err(format!(
            "Nemotron-Labs-Diffusion: mask_token_id {} is out of range for vocab_size {}",
            nld.mask_token_id, nld.vocab_size
        ));
    }
    NldGenerationMode::parse(&nld.default_generation_mode)?;
    Ok((args, nld))
}

/// The `default_generation_mode` of the Nemotron-Labs-Diffusion checkpoint in
/// `model_dir`, read from `config.json` the way [`NemotronLabsDiffusionModel::load`]
/// reads it, without loading weights.
///
/// Used by: the CLI's pre-load mode validation and the server's startup
/// validation and queue-admission choice.
pub fn checkpoint_default_generation_mode(model_dir: &Path) -> Result<NldGenerationMode, String> {
    let config = std::fs::read_to_string(model_dir.join("config.json"))
        .map_err(|e| format!("Failed to read config.json: {e}"))?;
    let config = crate::models::sanitize_config_json(&config);
    let raw: Value =
        serde_json::from_str(&config).map_err(|e| format!("Failed to parse config.json: {e}"))?;
    let (_, nld) = normalize_config(&raw)?;
    NldGenerationMode::parse(&nld.default_generation_mode)
}

/// Rename checkpoint keys to the Ministral 3 layout.
///
/// The NVIDIA checkpoint stores the decoder as `encoder.*` and the head as
/// `diffusion_head.weight`; an mlx-vlm export stores them as
/// `language_model.model.*` and `language_model.diffusion_head.*`. Both map
/// to `model.*` and `lm_head.*`.
pub fn sanitize_weight_keys(weights: WeightMap) -> WeightMap {
    weights
        .into_iter()
        .map(|(key, value)| {
            let key = key.strip_prefix("language_model.").unwrap_or(&key);
            let key = if let Some(rest) = key.strip_prefix("encoder.") {
                format!("model.{rest}")
            } else if let Some(rest) = key.strip_prefix("diffusion_head.") {
                format!("lm_head.{rest}")
            } else {
                key.to_string()
            };
            (key, value)
        })
        .collect()
}

/// A loaded Nemotron-Labs-Diffusion model.
pub struct NemotronLabsDiffusionModel {
    ar: Ministral3Wrapper,
    pub(crate) mask_token_id: i32,
    pub(crate) vocab_size: i32,
    pub(crate) eos_token_ids: Vec<i32>,
    pub(crate) default_mode: NldGenerationMode,
    pub(crate) default_steps: usize,
    pub(crate) default_threshold: f32,
    /// `default_diffusion_sampler`, validated when a diffusion generation
    /// starts so a bad value does not stop autoregressive use.
    pub(crate) default_sampler: String,
    pub(crate) default_min_threshold: f32,
    pub(crate) default_scaling_factor: Option<f32>,
    /// The checkpoint directory, for the lazily loaded draft LoRA.
    model_dir: Option<PathBuf>,
    /// The self-speculative draft LoRA, loaded on first use.
    draft_lora: OnceLock<Result<NldDraftLora, String>>,
}

impl NemotronLabsDiffusionModel {
    /// Load from a checkpoint directory.
    pub fn load<P: AsRef<Path>>(model_dir: P) -> Result<Self, String> {
        let model_dir = model_dir.as_ref();
        let config_str = std::fs::read_to_string(model_dir.join("config.json"))
            .map_err(|e| format!("Failed to read config.json: {e}"))?;
        let config_str = crate::models::sanitize_config_json(&config_str);
        let raw: Value = serde_json::from_str(&config_str)
            .map_err(|e| format!("Failed to parse config.json: {e}"))?;
        let (args, nld) = normalize_config(&raw)?;
        let weights = sanitize_weight_keys(crate::models::load_text_weights(model_dir, None)?);
        let mut model = Self::from_weights(&weights, &args, &nld)?;
        model.model_dir = Some(model_dir.to_path_buf());
        Ok(model)
    }

    /// Build from Ministral 3 keyed weights (see [`sanitize_weight_keys`]).
    pub fn from_weights(
        weights: &WeightMap,
        args: &ministral3::ModelArgs,
        nld: &NldConfig,
    ) -> Result<Self, String> {
        let model = Ministral3Model::from_weights(weights, args)?;
        let eos_token_ids = nld.eos_token_ids();
        Ok(Self {
            ar: Ministral3Wrapper::new(model).with_eos_token_ids(eos_token_ids.clone()),
            mask_token_id: nld.mask_token_id as i32,
            vocab_size: nld.vocab_size as i32,
            eos_token_ids,
            default_mode: NldGenerationMode::parse(&nld.default_generation_mode)?,
            default_steps: nld.default_diffusion_steps,
            default_threshold: nld.diffusion_threshold(),
            default_sampler: nld.default_diffusion_sampler.clone(),
            default_min_threshold: nld.diffusion_min_threshold(),
            default_scaling_factor: nld.default_diffusion_sampling_scaling_factor,
            model_dir: None,
            draft_lora: OnceLock::new(),
        })
    }

    /// The self-speculative draft LoRA, loaded from the checkpoint's
    /// `linear_spec_lora/` on first use. The reference drafts without the
    /// LoRA when the adapter is missing; this is an error instead.
    pub(crate) fn draft_lora(&self) -> Result<&NldDraftLora, String> {
        self.draft_lora
            .get_or_init(|| {
                let dir = self.model_dir.as_deref().ok_or_else(|| {
                    format!(
                        "Nemotron-Labs-Diffusion self-speculative decoding needs the draft LoRA \
                         ({}/{}), but the model was not loaded from a checkpoint directory",
                        lora::ADAPTER_DIR,
                        lora::ADAPTER_FILE
                    )
                })?;
                let layouts = self
                    .decoder()
                    .layers
                    .iter()
                    .map(|layer| lora::o_proj_layout(&layer.self_attn.o_proj))
                    .collect::<Result<Vec<_>, _>>()?;
                NldDraftLora::load(dir, &layouts)
            })
            .as_ref()
            .map_err(Clone::clone)
    }

    /// Install a draft LoRA built in a test.
    #[cfg(test)]
    pub(crate) fn set_draft_lora(&self, lora: NldDraftLora) {
        assert!(
            self.draft_lora.set(Ok(lora)).is_ok(),
            "draft LoRA already set"
        );
    }

    /// The autoregressive model the engine, scheduler and server drive.
    pub fn language_model(&self) -> &Ministral3Wrapper {
        &self.ar
    }

    /// The checkpoint's `default_generation_mode`.
    pub fn default_generation_mode(&self) -> NldGenerationMode {
        self.default_mode
    }

    /// The checkpoint's `eos_token_id` set.
    pub fn eos_token_ids(&self) -> &[i32] {
        &self.eos_token_ids
    }

    pub(super) fn decoder(&self) -> &Ministral3Model {
        self.ar.model()
    }

    /// One fresh dense KV cache per layer for the block-diffusion engine.
    pub(crate) fn make_diffusion_caches(&self) -> Vec<KVCache> {
        (0..self.decoder().layers.len())
            .map(|_| KVCache::new())
            .collect()
    }

    /// Vocabulary logits for hidden states `[1, R, hidden]`.
    pub(crate) fn project(&self, hidden: &MlxArray) -> UniquePtr<MlxArray> {
        let model = self.decoder();
        match &model.lm_head {
            Some(head) => head.forward(hidden),
            None => model.embed_tokens.as_linear(hidden),
        }
    }
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_followups;
#[cfg(test)]
mod tests_real_followups;
