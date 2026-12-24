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

//! Common configuration utilities
//!
//! Shared default values and serde deserializers used across model configurations.

use serde::Deserialize;

// Common Default Functions.
/// Default RoPE theta (base frequency)
pub fn default_rope_theta() -> f32 {
    10000.0
}

/// Default RoPE theta for high-context models (500K)
pub fn default_rope_theta_500k() -> f32 {
    500000.0
}

/// Default RoPE theta for 1M context models
pub fn default_rope_theta_1m() -> f32 {
    1000000.0
}

/// Default RoPE traditional mode (false for most modern models)
pub fn default_rope_traditional() -> bool {
    false
}

/// Default max position embeddings
pub fn default_max_position_embeddings() -> usize {
    2048
}

/// Default max position embeddings (8K context)
pub fn default_max_position_embeddings_8k() -> usize {
    8192
}

/// Default max position embeddings (128K context)
pub fn default_max_position_embeddings_128k() -> usize {
    131072
}

/// Default attention bias (false for most models)
pub fn default_attention_bias() -> bool {
    false
}

/// Default MLP bias (false for most models)
pub fn default_mlp_bias() -> bool {
    false
}

/// Default tie word embeddings
pub fn default_tie_word_embeddings() -> bool {
    true
}

/// Default tie word embeddings (false variant)
pub fn default_tie_word_embeddings_false() -> bool {
    false
}

/// Default RMS norm epsilon
pub fn default_rms_norm_eps() -> f32 {
    1e-5
}

/// Default RMS norm epsilon (1e-6 variant)
pub fn default_rms_norm_eps_small() -> f32 {
    1e-6
}

/// Default layer norm epsilon
pub fn default_layer_norm_eps() -> f32 {
    1e-5
}

/// Default boolean true
pub fn default_true() -> bool {
    true
}

/// Default boolean false
pub fn default_false() -> bool {
    false
}

// MoE Defaults.
/// Default number of groups for grouped MoE
pub fn default_n_group() -> usize {
    1
}

/// Default top-k per group
pub fn default_topk_group() -> usize {
    1
}

/// Default routed scaling factor
pub fn default_routed_scaling_factor() -> f32 {
    1.0
}

/// Default norm top-k probability
pub fn default_norm_topk_prob() -> bool {
    false
}

/// Default scoring function (softmax)
pub fn default_scoring_func() -> String {
    "softmax".to_string()
}

/// Default scoring function (sigmoid for DeepSeek v3)
pub fn default_scoring_func_sigmoid() -> String {
    "sigmoid".to_string()
}

/// Default top-k method (greedy)
pub fn default_topk_method() -> String {
    "greedy".to_string()
}

/// Default top-k method (group_limited_greedy for DeepSeek)
pub fn default_topk_method_group() -> String {
    "group_limited_greedy".to_string()
}

// SSM Defaults.
/// Default Mamba d_conv (convolution size)
pub fn default_mamba_d_conv() -> usize {
    4
}

/// Default Mamba d_state (state dimension)
pub fn default_mamba_d_state() -> usize {
    16
}

/// Default Mamba expand factor
pub fn default_mamba_expand() -> usize {
    2
}

/// Default time step limit for Mamba2
pub fn default_time_step_limit() -> (f32, f32) {
    (0.0, f32::INFINITY)
}

// RoPE Scaling Defaults.
/// Default original max position embeddings for SuScaled RoPE
pub fn default_original_max_position_embeddings() -> usize {
    4096
}

/// Default Llama 4 scaling beta
pub fn default_llama_4_scaling_beta() -> f32 {
    0.5
}

// Custom Deserializers.
/// Deserialize time_step_rank which can be "auto" or a number
pub fn deserialize_time_step_rank<'de, D>(deserializer: D) -> Result<usize, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum TimeStepRank {
        Auto(String),
        Explicit(usize),
    }

    match TimeStepRank::deserialize(deserializer)? {
        TimeStepRank::Auto(s) if s == "auto" => Ok(0), // Will be computed later
        TimeStepRank::Auto(_) => Ok(0),
        TimeStepRank::Explicit(v) => Ok(v),
    }
}

/// Deserialize time_step_limit which can be a tuple or array
pub fn deserialize_time_step_limit<'de, D>(deserializer: D) -> Result<(f32, f32), D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum TimeStepLimit {
        Tuple((f32, f32)),
        Array(Vec<f32>),
    }

    match TimeStepLimit::deserialize(deserializer)? {
        TimeStepLimit::Tuple(t) => Ok(t),
        TimeStepLimit::Array(arr) if arr.len() >= 2 => Ok((arr[0], arr[1])),
        _ => Ok(default_time_step_limit()),
    }
}

/// Deserialize hybrid pattern from comma-separated string or list
pub fn deserialize_hybrid_pattern<'de, D>(deserializer: D) -> Result<Vec<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum HybridPattern {
        String(String),
        List(Vec<String>),
    }

    match HybridPattern::deserialize(deserializer)? {
        HybridPattern::String(s) => Ok(s.split(',').map(|s| s.trim().to_string()).collect()),
        HybridPattern::List(v) => Ok(v),
    }
}

/// Deserialize mamba_dt_rank which can be "auto" or explicit
pub fn deserialize_mamba_dt_rank<'de, D>(deserializer: D) -> Result<usize, D::Error>
where
    D: serde::Deserializer<'de>,
{
    deserialize_time_step_rank(deserializer)
}

// Quantization Configuration.
/// Common quantization arguments
/// Supports affine (default), mxfp4, nvfp4, and mxfp8 quantization modes.
///
/// This is the shared spelling of the MLX-style nested `"quantization"` block
/// that every conversion tool emits. Families under `src/models/` overwhelmingly
/// declare a private near-copy of it instead, and the divergence between two
/// such copies is what produced issue #975: `deepseek.rs` had no nested field at
/// all while its sibling `deepseek_v2.rs` did, so the byte-identical
/// sub-config inheritance in the two VLM loaders behaved differently. Prefer
/// this type over a new private struct.
///
/// All three fields are optional so a partially declared block resolves through
/// the accessors below rather than failing deserialization, which matters for a
/// family that reads the block out of an inherited sub-config.
///
/// Used by: DeepSeek (issue #975), Whisper and Omoikane configs; Flint and
/// Granite/GraniteMoE use it to parse per-module quantization overrides.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct QuantizationArgs {
    #[serde(default)]
    pub group_size: Option<i32>,
    #[serde(default)]
    pub bits: Option<i32>,
    /// Quantization mode: "affine" (default), "mxfp4", "nvfp4", "mxfp8"
    #[serde(default)]
    pub mode: Option<String>,
}

impl QuantizationArgs {
    pub fn is_quantized(&self) -> bool {
        self.group_size.is_some() || self.bits.is_some()
    }

    pub fn get_group_size(&self) -> i32 {
        self.group_size.unwrap_or(64)
    }

    pub fn get_bits(&self) -> i32 {
        self.bits.unwrap_or(4)
    }

    /// Get the declared quantization mode, defaulting to `"affine"` when the
    /// key is absent.
    ///
    /// Fallible on purpose (issue #973): handing back an unchecked `&str` would
    /// let each caller inherit the hole silently, because the returned string
    /// goes on to `quantized_matmul` / `gather_qmm` / `dequantize`, which cross
    /// the cxx bridge as `UniquePtr<MlxArray>` rather than `Result`, so a mode
    /// MLX cannot parse is an uncatchable abort at the first forward pass
    /// rather than a load error. Returning `Result` makes the check impossible
    /// to skip at the point the value is read.
    ///
    /// The `None` case is the absent key and resolves to `"affine"`; a present
    /// but empty or misspelled string is rejected. See
    /// [`mlxcel_core::layers::validate_quantization_mode`].
    ///
    /// Used by: `crate::models::deepseek::ModelArgs::quantization_mode`
    ///          (issue #975), which is also the family that adopted this whole
    ///          struct rather than declaring another private `Quantization`;
    ///          `crate::models::whisper::WhisperQuantization::from_config`
    pub fn get_mode(&self) -> Result<&str, String> {
        let mode = self.mode.as_deref().unwrap_or("affine");
        mlxcel_core::layers::validate_quantization_mode(mode)?;
        Ok(mode)
    }
}

/// Copy a wrapper-level `quantization` block into a nested text config that
/// does not declare one of its own (#3239, #4358).
///
/// Moved here from `src/loading/vlm_pixtral.rs` so the text-only Ministral 3
/// loader and the vision route share one implementation. An explicit
/// `quantization` on the text config always wins; a non-object text config is
/// refused with the label existing callers match on.
pub fn inherit_quantization_if_missing(
    text_config_value: &mut serde_json::Value,
    full_config: &serde_json::Value,
) -> Result<(), String> {
    if text_config_value.get("quantization").is_none()
        && let Some(q) = full_config.get("quantization")
    {
        let obj = text_config_value.as_object_mut().ok_or_else(|| {
            "Expected Pixtral/Mistral3 text_config to be a JSON object".to_string()
        })?;
        obj.insert("quantization".to_string(), q.clone());
    }
    Ok(())
}

/// The `ministral3` text config of a `mistral3` wrapper config (#4358).
///
/// One helper for every route that builds `ministral3::ModelArgs`: the
/// text-only loader, the LoRA / pre-loaded-weights route and the vision route.
///
/// - `tie_word_embeddings` comes from `text_config`, then the wrapper root,
///   then the family default (`true`, left to the args default when neither
///   declares it). An explicit `text_config` value always wins.
/// - `quantization` comes from `text_config`, then the root, through
///   [`inherit_quantization_if_missing`].
pub fn inherit_ministral3_tie_word_embeddings(
    text_config: &mut serde_json::Value,
    full_config: &serde_json::Value,
) -> Result<(), String> {
    let tie = text_config
        .get("tie_word_embeddings")
        .and_then(|v| v.as_bool())
        .or_else(|| {
            full_config
                .get("tie_word_embeddings")
                .and_then(|v| v.as_bool())
        });
    if let Some(tie) = tie {
        let obj = text_config.as_object_mut().ok_or_else(|| {
            "Expected Pixtral/Mistral3 text_config to be a JSON object".to_string()
        })?;
        obj.insert(
            "tie_word_embeddings".to_string(),
            serde_json::Value::Bool(tie),
        );
    }
    Ok(())
}

/// [`ministral3_text_config`] on a wrapper config: the raw `text_config` with
/// the tie and quantization halves applied.
pub fn ministral3_text_config(
    full_config: &serde_json::Value,
) -> Result<serde_json::Value, String> {
    let mut text_config = full_config
        .get("text_config")
        .cloned()
        .ok_or_else(|| "Missing text_config in VLM wrapper config".to_string())?;
    inherit_ministral3_tie_word_embeddings(&mut text_config, full_config)?;
    inherit_quantization_if_missing(&mut text_config, full_config)?;
    Ok(text_config)
}

// RoPE Scaling Configuration.
/// RoPE scaling configuration
#[derive(Debug, Clone, Deserialize, Default)]
pub struct RopeScaling {
    #[serde(rename = "type", alias = "rope_type")]
    pub scaling_type: Option<String>,
    pub factor: Option<f32>,
    pub low_freq_factor: Option<f32>,
    pub high_freq_factor: Option<f32>,
    pub original_max_position_embeddings: Option<usize>,
    // Llama 4 specific
    pub beta: Option<f32>,
    // YaRN specific
    pub attention_factor: Option<f32>,
    pub beta_fast: Option<f32>,
    pub beta_slow: Option<f32>,
    pub mscale: Option<f32>,
    pub mscale_all_dim: Option<f32>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_defaults() {
        assert_eq!(default_rope_theta(), 10000.0);
        assert_eq!(default_max_position_embeddings(), 2048);
        assert!(!default_attention_bias());
        assert!(default_tie_word_embeddings());
    }

    #[test]
    fn test_quantization_args() {
        let args = QuantizationArgs::default();
        assert!(!args.is_quantized());
        assert_eq!(args.get_group_size(), 64);
        assert_eq!(args.get_bits(), 4);
    }

    /// `get_mode` has no production callers and is the obvious thing for the
    /// next family that needs a declared mode to reach for, so the bound belongs
    /// on the signature rather than on each future caller (issue #973).
    #[test]
    fn get_mode_bounds_the_declared_string() {
        // An absent key is "not declared" and resolves to affine.
        assert_eq!(
            QuantizationArgs::default().get_mode().as_deref(),
            Ok("affine")
        );

        for mode in mlxcel_core::layers::SUPPORTED_QUANTIZATION_MODES {
            let args = QuantizationArgs {
                mode: Some(mode.to_string()),
                ..Default::default()
            };
            assert_eq!(args.get_mode().as_deref(), Ok(mode));
        }

        // A present but unparseable string is not "not declared".
        for mode in ["optiq", "gptq", "", "  ", "Affine"] {
            let args = QuantizationArgs {
                mode: Some(mode.to_string()),
                ..Default::default()
            };
            let err = args
                .get_mode()
                .expect_err("a mode MLX cannot parse must not be handed out");
            assert!(err.contains("mode"), "unhelpful error: {err}");
        }
    }
    // ---- Ministral 3 wrapper config helper (issue #4358) ----

    fn wrapper_config(
        root_tie: Option<bool>,
        text_tie: Option<bool>,
        root_quant: bool,
    ) -> serde_json::Value {
        let mut text = serde_json::json!({
            "model_type": "ministral3",
            "hidden_size": 64,
            "num_hidden_layers": 1,
            "intermediate_size": 128,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "rms_norm_eps": 1e-5,
            "vocab_size": 256
        });
        if let Some(tie) = text_tie {
            text["tie_word_embeddings"] = serde_json::Value::Bool(tie);
        }
        let mut root = serde_json::json!({
            "model_type": "mistral3",
            "text_config": text
        });
        if let Some(tie) = root_tie {
            root["tie_word_embeddings"] = serde_json::Value::Bool(tie);
        }
        if root_quant {
            root["quantization"] = serde_json::json!({ "group_size": 32, "bits": 4 });
        }
        root
    }

    #[test]
    fn ministral3_text_config_prefers_the_text_config_tie_over_the_root() {
        let full = wrapper_config(Some(false), Some(true), false);
        let text = ministral3_text_config(&full).unwrap();
        assert_eq!(text["tie_word_embeddings"], serde_json::Value::Bool(true));
    }

    #[test]
    fn ministral3_text_config_falls_back_to_the_root_tie() {
        let full = wrapper_config(Some(false), None, false);
        let text = ministral3_text_config(&full).unwrap();
        assert_eq!(text["tie_word_embeddings"], serde_json::Value::Bool(false));
    }

    #[test]
    fn ministral3_text_config_leaves_the_family_default_when_neither_declares_the_tie() {
        let full = wrapper_config(None, None, false);
        let text = ministral3_text_config(&full).unwrap();
        assert!(text.get("tie_word_embeddings").is_none());
        // The args default is `true` when the key is absent.
        let args: crate::models::ministral3::ModelArgs =
            serde_json::from_value(text).expect("parses as Ministral 3 args");
        assert!(args.tie_word_embeddings);
    }

    #[test]
    fn ministral3_text_config_inherits_root_quantization_group_size_32() {
        let full = wrapper_config(Some(false), None, true);
        let text = ministral3_text_config(&full).unwrap();
        assert_eq!(text["quantization"]["group_size"], serde_json::json!(32));
        assert_eq!(text["quantization"]["bits"], serde_json::json!(4));
        let args: crate::models::ministral3::ModelArgs =
            serde_json::from_value(text).expect("parses as Ministral 3 args");
        assert_eq!(args.group_size(), 32);
        assert_eq!(args.bits(), 4);
    }

    #[test]
    fn inherit_quantization_if_missing_keeps_an_explicit_text_quantization() {
        let mut text = serde_json::json!({ "quantization": { "group_size": 64, "bits": 8 } });
        let full = serde_json::json!({ "quantization": { "group_size": 32, "bits": 4 } });
        inherit_quantization_if_missing(&mut text, &full).unwrap();
        assert_eq!(text["quantization"]["group_size"], serde_json::json!(64));
        assert_eq!(text["quantization"]["bits"], serde_json::json!(8));
    }
}
