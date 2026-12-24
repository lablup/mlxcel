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

//! The family-specific config readers of the dense family table (#4194).
//!
//! A reader covers what the shared switches of a
//! [`DenseFamily`](super::dense_family::DenseFamily) row cannot: a config
//! field only that family has (Granite's multipliers, Cohere's logit scale),
//! and the configurations the emitter cannot reproduce, each refused with the
//! field named.

use super::config::{AttnTemperature, TemperatureLayers};
use super::dense_family::{DenseSettings, FamilyInput};
use mlxcel_model_spec::llama4::MINISTRAL3_POSITION_OFFSET;
use serde_json::Value;

/// A `llama` checkpoint with attention bias would need the Qwen2 bias emit,
/// untested here; reject rather than emit an unvalidated graph.
pub(super) fn llama(input: &FamilyInput<'_>, _: &mut DenseSettings) -> Result<(), String> {
    if input.bool("attention_bias") == Some(true) {
        return Err(
            "the OpenXLA emitter does not support a `llama` checkpoint with \
             attention_bias = true (only the bias-bearing dense arches carry a \
             q/k/v bias here)"
                .to_string(),
        );
    }
    Ok(())
}

/// Mistral 7B v0.1 masks every layer to its last `sliding_window` keys
/// (transformers applies it; v0.2 and v0.3 write `null`). The emitter's
/// sliding schedule always keeps full-attention layers, so a declared window
/// is refused instead of being served as full attention.
pub(super) fn mistral(input: &FamilyInput<'_>, settings: &mut DenseSettings) -> Result<(), String> {
    llama(input, settings)?;
    if input.is_set("sliding_window") {
        return Err(format!(
            "the OpenXLA emitter does not support Mistral `sliding_window = {}` \
             (sliding-window attention on every layer); only checkpoints with \
             `sliding_window = null` (Mistral 7B v0.2 and later) are served",
            input.config["sliding_window"]
        ));
    }
    Ok(())
}

/// Ministral 3 (#4282): the Llama block with YaRN, plus the query scale of
/// `llama_4_scaling_beta` on every layer. MLX also runs a sliding-window
/// schedule, which no published causal checkpoint declares; it is refused.
pub(super) fn ministral3(
    input: &FamilyInput<'_>,
    settings: &mut DenseSettings,
) -> Result<(), String> {
    llama(input, settings)?;
    super::mistral3_config::refuse_non_causal(input.config)?;
    // Hugging Face defaults a bare config to an untied head and MLX to a tied
    // one; a wrong guess would ignore a stored `lm_head`. The wrapper always
    // hands the key down.
    if !input.config["tie_word_embeddings"].is_boolean() {
        return Err(format!(
            "Ministral 3 `tie_word_embeddings = {}` must be declared as a boolean",
            input.config["tie_word_embeddings"]
        ));
    }
    // Without a block Hugging Face assumes YaRN with a beta; plain RoPE would
    // be wrong from the first token.
    if !input.is_set("rope_scaling") && !input.is_set("rope_parameters") {
        return Err(
            "Ministral 3 config.json declares neither `rope_parameters` nor `rope_scaling`"
                .to_string(),
        );
    }
    if input.is_set("sliding_window") {
        return Err(format!(
            "the OpenXLA emitter does not support Ministral 3 `sliding_window = {}`; only \
             checkpoints with `sliding_window = null` are served",
            input.config["sliding_window"]
        ));
    }
    if declares_partial_attention(input) {
        return Err(format!(
            "the OpenXLA emitter does not support Ministral 3 `layer_types = {}`; only \
             checkpoints whose every layer is `full_attention` are served",
            input.config["layer_types"]
        ));
    }
    settings.attn_temperature = ministral3_query_scale(input.config)?;
    Ok(())
}

/// The `llama_4_scaling_beta` query scale, from the RoPE block the config
/// reader lifted into `rope_scaling`. An absent or zero beta sets none, so the
/// graph is the plain Llama one.
fn ministral3_query_scale(config: &Value) -> Result<Option<AttnTemperature>, String> {
    let rope = |key: &str| {
        config
            .get("rope_scaling")
            .and_then(|block| block.get(key))
            .filter(|value| !value.is_null())
    };
    let Some(declared) = rope("llama_4_scaling_beta") else {
        // A flat `rope_scaling` wins over `rope_parameters`, whose beta would
        // then be dropped silently.
        let is_scale = |beta: &&Value| !beta.is_null() && beta.as_f64() != Some(0.0);
        let shadowed = config.get("rope_parameters").and_then(|block| {
            let nested = block.as_object().into_iter().flat_map(|map| map.values());
            std::iter::once(block)
                .chain(nested)
                .filter_map(|block| block.get("llama_4_scaling_beta"))
                .find(is_scale)
        });
        return match shadowed {
            Some(beta) => Err(format!(
                "Ministral 3 `rope_parameters.llama_4_scaling_beta = {beta}` is missing from \
                 the `rope_scaling` block that overrides it; declare it in one block"
            )),
            None => Ok(None),
        };
    };
    let beta = declared
        .as_f64()
        .map(|beta| beta as f32)
        .filter(|beta| beta.is_finite() && *beta >= 0.0)
        .ok_or_else(|| {
            format!(
                "Ministral 3 `llama_4_scaling_beta = {declared}` must be a non-negative \
                 finite number"
            )
        })?;
    if beta == 0.0 {
        return Ok(None);
    }
    let original = rope("original_max_position_embeddings");
    let floor_scale = original
        .and_then(Value::as_u64)
        .filter(|&n| n > 0 && i32::try_from(n).is_ok())
        .ok_or_else(|| {
            format!(
                "Ministral 3 `original_max_position_embeddings = {}` must be a positive \
                 integer below 2^31 when `llama_4_scaling_beta` is set",
                original.unwrap_or(&Value::Null)
            )
        })? as usize;
    Ok(Some(AttnTemperature {
        floor_scale,
        attn_scale: beta,
        position_offset: MINISTRAL3_POSITION_OFFSET,
        layers: TemperatureLayers::All,
    }))
}

/// Whether `layer_types` is anything but a list of `full_attention` entries.
/// An absent or null field attends globally.
///
/// Used by: the EXAONE 4 and Ministral 3 readers
fn declares_partial_attention(input: &FamilyInput<'_>) -> bool {
    input.is_set("layer_types")
        && input.config["layer_types"].as_array().is_none_or(|types| {
            types
                .iter()
                .any(|kind| kind.as_str() != Some("full_attention"))
        })
}

/// MiniCPM scalars (`scale_emb` / `scale_depth` / `dim_model_base`) apply to
/// `model_type = "minicpm"` only. The "llama-format" MiniCPM conversions
/// (`LlamaForCausalLM`, `model_type = "llama"`) fold the scalars into the
/// weights and keep the fields as leftovers that Transformers' Llama and the
/// MLX Llama ignore; applying them again scaled the hidden state twice, and
/// minicpm-2b-sft-4bit-llama-format-mlx decoded `>` forever (#4190).
pub(super) fn minicpm(input: &FamilyInput<'_>, settings: &mut DenseSettings) -> Result<(), String> {
    llama(input, settings)?;
    (
        settings.embedding_multiplier,
        settings.residual_multiplier,
        settings.logit_div,
    ) = minicpm_scalars(input);
    Ok(())
}

/// The MiniCPM scalars, shared by the MiniCPM row and the MiniCPM3 MLA reader
/// (#4197): the `scale_emb` embedding multiplier, the `scale_depth /
/// sqrt(n_layers)` residual multiplier and the `hidden / dim_model_base`
/// logit divide. Nothing is set without `scale_emb`.
pub(super) fn minicpm_scalars(input: &FamilyInput<'_>) -> (Option<f32>, Option<f32>, Option<f32>) {
    let Some(scale_emb) = input.number("scale_emb") else {
        return (None, None, None);
    };
    let residual = input
        .number("scale_depth")
        .map(|scale_depth| (scale_depth / (input.n_layers as f64).sqrt()) as f32);
    // Dividing the pre-head hidden by hidden/dim_model_base is a logit divide
    // (the LM head is bias-free).
    let logit_div = input
        .number("dim_model_base")
        .map(|dim_model_base| (input.hidden as f64 / dim_model_base) as f32);
    (Some(scale_emb as f32), residual, logit_div)
}

/// Granite: the Llama shape plus four scalar multipliers.
pub(super) fn granite(input: &FamilyInput<'_>, settings: &mut DenseSettings) -> Result<(), String> {
    settings.attention_multiplier = input.number("attention_multiplier");
    settings.embedding_multiplier = input.number("embedding_multiplier").map(|x| x as f32);
    settings.residual_multiplier = input.number("residual_multiplier").map(|x| x as f32);
    settings.logit_div = input.number("logits_scaling").map(|x| x as f32);
    Ok(())
}

/// Cohere's final logit multiply.
fn cohere_logit_scale(input: &FamilyInput<'_>) -> Option<f32> {
    Some(input.number("logit_scale").unwrap_or(0.0625) as f32)
}

pub(super) fn cohere(input: &FamilyInput<'_>, settings: &mut DenseSettings) -> Result<(), String> {
    if input.bool("use_qk_norm") == Some(true) {
        return Err(
            "the OpenXLA emitter does not yet support Cohere `use_qk_norm = true` \
             (per-head q/k LayerNorm is a follow-up)"
                .to_string(),
        );
    }
    settings.logit_mul = cohere_logit_scale(input);
    Ok(())
}

/// Cohere2: a sliding-window schedule whose every `pattern`-th layer attends
/// globally without RoPE.
pub(super) fn cohere2(input: &FamilyInput<'_>, settings: &mut DenseSettings) -> Result<(), String> {
    settings.rope_on_sliding_only = true;
    settings.sliding_pattern = input.integer("sliding_window_pattern").unwrap_or(4).max(1);
    let window = input.integer("sliding_window").unwrap_or(4096);
    mlxcel_core::cache::cache_window(
        "Cohere2",
        window,
        input.n_layers > 0 && settings.sliding_pattern > 1,
    )?;
    settings.sliding_window = Some(window);
    settings.logit_mul = cohere_logit_scale(input);
    Ok(())
}

pub(super) fn stablelm(
    input: &FamilyInput<'_>,
    settings: &mut DenseSettings,
) -> Result<(), String> {
    if input.bool("qk_layernorm") == Some(true) {
        return Err("the OpenXLA emitter does not yet support StableLM \
             `qk_layernorm = true` (per-head q/k LayerNorm is a follow-up)"
            .to_string());
    }
    if input.bool("use_parallel_residual") == Some(true) {
        settings.parallel_block = true;
    }
    Ok(())
}

/// ERNIE 4.5's `use_bias` puts a bias on every linear layer; no released
/// checkpoint sets it.
pub(super) fn ernie4_5(input: &FamilyInput<'_>, _: &mut DenseSettings) -> Result<(), String> {
    if input.bool("use_bias") == Some(true) {
        return Err(
            "the OpenXLA emitter does not support ERNIE-4.5 `use_bias = true` \
             (a bias on every attention and MLP projection)"
                .to_string(),
        );
    }
    Ok(())
}

/// EXAONE 4.0 32B alternates local and global attention layers
/// (`sliding_window_pattern = "LLLG"`), with RoPE on the local layers only.
/// The 1.2B checkpoint writes `null` and attends globally everywhere.
pub(super) fn exaone4(input: &FamilyInput<'_>, _: &mut DenseSettings) -> Result<(), String> {
    if input.is_set("sliding_window_pattern") {
        return Err(format!(
            "the OpenXLA emitter does not support EXAONE-4 hybrid attention \
             (`sliding_window_pattern = {}`: local sliding-window layers with RoPE \
             and global layers without); only checkpoints with \
             `sliding_window_pattern = null` are served",
            input.config["sliding_window_pattern"]
        ));
    }
    // A config may describe the same hybrid layout through `layer_types`
    // alone; any sliding layer there is refused the same way.
    if declares_partial_attention(input) {
        return Err(format!(
            "the OpenXLA emitter does not support EXAONE-4 hybrid attention \
             (`layer_types = {}` has a layer other than `full_attention`); only \
             checkpoints whose every layer is global attention are served",
            input.config["layer_types"]
        ));
    }
    Ok(())
}

/// OLMo options that change the graph, each with the one value the emitter
/// reproduces. An absent key is the checkpoint's own layout.
const OLMO_REQUIRED: &[(&str, &str, &str)] = &[
    ("rope", "true", "ALiBi or absolute positions"),
    ("alibi", "false", "ALiBi attention bias"),
    (
        "block_type",
        "\"sequential\"",
        "the parallel and Llama block types",
    ),
    (
        "activation_type",
        "\"swiglu\"",
        "another feed-forward activation",
    ),
    ("layer_norm_type", "\"default\"", "another norm type"),
    (
        "layer_norm_with_affine",
        "false",
        "LayerNorm with learned parameters",
    ),
    (
        "attention_layer_norm",
        "false",
        "a query/key LayerNorm in attention",
    ),
    (
        "multi_query_attention",
        "false",
        "a single shared key/value head",
    ),
    ("include_bias", "false", "biases on the projections"),
    ("scale_logits", "false", "logit scaling by 1/sqrt(d_model)"),
    ("rope_traditional", "false", "the interleaved RoPE layout"),
];

/// Refuse the OLMo variants the emitter does not reproduce, then rewrite the
/// `hf_olmo` field names into the Llama ones through the shared mapping.
pub(super) fn olmo_canonicalize(config: &Value) -> Result<Value, String> {
    // `clip_qkv` clamps the q/k/v projections; dropping it would change the
    // attention inputs silently.
    if let Some(clip) = config.get("clip_qkv").filter(|value| !value.is_null()) {
        return Err(format!(
            "the OpenXLA emitter does not support OLMo `clip_qkv = {clip}` \
             (q/k/v projection clamping)"
        ));
    }
    for (key, required, variant) in OLMO_REQUIRED {
        if let Some(value) = config.get(*key)
            && serde_json::from_str::<Value>(required).ok().as_ref() != Some(value)
        {
            return Err(format!(
                "the OpenXLA emitter does not support OLMo `{key} = {value}` \
                 ({variant}); it serves `{key} = {required}`"
            ));
        }
    }
    // Grouped key/value heads: the fused `att_proj` split assumes one key and
    // one value head per query head.
    if let Some(kv) = config.get("n_kv_heads").filter(|value| !value.is_null())
        && config.get("n_heads") != Some(kv)
    {
        return Err(format!(
            "the OpenXLA emitter does not support OLMo `n_kv_heads = {kv}` \
             (grouped key/value heads); it serves `n_kv_heads = n_heads`"
        ));
    }
    mlxcel_model_spec::dense_family::olmo_canonical_config(config)
}
