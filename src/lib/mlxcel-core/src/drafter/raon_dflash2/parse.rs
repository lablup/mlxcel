// Copyright 2025-2026 Lablup Inc. and Jeongkyu Shin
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

//! The two `config.json` layouts a `DFlash2DraftModel` checkpoint ships in,
//! resolved to one [`RaonDFlash2Config`].
//!
//! - **Pre-mixer streams** (`KRAFTON/Raon-1-mini-dflash2`, issue #3436): the
//!   vendor layout. `dflash_config` names `swa_window_size`,
//!   `target_feature_size` and `target_streams_per_layer`, and `fc` reads all
//!   mHC streams of every tap layer.
//! - **Mixed hidden** (`RadixArk/Qwen4-35B-A3B-Dflash2`, issue #3771): the
//!   SpecForge export for sglang (`specforge_artifact.format: "sglang"`). The
//!   window is the top-level `sliding_window` of `layer_types`, causality is
//!   the top-level `is_causal`, and `fc` reads one `hidden_size` row per tap
//!   layer: the target's hyper-connection mixer applied to that layer's
//!   output, which `fc.weight` (`[hidden, taps * hidden]`) confirms.
//!
//! The layout is told apart by the vendor fields: a config that names
//! `target_feature_size` or `target_streams_per_layer` is the stream layout,
//! any other is the mixed one. The Muse Glimmer drafters (issue #4133) are
//! the mixed layout too: `fc` reads one row per tap layer, the plain residual
//! output of a single-stream target. `output_multiplier` and
//! `final_logit_softcapping` (the Glimmer 1.0 drafter's) scale the head
//! logits, and an MLX affine `quantization` block sizes the quantized
//! linears. Knobs the forward does not implement (attention sinks, Gemma
//! norms, an own embedding table, full-attention layers, other quantization
//! methods) are refused by name rather than silently ignored.

use serde::Deserialize;

use super::config::{
    DFlash2FeatureLayout, DFlash2WeightQuant, RAON_DFLASH2_ARCHITECTURE, RaonDFlash2Config,
};

/// Nested `dflash_config` block.
#[derive(Debug, Clone, Deserialize)]
struct DFlashBlock {
    block_size: usize,
    #[serde(default)]
    causal: Option<bool>,
    conv_group_size: usize,
    conv_kernel_size: usize,
    mask_token_id: i32,
    #[serde(default = "default_true")]
    selector_enabled: bool,
    selector_rank: usize,
    selector_top_k: usize,
    #[serde(default)]
    swa_window_size: Option<usize>,
    #[serde(default)]
    target_feature_size: Option<usize>,
    target_layer_ids: Vec<usize>,
    #[serde(default)]
    target_streams_per_layer: Option<usize>,
    #[serde(default)]
    num_target_layers: Option<usize>,
    #[serde(default)]
    output_multiplier: Option<f64>,
    #[serde(default)]
    final_logit_softcapping: Option<f64>,
    #[serde(default)]
    attention_sink_bias: Option<bool>,
    #[serde(default)]
    attention_mode: Option<String>,
    #[serde(default)]
    projector_type: Option<String>,
    #[serde(default)]
    attention_value_scale: Option<f64>,
    #[serde(default)]
    input_embedding_scale: Option<f64>,
}

#[derive(Debug, Clone, Deserialize)]
struct RopeParameters {
    #[serde(default)]
    rope_theta: Option<f64>,
    #[serde(default)]
    rope_type: Option<String>,
    #[serde(default)]
    partial_rotary_factor: Option<f64>,
    #[serde(default)]
    use_fope: Option<bool>,
}

/// Raw top-level fields, before validation.
#[derive(Debug, Clone, Deserialize)]
struct RawConfig {
    #[serde(default)]
    architectures: Vec<String>,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    #[serde(default = "default_rms_norm_eps")]
    rms_norm_eps: f32,
    vocab_size: usize,
    #[serde(default)]
    rope_theta: Option<f64>,
    #[serde(default)]
    rope_parameters: Option<RopeParameters>,
    /// HF alias of `rope_parameters`; validated the same way, never read
    /// for values the forward uses.
    #[serde(default)]
    rope_scaling: Option<RopeParameters>,
    #[serde(default)]
    is_causal: Option<bool>,
    #[serde(default)]
    sliding_window: Option<usize>,
    #[serde(default)]
    use_sliding_window: Option<bool>,
    #[serde(default)]
    layer_types: Option<Vec<String>>,
    #[serde(default)]
    num_target_layers: Option<usize>,
    #[serde(default)]
    hidden_act: Option<String>,
    #[serde(default)]
    use_gemma_norm: Option<bool>,
    #[serde(default)]
    has_embed_tokens: Option<bool>,
    #[serde(default)]
    attention_sink_bias: Option<bool>,
    #[serde(default)]
    rope_is_neox_style: Option<bool>,
    #[serde(default)]
    partial_rotary_factor: Option<f64>,
    #[serde(default)]
    quantization: Option<serde_json::Value>,
    #[serde(default)]
    quantization_config: Option<serde_json::Value>,
    dflash_config: DFlashBlock,
}

fn default_true() -> bool {
    true
}
fn default_rms_norm_eps() -> f32 {
    1e-5
}

/// mHC streams the vendor layout reads per tap layer when the config does
/// not say (Raon-1 mini's `hc_count`).
const DEFAULT_VENDOR_STREAMS: usize = 4;

/// Resolve a raw `config.json` of either layout.
///
/// # Errors
/// Returns a message naming the offending field. Widths are bounded later by
/// [`RaonDFlash2Config::validate`].
pub(super) fn resolve(value: &serde_json::Value) -> Result<RaonDFlash2Config, String> {
    let raw: RawConfig =
        serde_json::from_value(value.clone()).map_err(|e| format!("DFlash2 config.json: {e}"))?;
    if !raw
        .architectures
        .iter()
        .any(|a| a == RAON_DFLASH2_ARCHITECTURE)
    {
        return Err(format!(
            "DFlash2 config.json: architectures {:?} does not name {RAON_DFLASH2_ARCHITECTURE}",
            raw.architectures
        ));
    }
    refuse_unimplemented(&raw)?;
    let d = &raw.dflash_config;
    let rope = raw.rope_parameters.as_ref();
    let rope_theta = rope
        .and_then(|r| r.rope_theta)
        .or(raw.rope_theta)
        .ok_or("DFlash2 config.json: rope_parameters.rope_theta is missing")?;
    let layout = if d.target_feature_size.is_some() || d.target_streams_per_layer.is_some() {
        DFlash2FeatureLayout::PreMixerStreams
    } else {
        DFlash2FeatureLayout::MixedHidden
    };
    let (window, streams, feature_size) = match layout {
        DFlash2FeatureLayout::PreMixerStreams => {
            let window = d
                .swa_window_size
                .ok_or("DFlash2 config.json: dflash_config.swa_window_size is missing")?;
            let feature = d
                .target_feature_size
                .ok_or("DFlash2 config.json: dflash_config.target_feature_size is missing")?;
            let streams = d.target_streams_per_layer.unwrap_or(DEFAULT_VENDOR_STREAMS);
            (window, streams, feature)
        }
        DFlash2FeatureLayout::MixedHidden => {
            let window = sliding_window(&raw)?;
            // One mixed row per tap layer; an overflow is caught by
            // `validate` as a mismatch against this product.
            let feature = d.target_layer_ids.len().saturating_mul(raw.hidden_size);
            (window, 1, feature)
        }
    };
    let causal = causality(&raw, layout)?;
    if !d.selector_enabled {
        return Err(
            "DFlash2 config.json: dflash_config.selector_enabled is false; only the \
             candidate-selector head is implemented"
                .to_string(),
        );
    }
    let config = RaonDFlash2Config {
        hidden_size: raw.hidden_size,
        intermediate_size: raw.intermediate_size,
        num_hidden_layers: raw.num_hidden_layers,
        num_attention_heads: raw.num_attention_heads,
        num_key_value_heads: raw.num_key_value_heads,
        head_dim: raw.head_dim,
        rms_norm_eps: raw.rms_norm_eps,
        rope_theta: rope_theta as f32,
        vocab_size: raw.vocab_size,
        block_size: d.block_size,
        mask_token_id: d.mask_token_id,
        window,
        conv_taps: d.conv_kernel_size,
        conv_group_size: d.conv_group_size,
        selector_top_k: d.selector_top_k,
        selector_rank: d.selector_rank,
        target_layer_ids: d.target_layer_ids.clone(),
        target_streams_per_layer: streams,
        target_feature_size: feature_size,
        layout,
        causal,
        num_target_layers: d.num_target_layers.or(raw.num_target_layers),
        output_multiplier: d.output_multiplier.unwrap_or(1.0) as f32,
        final_logit_softcapping: d.final_logit_softcapping.map(|cap| cap as f32),
        weight_quant: weight_quant(&raw)?,
    };
    config.validate()?;
    Ok(config)
}

/// The affine quantization the linears are stored in, from `quantization`
/// (MLX) or `quantization_config` (Hugging Face); `None` for a dense
/// checkpoint. A `fractional_q4` block (the Muse Glimmer 1.5 INT4 drafter)
/// is converted by the binary crate's drafter loader before this runs, so
/// reaching it here means the checkpoint came in through another path.
fn weight_quant(raw: &RawConfig) -> Result<Option<DFlash2WeightQuant>, String> {
    let Some(block) = raw
        .quantization
        .as_ref()
        .or(raw.quantization_config.as_ref())
    else {
        return Ok(None);
    };
    let obj = block
        .as_object()
        .ok_or("DFlash2 config.json: quantization must be an object")?;
    if let Some(method) = obj.get("quant_method").and_then(serde_json::Value::as_str)
        && method != "affine"
    {
        return Err(if method == "fractional_q4" {
            "DFlash2 config.json: quant_method fractional_q4 is converted by mlxcel's drafter \
             loader (mlxcel generate / mlxcel-server --draft-model); this load path cannot \
             read it"
                .to_string()
        } else {
            format!(
                "DFlash2 config.json: quant_method {method:?} is not implemented; only MLX \
                 affine quantization is"
            )
        });
    }
    if let Some(mode) = obj.get("mode").and_then(serde_json::Value::as_str)
        && mode != "affine"
    {
        return Err(format!(
            "DFlash2 config.json: quantization mode {mode:?} is not implemented; only affine is"
        ));
    }
    if let Some((key, _)) = obj.iter().find(|(_, v)| v.is_object()) {
        return Err(format!(
            "DFlash2 config.json: quantization.{key} is a per-module override; mixed-precision \
             DFlash2 checkpoints are not implemented"
        ));
    }
    let int = |key: &str| -> Result<i32, String> {
        obj.get(key)
            .and_then(serde_json::Value::as_i64)
            .and_then(|v| i32::try_from(v).ok())
            .ok_or_else(|| format!("DFlash2 config.json: quantization.{key} is missing"))
    };
    Ok(Some(DFlash2WeightQuant {
        group_size: int("group_size")?,
        bits: int("bits")?,
    }))
}

/// The context window of the mixed layout: `sliding_window`, with every
/// layer a `sliding_attention` layer.
fn sliding_window(raw: &RawConfig) -> Result<usize, String> {
    if raw.use_sliding_window == Some(false) {
        return Err(
            "DFlash2 config.json: use_sliding_window is false; only sliding_attention layers \
             (a bounded context window) are implemented"
                .to_string(),
        );
    }
    if let Some(types) = &raw.layer_types {
        if types.len() != raw.num_hidden_layers {
            return Err(format!(
                "DFlash2 config.json: layer_types has {} entries for {} layers",
                types.len(),
                raw.num_hidden_layers
            ));
        }
        if let Some(other) = types.iter().find(|t| t.as_str() != "sliding_attention") {
            return Err(format!(
                "DFlash2 config.json: layer_types names {other:?}; only sliding_attention \
                 layers (a bounded context window) are implemented"
            ));
        }
    }
    raw.sliding_window
        .or(raw.dflash_config.swa_window_size)
        .ok_or_else(|| "DFlash2 config.json: sliding_window is missing".to_string())
}

/// Whether the draft block attends causally.
///
/// The vendor layout keeps its own `dflash_config.causal` and is served
/// non-causally only, as its runtime is. The mixed layout follows sglang's
/// `_get_dflash_attention_type` at the artifact's commit: an explicit
/// top-level `is_causal` decides, and a `sliding_attention` layer without one
/// is causal. When both keys are present they must agree.
fn causality(raw: &RawConfig, layout: DFlash2FeatureLayout) -> Result<bool, String> {
    let nested = raw.dflash_config.causal;
    if let (Some(top), Some(nested)) = (raw.is_causal, nested)
        && top != nested
    {
        return Err(format!(
            "DFlash2 config.json: is_causal ({top}) and dflash_config.causal ({nested}) disagree"
        ));
    }
    match layout {
        DFlash2FeatureLayout::PreMixerStreams => {
            if nested.or(raw.is_causal) == Some(true) {
                return Err(
                    "DFlash2 config.json: dflash_config.causal is true; the vendor-layout \
                     DFlash2 drafter attends its block non-causally"
                        .to_string(),
                );
            }
            Ok(false)
        }
        DFlash2FeatureLayout::MixedHidden => Ok(raw.is_causal.or(nested).unwrap_or(true)),
    }
}

/// Refuse every knob the forward does not implement, by name.
fn refuse_unimplemented(raw: &RawConfig) -> Result<(), String> {
    let d = &raw.dflash_config;
    let refuse = |field: &str, why: &str| -> Result<(), String> {
        Err(format!(
            "DFlash2 config.json: {field} {why}, which the DFlash2 forward does not implement"
        ))
    };
    if let Some(act) = &raw.hidden_act
        && act != "silu"
    {
        return refuse("hidden_act", &format!("is {act:?}"));
    }
    if raw.use_gemma_norm == Some(true) {
        return refuse("use_gemma_norm", "is true");
    }
    if raw.has_embed_tokens == Some(true) {
        return refuse(
            "has_embed_tokens",
            "is true (the drafter would carry its own embedding table)",
        );
    }
    if raw.attention_sink_bias == Some(true) || d.attention_sink_bias == Some(true) {
        return refuse("attention_sink_bias", "is true");
    }
    if raw.rope_is_neox_style == Some(false) {
        return refuse("rope_is_neox_style", "is false");
    }
    if raw.partial_rotary_factor.is_some_and(|p| p != 1.0) {
        return refuse("partial_rotary_factor", "is not 1.0");
    }
    // `rope_scaling` is the HF alias of `rope_parameters`; a scheme named in
    // either one would be silently dropped by the plain-RoPE forward.
    for (name, rope) in [
        ("rope_parameters", raw.rope_parameters.as_ref()),
        ("rope_scaling", raw.rope_scaling.as_ref()),
    ] {
        let Some(rope) = rope else { continue };
        if rope.partial_rotary_factor.is_some_and(|p| p != 1.0) {
            return refuse(&format!("{name}.partial_rotary_factor"), "is not 1.0");
        }
        if let Some(kind) = rope.rope_type.as_ref()
            && kind != "default"
        {
            return refuse(&format!("{name}.rope_type"), &format!("is {kind:?}"));
        }
        if rope.use_fope == Some(true) {
            return refuse(&format!("{name}.use_fope"), "is true");
        }
    }
    if d.input_embedding_scale.is_some_and(|m| m != 1.0) {
        return refuse("dflash_config.input_embedding_scale", "is not 1.0");
    }
    if let Some(mode) = &d.attention_mode
        && mode != "gqa"
    {
        return refuse("dflash_config.attention_mode", &format!("is {mode:?}"));
    }
    if d.projector_type.is_some() {
        return refuse("dflash_config.projector_type", "is set");
    }
    if d.attention_value_scale.is_some() {
        return refuse("dflash_config.attention_value_scale", "is set");
    }
    Ok(())
}
