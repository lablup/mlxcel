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

//! Llama 4 text decoder config (#4201).
//!
//! The attention block is the Llama pre-norm block with interleaved RoPE, and
//! its per-layer schedule is stated in the per-layer attention table: a RoPE
//! layer attends in `attention_chunk_size` blocks ([`AttnKind::Chunked`]) and
//! normalizes q and k with the weightless per-head L2 norm after the
//! rotation, a NoPE layer (`no_rope_layers[i] == 0`) attends to the whole
//! causal context and, with `attn_temperature_tuning`, scales its queries by
//! position. The layer facts and the scalar reference are
//! [`mlxcel_model_spec::llama4`]; the routed MoE FFN is
//! [`super::moe_families::llama4`]. Only the text decoder is read: a
//! `llama4` wrapper's vision tower is ignored.

use mlxcel_model_spec::llama4 as spec;
use serde_json::Value;

use super::config::{AttnTemperature, QkNorm};
use super::dense_family::{DenseSettings, FamilyInput};
use super::layer_attn::{AttnKind, LayerAttn, RopeTableId};

/// The wrapper `model_type` whose `text_config` is a Llama 4 text decoder.
pub(super) fn is_wrapper(model_type: Option<&str>, root: &Value) -> bool {
    model_type == Some("llama4") && root.get("text_config").is_some_and(Value::is_object)
}

/// An optional non-negative integer list field.
fn u64_list(config: &Value, key: &str) -> Result<Option<Vec<u64>>, String> {
    match config.get(key).filter(|x| !x.is_null()) {
        None => Ok(None),
        Some(list) => list
            .as_array()
            .ok_or_else(|| format!("Llama 4 `{key}` must be an integer array"))?
            .iter()
            .map(|x| {
                x.as_u64()
                    .ok_or_else(|| format!("Llama 4 `{key}` must hold non-negative integers"))
            })
            .collect::<Result<Vec<_>, _>>()
            .map(Some),
    }
}

/// Whether `attn_temperature_tuning` is on. Hugging Face tests it for
/// truthiness: released configs write the integer 4, the class default is
/// `true`.
fn temperature_tuning(config: &Value) -> Result<bool, String> {
    match config.get("attn_temperature_tuning") {
        None => Ok(true),
        Some(Value::Null) => Ok(false),
        Some(Value::Bool(on)) => Ok(*on),
        Some(Value::Number(n)) => Ok(n.as_f64().is_some_and(|x| x != 0.0)),
        Some(other) => Err(format!(
            "Llama 4 `attn_temperature_tuning = {other}` must be a boolean or a number"
        )),
    }
}

/// The temperature-tuning constants, validated as the values the graph
/// embeds.
fn attn_temperature(input: &FamilyInput<'_>) -> Result<Option<AttnTemperature>, String> {
    if !temperature_tuning(input.config)? {
        return Ok(None);
    }
    let floor_scale = match input.config.get("floor_scale").filter(|x| !x.is_null()) {
        None => spec::DEFAULT_FLOOR_SCALE,
        Some(x) => x
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n > 0 && i32::try_from(n).is_ok())
            .ok_or_else(|| {
                format!(
                    "Llama 4 `floor_scale = {x}` must be a positive integer below 2^31 when \
                     attn_temperature_tuning is on"
                )
            })?,
    };
    let attn_scale = input
        .number("attn_scale")
        .map_or(spec::DEFAULT_ATTN_SCALE, |x| x as f32);
    if !attn_scale.is_finite() {
        return Err(format!(
            "Llama 4 `attn_scale = {attn_scale}` must be a finite number"
        ));
    }
    Ok(Some(AttnTemperature {
        floor_scale,
        attn_scale,
    }))
}

/// `no_rope_layer_interval`, the NoPE schedule of a config without a
/// `no_rope_layers` list.
fn no_rope_interval(config: &Value) -> Result<Option<usize>, String> {
    config
        .get("no_rope_layer_interval")
        .filter(|x| !x.is_null())
        .map(|x| {
            x.as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .filter(|&n| n > 0 && i32::try_from(n).is_ok())
                .ok_or_else(|| {
                    format!(
                        "Llama 4 `no_rope_layer_interval = {x}` must be a positive integer \
                         below 2^31"
                    )
                })
        })
        .transpose()
}

/// The Llama 4 row's reader: the per-layer table, the weightless RoPE-layer
/// q/k norm and the temperature tuning.
pub(super) fn llama4(input: &FamilyInput<'_>, settings: &mut DenseSettings) -> Result<(), String> {
    let layer_types = input
        .config
        .get("layer_types")
        .filter(|x| !x.is_null())
        .map(|x| {
            x.as_array()
                .ok_or_else(|| format!("Llama 4 `layer_types = {x}` must be an array"))
        })
        .transpose()?;
    if let Some(kind) = layer_types.and_then(|types| {
        types
            .iter()
            .find(|t| !matches!(t.as_str(), Some("chunked_attention" | "full_attention")))
    }) {
        return Err(format!(
            "Llama 4 layer_types entry {kind} is not supported; the OpenXLA emitter serves \
             chunked_attention and full_attention layers"
        ));
    }
    let n_layers = input.n_layers;
    let uses_rope = spec::uses_rope_layers(
        u64_list(input.config, "no_rope_layers")?.as_deref(),
        no_rope_interval(input.config)?,
        n_layers,
    )?;
    // Hugging Face: RoPE layers are `chunked_attention`, NoPE layers
    // `full_attention`, unless `layer_types` says otherwise.
    let chunked: Vec<bool> = match layer_types {
        Some(types) if types.len() != n_layers => {
            return Err(format!(
                "Llama 4 layer_types has {} entries for {n_layers} layers",
                types.len()
            ));
        }
        Some(types) => types
            .iter()
            .map(|t| t.as_str() == Some("chunked_attention"))
            .collect(),
        None => uses_rope.clone(),
    };
    let chunk = match input.config.get("attention_chunk_size") {
        None => Some(spec::DEFAULT_ATTENTION_CHUNK_SIZE),
        Some(Value::Null) => None,
        Some(x) => Some(
            x.as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .filter(|&n| n > 0 && i32::try_from(n).is_ok())
                .ok_or_else(|| {
                    format!("Llama 4 `attention_chunk_size = {x}` must be a positive integer")
                })?,
        ),
    };
    if chunk.is_none() && chunked.iter().any(|&c| c) {
        return Err(
            "Llama 4 `attention_chunk_size = null` leaves its chunked_attention layers \
             without a chunk; the OpenXLA emitter needs one"
                .to_string(),
        );
    }
    // Every row has the global `[n_kv, head_dim]` shape, so the KV cache
    // keeps its standard row (`Config::table_flattens_cache`).
    let n_kv = input
        .integer("num_key_value_heads")
        .ok_or("Llama 4 config.json missing integer `num_key_value_heads`")?;
    let table = (0..n_layers)
        .map(|li| {
            let window = chunk.filter(|_| chunked[li]);
            LayerAttn {
                kind: if window.is_some() {
                    AttnKind::Chunked
                } else {
                    AttnKind::Full
                },
                window,
                head_dim: input.head_dim,
                n_kv,
                k_eq_v: false,
                rope: uses_rope[li].then_some(RopeTableId::Global),
                rotary_width: input.head_dim,
                kv_source: None,
            }
        })
        .collect();
    settings.layer_attn_table = Some(table);
    // `Llama4TextL2Norm(rms_norm_eps)`: no weight, RoPE layers only.
    settings.qk_norm = settings.qk_norm.map(|_| QkNorm {
        per_head: true,
        one_plus: false,
        weightless: true,
        rope_layers_only: true,
    });
    settings.attn_temperature = attn_temperature(input)?;
    Ok(())
}

#[cfg(test)]
#[path = "llama4_tests.rs"]
mod tests;
