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

//! Gemma 4 text decoder config (#4199).
//!
//! Gemma 4 is the Gemma sandwich block with a per-layer attention shape:
//! sliding layers use `head_dim` heads and `num_key_value_heads`, full layers
//! `global_head_dim` heads and (with `attention_k_eq_v`) their own KV-head
//! count and the key projection as the value. The layer facts come from
//! `mlxcel_model_spec::gemma4_layout`, the copy the MLX model reads; this
//! reader only turns them into the emitter's [`LayerAttn`] rows and sets the
//! block's fixed extras (weightless value norm, layer scalar, unit attention
//! scale, final logit soft-cap).
//!
//! The E2B / E4B checkpoints (#4234) add three things, all read here: the
//! last `num_kv_shared_layers` layers read an earlier layer's K/V
//! (`LayerAttn::kv_source`), every layer gates a per-layer input embedding
//! into its output (`hidden_size_per_layer_input`), and
//! `use_double_wide_mlp` doubles the MLP of the KV-shared layers.

use mlxcel_model_spec::dense_family as spec;
use mlxcel_model_spec::gemma4_layout::{Gemma4Rope, Gemma4TextGeometry, default_rope_dims};
use serde_json::Value;

use super::dense_family::{DenseSettings, FamilyInput};
use super::layer_attn::{AttnKind, LayerAttn, RopeTableId};
use super::ple::PerLayerInput;

/// The wrapper `model_type`s whose `text_config` is a Gemma 4 text decoder.
pub(super) fn is_wrapper(model_type: Option<&str>, root: &Value) -> bool {
    matches!(model_type, Some("gemma4" | "gemma4_unified"))
        && root.get("text_config").is_some_and(Value::is_object)
}

/// The Gemma 4 row's reader: the per-layer table and the block extras.
pub(super) fn gemma4(input: &FamilyInput<'_>, settings: &mut DenseSettings) -> Result<(), String> {
    if input.bool("enable_moe_block") == Some(true) {
        return Err(
            "Gemma 4 `enable_moe_block = true` (the 26B-A4B layout: a dense MLP and a \
             routed GeGLU expert bank side by side in every layer) is not served by the \
             OpenXLA emitter yet (#4233); serve it on the MLX backend"
                .to_string(),
        );
    }
    match input
        .config
        .get("hidden_activation")
        .and_then(Value::as_str)
    {
        None | Some("gelu_pytorch_tanh") => {}
        Some(other) => {
            return Err(format!(
                "Gemma 4 `hidden_activation = {other:?}` is not supported; the OpenXLA \
                 emitter serves `gelu_pytorch_tanh`"
            ));
        }
    }

    let text = Gemma4TextGeometry::from_text_config(input.config)?;
    if text.sliding_rope.proportional {
        return Err(
            "Gemma 4 `rope_parameters.sliding_attention.rope_type = \"proportional\"` is \
             not supported; the OpenXLA emitter rotates sliding layers with plain RoPE"
                .to_string(),
        );
    }
    let geometry = text.geometry();
    // KV sharing (E2B / E4B, #4234): the last `num_kv_shared_layers` layers
    // read the K/V of the last unshared layer of their own attention type.
    if text.num_kv_shared_layers >= text.layer_types.len() && text.num_kv_shared_layers > 0 {
        return Err(format!(
            "Gemma 4 `num_kv_shared_layers = {}` leaves no layer that owns its K/V \
             (`num_hidden_layers = {}`)",
            text.num_kv_shared_layers,
            text.layer_types.len()
        ));
    }
    if let Some(layer) = (0..text.layer_types.len()).find(|&layer| {
        geometry.is_kv_shared_layer(layer) && geometry.kv_shared_source(layer).is_err()
    }) {
        return Err(format!(
            "Gemma 4 KV-shared layer {layer} (`{}`) has no unshared layer of its type to \
             read K/V from (`num_kv_shared_layers = {}`)",
            text.layer_types[layer], text.num_kv_shared_layers
        ));
    }
    let facts = geometry.table()?;
    let per_layer_input = per_layer_input(input)?;
    let any_sliding = facts.iter().any(|row| row.sliding);
    mlxcel_core::cache::cache_window("Gemma 4", text.sliding_window, any_sliding)?;

    let rotary_width = |rope: Gemma4Rope, head_dim: usize| {
        if rope.proportional {
            // The proportional table spans the whole head; its tail pairs
            // have zero frequency and pass through.
            head_dim
        } else {
            default_rope_dims(head_dim, rope.partial_rotary_factor as f32)
        }
    };
    let table = facts
        .iter()
        .map(|row| LayerAttn {
            kind: if row.sliding {
                AttnKind::Sliding
            } else {
                AttnKind::Full
            },
            window: row.window,
            head_dim: row.head_dim,
            n_kv: row.kv_heads,
            k_eq_v: row.k_eq_v,
            rope: Some(if row.sliding {
                RopeTableId::Local
            } else {
                RopeTableId::Global
            }),
            rotary_width: rotary_width(
                if row.sliding {
                    text.sliding_rope
                } else {
                    text.full_rope
                },
                row.head_dim,
            ),
            kv_source: row.kv_source,
        })
        .collect();

    settings.layer_attn_table = Some(table);
    settings.sliding_window = any_sliding.then_some(text.sliding_window);
    settings.rope_local_base = Some(text.sliding_rope.theta);
    settings.embed_scale = spec::GEMMA4_EMBED_SCALE;
    settings.mlp_geglu = true;
    settings.attention_multiplier = Some(spec::GEMMA4_ATTENTION_SCALE);
    settings.final_logit_softcap = input
        .number("final_logit_softcapping")
        .map(|cap| cap as f32);
    settings.value_norm = true;
    settings.layer_scalar = true;
    settings.per_layer_input = per_layer_input;
    // `use_double_wide_mlp` doubles the MLP of the KV-shared layers; the
    // table is stored only when some layer differs from `intermediate_size`.
    settings.layer_mlp_widths = facts
        .iter()
        .any(|row| row.mlp_intermediate != text.intermediate_size)
        .then(|| facts.iter().map(|row| row.mlp_intermediate).collect());
    Ok(())
}

/// The per-layer input embedding sizes (E2B / E4B, #4234):
/// `hidden_size_per_layer_input` wide slices of a
/// `vocab_size_per_layer_input`-row table. `None` when the width is absent
/// or zero.
fn per_layer_input(input: &FamilyInput<'_>) -> Result<Option<PerLayerInput>, String> {
    let size = |key: &str| -> Result<Option<usize>, String> {
        match input.config.get(key) {
            None | Some(Value::Null) => Ok(None),
            Some(value) => value
                .as_u64()
                .and_then(|value| usize::try_from(value).ok())
                .map(Some)
                .ok_or_else(|| format!("Gemma 4 `{key}` must be a non-negative integer")),
        }
    };
    let Some(width) = size("hidden_size_per_layer_input")?.filter(|&width| width > 0) else {
        return Ok(None);
    };
    let vocab = size("vocab_size_per_layer_input")?
        .filter(|&vocab| vocab > 0)
        .ok_or_else(|| {
            format!(
                "Gemma 4 `hidden_size_per_layer_input = {width}` needs \
                 `vocab_size_per_layer_input`, the row count of `embed_tokens_per_layer`"
            )
        })?;
    Ok(Some(PerLayerInput { width, vocab }))
}

#[cfg(test)]
#[path = "gemma4_config_tests.rs"]
mod tests;
