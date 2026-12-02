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

//! DeepSeek-V4.1 weight sanitization.
//!
//! Three key layouts appear in the wild and all normalize to the same map:
//!
//! 1. **Native DeepSeek names** (`layers.N.attn.wq_a`, `embed.weight`,
//!    `head.weight`, `layers.N.ffn.experts.E.w{1,2,3}`), which need the rename,
//!    the fp8/fp4 repack, the `wo_a` group split and expert stacking.
//! 2. **mlx-lm converted names** (`model.*`, `lm_head.*`), already canonical;
//!    they pass through with only the dropped keys removed.
//! 3. **The mlx-vlm layout** the published MLX packs use
//!    (`language_model.*` plus top-level `vision.*`, `aligner.*`, `image_*`,
//!    `mtp.*`): strip `language_model.`, drop the vision and MTP tensors.
//!
//! `mtp.`, `vision.`, `aligner.`, `image_` and `.gate.bias_vl` never reach the
//! text model. Dimensions the config owns are validated at build time; this
//! module only normalizes names and layouts.

use std::collections::{BTreeMap, HashMap};

use mlxcel_core::MlxArray;
use mlxcel_core::weights::WeightMap;

use super::ModelArgs;

const DROP_PREFIXES: [&str; 4] = ["vision.", "aligner.", "image_", "mtp."];

/// Map one native DeepSeek name to its canonical MLX name.
fn rename_native(key: &str) -> String {
    if key == "head.weight" || key == "head.scales" || key == "head.biases" {
        return format!("lm_head.{}", key.trim_start_matches("head."));
    }
    if let Some(suffix) = key.strip_prefix("embed.") {
        return format!("model.embed_tokens.{suffix}");
    }
    let key = format!("model.{key}");
    key.replace(".attn.", ".self_attn.")
        .replace(".ffn.", ".mlp.")
        .replace(".attn_norm.", ".input_layernorm.")
        .replace(".ffn_norm.", ".post_attention_layernorm.")
        .replace(".hc_attn_", ".attn_hc.")
        .replace(".hc_ffn_", ".ffn_hc.")
        .replace(".attn_sink", ".sinks")
        .replace(".wq_a.", ".q_a_proj.")
        .replace(".wq_b.", ".q_b_proj.")
        .replace(".wkv.", ".kv_proj.")
        .replace(".wgate.", ".gate_proj.")
        .replace(".wo_a.", ".o_a_proj.")
        .replace(".wo_b.", ".o_b_proj.")
        .replace(".q_norm.", ".q_a_norm.")
        .replace(".compressor.norm.", ".compressor.kv_norm.")
        .replace(".indexer.wk.", ".indexer.k_proj.")
        .replace(".gate.bias", ".gate.e_score_correction_bias")
        .replace(".shared_experts.w1.", ".shared_experts.gate_proj.")
        .replace(".shared_experts.w2.", ".shared_experts.down_proj.")
        .replace(".shared_experts.w3.", ".shared_experts.up_proj.")
}

fn is_dropped(key: &str, keep_vision: bool) -> bool {
    // MTP drafting and RoPE frequency tables never load in either mode.
    if key.starts_with("mtp.") || key.contains("rotary_emb.inv_freq") {
        return true;
    }
    if keep_vision {
        return false;
    }
    DROP_PREFIXES.iter().any(|p| key.starts_with(p)) || key.ends_with(".gate.bias_vl")
}

/// `layers.N.ffn.experts.E.wX.weight|scale` -> `(layer, expert, proj, kind)`.
fn parse_expert_key(key: &str) -> Option<(usize, usize, &'static str, &'static str)> {
    let rest = key.strip_prefix("layers.")?;
    let (layer, rest) = rest.split_once(".ffn.experts.")?;
    let layer: usize = layer.parse().ok()?;
    let (expert, rest) = rest.split_once('.')?;
    let expert: usize = expert.parse().ok()?;
    let (proj, kind) = rest.split_once('.')?;
    let proj = match proj {
        "w1" => "gate_proj",
        "w2" => "down_proj",
        "w3" => "up_proj",
        _ => return None,
    };
    let kind = match kind {
        "weight" => "weight",
        "scale" => "scale",
        _ => return None,
    };
    Some((layer, expert, proj, kind))
}

/// Put an fp8/fp4 weight and its ue8m0 scale in MLX's quantized layout.
pub(crate) fn repack(
    weight: &MlxArray,
    scale: &MlxArray,
) -> (
    mlxcel_core::UniquePtr<MlxArray>,
    mlxcel_core::UniquePtr<MlxArray>,
) {
    let scale = if mlxcel_core::array_dtype(scale) != mlxcel_core::dtype::UINT8 {
        let log2 = mlxcel_core::log2(&mlxcel_core::astype(scale, mlxcel_core::dtype::FLOAT32));
        let shifted = mlxcel_core::add(
            &log2,
            &mlxcel_core::full_f32(&[1], 127.0, mlxcel_core::dtype::FLOAT32),
        );
        mlxcel_core::astype(&shifted, mlxcel_core::dtype::UINT8)
    } else {
        mlxcel_core::copy(scale)
    };
    let w_shape = mlxcel_core::array_shape(weight);
    let s_shape = mlxcel_core::array_shape(&scale);
    let rows = *w_shape.get(w_shape.len().saturating_sub(2)).unwrap_or(&0);
    let s_rows = *s_shape.get(s_shape.len().saturating_sub(2)).unwrap_or(&0);
    let scale = if s_rows != rows {
        // fp8 keeps one scale per 32x32 tile, MLX one per output row.
        let repeated = mlxcel_core::repeat(&scale, 32, -2);
        mlxcel_core::utils::slice_axis(&repeated, -2, 0, rows)
    } else {
        scale
    };
    (mlxcel_core::view(weight, mlxcel_core::dtype::UINT32), scale)
}

/// Split a flattened `[o_groups * o_lora_rank, in]` plane into
/// `[o_groups, o_lora_rank, in]`, refusing a row count the group count does
/// not divide.
pub(crate) fn split_o_a_groups(
    value: &MlxArray,
    o_groups: usize,
) -> Result<mlxcel_core::UniquePtr<MlxArray>, String> {
    let shape = mlxcel_core::array_shape(value);
    let last = *shape.last().unwrap_or(&0);
    let rows = *shape.get(shape.len().saturating_sub(2)).unwrap_or(&0);
    let groups =
        i32::try_from(o_groups).map_err(|_| format!("o_groups {o_groups} does not fit in i32"))?;
    if groups == 0 || rows <= 0 || rows % groups != 0 {
        return Err(format!(
            "wo_a plane with {rows} rows cannot split into {o_groups} groups"
        ));
    }
    Ok(mlxcel_core::reshape(value, &[groups, rows / groups, last]))
}

/// Normalize a checkpoint weight map onto the canonical module names for the
/// text decoder, dropping the vision tower, the aligner and the image-span
/// markers.
pub(crate) fn sanitize_weights(weights: &WeightMap, args: &ModelArgs) -> Result<WeightMap, String> {
    sanitize_weights_with_mode(weights, args, false)
}

/// [`sanitize_weights`] with a vision switch.
///
/// `keep_vision` keeps the top-level `vision.*`, `aligner.*` and `image_*`
/// tensors (already canonical in the mlx-vlm layout) and renames
/// `.gate.bias_vl` to `.gate.e_score_correction_bias_vl`, so the VLM loader can
/// build the tower and the image-aware router from one map. The MTP tensors
/// never load in either mode.
pub(crate) fn sanitize_weights_with_mode(
    weights: &WeightMap,
    args: &ModelArgs,
    keep_vision: bool,
) -> Result<WeightMap, String> {
    // Layout 3: strip the wrapper prefix and drop vision/MTP tensors.
    let stripped: HashMap<&str, &mlxcel_core::UniquePtr<MlxArray>> = weights
        .iter()
        .map(|(k, v)| (k.strip_prefix("language_model.").unwrap_or(k), v))
        .collect();

    let mut clean: WeightMap = HashMap::new();
    let mut experts: HashMap<(usize, &'static str), BTreeMap<usize, Expert>> = HashMap::new();

    for (key, value) in &stripped {
        if is_dropped(key, keep_vision) {
            continue;
        }
        // Native per-expert planes stack into one SwitchLinear.
        if let Some((layer, expert, proj, kind)) = parse_expert_key(key) {
            let entry = experts
                .entry((layer, proj))
                .or_default()
                .entry(expert)
                .or_default();
            match kind {
                "weight" => entry.weight = Some(mlxcel_core::copy(value)),
                _ => entry.scale = Some(mlxcel_core::copy(value)),
            }
            continue;
        }
        // A native singular `.scale` plane follows its weight; a `.scale`
        // with no sibling weight is a real tensor (the hyper-connection gate
        // scales are named `.scale`).
        if let Some(stem) = key.strip_suffix(".scale")
            && stripped.contains_key(format!("{stem}.weight").as_str())
        {
            continue;
        }
        let canonical = if key.starts_with("model.")
            || key.starts_with("lm_head.")
            || key.starts_with("vision.")
            || key.starts_with("aligner.")
            || key.starts_with("image_")
        {
            (*key).to_string()
        } else {
            rename_native(key)
        };
        if is_dropped(&canonical, keep_vision) {
            continue;
        }

        let mut value = mlxcel_core::copy(value);
        let mut scale = None;
        if let Some(stem) = key.strip_suffix(".weight")
            && let Some(original) = stripped.get(format!("{stem}.scale").as_str())
        {
            if keep_vision && (key.starts_with("vision.") || key.starts_with("aligner.")) {
                return Err(format!(
                    "DeepSeek-V4.1 stores {key} as packed fp8/fp4 with a `.scale` sibling; \
                     this loader accepts the MLX packs, which ship the vision tower and aligner \
                     in bf16. Convert the checkpoint with an MLX pack or drop the vision tensors \
                     to load the text decoder only."
                ));
            }
            let (w, s) = repack(&value, original);
            value = w;
            scale = Some(s);
        }
        // Only the native flattened `wo_a` needs the group split; an
        // already-converted `o_a_proj` plane is grouped.
        if key.ends_with(".wo_a.weight") {
            value = split_o_a_groups(&value, args.o_groups)?;
        }
        clean.insert(canonical.clone(), value);
        if let Some(scale) = scale {
            let name = format!("{}.scales", canonical.trim_end_matches(".weight"));
            let scale = if name.ends_with(".o_a_proj.scales") {
                split_o_a_groups(&scale, args.o_groups)?
            } else {
                scale
            };
            clean.insert(name, scale);
        }
    }

    // Stack the native expert planes.
    let n_experts = args.n_routed_experts;
    for ((layer, proj), rows) in experts {
        if rows.len() != n_experts {
            return Err(format!(
                "layer {layer} has {} {proj} expert weights, but the config declares {n_experts}",
                rows.len()
            ));
        }
        let mut weights_vec = Vec::with_capacity(n_experts);
        let mut scales_vec = Vec::with_capacity(n_experts);
        let mut has_scales = false;
        for index in 0..n_experts {
            let entry = rows
                .get(&index)
                .ok_or_else(|| format!("layer {layer} {proj} expert {index} is missing"))?;
            let weight = entry
                .weight
                .as_ref()
                .ok_or_else(|| format!("layer {layer} {proj} expert {index} has no weight"))?;
            weights_vec.push(&**weight);
            if let Some(scale) = &entry.scale {
                has_scales = true;
                scales_vec.push(Some(&**scale));
            } else {
                scales_vec.push(None);
            }
        }
        // SAFETY: every pointer names a live array for the duration of the
        // call, and all rows have the same shape.
        let weight_ptrs: Vec<*const MlxArray> = weights_vec
            .iter()
            .map(|w| &**w as *const MlxArray)
            .collect();
        let weight = mlxcel_core::stack(&weight_ptrs, 0);
        let name = format!("model.layers.{layer}.mlp.experts.switch_mlp.{proj}.weight");
        clean.insert(name.clone(), mlxcel_core::copy(&weight));
        if has_scales {
            let scale_ptrs: Vec<*const MlxArray> = scales_vec
                .iter()
                .map(|s| (*s).expect("every expert carries a scale") as *const MlxArray)
                .collect();
            // SAFETY: same argument as the stacked weights above.
            let scale = mlxcel_core::stack(&scale_ptrs, 0);
            let (_, packed) = repack(&weight, &scale);
            clean.insert(
                format!("{}.scales", name.trim_end_matches(".weight")),
                packed,
            );
        }
    }
    Ok(clean)
}

#[derive(Default)]
struct Expert {
    weight: Option<mlxcel_core::UniquePtr<MlxArray>>,
    scale: Option<mlxcel_core::UniquePtr<MlxArray>>,
}

/// Minimal load-parity check: every canonical tensor the builder reads must
/// be present. A missing tensor fails the load instead of silently
/// zero-initialising.
pub(crate) fn validate_weight_coverage(
    weights: &WeightMap,
    args: &ModelArgs,
    offload_engram: bool,
    keep_vision: bool,
) -> Result<(), String> {
    let mut required: Vec<String> = vec![
        "model.embed_tokens.weight".into(),
        "model.norm.weight".into(),
    ];
    if !args.tie_word_embeddings {
        required.push("lm_head.weight".into());
    }
    for layer in 0..args.num_hidden_layers {
        let p = format!("model.layers.{layer}");
        for leaf in [
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "self_attn.q_a_proj.weight",
            "self_attn.q_a_norm.weight",
            "self_attn.q_b_proj.weight",
            "self_attn.kv_proj.weight",
            "self_attn.kv_norm.weight",
            "self_attn.o_a_proj.weight",
            "self_attn.o_b_proj.weight",
            "self_attn.sinks",
            "mlp.gate.weight",
            "mlp.gate.e_score_correction_bias",
            "mlp.experts.switch_mlp.gate_proj.weight",
            "mlp.experts.switch_mlp.up_proj.weight",
            "mlp.experts.switch_mlp.down_proj.weight",
            "mlp.shared_experts.gate_proj.weight",
            "mlp.shared_experts.up_proj.weight",
            "mlp.shared_experts.down_proj.weight",
            "attn_hc.fn",
            "attn_hc.base",
            "attn_hc.scale",
            "ffn_hc.fn",
            "ffn_hc.base",
            "ffn_hc.scale",
        ] {
            required.push(format!("{p}.{leaf}"));
        }
        if keep_vision {
            required.push(format!("{p}.mlp.gate.e_score_correction_bias_vl"));
        }
        if args.compress_ratios.get(layer).copied().unwrap_or(0) > 0 {
            if args.kv_source_layer_ids.contains(&layer) {
                required.push(format!("{p}.self_attn.compressor.kv_proj.weight"));
                if args.compress_ratios[layer] > 1 {
                    required.push(format!("{p}.self_attn.compressor.gate_proj.weight"));
                }
                required.push(format!("{p}.self_attn.compressor.kv_norm.weight"));
            }
            if args.index_source_layer_ids.contains(&layer) {
                required.push(format!("{p}.self_attn.indexer.q_b_proj.weight"));
                required.push(format!("{p}.self_attn.indexer.weights_proj.weight"));
                if args.kv_source_layer_ids.contains(&layer) {
                    required.push(format!("{p}.self_attn.indexer.k_proj.weight"));
                    required.push(format!("{p}.self_attn.indexer.k_norm.weight"));
                }
            }
        }
        if args.engram_layer_ids.contains(&layer) && !offload_engram {
            for leaf in ["embed.weight", "wkv.weight", "q_weight", "k_weight"] {
                required.push(format!("{p}.engram.{leaf}"));
            }
        }
    }
    let missing: Vec<&String> = required
        .iter()
        .filter(|k| !weights.contains_key(*k))
        .collect();
    if missing.is_empty() {
        return Ok(());
    }
    let sample: Vec<&str> = missing.iter().take(8).map(|s| s.as_str()).collect();
    Err(format!(
        "DeepSeek-V4.1 checkpoint is missing {} required tensor(s): {sample:?}",
        missing.len()
    ))
}

#[cfg(test)]
#[path = "deepseek_v41_sanitize_tests.rs"]
mod deepseek_v41_sanitize_tests;
