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

// Portions of this file are derived from mlx-vlm
// (https://github.com/Blaizzy/mlx-vlm), Copyright 2025 Prince Canuma,
// licensed under the MIT License. See the top-level NOTICE.

//! GLM-5 Next weight sanitization (issue #2403).
//!
//! Accepts both the Hugging Face layout (`model.language_model.*`,
//! `model.visual.*`, unfused projections, per-expert MoE planes, PyTorch conv
//! layouts, `hc_{attn,ffn}_{fn,base,scale}`, block-FP8 sidecars) and the
//! mlx-vlm layout (`language_model.model.*`, `vision_tower.*`, fused
//! `qkv_proj` / `fbg_a_proj` / `qkv_a_proj` / `gate_up_proj`). The result is
//! keyed `model.*` / `lm_head.*` for the text model and `visual.*` for the
//! vision tower, with:
//!
//! - MTP layers (index >= `num_hidden_layers`) dropped;
//! - KDA `q/k/v_proj` fused into `qkv_proj` and the three depthwise convs
//!   fused into `qkv_conv.conv.weight` `[3P, K, 1]`; `f_a_proj`, `b_proj`
//!   and `g_a_proj` kept (or split back out of `fbg_a_proj`);
//! - `qkv_a_proj` split into `q_a_proj` and `kv_a_proj_with_mqa`;
//! - `kv_b_proj` decomposed into the absorbed `embed_q` / `unembed_out`;
//! - `gate_up_proj` split into `gate_proj` / `up_proj`;
//! - vision conv weights moved to MLX's channel-last layout.
//!
//! Per-expert planes stay unstacked: `SwitchLinear` stacks
//! `mlp.experts.{i}.{proj}` under `mlp.switch_mlp.{proj}` itself.

use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};

use super::{Glm5NextMixer, Glm5NextTextConfig};
use crate::models::fp8_block::{
    FP8_BLOCK_SCALE_SUFFIX, e4m3_lookup_table, reconstruct_block_fp8_tensor,
};
use crate::models::kimi_linear::decompose_kv_b_proj;

/// FP8 block extent of the vendor `weight_scale_inv` grids.
const FP8_BLOCK: usize = 128;
const QUANT_SUFFIXES: [&str; 3] = ["weight", "scales", "biases"];

fn rename_prefix(key: &str) -> String {
    for (from, to) in [
        ("model.language_model.", "model."),
        ("language_model.model.", "model."),
        ("language_model.lm_head.", "lm_head."),
        ("model.visual.", "visual."),
        ("vision_tower.", "visual."),
    ] {
        if let Some(rest) = key.strip_prefix(from) {
            return format!("{to}{rest}");
        }
    }
    key.to_string()
}

/// Whether raw checkpoint tensor `key` is the text stack's final norm, in any
/// layout [`sanitize_weights`] accepts. It is never quantized, and its dtype
/// is the model's activation dtype (`Glm5NextModel::activation_dtype`).
pub(crate) fn is_final_norm_key(key: &str) -> bool {
    rename_prefix(key) == "model.norm.weight"
}

/// Whether raw checkpoint tensor `key` is a text-stack sparse attention's
/// `kv_a_proj_with_mqa` quantization scales, either unfused or fused into the
/// `qkv_a_proj` that [`sanitize_weights`] splits (issue #3953).
///
/// The scales dtype and the norm's dtype are the two tags the activation width
/// is promoted from, so the predicate covers every prefix [`rename_prefix`]
/// accepts. With `num_hidden_layers` known, an MTP layer (index at or past
/// it) is not matched: [`sanitize_weights`] drops those layers, so their
/// scales never reach the runtime (GLM-5.3-Flash-4bit ships one at index 45).
pub(crate) fn is_kv_a_proj_scales_key(key: &str, num_hidden_layers: Option<usize>) -> bool {
    let renamed = rename_prefix(key);
    let Some(rest) = renamed.strip_prefix("model.layers.") else {
        return false;
    };
    let Some((index, rest)) = rest.split_once('.') else {
        return false;
    };
    if index.is_empty() || !index.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    if let Some(limit) = num_hidden_layers
        && index.parse::<usize>().is_ok_and(|layer| layer >= limit)
    {
        return false;
    }
    matches!(
        rest,
        "self_attn.kv_a_proj_with_mqa.scales" | "self_attn.qkv_a_proj.scales"
    )
}

fn layer_index(key: &str) -> Option<usize> {
    key.strip_prefix("model.layers.")?
        .split('.')
        .next()?
        .parse()
        .ok()
}

fn concat_rows(parts: &[UniquePtr<MlxArray>]) -> UniquePtr<MlxArray> {
    let refs: Vec<&MlxArray> = parts.iter().map(|p| &**p).collect();
    mlxcel_core::concatenate_many(&refs, 0)
}

/// Fuse `{prefix}.{src}.{suffix}` for every source into
/// `{prefix}.{dst}.{suffix}` along rows, when all sources ship the suffix.
fn fuse(weights: &mut WeightMap, prefix: &str, sources: &[&str], dst: &str, suffixes: &[&str]) {
    for suffix in suffixes {
        let keys: Vec<String> = sources
            .iter()
            .map(|s| format!("{prefix}.{s}.{suffix}"))
            .collect();
        if !keys.iter().all(|k| weights.contains_key(k)) {
            continue;
        }
        let parts: Vec<_> = keys.iter().filter_map(|k| weights.remove(k)).collect();
        weights.insert(format!("{prefix}.{dst}.{suffix}"), concat_rows(&parts));
    }
}

/// Split `{prefix}.{src}.{suffix}` along rows at `bounds` into `dsts`.
fn split(
    weights: &mut WeightMap,
    prefix: &str,
    src: &str,
    dsts: &[&str],
    bounds: &[i32],
) -> Result<(), String> {
    for suffix in ["weight", "scales", "biases", "bias"] {
        let key = format!("{prefix}.{src}.{suffix}");
        let Some(value) = weights.remove(&key) else {
            continue;
        };
        let rows = mlxcel_core::array_shape(&value)[0];
        let total = *bounds.last().expect("bounds");
        if rows != total {
            return Err(format!(
                "{key}: {rows} rows, expected {total} (the sum of the parts it splits into)"
            ));
        }
        let mut start = 0;
        for (dst, &end) in dsts.iter().zip(bounds) {
            weights.insert(
                format!("{prefix}.{dst}.{suffix}"),
                mlxcel_core::utils::slice_axis(&value, 0, start, end),
            );
            start = end;
        }
    }
    Ok(())
}

/// Dequantize every block-FP8 `weight` / `weight_scale_inv` pair to bf16.
fn dequantize_block_fp8(weights: &mut WeightMap) -> Result<(), String> {
    let sidecars: Vec<String> = weights
        .keys()
        .filter(|k| k.ends_with(FP8_BLOCK_SCALE_SUFFIX))
        .cloned()
        .collect();
    if sidecars.is_empty() {
        return Ok(());
    }
    let lut = e4m3_lookup_table();
    for sidecar in sidecars {
        let base = format!(
            "{}.weight",
            sidecar.trim_end_matches(FP8_BLOCK_SCALE_SUFFIX)
        );
        let scale = weights.remove(&sidecar).expect("listed above");
        let weight = weights
            .remove(&base)
            .ok_or_else(|| format!("glm5_next {sidecar} has no matching weight at {base}"))?;
        let dense =
            reconstruct_block_fp8_tensor(&base, &weight, &scale, FP8_BLOCK, FP8_BLOCK, &lut)?;
        weights.insert(
            base,
            mlxcel_core::astype(&dense, mlxcel_core::dtype::BFLOAT16),
        );
    }
    Ok(())
}

/// Sanitize a raw checkpoint map into the layout [`super::Glm5NextModel`]
/// and the vision tower load from.
pub fn sanitize_weights(
    weights: WeightMap,
    config: &Glm5NextTextConfig,
    vision_in_channels: i32,
) -> Result<WeightMap, String> {
    let n_layers = config.num_hidden_layers;
    let mut out = WeightMap::new();
    for (key, value) in weights {
        if key.contains("position_ids") {
            continue;
        }
        let mut key = rename_prefix(&key);
        if layer_index(&key).is_some_and(|i| i >= n_layers) {
            continue;
        }
        for site in ["attn", "ffn"] {
            for leaf in ["fn", "base", "scale"] {
                key = key.replace(&format!(".hc_{site}_{leaf}"), &format!(".{site}_hc.{leaf}"));
            }
        }
        let mut value = value;
        for (old, new) in [
            ("q_conv1d", "q_conv.conv"),
            ("k_conv1d", "k_conv.conv"),
            ("v_conv1d", "v_conv.conv"),
        ] {
            if key.ends_with(&format!(".{old}.weight")) {
                key = key.replace(&format!(".{old}.weight"), &format!(".{new}.weight"));
                // PyTorch depthwise Conv1d `[C, 1, K]` -> MLX `[C, K, 1]`.
                if mlxcel_core::array_shape(&value).len() == 3 {
                    value = mlxcel_core::swap_axes(&value, 1, 2);
                }
            }
        }
        out.insert(key, value);
    }
    dequantize_block_fp8(&mut out)?;

    let hd = config.linear_head_dim as i32;
    let nh = config.linear_num_heads as i32;
    for layer_idx in 0..n_layers {
        let prefix = format!("model.layers.{layer_idx}");
        let attn = format!("{prefix}.self_attn");
        match config.mixer(layer_idx) {
            Glm5NextMixer::Linear => {
                fuse(
                    &mut out,
                    &attn,
                    &["q_proj", "k_proj", "v_proj"],
                    "qkv_proj",
                    &QUANT_SUFFIXES,
                );
                fuse(
                    &mut out,
                    &attn,
                    &["q_conv.conv", "k_conv.conv", "v_conv.conv"],
                    "qkv_conv.conv",
                    &["weight"],
                );
                split(
                    &mut out,
                    &attn,
                    "fbg_a_proj",
                    &["f_a_proj", "b_proj", "g_a_proj"],
                    &[hd, hd + nh, 2 * hd + nh],
                )?;
                // The conv weight is stored float32 by some exports; the KDA
                // layer casts it to the activation dtype itself.
            }
            _ => {
                let q = config.q_lora_rank as i32;
                let kv = config.kv_lora_rank as i32;
                split(
                    &mut out,
                    &attn,
                    "qkv_a_proj",
                    &["q_a_proj", "kv_a_proj_with_mqa"],
                    &[q, q + kv],
                )?;
                decompose_kv_b_proj(
                    &mut out,
                    &attn,
                    layer_idx,
                    config.num_attention_heads as i32,
                    config.qk_nope_head_dim as i32,
                    config.v_head_dim as i32,
                    kv,
                )?;
            }
        }
        let mlp_prefixes = if config.is_moe(layer_idx) {
            vec![format!("{prefix}.mlp.shared_experts")]
        } else {
            vec![format!("{prefix}.mlp")]
        };
        for mlp in mlp_prefixes {
            if let Some(w) = out.get(&format!("{mlp}.gate_up_proj.weight")) {
                let rows = mlxcel_core::array_shape(w)[0];
                split(
                    &mut out,
                    &mlp,
                    "gate_up_proj",
                    &["gate_proj", "up_proj"],
                    &[rows / 2, rows],
                )?;
            }
        }
    }

    // Vision conv layouts.
    let keys: Vec<String> = out
        .keys()
        .filter(|k| k.ends_with("patch_embed.proj.weight") || k.ends_with("downsample.weight"))
        .cloned()
        .collect();
    for key in keys {
        let value = out.remove(&key).expect("listed above");
        let shape = mlxcel_core::array_shape(&value);
        let value = if shape.len() == 5 && shape[4] != vision_in_channels {
            // PyTorch Conv3d `[O, C, T, H, W]` -> MLX `[O, T, H, W, C]`.
            mlxcel_core::transpose_axes(&value, &[0, 2, 3, 4, 1])
        } else if shape.len() == 4
            && !(shape[0] >= shape[1] && shape[0] >= shape[2] && shape[1] == shape[2])
        {
            // PyTorch Conv2d `[O, C, kH, kW]` -> MLX `[O, kH, kW, C]`.
            mlxcel_core::transpose_axes(&value, &[0, 2, 3, 1])
        } else {
            value
        };
        out.insert(key, value);
    }
    Ok(out)
}
