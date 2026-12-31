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

//! The FP8 + NVFP4 serving export of a DeepSeek-V4 checkpoint
//! (`lablup/MIR-11B-preview`, `nvfp4/`).
//!
//! * Attention and shared experts: E4M3 bytes with one E8M0 scale per 128x128
//!   block. MLX `mxfp8` holds one E8M0 scale per 32 inputs of a row, so
//!   repeating each scale over its block gives the same weights bit for bit.
//!   [`super::sanitize`] does that for every legacy `.scale` plane.
//! * Routed experts: ModelOpt NVFP4 triplets, transcoded bit for bit by the
//!   shared repack. Activations stay unquantized (W4A16).

use mlxcel_core::weights::WeightMap;
use serde::{Deserialize, Deserializer};
use serde_json::{Map, Value, json};

use super::QuantizationV4;
use crate::models::fp8_block::{MXFP8_BITS, MXFP8_GROUP_SIZE, MXFP8_MODE, SUPPORTED_FP8_BLOCK};

/// Read `quantization_config`: the export's own declaration, or an MLX block.
pub(super) fn quantization_config<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<QuantizationV4>, D::Error> {
    let Some(value) = Option::<Value>::deserialize(deserializer)? else {
        return Ok(None);
    };
    let value = if value.get("quant_method").and_then(Value::as_str) == Some("fp8") {
        mlx_block(&value).map_err(serde::de::Error::custom)?
    } else {
        value
    };
    serde_json::from_value(value)
        .map(Some)
        .map_err(serde::de::Error::custom)
}

/// The MLX quantization block for the export's declaration.
fn mlx_block(declared: &Value) -> Result<Value, String> {
    for (key, want) in [
        ("fmt", json!("e4m3")),
        ("scale_fmt", json!("ue8m0")),
        (
            "weight_block_size",
            json!([SUPPORTED_FP8_BLOCK, SUPPORTED_FP8_BLOCK]),
        ),
        ("moe_quant_algo", json!("NVFP4")),
    ] {
        let got = &declared[key];
        if *got != want {
            return Err(format!(
                "DeepSeek-V4 fp8 quantization_config: `{key}` is {got}, only {want} loads"
            ));
        }
    }
    let mut block = Map::new();
    block.insert("group_size".into(), json!(MXFP8_GROUP_SIZE));
    block.insert("bits".into(), json!(MXFP8_BITS));
    block.insert("mode".into(), json!(MXFP8_MODE));
    let layers = declared["quantized_layers"]
        .as_object()
        .ok_or("DeepSeek-V4 fp8 quantization_config has no `quantized_layers` object")?;
    for (path, entry) in layers {
        if entry["quant_algo"] != "NVFP4" || entry["group_size"] != 16 {
            return Err(format!(
                "DeepSeek-V4 fp8 quantization_config: layer `{path}` is {entry}, only NVFP4 with \
                 group size 16 loads"
            ));
        }
        let module = expert_module(path).ok_or_else(|| {
            format!("DeepSeek-V4 fp8 quantization_config: `{path}` is not a routed expert")
        })?;
        block.insert(
            module,
            json!({"group_size": 16, "bits": 4, "mode": "nvfp4"}),
        );
    }
    Ok(Value::Object(block))
}

/// `layers.N.ffn.experts.E.w1` as the path of the stacked projection it joins.
fn expert_module(path: &str) -> Option<String> {
    let (layer, rest) = path.split_once(".ffn.experts.")?;
    let layer: usize = layer.strip_prefix("layers.")?.parse().ok()?;
    let (expert, name) = rest.split_once('.')?;
    expert.parse::<usize>().ok()?;
    let proj = match name {
        "w1" => "gate_proj",
        "w2" => "down_proj",
        "w3" => "up_proj",
        _ => return None,
    };
    Some(format!("model.layers.{layer}.ffn.switch_mlp.{proj}"))
}

/// Turn the routed experts' NVFP4 triplets into MLX planes, each with a
/// `global_scale` that the stacking pass joins. The text loader has usually
/// done this already.
pub(super) fn repack_experts(weights: &mut WeightMap) -> Result<(), String> {
    crate::models::sanitize::repack_nvfp4_weights_to_quantized(weights, None)?;
    if weights
        .keys()
        .any(|k| k.contains(".ffn.experts.") && k.ends_with(".biases"))
    {
        return Err(
            "DeepSeek-V4 NVFP4 experts load only as native NVFP4; unset \
                    MLXCEL_NVFP4_DENSE_REPACK"
                .into(),
        );
    }
    Ok(())
}
