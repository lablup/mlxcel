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

//! Which published NemoChonk tensor layout a directory holds.
//!
//! `model_type` does not identify one: several incompatible conversions were
//! published under each value. The config shape and a few tensor names do. A
//! layout this loader cannot run is refused by name before any weight is read.

use serde_json::Value;

const SUPPORTED: &str = "the oMLX conversion layout (text_config.model_type \"mistral_large5\", \
     tensors language_model.model.layers.N.self_attn.wqkv_gate), for example \
     mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp";

/// Check that `config` and the checkpoint's tensor names describe the
/// supported layout. `has_tensor` reports whether any tensor name contains
/// the given fragment.
pub(super) fn check(
    config: &Value,
    mut has_tensor: impl FnMut(&str) -> Result<bool, String>,
) -> Result<(), String> {
    let refuse = |what: &str| {
        Err(format!(
            "this NemoChonk checkpoint uses {what}, which mlxcel does not support; supported: \
             {SUPPORTED}"
        ))
    };
    let model_type = config
        .get("model_type")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_lowercase();
    // EXL3, FITQ2, VQ and the like declare themselves through `quant_method`.
    // MLX exports mirror their own `quantization` block and set none.
    let foreign = ["quantization_config", "quantization"]
        .iter()
        .find_map(|k| {
            config
                .get(*k)
                .and_then(|q| q.get("quant_method"))
                .and_then(Value::as_str)
        });
    if let Some(method) = foreign {
        return refuse(&format!("the non-MLX quantization format {method:?}"));
    }
    if model_type == "nemochonk" {
        if has_tensor(".linear_attn.q_proj")? {
            return refuse(
                "the nemochonk slot-numbered layout (model.layers.N.linear_attn.q_proj)",
            );
        }
        return refuse("the nemochonk pre-stacked consolidated layout");
    }
    if model_type == "mistral5" {
        return refuse("the mlx-vlm mistral5 layout (language_model.model.layers.N.attention.qkv)");
    }
    let Some(text) = config.get("text_config").filter(|t| t.is_object()) else {
        return refuse("the flat mistral_large5 layout (no text_config)");
    };
    match text.get("model_type").and_then(Value::as_str) {
        Some("mistral_large5") => {}
        Some("mistral_large5_text") => {
            return refuse("the mistral_large5_text layout (attn_read_logit, mlp.experts_w1)");
        }
        other => {
            return refuse(&format!(
                "an unknown layout (text_config.model_type {})",
                other.map_or("absent".to_string(), |v| format!("{v:?}"))
            ));
        }
    }
    if !has_tensor("language_model.model.layers.0.self_attn.wqkv_gate.")? {
        return refuse(
            "an unknown mistral_large5 layout (no language_model.model.layers.0.self_attn.wqkv_gate \
             tensor)",
        );
    }
    Ok(())
}
