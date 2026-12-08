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

//! Load-time advice for a Qwen4-35B-A3B checkpoint quantized in a way that
//! measurably hurts it (issue #3795).
//!
//! Restoring one component group of the 4-bit build to 8 bits at a time,
//! against the bf16 model, attributed nearly all of the loss to the
//! hyper-connection mixers: they are 0.2 GB at 4 bits, and quantizing them at
//! 4 bits with group size 64 accounts for most of the decided-position
//! disagreement. `mlx-community/Qwen4-35B-A3B-4bit` and `-4bit-text` ship
//! them that way. The numbers are in docs/supported-models.md.

use super::config::QuantizationTable;

/// Hyper-connection mixer weights as the sanitized checkpoint names them.
const LAYER_MIXERS: [&str; 2] = ["attn_hyper_connection", "mlp_hyper_connection"];
const MIXER_WEIGHTS: [&str; 3] = [
    "input_mix_weight_down",
    "input_mix_weight_up",
    "block_inject_weight",
];
const FINAL_MIXER: &str = "model.hyper_connection_mixer.";

/// Whether `module` (a sanitized module path) is a hyper-connection mixer
/// weight: `model.layers.N.{attn,mlp}_hyper_connection.{input_mix_weight_down,
/// input_mix_weight_up,block_inject_weight}` or the final
/// `model.hyper_connection_mixer.{input_mix_weight_down,input_mix_weight_up}`.
fn is_mixer_module(module: &str) -> bool {
    let (scope, name) = match module.rsplit_once('.') {
        Some(parts) => parts,
        None => return false,
    };
    if !MIXER_WEIGHTS.contains(&name) {
        return false;
    }
    if format!("{scope}.") == FINAL_MIXER {
        return name != "block_inject_weight";
    }
    let Some(rest) = scope.strip_prefix("model.layers.") else {
        return false;
    };
    match rest.split_once('.') {
        Some((layer, mixer)) => {
            layer.bytes().all(|b| b.is_ascii_digit()) && LAYER_MIXERS.contains(&mixer)
        }
        None => false,
    }
}

/// At or below the measured 4-bit, group-64 pair: fewer than 4 bits at any
/// group size, or 4 bits with group size 64 or larger.
fn is_coarse(group_size: i32, bits: i32) -> bool {
    bits < 4 || (bits == 4 && group_size >= 64)
}

/// The warning to log when a `qwen4_moe` checkpoint loads its hyper-connection
/// mixers at 4 bits with group size 64 or larger, or at fewer than 4
/// bits, or `None`.
///
/// `weight_keys` are the sanitized text weight keys; a mixer is quantized when
/// its `.scales` tensor is present, and it loads at the pair
/// [`QuantizationTable::for_module`] resolves for it, the same pair the loader
/// uses. A dense or FP8 checkpoint stores no mixer scales and gets no warning.
///
/// Used by: the Qwen4-Exp VLM loader (`load_qwen4_exp_vlm`).
pub(crate) fn coarse_hyper_connection_warning<'a>(
    model_type: &str,
    quantization: &QuantizationTable,
    weight_keys: impl IntoIterator<Item = &'a str>,
) -> Option<String> {
    if !matches!(model_type, "qwen4_moe" | "qwen4_moe_text") {
        return None;
    }
    let mut coarse: Vec<(&str, (i32, i32))> = weight_keys
        .into_iter()
        .filter_map(|key| key.strip_suffix(".scales"))
        .filter(|module| is_mixer_module(module))
        .map(|module| (module, quantization.for_module(module)))
        .filter(|(_, (group_size, bits))| is_coarse(*group_size, *bits))
        .collect();
    coarse.sort_unstable();
    let (first, (group_size, bits)) = *coarse.first()?;
    Some(format!(
        "Qwen4-35B-A3B: {} hyper-connection mixer weights (e.g. {first}) are quantized at \
         {bits} bits with group size {group_size}. Measured against the bf16 model, this group \
         causes most of the 4-bit builds' quality loss; prefer Qwen/Qwen4-35B-A3B-FP8, \
         mlx-community/Qwen4-35B-A3B-oQ4e-mtp, or a build from scripts/quantize_qwen4_moe.py \
         (docs/supported-models.md, Qwen4-35B-A3B)",
        coarse.len()
    ))
}

/// Log [`coarse_hyper_connection_warning`] once per process.
///
/// Used by: the Qwen4-Exp VLM loader (`load_qwen4_exp_vlm`).
pub(crate) fn warn_coarse_hyper_connections<'a>(
    model_type: &str,
    quantization: &QuantizationTable,
    weight_keys: impl IntoIterator<Item = &'a str>,
) {
    static WARNED: std::sync::Once = std::sync::Once::new();
    if let Some(message) = coarse_hyper_connection_warning(model_type, quantization, weight_keys) {
        WARNED.call_once(|| tracing::warn!("{message}"));
    }
}
