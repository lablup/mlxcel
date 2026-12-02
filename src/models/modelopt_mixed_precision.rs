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

//! NVIDIA ModelOpt `MIXED_PRECISION` exports (issues #3437, #3201).
//!
//! A mixed-precision export declares its format per layer instead of through
//! `config_groups`:
//!
//! ```json
//! "quantization_config": {
//!   "quant_method": "modelopt_fp4", "quant_algo": "MIXED_PRECISION", "group_size": 16,
//!   "quantized_layers": {
//!     "model.layers.1.moe.experts.0.gate_proj": {"quant_algo": "NVFP4", "group_size": 16},
//!     "model.layers.0.self_attn.q_proj": {"quant_algo": "W4A16_NVFP4", "group_size": 16},
//!     "model.layers.0.linear_attn.in_proj_qkv": {"quant_algo": "FP8"},
//!     "lm_head": {"quant_algo": "MXFP8", "group_size": 32}
//!   }
//! }
//! ```
//!
//! NVFP4 and W4A16_NVFP4 layers are the usual `{weight, weight_scale,
//! weight_scale_2}` triplets the NVFP4 repack in `sanitize.rs` already
//! handles. An MXFP8 layer stores E4M3 codes (`weight`, `[out, in]` bytes) and
//! one E8M0 scale per 32 inputs (`weight_scale`, `[out, in / 32]` bytes), which
//! is MLX's native `mxfp8` layout once the codes are viewed as uint32.
//!
//! An FP8 layer (ModelOpt's per-tensor format, `{"quant_algo": "FP8"}`) stores
//! E4M3 codes at full `[out, in]` shape with one f32 `weight_scale` for the
//! whole tensor and no `weight_scale_2`. It is reconstructed on device and
//! requantized to MLX's native `mxfp8` (group 32, 8 bits), the same target the
//! vendor block and compressed-tensors FP8 routes use: an 8-bit tensor-core
//! format stays 8-bit instead of collapsing to bf16, and the e8m0 block
//! multiplier keeps the e4m3 mantissa that FP8 -> NVFP4 would discard. The
//! two layouts are disjoint on `weight_scale_2`, so the NVFP4 repack above
//! never sees an FP8 tensor. Any other per-layer algorithm is a named load
//! error.

use mlxcel_core::weights::WeightMap;
use mlxcel_core::{array_dtype, array_shape, array_size, dtype};
use serde_json::Value;

use super::fp8_block::{e4m3_lookup_table, require_native_mxfp8};
use super::fp8_ct::{quantize_reconstructed_fp8_to_mxfp8, reconstruct_tensor_fp8_tensor};

/// ModelOpt NVFP4 block size.
const NVFP4_GROUP: i64 = 16;
/// MLX `mxfp8` block size.
const MXFP8_GROUP: i64 = 32;
/// ModelOpt FP8 is per-tensor, so its block covers the whole tensor.
const FP8_GROUP: i64 = 1;

/// The per-layer algorithms a mixed-precision declaration carries, after
/// checking that every one is an algorithm mlxcel loads.
///
/// `nvfp4` counts NVFP4 / W4A16_NVFP4 entries (one entry may cover a whole
/// expert group); the two path lists name the layers of the other formats.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) struct MixedPrecisionLayers {
    /// NVFP4 / W4A16_NVFP4 entries, repacked by `sanitize.rs`.
    pub nvfp4: usize,
    /// Layers already in MLX `mxfp8` byte layout: E4M3 codes plus one E8M0
    /// scale per 32 inputs.
    pub mxfp8: Vec<String>,
    /// Layers in ModelOpt's per-tensor FP8 layout: E4M3 codes plus one scalar
    /// f32 `weight_scale`.
    pub fp8: Vec<String>,
}

/// Whether `qc` declares a ModelOpt mixed-precision export: `quant_method`
/// `modelopt` or `modelopt_fp4`, `quant_algo` `MIXED_PRECISION`, and a
/// `quantized_layers` object. Says nothing about whether its layers load;
/// [`mixed_precision_mxfp8_layers`] decides that.
pub(crate) fn is_mixed_precision_declaration(qc: &Value) -> bool {
    let text = |key: &str| {
        qc.get(key)
            .and_then(Value::as_str)
            .map(|v| v.trim().to_ascii_lowercase())
    };
    matches!(
        text("quant_method").as_deref(),
        Some("modelopt" | "modelopt_fp4")
    ) && text("quant_algo").as_deref() == Some("mixed_precision")
        && qc.get("quantized_layers").is_some_and(Value::is_object)
}

/// The per-layer algorithms of a mixed-precision declaration, after checking
/// that every layer is one mlxcel loads: NVFP4 or W4A16_NVFP4 at group size
/// 16, MXFP8 at group size 32, or per-tensor FP8, with at least one NVFP4
/// layer. A missing `group_size` takes the format's own block size. Any other
/// algorithm or group size is an error naming the layer.
///
/// Used by: [`crate::models::gemma4::is_modelopt_nvfp4`] (detection),
/// [`repack_mixed_precision_layers`], and the Raon-1 mini config check
/// (`raon1_mini_quant.rs`)
pub(crate) fn mixed_precision_layers(qc: &Value) -> Result<MixedPrecisionLayers, String> {
    let Some(layers) = qc.get("quantized_layers").and_then(Value::as_object) else {
        return Err("ModelOpt MIXED_PRECISION export has no quantized_layers object".into());
    };
    let mut plan = MixedPrecisionLayers::default();
    for (path, entry) in layers {
        let algo = entry
            .get("quant_algo")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_ascii_uppercase();
        let group = entry.get("group_size").and_then(Value::as_i64);
        match algo.as_str() {
            "NVFP4" | "W4A16_NVFP4" | "MXFP8" | "FP8" => {}
            other => {
                return Err(format!(
                    "ModelOpt MIXED_PRECISION layer {path} uses quant_algo {other:?}; only \
                     NVFP4, W4A16_NVFP4, MXFP8 and FP8 layers load"
                ));
            }
        }
        let want = match algo.as_str() {
            "NVFP4" | "W4A16_NVFP4" => NVFP4_GROUP,
            "MXFP8" => MXFP8_GROUP,
            // ModelOpt FP8 carries one scale for the whole tensor, so an
            // explicit block size other than the per-tensor 1 would mispair it.
            _ => FP8_GROUP,
        };
        if group.is_some_and(|g| g != want) {
            return Err(format!(
                "ModelOpt MIXED_PRECISION layer {path} ({algo}) has group_size {group:?}; \
                 {algo} needs {want}"
            ));
        }
        match algo.as_str() {
            "MXFP8" => plan.mxfp8.push(path.clone()),
            "FP8" => plan.fp8.push(path.clone()),
            _ => plan.nvfp4 += 1,
        }
    }
    if plan.nvfp4 == 0 {
        return Err("ModelOpt MIXED_PRECISION export lists no NVFP4 layer".into());
    }
    plan.mxfp8.sort();
    plan.fp8.sort();
    Ok(plan)
}

/// The MXFP8 layer paths of a mixed-precision declaration.
///
/// Kept as the narrow accessor used by detection and the Raon-1 config check;
/// [`mixed_precision_layers`] is the full classification.
pub(crate) fn mixed_precision_mxfp8_layers(qc: &Value) -> Result<Vec<String>, String> {
    Ok(mixed_precision_layers(qc)?.mxfp8)
}

/// The mixed-precision `quantization_config` of `config` (top level or
/// `text_config`), when it declares one.
fn mixed_precision_declaration(config: &Value) -> Option<&Value> {
    std::iter::once(config)
        .chain(config.get("text_config"))
        .filter_map(|root| root.get("quantization_config"))
        .find(|qc| is_mixed_precision_declaration(qc))
}

/// Families that opt in to the byte-preserving MXFP8 rewrite below. The
/// plane it produces is a plain bias-free block-float plane that
/// `UnifiedLinear::from_weights` reads from its shapes, but the rewrite moves
/// a layer's meaning without a dequantize/requantize round trip, so it stays
/// an explicit per-family opt-in. Raon1Mini's `lm_head` is the layer it was
/// validated on.
const MXFP8_LAYER_FAMILIES: [&str; 1] = ["raon1_mini"];

/// Whether `config` (top level or `text_config`) names a family in
/// [`MXFP8_LAYER_FAMILIES`].
fn loads_mxfp8_layers(config: &Value) -> bool {
    std::iter::once(config)
        .chain(config.get("text_config"))
        .filter_map(|root| root.get("model_type").and_then(Value::as_str))
        .any(|family| MXFP8_LAYER_FAMILIES.contains(&family))
}

/// Rewrite the quantized layers of a mixed-precision export into MLX-native
/// planes, in place: the MXFP8 layers byte for byte and the FP8 layers through
/// a reconstruction and `mxfp8` requantization. NVFP4 layers are untouched
/// here; `sanitize.rs`'s triplet repack consumed them before this runs.
///
/// An MXFP8 layer's `{p}.weight` (uint8 E4M3 `[out, in]`) is viewed as uint32
/// `[out, in / 4]`, `{p}.weight_scale` (uint8 E8M0 `[out, in / 32]`) becomes
/// `{p}.scales`, and `{p}.input_scale` is dropped. An FP8 layer's `{p}.weight`
/// (uint8 E4M3 `[out, in]`) is decoded, multiplied by its scalar
/// `{p}.weight_scale`, requantized to `mxfp8`, and stored as `{p}.weight`
/// packed / `{p}.scales`. A no-op for a config that declares no
/// mixed-precision export; a listed layer whose `weight` is not in the map is
/// skipped (a filtered load).
///
/// The FP8 pass is driven by the tensor layout rather than the config paths,
/// because a MoE export lists one `experts` entry for a whole expert group and
/// a VLM loader renames the keys, so a config path does not always name a
/// tensor. In this declaration an FP8 tensor is exactly a `uint8` weight with
/// a scalar, non-byte `weight_scale` and no `weight_scale_2` (NVFP4 and MXFP8
/// carry a 2-D scale or a `weight_scale_2` beside them).
///
/// Used by: `sanitize_modelopt_nvfp4_weights` (`src/models/sanitize.rs`),
/// which every text family's ModelOpt load goes through; Raon1Mini's
/// `lm_head` is its first MXFP8 layer
pub(crate) fn repack_mixed_precision_layers(
    weights: &mut WeightMap,
    config: Option<&Value>,
) -> Result<(), String> {
    let Some((config, qc)) = config.and_then(|c| mixed_precision_declaration(c).map(|qc| (c, qc)))
    else {
        return Ok(());
    };
    let plan = mixed_precision_layers(qc)?;
    let family_loads_mxfp8 = loads_mxfp8_layers(config);
    for path in &plan.mxfp8 {
        let w_key = format!("{path}.weight");
        let s_key = format!("{path}.weight_scale");
        let Some(w) = weights.get(&w_key) else {
            continue;
        };
        if !family_loads_mxfp8 {
            return Err(format!(
                "ModelOpt MIXED_PRECISION layer {path} is MXFP8, which this model family does \
                 not load; only {MXFP8_LAYER_FAMILIES:?} read MXFP8 layers in a mixed-precision \
                 export"
            ));
        }
        let s = weights.get(&s_key).ok_or_else(|| {
            format!("{s_key} is missing; the MXFP8 layer {path} needs its E8M0 block scales")
        })?;
        for (key, arr, what) in [(&w_key, w, "E4M3 codes"), (&s_key, s, "E8M0 scales")] {
            let got = array_dtype(arr);
            if got != dtype::UINT8 {
                return Err(format!(
                    "{key}: expected uint8 {what} for the MXFP8 layer, got dtype {got}"
                ));
            }
        }
        let (ws, ss) = (array_shape(w), array_shape(s));
        if ws.len() != 2
            || ss.len() != 2
            || ws[0] != ss[0]
            || ws[1] % 32 != 0
            || ss[1] != ws[1] / 32
        {
            return Err(format!(
                "{w_key} {ws:?} / {s_key} {ss:?}: an MXFP8 layer is [out, in] codes with \
                 [out, in / 32] scales"
            ));
        }
        let packed = mlxcel_core::view(&mlxcel_core::contiguous(w, false), dtype::UINT32);
        let scales = weights.remove(&s_key).expect("checked above");
        weights.insert(w_key, packed);
        weights.insert(format!("{path}.scales"), scales);
        weights.remove(&format!("{path}.input_scale"));
    }
    requantize_fp8_layers(weights, &plan)?;
    Ok(())
}

/// Reconstruct and requantize the per-tensor FP8 layers of a mixed-precision
/// export to MLX `mxfp8`, one tensor at a time.
///
/// The declared `fp8` paths only say the format is present; the tensors are
/// found by layout, so a per-expert `experts` entry and a renamed VLM key are
/// both covered. A matching tensor that cannot be decoded fails the load
/// rather than reaching the model as raw E4M3 bytes.
fn requantize_fp8_layers(
    weights: &mut WeightMap,
    plan: &MixedPrecisionLayers,
) -> Result<(), String> {
    if plan.fp8.is_empty() {
        return Ok(());
    }
    let mut prefixes: Vec<String> = weights
        .keys()
        .filter(|key| key.ends_with(".weight_scale"))
        // A ModelOpt NVFP4 triplet stores `.weight_scale` beside
        // `.weight_scale_2` and has already been repacked; an MXFP8 layer's
        // scale is a 2-D E8M0 byte plane. Neither is this pass's input.
        .filter(|key| !weights.contains_key(&format!("{key}_2")))
        .filter_map(|key| {
            let prefix = key.strip_suffix(".weight_scale")?;
            let weight = weights.get(&format!("{prefix}.weight"))?;
            let scale = weights.get(key)?;
            (array_dtype(weight) == dtype::UINT8
                && array_size(scale) == 1
                && array_dtype(scale) != dtype::UINT8)
                .then(|| prefix.to_string())
        })
        .collect();
    if prefixes.is_empty() {
        return Ok(());
    }
    // Deterministic order so a failure reports the same tensor on every run.
    prefixes.sort();
    require_native_mxfp8("ModelOpt mixed-precision FP8")?;

    let started = std::time::Instant::now();
    let lut = e4m3_lookup_table();
    let mut converted = 0usize;
    for prefix in &prefixes {
        let weight_key = format!("{prefix}.weight");
        let scale_key = format!("{prefix}.weight_scale");
        let scale = weights
            .remove(&scale_key)
            .ok_or_else(|| format!("Internal error: FP8 scale {scale_key} disappeared"))?;
        let raw = weights.remove(&weight_key).ok_or_else(|| {
            format!(
                "ModelOpt FP8 scale {scale_key} has no matching {weight_key} in the checkpoint; \
                 the scale cannot be applied to anything"
            )
        })?;
        let restored = reconstruct_tensor_fp8_tensor(&weight_key, &raw, &scale, &lut)?;
        // Drop the E4M3 bytes and the scale before quantizing so the peak
        // holds the reconstruction and the packed result, not all four.
        drop(raw);
        drop(scale);
        let (packed, scales) = quantize_reconstructed_fp8_to_mxfp8(&weight_key, &restored)?;
        weights.insert(weight_key, packed);
        weights.insert(format!("{prefix}.scales"), scales);
        // The activation scale applies to the layer input under ModelOpt's
        // dynamic scheme; the forward pass keeps the activation dtype and never
        // reads it, so leaving it would surface as an unexpected key.
        weights.remove(&format!("{prefix}.input_scale"));
        converted += 1;
    }
    tracing::info!(
        entries = plan.fp8.len(),
        tensors = converted,
        elapsed_ms = started.elapsed().as_millis() as u64,
        "ModelOpt mixed-precision FP8 requantization complete"
    );
    Ok(())
}

#[cfg(test)]
#[path = "modelopt_mixed_precision_tests.rs"]
mod tests;
